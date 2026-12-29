// ggml-xla: a ggml backend that runs llama.cpp's compute graph through XLA (StableHLO on a PJRT plugin such as
// libtpu.so), with no JAX or Python. Built outside llama.cpp and loaded with GGML_BACKEND_PATH=libggml-xla.so.
//
// It is a GPU-type device with its own buffers (see "device buffers"): llama.cpp places the offloaded layers'
// weights and KV cache in them, and they stay on the device. supports_op takes the ops ggml_stablehlo.h
// translates. Graph_compute translates the subgraph it is handed, compiles it once per distinct structure, and
// runs it. Its results are the subgraph's nodes that nothing inside it consumes and every cache it writes. They
// replace the device copies of those tensors, and reach the host only when ggml reads them (the logits).
//   GGML_XLA_PLUGIN=/path/libtpu.so   the PJRT plugin to run on
//   GGML_XLA_RECORD=<dir>              no plugin: an accelerator over host memory that writes each subgraph as a
//                                      graph_dump (inputs before, nodes after) and computes it with the CPU
//                                      backend, for check_stablehlo.py
//   GGML_XLA_STATS=1                   print per-call timings
//   GGML_XLA_WDTYPE=f16                keep f16 weights f16 on the device (default: bf16)
//   GGML_XLA_DUMP=<dir>                write each compiled module's StableHLO to <dir>/module_<n>_<nodes>nodes.mlir, and its
//                                      graph (no data) beside it as .jsonl and .outputs, for ggml_stablehlo to translate again
//   GGML_XLA_PROFILE=<dir>             write <dir>/calls.jsonl, one line per call: its start, the host's time in each
//                                      phase, device memory in use and host RSS. And the plugin's own trace of calls
//                                      GGML_XLA_PROFILE_CALLS=a:b (default 20:40) as <dir>/xspace_a_b.pb
//   GGML_XLA_NO_REUSE=1                prepare every call from scratch, even a subgraph handed again unchanged
#include "ggml-backend-impl.h"
#include "ggml-impl.h"
#include "ggml.h"

#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <unordered_set>
#if defined(__GLIBC__)
#    include <malloc.h>
#endif

#include "ggml_stablehlo.h"
#include "pjrt_rt.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <iterator>
#include <map>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

// what the translation and a call read of a tensor, as plain bytes (zeroed first, so padding compares equal)
struct tensor_snap {
    const void * data, *buffer, *view_src;
    const void * src[GGML_MAX_SRC];
    int64_t      ne[4];
    size_t       nb[4];
    int32_t      op_params[GGML_MAX_OP_PARAMS / sizeof(int32_t)];
    size_t       view_offs;
    int32_t      op, type, flags;
};

void snap_of(tensor_snap & n, const ggml_tensor * t) {
    memset(&n, 0, sizeof(n));
    n.data     = t->data;
    n.buffer   = t->buffer;
    n.view_src = t->view_src;
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        n.src[i] = t->src[i];
    }
    memcpy(n.ne, t->ne, sizeof(n.ne));
    memcpy(n.nb, t->nb, sizeof(n.nb));
    memcpy(n.op_params, t->op_params, sizeof(n.op_params));
    n.view_offs = t->view_offs;
    n.op        = t->op;
    n.type      = t->type;
    n.flags     = t->flags;
}

// one subgraph's last call. llama.cpp hands a decode step's graph again when it reuses it: the same nodes, and every
// tensor's snapshot equal, so that call's tensors, key, offsets and outputs stand and its prep is skipped
struct seen_graph {
    std::vector<ggml_tensor *> nodes, ptr, outs;  // ptr: each tensor of ts
    std::vector<tensor_snap>   snaps;
    std::vector<Tensor>        ts;
    std::vector<int>           out_ids;
    std::vector<int64_t>       offsets;
    std::string                key;
    int                        strided_order = -2;  // strided_order(g) when key was made
    int64_t                    write_run     = -1;  // write_run(g) when key was made
    bool writes = false, ready = false;             // ready: the last call finished with it, and compiled nothing
};

bool same_graph(const seen_graph & sg, const ggml_cgraph * g) {
    if (!sg.ready || !std::equal(g->nodes, g->nodes + g->n_nodes, sg.nodes.begin())) {
        return false;
    }
    tensor_snap n;
    for (size_t i = 0; i < sg.ptr.size(); i++) {
        snap_of(n, sg.ptr[i]);
        if (memcmp(&n, &sg.snaps[i], sizeof(n))) {
            return false;
        }
    }
    return true;
}

struct xla_state {
    Pjrt           rt;
    bool           ready = false;
    std::string    record_dir;
    int            n_record = 0;
    ggml_backend_t cpu      = nullptr;
    bool           stats    = false;

    struct module {
        PJRT_LoadedExecutable * exe;
        size_t                  n_out;
        std::vector<int>        args, results;          // tensor ids in the subgraph, as Translator::run gave them
        std::vector<Shape>      arg_dims, result_dims;  // their shapes in the module
        std::vector<int>        arg_axes,
            result_axes;    // under GGML_XLA_TP, the axis each is split on over the chips (-1 whole)
        std::vector<int64_t>
            arg_row_width,  // each argument's widened rows (find_row_tables), which only a translation marks
            arg_soa;  // each argument's SoA shard count, which depends on split_axis (names set only on translate)
        int  n_dyn         = 0;      // lifted views: a last argument of that many offsets (lift_offsets)
        bool sizes_checked = false;  // its results' sizes, asked of PJRT on its first call only
        std::vector<std::pair<const void *, PJRT_Buffer *>>
            weight_of;               // per argument: the last weight's data -> its device copy
    };

    std::map<std::string, module> modules;  // the subgraph's structure (graph_view::key) -> its compiled module
    std::map<std::tuple<const void *, int64_t, std::string>, PJRT_Buffer *>
           weights;                         // (data, count, type) -> device copy. Views of one weight share data
    double t_translate = 0, t_compile = 0, t_upload = 0, t_exec = 0, t_download = 0;
    double t_get = 0, t_set = 0, get_logged = 0, set_logged = 0;   // ggml's reads and writes, between calls
    long   n_calls = 0, n_compiles = 0, n_reused = 0, n_cached = 0, n_shared = 0;
    std::map<std::string, PJRT_LoadedExecutable *>       by_text;  // a program's hash, names aside -> its executable
    std::map<std::pair<ggml_tensor **, int>, seen_graph> seen;     // (nodes, n_nodes) -> its last call
    FILE *                                               calls_log = nullptr;  // GGML_XLA_PROFILE's calls.jsonl

    struct {  // this call's host-to-device transfers, for calls.jsonl: what of upload_us is copying
        long        n     = 0;
        size_t      bytes = 0;
        double      secs = 0, slowest = 0;
        std::string slowest_of;
    } xfer;

    std::string                prof_dir;
    long                       prof_a = 0, prof_b = 0;  // the calls the plugin's trace covers
    bool                       profiling = false;
    std::vector<PJRT_Event *>  pending_events;          // async BY_LAYER execute events awaited once at graph end
    std::vector<PJRT_Buffer *> pending_bufs;  // temp/replaced device buffers freed after pending_events complete
    std::map<std::vector<int64_t>, PJRT_Buffer *> offsets_cache;  // lifted view offsets shared across all 30+ layers
};

static void flush_pending(xla_state & s) {
    for (auto * ev : s.pending_events) {
        s.rt.await(ev, "execute done");
    }
    s.pending_events.clear();
    for (auto * b : s.pending_bufs) {
        s.rt.free(b);
    }
    s.pending_bufs.clear();
}

// resident host memory in bytes, from /proc (0 where there is none)
size_t host_rss() {
    long pages = 0, rss = 0;
    if (FILE * f = fopen("/proc/self/statm", "r")) {
        if (fscanf(f, "%ld %ld", &pages, &rss) != 2) {
            rss = 0;
        }
        fclose(f);
    }
    return (size_t) rss * (size_t) sysconf(_SC_PAGESIZE);
}

const auto t_process = std::chrono::steady_clock::now();

xla_state & state() {
    static xla_state s;
    return s;
}

// GGML_XLA_TRACE=1 logs every region, argument and result with its offset and size. Off, each site is one branch
const bool trace_on   = getenv("GGML_XLA_TRACE") != nullptr;
// GGML_XLA_NO_LIFT=1 keeps cache views' offsets as constants: one module per batch's streams, as before lift_offsets
const bool lift_on    = getenv("GGML_XLA_NO_LIFT") == nullptr;
// attention windows per doubling of n_kv (bucket_kv). 0 compiles every n_kv as it comes
const int  kv_buckets = getenv("GGML_XLA_KV_BUCKETS") ? atoi(getenv("GGML_XLA_KV_BUCKETS")) : 4;

static bool is_tpu_plugin() {
    const char * p = getenv("GGML_XLA_PLUGIN");
    return p && strstr(p, "libtpu") != nullptr;
}

// GGML_XLA_DECODE_ONCE=<pallas|bf16|int8|q4p|off>: weights unpacked once (decode_once), before a graph's key.
// defaults to pallas (Mosaic VMEM kernels) on libtpu, bf16 on CPU-PJRT, off decodes them inside each graph
const std::string once_mode =
    getenv("GGML_XLA_DECODE_ONCE") ? getenv("GGML_XLA_DECODE_ONCE") : (is_tpu_plugin() ? "pallas" : "bf16");
const bool once_on      = once_mode == "bf16" || once_mode == "int8" || once_mode == "q4p" || once_mode == "pallas";
// GGML_XLA_TEST_WEIGHTS=1, for test-backend-ops: a quantized tensor no op computes counts as a weight wherever it lives,
// so the op tests reach the quantized paths, and weights are never found by address (a test's next buffer reuses it)
const bool test_weights = getenv("GGML_XLA_TEST_WEIGHTS") && atoi(getenv("GGML_XLA_TEST_WEIGHTS"));

// a mask or kv_rows bucket_kv widened: each row's pad_from values, then -inf (a mask) or -1 (kv_rows) to its new
// width. One buffer, reused: to_device waits for the transfer before it returns
static std::vector<char> pad_buf;

const void * padded(const Tensor & x, const void * data) {
    std::vector<char> & buf = pad_buf;
    if (x.row_width) {  // a row table: each row's blocks, then zeros to row_width (find_row_tables)
        const size_t per = x.qbytes / x.ne[1], W = x.row_width;
        if (per == W) {
            return data;
        }
        buf.assign(x.ne[1] * W, 0);
        for (int64_t r = 0; r < x.ne[1]; r++) {
            memcpy(buf.data() + r * W, (const char *) data + r * per, per);
        }
        return buf.data();
    }
    if (!x.pad_from) {
        return data;
    }
    const size_t   es = x.nb[0], B = x.ne[0], n = x.pad_from, rows = x.ne[1] * x.ne[2] * x.ne[3];
    const uint32_t f32 = 0xFF800000, i32 = 0xFFFFFFFF;
    const uint16_t f16 = 0xFC00, bf16 = 0xFF80;
    const void *   inf = x.type == "f32"  ? (const void *) &f32 :
                         x.type == "bf16" ? (const void *) &bf16 :
                         x.type == "i32"  ? (const void *) &i32 :
                                            (const void *) &f16;
    buf.resize(rows * B * es);
    for (size_t r = 0; r < rows; r++) {
        memcpy(buf.data() + r * B * es, (const char *) data + r * n * es, n * es);
        for (size_t j = n; j < B; j++) {
            memcpy(buf.data() + (r * B + j) * es, inf, es);
        }
    }
    return buf.data();
}

// Device weight dtype (bf16 matches the TPU MXU native precision)
const std::string wdtype = "bf16";
#define XLA_TRACE(...)                                       \
    do {                                                     \
        if (trace_on)                                        \
            fprintf(stderr, "ggml-xla trace: " __VA_ARGS__); \
    } while (0)

double secs_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

bool is_weight(const ggml_tensor * t) {
    if (test_weights && t->op == GGML_OP_NONE && ggml_is_quantized(t->type)) {
        return true;
    }
    return t->buffer && ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
}

bool is_view_op(const ggml_tensor * t) {
    return t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE;
}

// a subgraph as ggml_stablehlo's tensors, numbered as graph_dump numbers them: sources before their users
// (names are left out: only a compile reads them, and compute fills them in for it)
struct graph_view {
    std::vector<Tensor>                              ts;
    std::vector<ggml_tensor *>                       ptr;
    std::vector<std::pair<const ggml_tensor *, int>> slots;  // pointer -> its id, open addressing. Size a power of two

    size_t slot(const ggml_tensor * t) const {
        size_t mask = slots.size() - 1, i = (size_t) (((uintptr_t) t >> 4) * 0x9e3779b97f4a7c15ull >> 32) & mask;
        while (slots[i].first && slots[i].first != t) {
            i = (i + 1) & mask;
        }
        return i;
    }

    int id(const ggml_tensor * t) const {
        if (slots.empty()) {
            return -1;
        }
        const auto & s = slots[slot(t)];
        return s.first ? s.second : -1;
    }

    void reserve(size_t n) {  // room for n tensors, so add() never grows the table on the way
        ts.reserve(n);
        ptr.reserve(n);
        size_t want = 64;
        while (want < 2 * (n + 1)) {
            want *= 2;
        }
        if (slots.size() < want) {
            slots.assign(want, { nullptr, -1 });
        }
    }

    int add(ggml_tensor * t, bool node) {
        if (slots.size() < 2 * (ts.size() + 1)) {  // kept under half full
            std::vector<std::pair<const ggml_tensor *, int>> old(std::max<size_t>(64, slots.size() * 2));
            old.swap(slots);
            for (auto & s : old) {
                if (s.first) {
                    slots[slot(s.first)] = s;
                }
            }
        }
        int have = id(t);
        if (have >= 0) {
            return have;
        }
        Tensor x;
        // a value another graph computed is an argument here: its sources are not followed, or an earlier
        // call's whole history would become arguments (and its dead intermediates overlap live values in memory)
        bool   follow = node || (t->view_src && is_view_op(t));
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            x.src[i] = follow && t->src[i] ? add(t->src[i], false) : -1;
        }
        x.view_src = t->view_src ? add(t->view_src, false) : -1;
        x.id       = (int) ts.size();
        x.node     = node && t->op != GGML_OP_NONE;  // a graph may list a plain tensor as a node: it computes nothing
        x.weight   = is_weight(t);
        if (x.weight && t->name[0]) {
            x.name = t->name;  // needed by decode_once() to match split_axis() on TP>1 2D packed weights
        }
        x.op   = ggml_op_desc(t);
        x.type = ggml_type_name(t->type);
        for (int d = 0; d < 4; d++) {
            x.ne[d] = t->ne[d];
            x.nb[d] = (int64_t) t->nb[d];
        }
        memcpy(x.p, t->op_params, sizeof(x.p));
        x.view_offs = (int64_t) t->view_offs;
        x.data_len  = !x.weight && !t->view_src && t->buffer ? (int64_t) ggml_nbytes(t) : 0;
        as_read(x);
        slots[slot(t)] = { t, x.id };
        ts.push_back(std::move(x));
        ptr.push_back(t);
        return ts.back().id;
    }

    // everything the live translation reads (not names, not data), hashed to 128 bits: equal keys give the same module.
    // The fields written out whole made a key of hundreds of KB for a model's step, built and compared every call
    // Eight lanes take the words in turn, so the multiplies don't wait on one another
    std::string key(const std::vector<int> & outs) const {
        uint64_t h[8] = { 0x9e3779b97f4a7c15ull, 0xc2b2ae3d27d4eb4full, 0x165667b19e3779f9ull, 0x27d4eb2f165667c5ull,
                          0x85ebca77c2b2ae63ull, 0x94d049bb133111ebull, 0xbf58476d1ce4e5b9ull, 0xd6e8feb86659fd93ull };
        unsigned n    = 0;
        auto     mix  = [&](uint64_t v) {
            uint64_t & x = h[n++ & 7];
            x            = (x ^ v) * 0xff51afd7ed558ccdull;
            x ^= x >> 29;
        };
        auto words = [&](const void * p, size_t n) {  // n is a multiple of 4
            for (size_t i = 0; i + 8 <= n; i += 8) {
                uint64_t w;
                memcpy(&w, (const char *) p + i, 8);
                mix(w);
            }
            if (n % 8) {
                uint32_t w;
                memcpy(&w, (const char *) p + n - 4, 4);
                mix(w);
            }
        };
        auto str = [&](const std::string & s) {  // its bytes in words, the last one zero-padded, then its length
            size_t i = 0;
            for (; i + 8 <= s.size(); i += 8) {
                uint64_t w;
                memcpy(&w, s.data() + i, 8);
                mix(w);
            }
            uint64_t w = 0;
            memcpy(&w, s.data() + i, s.size() - i);
            mix(w ^ (uint64_t) s.size() << 56);
        };
        for (const Tensor & x : ts) {
            str(x.op);
            str(x.type);
            str(x.qtype);
            mix((uint64_t) (x.node | x.weight << 1) << 32 | (uint32_t) x.view_src);
            words(x.ne, sizeof(x.ne));
            words(x.nb, sizeof(x.nb));
            words(x.p, sizeof(x.p));
            words(x.src, sizeof(x.src));
            mix((uint64_t) x.view_offs);
            mix((uint64_t) x.data_len);
            mix((uint64_t) x.dyn);
            mix((uint64_t) x.dyn_unit);
        }
        words(outs.data(), outs.size() * sizeof(int));
        mix(outs.size());
        auto fin = [](uint64_t x) {  // murmur3's finalizer
            x ^= x >> 33;
            x *= 0xff51afd7ed558ccdull;
            x ^= x >> 33;
            x *= 0xc4ceb9fe1a85ec53ull;
            return x ^ (x >> 33);
        };
        uint64_t a = fin(h[0] ^ fin(h[1] + n)) ^ fin(h[4] ^ fin(h[5] + 1)),
                 b = fin(h[2] ^ fin(h[3] + (uint64_t) n * 31)) ^ fin(h[6] ^ fin(h[7] + 2));
        return std::string((const char *) &a, 8) + std::string((const char *) &b, 8);
    }
};

// nodes whose values may live past the subgraph. A later split of the same graph can read any node this one
// computed (the scheduler copies nothing between splits of one backend), so every node is kept on the device,
// except one whose memory a later node of this subgraph reuses in place: ggml's own memory holds the later one.
// A view only reads that memory, so it never counts as the later node (a split can end on one, like kqv_out).
std::vector<ggml_tensor *> subgraph_outputs(const ggml_cgraph * g) {
    // from the last node back: a node is the last write of its memory when no later node wrote it (a flat set, a power of two)
    std::vector<const void *> seen(64);
    while (seen.size() < 2 * (size_t) g->n_nodes) {
        seen.resize(seen.size() * 2);
    }
    const size_t mask        = seen.size() - 1;
    bool         null_seen   = false;
    auto         first_sight = [&](const void * p) {
        if (!p) {
            return !std::exchange(null_seen, true);
        }
        size_t i = (size_t) (((uintptr_t) p >> 4) * 0x9e3779b97f4a7c15ull >> 32) & mask;
        for (; seen[i]; i = (i + 1) & mask) {
            if (seen[i] == p) {
                return false;
            }
        }
        seen[i] = p;
        return true;
    };
    std::vector<ggml_tensor *> outs;
    for (int i = g->n_nodes - 1; i >= 0; i--) {
        ggml_tensor * n = g->nodes[i];
        if (is_view_op(n)) {
            continue;
        }
        bool last = first_sight(n->data);
        if (!(n->flags & GGML_TENSOR_FLAG_COMPUTE) || n->view_src || n->op == GGML_OP_SET_ROWS) {
            continue;
        }
        if (last || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            outs.push_back(n);
        }
    }
    std::reverse(outs.begin(), outs.end());
    return outs;
}

PJRT_Buffer_Type pjrt_type(const std::string & ty) {
    if (ty == "f32") {
        return PJRT_Buffer_Type_F32;
    }
    if (ty == "f16") {
        return PJRT_Buffer_Type_F16;
    }
    if (ty == "bf16") {
        return PJRT_Buffer_Type_BF16;
    }
    if (ty == "i32") {
        return PJRT_Buffer_Type_S32;
    }
    if (ty == "i64") {
        return PJRT_Buffer_Type_S64;
    }
    if (decoded_in_graph(ty)) {
        return PJRT_Buffer_Type_U8;
    }
    throw std::runtime_error("no PJRT type for " + ty);
}

// a module's StableHLO without its loc("...") names: what it computes. Graphs that differ only in tensor names
// (llama.cpp's logits_seq_<n> views, one per sampled sequence) share one compiled module
static std::string without_locs(const std::string & mlir) {
    std::string out;
    out.reserve(mlir.size());
    for (size_t i = 0; i < mlir.size();) {
        const size_t l = mlir.find("loc(\"", i);
        if (l == std::string::npos) {
            out.append(mlir, i, std::string::npos);
            break;
        }
        out.append(mlir, i, l - i);
        size_t e = l + 5;
        while (e < mlir.size() && mlir[e] != '"') {
            e += mlir[e] == '\\' ? 2 : 1;
        }
        i = e + 2;  // past the closing quote and paren
    }
    return out;
}

// GGML_XLA_CACHE=<dir>: each compiled module's executable kept in dir under a hash of its StableHLO and the plugin's
// path, and loaded from there instead of compiled. One that won't load (another libtpu) is compiled and rewritten.
// A program this process already holds (the same StableHLO, names aside) is shared, not loaded again
static PJRT_LoadedExecutable * load_or_compile_new(xla_state & s, const std::string & mlir, const char * name);

static PJRT_LoadedExecutable * load_or_compile(xla_state & s, const std::string & mlir) {
    const char *      plugin = getenv("GGML_XLA_PLUGIN");
    const std::string text   = without_locs(mlir) + (plugin ? plugin : "");
    char              name[64];
    snprintf(name, sizeof(name), "/%016zx_%zu.pjrt", std::hash<std::string>{}(text), text.size());
    auto held = s.by_text.find(name);
    if (held != s.by_text.end()) {
        s.n_shared++;
        return held->second;
    }
    PJRT_LoadedExecutable * exe = load_or_compile_new(s, mlir, name);
    s.by_text.emplace(name, exe);
    return exe;
}

static PJRT_LoadedExecutable * load_or_compile_new(xla_state & s, const std::string & mlir, const char * name) {
    const char * dir = getenv("GGML_XLA_CACHE");
    if (!dir) {
        return s.rt.compile(mlir);
    }
    const std::string path = dir + std::string(name);
    if (FILE * f = fopen(path.c_str(), "rb")) {
        std::string bytes;
        char        buf[1 << 16];
        for (size_t n; (n = fread(buf, 1, sizeof(buf), f)) > 0;) {
            bytes.append(buf, n);
        }
        fclose(f);
        try {
            PJRT_LoadedExecutable * exe = s.rt.load(bytes);
            s.n_cached++;
            return exe;
        } catch (const std::runtime_error & e) {
            fprintf(stderr, "ggml-xla: cached %s won't load, compiling: %s\n", path.c_str(), e.what());
        }
    }
    PJRT_LoadedExecutable * exe   = s.rt.compile(mlir);
    const std::string       bytes = s.rt.serialize(exe), tmp = path + ".tmp";
    mkdir(dir, 0755);                           // ensure cache directory exists so writes do not silently fail
    bool ok = false;
    if (FILE * f = fopen(tmp.c_str(), "wb")) {  // whole or not at all: another process may be reading the cache
        ok = fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
        ok = fclose(f) == 0 && ok;
        ok = ok && rename(tmp.c_str(), path.c_str()) == 0;
        if (!ok) {
            remove(tmp.c_str());
        }
    }
    if (!ok) {
        fprintf(stderr, "ggml-xla: couldn't keep %s in the cache: %s\n", path.c_str(), strerror(errno));
    }
    return exe;
}

// fn(lo, hi) over [0, n) in a slice per hardware thread, each slice a multiple of `step`: a weight's packing writes
// disjoint bytes per slice, and alone took most of a model's upload
static void parallel_slices(int64_t n, int64_t step, const std::function<void(int64_t, int64_t)> & fn) {
    int64_t threads = std::max<int64_t>(1, std::min<int64_t>(std::thread::hardware_concurrency(), n / step / 16));
    if (threads == 1) {
        return fn(0, n);  // a call's small inputs: no thread
    }
    int64_t                  per = (n / step + threads - 1) / threads * step;
    std::vector<std::thread> pool;
    for (int64_t lo = 0; lo < n; lo += per) {
        pool.emplace_back(fn, lo, std::min(n, lo + per));
    }
    for (auto & t : pool) {
        t.join();
    }
}

// raw blocks in two dims are a row table (Translator::arg_dims), on the device as 32-bit words. Other raw blocks are flat
bool row_words(const std::string & ty, const Shape & dims) {
    return decoded_in_graph(ty) && !q4p_tk(ty) && !q4a_tk(ty) && !i8a_tk(ty) && i8p_block(ty) <= 0 &&
           ty.rfind("i8s", 0) != 0 && dims.size() == 2;
}

// a tensor's host bytes as the module's argument of type ty: K-quants, Q4_0 and Q8_0 as their raw blocks, a type the module
// takes as is unchanged, anything else (an f16 or quantized weight the module reads as bf16) converted
// axis: the module's split of it over GGML_XLA_TP chips (-1 a whole copy on each. A packed weight is never split)
static inline float read_fp16(const uint8_t * p) {
    ggml_fp16_t h;
    memcpy(&h, p, sizeof(h));
    return ggml_fp16_to_fp32(h);
}

PJRT_Buffer * convert_and_upload(xla_state &         s,
                                 const void *        data,
                                 ggml_type           type,
                                 const Shape &       dims,
                                 const std::string & ty,
                                 int                 axis    = -1,
                                 int64_t             soa     = 0,
                                 bool                row_tbl = false,
                                 int64_t             orig_k  = 0) {
    int64_t n = numel(dims);
    XLA_TRACE("upload %lld x %s as %s in call %ld\n", (long long) n, ggml_type_name(type), ty.c_str(), s.n_calls + 1);
    bool       i8s   = ty.rfind("i8s", 0) == 0;
    // under a megabyte (a call's tokens, positions, mask, cache indices): copied by the client, not waited for
    const bool small = n * (decoded_in_graph(ty) ? 1 : elem_size(ty)) < (1 << 20);
    if (int64_t tk = q2p_tk(ty)) {
        // Q2_0 blocks (d, qs[16]: 64 2-bit values, 00=-1, 01=0, 10=+1, 11=+2) as the q2p slab (4 weights/byte)
        const int64_t R = q2p_rows(tk), P = q2p_plane(tk), Q = tk / 4;
        const int64_t E = dims.size() == 3 ? dims[0] : 1, R_tot = dims[dims.size() - 2], N = dims[dims.size() - 1];
        const int64_t K = orig_k > 0 ? orig_k : R_tot / R * tk, nb = K / 64;
        std::vector<uint8_t> out(n, 0);
        const uint8_t *      q = (const uint8_t *) data;
        parallel_slices(E * N, 1, [&](int64_t lo, int64_t hi) {
            for (int64_t en = lo; en < hi; en++) {
                const int64_t e = en / N, i = en % N;
                uint8_t *     eout = out.data() + e * R_tot * N;
                for (int64_t b = 0; b < nb; b++) {
                    const uint8_t * blk = q + (en * nb + b) * 18;
                    float           d   = read_fp16(blk);
                    uint32_t        bits;
                    memcpy(&bits, &d, 4);
                    int64_t t = b * 64 / tk, base = t * R;
                    for (int j = 0; j < 64; j++) {
                        int64_t k  = b * 64 % tk + j;
                        uint8_t qv = (blk[2 + j / 4] >> ((j % 4) * 2)) & 3;
                        int64_t qr = k / Q, r = k % Q;
                        eout[(base + r) * N + i] |= (uint8_t) (qv << (2 * qr));
                    }
                    int64_t sb = b * 64 % tk / 64;
                    for (int p = 0; p < 4; p++) {
                        eout[(base + Q + p * P + sb) * N + i] = (bits >> (8 * p)) & 255;
                    }
                }
            }
        });
        return s.rt.to_device(out.data(), PJRT_Buffer_Type_U8, dims, small, axis);
    }
    if (int64_t tk = q4p_tk(ty)) {  // Q4_0 (or Q2_0 exact fallback: nibble = qv + 7) blocks as the q4p slab
        const int64_t R = q4p_rows(tk), P = q4p_plane(tk);
        const int64_t E = dims.size() == 3 ? dims[0] : 1, R_tot = dims[dims.size() - 2], N = dims[dims.size() - 1];
        const int64_t K = orig_k > 0 ? orig_k : R_tot / R * tk, nb = K / 32;
        std::vector<uint8_t> out(n, 0);
        const uint8_t *      q = (const uint8_t *) data;
        parallel_slices(E * N, 1, [&](int64_t lo, int64_t hi) {
            for (int64_t en = lo; en < hi; en++) {
                const int64_t e = en / N, i = en % N;
                uint8_t *     eout = out.data() + e * R_tot * N;
                if (type == GGML_TYPE_Q2_0) {
                    const int64_t nb2 = K / 64;
                    for (int64_t b = 0; b < nb2; b++) {
                        const uint8_t * blk = q + (en * nb2 + b) * 18;
                        float           d   = read_fp16(blk);
                        uint32_t        bits;
                        memcpy(&bits, &d, 4);
                        int64_t t = b * 64 / tk, base = t * R;
                        for (int j = 0; j < 64; j++) {
                            int64_t k = b * 64 % tk + j;
                            uint8_t v = ((blk[2 + j / 4] >> ((j % 4) * 2)) & 3) + 7;  // (v - 8) == (qv - 1)
                            eout[(base + k % (tk / 2)) * N + i] |= k < tk / 2 ? v : v << 4;
                        }
                        for (int half = 0; half < 2; half++) {
                            int64_t sb = (b * 64 + half * 32) % tk / 32;
                            for (int p = 0; p < 4; p++) {
                                eout[(base + tk / 2 + p * P + sb) * N + i] = (bits >> (8 * p)) & 255;
                            }
                        }
                    }
                    continue;
                }
                for (int64_t b = 0; b < nb; b++) {
                    const uint8_t * blk = q + (en * nb + b) * 18;
                    float           d   = read_fp16(blk);
                    uint32_t        bits;
                    memcpy(&bits, &d, 4);
                    int64_t t = b * 32 / tk, base = t * R;
                    for (int j = 0; j < 32; j++) {
                        int64_t k = b * 32 % tk + j;  // the value's row in its tile
                        uint8_t v = j < 16 ? blk[2 + j] & 15 : blk[2 + j - 16] >> 4;
                        eout[(base + k % (tk / 2)) * N + i] |= k < tk / 2 ? v : v << 4;
                    }
                    int64_t sb = b * 32 % tk / 32;  // the block's scale row
                    for (int p = 0; p < 4; p++) {
                        eout[(base + tk / 2 + p * P + sb) * N + i] = (bits >> (8 * p)) & 255;
                    }
                }
            }
        });
        return s.rt.to_device(out.data(), PJRT_Buffer_Type_U8, dims, small, axis);
    }
    if (int64_t tk = q4a_tk(
            ty)) {  // Q4_K blocks (d, dmin, scales[12], qs[128]) as the q4a slab, as dequantize_row_q4_K reads them
        const int64_t R = q4a_rows(tk), P = q4p_plane(tk);
        const int64_t E = dims.size() == 3 ? dims[0] : 1, R_tot = dims[dims.size() - 2], N = dims[dims.size() - 1];
        const int64_t K = orig_k > 0 ? orig_k : R_tot / R * tk, nsb = K / 256;
        std::vector<uint8_t> out(n, 0);
        const uint8_t *      q = (const uint8_t *) data;
        parallel_slices(E * N, 1, [&](int64_t lo, int64_t hi) {
            for (int64_t en = lo; en < hi; en++) {
                const int64_t e = en / N, i = en % N;
                uint8_t *     eout = out.data() + e * R_tot * N;
                for (int64_t sb = 0; sb < nsb; sb++) {
                    const uint8_t *blk = q + (en * nsb + sb) * 144, *sc12 = blk + 4;
                    const float    d = read_fp16(blk), dmin = read_fp16((blk + 2));
                    for (int j = 0; j < 8;
                         j++) {  // sub-block j: the low (even j) or high (odd j) nibbles of qs[32 * (j / 2)..]
                        uint8_t       sc        = j < 4 ? sc12[j] & 63 : (sc12[j + 4] & 15) | ((sc12[j - 4] >> 6) << 4);
                        uint8_t       mn        = j < 4 ? sc12[j + 4] & 63 : (sc12[j + 4] >> 4) | ((sc12[j] >> 6) << 4);
                        const float   planes[2] = { d * sc, dmin * mn };
                        const int64_t b = sb * 8 + j, base = b * 32 / tk * R, r0 = b * 32 % tk;
                        for (int l = 0; l < 32; l++) {
                            const int64_t k = r0 + l;  // the value's row in its tile
                            uint8_t       v = j % 2 ? blk[16 + 32 * (j / 2) + l] >> 4 : blk[16 + 32 * (j / 2) + l] & 15;
                            eout[(base + k % (tk / 2)) * N + i] |= k < tk / 2 ? v : v << 4;
                        }
                        for (int pl = 0; pl < 2; pl++) {
                            uint32_t bits;
                            memcpy(&bits, &planes[pl], 4);
                            for (int p = 0; p < 4; p++) {
                                eout[(base + tk / 2 + (4 * pl + p) * P + r0 / 32) * N + i] = (bits >> (8 * p)) & 255;
                            }
                        }
                    }
                }
            }
        });
        return s.rt.to_device(out.data(), PJRT_Buffer_Type_U8, dims, small, axis);
    }
    if (int64_t tk = i8a_tk(
            ty)) {  // Q5_K blocks (d, dmin, scales[12], qh[32], qs[128]) as the i8a slab, as dequantize_row_q5_K reads them
        const int64_t        R = i8a_rows(tk), P = q4p_plane(tk), N = dims[1], K = dims[0] / R * tk, nsb = K / 256;
        std::vector<uint8_t> out(n, 0);
        const uint8_t *      q = (const uint8_t *) data;
        parallel_slices(N, 1, [&](int64_t lo, int64_t hi) {
            for (int64_t i = lo; i < hi; i++) {
                for (int64_t sb = 0; sb < nsb; sb++) {
                    const uint8_t *blk = q + (i * nsb + sb) * 176, *sc12 = blk + 4, *qh = blk + 16, *qs = blk + 48;
                    const float    d = read_fp16(blk), dmin = read_fp16((blk + 2));
                    for (
                        int j = 0; j < 8;
                        j++) {  // sub-block j: the low (even j) or high (odd j) nibbles of qs[32 * (j / 2)..], bit j of qh
                        uint8_t       sc        = j < 4 ? sc12[j] & 63 : (sc12[j + 4] & 15) | ((sc12[j - 4] >> 6) << 4);
                        uint8_t       mn        = j < 4 ? sc12[j + 4] & 63 : (sc12[j + 4] >> 4) | ((sc12[j] >> 6) << 4);
                        const float   planes[2] = { d * sc, dmin * mn };
                        const int64_t b = sb * 8 + j, base = b * 32 / tk * R, r0 = b * 32 % tk;
                        for (int l = 0; l < 32; l++) {  // the value's row in its tile: r0 + l
                            uint8_t v = j % 2 ? qs[32 * (j / 2) + l] >> 4 : qs[32 * (j / 2) + l] & 15;
                            out[(base + r0 + l) * N + i] = v | ((qh[l] >> j) & 1) << 4;
                        }
                        for (int pl = 0; pl < 2; pl++) {
                            uint32_t bits;
                            memcpy(&bits, &planes[pl], 4);
                            for (int p = 0; p < 4; p++) {
                                out[(base + tk + (4 * pl + p) * P + r0 / 32) * N + i] = (bits >> (8 * p)) & 255;
                            }
                        }
                    }
                }
            }
        });
        return s.rt.to_device(out.data(), PJRT_Buffer_Type_U8, dims);
    }
    const bool i8p = i8p_block(ty) > 0;
    if (row_tbl && row_words(ty, dims)) {
        return s.rt.to_device(data, PJRT_Buffer_Type_U32, dims);
    }
    if ((decoded_in_graph(ty) && !i8s && !i8p) || ty == ggml_type_name(type)) {
        if (soa > 0) {
            int  bsz    = 0;
            auto fields = soa_fields(ty, bsz);
            if (!fields.empty() && bsz > 0) {
                const int64_t        B = n / bsz, Bs = B / soa;
                std::vector<uint8_t> out(n);
                const uint8_t *      src = (const uint8_t *) data;
                parallel_slices(soa, 1, [&](int64_t lo, int64_t hi) {
                    for (int64_t sh = lo; sh < hi; sh++) {
                        const uint8_t * sb = src + sh * Bs * bsz;
                        uint8_t *       db = out.data() + sh * Bs * bsz;
                        for (auto [off, len] : fields) {
                            uint8_t * dp = db + off * Bs;
                            for (int64_t b = 0; b < Bs; b++) {
                                memcpy(dp + b * len, sb + b * bsz + off, len);
                            }
                        }
                    }
                });
                return s.rt.to_device(out.data(), pjrt_type(ty), dims, small, axis);
            }
        }
        return s.rt.to_device(data, pjrt_type(ty), dims, small, axis);
    }
    int           B  = i8p ? (int) i8p_block(ty) : ty == "i8s16" ? 16 : 32;
    const int64_t tk = i8p_tk(ty), R = i8p ? i8p_rows(tk, B) : 0;
    const int64_t E_i8p  = i8p && dims.size() == 3 ? dims[0] : 1;
    const int64_t R_tot  = i8p ? dims[dims.size() - 2] : 0;
    const int64_t N      = i8p ? dims[dims.size() - 1] : 0;
    const int64_t K_orig = i8p ? (orig_k > 0 ? orig_k : R_tot / R * tk) : 0;
    int64_t nv = i8s ? n / (4 + B) * B : i8p ? E_i8p * K_orig * N : n;  // an i8s or i8p argument's dims count its bytes
    std::vector<float> f(nv);
    const int64_t blk = ggml_blck_size(type);  // slices of whole blocks: a K-quant's 256 values hold 16 of i8s's blocks
    parallel_slices(nv, std::max<int64_t>(blk, 256), [&](int64_t lo, int64_t hi) {
        const char * src = (const char *) data + ggml_row_size(type, lo);
        if (type == GGML_TYPE_F16) {
            ggml_fp16_to_fp32_row((const ggml_fp16_t *) src, f.data() + lo, hi - lo);
        } else {
            ggml_get_type_traits(type)->to_float(src, f.data() + lo, hi - lo);
        }
    });
    if (i8s ||
        i8p) {  // each block's scale from the file's bytes, then its values divided back to the file's integers, exactly
        std::vector<uint8_t> out(n, 0);
        const uint8_t *      q = (const uint8_t *) data;
        const int64_t        K = i8p ? K_orig : nv / std::max<int64_t>(N, 1), P = i8p ? i8p_plane(tk, B) : 0;
        parallel_slices(nv / B, 16, [&](int64_t lo, int64_t hi) {
            for (int64_t b = lo; b < hi; b++) {
                float sc = 0.0f;
                if (type == GGML_TYPE_Q6_K) {
                    sc = read_fp16((q + b / 16 * 210 + 208)) * (int8_t) q[b / 16 * 210 + 192 + b % 16];
                } else if (type == GGML_TYPE_NVFP4) {
                    sc = ggml_ue4m3_to_fp32(q[b / 4 * 36 + b % 4]);
                } else if (type == GGML_TYPE_Q2_0) {
                    sc = read_fp16((q + b / 2 * 18));
                } else if (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q8_0) {
                    int64_t qb = (B == 16) ? (b / 2) : b;
                    sc         = read_fp16((q + qb * (type == GGML_TYPE_Q4_0 ? 18 : 34)));
                } else {
                    float amax = 0.0f;
                    for (int j = 0; j < B; j++) {
                        amax = std::max(amax, fabsf(f[b * B + j]));
                    }
                    sc = amax / 127.0f;
                }
                auto value = [&](int j) {
                    return (uint8_t) (int8_t) (sc != 0 ? lrintf(f[b * B + j] / sc) : 0);
                };
                if (i8s) {
                    uint8_t * o = out.data() + b * (4 + B);
                    memcpy(o, &sc, 4);
                    for (int j = 0; j < B; j++) {
                        o[4 + j] = value(j);
                    }
                    continue;
                }
                // i8p: weight i's block at k0 goes to its tile's rows, lane i, and its bf16 scale to 2 byte planes
                int64_t   e_id = b * B / (K * N), in_e = b * B % (K * N);
                int64_t   i = in_e / K, k0 = in_e % K, base = k0 / tk * R, r = k0 % tk;
                uint8_t * eout = out.data() + e_id * R_tot * N;
                uint32_t  bits;
                memcpy(&bits, &sc, 4);
                bits += 0x7fffu + ((bits >> 16) & 1u);
                uint16_t bf = (uint16_t) (bits >> 16);
                for (int j = 0; j < B; j++) {
                    eout[(base + r + j) * N + i] = value(j);
                }
                eout[(base + tk + 0 * P + r / B) * N + i] = bf & 255;
                eout[(base + tk + 1 * P + r / B) * N + i] = (bf >> 8) & 255;
            }
        });
        if (i8s && soa > 0) {
            int  bsz    = 0;
            auto fields = soa_fields(ty, bsz);
            if (!fields.empty() && bsz > 0) {
                const int64_t        nblk = n / bsz, Bs = nblk / soa;
                std::vector<uint8_t> packed(n);
                parallel_slices(soa, 1, [&](int64_t lo, int64_t hi) {
                    for (int64_t sh = lo; sh < hi; sh++) {
                        const uint8_t * sb = out.data() + sh * Bs * bsz;
                        uint8_t *       db = packed.data() + sh * Bs * bsz;
                        for (auto [off, len] : fields) {
                            uint8_t * dp = db + off * Bs;
                            for (int64_t bi = 0; bi < Bs; bi++) {
                                memcpy(dp + bi * len, sb + bi * bsz + off, len);
                            }
                        }
                    }
                });
                return s.rt.to_device(packed.data(), PJRT_Buffer_Type_U8, dims, false, axis);
            }
        }
        return s.rt.to_device(out.data(), PJRT_Buffer_Type_U8, dims, false, axis);
    }
    std::vector<ggml_bf16_t> h(n);
    ggml_fp32_to_bf16_row(f.data(), h.data(), n);
    return s.rt.to_device(h.data(), PJRT_Buffer_Type_BF16, dims, false, axis);
}

// the same, counted in s.xfer while calls.jsonl is written
PJRT_Buffer * upload(xla_state &         s,
                     const void *        data,
                     ggml_type           type,
                     const Shape &       dims,
                     const std::string & ty,
                     int                 axis    = -1,
                     int64_t             soa     = 0,
                     bool                row_tbl = false,
                     int64_t             orig_k  = 0) {
    if (!s.calls_log) {
        return convert_and_upload(s, data, type, dims, ty, axis, soa, row_tbl, orig_k);
    }
    const auto    t0   = std::chrono::steady_clock::now();
    PJRT_Buffer * b    = convert_and_upload(s, data, type, dims, ty, axis, soa, row_tbl, orig_k);
    const double  secs = secs_since(t0);
    s.xfer.n++;
    s.xfer.bytes += numel(dims) * ((row_tbl && row_words(ty, dims)) ? 4 : decoded_in_graph(ty) ? 1 : elem_size(ty));
    s.xfer.secs += secs;
    if (secs > s.xfer.slowest) {
        s.xfer.slowest    = secs;
        s.xfer.slowest_of = ty + "[";
        for (size_t i = 0; i < dims.size(); i++) {
            s.xfer.slowest_of += (i ? "," : "") + std::to_string(dims[i]);
        }
        s.xfer.slowest_of += "]";
    }
    return b;
}

// a weight in host memory (record mode, or one llama.cpp keeps on the CPU) on the device, once
PJRT_Buffer * weight_buffer(xla_state &         s,
                            const ggml_tensor * t,
                            const Tensor &      x,
                            const Translator &  tr,
                            int                 axis,
                            int64_t             soa) {
    auto key = std::make_tuple((const void *) t->data, tr.arg_count(x), tr.arg_type(x));
    auto it  = s.weights.find(key);
    if (it != s.weights.end() && !test_weights) {
        return it->second;
    }
    if (it != s.weights.end()) {
        s.rt.free(it->second);
    }
    s.weights[key] =
        upload(s, padded(x, t->data), t->type, tr.arg_dims(x), tr.arg_type(x), axis, soa, x.row_width > 0, t->ne[0]);
    if (x.row_width) {
        std::vector<char>().swap(pad_buf);
    }
    return s.weights[key];
}

// ---- device buffers -------------------------------------------------------------------------------------
// PJRT has no device memory addressed by offset, and ggml's allocator places tensors at offsets in a buffer.
// So a buffer is an address range reserved and never touched (like the RPC backend's remote pointers), and
// the bytes of each base tensor in it, a region, are a PJRT buffer, a host copy, or both. ggml reads and
// writes them through get/set_tensor. A graph uploads a region it takes once, and its results replace their
// regions' device copies, so weights and caches stay on the device and nothing comes back unless ggml reads it.
struct region {
    size_t            size = 0;
    std::vector<char> host;       // ggml's bytes, when held on the host
    PJRT_Buffer * dev = nullptr;  // the device copy, as dev_type (a weight may be bf16 of an f16 or quantized tensor)
    std::string   dev_type;
    Shape         dev_dims;       // the device copy's shape
    int           dev_axis                 = -1;  // and its split over GGML_XLA_TP chips
    size_t        dev_bytes                = 0;   // its size as the host reads it, kept so a call never asks PJRT
    // the tensor and step that made the device copy, for a mismatch's report: kept as is, written out only for one
    const char *  from_kind                = "";
    char          from_name[GGML_MAX_NAME] = { 0 };
    long          from_call                = 0;

    void made_by(const char * kind, const ggml_tensor * t, long call) {
        from_kind = kind;
        memcpy(from_name, t->name, sizeof(from_name));
        from_call = call;
    }

    std::string dev_from() const {
        return std::string(from_kind) + " " + from_name + " in call " + std::to_string(from_call);
    }
};

struct xla_buffer {
    char *                                base = nullptr;
    size_t                                size = 0;
    uint8_t                               fill = 0;  // what a region never written holds: the last clear
    std::map<size_t, region>              regions;   // offset -> region. Regions never overlap
    // a zero-byte tensor shares its offset with the next tensor (e.g. CONCAT), so key its region by tensor pointer
    std::map<const ggml_tensor *, region> empties;
};

void free_dev(region & r) {
    if (r.dev) {
        state().rt.free(r.dev);
    }
    r.dev = nullptr;
}

const ggml_tensor * base_of(const ggml_tensor * t) {
    return t->view_src ? t->view_src : t;
}

// the region of t's base tensor. A new one drops the regions it overlaps, whose tensors the allocator has reused
region & region_of(xla_buffer & b, const ggml_tensor * t, bool * fresh = nullptr) {
    const ggml_tensor * base = base_of(t);
    size_t              off = (char *) base->data - b.base, size = ggml_nbytes(base);
    if (!size) {
        if (fresh) {
            *fresh = false;
        }
        return b.empties[base];
    }
    auto it = b.regions.find(off);
    if (fresh) {
        *fresh = it == b.regions.end() || it->second.size != size;
    }
    if (it != b.regions.end() && it->second.size == size) {
        return it->second;
    }
    auto lo = b.regions.lower_bound(off);
    if (lo != b.regions.begin() && std::prev(lo)->first + std::prev(lo)->second.size > off) {
        --lo;
    }
    while (lo != b.regions.end() && lo->first < off + size) {
        XLA_TRACE("drop region %zu+%zu (device copy from %s) for %s at %zu+%zu\n", lo->first, lo->second.size,
                  lo->second.dev ? lo->second.dev_from().c_str() : "none", base->name, off, size);
        free_dev(lo->second);
        lo = b.regions.erase(lo);
    }
    XLA_TRACE("new region %zu+%zu for %s\n", off, size, base->name);
    region & r = b.regions[off];
    r.size     = size;
    return r;
}

// the region's bytes on the host, from the device copy or the buffer's fill
void ensure_host(xla_buffer & b, region & r, const ggml_tensor * base) {
    if (!r.host.empty() || !r.size) {
        return;
    }
    r.host.resize(r.size);
    if (!r.dev) {
        memset(r.host.data(), b.fill, r.size);
        return;
    }
    if (r.dev_type != ggml_type_name(base->type)) {
        throw std::runtime_error(std::string("read of ") + base->name + ", whose device copy is " + r.dev_type);
    }
    state().rt.to_host(r.dev, r.host.data(), r.size);
}

xla_buffer & ctx(ggml_backend_buffer_t buffer) {
    return *(xla_buffer *) buffer->context;
}

template <typename F> void guarded(const char * what, F f) {
    try {
        f();
    } catch (const std::exception & e) {
        GGML_ABORT("ggml-xla %s: %s", what, e.what());
    }
}

void buf_free(ggml_backend_buffer_t buffer) {
    xla_buffer * b = &ctx(buffer);
    guarded("free", [&] {
        for (auto & kv : b->regions) {
            free_dev(kv.second);
        }
        for (auto & kv : b->empties) {
            free_dev(kv.second);
        }
    });
    munmap(b->base, b->size);
    delete b;
}

void * buf_get_base(ggml_backend_buffer_t buffer) {
    return ctx(buffer).base;
}

void buf_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * t, const void * data, size_t offset, size_t size) {
    guarded("set_tensor", [&] {
        const auto   t0 = std::chrono::steady_clock::now();
        xla_buffer & b  = ctx(buffer);
        XLA_TRACE("set_tensor %s +%zu, %zu bytes\n", t->name, offset, size);
        region & r  = region_of(b, t);
        size_t   at = (char *) t->data - (char *) base_of(t)->data + offset;
        if (at == 0 && size == r.size) {
            r.host.assign((const char *) data, (const char *) data + size);
        } else {
            ensure_host(b, r, base_of(t));
            memcpy(r.host.data() + at, data, size);
        }
        free_dev(r);
        state().t_set += secs_since(t0);
    });
}

void buf_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * t, void * data, size_t offset, size_t size) {
    guarded("get_tensor", [&] {
        const auto   t0 = std::chrono::steady_clock::now();
        xla_buffer & b  = ctx(buffer);
        XLA_TRACE("get_tensor %s +%zu, %zu bytes\n", t->name, offset, size);
        bool     fresh;
        region & r = region_of(b, t, &fresh);
        if (fresh && ggml_backend_buffer_get_usage(buffer) ==
                         GGML_BACKEND_BUFFER_USAGE_COMPUTE) {  // a value used past its subgraph
            GGML_LOG_WARN("ggml-xla: %s is read but no graph returned it\n", t->name);
        }
        size_t at = (char *) t->data - (char *) base_of(t)->data + offset;
        if (r.host.empty() && r.dev && at == 0 && size == r.size && r.dev_type == ggml_type_name(base_of(t)->type)) {
            state().rt.to_host(
                r.dev, data,
                size);  // a whole read (the logits) lands in ggml's memory: no host copy to fill and copy again
        } else {
            ensure_host(b, r, base_of(t));
            memcpy(data, r.host.data() + at, size);
        }
        state().t_get += secs_since(t0);
    });
}

void buf_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * t, uint8_t value, size_t offset, size_t size) {
    guarded("memset_tensor", [&] {
        xla_buffer & b = ctx(buffer);
        region &     r = region_of(b, t);
        ensure_host(b, r, base_of(t));
        memset(r.host.data() + ((char *) t->data - (char *) base_of(t)->data + offset), value, size);
        free_dev(r);
    });
}

void buf_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    guarded("clear", [&] {
        xla_buffer & b = ctx(buffer);
        for (auto & kv : b.regions) {
            free_dev(kv.second);
        }
        for (auto & kv : b.empties) {
            free_dev(kv.second);
        }
        b.regions.clear();
        b.empties.clear();
        b.fill = value;
    });
}

const ggml_backend_buffer_i buffer_i = {
    /* .free_buffer   = */ buf_free,
    /* .get_base      = */ buf_get_base,
    /* .init_tensor   = */ nullptr,
    /* .memset_tensor = */ buf_memset_tensor,
    /* .set_tensor    = */ buf_set_tensor,
    /* .get_tensor    = */ buf_get_tensor,
    /* .set_tensor_2d = */ nullptr,
    /* .get_tensor_2d = */ nullptr,
    /* .cpy_tensor    = */ nullptr,
    /* .clear         = */ buf_clear,
    /* .reset         = */ nullptr,
    /* .set_tensor_n  = */ nullptr,
    /* .get_tensor_n  = */ nullptr,
    /* .cpy_tensor_n  = */ nullptr,
};

const char * buft_get_name(ggml_backend_buffer_type_t) {
    return "XLA";
}

ggml_backend_buffer_t buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    auto * b = new xla_buffer;
    b->size  = size ? size : 1;
    void * p = mmap(nullptr, b->size, PROT_NONE, MAP_PRIVATE | MAP_ANON | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) {
        delete b;
        return nullptr;
    }
    b->base = (char *) p;
    return ggml_backend_buffer_init(buft, buffer_i, b, size);
}

size_t buft_get_alignment(ggml_backend_buffer_type_t) {
    return 128;
}

bool buft_is_host(ggml_backend_buffer_type_t) {
    return false;
}

const ggml_backend_buffer_type_i buft_i = {
    /* .get_name         = */ buft_get_name,
    /* .alloc_buffer     = */ buft_alloc_buffer,
    /* .alloc_buffer_n   = */ nullptr,
    /* .get_alignment    = */ buft_get_alignment,
    /* .get_max_size     = */ nullptr,
    /* .get_alloc_size   = */ nullptr,
    /* .get_alloc_size_n = */ nullptr,
    /* .is_host          = */ buft_is_host,
};

ggml_backend_dev_t xla_dev();

ggml_backend_buffer_type_t xla_buft() {
    static ggml_backend_buffer_type buft = { buft_i, xla_dev(), nullptr };
    return &buft;
}

bool on_device(const ggml_tensor * t) {
    return t->buffer && t->buffer->buft == xla_buft();
}

// GGML_XLA_RECORD: the subgraph in graph_dump's format, then the CPU backend computes it
void write_graph(const graph_view &                     v,
                 ggml_cgraph *                          g,
                 const std::string &                    pre,
                 const std::vector<std::vector<char>> * bytes);

void record(xla_state & s, ggml_cgraph * g) {
    graph_view v;
    for (int i = 0; i < g->n_nodes; i++) {
        v.add(g->nodes[i], true);
    }
    std::string                    pre = s.record_dir + "/split_" + std::to_string(s.n_record++);
    std::vector<std::vector<char>> bytes(v.ts.size());
    for (size_t i = 0; i < v.ts.size(); i++) {  // inputs as they are before the subgraph runs
        if (!v.ts[i].node && v.ts[i].data_len) {
            bytes[i].assign((char *) v.ptr[i]->data, (char *) v.ptr[i]->data + v.ts[i].data_len);
        }
    }
    if (!s.cpu) {  // the registry is in libggml, which loaded this library. A backend links only ggml-base
        auto by_type =
            (ggml_backend_dev_t (*)(enum ggml_backend_dev_type)) dlsym(RTLD_DEFAULT, "ggml_backend_dev_by_type");
        if (!by_type) {
            throw std::runtime_error("GGML_XLA_RECORD: ggml_backend_dev_by_type is not loaded");
        }
        s.cpu = ggml_backend_dev_init(by_type(GGML_BACKEND_DEVICE_TYPE_CPU), nullptr);
    }
    std::map<const ggml_tensor *, size_t> at;
    for (size_t i = 0; i < v.ts.size(); i++) {
        at[v.ptr[i]] = i;
    }
    for (int n = 0; n < g->n_nodes;
         n++) {                     // one node at a time, copied as soon as it runs: later nodes reuse its buffer
        ggml_cgraph one      = *g;  // ggml_graph_view's fields. It isn't exported from ggml-base
        one.size             = 1;
        one.n_nodes          = 1;
        one.n_leafs          = 0;
        one.nodes            = g->nodes + n;
        one.leafs            = nullptr;
        one.grads            = nullptr;
        one.grad_accs        = nullptr;
        one.use_counts       = nullptr;
        one.visited_hash_set = { 0, nullptr, nullptr };
        ggml_backend_graph_compute(s.cpu, &one);
        size_t i = at[g->nodes[n]];
        if (v.ts[i].data_len) {
            bytes[i].assign((char *) v.ptr[i]->data, (char *) v.ptr[i]->data + v.ts[i].data_len);
        }
    }
    write_graph(v, g, pre, &bytes);
}

// a subgraph in graph_dump's format: <pre>.jsonl, <pre>.outputs and, given the bytes, <pre>.bin. Without them it is the
// structure alone (GGML_XLA_DUMP), enough to translate the module again
void write_graph(const graph_view &                     v,
                 ggml_cgraph *                          g,
                 const std::string &                    pre,
                 const std::vector<std::vector<char>> * bytes) {
    FILE * jl  = fopen((pre + ".jsonl").c_str(), "w");
    FILE * bin = bytes ? fopen((pre + ".bin").c_str(), "wb") : nullptr;
    if (!jl || (bytes && !bin)) {
        throw std::runtime_error("cannot write " + pre);
    }
    long off = 0;
    for (size_t i = 0; i < v.ts.size(); i++) {
        const ggml_tensor * t        = v.ptr[i];
        const Tensor &      x        = v.ts[i];
        long                data_off = -1, data_len = bytes ? (long) (*bytes)[i].size() : (long) x.data_len;
        if (bytes && data_len) {
            fwrite((*bytes)[i].data(), 1, data_len, bin);
            data_off = off;
            off += data_len;
        }
        fprintf(jl, "{\"id\":%d,\"node\":%s,\"name\":\"%s\",\"op\":\"%s\",\"type\":\"%s\",\"weight\":%s,", x.id,
                x.node ? "true" : "false", t->name, ggml_op_desc(t), ggml_type_name(t->type),
                x.weight ? "true" : "false");
        fprintf(jl, "\"ne\":[%lld,%lld,%lld,%lld],\"nb\":[%zu,%zu,%zu,%zu],\"op_params\":[", (long long) t->ne[0],
                (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3], t->nb[0], t->nb[1], t->nb[2],
                t->nb[3]);
        for (int j = 0; j < 16; j++) {
            fprintf(jl, "%s%d", j ? "," : "", t->op_params[j]);
        }
        fprintf(jl, "],\"srcs\":[");
        for (int j = 0; j < 10; j++) {
            fprintf(jl, "%s%d", j ? "," : "", x.src[j]);
        }
        fprintf(jl, "],\"view_src\":%d,\"view_offs\":%zu,\"data_off\":%ld,\"data_len\":%ld}\n", x.view_src,
                t->view_offs, data_off, data_len);
    }
    fclose(jl);
    if (bin) {
        fclose(bin);
    }
    std::vector<ggml_tensor *> outs = subgraph_outputs(g);
    FILE *                     o    = fopen((pre + ".outputs").c_str(), "w");
    for (auto * t : outs) {
        fprintf(o, "%d %s\n", v.id(t), t->name);
    }
    fclose(o);
}

// a translated subgraph's module, all but its executable. The translator's tensors take their ggml names as labels
static xla_state::module make_module(Translator &                       tr,
                                     const std::vector<ggml_tensor *> & ptr,
                                     const std::vector<int> &           out_ids,
                                     std::string &                      mlir) {
    xla_state::module m;
    for (size_t i = 0; i < tr.ts.size(); i++) {
        tr.ts[i].name = ptr[i]->name;
    }
    mlir = tr.run(out_ids, m.args, m.results);
    for (int id : m.args) {
        m.arg_dims.push_back(tr.arg_dims(tr.ts[id])), m.arg_axes.push_back(tr.split_axis(id)),
            m.arg_row_width.push_back(tr.ts[id].row_width), m.arg_soa.push_back(tr.soa_shards(tr.ts[id]));
    }
    m.result_dims = tr.result_dims;
    m.result_axes = tr.result_axes;
    m.n_dyn       = tr.n_dyn;
    return m;
}

// a decode step crossing into a new KV bucket loaded (or compiled) that bucket's module mid-decode (0.16-0.18 s
// a crossing from the cache, 0.72 ms a token over 1024 tokens). With a decode step's first module, every later bucket
// its cache slab reaches is made and loaded now: the same graph widened to each, keyed as that step will key it.
// GGML_XLA_PRELOAD=0 turns it off, for a benchmark whose timed window would hold the loads
const bool preload_on = !getenv("GGML_XLA_PRELOAD") || atoi(getenv("GGML_XLA_PRELOAD"));

static void preload_kv_buckets(xla_state &                        s,
                               ggml_cgraph *                      g,
                               const std::vector<ggml_tensor *> & outs,
                               int64_t                            from,
                               int                                order) {
    const auto t0 = std::chrono::steady_clock::now();
    int        n  = 0;
    for (int64_t B = kv_bucket(from + 1, kv_buckets);; B = kv_bucket(B + 1, kv_buckets)) {
        graph_view v;
        for (int i = 0; i < g->n_nodes; i++) {
            v.add(g->nodes[i], true);
        }
        if (once_on) {
            decode_once(v.ts, once_mode);
        }
        bucket_kv(v.ts, kv_buckets, B);
        if (decode_kv_width(v.ts) != B) {
            break;  // past the cache slab
        }
        if (lift_on) {
            lift_offsets(v.ts);
        }
        std::vector<int> ids;
        for (auto * t : outs) {
            ids.push_back(v.id(t));
        }
        std::string key = v.key(ids) + (order < 0 ? "" : "|strided " + std::to_string(order));  // as compute's
        if (s.modules.count(key)) {
            continue;
        }
        Translator tr;
        tr.wdtype        = wdtype;
        tr.live_cache    = true;
        tr.strided_order = order;
        tr.ts            = std::move(v.ts);
        std::string       mlir;
        xla_state::module m = make_module(tr, v.ptr, ids, mlir);
        if (const char * dir = getenv("GGML_XLA_DUMP")) {  // beside the compiled modules, named for its bucket
            if (FILE * f = fopen((std::string(dir) + "/preload_" + std::to_string(B) + ".mlir").c_str(), "w")) {
                fwrite(mlir.data(), 1, mlir.size(), f);
                fclose(f);
            }
        }
        m.exe   = load_or_compile(s, mlir);
        m.n_out = s.rt.num_outputs(m.exe);
        s.modules.emplace(key, m);
        s.n_compiles++;
        n++;
    }
    double secs = secs_since(t0);
    s.t_compile += secs;
    fprintf(stderr, "ggml-xla: preloaded %d kv buckets past %lld cells in %.2f s\n", n, (long long) from, secs);
}

// GGML_XLA_KVU_STRIDE=2 (the default): whether every attention's kv_rows follows the decode order, checked on its host copy
// as strided_check checks it on the device (stream 1's leading cells numbered as their columns are the prompt's P.
// then P + u * ns + s for u under U), so each module specializes on one path instead of branching
// compile). U uses the unpadded column count, at most the device's, so a yes here is a yes there. -1: not checked
static int strided_order(ggml_cgraph * g) {
    if (Translator::kvu_stride() != 2) {
        return -1;
    }
    int ok = -1;
    for (int i = 0; i < g->n_nodes; i++) {
        const ggml_tensor * fa = g->nodes[i];
        const ggml_tensor * kr = fa->op == GGML_OP_FLASH_ATTN_EXT ? fa->src[5] : nullptr;
        if (!kr || kr->type != GGML_TYPE_I32 || !kr->buffer || !ggml_is_contiguous(kr)) {
            continue;
        }
        const int64_t       nc = kr->ne[0], ns = kr->ne[1];
        const ggml_tensor * k  = fa->src[1];
        const int64_t       rl = k->ne[0] * k->ne[2], T = rl ? ggml_nelements(base_of(k)) / rl : 0,
                            U = std::min(nc, T / std::max<int64_t>(ns, 1));
        if (ns < 2 || U < 1) {
            return 0;
        }
        std::vector<int32_t> r(nc * ns);
        if (ggml_backend_buffer_is_host(kr->buffer)) {
            memcpy(r.data(), kr->data, r.size() * 4);
        } else {
            xla_buffer & b   = ctx(kr->buffer);
            region &     reg = region_of(b, kr);
            ensure_host(b, reg, base_of(kr));
            memcpy(r.data(), reg.host.data() + ((char *) kr->data - (char *) base_of(kr)->data), r.size() * 4);
        }
        int64_t P = nc;
        for (int64_t j = 0; j < nc; j++) {
            if (r[nc + j] != j) {
                P = j;
                break;
            }
        }
        for (int64_t st = 0; st < ns; st++) {
            for (int64_t j = 0; j < nc; j++) {
                const int64_t v = r[st * nc + j], want = j < P ? j : P + (j - P) * ns + st;
                if (v >= 0 && (v != want || j - P >= U)) {
                    return 0;
                }
            }
        }
        ok = 1;
    }
    return ok;
}

// GGML_XLA_WRITE_RUNS=1: the length L of the runs of consecutive cells every SET_ROWS
// index in g writes, read from the host's copy of the index. 0 when they don't all split into equal runs (L >= 2).
// In the key: the cache write is then one index a run, not one a row
int64_t write_run(ggml_cgraph * g) {
    static const bool on = getenv("GGML_XLA_WRITE_RUNS") && atoi(getenv("GGML_XLA_WRITE_RUNS"));
    int64_t           L  = 0;
    for (int i = 0; on && i < g->n_nodes; i++) {
        const ggml_tensor * sr = g->nodes[i];
        const ggml_tensor * ix = sr->op == GGML_OP_SET_ROWS ? sr->src[1] : nullptr;
        if (!ix) {
            continue;
        }
        const int64_t n = ggml_nelements(ix);
        if ((ix->type != GGML_TYPE_I64 && ix->type != GGML_TYPE_I32) || !ix->buffer || !ggml_is_contiguous(ix) ||
            n < 2) {
            return 0;
        }
        std::vector<char> raw(ggml_nbytes(ix));
        if (ggml_backend_buffer_is_host(ix->buffer)) {
            memcpy(raw.data(), ix->data, raw.size());
        } else {
            xla_buffer & b   = ctx(ix->buffer);
            region &     reg = region_of(b, ix);
            ensure_host(b, reg, base_of(ix));
            memcpy(raw.data(), reg.host.data() + ((char *) ix->data - (char *) base_of(ix)->data), raw.size());
        }
        auto at = [&](int64_t j) -> int64_t {
            return ix->type == GGML_TYPE_I64 ? ((const int64_t *) raw.data())[j] : ((const int32_t *) raw.data())[j];
        };
        int64_t l = 1;
        while (l < n && at(l) == at(0) + l) {
            l++;
        }
        if (l < 2 || n % l || (L && l != L)) {
            return 0;
        }
        for (int64_t j = 0; j < n; j++) {
            if (j % l && at(j) != at(j - 1) + 1) {
                return 0;
            }
        }
        L = l;
    }
    return L;
}

ggml_status compute(xla_state &                        s,
                    ggml_cgraph *                      g,
                    const std::vector<ggml_tensor *> * forced_outs = nullptr,
                    bool                               defer_exec  = false) {
    if (!s.record_dir.empty()) {
        record(s, g);
        return GGML_STATUS_SUCCESS;
    }
    const auto t_call = std::chrono::steady_clock::now();
    if (s.seen.size() > 1024) {
        s.seen.clear();  // graphs llama.cpp has rebuilt leave theirs behind
    }
    seen_graph &      sg       = s.seen[{ g->nodes, g->n_nodes }];
    static const bool reuse_on = !getenv("GGML_XLA_NO_REUSE");  // every call prepared from scratch, to compare
    const int         order    = strided_order(g);  // in the key: the order chooses the module's attention path
    const int64_t     run      = write_run(g);      // in the key too: the run length shapes the cache write
    const bool reuse = reuse_on && !trace_on && same_graph(sg, g) && sg.strided_order == order && sg.write_run == run;
    sg.ready         = false;
    if (!reuse) {
        sg.outs   = forced_outs ? *forced_outs : subgraph_outputs(g);
        sg.writes = false;
        for (int i = 0; i < g->n_nodes; i++) {
            sg.writes |= g->nodes[i]->view_src && !is_view_op(g->nodes[i]);
        }
    }
    if (sg.outs.empty() && !sg.writes) {
        return GGML_STATUS_SUCCESS;
    }
    if (s.calls_log && !s.profiling && s.n_calls + 1 == s.prof_a) {
        s.profiling = s.rt.prof_start();
    }
    const double prep0 = s.t_translate + s.t_compile, up0 = s.t_upload, exec0 = s.t_exec, down0 = s.t_download;
    auto         t0 = t_call;
    Translator   tr;
    tr.wdtype            = wdtype;
    tr.live_cache        = true;
    tr.strided_order     = order;
    tr.write_run         = run;
    int64_t decode_width = 0;  // a decode step's bucketed attention width, its later buckets loaded with its module
    if (reuse) {
        s.n_reused++;
    } else {
        graph_view v;
        v.reserve(sg.ts.capacity());  // the last call's size: a step's subgraph is the same size again
        for (int i = 0; i < g->n_nodes; i++) {
            v.add(g->nodes[i], true);
        }
        if (trace_on) {
            for (int i = 0; i < g->n_nodes; i++) {
                XLA_TRACE("call %ld node %d %s (%s)%s\n", s.n_calls + 1, i, g->nodes[i]->name,
                          ggml_op_desc(g->nodes[i]), v.ts[v.id(g->nodes[i])].node ? "" : " LISTED AS A SOURCE FIRST");
            }
        }
        if (once_on) {
            decode_once(v.ts, once_mode);  // before the key: a weight's argument type is in it
        }
        if (kv_buckets > 0) {
            bucket_kv(v.ts, kv_buckets);
        }
        decode_width = kv_buckets > 0 ? decode_kv_width(v.ts) : 0;
        sg.offsets.clear();
        if (lift_on) {
            sg.offsets = lift_offsets(v.ts);
        }
        sg.out_ids.clear();
        for (auto * t : sg.outs) {
            sg.out_ids.push_back(v.id(t));
        }
        sg.key           = v.key(sg.out_ids) + (order < 0 ? "" : "|strided " + std::to_string(order)) +
                           (run ? "|runs " + std::to_string(run) : "");
        sg.strided_order = order;
        sg.write_run     = run;
        sg.ts            = std::move(v.ts);
        sg.ptr           = std::move(v.ptr);
        sg.nodes.assign(g->nodes, g->nodes + g->n_nodes);
        sg.snaps.resize(reuse_on ? sg.ptr.size() : 0);
        for (size_t i = 0; i < sg.snaps.size(); i++) {
            snap_of(sg.snaps[i], sg.ptr[i]);
        }
    }
    tr.ts.swap(sg.ts);  // lent to the call, back at its end
    const std::vector<int64_t> & offsets = sg.offsets;
    auto                         it      = s.modules.find(sg.key);
    s.t_translate += secs_since(t0);
    const bool compiling = it == s.modules.end();
    if (compiling) {
        t0 = std::chrono::steady_clock::now();
        std::string       mlir;
        xla_state::module m = make_module(tr, sg.ptr, sg.out_ids, mlir);
        s.t_translate += secs_since(t0);
        if (order >= 0) {  // encode selected attention path in module key
            fprintf(stderr, "ggml-xla: module %ld (%d nodes) kv_rows order %s\n", (long) s.n_compiles, g->n_nodes,
                    order ? "held: strided" : "broken: gather");
        }
        if (const char * dir =
                getenv("GGML_XLA_DUMP")) {  // each compiled module's StableHLO and its graph, numbered in compile order
            std::string pre = std::string(dir) + "/module_" + std::to_string(s.n_compiles) + "_" +
                              std::to_string(g->n_nodes) + "nodes";
            mkdir(dir, 0755);  // ensure profile output directory exists
            graph_view raw;    // as ggml handed it: the translator's own passes run again on the dump
            for (int i = 0; i < g->n_nodes; i++) {
                raw.add(g->nodes[i], true);
            }
            write_graph(raw, g, pre, nullptr);
            std::string path = pre + ".mlir";
            if (FILE * f = fopen(path.c_str(), "w")) {
                fwrite(mlir.data(), 1, mlir.size(), f);
                fclose(f);
            }
        }
        static const int max_loaded = getenv("GGML_XLA_MAX_LOADED") ? atoi(getenv("GGML_XLA_MAX_LOADED")) : 0;
        if (max_loaded > 0 && (int) s.by_text.size() >= max_loaded) {
            for (auto & kv : s.by_text) {
                s.rt.free_exe(kv.second);
            }
            s.by_text.clear();
            s.modules.clear();
        }
        t0      = std::chrono::steady_clock::now();
        m.exe   = load_or_compile(s, mlir);
        m.n_out = s.rt.num_outputs(m.exe);
        it      = s.modules.emplace(sg.key, m).first;
#if defined(__GLIBC__)
        malloc_trim(
            0);  // a compile's freed temporaries back to the OS, or each compile raises the host's resident memory
#endif
        s.n_compiles++;
        s.t_compile += secs_since(t0);
        if (decode_width && preload_on) {
            preload_kv_buckets(s, g, sg.outs, decode_width, order);  // std::map: `it` stays valid
        }
    }
    const std::vector<int> & args    = it->second.args;
    const std::vector<int> & results = it->second.results;
    // ensure row tables are widened even when reusing a preloaded bucket module
    // table went up as raw blocks against a module that takes widened rows
    for (size_t i = 0; i < args.size(); i++) {
        tr.ts[args[i]].row_width = it->second.arg_row_width[i];
    }

    t0 = std::chrono::steady_clock::now();
    std::vector<PJRT_Buffer *> bufs, temp;
    for (size_t i = 0; i < args.size(); i++) {
        int                 id   = args[i];
        const Tensor &      x    = tr.ts[id];
        const ggml_tensor * t    = sg.ptr[id];
        const Shape &       dims = it->second.arg_dims[i];
        if (on_device(t)) {  // a region uploads once. A graph's result is already there
            xla_buffer & b    = ctx(t->buffer);
            region &     r    = region_of(b, t);
            std::string  ty   = tr.arg_type(x);
            size_t       want = decoded_in_graph(ty) ? tr.arg_count(x) : tr.arg_count(x) * elem_size(ty);
            if (r.dev && r.dev_bytes != want) {
                GGML_LOG_ERROR(
                    "ggml-xla: argument %s (%s, region at %zu of %zu bytes) needs %zu bytes, its device copy has %zu, "
                    "made by %s\n",
                    t->name, ggml_op_desc(t), (size_t) ((char *) base_of(t)->data - b.base), r.size, want, r.dev_bytes,
                    r.dev_from().c_str());
                if (r.host.empty()) {
                    throw std::runtime_error(std::string("no host copy of ") + t->name + " to upload again");
                }
                free_dev(r);
            }
            const int axis = it->second.arg_axes[i];
            if (r.dev && r.dev_type == ty &&
                (r.dev_dims != dims ||
                 r.dev_axis !=
                     axis)) {  // another tensor's shape (or split) over the same bytes: same bytes, re-declared
                XLA_TRACE("call %ld arg %s: device copy reshaped on the host\n", s.n_calls + 1, t->name);
                ensure_host(b, r, t);
                free_dev(r);
            }
            if (!r.dev || r.dev_type != ty) {
                ensure_host(b, r, t);
                free_dev(r);
                r.dev       = upload(s, padded(x, r.host.data()), t->type, dims, ty, axis, it->second.arg_soa[i],
                                     x.row_width > 0, t->ne[0]);
                r.dev_type  = ty;
                r.dev_dims  = dims;
                r.dev_axis  = axis;
                r.dev_bytes = want;
                r.made_by("upload of", t, s.n_calls + 1);
                if (x.weight) {
                    std::vector<char>().swap(r.host);  // a weight lives on the device only
                }
                if (x.row_width) {
                    std::vector<char>().swap(pad_buf);  // its widened rows too (1.3 GB in E2B)
                }
            }
            XLA_TRACE("call %ld arg %zu %s%s: region %zu+%zu, device copy from %s\n", s.n_calls + 1, bufs.size(),
                      t->name, x.node ? " (a node of this graph)" : "", (size_t) ((char *) base_of(t)->data - b.base),
                      r.size, r.dev_from().c_str());
            bufs.push_back(r.dev);
        } else if (
            x.weight) {  // the module fixes the argument's count and type, so its data alone finds the device copy
            auto & w = it->second.weight_of;
            if (w.size() != args.size()) {
                w.assign(args.size(), { nullptr, nullptr });
            }
            if (w[i].first != t->data || test_weights) {
                w[i] = { t->data, weight_buffer(s, t, x, tr, it->second.arg_axes[i], it->second.arg_soa[i]) };
            }
            bufs.push_back(w[i].second);
        } else {
            XLA_TRACE("call %ld arg %zu %s (%s) from %s memory, uploaded\n", s.n_calls + 1, bufs.size(), t->name,
                      ggml_op_desc(t), t->buffer ? ggml_backend_buffer_name(t->buffer) : "unowned");
            temp.push_back(upload(s, padded(x, t->data), t->type, dims, tr.arg_type(x), it->second.arg_axes[i],
                                  it->second.arg_soa[i], x.row_width > 0, t->ne[0]));
            bufs.push_back(temp.back());
        }
    }
    if (it->second.n_dyn) {  // this call's starts of the lifted views, in rows (cached across all layers of a step)
        if ((int) offsets.size() != it->second.n_dyn) {
            throw std::runtime_error("lifted offsets differ from the module's");
        }
        auto oit = s.offsets_cache.find(offsets);
        if (oit == s.offsets_cache.end()) {
            if (s.offsets_cache.size() >= 256) {
                for (auto & kv : s.offsets_cache) {
                    s.rt.free(kv.second);
                }
                s.offsets_cache.clear();
            }
            PJRT_Buffer * ob = s.rt.to_device(offsets.data(), PJRT_Buffer_Type_S64, { (int64_t) offsets.size() }, true);
            oit              = s.offsets_cache.emplace(offsets, ob).first;
        }
        bufs.push_back(oit->second);
    }
    s.t_upload += secs_since(t0);

    t0 = std::chrono::steady_clock::now();
    std::vector<PJRT_Buffer *> res;
    try {
        res = s.rt.execute(it->second.exe, bufs, it->second.n_out, &it->second.result_axes,
                           defer_exec ? &s.pending_events : nullptr);
    } catch (const std::exception &) {
        for (size_t i = 0; i < args.size(); i++) {
            const ggml_tensor * t = sg.ptr[args[i]];
            GGML_LOG_ERROR("ggml-xla:   arg %zu %s (%s %s, %s) wants %lld, has %zu bytes\n", i, t->name,
                           ggml_op_desc(t), ggml_type_name(t->type),
                           on_device(t)          ? "device" :
                           tr.ts[args[i]].weight ? "weight" :
                                                   "temp",
                           (long long) tr.arg_count(tr.ts[args[i]]), s.rt.host_size(bufs[i]));
        }
        throw;
    }
    s.t_exec += secs_since(t0);

    t0 = std::chrono::steady_clock::now();
    if (res.size() != results.size()) {
        throw std::runtime_error("the module returned a different number of results");
    }
    const bool check         = !it->second.sizes_checked || trace_on;
    it->second.sizes_checked = true;
    std::vector<PJRT_Event *> prefetch;
    for (size_t i = 0; i < res.size(); i++) {
        ggml_tensor * t    = sg.ptr[results[i]];
        size_t        want = ggml_nbytes(t), got = check ? s.rt.host_size(res[i]) : want;
        if (want != got) {
            throw std::runtime_error(std::string("result ") + t->name + ": " + std::to_string(got) +
                                     " bytes, ggml has " + std::to_string(want));
        }
        XLA_TRACE("call %ld result %zu -> %s (%s%s), %zu bytes\n", s.n_calls + 1, i, t->name, ggml_op_desc(t),
                  t->view_src ? ", a view" : "", got);
        if (on_device(t)) {  // the result is the tensor's new device copy. The host sees it only if ggml reads it
            region & r = region_of(ctx(t->buffer), t);
            free_dev(r);     // PJRT ref-counts in-flight buffers, so releasing immediately frees HBM per layer at B=256
            r.dev       = res[i];
            r.dev_type  = ggml_type_name(t->type);
            r.dev_dims  = it->second.result_dims[i];
            r.dev_axis  = i < it->second.result_axes.size() ? it->second.result_axes[i] : -1;
            r.dev_bytes = got;
            r.made_by(t->view_src ? "result (a view)" : "result", t, s.n_calls + 1);
            std::vector<char>().swap(r.host);
            // a small output ggml will read (a backend sampler's token, one a sequence) comes down with the others in
            // batch device-to-host waits to avoid per-sequence synchronization overhead
            if ((t->flags & GGML_TENSOR_FLAG_OUTPUT) && !t->view_src && want == r.size && want <= (1 << 20)) {
                r.host.resize(r.size);
                prefetch.push_back(s.rt.to_host_async(r.dev, r.host.data(), r.size));
            }
        } else {
            s.rt.to_host(res[i], t->data, want);
            s.rt.free(res[i]);
        }
    }
    for (auto * ev : prefetch) {
        s.rt.await(ev, "small output copy done");
    }
    for (auto * b : temp) {
        s.rt.free(b);
    }
    s.t_download += secs_since(t0);
    tr.ts.swap(sg.ts);
    sg.ready = !compiling;  // a call that compiled builds its view again next time, from tensors run() never saw
    s.n_calls++;
    if (s.calls_log) {      // host time per phase. Exec is the host waiting on the device
        size_t free_b, total_b;
        s.rt.memory(free_b, total_b);
        fprintf(s.calls_log,
                "{\"call\": %ld, \"start_us\": %.0f, \"nodes\": %d, \"args\": %zu, \"compiled\": %ld, \"reused\": %ld, "
                "\"prep_us\": %.0f, "
                "\"upload_us\": %.0f, \"exec_us\": %.0f, \"download_us\": %.0f, \"get_us\": %.0f, \"set_us\": %.0f, "
                "\"device_used\": %zu, "
                "\"host_rss\": %zu, \"xfer_n\": %ld, \"xfer_bytes\": %zu, \"xfer_us\": %.0f, \"xfer_slowest_us\": "
                "%.0f, \"xfer_slowest\": \"%s\"}\n",
                s.n_calls, std::chrono::duration<double, std::micro>(t_call - t_process).count(), g->n_nodes,
                args.size(), s.n_compiles, s.n_reused, (s.t_translate + s.t_compile - prep0) * 1e6,
                (s.t_upload - up0) * 1e6, (s.t_exec - exec0) * 1e6, (s.t_download - down0) * 1e6,
                (s.t_get - s.get_logged) * 1e6, (s.t_set - s.set_logged) * 1e6, total_b - free_b, host_rss(), s.xfer.n,
                s.xfer.bytes, s.xfer.secs * 1e6, s.xfer.slowest * 1e6, s.xfer.slowest_of.c_str());
        s.xfer       = {};
        s.get_logged = s.t_get;  // get_us and set_us: ggml's reads and writes since the previous call's line
        s.set_logged = s.t_set;
        fflush(s.calls_log);     // a run the host kills for its memory still leaves every call it made
        if (s.profiling && s.n_calls == s.prof_b) {
            s.profiling        = false;
            std::string xspace = s.rt.prof_stop();
            std::string path =
                s.prof_dir + "/xspace_" + std::to_string(s.prof_a) + "_" + std::to_string(s.prof_b) + ".pb";
            if (FILE * f = fopen(path.c_str(), "wb")) {
                fwrite(xspace.data(), 1, xspace.size(), f);
                fclose(f);
            }
            fflush(s.calls_log);
        }
    }
    if (s.stats) {
        fprintf(
            stderr,
            "ggml-xla: call %ld, %d nodes, %zu outputs, %zu args, %ld compiles (%ld from the cache, %ld shared), %ld "
            "reused; s so far: translate %.2f compile %.2f upload %.2f exec %.2f download %.2f\n",
            s.n_calls, g->n_nodes, results.size(), args.size(), s.n_compiles, s.n_cached, s.n_shared, s.n_reused,
            s.t_translate, s.t_compile, s.t_upload, s.t_exec, s.t_download);
    }
    return GGML_STATUS_SUCCESS;
}

// ---- backend --------------------------------------------------------------------------------------------
const char * backend_get_name(ggml_backend_t) {
    return "XLA";
}

void backend_free(ggml_backend_t backend) {
    delete backend;
}

static std::vector<int> layer_cuts(const ggml_cgraph * g) {
    std::map<int, int> first_layer;
    int                tail_start = -1;
    for (int i = 0; i < g->n_nodes; i++) {
        const ggml_tensor * nd = g->nodes[i];
        for (int k = 0; k < GGML_MAX_SRC; k++) {
            const ggml_tensor * src = nd->src[k];
            if (!src) {
                continue;
            }
            const char * nm = base_of(src)->name;
            int          L  = -1;
            if (nm && sscanf(nm, "blk.%d.", &L) == 1 && L >= 0) {
                if (!first_layer.count(L)) {
                    int st =
                        (i > 0 && (g->nodes[i - 1]->op == GGML_OP_RMS_NORM || g->nodes[i - 1]->op == GGML_OP_NORM)) ?
                            i - 1 :
                            i;
                    first_layer[L] = st;
                }
            } else if (tail_start < 0 && !first_layer.empty() && nm &&
                       (strncmp(nm, "output_norm.", 12) == 0 || strncmp(nm, "output.", 7) == 0)) {
                tail_start =
                    (i > 0 && (g->nodes[i - 1]->op == GGML_OP_RMS_NORM || g->nodes[i - 1]->op == GGML_OP_NORM)) ?
                        i - 1 :
                        i;
            }
        }
    }
    std::vector<int> cuts{ 0 };
    for (auto & [L, pos] : first_layer) {
        if (pos > cuts.back() && pos < g->n_nodes) {
            cuts.push_back(pos);
        }
    }
    if (tail_start > cuts.back() && tail_start < g->n_nodes) {
        cuts.push_back(tail_start);
    }
    cuts.push_back(g->n_nodes);
    return cuts;
}

ggml_status backend_graph_compute(ggml_backend_t, ggml_cgraph * g) {
    try {
        static const bool by_layer =
            getenv("GGML_XLA_BY_LAYER") ? atoi(getenv("GGML_XLA_BY_LAYER")) != 0 : is_tpu_plugin();
        if (by_layer && g->n_nodes > 16) {
            std::vector<int> cuts = layer_cuts(g);
            if (cuts.size() > 2) {
                std::vector<ggml_tensor *>                    full_outs = subgraph_outputs(g);
                std::unordered_set<const ggml_tensor *>       full_set(full_outs.begin(), full_outs.end());
                const int                                     n_chunks = (int) cuts.size() - 1;
                std::vector<std::unordered_set<const void *>> future_reads(n_chunks);
                std::unordered_set<const void *>              needed;
                for (int c = n_chunks - 1; c >= 0; c--) {
                    future_reads[c] = needed;
                    for (int i = cuts[c]; i < cuts[c + 1]; i++) {
                        const ggml_tensor * nd = g->nodes[i];
                        if (nd->view_src) {
                            needed.insert(base_of(nd->view_src)->data);
                        }
                        for (int k = 0; k < GGML_MAX_SRC; k++) {
                            if (nd->src[k]) {
                                needed.insert(base_of(nd->src[k])->data);
                            }
                        }
                    }
                }
                for (int c = 0; c < n_chunks; c++) {
                    const int                        i0 = cuts[c], i1 = cuts[c + 1];
                    std::vector<ggml_tensor *>       outs;
                    std::unordered_set<const void *> seen_base;
                    for (int i = i1 - 1; i >= i0; i--) {
                        ggml_tensor * nd = g->nodes[i];
                        if (is_view_op(nd) && !full_set.count(nd)) {
                            continue;
                        }
                        const void * b       = base_of(nd)->data;
                        const bool   is_last = !seen_base.count(b);
                        if (!is_view_op(nd)) {
                            seen_base.insert(b);
                        }
                        if (full_set.count(nd) || (is_last && future_reads[c].count(b))) {
                            outs.push_back(nd);
                        }
                    }
                    std::reverse(outs.begin(), outs.end());
                    ggml_cgraph sub = *g;
                    sub.nodes       = g->nodes + i0;
                    sub.n_nodes     = i1 - i0;
                    ggml_status st  = compute(state(), &sub, &outs, /*defer_exec=*/c + 1 < n_chunks);
                    if (st != GGML_STATUS_SUCCESS) {
                        flush_pending(state());
                        return st;
                    }
                }
                flush_pending(state());
                return GGML_STATUS_SUCCESS;
            }
        }
        static const int max_nodes = getenv("GGML_XLA_MAX_NODES") ? atoi(getenv("GGML_XLA_MAX_NODES")) : 0;
        if (max_nodes > 0 && g->n_nodes > max_nodes) {
            for (int i = 0; i < g->n_nodes;) {
                int j = std::min(i + max_nodes, g->n_nodes);
                while (j < g->n_nodes && is_view_op(g->nodes[j])) {
                    j++;
                }
                ggml_cgraph sub = *g;
                sub.nodes       = g->nodes + i;
                sub.n_nodes     = j - i;
                ggml_status st  = compute(state(), &sub);
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }
                i = j;
            }
            return GGML_STATUS_SUCCESS;
        }
        return compute(state(), g);
    } catch (const std::exception & e) {
        GGML_LOG_ERROR("ggml-xla: %s\n", e.what());
        return GGML_STATUS_FAILED;
    }
}

const ggml_backend_i backend_i = {
    /* .get_name            = */ backend_get_name,
    /* .free                = */ backend_free,
    /* .set_tensor_async    = */ nullptr,
    /* .get_tensor_async    = */ nullptr,
    /* .set_tensor_2d_async = */ nullptr,
    /* .get_tensor_2d_async = */ nullptr,
    /* .cpy_tensor_async    = */ nullptr,
    /* .synchronize         = */ nullptr,
    /* .graph_plan_create   = */ nullptr,
    /* .graph_plan_free     = */ nullptr,
    /* .graph_plan_update   = */ nullptr,
    /* .graph_plan_compute  = */ nullptr,
    /* .graph_compute       = */ backend_graph_compute,
    /* .event_record        = */ nullptr,
    /* .event_wait          = */ nullptr,
    /* .graph_optimize      = */ nullptr,
};

ggml_guid_t backend_guid() {
    static ggml_guid guid = { 0x58, 0x4c, 0x41, 0x2d, 0x67, 0x67, 0x6d, 0x6c,
                              0x2d, 0x70, 0x6a, 0x72, 0x74, 0x2d, 0x30, 0x31 };
    return &guid;
}

// ---- device ---------------------------------------------------------------------------------------------

const char * dev_get_name(ggml_backend_dev_t) {
    return "XLA";
}

const char * dev_get_description(ggml_backend_dev_t) {
    return state().record_dir.empty() ? "XLA via PJRT" : "XLA (recording on CPU)";
}

bool recording() {
    return !state().record_dir.empty();
}

void dev_get_memory(ggml_backend_dev_t, size_t * free, size_t * total) {
    *free = *total = 0;
    if (!recording()) {
        state().rt.memory(*free, *total);
    }
}

// with a plugin, a device with its own memory that layers are offloaded to. Recording, an accelerator over host memory
enum ggml_backend_dev_type dev_get_type(ggml_backend_dev_t) {
    // GGML_XLA_RECORD_AS_GPU: layers assigned to this device while recording, as on a TPU (llama.cpp's fused-op probes
    // then choose what they choose there, such as FA over kv_rows with -kvu)
    return recording() && !getenv("GGML_XLA_RECORD_AS_GPU") ? GGML_BACKEND_DEVICE_TYPE_ACCEL :
                                                              GGML_BACKEND_DEVICE_TYPE_GPU;
}

void dev_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    props->name        = dev_get_name(dev);
    props->description = dev_get_description(dev);
    props->type        = dev_get_type(dev);
    dev_get_memory(dev, &props->memory_free, &props->memory_total);
    bool host   = recording();
    props->caps = {
        /* async */ false,       /* host_buffer */ false,          /* buffer_from_host_ptr */ host,
        /* events */ false,
        /* mmap_support */ host, /* fast_async_host_input */ false
    };
}

ggml_backend_t dev_init_backend(ggml_backend_dev_t dev, const char *) {
    return new ggml_backend{ backend_guid(), backend_i, dev, nullptr };
}

ggml_backend_buffer_type_t dev_get_buffer_type(ggml_backend_dev_t) {
    return recording() ? ggml_backend_cpu_buffer_type() : xla_buft();
}

ggml_backend_buffer_t dev_buffer_from_host_ptr(ggml_backend_dev_t, void * ptr, size_t size, size_t) {
    return ggml_backend_cpu_buffer_from_ptr(ptr, size);
}

bool type_ok(const ggml_tensor * t) {
    switch (t->type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_I32:
        case GGML_TYPE_I64:
            return true;
        default:
            return is_weight(t) && ggml_get_type_traits(t->type)->to_float !=
                                       nullptr;  // weights: K-quants in the graph, others on the host
    }
}

// the ops ggml_stablehlo.h translates, with the limits it checks (it exits on anything else)
bool dev_supports_op(ggml_backend_dev_t, const ggml_tensor * op) {
    if (!type_ok(op)) {
        return false;
    }
    // GGML_XLA_HOST_TABLES (default 1): a lookup from a weight table in host memory runs on the CPU, as with CUDA,
    // which can't read host buffers: only the gathered rows reach the device, never the whole table
    static const bool host_tables = !getenv("GGML_XLA_HOST_TABLES") || atoi(getenv("GGML_XLA_HOST_TABLES"));
    if (host_tables && op->op == GGML_OP_GET_ROWS && op->src[0]->buffer &&
        ggml_backend_buffer_is_host(op->src[0]->buffer) && is_weight(op->src[0])) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (op->src[i] && !type_ok(op->src[i])) {
            return false;
        }
    }
    switch (op->op) {
        case GGML_OP_NONE:
        case GGML_OP_VIEW:
        case GGML_OP_RESHAPE:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_GET_ROWS:
        case GGML_OP_DUP:
        case GGML_OP_CPY:
        case GGML_OP_CONT:
        case GGML_OP_RMS_NORM:
        case GGML_OP_MUL:
        case GGML_OP_ADD:
        // a weight scale (src[2]) is applied. An activation scale (src[3], NVFP4's input_scale) only matters for
        // quantized activations. With float activations it is ignored, matching CPU mul_mat
        // sent every NVFP4 matmul to the CPU)
        case GGML_OP_MUL_MAT:
            return !op->src[3] || !ggml_is_quantized(op->src[1]->type);
        case GGML_OP_SCALE:
        case GGML_OP_FILL:
        case GGML_OP_DIV:
        case GGML_OP_SUM_ROWS:
        case GGML_OP_CLAMP:
        case GGML_OP_ARGSORT:
        case GGML_OP_ARGMAX:
        case GGML_OP_CONCAT:
        case GGML_OP_SSM_CONV:
        case GGML_OP_SUB:
        case GGML_OP_SUM:
        case GGML_OP_CUMSUM:
        case GGML_OP_TOP_K:  // with STEP and SOFT_MAX: backend sampling
        case GGML_OP_LOG:
        case GGML_OP_SQRT:
        case GGML_OP_L2_NORM:
        case GGML_OP_REPEAT:
            return true;
        case GGML_OP_GATED_DELTA_NET:  // one snapshot, q and k as many sequences as v. Read() handles strided/permuted inputs
            {
                // replay (src[6..9], op_gated_delta_net): pending k, v and gates f32, a sequence each, i32 n_rep
                const ggml_tensor * pk = op->src[6];
                const bool replay_ok = !pk || (op->src[7] && op->src[8] && op->src[9] && pk->type == GGML_TYPE_F32 &&
                                               op->src[7]->type == GGML_TYPE_F32 && op->src[8]->type == GGML_TYPE_F32 &&
                                               op->src[9]->type == GGML_TYPE_I32 && pk->ne[3] == op->src[2]->ne[3] &&
                                               op->src[7]->ne[3] == op->src[2]->ne[3]);
                const bool ok        = replay_ok && ggml_get_op_params_i32(op, 0) == 1 &&
                                       op->src[0]->ne[3] == op->src[2]->ne[3] && op->src[1]->ne[3] == op->src[2]->ne[3];
                static int said      = 0;
                if (!ok && said++ < 2) {  // as FLASH_ATTN_EXT's: a model's fallback names its cause
                    GGML_LOG_WARN(
                        "ggml-xla: GATED_DELTA_NET declined: replay %d (%s), snapshots %d, q seqs %lld, "
                        "k seqs %lld, v seqs %lld\n",
                        op->src[6] != nullptr,
                        !pk       ? "-" :
                        replay_ok ? "ok" :
                                    (std::string(ggml_type_name(pk->type)) + "/" + ggml_type_name(op->src[7]->type) +
                                     "/" + ggml_type_name(op->src[8]->type) + "/" + ggml_type_name(op->src[9]->type) +
                                     " pk seqs " + std::to_string(pk->ne[3]))
                                        .c_str(),
                        ggml_get_op_params_i32(op, 0), (long long) op->src[0]->ne[3], (long long) op->src[1]->ne[3],
                        (long long) op->src[2]->ne[3]);
                }
                return ok;
            }
        case GGML_OP_DSV4_HC_PRE:  // Qwen4's hyper-connections, f32 and whole as Qwen4 builds them (op_hc_*)
        case GGML_OP_DSV4_HC_POST:
        case GGML_OP_DSV4_HC_COMB:
            for (int k = 0; k < 4; k++) {
                if (op->src[k] &&
                    (op->src[k]->type != GGML_TYPE_F32 || !ggml_is_contiguous(op->src[k]) || op->src[k]->ne[3] != 1)) {
                    return false;
                }
            }
            return op->type == GGML_TYPE_F32;
        case GGML_OP_LIGHTNING_INDEXER:  // the mask repeats over streams only from one (op_lightning_indexer)
            return op->src[0]->type == GGML_TYPE_F32 && op->src[2]->type == GGML_TYPE_F32 &&
                   op->src[3]->type == GGML_TYPE_F16 &&
                   (op->src[1]->type == GGML_TYPE_F32 || op->src[1]->type == GGML_TYPE_F16 ||
                    op->src[1]->type == GGML_TYPE_BF16) &&
                   (op->src[3]->ne[3] == 1 || op->src[3]->ne[3] == op->ne[3]) && ggml_is_contiguous(op->src[0]) &&
                   ggml_is_contiguous(op->src[1]) && ggml_is_contiguous(op->src[2]) && ggml_is_contiguous(op->src[3]);
        case GGML_OP_TOP_K_MASK:  // the mask repeats to the rows only whole or from one row (op_top_k_mask)
            for (int k = 0; k < 5; k++) {
                const ggml_tensor * x = op->src[k];
                if (x && (!ggml_is_contiguous(x) || (k == 0 ? x->type != GGML_TYPE_F32 && x->type != GGML_TYPE_F16 :
                                                     k == 2 ? x->type != GGML_TYPE_F32 :
                                                              x->type != GGML_TYPE_I32))) {
                    return false;
                }
            }
            for (int d = 1; d < 4; d++) {
                if (op->src[0]->ne[d] != 1 && op->src[0]->ne[d] != op->ne[d]) {
                    return false;
                }
            }
            return true;
        case GGML_OP_SOFT_MAX:
            {  // a sampler's plain softmax or a masked one, f32 sinks included. ALiBi is not translated
                float max_bias;
                memcpy(&max_bias, op->op_params + 1, sizeof(float));
                const ggml_tensor * m = op->src[1];
                return (!op->src[2] || op->src[2]->type == GGML_TYPE_F32) && max_bias == 0.0f &&
                       (!m || (m->ne[0] == op->ne[0] && m->ne[1] >= op->ne[1] && op->ne[2] % m->ne[2] == 0 &&
                               op->ne[3] % m->ne[3] == 0));
            }
        case GGML_OP_PAD:
            return op->op_params[8] == 0;  // zeros. Circular padding is not translated
        case GGML_OP_CONV_2D_DW:           // WHCN. The channels-innermost (CWHN) result layout is not translated
            return !ggml_is_contiguous_channels(op->src[1]) &&
                   (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16 ||
                    op->src[0]->type == GGML_TYPE_BF16);
        case GGML_OP_SET_ROWS:
            return op->ne[2] == 1 && op->ne[3] == 1;
        case GGML_OP_MUL_MAT_ID:  // the weight scale (src[3]) is applied (op_mul_mat_id). An activation scale is not
            {
                const bool ok       = (!op->src[3] || op->src[3]->type == GGML_TYPE_F32) && !op->src[4] &&
                                      (op->src[1]->ne[1] == 1 || op->src[1]->ne[1] == op->src[2]->ne[0]);
                static int said_mmi = 0;
                if (!ok && said_mmi++ < 3) {
                    GGML_LOG_WARN(
                        "ggml-xla: MUL_MAT_ID declined (%s): src0=%s src1.ne1=%lld src2.ne0=%lld src3=%s src4=%d\n",
                        op->name, op->src[0] ? ggml_type_name(op->src[0]->type) : "-", (long long) op->src[1]->ne[1],
                        (long long) op->src[2]->ne[0], op->src[3] ? ggml_type_name(op->src[3]->type) : "-",
                        op->src[4] != nullptr);
                }
                return ok;
            }
        case GGML_OP_ROPE:
            {  // normal, NeoX and multi-section (MROPE, IMROPE), YaRN included. Vision rope is not translated
                int mode = op->op_params[2];
                return (mode == GGML_ROPE_TYPE_NORMAL || mode == GGML_ROPE_TYPE_NEOX || mode == GGML_ROPE_TYPE_MROPE ||
                        mode == GGML_ROPE_TYPE_IMROPE) &&
                       op->op_params[15] + op->op_params[1] <= op->src[0]->ne[0];
            }
        case GGML_OP_FLASH_ATTN_EXT:
            {
                float max_bias;
                memcpy(&max_bias, op->op_params + 1, sizeof(float));
                // no ALiBi, no added bias (src[6], src[7]). F32 sinks (src[4]) go into the softmax (softmax_of). The kv_rows
                // form (src[5] picks each slice's rows of one shared cache) gathers them. GGML_XLA_KV_ROWS=0 declines it, and
                // llama.cpp's probe then attends over the cache's window with the whole mask: the gather was 63% of a
                // avoiding per-stream compile blowup at high batch sizes
                static const bool kv_rows = !getenv("GGML_XLA_KV_ROWS") || strcmp(getenv("GGML_XLA_KV_ROWS"), "0") != 0;
                // an indexed bias (src[6] f32 values, src[7] i32 bins: Qwen4's indexer) is added to the mask per head
                const bool ok = max_bias == 0.0f && (!op->src[4] || op->src[4]->type == GGML_TYPE_F32) &&
                                (!op->src[6] || (op->src[6]->type == GGML_TYPE_F32 && op->src[7] &&
                                                 op->src[7]->type == GGML_TYPE_I32 && ggml_is_contiguous(op->src[6]) &&
                                                 ggml_is_contiguous(op->src[7]))) &&
                                (!op->src[5] || (kv_rows && op->src[1]->ne[3] == 1));
                static int said = 0;
                if (!ok && said++ < 2) {  // what a declined attention brings, so a model's CPU fallback names its cause
                    auto d = [](const ggml_tensor * x) {
                        return x ? std::string(ggml_type_name(x->type)) + "[" + std::to_string(x->ne[0]) + "," +
                                       std::to_string(x->ne[1]) + "," + std::to_string(x->ne[2]) + "," +
                                       std::to_string(x->ne[3]) + "]" + (ggml_is_contiguous(x) ? "" : " strided") :
                                   std::string("-");
                    };
                    GGML_LOG_WARN(
                        "ggml-xla: FLASH_ATTN_EXT declined: alibi %g, k %s, mask %s, sinks %s, rows %s, bias %s, bins "
                        "%s\n",
                        max_bias, d(op->src[1]).c_str(), d(op->src[3]).c_str(), d(op->src[4]).c_str(),
                        d(op->src[5]).c_str(), d(op->src[6]).c_str(), d(op->src[7]).c_str());
                }
                return ok;
            }
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(op)) {
                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SGN:
                    return true;
                default:
                    return false;
            }
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(op)) {
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_GEGLU:
                    return true;
                default:
                    return false;
            }
        default:
            return false;
    }
}

// host memory is readable too (uploaded once, as weight_buffer does): otherwise a weight llama.cpp keeps on
// the CPU, like LFM3's rope_freqs, makes the scheduler start a new split at every node that reads it
bool dev_supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t buft) {
    return ggml_backend_buft_is_host(buft) || (!recording() && buft == xla_buft());
}

const ggml_backend_device_i device_i = {
    /* .get_name             = */ dev_get_name,
    /* .get_description      = */ dev_get_description,
    /* .get_memory           = */ dev_get_memory,
    /* .get_type             = */ dev_get_type,
    /* .get_props            = */ dev_get_props,
    /* .init_backend         = */ dev_init_backend,
    /* .get_buffer_type      = */ dev_get_buffer_type,
    /* .get_host_buffer_type = */ nullptr,
    /* .buffer_from_host_ptr = */ dev_buffer_from_host_ptr,
    /* .supports_op          = */ dev_supports_op,
    /* .supports_buft        = */ dev_supports_buft,
    /* .offload_op           = */ nullptr,
    /* .event_new            = */ nullptr,
    /* .event_free           = */ nullptr,
    /* .event_synchronize    = */ nullptr,
};

// ---- registry -------------------------------------------------------------------------------------------
const char * reg_get_name(ggml_backend_reg_t) {
    return "XLA";
}

size_t reg_get_device_count(ggml_backend_reg_t) {
    return state().ready ? 1 : 0;
}

ggml_backend_dev_t reg_get_device(ggml_backend_reg_t, size_t index) {
    GGML_ASSERT(index == 0);
    return xla_dev();
}

const ggml_backend_reg_i reg_i = {
    /* .get_name         = */ reg_get_name,
    /* .get_device_count = */ reg_get_device_count,
    /* .get_device       = */ reg_get_device,
    /* .get_proc_address = */ nullptr,
};

}  // namespace

ggml_backend_reg_t ggml_backend_xla_reg(void);

namespace {
ggml_backend_dev_t xla_dev() {
    static ggml_backend_device dev = { device_i, ggml_backend_xla_reg(), nullptr };
    return &dev;
}
}  // namespace

// Environment variable tiers: hardened (supported defaults), diagnostic (profiling/logging), fixed, and experimental.
// change no results, experiments are unsupported research switches. A set experiment is named once at start. A
// GGML_XLA_ name not here (removed, like WDTYPE, or misspelled) is warned about rather than silently ignored
extern char ** environ;

static void check_settings() {
    static const std::map<std::string, const char *> tier = {
        { "PLUGIN",            "hardened"   },
        { "CACHE",             "hardened"   },
        { "TP",                "hardened"   },
        { "PRECISION",         "hardened"   },
        { "DECODE_ONCE",       "hardened"   },
        { "KVU_STRIDE",        "hardened"   },
        { "DONATE",            "hardened"   },
        { "ATTN_BF16",         "hardened"   },
        { "STATS",             "diagnostic" },
        { "PROFILE",           "diagnostic" },
        { "PROFILE_CALLS",     "diagnostic" },
        { "DUMP",              "diagnostic" },
        { "RECORD",            "diagnostic" },
        { "RECORD_AS_GPU",     "diagnostic" },
        { "TRACE",             "diagnostic" },
        { "TEST_WEIGHTS",      "diagnostic" },
        { "PRELOAD",           "fixed"      },
        { "KV_BUCKETS",        "fixed"      },
        { "KV_ROWS",           "fixed"      },
        { "KV_HEADMAJOR",      "experiment" },
        { "Q4A",               "hardened"   },
        { "Q5A",               "experiment" },
        { "PAD_ROWS",          "experiment" },
        { "NO_REUSE",          "experiment" },
        { "NO_LIFT",           "experiment" },
        { "KERNELS",           "experiment" },
        { "RPA_EMIT",          "experiment" },
        { "KERNELS_MIN_CELLS", "experiment" },
        { "DECODE_ATTN",       "experiment" },
        { "AR_BF16",           "hardened"   },
        { "WRITE_RUNS",        "experiment" },
        { "HOST_TABLES",       "hardened"   },
        { "MOE_ALL_SLOTS",     "experiment" },
        { "KV_WHOLE",          "experiment" },
        { "MAX_NODES",         "experiment" },
        { "MAX_LOADED",        "hardened"   },
        { "SOA",               "hardened"   },
        { "BY_LAYER",          "hardened"   },
        { "TOPOLOGY",          "diagnostic" },
    };
    const std::string pre = "GGML_XLA_";
    for (char ** e = environ; *e; e++) {
        const std::string kv = *e;
        if (kv.compare(0, pre.size(), pre) != 0) {
            continue;
        }
        const std::string name = kv.substr(pre.size(), kv.find('=') - pre.size());
        const auto        it   = tier.find(name);
        const std::string val  = kv.substr(kv.find('=') + 1);
        if (it == tier.end()) {
            GGML_LOG_WARN("ggml-xla: %s%s is not a setting (removed or misspelled); ignored\n", pre.c_str(),
                          name.c_str());
        } else if (std::string(it->second) == "experiment" || (name == "KVU_STRIDE" && val != "0" && val != "2")) {
            GGML_LOG_WARN("ggml-xla: %s=%s is an experiment, unsupported\n", (pre + name).c_str(), val.c_str());
        }
    }
}

// the device appears only when a plugin opens (or recording is asked for), so a failed open leaves llama.cpp on the CPU
ggml_backend_reg_t ggml_backend_xla_reg(void) {
    static ggml_backend_reg reg   = { GGML_BACKEND_API_VERSION, reg_i, nullptr };
    xla_state &             s     = state();
    static bool             tried = false;
    if (!tried) {
        tried = true;
        check_settings();
        s.stats = getenv("GGML_XLA_STATS") != nullptr;
        if (const char * dir = getenv("GGML_XLA_PROFILE")) {
            s.prof_dir     = dir;
            s.calls_log    = fopen((s.prof_dir + "/calls.jsonl").c_str(), "w");
            const char * w = getenv("GGML_XLA_PROFILE_CALLS");
            if (!w || sscanf(w, "%ld:%ld", &s.prof_a, &s.prof_b) != 2) {
                s.prof_a = 20, s.prof_b = 40;
            }
        }
        if (const char * dir = getenv("GGML_XLA_RECORD")) {
            s.record_dir = dir;
            s.ready      = true;
        } else if (const char * plugin = getenv("GGML_XLA_PLUGIN")) {
            try {
                s.rt.open(plugin, Translator::chips());
                s.ready = true;
                GGML_LOG_INFO("ggml-xla: PJRT plugin %s, api %d.%d, %d chip%s\n", plugin,
                              s.rt.api->pjrt_api_version.major_version, s.rt.api->pjrt_api_version.minor_version,
                              Translator::chips(), Translator::chips() > 1 ? "s" : "");
            } catch (const std::exception & e) {
                GGML_LOG_ERROR("ggml-xla: %s\n", e.what());
            }
        } else {
            GGML_LOG_WARN(
                "ggml-xla: set GGML_XLA_PLUGIN to a PJRT plugin (libtpu.so) or GGML_XLA_RECORD to a directory\n");
        }
    }
    return &reg;
}

GGML_BACKEND_DL_IMPL(ggml_backend_xla_reg)
