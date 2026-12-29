// ggml_stablehlo.h: translate a llama.cpp compute graph into a StableHLO module, in C++.
//
// The C++ counterpart of ggml_jax.py, with no JAX: the module is compiled and run by any PJRT plugin
// (pjrt_run.cc and the ggml-xla backend load libtpu.so). Memory follows ggml as in ggml_jax.py: a tensor
// without a view source owns a flat buffer. Views read it and in-place ops write it through ne/nb/offset.
// Values are 4-D in numpy order, (ne3, ne2, ne1, ne0). Weights and the graph's inputs become arguments.
// From a dump (ggml_stablehlo.cc) the KV cache starts as zeros inside the program. In a live graph (the
// ggml-xla backend) it is an argument too, and each source buffer the graph writes is returned after the outputs.
#pragma once
#include "mosaic_qmatmul.h"
#include "mosaic_rpa.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// GGML_XLA_RPA_EMIT=1: an attention shape with no kernel file under GGML_XLA_KERNELS has mosaic_rpa.h write it. Unset,
// only the files there are spliced, as before
static bool rpa_emit() {
    static const bool on = getenv("GGML_XLA_RPA_EMIT") && atoi(getenv("GGML_XLA_RPA_EMIT"));
    return on;
}

using Shape = std::vector<int64_t>;

struct Tensor {
    int         id = -1, view_src = -1;
    bool        node = false, weight = false;
    std::string name, op, type;
    std::string qtype;  // a block-quantized weight's own type: it arrives as raw blocks and is decoded in the graph
    int64_t     qbytes    = 0;
    int64_t     ne[4]     = { 1, 1, 1, 1 };
    int64_t     nb[4]     = { 0, 0, 0, 0 };
    int32_t     p[16]     = { 0 };
    int         src[10]   = { -1, -1, -1, -1, -1, -1, -1, -1, -1, -1 };
    int64_t     view_offs = 0, data_len = 0;
    int         dyn = -1;  // a view whose start is the module's offsets[dyn] whole rows (lift_offsets), not view_offs
    int64_t     dyn_unit = 0;  // stride in bytes for offsets[dyn] (0 = outer_stride(t))
    int64_t     pad_from = 0;  // a mask widened by bucket_kv: its rows hold pad_from values, the rest of each is -inf
    int64_t     row_width =
        0;  // a row table (find_row_tables) on the device: each row's blocks, then zeros to this many bytes
};

// ---- reading graph_dump's jsonl (a fixed flat format: ints, bools, strings, int arrays) --------------
static const char * find_key(const std::string & l, const char * key) {
    std::string k  = std::string("\"") + key + "\":";
    size_t      at = l.find(k);
    if (at == std::string::npos) {
        fprintf(stderr, "missing %s in %s\n", key, l.c_str());
        exit(1);
    }
    return l.c_str() + at + k.size();
}

static int64_t get_int(const std::string & l, const char * key) {
    return strtoll(find_key(l, key), nullptr, 10);
}

static bool get_bool(const std::string & l, const char * key) {
    return strncmp(find_key(l, key), "true", 4) == 0;
}

static std::string get_str(const std::string & l, const char * key) {
    const char * s = find_key(l, key) + 1;
    return std::string(s, strchr(s, '"') - s);
}

template <typename T> static void get_arr(const std::string & l, const char * key, T * out, int n) {
    const char * s = find_key(l, key) + 1;
    for (int i = 0; i < n; i++) {
        char * end;
        out[i] = (T) strtoll(s, &end, 10);
        s      = end + 1;
    }
}

// the weight types uploaded as raw blocks and decoded in the graph: on the device at their file's size
static bool decoded_in_graph(const std::string & ty) {
    return ty == "q4_K" || ty == "q5_K" || ty == "q6_K" || ty == "q4_0" || ty == "q8_0" || ty == "q2_0" ||
           ty == "nvfp4" || ty == "q4_1" || ty == "q5_0" || ty == "q5_1" || ty == "iq4_nl" || ty == "iq4_xs" ||
           ty == "i8s16" || ty == "i8s32" || ty.rfind("q2p", 0) == 0 || ty.rfind("q4p", 0) == 0 ||
           ty.rfind("i8p", 0) == 0 || ty.rfind("q4a", 0) == 0 || ty.rfind("i8a", 0) == 0;
}

// GGML_XLA_SOA (default 1): repack raw quantized blocks into per-shard Structure-of-Arrays power-of-two planes on host
// (exact same byte count, eliminates non-power-of-two u8[B, 34/136/144/176/210] reshapes that bloat TPU overlays)
static bool soa_on() {
    static const bool on = !getenv("GGML_XLA_SOA") || atoi(getenv("GGML_XLA_SOA"));
    return on;
}

static std::vector<std::pair<int, int>> soa_fields(const std::string & qtype, int & bsz) {
    if (qtype == "i8s16") {
        bsz = 20;
        return {
            { 0, 1  },
            { 1, 1  },
            { 2, 1  },
            { 3, 1  },
            { 4, 16 }
        };
    }
    if (qtype == "i8s32") {
        bsz = 36;
        return {
            { 0, 1  },
            { 1, 1  },
            { 2, 1  },
            { 3, 1  },
            { 4, 32 }
        };
    }
    if (qtype == "q8_0") {
        bsz = 34;
        return {
            { 0, 2  },
            { 2, 32 }
        };
    }
    if (qtype == "q4_0" || qtype == "iq4_nl" || qtype == "q2_0") {
        bsz = 18;
        return {
            { 0, 2  },
            { 2, 16 }
        };
    }
    if (qtype == "q4_1") {
        bsz = 20;
        return {
            { 0, 2  },
            { 2, 2  },
            { 4, 16 }
        };
    }
    if (qtype == "q5_0") {
        bsz = 22;
        return {
            { 0, 2  },
            { 2, 4  },
            { 6, 16 }
        };
    }
    if (qtype == "q5_1") {
        bsz = 24;
        return {
            { 0, 2  },
            { 2, 2  },
            { 4, 4  },
            { 8, 16 }
        };
    }
    if (qtype == "iq4_xs") {
        bsz = 136;
        return {
            { 0, 2   },
            { 2, 2   },
            { 4, 4   },
            { 8, 128 }
        };
    }
    if (qtype == "nvfp4") {
        bsz = 36;
        return {
            { 0, 4  },
            { 4, 32 }
        };
    }
    if (qtype == "q4_K") {
        bsz = 144;
        return {
            { 0,  2   },
            { 2,  2   },
            { 4,  4   },
            { 8,  4   },
            { 12, 4   },
            { 16, 128 }
        };
    }
    if (qtype == "q5_K") {
        bsz = 176;
        return {
            { 0,  2   },
            { 2,  2   },
            { 4,  4   },
            { 8,  4   },
            { 12, 4   },
            { 16, 32  },
            { 48, 128 }
        };
    }
    if (qtype == "q6_K") {
        bsz = 210;
        return {
            { 0,   128 },
            { 128, 64  },
            { 192, 16  },
            { 208, 2   }
        };
    }
    bsz = 0;
    return {};
}

// q2p<tk>: decode_once's Q2_0 ternary form for mosaic_qmatmul.h's q2p kernel, a u8 slab (K / tk * q2p_rows(tk), N):
// per K tile, tk / 4 rows of 4x 2-bit values (00=-1, 01=0, 10=+1, 11=+2), then each block of 64's f32 scale as 4 byte planes.
static int64_t q2p_tk(const std::string & ty) {
    return ty.rfind("q2p", 0) == 0 ? atoll(ty.c_str() + 3) : 0;
}

static int64_t q2p_plane(int64_t tk) {
    return std::max<int64_t>(32, (tk / 64 + 31) / 32 * 32);
}

static int64_t q2p_rows(int64_t tk) {
    return tk / 4 + 4 * q2p_plane(tk);
}

// q4p<tk>: decode_once's Q4_0 form for qmatmul.py's q4p kernel, a u8 slab (K / tk * q4p_rows(tk), N): per K tile, tk / 2
// rows of nibble pairs (k-rows r and r + tk / 2), then each block's f32 scale as 4 byte planes of 32-row padding.
// Decoded tile by tile in the kernel's VMEM. The file's values exactly
static int64_t q4p_tk(const std::string & ty) {
    return ty.rfind("q4p", 0) == 0 ? atoll(ty.c_str() + 3) : 0;
}

static int64_t q4p_plane(int64_t tk) {
    return std::max<int64_t>(32, (tk / 32 + 31) / 32 * 32);
}

static int64_t q4p_rows(int64_t tk) {
    return tk / 2 + 4 * q4p_plane(tk);
}

static int64_t q4p_tile_k(int64_t K) {
    for (int64_t t : { 1024, 512, 256, 128, 64 }) {
        if (K % t == 0) {
            return t;
        }
    }
    return 0;
}

// i8p<B>k<tk>: the same for Q8_0 (B 32) and Q6_K/Q5_K/NVFP4 (B 16), for the i8p kernel: per K tile,
// tk rows of int8 values, then the bf16 block scales' 2 byte planes (high 16 bits of f32). tk is at most 512
static int64_t i8p_block(const std::string & ty) {
    return ty.rfind("i8p", 0) == 0 ? atoll(ty.c_str() + 3) : 0;
}

static int64_t i8p_tk(const std::string & ty) {
    return i8p_block(ty) ? atoll(strchr(ty.c_str(), 'k') + 1) : 0;
}

static int64_t i8p_plane(int64_t tk, int64_t B) {
    return std::max<int64_t>(32, (tk / B + 31) / 32 * 32);
}

static int64_t i8p_rows(int64_t tk, int64_t B) {
    return tk + 2 * i8p_plane(tk, B);
}

// q4a<tk>: Q4_K for qmatmul.py's q4a kernel: q4p's nibble pairs, then each block of 32's f32 scale (d times the sub-block's
// scale) and f32 offset (dmin times its min) as 4 byte planes each. Value = scale * nibble - offset, the bf16 path's
// exactly. GGML_XLA_Q4A=1 with DECODE_ONCE=pallas puts a Q4_K weight in as q4a (unset: bf16, as before)
static int64_t q4a_tk(const std::string & ty) {
    return ty.rfind("q4a", 0) == 0 ? atoll(ty.c_str() + 3) : 0;
}

static int64_t q4a_rows(int64_t tk) {
    return tk / 2 + 8 * q4p_plane(tk);
}

static bool q4a_on() {
    static const bool on = !getenv("GGML_XLA_Q4A") || atoi(getenv("GGML_XLA_Q4A"));
    return on;
}

// i8a<tk>: Q5_K for qmatmul.py's i8a kernel: per K tile, tk rows of a byte a value (0..31), then q4a's scale and offset
// planes. 1.25 bytes a weight. A packed fifth bit (0.875) was slower on the chip. GGML_XLA_Q5A=1 with
// DECODE_ONCE=pallas puts a Q5_K weight in as i8a (unset: bf16, as before)
static int64_t i8a_tk(const std::string & ty) {
    return ty.rfind("i8a", 0) == 0 ? atoll(ty.c_str() + 3) : 0;
}

static int64_t i8a_rows(int64_t tk) {
    return tk + 8 * q4p_plane(tk);
}

static bool q5a_on() {
    static const bool on = getenv("GGML_XLA_Q5A") && atoi(getenv("GGML_XLA_Q5A"));
    return on;
}

static int64_t packed_k(int64_t K) {
    return K % 128 == 0 ? K :
                          (K + 255) / 256 * 256;  // Mosaic bf16 window needs tk % 128 == 0 (e.g. 704 -> 768, tk=256)
}

static int64_t packed_k_for(const std::string & ty, int64_t K) {
    int64_t Kp = packed_k(K);
    if (int64_t tk = q4a_tk(ty)) {
        return (Kp + tk - 1) / tk * tk;
    }
    return Kp;
}

// a weight packed for a kernel (q2p, q4p, q4a, i8a or i8p): its slab's rows. 0 for any other
static int64_t packed_rows(const std::string & ty, int64_t K) {
    int64_t Kp = packed_k_for(ty, K);
    if (int64_t tk = q2p_tk(ty)) {
        return Kp / tk * q2p_rows(tk);
    }
    if (int64_t tk = q4p_tk(ty)) {
        return Kp / tk * q4p_rows(tk);
    }
    if (int64_t tk = q4a_tk(ty)) {
        return Kp / tk * q4a_rows(tk);
    }
    if (int64_t tk = i8a_tk(ty)) {
        return Kp / tk * i8a_rows(tk);
    }
    if (int64_t B = i8p_block(ty)) {
        return Kp / i8p_tk(ty) * i8p_rows(i8p_tk(ty), B);
    }
    return 0;
}

// i8s<B>: decode_once's int8 form, blocks of an f32 scale then B int8 values (value = scale * q), packed on the host from
// Q4_0, Q8_0, Q2_0 (B 32. Q2_0's d for both halves of its 64) or Q6_K, NVFP4 (B 16, a scale per sub-block. NVFP4's the
// halved UE4M3, its values the doubled E2M1 integers): the file's values exactly, at 1.125 or 1.25 bytes per weight
static int i8s_block(const std::string & qtype) {
    return qtype == "q4_0" || qtype == "q8_0" || qtype == "q2_0" || qtype == "q4_K" || qtype == "q5_K" ||
                   qtype == "q4_1" || qtype == "q5_0" || qtype == "q5_1" || qtype == "iq4_nl" || qtype == "iq4_xs" ?
               32 :
           qtype == "q6_K" || qtype == "nvfp4" ? 16 :
                                                 0;
}

// a quantized weight is read as a dense bf16 tensor: decoded in the graph from its raw blocks (decoded_in_graph), any other on the host
static void as_read(Tensor & t) {
    if (!t.weight) {
        return;
    }
    const std::string & y = t.type;
    if (y == "f32" || y == "f16" || y == "bf16" || y == "i32" || y == "i64") {
        return;
    }
    if (decoded_in_graph(t.type)) {
        t.qtype  = t.type;
        t.qbytes = t.nb[3] * t.ne[3];
    }
    t.type  = "bf16";
    t.nb[0] = 2;
    for (int d = 1; d < 4; d++) {
        t.nb[d] = t.nb[d - 1] * t.ne[d - 1];
    }
}

static std::vector<Tensor> load(const char * path) {
    std::vector<Tensor> ts;
    std::ifstream       f(path);
    std::string         l;
    while (std::getline(f, l)) {
        Tensor t;
        t.id     = (int) get_int(l, "id");
        t.node   = get_bool(l, "node");
        t.weight = get_bool(l, "weight");
        t.name   = get_str(l, "name");
        t.op     = get_str(l, "op");
        t.type   = get_str(l, "type");
        get_arr(l, "ne", t.ne, 4);
        get_arr(l, "nb", t.nb, 4);
        get_arr(l, "op_params", t.p, 16);
        get_arr(l, "srcs", t.src, 10);
        t.view_src  = (int) get_int(l, "view_src");
        t.view_offs = get_int(l, "view_offs");
        t.data_len  = get_int(l, "data_len");
        as_read(t);
        if (t.id != (int) ts.size()) {
            fprintf(stderr, "ids out of order at %d\n", t.id);
            exit(1);
        }
        ts.push_back(t);
    }
    return ts;
}

static int64_t elem_size(const std::string & ty) {
    if (ty == "f32" || ty == "i32") {
        return 4;
    }
    if (ty == "f16" || ty == "bf16") {
        return 2;
    }
    if (ty == "i64") {
        return 8;
    }
    fprintf(stderr, "unsupported type %s (quantized weights are not handled yet)\n", ty.c_str());
    exit(1);
}

static float as_f32(int32_t bits) {
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static Shape shape_of(const Tensor & t) {
    return { t.ne[3], t.ne[2], t.ne[1], t.ne[0] };
}

static int64_t numel(const Shape & s) {
    int64_t n = 1;
    for (auto d : s) {
        n *= d;
    }
    return n;
}

// a view's row: the stride above its outermost dim of more than one element (a stream of a KV cache, a sequence's state)
static int64_t outer_stride(const Tensor & t) {
    int k = 3;
    while (k > 0 && t.ne[k] <= 1) {
        k--;
    }
    return t.nb[k < 3 ? k + 1 : 3];
}

// A quantized weight any op but GET_ROWS reads is decoded once, on the host when it is uploaded, and kept on the device
// as bf16, or with int8 as i8s where its type packs (the graph then only scales it): decoded in the graph, every step
// unpacked every weight again.
// A table only GET_ROWS reads stays raw, decoding the rows it gathers (Gemma 4's per-layer embeddings).
// With q4p, a 2-D Q4_0 weight that only MUL_MATs read, whole and as their weight, goes in as q4p<tk>. Any other as bf16.
// With pallas, so does Q4_0, and Q8_0 and Q6_K go in as i8p<B>k<tk>.
static void decode_once(std::vector<Tensor> & ts, const std::string & mode) {
    std::vector<char> dense(ts.size()), other(ts.size()),
        other_moe(ts.size());  // it runs on every call: a flag per tensor, not a set
    const bool multi_chip = getenv("GGML_XLA_TP") && atoi(getenv("GGML_XLA_TP")) > 1;
    for (auto & t : ts) {
        if (!t.node) {
            continue;
        }
        for (int k = 0; k < 10; k++) {
            int b = t.src[k];
            if (b < 0) {
                continue;
            }
            bool whole = ts[b].view_src < 0;
            while (ts[b].view_src >= 0) {
                b = ts[b].view_src;
            }
            if (t.op != "GET_ROWS") {
                dense[b] = 1;
            }
            if (!(t.op == "MUL_MAT" && k == 0 && whole)) {
                other[b] = 1;
            }
            if (!(t.op == "MUL_MAT_ID" && k == 0 && whole)) {
                other_moe[b] = 1;
            }
        }
    }
    for (size_t b = 0; b < ts.size(); b++) {
        if (!dense[b]) {
            continue;
        }
        Tensor & t      = ts[b];
        int      B      = mode == "int8" ? i8s_block(t.qtype) : 0;
        int64_t  Kp     = packed_k(t.ne[0]);
        int64_t  tk     = q4p_tile_k(Kp);
        int      tp_n   = getenv("GGML_XLA_TP") ? std::max(1, atoi(getenv("GGML_XLA_TP"))) : 1;
        auto     has_nm = [&](std::initializer_list<const char *> l) {
            for (const char * p : l) {
                if (t.name.find(p) != std::string::npos) {
                    return true;
                }
            }
            return false;
        };
        bool    col_sp = multi_chip && has_nm({ "attn_q.", "ffn_gate.", "ffn_up." }) && t.ne[1] % (128 * tp_n) == 0;
        bool    row_sp = multi_chip && has_nm({ "attn_output.", "ffn_down." }) && t.ne[0] % (128 * tp_n) == 0 &&
                         q4p_tile_k(t.ne[0] / tp_n) >= 128;
        int64_t K_loc  = row_sp ? t.ne[0] / tp_n : t.ne[0];
        int64_t N_loc  = col_sp ? t.ne[1] / tp_n : t.ne[1];
        int64_t tk2    = q4p_tile_k(K_loc);
        bool    fits2d = (mode == "q4p" || mode == "pallas") && !other[b] && K_loc % 128 == 0 && tk2 >= 128 &&
                         N_loc % 128 == 0 && t.ne[2] == 1 && t.ne[3] == 1;
        bool    fits3d =
            mode == "pallas" && !other_moe[b] && tk >= 128 && t.ne[1] % 128 == 0 && t.ne[2] > 1 && t.ne[3] == 1;
        if (fits2d && mode == "pallas" && t.qtype == "q2_0" && tk2 >= 512) {
            t.qtype  = "q2p" + std::to_string(tk2);
            t.qbytes = packed_rows(t.qtype, t.ne[0]) * t.ne[1];
        } else if (fits2d && mode == "pallas" && t.qtype == "q2_0" && tk2 >= 256) {
            t.qtype  = "q4p" + std::to_string(tk2);
            t.qbytes = packed_rows(t.qtype, t.ne[0]) * t.ne[1];
        } else if (fits2d && t.qtype == "q4_0") {
            t.qtype  = "q4p" + std::to_string(tk2);
            t.qbytes = packed_rows(t.qtype, t.ne[0]) * t.ne[1];
        } else if (fits2d && mode == "pallas" && t.qtype == "q4_K" && q4a_on() && K_loc % 256 == 0) {
            t.qtype  = "q4a" + std::to_string(tk2);
            t.qbytes = packed_rows(t.qtype, t.ne[0]) * t.ne[1];
        } else if (fits2d && !multi_chip && mode == "pallas" && t.qtype == "q5_K" && q5a_on()) {
            t.qtype  = "i8a" + std::to_string(tk2);
            t.qbytes = packed_rows(t.qtype, t.ne[0]) * t.ne[1];
        } else if (fits2d && mode == "pallas" &&
                   (t.qtype == "q8_0" || t.qtype == "q6_K" || t.qtype == "q5_K" || t.qtype == "q2_0" ||
                    t.qtype == "nvfp4")) {
            // Unify Q5_K/Q6_K/Q8_0/NVFP4 onto i8p16 so dynamic UD-* mixed-quant layers share XLA module templates
            int64_t bsz_p = (t.qtype == "q8_0" || t.qtype == "q6_K" || t.qtype == "q5_K" || t.qtype == "nvfp4") ?
                                16 :
                                i8s_block(t.qtype);
            t.qtype       = "i8p" + std::to_string(bsz_p) + "k" + std::to_string(std::min<int64_t>(tk2, 512));
            t.qbytes      = packed_rows(t.qtype, t.ne[0]) * t.ne[1];
        } else if (fits3d && t.qtype == "q2_0" && tk >= 512) {
            t.qtype  = "q2p" + std::to_string(tk);
            t.qbytes = t.ne[2] * packed_rows(t.qtype, t.ne[0]) * t.ne[1];
        } else if (fits3d && t.qtype == "q2_0" && tk >= 256) {
            t.qtype  = "q4p" + std::to_string(tk);
            t.qbytes = t.ne[2] * packed_rows(t.qtype, t.ne[0]) * t.ne[1];
        } else if (fits3d && t.qtype == "q4_K" && q4a_on() && t.ne[0] % 256 == 0) {
            // Pad odd multiples of 256 (e.g. K=2816 -> 3072) up to tk=1024 so q4a's 8x32-row scale/min planes aren't 75% zero-padding (0.82 vs 1.50 B/wt)
            int64_t tk3 = (Kp >= 512 && Kp % 512 != 0) ? 1024 : tk;
            t.qtype     = "q4a" + std::to_string(tk3);
            t.qbytes    = t.ne[2] * packed_rows(t.qtype, t.ne[0]) * t.ne[1];
        } else if (fits3d && t.qtype == "q4_0") {
            t.qtype  = "q4p" + std::to_string(tk);
            t.qbytes = t.ne[2] * packed_rows(t.qtype, t.ne[0]) * t.ne[1];
        } else if (fits3d && i8s_block(t.qtype) > 0) {
            int64_t bsz_p = (t.qtype == "q8_0" || t.qtype == "q6_K" || t.qtype == "q5_K" || t.qtype == "nvfp4") ?
                                16 :
                                i8s_block(t.qtype);
            t.qtype       = "i8p" + std::to_string(bsz_p) + "k" + std::to_string(std::min<int64_t>(tk, 512));
            t.qbytes      = t.ne[2] * packed_rows(t.qtype, t.ne[0]) * t.ne[1];
        } else if (B) {
            t.qtype  = "i8s" + std::to_string(B);
            t.qbytes = t.ne[0] * t.ne[1] * t.ne[2] * t.ne[3] / B * (4 + B);
        } else if (t.qtype.rfind("i8s", 0) && !packed_rows(t.qtype, t.ne[0])) {
            t.qtype.clear();
            t.qbytes = 0;
        }
    }
}

// llama.cpp moves its views into a cache or a recurrent state to each batch's streams and slots, and as constants
// every batch compiled its own module. A view into a source
// buffer that isn't a weight starts instead at offsets[dyn] whole rows, an argument of the module. Returns offsets
static std::vector<int64_t> lift_offsets(std::vector<Tensor> & ts) {
    std::vector<int64_t> offsets;
    for (Tensor & t : ts) {
        if (t.view_src < 0 || t.op == "SET_ROWS") {
            continue;  // SET_ROWS's rows come from its index, its view sits at 0
        }
        const Tensor & b   = ts[t.view_src];
        int64_t        row = outer_stride(t);
        if (b.node || b.weight || !b.data_len || row <= 0) {
            continue;
        }
        int64_t unit  = row;
        int64_t inner = t.nb[0] > 0 && t.ne[0] > 0 ? t.nb[0] * t.ne[0] : 0;
        if (inner > 0 && inner < row && b.nb[1] == inner && t.nb[1] > inner) {
            unit = inner;  // e.g. Gemma 4 per_layer_inputs slice along axis 1
        }
        if (t.view_offs % unit) {
            continue;
        }
        t.dyn      = (int) offsets.size();
        t.dyn_unit = unit == row ? 0 : unit;
        offsets.push_back(t.view_offs / unit);
        t.view_offs = 0;
        if (t.op == "VIEW") {
            t.p[0] = t.p[1] = 0;  // a view keeps its offset in op_params too (a size_t)
        }
    }
    return offsets;
}

// n rounded up to one of per_octave steps between powers of two (at least llama.cpp's 256-cell padding)
static int64_t kv_bucket(int64_t n, int per_octave) {
    int64_t p = 1;
    while (p * 2 <= n) {
        p *= 2;
    }
    int64_t step = std::max<int64_t>(256, p / per_octave);
    return (n + step - 1) / step * step;
}

// llama.cpp attends over n_kv cells, which grows with the cache: with one cache for all streams (-kvu, llama-server)
// nearly every decode step had a new n_kv and compiled a new module.
// Each attention's K/V views (VIEW then PERMUTE of a cache) and mask widen to kv_bucket(n_kv) cells when every
// stream's cache holds them. The mask's added columns are -inf (pad_from: its real width), so they carry no weight.
// at > 0 widens a decode step's per-stream views and mask to `at` cells instead: a later bucket, made ahead
static void bucket_kv(std::vector<Tensor> & ts, int per_octave, int64_t at = 0) {
    auto chain = [&](int id, int64_t n, int64_t B, bool apply) {  // PERMUTE <- VIEW <- a cache with B cells a stream
        if (id < 0 || ts[id].op != "PERMUTE" || ts[id].ne[1] != n) {
            return false;
        }
        int vi = ts[id].src[0];
        if (vi < 0 || ts[vi].op != "VIEW" || ts[vi].ne[2] != n || ts[vi].view_src < 0) {
            return false;
        }
        const Tensor & c      = ts[ts[vi].view_src];
        Tensor &       v      = ts[vi];
        int64_t        stream = v.ne[3] > 1 ? v.nb[3] : c.nb[3] * c.ne[3];
        if (c.node || c.weight || v.nb[2] <= 0 || v.view_offs % stream % v.nb[2] ||
            v.view_offs % stream / v.nb[2] + B > stream / v.nb[2]) {
            return false;
        }
        if (apply) {
            v.ne[2]      = B;
            ts[id].ne[1] = B;
        }
        return true;
    };
    auto input = [&](int id, int64_t n) {
        return id >= 0 && !ts[id].node && ts[id].view_src < 0 && !ts[id].pad_from && ts[id].ne[0] == n;
    };
    auto widen = [&](Tensor & m, int64_t n, int64_t B) {
        m.pad_from = n;
        m.ne[0]    = B;
        m.nb[1]    = B * m.nb[0];
        for (int d = 2; d < 4; d++) {
            m.nb[d] = m.nb[d - 1] * m.ne[d - 1];
        }
        m.data_len = m.nb[3] * m.ne[3];
    };
    std::map<int, std::vector<int>> by_mask;  // a mask is shared by every attention of a kind (full or sliding window)
    for (const Tensor & t : ts) {
        if (t.node && t.op == "FLASH_ATTN_EXT" && t.src[3] >= 0) {
            by_mask[t.src[3]].push_back(t.id);
        }
    }
    // GGML_XLA_KV_WHOLE=1: a stream's whole cache at once (its cells past the view's start), so a module compiles
    // once for the context instead of once a bucket
    static const bool whole = getenv("GGML_XLA_KV_WHOLE") && atoi(getenv("GGML_XLA_KV_WHOLE"));
    auto              cells =
        [&](int id) -> int64_t {  // PERMUTE <- VIEW <- cache: the cells from the view's start to its stream's end
        if (id < 0 || ts[id].op != "PERMUTE" || ts[id].src[0] < 0) {
            return 0;
        }
        const Tensor & v = ts[ts[id].src[0]];
        if (v.op != "VIEW" || v.view_src < 0 || v.nb[2] <= 0) {
            return 0;
        }
        const Tensor & c      = ts[v.view_src];
        int64_t        stream = v.ne[3] > 1 ? v.nb[3] : c.nb[3] * c.ne[3];
        return v.view_offs % stream % v.nb[2] ? 0 : stream / v.nb[2] - v.view_offs % stream / v.nb[2];
    };
    for (auto & [mi, fas] : by_mask) {
        int64_t n = ts[mi].ne[0], B = at ? at : kv_bucket(n, per_octave);
        if (whole && !at && ts[fas[0]].src[5] < 0) {
            B = std::max(B, cells(ts[fas[0]].src[1]));
        }
        if ((at && ts[fas[0]].src[5] >= 0) ||
            std::any_of(fas.begin(), fas.end(), [&](int f) { return ts[f].src[6] >= 0; })) {
            continue;  // an indexed bias's bins are sized to the mask
        }
        // kv_rows (src[5]) names each slice's rows of the whole cache: it widens with the mask, its added rows -1. The
        // cache views span every stream's cells, growing with each step's tokens (a compile a decode step at
        // 192 streams), so they take a bucket of their own length. The gather never reads the added rows
        int rows = ts[fas[0]].src[5];
        if (rows >= 0 && ts[fas[0]].src[1] >= 0) {
            int64_t nv = ts[ts[fas[0]].src[1]].ne[1], Bv = kv_bucket(nv, per_octave);
            bool    fit = Bv != nv;
            for (int f : fas) {
                fit = fit && chain(ts[f].src[1], nv, Bv, false) && chain(ts[f].src[2], nv, Bv, false);
            }
            if (fit) {
                for (int f : fas) {
                    chain(ts[f].src[1], nv, Bv, true), chain(ts[f].src[2], nv, Bv, true);
                }
            }
        }
        if (B == n || !input(mi, n)) {
            continue;
        }
        bool ok = true;
        for (int f : fas) {
            ok = ok && ts[f].src[5] == rows &&
                 (rows >= 0 ? input(rows, n) : chain(ts[f].src[1], n, B, false) && chain(ts[f].src[2], n, B, false));
        }
        if (!ok) {
            continue;
        }
        if (rows >= 0) {
            widen(ts[rows], n, B);
        } else {
            for (int f : fas) {
                chain(ts[f].src[1], n, B, true), chain(ts[f].src[2], n, B, true);
            }
        }
        widen(ts[mi], n, B);
    }
}

// a decode step's attention width: one query a stream, each stream its own slab (no kv_rows), every mask that many
// cells. 0 for any other graph
static int64_t decode_kv_width(const std::vector<Tensor> & ts) {
    int64_t w = 0;
    for (const Tensor & t : ts) {
        if (t.node && t.op == "FLASH_ATTN_EXT" && t.src[3] >= 0) {
            if (t.src[5] >= 0 || ts[t.src[0]].ne[1] != 1 || (w && ts[t.src[3]].ne[0] != w)) {
                return 0;
            }
            w = ts[t.src[3]].ne[0];
        }
    }
    return w;
}

// ---- StableHLO text builder ---------------------------------------------------------------------------
struct Val {
    std::string n;
    Shape       s;
    std::string dt;
};

struct Emitter {
    std::ostringstream body;
    int                counter = 0;
    // the ggml node and the translation step each op comes from, as its MLIR location: XLA keeps it as the op's
    // op_name, so a device profile costs out each node and each step (unpack, gather, cache write)
    std::string        scope;

    std::string fresh() { return "%v" + std::to_string(counter++); }

    std::string loc() const { return scope.empty() ? "" : " loc(\"" + scope + "\")"; }

    static std::string ty(const Shape & s, const std::string & dt) {
        std::string r = "tensor<";
        for (auto d : s) {
            r += std::to_string(d) + "x";
        }
        return r + dt + ">";
    }

    static std::string ty(const Val & v) { return ty(v.s, v.dt); }

    static std::string ints(const std::vector<int64_t> & v) {
        std::string r;
        for (size_t i = 0; i < v.size(); i++) {
            r += (i ? ", " : "") + std::to_string(v[i]);
        }
        return r;
    }

    static std::string flt(double x) {
        if (std::isinf(x)) {
            return x < 0 ? "0xFF800000" : "0x7F800000";
        }
        char b[32];
        snprintf(b, sizeof b, "%.9e", x);
        return b;
    }

    Val op1(const std::string & line_rhs, const Shape & s, const std::string & dt) {
        Val r{ fresh(), s, dt };
        body << "    " << r.n << " = " << line_rhs << loc() << "\n";
        return r;
    }

    Val cst(double x, const std::string & dt) {
        bool        is_int = dt[0] == 'i' || dt[0] == 'u';
        std::string lit    = is_int ? std::to_string((long long) x) : flt(x);
        return op1("stablehlo.constant dense<" + lit + "> : " + ty({}, dt), {}, dt);
    }

    Val cst_vec(const std::vector<float> & xs) {
        std::string lit;
        for (size_t i = 0; i < xs.size(); i++) {
            lit += (i ? ", " : "") + flt(xs[i]);
        }
        Shape s{ (int64_t) xs.size() };
        return op1("stablehlo.constant dense<[" + lit + "]> : " + ty(s, "f32"), s, "f32");
    }

    Val bcast(const Val & v, const Shape & s, const std::vector<int64_t> & dims) {
        if (v.s == s) {
            return v;
        }
        return op1("\"stablehlo.broadcast_in_dim\"(" + v.n + ") {broadcast_dimensions = array<i64" +
                       (dims.empty() ? "" : ": " + ints(dims)) + ">} : (" + ty(v) + ") -> " + ty(s, v.dt),
                   s, v.dt);
    }

    Val splat(double x, const Shape & s, const std::string & dt) { return bcast(cst(x, dt), s, {}); }

    Val cvt(const Val & v, const std::string & dt) {
        if (v.dt == dt) {
            return v;
        }
        return op1("stablehlo.convert " + v.n + " : (" + ty(v) + ") -> " + ty(v.s, dt), v.s, dt);
    }

    Val reshape(const Val & v, const Shape & s) {
        if (v.s == s) {
            return v;
        }
        if (numel(v.s) != numel(s)) {
            fprintf(stderr, "reshape %s -> %s\n", ty(v).c_str(), ty(s, v.dt).c_str());
            exit(1);
        }
        return op1("stablehlo.reshape " + v.n + " : (" + ty(v) + ") -> " + ty(s, v.dt), s, v.dt);
    }

    Val transpose(const Val & v, const std::vector<int64_t> & perm) {
        bool ident = true;
        for (size_t i = 0; i < perm.size(); i++) {
            ident &= perm[i] == (int64_t) i;
        }
        if (ident) {
            return v;
        }
        Shape s;
        for (auto p : perm) {
            s.push_back(v.s[p]);
        }
        return op1("\"stablehlo.transpose\"(" + v.n + ") {permutation = array<i64: " + ints(perm) + ">} : (" + ty(v) +
                       ") -> " + ty(s, v.dt),
                   s, v.dt);
    }

    Val slice(const Val & v, const Shape & start, const Shape & limit, Shape strides = {}) {
        Shape s;
        strides.resize(v.s.size(), 1);
        for (size_t i = 0; i < v.s.size(); i++) {
            s.push_back((limit[i] - start[i] + strides[i] - 1) / strides[i]);
        }
        if (s == v.s) {
            return v;
        }
        return op1("\"stablehlo.slice\"(" + v.n + ") {start_indices = array<i64: " + ints(start) +
                       ">, limit_indices = array<i64: " + ints(limit) + ">, strides = array<i64: " + ints(strides) +
                       ">} : (" + ty(v) + ") -> " + ty(s, v.dt),
                   s, v.dt);
    }

    Val bin(const std::string & op, const Val & a, const Val & b) {
        if (a.s != b.s || a.dt != b.dt) {
            fprintf(stderr, "%s: %s vs %s\n", op.c_str(), ty(a).c_str(), ty(b).c_str());
            exit(1);
        }
        return op1("stablehlo." + op + " " + a.n + ", " + b.n + " : " + ty(a), a.s, a.dt);
    }

    Val un(const std::string & op, const Val & a) {
        return op1("stablehlo." + op + " " + a.n + " : " + ty(a), a.s, a.dt);
    }

    // float a <dir> b as i1 (NaN compares false, as C's does)
    Val fcmp(const std::string & dir, const Val & a, const Val & b) {
        return op1("stablehlo.compare " + dir + ", " + a.n + ", " + b.n + ", FLOAT : (" + ty(a) + ", " + ty(b) +
                       ") -> " + ty(a.s, "i1"),
                   a.s, "i1");
    }

    // integer a <dir> b (EQ, LT, GE, ...) as i1
    Val icmp(const std::string & dir, const Val & a, const Val & b) {
        return op1("stablehlo.compare " + dir + ", " + a.n + ", " + b.n + ", SIGNED : (" + ty(a) + ", " + ty(b) +
                       ") -> " + ty(a.s, "i1"),
                   a.s, "i1");
    }

    Val select(const Val & c, const Val & a, const Val & b) {
        return op1("stablehlo.select " + c.n + ", " + a.n + ", " + b.n + " : " + ty(c) + ", " + ty(a), a.s, a.dt);
    }

    // same bits, another type. Bytes (..., k) to one wider element (...) when k bytes make it
    Val bitcast(const Val & v, const Shape & s, const std::string & dt) {
        return op1("stablehlo.bitcast_convert " + v.n + " : (" + ty(v) + ") -> " + ty(s, dt), s, dt);
    }

    Val bits(const std::string & op, const Val & a, int64_t k) { return bin(op, a, splat((double) k, a.s, a.dt)); }

    Val scale(const Val & a, double x) { return bin("multiply", a, splat(x, a.s, a.dt)); }

    Val iota(const Shape & s, int64_t dim, const std::string & dt) {
        return op1("\"stablehlo.iota\"() {iota_dimension = " + std::to_string(dim) + " : i64} : () -> " + ty(s, dt), s,
                   dt);
    }

    Val reduce(const Val & v, int64_t dim, const std::string & kind) {  // kind: add, maximum or minimum
        Shape s;
        for (size_t i = 0; i < v.s.size(); i++) {
            if ((int64_t) i != dim) {
                s.push_back(v.s[i]);
            }
        }
        bool w = v.dt == "i64", whole = w || v.dt == "i32";
        Val  init =  // an integer's extreme, not infinity cast to one
            kind == "add" || !whole ? cst(kind == "add"     ? 0.0 :
                                          kind == "maximum" ? -INFINITY :
                                                              INFINITY,
                                          v.dt) :
                                      op1(std::string("stablehlo.constant dense<") +
                                              (kind == "maximum" ? (w ? "-9223372036854775808" : "-2147483648") :
                                                                   (w ? "9223372036854775807" : "2147483647")) +
                                              "> : " + ty({}, v.dt),
                                          {}, v.dt);
        std::string a = fresh(), b = fresh(), c = fresh(), sc = ty({}, v.dt);
        return op1("\"stablehlo.reduce\"(" + v.n + ", " + init.n + ") ({\n    ^bb0(" + a + ": " + sc + ", " + b + ": " +
                       sc + "):\n      " + c + " = stablehlo." + kind + " " + a + ", " + b + " : " + sc +
                       "\n      stablehlo.return " + c + " : " + sc + "\n    }) {dimensions = array<i64: " +
                       std::to_string(dim) + ">} : (" + ty(v) + ", " + sc + ") -> " + ty(s, v.dt),
                   s, v.dt);
    }

    Val concat(const std::vector<Val> & vs, int64_t dim) {
        Shape s = vs[0].s;
        s[dim]  = 0;
        std::string args, tys;
        for (size_t i = 0; i < vs.size(); i++) {
            s[dim] += vs[i].s[dim];
            args += (i ? ", " : "") + vs[i].n;
            tys += (i ? ", " : "") + ty(vs[i]);
        }
        return op1("\"stablehlo.concatenate\"(" + args + ") {dimension = " + std::to_string(dim) + " : i64} : (" + tys +
                       ") -> " + ty(s, vs[0].dt),
                   s, vs[0].dt);
    }

    // batch dims 0 and 1 on both sides. Result (batch..., a free..., b free...)
    // A TPU's DEFAULT runs an f32 product as one bf16 pass (8 mantissa bits), coarser than ggml's CPU f16 dot (11).
    // HIGH is three passes. DEFAULT is the default (KL divergence from the CPU's f16 logits 0.00014 against
    // HIGH's 0.000094 and Q8_0 weights' 0.0025. Prefill +25 to 60%, ). GGML_XLA_PRECISION=HIGH|HIGHEST overrides.
    // A score that picks (the lightning indexer's, ahead of TOP_K) asks for HIGHEST: a rounding there changes the pick
    static std::string precision(const char * at_least = nullptr) {
        static const std::string p = getenv("GGML_XLA_PRECISION") ? getenv("GGML_XLA_PRECISION") : "DEFAULT";
        const std::string        q = at_least ? at_least : p;
        return ", precision_config = [#stablehlo<precision " + q + ">, #stablehlo<precision " + q + ">]";
    }

    // batch dims a's 0, 1 with b's 0 and b1. Result (batch, a free, b free)
    Val dot(const Val &         a,
            const Val &         b,
            int64_t             ca,
            int64_t             cb,
            const std::string & out_dt,
            int64_t             b1   = 1,
            const char *        prec = nullptr) {
        Shape s{ a.s[0], a.s[1] };
        for (int64_t i = 2; i < 4; i++) {
            if (i != ca) {
                s.push_back(a.s[i]);
            }
        }
        for (int64_t i = 1; i < 4; i++) {
            if (i != cb && i != b1) {
                s.push_back(b.s[i]);
            }
        }
        return op1("\"stablehlo.dot_general\"(" + a.n + ", " + b.n +
                       ") {dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [0, 1], "
                       "rhs_batching_dimensions = [0, " +
                       std::to_string(b1) + "], lhs_contracting_dimensions = [" + std::to_string(ca) +
                       "], rhs_contracting_dimensions = [" + std::to_string(cb) + "]>" + precision(prec) + "} : (" +
                       ty(a) + ", " + ty(b) + ") -> " + ty(s, out_dt),
                   s, out_dt);
    }

    // no batch dims: contract a's dim ca with b's dim cb. Result (a free..., b free...)
    Val contract(const Val &         a,
                 const Val &         b,
                 int64_t             ca,
                 int64_t             cb,
                 const std::string & out_dt,
                 const char *        prec = nullptr) {
        Shape s;
        for (int64_t i = 0; i < (int64_t) a.s.size(); i++) {
            if (i != ca) {
                s.push_back(a.s[i]);
            }
        }
        for (int64_t i = 0; i < (int64_t) b.s.size(); i++) {
            if (i != cb) {
                s.push_back(b.s[i]);
            }
        }
        return op1("\"stablehlo.dot_general\"(" + a.n + ", " + b.n +
                       ") {dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [" + std::to_string(ca) +
                       "], rhs_contracting_dimensions = [" + std::to_string(cb) + "]>" + precision(prec) + "} : (" +
                       ty(a) + ", " + ty(b) + ") -> " + ty(s, out_dt),
                   s, out_dt);
    }

    // indices that sort v along its last dim (descending when desc), as i32
    Val argsort(const Val & v, bool desc) {
        int64_t     last = (int64_t) v.s.size() - 1;
        Val         io   = iota(v.s, last, "i32");
        std::string r = fresh(), a = fresh(), b = fresh(), c = fresh(), d = fresh(), cmp = fresh();
        std::string sv = ty({}, v.dt), si = ty({}, "i32");
        body << "    " << r << ":2 = \"stablehlo.sort\"(" << v.n << ", " << io.n << ") ({\n    ^bb0(" << a << ": " << sv
             << ", " << b << ": " << sv << ", " << c << ": " << si << ", " << d << ": " << si << "):\n      " << cmp
             << " = stablehlo.compare " << (desc ? "GT" : "LT") << ", " << a << ", " << b << ", FLOAT : (" << sv << ", "
             << sv << ") -> tensor<i1>\n      stablehlo.return " << cmp << " : tensor<i1>\n    }) {dimension = " << last
             << " : i64, is_stable = true} : (" << ty(v) << ", " << ty(io) << ") -> (" << ty(v) << ", " << ty(io)
             << ")\n";
        return { r + "#1", v.s, "i32" };
    }

    // index of the largest element along v's last dim, the first one on a tie (as ggml's CPU argmax), as i32.
    // indices go through f32, exact below 2^24
    Val argmax(const Val & v) {
        int64_t              last = (int64_t) v.s.size() - 1;
        std::vector<int64_t> keep;
        for (int64_t i = 0; i < last; i++) {
            keep.push_back(i);
        }
        Val         m  = bcast(reduce(v, last, "maximum"), v.s, keep);
        Val         io = iota(v.s, last, "f32");
        std::string eq = fresh();
        body << "    " << eq << " = stablehlo.compare EQ, " << v.n << ", " << m.n << ", FLOAT : (" << ty(v) << ", "
             << ty(m) << ") -> " << ty(v.s, "i1") << loc() << "\n";
        Val at = op1("stablehlo.select " + eq + ", " + io.n + ", " + splat((double) v.s[last], v.s, "f32").n + " : " +
                         ty(v.s, "i1") + ", " + ty(io),
                     v.s, "f32");
        return cvt(reduce(at, last, "minimum"), "i32");
    }

    // argmax of each row of a [rows, V] table whose V is split over n chips: each chip's part reduced where it is, to
    // its max and first index, then a row's n candidates compared. The first on a tie, as argmax. No gather of the
    // table
    Val argmax_split(const Val & v, int64_t n) {
        const int64_t R = v.s[0], V = v.s[1], w = V / n;
        Val           t   = reshape(v, { R, n, w });
        Val           m   = reduce(t, 2, "maximum");  // [R, n]
        Val           at  = bin("add", cvt(argmax(t), "f32"), scale(iota(m.s, 1, "f32"), (double) w));
        Val           top = bcast(reduce(m, 1, "maximum"), m.s, { 0 });
        std::string   eq  = fresh();
        body << "    " << eq << " = stablehlo.compare EQ, " << m.n << ", " << top.n << ", FLOAT : (" << ty(m) << ", "
             << ty(top) << ") -> " << ty(m.s, "i1") << loc() << "\n";
        Val pick = op1("stablehlo.select " + eq + ", " + at.n + ", " + splat((double) V, m.s, "f32").n + " : " +
                           ty(m.s, "i1") + ", " + ty(at),
                       m.s, "f32");
        return cvt(reduce(pick, 1, "minimum"), "i32");
    }

    // rows of a 2-D table: out[j, :] = table[idx[j], :]
    Val gather_rows(const Val & table, const Val & idx_n1) {
        Shape s{ idx_n1.s[0], table.s[1] };
        return op1("\"stablehlo.gather\"(" + table.n + ", " + idx_n1.n +
                       ") {dimension_numbers = #stablehlo.gather<offset_dims = [1], "
                       "collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = "
                       "array<i64: 1, " +
                       std::to_string(table.s[1]) + ">, indices_are_sorted = false} : (" + ty(table) + ", " +
                       ty(idx_n1) + ") -> " + ty(s, table.dt),
                   s, table.dt);
    }

    // batched rows of a 3-D table: out[b, j, :] = table[b, idx[j], :] (keeps axis 0 sharding local)
    Val gather_rows_batched(const Val & table, const Val & idx_n1) {
        Shape s{ table.s[0], idx_n1.s[0], table.s[2] };
        return op1("\"stablehlo.gather\"(" + table.n + ", " + idx_n1.n +
                       ") {dimension_numbers = #stablehlo.gather<offset_dims = [0, 2], "
                       "collapsed_slice_dims = [1], start_index_map = [1], index_vector_dim = 1>, slice_sizes = "
                       "array<i64: " +
                       std::to_string(table.s[0]) + ", 1, " + std::to_string(table.s[2]) +
                       ">, indices_are_sorted = false} : (" + ty(table) + ", " + ty(idx_n1) + ") -> " + ty(s, table.dt),
                   s, table.dt);
    }

    // flat buffer elements: out[j] = buf[idx[j]]
    Val gather_flat(const Val & buf, const Val & idx_n1) {
        Shape s{ idx_n1.s[0] };
        return op1("\"stablehlo.gather\"(" + buf.n + ", " + idx_n1.n +
                       ") {dimension_numbers = #stablehlo.gather<offset_dims = [], "
                       "collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = "
                       "array<i64: 1>, "
                       "indices_are_sorted = false} : (" +
                       ty(buf) + ", " + ty(idx_n1) + ") -> " + ty(s, buf.dt),
                   s, buf.dt);
    }

    // flat buffer elements: buf[idx[j]] = upd[j]
    Val scatter_flat(const Val & buf, const Val & idx_n1, const Val & upd) {
        std::string a = fresh(), b = fresh(), sc = ty({}, buf.dt);
        return op1("\"stablehlo.scatter\"(" + buf.n + ", " + idx_n1.n + ", " + upd.n + ") ({\n    ^bb0(" + a + ": " +
                       sc + ", " + b + ": " + sc + "):\n      stablehlo.return " + b + " : " + sc +
                       "\n    }) {scatter_dimension_numbers = #stablehlo.scatter<"
                       "update_window_dims = [], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], "
                       "index_vector_dim = 1>, "
                       "indices_are_sorted = false, unique_indices = false} : (" +
                       ty(buf) + ", " + ty(idx_n1) + ", " + ty(upd) + ") -> " + ty(buf),
                   buf.s, buf.dt);
    }

    // 2-D buffer rows: buf[idx[j, 0], idx[j, 1] : idx[j, 1] + upd.s[1]] = upd[j]. One index pair per row, not per element
    Val scatter_rows(const Val & buf, const Val & idx_n2, const Val & upd) {
        std::string a = fresh(), b = fresh(), sc = ty({}, buf.dt);
        return op1("\"stablehlo.scatter\"(" + buf.n + ", " + idx_n2.n + ", " + upd.n + ") ({\n    ^bb0(" + a + ": " +
                       sc + ", " + b + ": " + sc + "):\n      stablehlo.return " + b + " : " + sc +
                       "\n    }) {scatter_dimension_numbers = #stablehlo.scatter<"
                       "update_window_dims = [" +
                       std::string(buf.s.size() == 3 ? "1, 2" : "1") +
                       "], inserted_window_dims = [0], scatter_dims_to_operand_dims = [" +
                       std::string(idx_n2.s[1] == 2 ? "0, 1" : "0") +
                       "], index_vector_dim = 1>, "
                       "indices_are_sorted = false, unique_indices = true} : (" +
                       ty(buf) + ", " + ty(idx_n2) + ", " + ty(upd) + ") -> " + ty(buf),
                   buf.s, buf.dt);
    }  // unique: SET_ROWS writes distinct cells (llama.cpp's slots). idx_n2 is (row, column), or (row) for whole rows

    // a cache [cells, heads, D] written by runs: buf[start[r] : start[r] + L] = upd[r] for upd [R, L, heads, D]
    Val scatter_runs(const Val & buf, const Val & start_r1, const Val & upd) {
        std::string a = fresh(), b = fresh(), sc = ty({}, buf.dt);
        return op1("\"stablehlo.scatter\"(" + buf.n + ", " + start_r1.n + ", " + upd.n + ") ({\n    ^bb0(" + a + ": " +
                       sc + ", " + b + ": " + sc + "):\n      stablehlo.return " + b + " : " + sc +
                       "\n    }) {scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1, 2, 3], "
                       "scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, "
                       "indices_are_sorted = false, unique_indices = true} : (" +
                       ty(buf) + ", " + ty(start_r1) + ", " + ty(upd) + ") -> " + ty(buf),
                   buf.s, buf.dt);
    }

    Val update_slice(const Val & buf, const Val & upd, int64_t at) {
        return update_slice(buf, upd, cst((double) at, "i64"));
    }

    Val update_slice(const Val & buf, const Val & upd, const Val & i) {
        return op1("\"stablehlo.dynamic_update_slice\"(" + buf.n + ", " + upd.n + ", " + i.n + ") : (" + ty(buf) +
                       ", " + ty(upd) + ", " + ty(i) + ") -> " + ty(buf),
                   buf.s, buf.dt);
    }

    Val update_slice_nd(const Val & buf, const Val & upd, const std::vector<Val> & idx) {
        std::string ins = buf.n + ", " + upd.n, tys = ty(buf) + ", " + ty(upd);
        for (const Val & i : idx) {
            ins += ", " + i.n;
            tys += ", " + ty(i);
        }
        return op1("\"stablehlo.dynamic_update_slice\"(" + ins + ") : (" + tys + ") -> " + ty(buf), buf.s, buf.dt);
    }

    // the values, unchanged, as one step: nothing that reads an output starts before every input is ready
    std::vector<Val> barrier(const std::vector<Val> & vs) {
        std::string r = fresh(), ins, tys;
        for (size_t i = 0; i < vs.size(); i++) {
            ins += (i ? ", " : "") + vs[i].n;
            tys += (i ? ", " : "") + ty(vs[i]);
        }
        body << "    " << r << ":" << vs.size() << " = stablehlo.optimization_barrier " << ins << " : " << tys << "\n";
        std::vector<Val> out;
        for (size_t i = 0; i < vs.size(); i++) {
            out.push_back({ r + "#" + std::to_string(i), vs[i].s, vs[i].dt });
        }
        return out;
    }

    // a slice of `size` from a start known only when the module runs: one i64 scalar per axis
    Val dslice(const Val & v, const std::vector<Val> & start, const Shape & size) {
        std::string idx, tys;
        for (auto & s : start) {
            idx += ", " + s.n;
            tys += ", " + ty(s);
        }
        return op1("\"stablehlo.dynamic_slice\"(" + v.n + idx + ") {slice_sizes = array<i64: " + ints(size) + ">} : (" +
                       ty(v) + tys + ") -> " + ty(size, v.dt),
                   size, v.dt);
    }

    // jnp.tile: repeat the whole array until it has shape s (each dim of v divides s)
    Val tile(const Val & v, const Shape & s) {
        if (v.s == s) {
            return v;
        }
        bool simple = true;
        for (size_t i = 0; i < s.size(); i++) {
            simple &= v.s[i] == s[i] || v.s[i] == 1;
        }
        if (simple) {
            return bcast(v, s, { 0, 1, 2, 3 });
        }
        Shape                big;
        std::vector<int64_t> dims;
        for (size_t i = 0; i < s.size(); i++) {
            big.push_back(s[i] / v.s[i]);
            big.push_back(v.s[i]);
            dims.push_back(2 * i + 1);
        }
        return reshape(bcast(v, big, dims), s);
    }

    // jnp.repeat along `axis` by r: each element repeated r times in place
    Val repeat(const Val & v, int64_t axis, int64_t r) {
        if (r == 1) {
            return v;
        }
        Shape                big, s = v.s;
        std::vector<int64_t> dims;
        for (int64_t i = 0; i < (int64_t) v.s.size(); i++) {
            dims.push_back((int64_t) big.size());
            big.push_back(v.s[i]);
            if (i == axis) {
                big.push_back(r);
            }
        }
        s[axis] *= r;
        return reshape(bcast(v, big, dims), s);
    }
};

// ---- the graph ------------------------------------------------------------------------------------------
static const std::set<std::string> VIEW_OPS = { "VIEW", "RESHAPE", "PERMUTE", "TRANSPOSE" };

struct Translator {
    std::vector<Tensor> ts;
    Emitter             e;
    std::map<int, Val>  mem;                    // base tensor id -> its current flat buffer
    std::string         wdtype;
    bool                live_cache    = false;  // the KV cache is an argument (a live graph), not zeros (a dump)
    // GGML_XLA_KVU_STRIDE=2 with kv_rows checked on the host (ggml-xla.cpp, strided_order): 1 the decode order holds,
    // so only the strided attention is emitted. 0 it does not, only the gather. -1 unchecked, both under an if
    int                 strided_order = -1;
    int64_t             write_run     = 0;  // ggml-xla.cpp write_run: every SET_ROWS index is runs of this many cells
    std::set<int>       written;            // source buffers (not nodes) the graph writes, returned after the outputs
    std::vector<Shape>  result_dims;        // each result's shape, in run's order
    std::vector<int>    result_axes;  // each result's split_axis under GGML_XLA_TP (its aliased argument's), -1 whole
    std::map<int, Val>  raw;          // a K-quant weight's raw blocks, for an op that decodes only the part it uses
    Val                 offsets;  // the lifted views' starts in rows (lift_offsets): the module's last argument, if any
    int                 n_dyn = 0;
    std::map<std::string, std::string> kernels;  // spliced kernel files this module calls: name -> their functions
    // a KV cache's head dim, from the attention that reads it: the cache is held [cells, heads, head dim], tiled the way
    // attention reads it. Held [cells, heads x head dim], every 4-D read relaid out the whole cache (24 ms of
    // a 67 ms step at 256 streams, -c 65,536)
    std::map<int, int64_t>             kv_head;

    static std::map<std::string, int64_t> & kv_heads_by_name() {
        static std::map<std::string, int64_t> m;
        return m;
    }

    int base(const Tensor & t) const { return t.view_src >= 0 ? t.view_src : t.id; }

    // where a lifted view starts in its base's flat buffer, in elements
    Val dyn_start(const Tensor & t) {
        Val     q    = e.reshape(e.slice(offsets, { t.dyn }, { t.dyn + 1 }), {});
        int64_t unit = t.dyn_unit ? t.dyn_unit : outer_stride(t);
        return e.bin("multiply", q, e.cst((double) (unit / elem_size(t.type)), "i64"));
    }

    std::set<int> live(const std::vector<int> & outs) {
        std::map<int, std::vector<int>> writers;
        for (auto & t : ts) {
            if (t.node && !VIEW_OPS.count(t.op) && t.view_src >= 0) {
                writers[t.view_src].push_back(t.id);
            }
        }
        std::set<int>    seen;
        std::vector<int> todo = outs;
        while (!todo.empty()) {
            int i = todo.back();
            todo.pop_back();
            if (!seen.insert(i).second) {
                continue;
            }
            const Tensor & t = ts[i];
            for (int s : t.src) {
                if (s >= 0) {
                    todo.push_back(s);
                }
            }
            int b = base(t);
            todo.push_back(b);
            for (int w : writers[b]) {
                todo.push_back(w);
            }
        }
        return seen;
    }

    // (offset, dense shape, permutation) when the view is a dense block with reordered dims, as ggml_jax.layout
    bool layout(const Tensor & t, int64_t & off, Shape & shape, std::vector<int64_t> & perm) const {
        int64_t          es   = elem_size(t.type);
        int64_t          offs = t.view_src >= 0 ? t.view_offs : 0;
        std::vector<int> dims;
        for (int d = 0; d < 4; d++) {
            if (t.ne[d] > 1) {
                dims.push_back(d);
            }
        }
        std::stable_sort(dims.begin(), dims.end(), [&](int a, int b) { return t.nb[a] > t.nb[b]; });
        bool    dense  = true;
        int64_t stride = es;
        for (auto it = dims.rbegin(); it != dims.rend(); ++it) {
            dense &= t.nb[*it] == stride;
            stride *= t.ne[*it];
        }
        if (!dense || offs % es) {
            return false;
        }
        std::vector<int> order = dims;
        for (int d = 0; d < 4; d++) {
            if (t.ne[d] <= 1) {
                order.push_back(d);
            }
        }
        shape.clear();
        perm.clear();
        for (int d : order) {
            shape.push_back(t.ne[d]);
        }
        for (int d : { 3, 2, 1, 0 }) {
            perm.push_back(std::find(order.begin(), order.end(), d) - order.begin());
        }
        off = offs / es;
        return true;
    }

    // flat element index of every element of the view, (ne3, ne2, ne1, ne0), built from iotas
    Val strided_index(const Tensor & t) {
        int64_t es  = elem_size(t.type);
        Shape   s   = shape_of(t);
        Val     idx = e.splat((double) ((t.view_src >= 0 ? t.view_offs : 0) / es), s, "i64");
        for (int d = 0; d < 4; d++) {
            if (t.ne[d] == 1) {
                continue;
            }
            if (t.nb[d] % es) {
                fprintf(stderr, "stride not a multiple of the element size in %s\n", t.name.c_str());
                exit(1);
            }
            idx = e.bin("add", idx, e.scale(e.iota(s, 3 - d, "i64"), (double) (t.nb[d] / es)));
        }
        if (t.dyn >= 0) {
            idx = e.bin("add", idx, e.bcast(dyn_start(t), s, {}));
        }
        return e.reshape(idx, { numel(s), 1 });
    }

    // a view with gaps whose strides nest (each a multiple of the next, wide enough for its extent): slice the flat
    // span, reshape it so every stride is its own axis, and slice each axis down to the view's extent. A gather with
    // one index per element is the TPU's slowest path (LFM3's ShortConv chunks: 76% of a 64-sequence decode step)
    bool nested(const Tensor & t, const Val & buf, Val & out) {
        int64_t          es = elem_size(t.type), offs = t.view_src >= 0 ? t.view_offs : 0;
        std::vector<int> dims;
        for (int d = 0; d < 4; d++) {
            if (t.ne[d] > 1) {
                dims.push_back(d);
            }
        }
        if (dims.empty() || offs % es) {
            return false;
        }
        std::stable_sort(dims.begin(), dims.end(), [&](int a, int b) { return t.nb[a] > t.nb[b]; });
        Shape big, keep;
        for (size_t i = 0; i < dims.size(); i++) {
            int64_t st = t.nb[dims[i]] / es, inner = i + 1 < dims.size() ? t.nb[dims[i + 1]] / es : 1;
            if (t.nb[dims[i]] % es || inner < 1 || st % inner ||
                (i + 1 < dims.size() && st / inner < t.ne[dims[i + 1]])) {
                return false;
            }
            if (i == 0) {
                big.push_back(t.ne[dims[0]]);
                keep.push_back(t.ne[dims[0]]);
            }
            big.push_back(st / inner);
            keep.push_back(i + 1 < dims.size() ? t.ne[dims[i + 1]] : 1);
        }
        int64_t off = offs / es, span = numel(big), n = buf.s[0], row = numel(Shape(big.begin() + 1, big.end()));
        Val     v;
        if (n % row ==
            0) {  // the offset as a start in each axis of the whole buffer: no shift of the flat array, which the TPU re-tiles
            Shape whole = big, start(big.size()), lim(big.size());
            whole[0]    = n / row;
            bool fits   = true;
            for (int64_t j = (int64_t) big.size() - 1, r = off; j >= 0; j--) {
                start[j] = j ? r % big[j] : r;
                r        = j ? r / big[j] : 0;
                lim[j]   = start[j] + keep[j];
                fits     = fits && lim[j] <= whole[j];
            }
            int64_t step = t.dyn >= 0 ? (t.dyn_unit ? t.dyn_unit : outer_stride(t)) / es :
                                        0;  // a lifted view moves along axis 0 by whole rows
            if (fits && t.dyn >= 0 && step % row == 0) {
                std::vector<Val> at{ e.bin("multiply", e.reshape(e.slice(offsets, { t.dyn }, { t.dyn + 1 }), {}),
                                           e.cst((double) (step / row), "i64")) };
                for (size_t j = 1; j < big.size(); j++) {
                    at.push_back(e.cst((double) start[j], "i64"));
                }
                at[0] = e.bin("add", at[0], e.cst((double) start[0], "i64"));
                v     = e.dslice(e.reshape(buf, whole), at, keep);
            } else if (fits && t.dyn < 0) {
                v = e.slice(e.reshape(buf, whole), start, lim);
            }
        }
        if (v.n.empty() &&
            t.dyn >= 0) {  // a lifted view that isn't whole rows of the buffer: the span from its runtime start
            Val flat =
                e.concat({ buf, e.splat(0.0, { span }, buf.dt) }, 0);  // so a start near the end is never clamped back
            v = e.slice(
                e.reshape(e.dslice(flat, { e.bin("add", dyn_start(t), e.cst((double) off, "i64")) }, { span }), big),
                Shape(big.size(), 0), keep);
        }
        if (v.n.empty()) {
            Val flat = off + span > n ? e.concat({ buf, e.splat(0.0, { off + span - n }, buf.dt) }, 0) :
                                        buf;  // a tail view's last stride runs past the end
            v        = e.slice(e.reshape(e.slice(flat, { off }, { off + span }), big), Shape(big.size(), 0), keep);
        }
        Shape            shape;
        std::vector<int> order = dims;
        for (int d : dims) {
            shape.push_back(t.ne[d]);
        }
        for (int d = 0; d < 4; d++) {
            if (t.ne[d] <= 1) {
                order.push_back(d);
                shape.push_back(t.ne[d]);
            }
        }
        std::vector<int64_t> perm;
        for (int d : { 3, 2, 1, 0 }) {
            perm.push_back(std::find(order.begin(), order.end(), d) - order.begin());
        }
        out = e.transpose(e.reshape(v, shape), perm);
        return true;
    }

    // e.scope plus a step's name until the end of the block: a step's ops cost out apart from the node's own
    struct step {
        Emitter &   e;
        std::string outer;

        step(Emitter & em, const std::string & what) : e(em), outer(em.scope) { e.scope += "/" + what; }

        ~step() { e.scope = outer; }
    };

    Val read(const Tensor & t) {
        step  at(e, "read " + t.name);
        Val & held = mem.at(base(t));
        // no elements (a ubatch with no output keeps no rows past the last layer's selection): nothing to fetch, and a
        // gather over an empty buffer is invalid
        if (numel(shape_of(t)) == 0) {
            return e.splat(0.0, shape_of(t), held.dt);
        }
        int64_t              off;
        Shape                shape;
        std::vector<int64_t> perm;
        bool                 ok = layout(t, off, shape, perm);
        if (t.dyn < 0 && held.s.size() > 1 && ok && off == 0 &&
            numel(shape) == numel(held.s)) {  // a shaped weight read whole: no flat detour
            return e.transpose(e.reshape(held, shape), perm);
        }
        Val           buf = held.s.size() > 1 ? e.reshape(held, { numel(held.s) }) : held;
        // a span of whole rows (a KV cache view's cells) sliced as rows of the buffer: a slice of the flat bytes makes the
        // TPU re-tile the whole buffer first. The barrier keeps a reader's layout (attention batched over heads) on the
        // rows read, not pushed back onto the whole buffer
        const int64_t es = elem_size(t.type), row = t.nb[1] % es ? 0 : t.nb[1] / es, n = numel(shape),
                      N    = numel(held.s);
        const int64_t step = t.dyn >= 0 ? outer_stride(t) / es : 0;
        // a node's whole result read by the next: no barrier, which split Gemma's final softcap into three passes over
        // the f32 logits
        if (ok && t.dyn < 0 && off == 0 && n == N && !kv_head.count(base(t))) {
            return e.transpose(e.reshape(buf, shape), perm);
        }
        if (ok && row > 1 && N % row == 0 && n % row == 0 && (t.dyn >= 0 ? step % row == 0 : off % row == 0)) {
            Val   at = t.dyn >= 0 ? e.bin("multiply", e.reshape(e.slice(offsets, { t.dyn }, { t.dyn + 1 }), {}),
                                          e.cst((double) (step / row), "i64")) :
                                    e.cst((double) (off / row), "i64");
            Shape rows{ N / row, row }, take{ n / row, row };
            std::vector<Val> from{ at, e.cst(0.0, "i64") };
            const Shape      hs =
                kv_head.count(base(t)) ? arg_dims(ts[base(t)]) : held.s;  // flat after a SET_ROWS in this graph
            if (hs.size() == 3 &&
                row % (hs[1] * hs[2]) == 0) {  // a cache held [cells, heads, head dim] keeps that tiling
                rows = { N / row, row / (hs[1] * hs[2]), hs[1], hs[2] };
                take = { n / row, rows[1], rows[2], rows[3] };
                from = { at, e.cst(0.0, "i64"), e.cst(0.0, "i64"), e.cst(0.0, "i64") };
            }
            Val v = e.barrier({ e.dslice(e.reshape(buf, rows), from, take) })[0];
            return e.transpose(e.reshape(v, shape), perm);
        }
        if (ok) {
            Val v = t.dyn >= 0 ? e.dslice(buf, { dyn_start(t) }, { numel(shape) }) :
                                 e.slice(buf, { off }, { off + numel(shape) });
            return e.transpose(e.reshape(v, shape), perm);
        }
        Val v;
        if (nested(t, buf, v)) {
            return v;
        }
        return e.reshape(e.gather_flat(buf, strided_index(t)), shape_of(t));
    }

    void write(const Tensor & t, const Val & val) {
        step at(e, "write " + t.name);
        if (!ts[base(t)].node) {
            written.insert(base(t));
        }
        Val &                buf    = mem.at(base(t));
        const Shape          orig_s = buf.s;
        const int64_t        N      = numel(orig_s);
        int64_t              off;
        Shape                shape;
        std::vector<int64_t> perm;
        Val                  v = e.cvt(val, buf.dt);
        if (layout(t, off, shape, perm)) {
            std::vector<int64_t> inv(perm.size());
            for (size_t i = 0; i < perm.size(); i++) {
                inv[perm[i]] = i;
            }
            Val           tv = e.transpose(v, inv);
            const int64_t es = elem_size(t.type), row = t.nb[1] % es ? 0 : t.nb[1] / es, n = numel(shape);
            const int64_t step = t.dyn >= 0 ? outer_stride(t) / es : 0;
            if (t.dyn < 0 && off == 0 && n == N) {
                // whole-buffer overwrite: keep orig_s directly with no 1D detour or DUS
                buf = e.reshape(tv, orig_s);
            } else if (row > 1 && N % row == 0 && n % row == 0 && (t.dyn >= 0 ? step % row == 0 : off % row == 0)) {
                // span of whole rows (e.g. GDN cache_s / conv_state): 2D row-aligned DUS avoids 1D full-buffer re-tiling
                Val   idx = t.dyn >= 0 ? e.bin("multiply", e.reshape(e.slice(offsets, { t.dyn }, { t.dyn + 1 }), {}),
                                               e.cst((double) (step / row), "i64")) :
                                         e.cst((double) (off / row), "i64");
                Shape rows{ N / row, row }, put{ n / row, row };
                Val   b2  = orig_s == rows ? buf : e.reshape(buf, rows);
                Val   u2  = e.reshape(tv, put);
                Val   res = e.update_slice_nd(b2, u2, { idx, e.cst(0.0, "i64") });
                buf       = orig_s == rows ? res : e.reshape(res, orig_s);
            } else {
                Val b1   = buf.s.size() > 1 ? e.reshape(buf, { N }) : buf;
                Val flat = e.reshape(tv, { n });
                buf      = t.dyn >= 0 ? e.update_slice(b1, flat, dyn_start(t)) : e.update_slice(b1, flat, off);
            }
        } else {
            Val b1 = buf.s.size() > 1 ? e.reshape(buf, { N }) : buf;
            buf    = e.scatter_flat(b1, strided_index(t), e.reshape(v, { numel(v.s) }));
        }
    }

    // ---- K-quant weights: raw blocks in, dense bf16 out, in the order of ggml's dequantize_row_q*_K --------
    Val bytes(const Val & r, int64_t from, int64_t to) { return e.slice(r, { 0, from }, { r.s[0], to }); }

    Val half_at(const Val & r, int64_t at) { return f32(e.bitcast(bytes(r, at, at + 2), { r.s[0] }, "f16")); }

    struct BlockView {
        Emitter & e;
        int64_t   B, bsz, shards;
        Val       r2;

        BlockView(Emitter & e, const Val & raw, int64_t B, int64_t bsz, int64_t shards) :
            e(e),
            B(B),
            bsz(bsz),
            shards(shards) {
            r2 = shards > 1  ? e.reshape(raw, { shards, (B / shards) * bsz }) :
                 shards == 1 ? raw :
                               e.reshape(raw, { B, bsz });
        }

        Val slice_raw(int64_t from, int64_t to) const {
            int64_t Bs = B / shards;
            return e.slice(r2, { 0, from * Bs }, { shards, to * Bs });
        }

        Val slice(int64_t from, int64_t to) const {
            if (shards > 1) {
                return e.reshape(slice_raw(from, to), { B, to - from });
            }
            if (shards == 1) {
                return e.reshape(e.slice(r2, { from * B }, { to * B }), { B, to - from });
            }
            return e.slice(r2, { 0, from }, { B, to });
        }

        Val half_at(int64_t at) const { return e.cvt(e.bitcast(slice(at, at + 2), { B }, "f16"), "f32"); }
    };

    // the 8 sub-block scales and mins of Q4_K/Q5_K, packed 6 bits each into 12 bytes (get_scale_min_k4)
    void k_scales(const BlockView & r, Val & sc, Val & mn) {
        Val a = r.slice(4, 8), b = r.slice(8, 12), c = r.slice(12, 16);
        Val sc_hi = e.bin("or", e.bits("and", c, 15), e.bits("shift_left", e.bits("shift_right_logical", a, 6), 4));
        Val mn_hi = e.bin("or", e.bits("shift_right_logical", c, 4),
                          e.bits("shift_left", e.bits("shift_right_logical", b, 6), 4));
        sc        = f32(e.concat({ e.bits("and", a, 63), sc_hi }, 1));
        mn        = f32(e.concat({ e.bits("and", b, 63), mn_hi }, 1));
    }

    // spread (M, K) scales across 128-wide rows (each scale covers 128/K columns) via a (K, 128) one-hot at HIGHEST,
    // exact on 0 and 1: a 16- or 32-wide f32 broadcast is padded 4-8x by the TPU's 128-wide tiles and XLA keeps it
    //, while a select per column grew the program by 2.5 GB
    Val spread128(const Val & v) {
        int64_t K = v.s.back(), w = 128 / K;
        Shape   eye{ K, 128 };
        Val     sub = e.bin("divide", e.iota(eye, 1, "i32"), e.splat((double) w, eye, "i32"));
        Val     hot =
            e.select(e.icmp("EQ", sub, e.iota(eye, 0, "i32")), e.splat(1.0, eye, "f32"), e.splat(0.0, eye, "f32"));
        return e.contract(v, hot, (int64_t) v.s.size() - 1, 0, "f32", "HIGHEST");
    }

    // y[sub-block i, l] = d * sc[i] * q - dmin * m[i], q the 4-bit values (B, 8, 32) with Q5_K's fifth bit already added
    Val k_affine(const BlockView & r, const Val & q) {
        int64_t B = r.B;
        Val     sc, mn;
        k_scales(r, sc, mn);
        Shape s2{ B, 8 }, rows{ 2 * B, 128 };
        Val   d1 = e.reshape(e.bin("multiply", e.bcast(r.half_at(0), s2, { 0 }), sc), { 2 * B, 4 });
        Val   m1 = e.reshape(e.bin("multiply", e.bcast(r.half_at(2), s2, { 0 }), mn), { 2 * B, 4 });
        return e.bin("subtract", e.bin("multiply", spread128(d1), f32(e.reshape(q, rows))), spread128(m1));
    }

    // low and high nibbles of (B, 128) bytes as 8 sub-blocks of 32: each 32 bytes give a low sub-block, then a high one
    Val nibbles(const Val & qs) {
        int64_t B  = qs.s[0];
        Val     q  = e.reshape(qs, { B, 4, 1, 32 });
        Val     lo = e.bits("and", q, 15), hi = e.bits("shift_right_logical", q, 4);
        return e.reshape(e.concat({ lo, hi }, 2), { B, 8, 32 });
    }

    // IQ4_NL and IQ4_XS's 16 values (kvalues_iq4nl), one per 4-bit code, as f32 of q's shape
    Val iq4_values(const Val & q) {
        static const std::vector<float> k = {
            -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
        };
        Val v = e.gather_flat(e.cst_vec(k), e.reshape(e.cvt(q, "i32"), { numel(q.s), 1 }));
        return e.reshape(v, q.s);
    }

    Val decode(const Tensor & t, const Val & raw, int64_t shards = 0) {
        step at(e, "unpack " + t.qtype);
        return decode_values(t, raw, shards);
    }

    Val decode_values(const Tensor & t, const Val & raw, int64_t shards = 0) {
        int64_t n = numel(shape_of(t));
        Val     y;
        if (int64_t B = t.qtype == "i8s16" ? 16 : t.qtype == "i8s32" ? 32 : 0) {  // f32 scale, int8 q[B]
            BlockView r(e, raw, t.qbytes / (4 + B), 4 + B, shards);
            int64_t   k         = 128 / B;
            auto      sc_planes = [&](const Val & b0, const Val & b1, const Val & b2, const Val & b3, const Shape & s) {
                Val u0 = e.cvt(e.reshape(b0, s), "ui32");
                Val u1 = e.bits("shift_left", e.cvt(e.reshape(b1, s), "ui32"), 8);
                Val u2 = e.bits("shift_left", e.cvt(e.reshape(b2, s), "ui32"), 16);
                Val u3 = e.bits("shift_left", e.cvt(e.reshape(b3, s), "ui32"), 24);
                return e.bitcast(e.bin("or", e.bin("or", u0, u1), e.bin("or", u2, u3)), s, "f32");
            };
            if (shards > 1 && (r.B / shards) % k == 0) {
                // keep shards on axis 0 (never merge with Bs): splitting only the 128-aligned inner dim
                // [shards, Bs*B] -> [shards, Bs/k, 128] is a zero-cost bitcast on TPU (no 1D relayout while loop).
                // f32 scales are 4 contiguous SoA byte-planes (eliminates 4 stride-4 u8 slices = 45% of B=1, 28% of B=32)
                int64_t Bs = r.B / shards;
                Shape   rows{ shards, Bs / k, 128 };
                Val     sc = sc_planes(r.slice_raw(0, 1), r.slice_raw(1, 2), r.slice_raw(2, 3), r.slice_raw(3, 4),
                                       { shards, Bs });
                Val     q  = f32(e.bitcast(e.reshape(r.slice_raw(4, 4 + B), rows), rows, "i8"));
                y          = e.bin("multiply", spread128(e.reshape(sc, { shards, Bs / k, k })), q);
            } else {
                Val sc = shards > 0 ? sc_planes(r.slice(0, 1), r.slice(1, 2), r.slice(2, 3), r.slice(3, 4), { r.B }) :
                                      e.bitcast(r.slice(0, 4), { r.B }, "f32");
                if (r.B % k == 0) {
                    Shape rows{ r.B / k, 128 };
                    Val   q = f32(e.bitcast(e.reshape(r.slice(4, 4 + B), rows), rows, "i8"));
                    y       = e.bin("multiply", spread128(e.reshape(sc, { r.B / k, k })), q);
                } else {
                    Shape s2{ r.B, B };
                    y = e.bin("multiply", e.bcast(sc, s2, { 0 }), f32(e.bitcast(r.slice(4, 4 + B), s2, "i8")));
                }
            }
        } else if (t.qtype == "q4_0") {  // d, qs[16]: value j is d * (nibble - 8), low nibbles first
            BlockView r(e, raw, t.qbytes / 18, 18, shards);
            Shape     s2{ r.B, 32 };
            Val       qs = r.slice(2, 18);
            Val       q  = f32(e.concat({ e.bits("and", qs, 15), e.bits("shift_right_logical", qs, 4) }, 1));
            y = e.bin("multiply", e.bcast(r.half_at(0), s2, { 0 }), e.bin("subtract", q, e.splat(8.0, s2, "f32")));
        } else if (t.qtype == "q4_1" || t.qtype == "q5_0" || t.qtype == "q5_1") {
            // d, [m], [qh as one u32: bit j is value j's fifth bit], qs[16]: value j is d * q + m, or d * (q - 16) for q5_0
            const bool    m = t.qtype != "q5_0", h = t.qtype != "q4_1";
            const int64_t at = m ? 4 : 2, sz = at + (h ? 4 : 0) + 16;
            BlockView     r(e, raw, t.qbytes / sz, sz, shards);
            Shape         s2{ r.B, 32 };
            Val           qs = r.slice(sz - 16, sz);
            Val           q  = e.concat({ e.bits("and", qs, 15), e.bits("shift_right_logical", qs, 4) }, 1);
            if (h) {
                Val qh = e.bcast(e.bitcast(r.slice(at, at + 4), { r.B }, "ui32"), s2, { 0 });
                Val hb =
                    e.bits("and", e.bin("shift_right_logical", qh, e.bcast(e.iota({ 32 }, 0, "ui32"), s2, { 1 })), 1);
                q = e.bin("or", e.cvt(q, "ui32"), e.bits("shift_left", hb, 4));
            }
            if (r.B % 4 == 0) {
                Shape rows{ r.B / 4, 128 };
                Val   d  = spread128(e.reshape(r.half_at(0), { r.B / 4, 4 }));
                Val   qf = f32(e.reshape(q, rows));
                y = m ? e.bin("add", e.bin("multiply", d, qf), spread128(e.reshape(r.half_at(2), { r.B / 4, 4 }))) :
                        e.bin("multiply", d, e.bin("subtract", qf, e.splat(16.0, rows, "f32")));
            } else {
                Val d = e.bcast(r.half_at(0), s2, { 0 });
                y     = m ? e.bin("add", e.bin("multiply", d, f32(q)), e.bcast(r.half_at(2), s2, { 0 })) :
                            e.bin("multiply", d, e.bin("subtract", f32(q), e.splat(16.0, s2, "f32")));
            }
        } else if (t.qtype == "iq4_nl") {  // d, qs[16]: value j is d * kvalues_iq4nl[nibble], low nibbles first
            BlockView r(e, raw, t.qbytes / 18, 18, shards);
            Shape     s2{ r.B, 32 };
            Val       qs = r.slice(2, 18);
            Val       q  = e.concat({ e.bits("and", qs, 15), e.bits("shift_right_logical", qs, 4) }, 1);
            y            = e.bin("multiply", e.bcast(r.half_at(0), s2, { 0 }), iq4_values(q));
        } else if (t.qtype == "iq4_xs") {  // d, scales_h (u16), scales_l[4], qs[128]: 8 sub-blocks of 32, 6-bit scales
            BlockView r(e, raw, t.qbytes / 136, 136, shards);
            int64_t   B = r.B;
            Shape     s2{ B, 8 }, rows{ 2 * B, 128 };
            Val       sl = e.reshape(r.slice(4, 8), { B, 4, 1 });
            Val lo = e.cvt(e.reshape(e.concat({ e.bits("and", sl, 15), e.bits("shift_right_logical", sl, 4) }, 2), s2),
                           "i32");
            Val sh = e.bcast(e.cvt(e.bitcast(r.slice(2, 4), { B }, "ui16"), "i32"), s2, { 0 });
            Val hi = e.bits(
                "and", e.bin("shift_right_logical", sh, e.bcast(e.scale(e.iota({ 8 }, 0, "i32"), 2), s2, { 1 })), 3);
            Val ls = e.bin("or", lo, e.bits("shift_left", hi, 4));
            Val dl = e.bin("multiply", e.bcast(r.half_at(0), s2, { 0 }),
                           e.bin("subtract", f32(ls), e.splat(32.0, s2, "f32")));
            Val qs = e.reshape(r.slice(8, 136), { B, 8, 16 });
            Val q  = e.concat({ e.bits("and", qs, 15), e.bits("shift_right_logical", qs, 4) }, 2);
            y      = e.bin("multiply", spread128(e.reshape(dl, { 2 * B, 4 })), iq4_values(e.reshape(q, rows)));
        } else if (t.qtype == "q8_0") {  // d, int8 qs[32]
            BlockView r(e, raw, t.qbytes / 34, 34, shards);
            Shape     s2{ r.B, 32 };
            y = e.bin("multiply", e.bcast(r.half_at(0), s2, { 0 }), f32(e.bitcast(r.slice(2, 34), s2, "i8")));
        } else if (t.qtype == "q2_0") {  // d, qs[16]: value j is d * (q - 1), q bits (j % 4) * 2 of byte j / 4
            BlockView r(e, raw, t.qbytes / 18, 18, shards);
            Shape     s3{ r.B, 16, 4 };
            Val       qs = e.bcast(r.slice(2, 18), s3, { 0, 1 });
            Val       qu = e.bits(
                "and", e.bin("shift_right_logical", qs, e.bcast(e.scale(e.iota({ 4 }, 0, "ui8"), 2), s3, { 2 })), 3);
            if (r.B % 2 == 0) {
                Shape rows{ r.B / 2, 128 };
                Val   q = f32(e.reshape(qu, rows));
                y       = e.bin("multiply", spread128(e.reshape(r.half_at(0), { r.B / 2, 2 })),
                                e.bin("subtract", q, e.splat(1.0, rows, "f32")));
            } else {
                y = e.bin("multiply", e.bcast(r.half_at(0), s3, { 0 }),
                          e.bin("subtract", f32(qu), e.splat(1.0, s3, "f32")));
            }
        } else if (t.qtype ==
                   "nvfp4") {  // UE4M3 d[4], qs[32]: sub-block s is the low nibbles of qs[8s, 8s + 8], then the high
            BlockView r(e, raw, t.qbytes / 36, 36, shards);
            int64_t   B = r.B;
            Shape     s2{ B, 4 }, s3{ B, 4, 16 };
            Val       qs = e.reshape(r.slice(4, 36), { B, 4, 8 });
            Val       nu = e.concat({ e.bits("and", qs, 15), e.bits("shift_right_logical", qs, 4) }, 2);
            Shape     ws = B % 2 == 0 ? Shape{ B / 2, 128 } : s3;
            Val       n  = e.cvt(B % 2 == 0 ? e.reshape(nu, ws) : nu, "i32");
            // E2M1 doubled (0, 1, 2, 3, 4, 6, 8, 12. Bit 3 the sign): (2 * (ex > 0) + m) << (max(ex, 1) - 1)
            Val       ex = e.bits("and", e.bits("shift_right_logical", n, 1), 3), m = e.bits("and", n, 1);
            Val       mag = e.bin("shift_left", e.bin("add", e.scale(e.bits("minimum", ex, 1), 2), m),
                                  e.bits("subtract", e.bits("maximum", ex, 1), 1));
            Val sgn = e.bin("subtract", e.splat(1.0, ws, "f32"), e.scale(f32(e.bits("shift_right_logical", n, 3)), 2));
            // UE4M3 halved (the doubling's undo): (8 * (ex > 0) + man) * 2^(max(ex, 1) - 11), 2^k as the f32 bits (k + 127) << 23.
            // 0x7F (NaN) reads as 0, as ggml_ue4m3_to_fp32 does (fp4_formula_check: every byte value equal)
            Val x   = e.cvt(r.slice(0, 4), "i32");
            Val xe = e.bits("and", e.bits("shift_right_logical", x, 3), 15), xm = e.bits("and", x, 7);
            Val mant = e.bin("multiply", e.bin("add", e.scale(e.bits("minimum", xe, 1), 8), xm),
                             e.bits("minimum", e.bits("xor", x, 0x7F), 1));
            Val p2 = e.bitcast(e.bits("shift_left", e.bits("add", e.bits("maximum", xe, 1), 127 - 11), 23), s2, "f32");
            Val d  = e.bin("multiply", f32(mant), p2);
            Val ds = B % 2 == 0 ? spread128(e.reshape(d, { B / 2, 8 })) : e.bcast(d, s3, { 0, 1 });
            y      = e.bin("multiply", ds, e.bin("multiply", f32(mag), sgn));
        } else if (t.qtype == "q4_K") {  // d, dmin, scales[12], qs[128]
            BlockView r(e, raw, t.qbytes / 144, 144, shards);
            y = k_affine(r, nibbles(r.slice(16, 144)));
        } else if (t.qtype == "q5_K") {  // d, dmin, scales[12], qh[32], qs[128]: sub-block i's fifth bit is bit i of qh
            BlockView r(e, raw, t.qbytes / 176, 176, shards);
            Shape     s3{ r.B, 8, 32 };
            Val       qh = e.bcast(r.slice(16, 48), s3, { 0, 2 });
            Val hb = e.bits("and", e.bin("shift_right_logical", qh, e.bcast(e.iota({ 8 }, 0, "ui8"), s3, { 1 })), 1);
            y      = k_affine(r, e.bin("or", nibbles(r.slice(48, 176)), e.bits("shift_left", hb, 4)));
        } else {  // q6_K: ql[128], qh[64], int8 scales[16], d. Two halves of 128, each four quarters of 32
            BlockView r(e, raw, t.qbytes / 210, 210, shards);
            int64_t   B = r.B;
            Shape     s4{ B, 2, 4, 32 }, rows{ 2 * B, 128 };
            Val       ql = e.reshape(r.slice(0, 128), { B, 2, 1, 2, 32 });
            Val       lo = e.reshape(e.concat({ e.bits("and", ql, 15), e.bits("shift_right_logical", ql, 4) }, 2), s4);
            Val       qh = e.bcast(e.reshape(r.slice(128, 192), { B, 2, 32 }), s4, { 0, 1, 3 });
            Val       hb = e.bits(
                "and", e.bin("shift_right_logical", qh, e.bcast(e.scale(e.iota({ 4 }, 0, "ui8"), 2), s4, { 2 })), 3);
            Val q   = e.bin("subtract", f32(e.bin("or", lo, e.bits("shift_left", hb, 4))), e.splat(32.0, s4, "f32"));
            Val sc  = f32(e.bitcast(r.slice(192, 208), { B, 16 }, "i8"));
            Val dsc = e.bin("multiply", e.bcast(r.half_at(208), { B, 16 }, { 0 }), sc);
            y       = e.bin("multiply", spread128(e.reshape(dsc, { 2 * B, 8 })), e.reshape(q, rows));
        }
        // converted 128 values a row and returned in t's native shape (no 1D { n } detour, which triggered a serial
        // 1D<->2D TPU relayout while loop on decoded MoE weights. The barrier keeps XLA from moving
        // the convert back ahead of the reshape
        Shape out = shape_of(t);
        while (out.size() > 1 && out[0] == 1) {
            out.erase(out.begin());
        }
        if (n % 128 == 0) {
            Val b128 = y.s.size() >= 2 && y.s.back() == 128 ? y : e.reshape(y, { n / 128, 128 });
            return e.reshape(e.barrier({ e.cvt(b128, "bf16") })[0], out);
        }
        return e.cvt(e.reshape(y, out), "bf16");
    }

    bool moe_gather_slots(const Tensor & t) const {
        if (t.op != "MUL_MAT_ID" || t.src[0] < 0 || t.src[2] < 0) {
            return false;
        }
        const Tensor & a   = ts[t.src[0]];
        int64_t        tp  = split_axis(t.src[0]) == 0 ? chips() : 1;
        int64_t        E_l = a.ne[2] / tp;
        return ts[t.src[2]].ne[0] * ts[t.src[2]].ne[1] < E_l;
    }

    // t's K-quant sources, decoded behind a barrier with t's first other input, so XLA can't hoist them: decoded up front,
    // a model's weights all lived at once
    void decode_at(const Tensor & t, std::vector<Val> & s) {
        int act = -1;
        for (int k = 0; k < 10 && act < 0; k++) {
            if (t.src[k] >= 0 && !s[k].n.empty() && !ts[base(ts[t.src[k]])].weight) {
                act = k;
            }
        }
        for (int k = 0; k < 10; k++) {
            if (t.src[k] < 0 || !s[k].n.empty()) {
                continue;
            }
            int w = base(ts[t.src[k]]);
            if (k == 0 && (rows_of_table(t) || chunked_mat(t))) {
                continue;  // they decode a slice of rows at a time
            }
            const Tensor & a = ts[t.src[0]];
            if (k == 0 && (t.op == "MUL_MAT" || t.op == "MUL_MAT_ID") && packed_rows(ts[w].qtype, ts[w].ne[0])) {
                if (t.op == "MUL_MAT_ID") {
                    s[k] = Val{
                        "", { a.ne[3], a.ne[2], a.ne[1], a.ne[0] },
                         "bf16"
                    };
                }
                continue;  // its Mosaic kernel reads it packed
            }
            if (k == 0 && moe_gather_slots(t)) {
                // a decode step's MUL_MAT_ID decodes only its slots' experts from the raw blocks: the whole decode
                // would be dead, and behind the barrier the TPU kept it
                s[k] = Val{
                    "", { a.ne[3], a.ne[2], a.ne[1], a.ne[0] },
                     "bf16"
                };
                continue;
            }
            Val r = raw.at(w);
            if (act >= 0) {
                std::vector<Val> b = e.barrier({ s[act], r });
                s[act]             = b[0];
                r                  = b[1];
            }
            mem[w] = decode(ts[w], r, soa_shards(ts[w]));
            s[k]   = read(ts[t.src[k]]);
        }
    }

    // ---- ops: each returns the node's 4-D value. The caller converts it to the node's type --------------
    Val f32(const Val & v) { return e.cvt(v, "f32"); }

    // a quantized 2-D table only GET_ROWS reads goes in as its rows of blocks, so a gather reads just the rows it takes
    std::set<int> row_tables;

    void find_row_tables() {
        std::set<int> other;
        row_tables.clear();
        for (auto & t : ts) {
            if (!t.node || VIEW_OPS.count(t.op)) {
                continue;
            }
            for (int k = 0; k < 10; k++) {
                int b = t.src[k];
                if (b < 0) {
                    continue;
                }
                bool whole = ts[b].view_src < 0;
                while (ts[b].view_src >= 0) {
                    b = ts[b].view_src;
                }
                const Tensor & a = ts[b];
                bool table = !a.qtype.empty() && !a.node && a.ne[2] == 1 && a.ne[3] == 1 && a.qbytes % a.ne[1] == 0;
                (t.op == "GET_ROWS" && k == 0 && whole && table ? row_tables : other).insert(b);
            }
        }
        for (int b : other) {
            row_tables.erase(b);
        }
        // rows widened to the lane width: a TPU lays out u8[262144, 5040] (E2B) column-major, and every gather then
        // transposed the whole 1.3 GB table first. As 32-bit words, 128
        // to a row: as bytes, a one-stream graph re-tiled the table from (32, 128) to (8, 128) instead
        for (auto & t : ts) {
            t.row_width = 0;
        }
        for (int b : row_tables) {
            ts[b].row_width = (ts[b].qbytes / ts[b].ne[1] + 511) / 512 * 512;
        }
    }

    // a GET_ROWS from a whole quantized 2-D table (Gemma 4's per-layer embeddings: 2.3G values in E2B)
    bool rows_of_table(const Tensor & t) const {
        if (t.op != "GET_ROWS" || t.src[0] < 0) {
            return false;
        }
        const Tensor & a = ts[t.src[0]];
        return !a.qtype.empty() && a.view_src < 0 && a.ne[2] == 1 && a.ne[3] == 1 && !mem.count(a.id);
    }

    Val op_get_rows(const Tensor & t, std::vector<Val> & s) {
        if (rows_of_table(t)) {  // gather the rows' raw blocks, then decode just those
            const Tensor & a = ts[t.src[0]];
            int64_t        n = numel(s[1].s), per = a.qbytes / a.ne[1];
            Val            idx = e.cvt(e.reshape(s[1], { n, 1 }), "i64");
            Val blocks = a.row_width ?
                             e.reshape(e.bitcast(e.gather_rows(raw.at(a.id), idx), { n, a.row_width / 4, 4 }, "ui8"),
                                       { n, a.row_width }) :
                             e.gather_rows(e.reshape(raw.at(a.id), { a.ne[1], per }), idx);
            blocks     = e.slice(blocks, { 0, 0 }, { n, per });
            Tensor sub = a;
            sub.ne[1]  = n;
            sub.qbytes = per * n;
            return e.reshape(decode(sub, e.reshape(blocks, { sub.qbytes })), shape_of(t));
        }
        // a (A3, A2, A1, A0), idx (1, A3, A2, n): out[i3, i2, j] = a[i3, i2, idx[i3, i2, j]], as rows of one flat table
        Val     a = s[0];
        int64_t B = a.s[0] * a.s[1], n = numel(s[1].s) / B;
        Shape   is{ B, n };
        Val     idx = e.cvt(e.reshape(s[1], is), "i64");
        if (B > 1) {
            idx = e.bin("add", idx, e.scale(e.iota(is, 0, "i64"), (double) a.s[2]));
        }
        Val rows = e.gather_rows(e.reshape(a, { B * a.s[2], a.s[3] }), e.reshape(idx, { B * n, 1 }));
        return e.reshape(rows, shape_of(t));
    }

    // ggml_mul_mat_id_ext's weight scale (src[3]), as the CPU applies it after the product: one value, one per expert,
    // or one per output channel of each expert, taken by the slot's id (a skipped slot's row is zero either way)
    Val op_mul_mat_id(const Tensor & t, std::vector<Val> & s) {
        Val r = mul_mat_id_unscaled(t, s);
        if (s.size() < 4 || s[3].n.empty()) {
            return r;
        }
        const Tensor & st = ts[t.src[3]];
        int64_t        E = s[0].s[1], N = r.s[3], T = r.s[1], k = r.s[2];
        Val            sc = e.reshape(f32(s[3]), { numel(s[3].s) }), per;  // per: (T*k, N)
        Val            id = e.bin("maximum", e.reshape(e.cvt(s[2], "i64"), { T * k }), e.splat(0.0, { T * k }, "i64"));
        if (st.ne[0] == N && st.ne[1] == E) {
            per = e.gather_rows(e.reshape(sc, { E, N }), e.reshape(id, { T * k, 1 }));
        } else if (sc.s[0] == E && E > 1) {
            per = e.bcast(e.reshape(e.gather_rows(e.reshape(sc, { E, 1 }), e.reshape(id, { T * k, 1 })), { T * k }),
                          { T * k, N }, { 0 });
        } else {
            per = e.bcast(e.reshape(sc, {}), { T * k, N }, {});
        }
        // a skipped slot stays zero after the scale too (0 times an inf scale is NaN. The CPU never writes the row)
        Val live = e.bcast(e.icmp("GE", e.reshape(e.cvt(s[2], "i64"), { T * k }), e.splat(0.0, { T * k }, "i64")),
                           { T * k, N }, { 0 });
        Val out  = e.select(live, e.bin("multiply", e.reshape(r, { T * k, N }), per), e.splat(0.0, { T * k, N }, r.dt));
        return e.reshape(out, r.s);
    }

    Val mul_mat_id_unscaled(const Tensor & t, std::vector<Val> & s) {
        // experts a (1, E, N, K), b (1, T, B1, K), ids (1, 1, T, k). Out (1, T, k, N): out[t, j] = a[ids[t, j]] @ b[t, j % B1]
        Val     a = s[0], b = s[1];
        int64_t E = a.s[1], N = a.s[2], K = a.s[3], T = b.s[1], B1 = b.s[2], k = s[2].s[3];
        if (B1 != 1 && B1 != k) {
            fprintf(stderr, "MUL_MAT_ID with %lld input rows per token is not handled\n", (long long) B1);
            exit(1);
        }
        b        = a.dt != "f32" ? e.cvt(b, a.dt) : f32(b);
        // a negative id skips its slot, and the CPU writes that row as zeros: gather expert 0 there, then zero the row
        Val id   = e.reshape(e.cvt(s[2], "i64"), { T * k });
        Val keep = e.cvt(
            e.bin("minimum",
                  e.bin("maximum", e.bin("add", id, e.splat(1.0, { T * k }, "i64")), e.splat(0.0, { T * k }, "i64")),
                  e.splat(1.0, { T * k }, "i64")),
            "f32");
        id           = e.bin("maximum", id, e.splat(0.0, { T * k }, "i64"));
        auto skipped = [&](const Val & out) {  // out (T*k rows of N) -> (1, T, k, N) with skipped rows zero
            return e.reshape(e.bin("multiply", e.reshape(out, { T * k, N }), e.bcast(keep, { T * k, N }, { 0 })),
                             { 1, T, k, N });
        };
        if (packed_rows(ts[t.src[0]].qtype, K) > 0) {
            return packed_mul_mat_id(t, s, b, id, keep);
        }
        if (moe_gather_slots(
                t)) {  // fewer slots than local experts (decode): take each slot's expert, decoding only its blocks
            int64_t S  = T * k;
            int64_t tp = split_axis(t.src[0]) == 0 ? chips() : 1;
            Val     x  = e.reshape(b, { T, B1, K });
            if (B1 == 1) {
                x = e.bcast(x, { T, k, K }, { 0, 1, 2 });
            }
            if (tp > 1) {
                // shard-local gather + decode + dot: each chip holds E/tp experts on axis 0, so gather
                // local_id = id % E_loc per chip, run local decode+dot with zero raw weight ICI traffic,
                // mask to the owning chip, and all-reduce only the tiny (S, N) activation output
                int64_t E_loc   = E / tp;
                Val     chip_id = e.bin("divide", id, e.splat((double) E_loc, { S }, "i64"));
                Val     loc_id  = e.bin("subtract", id, e.scale(chip_id, (double) E_loc));
                Val     ids     = e.reshape(loc_id, { S, 1 }), w;
                auto    r       = raw.find(t.src[0]);
                if (r != raw.end()) {
                    Tensor  sub    = ts[t.src[0]];
                    int64_t per    = sub.qbytes / E;
                    sub.ne[2]      = tp * S;
                    sub.qbytes     = per * tp * S;
                    Val     blocks = e.gather_rows_batched(e.reshape(r->second, { tp, E_loc, per }), ids);
                    int64_t sh     = soa_shards(ts[t.src[0]]) > 0 ? tp * S : 0;
                    w = decode(sub, sh > 1 ? e.reshape(blocks, { tp * S, per }) : e.reshape(blocks, { sub.qbytes }),
                               sh);
                } else {
                    w = e.gather_rows_batched(e.reshape(a, { tp, E_loc, N * K }), ids);
                }
                Val xb  = e.bcast(e.reshape(x, { S, 1, K }), { tp, S, 1, K }, { 1, 2, 3 });
                Val y   = e.reshape(e.dot(xb, e.reshape(w, { tp, S, N, K }), 3, 3, "f32"), { tp, S, N });
                Val hit = e.icmp("EQ", e.iota({ tp, S }, 0, "i64"), e.bcast(chip_id, { tp, S }, { 1 }));
                Val sel = e.select(e.bcast(hit, { tp, S, N }, { 0, 1 }), y, e.splat(0.0, { tp, S, N }, "f32"));
                return skipped(e.reduce(sel, 0, "add"));
            }
            Val  ids = e.reshape(id, { S, 1 }), w;
            auto r   = raw.find(t.src[0]);
            if (r != raw.end()) {
                Tensor  sub    = ts[t.src[0]];
                int64_t per    = sub.qbytes / E;  // an expert's blocks are contiguous: experts are the outermost dim
                sub.ne[2]      = S;
                sub.qbytes     = per * S;
                Val     blocks = e.gather_rows(e.reshape(r->second, { E, per }), ids);
                int64_t sh     = soa_shards(ts[t.src[0]]) > 0 ? S : 0;
                w              = decode(sub, sh > 1 ? blocks : e.reshape(blocks, { sub.qbytes }), sh);
            } else {
                w = e.gather_rows(e.reshape(a, { E, N * K }), ids);
            }
            return skipped(e.dot(e.reshape(x, { S, 1, 1, K }), e.reshape(w, { S, 1, N, K }), 3, 3,
                                 "f32"));  // (S, 1, 1, N)
        }
        Shape is{ T, k };
        // every expert on every row, then each slot takes its own: E/k times the routed work, but one large matmul
        auto  all_slots = [&] {
            Val all = e.contract(e.reshape(b, { T, B1, K }), e.reshape(a, { E, N, K }), 2, 2, "f32");  // (T, B1, E, N)
            Val row = e.scale(e.iota(is, 0, "i64"), (double) B1);
            if (B1 == k) {
                row = e.bin("add", row, e.iota(is, 1, "i64"));
            }
            row = e.bin("add", e.scale(row, (double) E), e.reshape(id, is));
            return skipped(e.gather_rows(e.reshape(all, { T * B1 * E, N }), e.reshape(row, { T * k, 1 })));
        };
        if (B1 != k || getenv("GGML_XLA_MOE_ALL_SLOTS")) {
            return all_slots();
        }
        // a row per slot (the down projection): each slot's row moved to its expert's place by a one-hot product
        // (exact: one term each, a skipped slot's zero), one product per expert, then each slot takes its own, a
        // k-th of the work and the temporaries. A token naming one expert twice (never top-k's) would sum two slots
        // into one place: a slot's rank is how many earlier slots of its token named its expert, and a pass takes
        // one rank, in a stablehlo.while of as many passes as the call's highest rank needs (top-k's: one)
        Val hit = e.icmp("EQ", e.bcast(e.reshape(id, is), { T, k, E }, { 0, 1 }), e.iota({ T, k, E }, 2, "i64"));
        Val one = e.select(hit, e.bcast(e.reshape(keep, is), { T, k, E }, { 0, 1 }), e.splat(0.0, { T, k, E }, "f32"));
        Val before = e.cvt(e.icmp("LT", e.iota({ k, k }, 1, "i64"), e.iota({ k, k }, 0, "i64")), "f32");  // j' < j
        Val cum    = e.transpose(e.contract(before, one, 1, 1, "f32"), { 1, 0, 2 });  // (T, k, E): earlier slots' hits
        Val rank   = e.reduce(e.bin("multiply", one, cum), 2, "add");                 // (T, k)
        Val passes =
            e.bin("add", e.cvt(e.reduce(e.reduce(rank, 1, "maximum"), 0, "maximum"), "i64"), e.cst(1.0, "i64"));
        Val rows = e.reshape(e.bin("add", e.scale(e.reshape(id, is), (double) T), e.iota(is, 0, "i64")), { T * k, 1 });
        Val w    = e.reshape(a, { 1, E, N, K });
        // carried: the pass, the slots' rows so far, and what each pass reads, unchanged
        std::vector<Val> init{ e.cst(0.0, "i64"), e.splat(0.0, { T * k, N }, "f32"), one, rank, b, w, rows, passes },
            arg;
        std::string ins, tys;
        for (size_t i = 0; i < init.size(); i++) {
            arg.push_back({ e.fresh(), init[i].s, init[i].dt });
            ins += (i ? ", " : "") + arg[i].n + " = " + init[i].n;
            tys += (i ? ", " : "") + e.ty(init[i]);
        }
        std::ostringstream outer;
        outer.swap(e.body);
        Val         c    = e.icmp("LT", arg[0], arg[7]);
        std::string cond = e.body.str() + "      stablehlo.return " + c.n + " : " + e.ty(c) + "\n";
        e.body.str("");
        Val m   = e.select(e.fcmp("EQ", arg[3], e.bcast(e.cvt(arg[0], "f32"), is, {})), e.splat(1.0, is, "f32"),
                           e.splat(0.0, is, "f32"));  // (T, k): this pass's slots
        Val sel = e.bin("multiply", arg[2], e.bcast(m, { T, k, E }, { 0, 1 }));
        Val x   = e.dot(e.reshape(e.cvt(sel, b.dt), { 1, T, k, E }), e.reshape(arg[4], { 1, T, k, K }), 2, 2, b.dt, 1,
                        "HIGHEST");                                            // (1, T, E, K), each row as it came
        Val y   = e.dot(e.transpose(x, { 0, 2, 1, 3 }), arg[5], 3, 3, "f32");  // (1, E, T, N)
        Val got = e.gather_rows(e.reshape(y, { E * T, N }), arg[6]);           // (T*k, N)
        Val out = e.bin("add", arg[1], e.bin("multiply", got, e.bcast(e.reshape(m, { T * k }), { T * k, N }, { 0 })));
        std::vector<Val> next{
            e.bin("add", arg[0], e.cst(1.0, "i64")), out, arg[2], arg[3], arg[4], arg[5], arg[6], arg[7]
        };
        std::string rn, rt;
        for (size_t i = 0; i < next.size(); i++) {
            rn += (i ? ", " : "") + next[i].n;
            rt += (i ? ", " : "") + e.ty(next[i]);
        }
        std::string body = e.body.str() + "      stablehlo.return " + rn + " : " + rt + "\n";
        e.body.swap(outer);
        std::string r = e.fresh();
        e.body << "    " << r << ":" << init.size() << " = stablehlo.while(" << ins << ") : " << tys
               << "\n     cond {\n"
               << cond << "    } do {\n"
               << body << "    }" << e.loc() << "\n";
        return skipped(Val{
            r + "#1", { T * k, N },
               "f32"
        });
    }

    Val op_fill(const Tensor & t) { return e.splat(as_f32(t.p[0]), shape_of(t), "f32"); }

    Val op_concat(const Tensor & t, std::vector<Val> & s) {
        return e.concat({ s[0], e.cvt(s[1], s[0].dt) }, 3 - t.p[0]);
    }

    // zeros before (op_params[2k]) and after (op_params[2k+1]) ne[k]. A backend sampler pads the logits
    Val op_pad(const Tensor & t, std::vector<Val> & s) {
        Val v = s[0];
        for (int k = 0; k < 4; k++) {
            for (int after = 0; after < 2; after++) {
                const int64_t n = t.p[2 * k + after];
                if (!n) {
                    continue;
                }
                Shape z  = v.s;
                z[3 - k] = n;
                Val zero = e.splat(0.0, z, v.dt);
                v        = after ? e.concat({ v, zero }, 3 - k) : e.concat({ zero, v }, 3 - k);
            }
        }
        return v;
    }

    Val op_ssm_conv(const Tensor & t, std::vector<Val> & s) {
        // sx (1, S, D, T+K-1), c (1, 1, D, K). Out (1, S, T, D): out[s, t, d] = sum_k sx[s, d, t+k] * c[d, k]
        Val     sx = f32(s[0]), c = f32(s[1]);
        int64_t S = sx.s[1], D = sx.s[2], K = c.s[3], T = sx.s[3] - K + 1;
        Val     x = e.reshape(sx, { S, D, sx.s[3] }), w = e.reshape(c, { D, K }), acc;
        for (int64_t k = 0; k < K; k++) {
            Val term = e.bin("multiply", e.slice(x, { 0, 0, k }, { S, D, k + T }),
                             e.bcast(e.reshape(e.slice(w, { 0, k }, { D, k + 1 }), { D }), { S, D, T }, { 1 }));
            acc      = k ? e.bin("add", acc, term) : term;
        }
        return e.reshape(e.transpose(acc, { 0, 2, 1 }), { 1, S, T, D });
    }

    // CONV_2D_DW: kernel (C, 1, KH, KW), input (N, C, H, W). Out (N, C, OH, OW)[n, c, i, j] = sum over taps of
    // w[c, ky, kx] * x[n, c, i*s1 + ky*d1 - p1, j*s0 + kx*d0 - p0], zero padded. A strided slice a tap
    Val op_conv_2d_dw(const Tensor & t, std::vector<Val> & s) {
        Val     w = f32(s[0]), x = f32(s[1]);
        int64_t N = x.s[0], C = x.s[1], KH = w.s[2], KW = w.s[3], OH = t.ne[1], OW = t.ne[0];
        int64_t s0 = t.p[0], s1 = t.p[1], p0 = t.p[2], p1 = t.p[3], d0 = t.p[4], d1 = t.p[5];
        if (p1) {
            Val z = e.splat(0.0, { N, C, p1, x.s[3] }, "f32");
            x     = e.concat({ z, x, z }, 2);
        }
        if (p0) {
            Val z = e.splat(0.0, { N, C, x.s[2], p0 }, "f32");
            x     = e.concat({ z, x, z }, 3);
        }
        Shape out{ N, C, OH, OW };
        Val   acc;
        for (int64_t ky = 0; ky < KH; ky++) {
            for (int64_t kx = 0; kx < KW; kx++) {
                Val tap = e.slice(x, { 0, 0, ky * d1, kx * d0 },
                                  { N, C, ky * d1 + (OH - 1) * s1 + 1, kx * d0 + (OW - 1) * s0 + 1 }, { 1, 1, s1, s0 });
                Val wk  = e.reshape(e.slice(w, { 0, 0, ky, kx }, { C, 1, ky + 1, kx + 1 }), { C });
                Val term = e.bin("multiply", tap, e.bcast(wk, out, { 1 }));
                acc      = acc.n.empty() ? term : e.bin("add", acc, term);
            }
        }
        return t.type == "f32" ? acc : e.cvt(acc, t.type);
    }

    // DeepSeek V4 hyper-connections (Qwen4), as ggml's CPU runs them. HC_PRE: x (1, T, hc, E), weights (1, 1, T, hc)
    // or, gated (op_params[1]), a sigmoid gate like x. Out (1, 1, T, E) = scale * sum over hc of x * weight
    Val op_hc_pre(const Tensor & t, std::vector<Val> & s) {
        Val     x = f32(s[0]);
        int64_t T = x.s[1], hc = x.s[2], E = x.s[3];
        Shape   the{ T, hc, E };
        Val     w   = t.p[1] ? e.un("logistic", e.reshape(f32(s[1]), the)) :
                               e.bcast(e.reshape(f32(s[1]), { T, hc }), the, { 0, 1 });
        Val     sum = e.reduce(e.bin("multiply", e.reshape(x, the), w), 1, "add");
        return e.reshape(e.scale(sum, as_f32(t.p[0])), { 1, 1, T, E });
    }

    // HC_POST: x (1, 1, T, E), residual (1, T, hc, E), post (1, 1, T, hc), comb (1, T, src, dst) or none (identity).
    // out (1, T, hc, E)[t, d, i] = x[t, i] * post[t, d] + sum over src of residual[t, src, i] * comb[t, src, d]
    Val op_hc_post(const Tensor & t, std::vector<Val> & s) {
        Val     r = f32(s[1]);
        int64_t T = r.s[1], hc = r.s[2], E = r.s[3];
        Shape   the{ T, hc, E };
        Val     out = e.bin("multiply", e.bcast(e.reshape(f32(s[0]), { T, E }), the, { 0, 2 }),
                            e.bcast(e.reshape(f32(s[2]), { T, hc }), the, { 0, 1 }));
        Val     mix = e.reshape(r, the);
        if (s.size() > 3 && !s[3].n.empty()) {
            Shape four{ T, hc, hc, E };  // (t, src, dst, i)
            mix = e.reduce(e.bin("multiply", e.bcast(mix, four, { 0, 1, 3 }),
                                 e.bcast(e.reshape(f32(s[3]), { T, hc, hc }), four, { 0, 1, 2 })),
                           1, "add");
        }
        return e.reshape(e.bin("add", out, mix), { 1, T, hc, E });
    }

    // HC_COMB: mixes (1, 1, T, (2 + hc) hc), scale (3), base ((2 + hc) hc). Out (1, T, src, dst): logits at 2 hc + dst
    // + hc src, mixes * scale[2] + base. Softmax over dst, + eps, then over src normalized, then n_iter - 1 times
    // rows (over dst) then columns (over src), each sum starting at eps
    Val op_hc_comb(const Tensor & t, std::vector<Val> & s) {
        Val     m = f32(s[0]);
        int64_t T = m.s[2], hc = t.ne[0], n = hc * hc;
        float   eps = as_f32(t.p[0]);
        Shape   tsd{ T, hc, hc };
        Val     sc = e.reshape(e.slice(e.reshape(f32(s[1]), { numel(s[1].s) }), { 2 }, { 3 }), {});
        Val     lg = e.reshape(e.slice(e.reshape(m, { T, m.s[3] }), { 0, 2 * hc }, { T, 2 * hc + n }), tsd);
        Val bs    = e.reshape(e.slice(e.reshape(f32(s[2]), { numel(s[2].s) }), { 2 * hc }, { 2 * hc + n }), { hc, hc });
        lg        = e.bin("add", e.bin("multiply", lg, e.bcast(sc, tsd, {})), e.bcast(bs, tsd, { 1, 2 }));
        auto norm = [&](const Val & c, int64_t over) {  // c / (eps + sum over `over`)
            Shape kept{ T, hc };
            Val   sum = e.bin("add", e.reduce(c, over, "add"), e.splat(eps, kept, "f32"));
            return e.bin("divide", c, e.bcast(sum, tsd, { 0, over == 2 ? 1 : 2 }));
        };
        Val top = e.reduce(lg, 2, "maximum");
        Val ex  = e.un("exponential", e.bin("subtract", lg, e.bcast(top, tsd, { 0, 1 })));
        Val c   = e.bin("divide", ex, e.bcast(e.reduce(ex, 2, "add"), tsd, { 0, 1 }));
        c       = norm(e.bin("add", c, e.splat(eps, tsd, "f32")), 1);
        for (int32_t i = 1; i < t.p[1]; i++) {
            c = norm(norm(c, 2), 1);
        }
        return e.reshape(c, { 1, T, hc, hc });
    }

    // LIGHTNING_INDEXER (Qwen4's sparse-attention score) as ggml's CPU runs it: q (S, T, H, E), k (S, n_kv, 1, E),
    // weights (S, 1, T, H), f16 mask (m3, 1, T, n_kv). Out (S, 1, T, n_kv) = sum over h of relu(q . k) * w + mask
    Val op_lightning_indexer(const Tensor & t, std::vector<Val> & s) {
        Val     q = f32(s[0]), k = f32(s[1]);
        int64_t S = q.s[0], T = q.s[1], H = q.s[2], E = q.s[3], n_kv = k.s[1];
        Val   qk = e.dot(e.reshape(q, { S, 1, T * H, E }), e.reshape(k, { S, 1, n_kv, E }), 3, 3, "f32", 1, "HIGHEST");
        Shape sthk{ S, T, H, n_kv };
        Val   r     = e.bin("maximum", e.reshape(qk, sthk), e.splat(0.0, sthk, "f32"));
        Val   w     = e.bcast(e.reshape(f32(s[2]), { S, T, H }), sthk, { 0, 1, 2 });
        Val   score = e.reduce(e.bin("multiply", r, w), 2, "add");  // (S, T, n_kv)
        Val   m     = e.bcast(e.reshape(f32(s[3]), { s[3].s[0], T, n_kv }), score.s, { 0, 1, 2 });
        return e.reshape(e.bin("add", score, m), { S, 1, T, n_kv });
    }

    // TOP_K_MASK as ggml's CPU runs it: a row keeps mask's cells at its live picks (a pick is a cell, or with blocks
    // its block's cells. Live when its score is above -inf) and at its extra cells, -inf elsewhere. Rows are
    // (ne3, ne2, ne1) flat. A pick or cell out of range is scattered past the buffer, which XLA drops
    Val op_top_k_mask(const Tensor & t, std::vector<Val> & s) {
        auto has = [&](size_t k) {
            return s.size() > k && !s[k].n.empty();
        };
        int64_t n_kv = t.ne[0], R = t.ne[1] * t.ne[2] * t.ne[3], K = s[1].s[3];
        int64_t n_blk = has(3) ? s[3].s[3] : 1, n_pick = has(3) ? s[3].s[2] : has(2) ? s[2].s[3] : n_kv;
        auto    in = [&](const Val & v, int64_t hi) {  // 0 <= v < hi
            return e.bin("and", e.icmp("GE", v, e.splat(0.0, v.s, "i64")),
                         e.icmp("LT", v, e.splat((double) hi, v.s, "i64")));
        };
        Shape rk{ R, K }, rkb{ R, K, n_blk };
        Val   p    = e.reshape(e.cvt(s[1], "i64"), rk);
        Val   live = in(p, n_pick);
        Val   pc =
            e.bin("minimum", e.bin("maximum", p, e.splat(0.0, rk, "i64")), e.splat((double) (n_pick - 1), rk, "i64"));
        if (has(2)) {
            Val at = e.bin("add", e.scale(e.iota(rk, 0, "i64"), (double) n_pick), pc);
            Val sc = e.reshape(e.gather_rows(e.reshape(f32(s[2]), { R * n_pick, 1 }), e.reshape(at, { R * K, 1 })), rk);
            live   = e.bin("and", live, e.fcmp("GT", sc, e.splat(-INFINITY, rk, "f32")));
        }
        Val cell =
            has(3) ?
                e.reshape(e.gather_rows(e.reshape(e.cvt(s[3], "i64"), { n_pick, n_blk }), e.reshape(pc, { R * K, 1 })),
                          rkb) :
                e.reshape(p, rkb);
        auto flat = [&](const Val & c, const Val & ok) {  // a row's cell as an index into (R n_kv), or past it
            Val at = e.bin("add", e.scale(e.iota(c.s, 0, "i64"), (double) n_kv), c);
            Val ix = e.select(e.bin("and", ok, in(c, n_kv)), at, e.splat((double) (R * n_kv), c.s, "i64"));
            return e.reshape(ix, { numel(c.s), 1 });
        };
        std::vector<Val> idx{ flat(cell, e.bcast(live, rkb, { 0, 1 })) };
        if (has(4)) {
            Val x = e.reshape(e.cvt(s[4], "i64"), { R, s[4].s[3] });
            idx.push_back(flat(x, in(x, n_kv)));
        }
        Val   ix   = idx.size() > 1 ? e.concat(idx, 0) : idx[0];
        Val   keep = e.scatter_flat(e.splat(0.0, { R * n_kv }, "f32"), ix, e.splat(1.0, { ix.s[0] }, "f32"));
        Shape out  = shape_of(t);
        Val   m    = e.bcast(f32(s[0]), out, { 0, 1, 2, 3 });
        return e.select(e.fcmp("GT", e.reshape(keep, out), e.splat(0.5, out, "f32")), m,
                        e.splat(-INFINITY, out, "f32"));
    }

    // GATED_DELTA_NET as ggml's CPU runs it (one snapshot, no replay. Supports_op holds to that). The state M is
    // (N, H, j, i) = S[i][j]. Each token: M *= exp(g). D = (v - M k) * beta. M += d k^T. Out = (M q) / sqrt(S).
    // q and k (H_k heads) are tiled to H, as the CPU's iv1 % H_k. Tokens run in a stablehlo.while (one: no loop).
    // the result is the outputs (N, T, H, S) then the final state (N, H, S, S), flat, as the CPU writes them
    Val op_gated_delta_net(const Tensor & t, std::vector<Val> & s) {
        Val          v = f32(s[2]), st = f32(s[5]);
        int64_t      N = v.s[0], T = v.s[1], H = v.s[2], S = v.s[3], G = s[3].s[3];
        Shape        nths{ N, T, H, S };
        Val          q = e.tile(f32(s[0]), nths), k = e.tile(f32(s[1]), nths), g = f32(s[3]), b = f32(s[4]);
        Val          M     = e.reshape(st, { N, H, S, S });
        const double scale = 1.0 / std::sqrt((double) S);
        // one token's step: x_t are (N, H, S), g_t (N, H, G), b_t (N, H)
        auto         step  = [&](const Val & M0, const Val & q_t, const Val & k_t, const Val & v_t, const Val & g_t,
                                 const Val & b_t) {
            Shape m{ N, H, S, S };
            Val   eg = e.un("exponential", g_t);
            Val   Md = e.bin("multiply", M0,
                             G == 1 ? e.bcast(e.reshape(eg, { N, H }), m, { 0, 1 }) : e.bcast(eg, m, { 0, 1, 3 }));
            Val   mk = dotg(Md, k_t, { 0, 1 }, { 0, 1 }, 3, 2, "f32");  // (N, H, j)
            Val   d  = e.bin("multiply", e.bin("subtract", v_t, mk), e.bcast(b_t, { N, H, S }, { 0, 1 }));
            Val   M1 = e.bin("add", Md, e.bin("multiply", e.bcast(d, m, { 0, 1, 2 }), e.bcast(k_t, m, { 0, 1, 3 })));
            Val   o  = e.scale(dotg(M1, q_t, { 0, 1 }, { 0, 1 }, 3, 2, "f32"), scale);
            return std::make_pair(M1, o);
        };
        // replay (src[6..9]): the previous ubatch's pending tokens first, sequence n's first n_rep[n] of them, unrolled
        // over the static n_pend with each step kept only where t < n_rep. Keep outputs the state right after it
        Val kept;
        if (t.src[6] >= 0) {
            int64_t P = t.p[1];
            Shape   nphs{ N, P, H, S };
            Val     pk = e.tile(f32(s[6]), nphs), pv = f32(s[7]), pgb = f32(s[8]), nrep = e.reshape(s[9], { N });
            auto    row = [&](const Val & x, int64_t r, int64_t w) {
                return e.reshape(e.slice(x, { 0, r, 0, 0 }, { N, r + 1, H, w }), { N, H, w });
            };
            for (int64_t i = 0; i < P; i++) {
                Val k_t = row(pk, i, S);
                Val M1 =
                    step(M, k_t, k_t, row(pv, i, S), row(pgb, i, G), e.reshape(row(pgb, P + i, 1), { N, H })).first;
                Val on = e.icmp("LT", e.splat((double) i, { N }, "i32"), nrep);
                M      = e.select(e.bcast(on, { N, H, S, S }, { 0 }), M1, M);
            }
            if (t.p[2] != 0) {
                kept = M;
            }
        }
        Val out;
        if (T == 1) {
            auto at = [&](const Val & x, int64_t w) {
                return e.reshape(x, { N, H, w });
            };
            auto [M1, o] = step(M, at(q, S), at(k, S), at(v, S), at(g, G), e.reshape(b, { N, H }));
            M            = M1;
            out          = o;
        } else {
            // carried: i, M, out, and the inputs unchanged (each read by a dynamic slice at i)
            Val              out0 = e.splat(0.0, nths, "f32"), i0 = e.cst(0.0, "i64");
            std::vector<Val> init{ i0, M, out0, q, k, v, g, b }, arg;
            std::string      ins, tys;
            for (size_t a = 0; a < init.size(); a++) {
                arg.push_back({ e.fresh(), init[a].s, init[a].dt });
                ins += (a ? ", " : "") + arg[a].n + " = " + init[a].n;
                tys += (a ? ", " : "") + e.ty(init[a]);
            }
            std::ostringstream outer;
            outer.swap(e.body);
            Val         c    = e.icmp("LT", arg[0], e.cst((double) T, "i64"));
            std::string cond = e.body.str() + "      stablehlo.return " + c.n + " : " + e.ty(c) + "\n";
            e.body.str("");
            Val  z  = e.cst(0.0, "i64");
            auto at = [&](const Val & x) {
                return e.reshape(e.dslice(x, { z, arg[0], z, z }, { N, 1, H, x.s[3] }), { N, H, x.s[3] });
            };
            auto [M1, o] =
                step(arg[1], at(arg[3]), at(arg[4]), at(arg[5]), at(arg[6]), e.reshape(at(arg[7]), { N, H }));
            Val out1 = e.op1("\"stablehlo.dynamic_update_slice\"(" + arg[2].n + ", " + e.reshape(o, { N, 1, H, S }).n +
                                 ", " + z.n + ", " + arg[0].n + ", " + z.n + ", " + z.n + ") : (" + e.ty(arg[2]) +
                                 ", " + e.ty(Shape{ N, 1, H, S }, "f32") +
                                 ", tensor<i64>, tensor<i64>, tensor<i64>, tensor<i64>) -> " + e.ty(arg[2]),
                             nths, "f32");
            Val i1   = e.bin("add", arg[0], e.cst(1.0, "i64"));
            std::vector<Val> next{ i1, M1, out1, arg[3], arg[4], arg[5], arg[6], arg[7] };
            std::string      rn, rt;
            for (size_t a = 0; a < next.size(); a++) {
                rn += (a ? ", " : "") + next[a].n;
                rt += (a ? ", " : "") + e.ty(next[a]);
            }
            std::string body = e.body.str() + "      stablehlo.return " + rn + " : " + rt + "\n";
            e.body.swap(outer);
            std::string r = e.fresh();
            e.body << "    " << r << ":" << init.size() << " = stablehlo.while(" << ins << ") : " << tys
                   << "\n     cond {\n"
                   << cond << "    } do {\n"
                   << body << "    }" << e.loc() << "\n";
            M   = { r + "#1", M.s, "f32" };
            out = { r + "#2", nths, "f32" };
        }
        if (!kept.n.empty()) {
            M = kept;
        }
        Val flat = e.concat({ e.reshape(out, { numel(out.s) }), e.reshape(M, { numel(M.s) }) }, 0);
        return e.reshape(flat, shape_of(t));
    }

    Val op_cpy(const Tensor & t, std::vector<Val> & s) { return e.reshape(s[0], shape_of(t)); }

    Val op_rms_norm(const Tensor & t, std::vector<Val> & s) {
        Val   x = f32(s[0]);
        Shape r3{ x.s[0], x.s[1], x.s[2] };
        Val   ms  = e.scale(e.reduce(e.bin("multiply", x, x), 3, "add"), 1.0 / x.s[3]);
        Val   inv = e.un("rsqrt", e.bin("add", ms, e.splat(as_f32(t.p[0]), r3, "f32")));
        return e.bin("multiply", x, e.bcast(inv, x.s, { 0, 1, 2 }));
    }

    // x / max(|x|, eps) along the last dim, as ggml's CPU: 1 / fmaxf(sqrtf(sum x^2), eps)
    Val op_l2_norm(const Tensor & t, std::vector<Val> & s) {
        Val   x = f32(s[0]);
        Shape r3{ x.s[0], x.s[1], x.s[2] };
        Val   n   = e.un("sqrt", e.reduce(e.bin("multiply", x, x), 3, "add"));
        Val   inv = e.bin("divide", e.splat(1.0, r3, "f32"), e.bin("maximum", n, e.splat(as_f32(t.p[0]), r3, "f32")));
        return e.bin("multiply", x, e.bcast(inv, x.s, { 0, 1, 2 }));
    }

    Val op_binary(const std::string & op, std::vector<Val> & s) {
        Val a = f32(s[0]);
        return e.bin(op, a, e.tile(f32(s[1]), a.s));
    }

    // softmax along the last dim of x * scale + mask. No ALiBi (supports_op leaves it to the CPU). The mask may hold
    // more rows than x (padding) and repeats over heads and batches (ggml: i2 % ne12, i3 % ne13). Sinks (src[2], one
    // per head, ne2) join the max and the sum, as softmax_of's
    Val op_soft_max(const Tensor & t, std::vector<Val> & s) {
        Val x = e.scale(f32(s[0]), as_f32(t.p[0]));
        if (s.size() > 1 && !s[1].n.empty()) {
            Val m = f32(s[1]);
            m     = e.slice(m, { 0, 0, 0, 0 }, { m.s[0], m.s[1], x.s[2], m.s[3] });
            x     = e.bin("add", x, e.tile(m, x.s));
        }
        int64_t              last = (int64_t) x.s.size() - 1;
        std::vector<int64_t> keep;
        for (int64_t i = 0; i < last; i++) {
            keep.push_back(i);
        }
        Val top = e.reduce(x, last, "maximum"), sk;
        if (s.size() > 2 && !s[2].n.empty()) {
            sk  = e.bcast(e.reshape(f32(s[2]), { x.s[1] }), top.s, { 1 });
            top = e.bin("maximum", top, sk);
        }
        Val ex  = e.un("exponential", e.bin("subtract", x, e.bcast(top, x.s, keep)));
        Val sum = e.reduce(ex, last, "add");
        if (!sk.n.empty()) {
            sum = e.bin("add", sum, e.un("exponential", e.bin("subtract", sk, top)));
        }
        return e.bin("divide", ex, e.bcast(sum, x.s, keep));
    }

    // inclusive prefix sum along the last dim: log2(n) steps, each adding x shifted by 2^i (zeros shifted in)
    Val op_cumsum(Val x) {
        int64_t last = (int64_t) x.s.size() - 1, n = x.s[last];
        for (int64_t sh = 1; sh < n; sh *= 2) {
            Shape zs = x.s, lim = x.s;
            zs[last]  = sh;
            lim[last] = n - sh;
            x = e.bin("add", x, e.concat({ e.splat(0.0, zs, "f32"), e.slice(x, Shape(x.s.size(), 0), lim) }, last));
        }
        return x;
    }

    // a MUL_MAT over a big whole quantized 2-D weight (a tied output head: 671M values in Gemma 4 E4B), decoded and
    // multiplied a slice of rows at a time, each slice behind a barrier with the one before: decoded whole, a TPU
    // held several f32 copies of it
    static constexpr int64_t chunk_values = int64_t(1) << 25;

    bool chunked_mat(const Tensor & t) const {
        if (t.op != "MUL_MAT" || t.src[0] < 0 || t.src[1] < 0 || (t.src[2] >= 0)) {
            return false;
        }
        const Tensor & a  = ts[t.src[0]];
        int64_t        sh = split_axis(a.id) == 0 ? chips() : 1;
        return !a.qtype.empty() && a.view_src < 0 && a.ne[2] == 1 && a.ne[3] == 1 && !mem.count(a.id) &&
               a.ne[0] * a.ne[1] > 2 * chunk_values * sh && ts[t.src[1]].ne[2] == 1 && ts[t.src[1]].ne[3] == 1;
    }

    Val op_mul_mat_chunked(const Tensor & t, std::vector<Val> & s) {
        const Tensor &   a = ts[t.src[0]];
        int64_t          N = a.ne[1], K = a.ne[0], per = a.qbytes / N, C = std::max<int64_t>(1, chunk_values / K);
        int64_t          sh    = soa_shards(a);
        int              bsz   = 0;
        auto             flds  = sh == 1 ? soa_fields(a.qtype, bsz) : std::vector<std::pair<int, int>>{};
        Val              raw_a = raw.at(a.id), table = sh == 1 ? Val{} : e.reshape(raw_a, { N, per }), act = s[1];
        std::vector<Val> outs;
        for (int64_t r0 = 0; r0 < N; r0 += C) {
            int64_t n = std::min(C, N - r0);
            Val     chunk_raw;
            if (sh == 1) {
                int64_t          B = a.qbytes / bsz, bpr = per / bsz, b0 = r0 * bpr, b1 = (r0 + n) * bpr;
                std::vector<Val> parts;
                for (auto [off, len] : flds) {
                    parts.push_back(e.slice(raw_a, { off * B + b0 * len }, { off * B + b1 * len }));
                }
                chunk_raw = parts.size() == 1 ? parts[0] : e.concat(parts, 0);
            } else {
                chunk_raw = e.slice(table, { r0, 0 }, { r0 + n, per });
            }
            std::vector<Val> in{ act, chunk_raw };
            if (!outs.empty()) {
                in.push_back(outs.back());
            }
            std::vector<Val> b = e.barrier(in);
            act                = b[0];
            if (!outs.empty()) {
                outs.back() = b[2];
            }
            Tensor sub          = a;
            sub.ne[1]           = n;
            sub.qbytes          = per * n;
            std::vector<Val> sc = s;
            sc[0] = e.reshape(decode(sub, sh == 1 ? b[1] : e.reshape(b[1], { sub.qbytes }), sh == 1 ? 1 : 0),
                              { 1, 1, n, K });
            sc[1] = act;
            outs.push_back(op_mul_mat(t, sc));
        }
        return outs.size() == 1 ? outs[0] : e.concat(outs, 3);
    }

    std::string ensure_packed_kernel(const Tensor & w, int64_t Tp, int64_t K, int64_t N) {
        static const char * dir  = getenv("GGML_XLA_KERNELS");
        std::string         kind = q2p_tk(w.qtype) ? "q2p" :
                                   q4p_tk(w.qtype) ? "q4p" :
                                   q4a_tk(w.qtype) ? "q4a" :
                                   i8a_tk(w.qtype) ? "i8a" :
                                                     "i8p" + std::to_string(i8p_block(w.qtype));
        std::string name = kind + "_t" + std::to_string(Tp) + "_k" + std::to_string(K) + "_n" + std::to_string(N);
        if (!kernels.count(name)) {
            std::ifstream f(std::string(dir ? dir : ".") + "/" + name + ".mlir");
            std::string   head, body;
            if (Tp <= 512 && (!dir || !f) &&
                kind != "i8a") {  // i8a: kernel files only, until mosaic_qmatmul.h writes it
                int64_t            kb = kind == "q2p" ? mosaic::Q2P : kind == "q4a" ? mosaic::Q4A : i8p_block(w.qtype);
                std::istringstream g(mosaic::qmatmul_kernel_file(kb, Tp, K, N));
                std::getline(g, head);
                body.assign(std::istreambuf_iterator<char>(g), std::istreambuf_iterator<char>());
                fprintf(stderr, "ggml-xla: emitted %s\n", name.c_str());
            } else if (Tp > 512 || !dir || !f || !std::getline(f, head)) {
                fprintf(stderr, "ggml-xla: no kernel file %s in GGML_XLA_KERNELS\n", name.c_str());
                exit(1);
            } else {
                body.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
                fprintf(stderr, "ggml-xla: spliced %s\n", name.c_str());
            }
            kernels[name] = body;
        }
        return name;
    }

    // 3D MoE MUL_MAT_ID with Mosaic VMEM-unpacked slabs (q4a/i8p/q4p): never materializes decoded weights in HBM.
    // Under TP>1, wraps the per-chip Mosaic while loop in sdy.manual_computation over manual_axes={"x"}.
    Val packed_mul_mat_id(const Tensor & t, std::vector<Val> & s, const Val & b, const Val & id, const Val & keep) {
        const Tensor & w_t = ts[t.src[0]];
        const Val &    wv  = raw.at(w_t.id);  // ui8[E, R_tot, N]
        int64_t        E = w_t.ne[2], N = w_t.ne[1], K = w_t.ne[0], Kp = packed_k_for(w_t.qtype, K), R_tot = wv.s[1];
        int64_t        T = s[1].s[1], B1 = s[1].s[2], k = s[2].s[3], S = T * k;
        int64_t        tp = split_axis(t.src[0]) == 0 ? chips() : 1, E_loc = E / tp;
        auto           skipped = [&](const Val & out) {
            return e.reshape(e.bin("multiply", e.reshape(out, { S, N }), e.bcast(keep, { S, N }, { 0 })),
                             { 1, T, k, N });
        };
        auto pad_x = [&](const Val & x_rows, int64_t Tp) {
            Val x = e.cvt(x_rows, "bf16");
            if (Kp > x.s[1]) {
                x = e.concat({ x, e.splat(0.0, Shape{ x.s[0], Kp - x.s[1] }, "bf16") }, 1);
            }
            if (Tp > x.s[0]) {
                x = e.concat({ x, e.splat(0.0, Shape{ Tp - x.s[0], Kp }, "bf16") }, 0);
            }
            return x;
        };
        auto call_k = [&](const std::string & kname, const Val & x_bf16, const Val & w_2d) {
            std::string r = e.fresh();
            e.body << "    " << r << " = func.call @" << kname << "(" << x_bf16.n << ", " << w_2d.n << ") : ("
                   << e.ty(x_bf16) << ", " << e.ty(w_2d) << ") -> " << e.ty(Shape{ x_bf16.s[0], N }, "f32") << e.loc()
                   << "\n";
            return Val{
                r, { x_bf16.s[0], N },
                 "f32"
            };
        };
        auto run_manual = [&](const std::vector<Val> & ins, const std::vector<std::string> & in_sh,
                              const std::vector<Shape> & loc_shapes, const Shape & global_out_s,
                              const std::string & out_sh, std::function<Val(const std::vector<Val> &)> fn) -> Val {
            if (tp == 1) {
                return fn(ins);
            }
            std::vector<Val> largs;
            std::string      in_names, in_tys, in_sh_s, arg_list;
            for (size_t i = 0; i < ins.size(); i++) {
                largs.push_back({ e.fresh(), loc_shapes[i], ins[i].dt });
                in_names += (i ? ", " : "") + ins[i].n;
                in_tys += (i ? ", " : "") + e.ty(ins[i]);
                in_sh_s += (i ? ", " : "") + std::string("<@mesh, ") + in_sh[i] + ">";
                arg_list += (i ? ", " : "") + largs[i].n + ": " + e.ty(largs[i]);
            }
            std::ostringstream outer;
            outer.swap(e.body);
            Val         lres = fn(largs);
            std::string body = e.body.str() + "      sdy.return " + lres.n + " : " + e.ty(lres) + "\n";
            e.body.swap(outer);
            std::string r = e.fresh();
            e.body << "    " << r << " = sdy.manual_computation(" << in_names << ") in_shardings=[" << in_sh_s
                   << "] out_shardings=[<@mesh, " << out_sh << ">] manual_axes={\"x\"} (" << arg_list << ") {\n"
                   << body << "    } : (" << in_tys << ") -> " << e.ty(global_out_s, lres.dt) << e.loc() << "\n";
            return Val{ r, global_out_s, lres.dt };
        };
        auto emit_while = [&](const std::vector<Val> & init, std::function<Val(const std::vector<Val> &)> cond_fn,
                              std::function<std::vector<Val>(const std::vector<Val> &)> body_fn) {
            std::vector<Val> arg;
            std::string      ins, tys;
            for (size_t i = 0; i < init.size(); i++) {
                arg.push_back({ e.fresh(), init[i].s, init[i].dt });
                ins += (i ? ", " : "") + arg[i].n + " = " + init[i].n;
                tys += (i ? ", " : "") + e.ty(init[i]);
            }
            std::ostringstream outer;
            outer.swap(e.body);
            Val         c    = cond_fn(arg);
            std::string cond = e.body.str() + "      stablehlo.return " + c.n + " : " + e.ty(c) + "\n";
            e.body.str("");
            std::vector<Val> next = body_fn(arg);
            std::string      rn, rt;
            for (size_t i = 0; i < next.size(); i++) {
                rn += (i ? ", " : "") + next[i].n;
                rt += (i ? ", " : "") + e.ty(next[i]);
            }
            std::string body = e.body.str() + "      stablehlo.return " + rn + " : " + rt + "\n";
            e.body.swap(outer);
            std::string r = e.fresh();
            e.body << "    " << r << ":" << init.size() << " = stablehlo.while(" << ins << ") : " << tys
                   << "\n     cond {\n"
                   << cond << "    } do {\n"
                   << body << "    }" << e.loc() << "\n";
            return Val{ r + "#1", init[1].s, init[1].dt };
        };

        step at(e, "packed mul_mat_id");
        // Unified exact sorted grouped Mosaic MoE (works for B=1..256 & prefill, both gate_up B1=1 and down B1=k):
        // Each chip filters slots to its E_loc owned experts via partition_id, sorts by local expert id, runs Mosaic
        // VMEM matmuls in tiles of Tb=16/32 (skipping empty experts completely, zero dropped tokens, zero [E_loc,T,N]
        // HBM buffer), unsorts via inverse permutation, and all-reduces only the tiny [S, N] output across chips.
        auto sort_kv = [&](const Val & keys, const Val & vals) -> std::pair<Val, Val> {
            std::string r = e.fresh(), a0 = e.fresh(), a1 = e.fresh(), b0 = e.fresh(), b1 = e.fresh(), lt = e.fresh();
            std::string kt = e.ty(keys), vt = e.ty(vals), st = e.ty({}, keys.dt), svt = e.ty({}, vals.dt);
            e.body << "    " << r << ":2 = \"stablehlo.sort\"(" << keys.n << ", " << vals.n << ") ({\n"
                   << "    ^bb0(" << a0 << ": " << st << ", " << a1 << ": " << st << ", " << b0 << ": " << svt << ", "
                   << b1 << ": " << svt << "):\n"
                   << "      " << lt << " = stablehlo.compare LT, " << a0 << ", " << a1 << " : (" << st << ", " << st
                   << ") -> tensor<i1>\n"
                   << "      stablehlo.return " << lt << " : tensor<i1>\n"
                   << "    }) {dimension = 0 : i64, is_stable = true} : (" << kt << ", " << vt << ") -> (" << kt << ", "
                   << vt << ")" << e.loc() << "\n";
            return {
                Val{ r + "#0", keys.s, keys.dt },
                Val{ r + "#1", vals.s, vals.dt }
            };
        };
        int64_t     Tb    = S <= 1024 ? 16 : 32;
        std::string kname = ensure_packed_kernel(w_t, Tb, Kp, N);
        Val         x_raw = e.cvt(B1 == 1 ? e.reshape(b, { T, K }) : e.reshape(b, { S, K }), "bf16");
        Val         x_in  = Kp > K ? e.concat({ x_raw, e.splat(0.0, Shape{ x_raw.s[0], Kp - K }, "bf16") }, 1) : x_raw;
        Val         res   = run_manual(
            {
                wv, x_in, id
        },
            { "[{\"x\"}, {}, {}]", "[{}, {}]", "[{}]" }, { { E_loc, R_tot, N }, x_in.s, { S } }, { tp, S, N },
            "[{\"x\"}, {}, {}]", [&](const std::vector<Val> & a) {
                Val c_id;
                if (tp > 1) {
                    std::string p = e.fresh();
                    e.body << "    " << p << " = stablehlo.partition_id : tensor<ui32>" << e.loc() << "\n";
                    c_id = e.cvt(Val{ p, {}, "ui32" }, "i64");
                } else {
                    c_id = e.cst(0.0, "i64");
                }
                Val e_lo    = e.bcast(e.bin("multiply", c_id, e.cst((double) E_loc, "i64")), { S }, {});
                Val e_hi    = e.bin("add", e_lo, e.splat((double) E_loc, { S }, "i64"));
                Val is_mine = e.bin("and", e.icmp("GE", a[2], e_lo), e.icmp("LT", a[2], e_hi));
                Val loc_e   = e.select(is_mine, e.bin("subtract", a[2], e_lo), e.splat((double) E_loc, { S }, "i64"));
                Val n_mine  = e.reduce(e.cvt(is_mine, "i64"), 0, "add");
                auto [se, sidx] = sort_kv(loc_e, e.iota({ S }, 0, "i64"));
                Val gather_i    = B1 == 1 ? e.bin("divide", sidx, e.splat((double) k, { S }, "i64")) : sidx;
                Val x_sorted    = e.gather_rows(a[1], e.reshape(gather_i, { S, 1 }));
                Val se_pad      = e.concat({ se, e.splat((double) E_loc, { Tb }, "i64") }, 0);
                Val x_pad       = e.concat({ x_sorted, e.splat(0.0, { Tb, Kp }, "bf16") }, 0);
                Val out_pad     = emit_while(
                    { e.cst(0.0, "i64"), e.splat(0.0, { S + Tb, N }, "f32"), a[0], se_pad, x_pad, n_mine },
                    [&](const std::vector<Val> & g) { return e.icmp("LT", g[0], g[5]); },
                    [&](const std::vector<Val> & g) {
                        Val z     = e.cst(0.0, "i64");
                        Val cur_e = e.reshape(e.dslice(g[3], { g[0] }, { 1 }), {});
                        Val e_win = e.dslice(g[3], { g[0] }, { Tb });
                        Val same  = e.icmp("EQ", e_win, e.bcast(cur_e, { Tb }, {}));
                        Val cnt   = e.reduce(e.cvt(same, "i64"), 0, "add");
                        Val x_win = e.dslice(g[4], { g[0], z }, { Tb, Kp });
                        Val we    = e.reshape(e.dslice(g[2], { cur_e, z, z }, { 1, R_tot, N }), { R_tot, N });
                        Val y_win = call_k(kname, x_win, we);
                        Val cur_o = e.dslice(g[1], { g[0], z }, { Tb, N });
                        Val upd   = e.select(e.bcast(same, { Tb, N }, { 0 }), y_win, cur_o);
                        Val acc   = e.update_slice_nd(g[1], upd, { g[0], z });
                        return std::vector<Val>{ e.bin("add", g[0], cnt), acc, g[2], g[3], g[4], g[5] };
                    });
                Val out_sorted    = e.slice(out_pad, { 0, 0 }, { S, N });
                auto [_, inv_idx] = sort_kv(sidx, e.iota({ S }, 0, "i64"));
                Val gathered      = e.reshape(e.gather_rows(out_sorted, e.reshape(inv_idx, { S, 1 })), { 1, S, N });
                return tp > 1 ? e.cvt(gathered, "bf16") : gathered;
            });
        if (tp > 1) {
            return skipped(e.cvt(e.reduce(res, 0, "add"), "f32"));
        }
        return skipped(e.reshape(res, { S, N }));
    }

    // a MUL_MAT whose weight went in packed (q4p or i8p): the activations' rows, zero-padded to a power of two from 16 to
    // 512, as bf16 into qmatmul.py's kernel for it, from the kernel file kernel_file.py lowered for that shape in
    // GGML_XLA_KERNELS. With no file there, mosaic_qmatmul.h writes it (q4p, i8p32 Q8_0, i8p16 Q6_K), the same text with no JAX
    Val packed_mul_mat(const Tensor & t, std::vector<Val> & s) {
        const Tensor & w  = ts[t.src[0]];
        const Val &    wv = raw.at(w.id);
        int64_t        K = w.ne[0], N = w.ne[1], T = numel(s[1].s) / K;
        const int      tp    = chips();
        const int      sa    = tp > 1 ? split_axis(t.src[0]) : -1;
        int64_t        K_loc = sa == 0 ? K / tp : K;
        int64_t        N_loc = sa == 1 ? N / tp : N;
        step           at(e, w.qtype + " matmul");
        Val            x_all     = e.cvt(e.reshape(f32(s[1]), { T, K }), "bf16");
        auto           run_chunk = [&](const Val & x_chunk, int64_t Tc) -> Val {
            int64_t Tp = 16;
            while (Tp < Tc) {
                Tp *= 2;
            }
            std::string name = ensure_packed_kernel(w, Tp, K_loc, N_loc);
            Val         xp   = Tp > Tc ? e.concat({ x_chunk, e.splat(0.0, Shape{ Tp - Tc, K }, "bf16") }, 0) : x_chunk;
            Val         y;
            if (tp > 1) {
                auto run_manual = [&](const std::vector<Val> & ins, const std::vector<std::string> & in_sh,
                                      const std::vector<Shape> & loc_shapes, const Shape & global_out_s,
                                      const std::string &                          out_sh,
                                      std::function<Val(const std::vector<Val> &)> fn) -> Val {
                    std::vector<Val> largs;
                    std::string      in_names, in_tys, in_sh_s, arg_list;
                    for (size_t i = 0; i < ins.size(); i++) {
                        largs.push_back({ e.fresh(), loc_shapes[i], ins[i].dt });
                        in_names += (i ? ", " : "") + ins[i].n;
                        in_tys += (i ? ", " : "") + e.ty(ins[i]);
                        in_sh_s += (i ? ", " : "") + std::string("<@mesh, ") + in_sh[i] + ">";
                        arg_list += (i ? ", " : "") + largs[i].n + ": " + e.ty(largs[i]);
                    }
                    std::ostringstream outer;
                    outer.swap(e.body);
                    Val         lres = fn(largs);
                    std::string body = e.body.str() + "      sdy.return " + lres.n + " : " + e.ty(lres) + "\n";
                    e.body.swap(outer);
                    std::string r = e.fresh();
                    e.body << "    " << r << " = sdy.manual_computation(" << in_names << ") in_shardings=[" << in_sh_s
                           << "] out_shardings=[<@mesh, " << out_sh << ">] manual_axes={\"x\"} (" << arg_list << ") {\n"
                           << body << "    } : (" << in_tys << ") -> " << e.ty(global_out_s, lres.dt) << e.loc()
                           << "\n";
                    return Val{ r, global_out_s, lres.dt };
                };
                static const bool ar_bf16 = !getenv("GGML_XLA_AR_BF16") || atoi(getenv("GGML_XLA_AR_BF16"));
                std::string       sx      = sa == 0 ? "[{}, {\"x\"}]" : "[{}, {}]";
                std::string       sw      = sa == 1 ? "[{}, {\"x\"}]" : sa == 0 ? "[{\"x\"}, {}]" : "[{}, {}]";
                if (sa == 0) {
                    Val res = run_manual(
                        {
                            xp, wv
                    },
                        { sx, sw }, { Shape{ Tp, K_loc }, Shape{ wv.s[0] / tp, N } }, Shape{ tp, Tc, N },
                        "[{\"x\"}, {}, {}]", [&](const std::vector<Val> & a) {
                            std::string r = e.fresh();
                            e.body << "    " << r << " = func.call @" << name << "(" << a[0].n << ", " << a[1].n
                                   << ") : (" << e.ty(a[0]) << ", " << e.ty(a[1]) << ") -> "
                                   << e.ty(Shape{ Tp, N }, "f32") << e.loc() << "\n";
                            Val p{
                                r, { Tp, N },
                                 "f32"
                            };
                            if (Tp > Tc) {
                                p = e.slice(
                                    p, { 0, 0 },
                                    { Tc,
                                      N });  // slice before all-reduce (avoids XLA all-reduce-scatter bug + 16x smaller B=1 AR!)
                            }
                            Val p3 = e.reshape(p, { 1, Tc, N });
                            return ar_bf16 ? e.cvt(p3, "bf16") : p3;
                        });
                    return e.cvt(e.reduce(res, 0, "add"), "f32");
                } else {
                    std::string so = sa == 1 ? "[{}, {\"x\"}]" : "[{}, {}]";
                    y              = run_manual(
                        {
                            xp, wv
                    },
                        { sx, sw }, { Shape{ Tp, K }, Shape{ wv.s[0], N_loc } }, Shape{ Tp, N }, so,
                        [&](const std::vector<Val> & a) {
                            std::string r = e.fresh();
                            e.body << "    " << r << " = func.call @" << name << "(" << a[0].n << ", " << a[1].n
                                   << ") : (" << e.ty(a[0]) << ", " << e.ty(a[1]) << ") -> "
                                   << e.ty(Shape{ Tp, N_loc }, "f32") << e.loc() << "\n";
                            return Val{
                                r, { Tp, N_loc },
                                 "f32"
                            };
                        });
                }
            } else {
                std::string r = e.fresh();
                e.body << "    " << r << " = func.call @" << name << "(" << xp.n << ", " << wv.n << ") : (" << e.ty(xp)
                       << ", " << e.ty(wv) << ") -> " << e.ty(Shape{ Tp, N }, "f32") << e.loc() << "\n";
                y = Val{
                    r, { Tp, N },
                     "f32"
                };
            }
            return Tp > Tc ? e.slice(y, { 0, 0 }, { Tc, N }) : y;
        };
        Val y;
        if (T <= 512) {
            y = run_chunk(x_all, T);
        } else {
            std::vector<Val> parts;
            for (int64_t t0 = 0; t0 < T; t0 += 512) {
                int64_t tc = std::min<int64_t>(512, T - t0);
                parts.push_back(run_chunk(e.slice(x_all, { t0, 0 }, { t0 + tc, K }), tc));
            }
            y = e.concat(parts, 0);
        }
        Shape out = s[1].s;
        out[3]    = N;
        return e.reshape(y, out);
    }

    Val op_mul_mat(const Tensor & t, std::vector<Val> & s) {
        Val r;
        if (packed_rows(ts[t.src[0]].qtype, ts[t.src[0]].ne[0])) {
            r = packed_mul_mat(t, s);
        } else if (s[0].n.empty()) {
            return op_mul_mat_chunked(t, s);
        } else {
            r = dense_mul_mat(t, s);
        }
        if (s.size() > 2 && !s[2].n.empty()) {  // ggml_mul_mat_ext's weight scale: one value, or one per output channel
            Val sc = e.reshape(f32(s[2]), { numel(s[2].s) });
            r      = e.bin("multiply", r, sc.s[0] == 1 ? e.bcast(e.reshape(sc, {}), r.s, {}) : e.bcast(sc, r.s, { 3 }));
        }
        return r;
    }

    Val dense_mul_mat(const Tensor & t, std::vector<Val> & s) {
        Val a = s[0], b = s[1];
        // like ggml's CPU path: a half-precision weight multiplies activations cast to its type, f32 accumulate.
        // but a weight converted to bf16 here (wdtype) keeps f32 activations, which HIGH splits into three bf16
        // passes, rather than rounding them coarser (8 bits) than the CPU's f16 (11)
        if (a.dt != "f32" && !(a.dt == "bf16" && ts[t.src[0]].type != "bf16")) {
            b = e.cvt(b, a.dt);
        } else {
            b = f32(b);
        }
        a                             = e.repeat(e.repeat(a, 0, b.s[0] / a.s[0]), 1, b.s[1] / a.s[1]);
        // GGML_XLA_PAD_ROWS=n: fewer than n activation rows are zero-padded to n and sliced back after the dot, since
        // XLA turns a one-row dot into an f32 multiply and reduce, off the matrix unit
        static const int64_t pad_rows = getenv("GGML_XLA_PAD_ROWS") ? atoll(getenv("GGML_XLA_PAD_ROWS")) : 0;
        const int64_t        rows     = b.s[2];
        if (rows < pad_rows) {
            b = e.concat({ b, e.splat(0.0, Shape{ b.s[0], b.s[1], pad_rows - rows, b.s[3] }, b.dt) }, 2);
        }
        // a weight split by input columns (attn_output, ffn_down) leaves each chip a partial sum that is all-reduced in
        // the dot's type. Bf16 halves those bytes. On by default,
        // GGML_XLA_AR_BF16=0 sums in f32. Every multi-chip model run carries a text check
        static const bool ar_bf16 = !getenv("GGML_XLA_AR_BF16") || atoi(getenv("GGML_XLA_AR_BF16"));
        const bool        low     = ar_bf16 && chips() > 1 && split_axis(t.src[0]) == 1;
        Val               r       = e.dot(b, a, 3, 3, low ? "bf16" : "f32");  // (X, Y, j, i)
        if (low) {
            r = f32(r);
        }
        if (rows < pad_rows) {
            r = e.slice(r, { 0, 0, 0, 0 }, { r.s[0], r.s[1], rows, r.s[3] });
        }
        return r;
    }

    Val op_rope(const Tensor & t, std::vector<Val> & s) {
        Val     x      = f32(s[0]);
        int     n_dims = t.p[1], mode = t.p[2], n_ctx_orig = t.p[4];
        float   base = as_f32(t.p[5]), fscale = as_f32(t.p[6]), ext = as_f32(t.p[7]), mscale = as_f32(t.p[8]);
        float   beta_fast = as_f32(t.p[9]), beta_slow = as_f32(t.p[10]);
        bool    truncate = t.p[3] == 0;
        int64_t offs     = t.p[15];  // the rotated dims start here. The rest pass through
        // multi-section (MROPE 8, interleaved IMROPE 40): 4 positions a token (t, h, w, e), each pair's angle from the
        // one its section picks, rotated in NeoX order. Vision (24) is not translated
        bool    multi    = mode == 8 || mode == 40;
        if ((mode != 0 && mode != 2 && !multi) || offs + n_dims > x.s[3]) {
            fprintf(stderr, "rope mode %d is not handled\n", mode);
            exit(1);
        }
        int64_t half = n_dims / 2, T = x.s[1];
        // each pair's angle per position, as ggml's CPU cache builds it: theta_i = base^(-2i/n_dims) by repeated
        // multiplication, and YaRN (ext != 0) mixes the interpolated angle (fscale * theta) with the original by a ramp
        float   corr[2] = { 0, 0 };
        if (ext != 0.0f) {
            auto dim = [&](float rot) {
                return n_dims * logf(n_ctx_orig / (rot * 2 * (float) M_PI)) / (2 * logf(base));
            };
            float lo = dim(beta_fast), hi = dim(beta_slow);
            if (truncate) {
                lo = floorf(lo);
                hi = ceilf(hi);
            }
            corr[0] = std::max(0.0f, lo);
            corr[1] = std::min((float) (n_dims - 1), hi);
            mscale *= 1.0f + 0.1f * logf(1.0f / fscale);
        }
        std::vector<float> freq(half);
        float              theta = 1.0f, step = powf(base, -2.0f / n_dims);
        for (int64_t i = 0; i < half; i++, theta *= step) {
            float ramp = 0.0f;
            if (ext != 0.0f) {
                ramp = (1 - std::min(1.0f, std::max(0.0f, (i - corr[0]) / std::max(0.001f, corr[1] - corr[0])))) * ext;
            }
            freq[i] = theta * (fscale * (1 - ramp) + ramp);
        }
        Val ang;
        if (multi) {  // ggml_mrope_cache_init: pair i's sector is i % (sum of sections), its position by section
            const int sec[4] = { t.p[11], t.p[12], t.p[13], t.p[14] }, all = sec[0] + sec[1] + sec[2] + sec[3];
            Val       pos = e.cvt(e.reshape(s[1], { 4, T }), "f32");
            for (int k = 0; k < 4; k++) {
                std::vector<float> fk(half, 0.0f);
                for (int64_t i = 0; i < half; i++) {
                    int c = (int) (i % all), pick = 3;
                    if (mode == 40) {  // interleaved: t, h, w by sector % 3 while within 3x each section
                        pick = c % 3 == 1 && c < 3 * sec[1] ? 1 :
                               c % 3 == 2 && c < 3 * sec[2] ? 2 :
                               c % 3 == 0 && c < 3 * sec[0] ? 0 :
                                                              3;
                    } else {
                        pick = c < sec[0] ? 0 : c < sec[0] + sec[1] ? 1 : c < sec[0] + sec[1] + sec[2] ? 2 : 3;
                    }
                    fk[i] = pick == k ? freq[i] : 0.0f;
                }
                Val pk = e.reshape(e.slice(pos, { k, 0 }, { k + 1, T }), { T });
                Val term =
                    e.bin("multiply", e.bcast(pk, { T, half }, { 0 }), e.bcast(e.cst_vec(fk), { T, half }, { 1 }));
                ang = k ? e.bin("add", ang, term) : term;
            }
        } else {
            Val pos = e.cvt(e.reshape(s[1], { numel(s[1].s) }), "f32");
            ang     = e.bin("multiply", e.bcast(pos, { T, half }, { 0 }), e.bcast(e.cst_vec(freq), { T, half }, { 1 }));
        }
        if (s.size() > 2 && !s[2].n.empty()) {  // per-pair frequency factors divide each angle
            Val ff = e.slice(e.reshape(f32(s[2]), { numel(s[2].s) }), { 0 }, { half });
            ang    = e.bin("divide", ang, e.bcast(ff, { T, half }, { 1 }));
        }
        Shape hs{ x.s[0], x.s[1], x.s[2], half };
        Val   c = e.bcast(e.un("cosine", ang), hs, { 1, 3 }), sn = e.bcast(e.un("sine", ang), hs, { 1, 3 });
        if (mscale != 1.0f) {
            c  = e.scale(c, mscale);
            sn = e.scale(sn, mscale);
        }  // ggml's attn_factor scales both
        Val rot = e.slice(x, { 0, 0, 0, offs }, { x.s[0], x.s[1], x.s[2], offs + n_dims });
        Val x0, x1;
        if (mode == 2 || multi) {  // NeoX: dim i pairs with dim i + n_dims/2
            x0 = e.slice(rot, { 0, 0, 0, 0 }, hs);
            x1 = e.slice(rot, { 0, 0, 0, half }, rot.s);
        } else {  // normal: dims 2i and 2i+1 pair
            Shape ps{ x.s[0], x.s[1], x.s[2], half, 2 };
            Val   p = e.reshape(rot, ps);
            x0      = e.reshape(e.slice(p, { 0, 0, 0, 0, 0 }, { x.s[0], x.s[1], x.s[2], half, 1 }), hs);
            x1      = e.reshape(e.slice(p, { 0, 0, 0, 0, 1 }, ps), hs);
        }
        Val   r0 = e.bin("subtract", e.bin("multiply", x0, c), e.bin("multiply", x1, sn));
        Val   r1 = e.bin("add", e.bin("multiply", x0, sn), e.bin("multiply", x1, c));
        Shape one{ x.s[0], x.s[1], x.s[2], half, 1 };
        Val   out = mode == 2 || multi ? e.concat({ r0, r1 }, 3) :
                                         e.reshape(e.concat({ e.reshape(r0, one), e.reshape(r1, one) }, 4), rot.s);
        std::vector<Val> parts;
        if (offs > 0) {
            parts.push_back(e.slice(x, { 0, 0, 0, 0 }, { x.s[0], x.s[1], x.s[2], offs }));
        }
        parts.push_back(out);
        if (offs + n_dims < x.s[3]) {
            parts.push_back(e.slice(x, { 0, 0, 0, offs + n_dims }, x.s));
        }
        return parts.size() == 1 ? out : e.concat(parts, 3);
    }

    // a K or V view (D, cells, heads) whose cells are whole rows of its cache, as llama.cpp lays them out: kv_rows'
    // cells gathered straight from the cache's rows. Reading the view first re-tiles the whole cache into
    // (cells, heads, D) on the TPU, on every layer and every step, however few cells the gather takes
    // the cache under a K or V view as a table of whole rows (cells, heads * D), and the view's first row in it
    // a backend greedy sampler's argmax reads one row of llama.cpp's padded logits, one node a sequence: every row
    // goes through one argmax of the whole table, once a module, and each node slices its own (256 argmaxes
    // over a vocabulary split across 4 chips, 19.0 ms of ARGMAX and 18.9 of copies a step). Others read their source
    std::map<int, Val> argmax_rows;  // the table's base tensor id -> its rows' argmax

    Val op_argmax(const Tensor & t, const std::vector<Val> & s) {
        const Tensor & x = ts[t.src[0]];
        if (x.view_src >= 0 && x.dyn < 0) {
            const Tensor & p  = ts[x.view_src];
            const int64_t  es = elem_size(p.type);
            if (p.view_src < 0 && mem.count(p.id) && p.ne[2] == 1 && p.ne[3] == 1 && p.nb[0] == es &&
                p.nb[1] == p.ne[0] * es && numel(shape_of(x)) == p.ne[0] && x.view_offs % p.nb[1] == 0) {
                auto it = argmax_rows.find(p.id);
                if (it == argmax_rows.end()) {
                    const Val tab = f32(e.reshape(read(p), { p.ne[1], p.ne[0] }));
                    const int tp  = chips();
                    it =
                        argmax_rows.emplace(p.id, tp > 1 && p.ne[0] % tp == 0 ? e.argmax_split(tab, tp) : e.argmax(tab))
                            .first;
                }
                const int64_t r = x.view_offs / p.nb[1];
                return e.reshape(e.slice(it->second, { r }, { r + 1 }), shape_of(t));
            }
        }
        return e.reshape(e.argmax(f32(s[0])), shape_of(t));
    }

    bool cache_table(const Tensor & p, Val & table, Val & at, bool by_head = false) {
        int64_t es = elem_size(p.type), rl = p.ne[0] * p.ne[2];
        if (p.view_src < 0 || p.ne[3] != 1 || p.nb[0] != es || p.nb[2] != p.ne[0] * es || p.nb[1] != rl * es ||
            p.view_offs % (rl * es)) {
            return false;
        }
        const Val & held = mem.at(base(p));
        int64_t     N    = numel(held.s);
        if (N % rl) {
            return false;
        }
        at              = p.dyn >= 0 ? e.bin("divide", dyn_start(p), e.cst((double) rl, "i64")) :
                                       e.cst((double) (p.view_offs / es / rl), "i64");
        const Shape hd  = arg_dims(ts[base(p)]);
        // by_head, a cache held heads major: the table stays (cells, KV heads, D). Merged into rows of heads * D it is
        // relaid on every read
        const bool  as3 = by_head && split_axis(base(p)) == head_major_axis && hd.size() == 3 && hd[1] * hd[2] == rl &&
                          numel(hd) == N;
        table           = e.reshape(held, as3 ? hd : Shape{ N / rl, rl });
        return true;
    }

    // a stream's u-th cell after the prompt is a table row, so u stays under rows / streams: the strided reads take
    // U * streams rows, at most the table, never nc * streams.
    // a cell past U, which only the table's last partial row of streams can hold, sends the step to the gather
    static int64_t strided_u(int64_t table_rows, int64_t ns, int64_t nc) { return std::min(nc, table_rows / ns); }

    // the rows after the prompt, U * ns of them from at + P, as (U, ns, row...): a slice clamped back to fit the
    // table, then moved up by what the clamp took. A row is the table's trailing dims, (heads * D) or (heads, D)
    Val tail_block(const Val & table, const Val & at, const Val & P, int64_t U, int64_t ns) {
        int64_t          rows_n = table.s[0];
        Val              z = e.cst(0.0, "i64"), first = e.bin("add", at, P);
        Val              s0 = e.bin("minimum", first, e.cst((double) (rows_n - U * ns), "i64"));
        Shape            sz = table.s, out{ U, ns };
        std::vector<Val> from(table.s.size(), z), back(table.s.size(), z);
        sz[0] = U * ns, from[0] = s0, back[0] = e.bin("subtract", first, s0);
        out.insert(out.end(), table.s.begin() + 1, table.s.end());
        Val blk = e.dslice(table, from, sz);
        blk     = e.dslice(e.concat({ blk, e.splat(0.0, sz, table.dt) }, 0), back, sz);
        return e.reshape(blk, out);
    }

    // "stablehlo.if"(c) with each branch emitted by its function. Both return the same type
    Val emit_if(const Val & c, const std::function<Val()> & yes, const std::function<Val()> & no) {
        auto branch = [&](const std::function<Val()> & f) {
            std::ostringstream outer;
            outer.swap(e.body);
            Val         v = f();
            std::string b = e.body.str() + "      \"stablehlo.return\"(" + v.n + ") : (" + e.ty(v) + ") -> ()\n";
            e.body.swap(outer);
            return std::make_pair(b, v);
        };
        auto [y, yv] = branch(yes);
        auto [n, nv] = branch(no);
        return e.op1(
            "\"stablehlo.if\"(" + c.n + ") ({\n" + y + "    }, {\n" + n + "    }) : (" + e.ty(c) + ") -> " + e.ty(yv),
            yv.s, yv.dt);
    }

    bool cache_rows(const Tensor & p, const Val & idx, Val & out, const Val * rows = nullptr) {
        Val table, at;
        if (!cache_table(p, table, at)) {
            return false;
        }
        auto gather = [&] {
            return e.gather_rows(table, e.bin("add", idx, e.bcast(at, idx.s, {})));
        };
        if (!rows || rows->s[2] < 2) {
            out = gather();
            return true;
        }
        // GGML_XLA_KVU_STRIDE=1: llama.cpp gives a decode step's cells in order from its head (find_slot), so with
        // every stream decoding, stream s's cells are the shared prompt's P cells, then P + t * ns + s. Where kv_rows
        // is exactly that (checked here on the device), the rows are a slice of the cache read as (t, ns) and
        // transposed, with no gather. Anywhere else (streams joined or left, holes reused) the gather runs
        int64_t ns = rows->s[2], nc = rows->s[3], rl = table.s[1], U = strided_u(table.s[0], ns, nc);
        if (U < 1) {
            out = gather();
            return true;
        }
        auto sp = strided_check(*rows, U);
        out     = emit_if(
            sp.first,
            [&] {
                step in(e, "kv_rows strided");  // a trace tells the branches apart
                Val  z    = e.cst(0.0, "i64");
                Val  by_s = e.transpose(tail_block(table, at, sp.second, U, ns), { 1, 0, 2 });  // (ns, u, rl)
                // column j of the tail is u = j - P: shift right by P
                Val  sh   = e.dslice(e.concat({ e.splat(0.0, { ns, nc, rl }, table.dt), by_s,
                                                e.splat(0.0, { ns, nc - U, rl }, table.dt) },
                                              1),
                                     { z, e.bin("subtract", e.cst((double) nc, "i64"), sp.second), z }, { ns, nc, rl });
                Val  pre  = e.bcast(e.dslice(table, { at, z }, { nc, rl }), { ns, nc, rl }, { 1, 2 });
                Val  in_p = e.bcast(e.icmp("LT", e.iota({ nc }, 0, "i64"), e.bcast(sp.second, { nc }, {})),
                                    { ns, nc, rl }, { 1 });
                return e.reshape(e.select(in_p, pre, sh), { ns * nc, rl });
            },
            gather);
        return true;
    }

    // whether kv_rows (1, 1, ns, nc) follows the decode order with every cell under U, and the prompt's cell count P
    std::pair<Val, Val> strided_check(const Val & rows, int64_t U) {
        int64_t ns = rows.s[2], nc = rows.s[3];
        auto &  sp = strided_of[rows.n + "/" + std::to_string(U)];
        if (sp.first.n.empty()) {
            Shape g{ ns, nc };
            Val   r2 = e.cvt(e.reshape(rows, g), "i64");
            Val   j1 = e.iota({ nc }, 0, "i64"), r1 = e.reshape(e.slice(r2, { 1, 0 }, { 2, nc }), { nc });
            // stream 1's leading cells numbered as their columns are the shared prompt (stream 0's run on past it)
            Val   P = e.reduce(e.select(e.icmp("EQ", r1, j1), e.splat((double) nc, { nc }, "i64"), j1), 0, "minimum");
            Val   J = e.iota(g, 1, "i64"), S = e.iota(g, 0, "i64"), Pb = e.bcast(P, g, {});
            Val   tail =
                e.bin("add", e.bin("add", Pb, e.bin("multiply", e.bin("subtract", J, Pb), e.splat(ns, g, "i64"))), S);
            Val want = e.select(e.icmp("LT", J, Pb), J, tail);
            Val in_u = e.icmp("LT", e.bin("subtract", J, Pb), e.splat((double) U, g, "i64"));
            Val good =
                e.bin("or", e.icmp("LT", r2, e.splat(0.0, g, "i64")), e.bin("and", e.icmp("EQ", r2, want), in_u));
            Val all = e.reduce(e.cvt(e.reshape(good, { ns * nc }), "i32"), 0, "minimum");
            sp      = { e.icmp("EQ", all, e.cst(1.0, "i32")), P };
        }
        return sp;
    }

    // a general dot_general: batch dims lb / rb, contracting lc / rc. Result (batch, a's free, b's free)
    Val dotg(const Val &                  a,
             const Val &                  b,
             const std::vector<int64_t> & lb,
             const std::vector<int64_t> & rb,
             int64_t                      lc,
             int64_t                      rc,
             const std::string &          out_dt) {
        auto list = [](const std::vector<int64_t> & v) {
            std::string s;
            for (size_t i = 0; i < v.size(); i++) {
                s += (i ? ", " : "") + std::to_string(v[i]);
            }
            return s;
        };
        auto has = [](const std::vector<int64_t> & v, int64_t i) {
            return std::find(v.begin(), v.end(), i) != v.end();
        };
        Shape s;
        for (int64_t i : lb) {
            s.push_back(a.s[i]);
        }
        for (int64_t i = 0; i < (int64_t) a.s.size(); i++) {
            if (!has(lb, i) && i != lc) {
                s.push_back(a.s[i]);
            }
        }
        for (int64_t i = 0; i < (int64_t) b.s.size(); i++) {
            if (!has(rb, i) && i != rc) {
                s.push_back(b.s[i]);
            }
        }
        return e.op1("\"stablehlo.dot_general\"(" + a.n + ", " + b.n +
                         ") {dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [" + list(lb) +
                         "], rhs_batching_dimensions = [" + list(rb) + "], lhs_contracting_dimensions = [" +
                         std::to_string(lc) + "], rhs_contracting_dimensions = [" + std::to_string(rc) + "]>" +
                         e.precision() + "} : (" + e.ty(a) + ", " + e.ty(b) + ") -> " + e.ty(s, out_dt),
                     s, out_dt);
    }

    std::map<std::string, std::pair<Val, Val>> strided_of;  // kv_rows value: (its pattern holds, prompt cells)

    // GGML_XLA_KERNELS=<dir>: a prefill attention whose shape has a kernel file there (kernel_file.py: the two-cache
    // fork of JAX's ragged paged attention, lowered offline) calls it, reading the bf16 cache as pages with no copy.
    // The kernel sees one sequence, a causal prefix of the view's cells: its length is the last query's unmasked cells,
    // its pages the view's, from where the view starts. Whether the mask is exactly that is known only at run time
    // (a sliding window, or several sequences, masks otherwise), so `ok` says so and the caller picks the kernel's
    // result or the dots'. GGML_XLA_KERNELS_MIN_CELLS=n: only a view of n cells or more. Emits the kernel's inputs and
    // ok. `call` is the kernel's call and result, for the caller's branch
    bool spliced_attention(const Tensor & t, std::vector<Val> & s, Val & ok, std::function<Val()> & call) {
        static const char *  dir = getenv("GGML_XLA_KERNELS");
        static const int64_t min_cells =
            getenv("GGML_XLA_KERNELS_MIN_CELLS") ? atoll(getenv("GGML_XLA_KERNELS_MIN_CELLS")) : 0;
        const int64_t page = 128;
        if (!dir || s.size() < 4 || s[3].n.empty() || (s.size() > 4 && !s[4].n.empty()) ||
            (s.size() > 5 && !s[5].n.empty())) {
            return false;
        }
        const Tensor &kt = ts[t.src[1]], &vt = ts[t.src[2]];
        if (kt.ne[1] < min_cells) {
            return false;
        }
        Val     q = s[0];
        int64_t H = q.s[1], T = q.s[2], D = q.s[3], KVH = kt.ne[2], row = KVH * D;
        if (q.s[0] != 1 || T < 2 || as_f32(t.p[1]) != 0.0f || as_f32(t.p[2]) != 0.0f || vt.ne[1] != kt.ne[1]) {
            return false;
        }
        for (const Tensor * p : { &kt, &vt }) {
            int64_t start_step =
                p->dyn >= 0 ? outer_stride(*p) / 2 : p->view_offs / 2;  // elements. Whole pages of cells
            if (p->type != "bf16" || p->view_src < 0 || p->ne[3] != 1 || p->nb[0] != 2 || p->nb[2] != p->ne[0] * 2 ||
                p->nb[1] != row * 2 || start_step % (row * page)) {
                return false;
            }
        }
        const Val &kb = mem.at(base(kt)), &vb = mem.at(base(vt));
        int64_t    cells = numel(kb.s) / row, P = (kt.ne[1] + page - 1) / page;
        if (numel(kb.s) % row || numel(vb.s) != cells * row || cells % page) {
            return false;
        }
        std::string name = "rpa2_q" + std::to_string(T) + "_c" + std::to_string(cells) + "_p" + std::to_string(P) +
                           "_kvh" + std::to_string(KVH) + "_h" + std::to_string(H) + "_d" + std::to_string(D);
        if (!kernels.count(
                name)) {  // with no file there and GGML_XLA_RPA_EMIT, mosaic_rpa.h writes it: the same text, no JAX
            std::ifstream f(std::string(dir) + "/" + name + ".mlir");
            std::string   head, body;
            if (f && std::getline(f, head)) {
                body.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
                const char * sc = strstr(head.c_str(), "\"scale\": ");
                if (!sc || fabs(atof(sc + 9) - as_f32(t.p[0])) > 1e-6 * fabs(as_f32(t.p[0]))) {
                    return false;
                }
            } else if (!rpa_emit() ||
                       (body = mosaic::rpa_kernel_file(false, T, cells, P, KVH, H, D, as_f32(t.p[0]))).empty()) {
                return false;
            }
            kernels[name] = body;
            fprintf(stderr, "ggml-xla: spliced %s%s\n", name.c_str(), head.empty() ? " (written by mosaic_rpa.h)" : "");
        }
        Val     mask = f32(s[3]);
        int64_t C    = kt.ne[1];
        if (mask.s[3] != C || mask.s[2] < T) {
            return false;
        }
        step at(e, "spliced attention");
        auto cmp = [&](const char * dir, const Val & a, const Val & b, const char * kind) {
            std::string n = e.fresh();
            e.body << "    " << n << " = stablehlo.compare " << dir << ", " << a.n << ", " << b.n << ", " << kind
                   << " : (" << e.ty(a) << ", " << e.ty(b) << ") -> " << e.ty(a.s, "i1") << e.loc() << "\n";
            return Val{ n, a.s, "i1" };
        };
        Val m = e.reshape(e.slice(mask, { 0, 0, 0, 0 }, { 1, 1, T, C }), { T, C });
        Val keep =
            e.cvt(cmp("GT", m, e.splat(-1e30, m.s, "f32"), "FLOAT"), "i32");  // (T, C): 1 where a query sees a cell
        Val last = e.reshape(e.slice(keep, { T - 1, 0 }, { T, C }), { C });
        Val len  = e.reduce(last, 0, "add");
        // the causal prefix: query i sees cells [0, len - T + i]
        Val upto = e.bin("add", e.iota({ T, C }, 0, "i32"),
                         e.bcast(e.bin("subtract", len, e.cst((double) (T - 1), "i32")), { T, C }, {}));
        Val want = e.cvt(cmp("LT", e.iota({ T, C }, 1, "i32"), upto, "SIGNED"), "i32");
        Val off  = e.reduce(e.reshape(e.un("abs", e.bin("subtract", keep, want)), { T * C }), 0, "add");
        ok       = cmp("EQ", off, e.cst(0.0, "i32"), "SIGNED");
        Val   qt = e.cvt(e.transpose(e.reshape(q, { H, T, D }), { 1, 0, 2 }), "bf16");
        Shape pages{ cells / page, page, KVH, D };
        Val   kp = e.reshape(kb, pages), vp = e.reshape(vb, pages);
        Val   first = kt.dyn >= 0 ? e.bin("divide", dyn_start(kt), e.cst((double) (row * page), "i64")) :
                                    e.cst((double) (kt.view_offs / 2 / row / page), "i64");
        Val   idx   = e.bin("add", e.iota({ 1, P }, 1, "i32"), e.bcast(e.cvt(first, "i32"), { 1, P }, {}));
        call        = [=]() {
            std::string r = e.fresh();
            e.body << "    " << r << " = func.call @" << name << "(" << qt.n << ", " << kp.n << ", " << vp.n << ", "
                   << idx.n << ", " << len.n << ") : (" << e.ty(qt) << ", " << e.ty(kp) << ", " << e.ty(vp) << ", "
                   << e.ty(idx) << ", " << e.ty(len) << ") -> " << e.ty(qt) << e.loc() << "\n";
            return e.reshape(e.cvt({ r, qt.s, "bf16" }, "f32"), { 1, T, H, D });
        };
        return true;
    }

    // GGML_XLA_DECODE_ATTN=1 with GGML_XLA_KERNELS=<dir>: a decode step's attention, one query in each of S streams,
    // each stream its own slab of the cache (no -kvu), calls the S-sequence form of the two-cache kernel (kernel_file.py
    // rpa2d): stream i reads its slab's first pages, up to the cells its mask row keeps. `ok` holds where every stream's
    // mask is a causal prefix of at least one cell. The caller runs the dots otherwise. A shape it can't take is named
    // once on stderr
    bool spliced_decode(const Tensor & t, std::vector<Val> & s, Val & ok, std::function<Val()> & call) {
        static const char *          dir = getenv("GGML_XLA_KERNELS");
        static const bool            on  = getenv("GGML_XLA_DECODE_ATTN") && atoi(getenv("GGML_XLA_DECODE_ATTN"));
        static std::set<std::string> told;
        auto                         skip = [&](const std::string & why) {
            if (told.insert(why).second) {
                fprintf(stderr, "ggml-xla: decode attention not spliced: %s\n", why.c_str());
            }
            return false;
        };
        const int64_t page = 128;
        if (!dir || !on || s.size() < 4 || s[3].n.empty() || (s.size() > 4 && !s[4].n.empty()) ||
            (s.size() > 5 && !s[5].n.empty())) {
            return false;
        }
        const Tensor &kt = ts[t.src[1]], &vt = ts[t.src[2]];
        Val           q = s[0];
        int64_t       S = q.s[0], H = q.s[1], T = q.s[2], D = q.s[3], KVH = kt.ne[2], row = KVH * D, C = kt.ne[1];
        if (T != 1) {
            return false;
        }
        if (kt.ne[3] != S || vt.ne[3] != S || vt.ne[1] != C) {
            return skip("K and V views are not one slab a stream");
        }
        if (as_f32(t.p[1]) != 0.0f || as_f32(t.p[2]) != 0.0f) {
            return skip("max bias or softcap");
        }
        // a lifted view (its start a runtime offset, lift_offsets) starts at whole multiples of its outer stride
        for (const Tensor * p : { &kt, &vt }) {
            if (p->type != "bf16" || p->view_src < 0 || p->nb[0] != 2 || p->nb[2] != p->ne[0] * 2 ||
                p->nb[1] != row * 2 ||
                (p->dyn >= 0 ? (outer_stride(*p) / 2) % (row * page) : (p->view_offs / 2) % (row * page)) ||
                (p->nb[3] / 2) % (row * page) || p->nb[3] != kt.nb[3] || (p->dyn < 0) != (kt.dyn < 0) ||
                (p->dyn < 0 && p->view_offs != kt.view_offs)) {
                return skip("cache view layout (" + p->type + ", lifted " + std::to_string(p->dyn >= 0) + ")");
            }
        }
        const Val &kb = mem.at(base(kt)), &vb = mem.at(base(vt));
        int64_t    cells = numel(kb.s) / row, P = (C + page - 1) / page;
        int64_t    first = kt.view_offs / 2 / row / page, stride = kt.nb[3] / 2 / row / page;
        if (numel(kb.s) % row || numel(vb.s) != cells * row || cells % page ||
            (kt.dyn < 0 && first + (S - 1) * stride + P > cells / page)) {
            return skip("cache buffer is not whole pages holding every stream's view");
        }
        std::string name = "rpa2d_s" + std::to_string(S) + "_c" + std::to_string(cells) + "_p" + std::to_string(P) +
                           "_kvh" + std::to_string(KVH) + "_h" + std::to_string(H) + "_d" + std::to_string(D);
        if (!kernels.count(
                name)) {  // with no file there and GGML_XLA_RPA_EMIT, mosaic_rpa.h writes it: the same text, no JAX
            std::ifstream f(std::string(dir) + "/" + name + ".mlir");
            std::string   head, body;
            if (f && std::getline(f, head)) {
                body.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
                const char * sc = strstr(head.c_str(), "\"scale\": ");
                if (!sc || fabs(atof(sc + 9) - as_f32(t.p[0])) > 1e-6 * fabs(as_f32(t.p[0]))) {
                    return skip("scale differs from " + name);
                }
            } else if (!rpa_emit() ||
                       (body = mosaic::rpa_kernel_file(true, S, cells, P, KVH, H, D, as_f32(t.p[0]))).empty()) {
                return skip("no kernel file " + name + (rpa_emit() ? ", and mosaic_rpa.h has no template for it" : ""));
            }
            kernels[name] = body;
            fprintf(stderr, "ggml-xla: spliced %s%s\n", name.c_str(), head.empty() ? " (written by mosaic_rpa.h)" : "");
        }
        Val mask = f32(s[3]);
        if (mask.s[3] != C || (mask.s[0] != S && mask.s[0] != 1)) {
            return skip("mask shape");
        }
        step at(e, "spliced decode attention");
        auto cmp = [&](const char * dir, const Val & a, const Val & b, const char * kind) {
            std::string n = e.fresh();
            e.body << "    " << n << " = stablehlo.compare " << dir << ", " << a.n << ", " << b.n << ", " << kind
                   << " : (" << e.ty(a) << ", " << e.ty(b) << ") -> " << e.ty(a.s, "i1") << e.loc() << "\n";
            return Val{ n, a.s, "i1" };
        };
        Val m = e.reshape(e.slice(mask, { 0, 0, 0, 0 }, { mask.s[0], 1, 1, C }), { mask.s[0], C });
        if (mask.s[0] != S) {
            m = e.bcast(e.reshape(m, { C }), { S, C }, { 1 });
        }
        Val keep  = e.cvt(cmp("GT", m, e.splat(-1e30, m.s, "f32"), "FLOAT"),
                          "i32");  // (S, C): 1 where a stream's query sees a cell
        Val len   = e.reduce(keep, 1, "add");
        Val want  = e.cvt(cmp("LT", e.iota({ S, C }, 1, "i32"), e.bcast(len, { S, C }, { 0 }), "SIGNED"), "i32");
        Val off   = e.reduce(e.reshape(e.un("abs", e.bin("subtract", keep, want)), { S * C }), 0, "add");
        Val empty = e.reduce(e.cvt(cmp("EQ", len, e.splat(0.0, len.s, "i32"), "SIGNED"), "i32"), 0, "add");
        ok        = cmp("EQ", e.bin("add", off, empty), e.cst(0.0, "i32"), "SIGNED");
        Val   qt  = e.cvt(e.reshape(q, { S, H, D }), "bf16");
        Shape pages{ cells / page, page, KVH, D };
        Val   kp = e.reshape(kb, pages), vp = e.reshape(vb, pages);
        Val   from = kt.dyn >= 0 ?
                         e.bcast(e.cvt(e.bin("divide", dyn_start(kt), e.cst((double) (row * page), "i64")), "i32"),
                                 { S, P }, {}) :
                         e.splat((double) first, { S, P }, "i32");
        Val   idx  = e.bin("add", e.iota({ S, P }, 1, "i32"),
                           e.bin("add", e.scale(e.iota({ S, P }, 0, "i32"), (double) stride), from));
        call       = [=]() {
            std::string r = e.fresh();
            e.body << "    " << r << " = func.call @" << name << "(" << qt.n << ", " << kp.n << ", " << vp.n << ", "
                   << idx.n << ", " << len.n << ") : (" << e.ty(qt) << ", " << e.ty(kp) << ", " << e.ty(vp) << ", "
                   << e.ty(idx) << ", " << e.ty(len) << ") -> " << e.ty(qt) << e.loc() << "\n";
            return e.reshape(e.cvt({ r, qt.s, "bf16" }, "f32"), { S, 1, H, D });
        };
        return true;
    }

    Val op_flash_attn_ext(const Tensor & t, std::vector<Val> & s) {
        Val                  ok;
        std::function<Val()> call;
        // the attention kernels have no sinks or indexed bias, so attention with either takes the dots
        if ((s.size() > 4 && !s[4].n.empty()) || (s.size() > 6 && !s[6].n.empty()) ||
            (!spliced_attention(t, s, ok, call) && !spliced_decode(t, s, ok, call))) {
            return dots_attention(t, s);
        }
        // stablehlo.if runs one branch: the kernel where the mask is its causal prefix, the dots otherwise. Each
        // branch is emitted on its own and may use any value above it
        std::ostringstream outer;
        outer.swap(e.body);
        auto branch = [&](const std::function<Val()> & f) {
            Val         v = f();
            std::string b = e.body.str() + "      \"stablehlo.return\"(" + v.n + ") : (" + e.ty(v) + ") -> ()\n";
            e.body.str("");
            e.body.clear();
            return std::make_pair(b, v);
        };
        auto [kernel, kv] = branch(call);
        auto [dots, dv]   = branch([&] { return dots_attention(t, s); });
        e.body.swap(outer);
        std::string r = e.fresh();
        e.body << "    " << r << " = \"stablehlo.if\"(" << ok.n << ") ({\n"
               << kernel << "    }, {\n"
               << dots << "    }) : (" << e.ty(ok) << ") -> " << e.ty(kv) << e.loc() << "\n";
        return { r, kv.s, kv.dt };
    }

    Val dots_attention(const Tensor & t, std::vector<Val> & s) {
        // K and V as the cache holds them, (S, KV, KVH, D): the dots batch over heads in place, where reading them as
        // (S, KVH, KV, D) copies the whole cache into that order on every call (this transpose undoes the read's)
        Val kc = e.transpose(s[1], { 0, 2, 1, 3 }), vc = e.transpose(s[2], { 0, 2, 1, 3 });
        if (s.size() > 5 &&
            !s[5].n.empty()) {  // kv_rows (one cache for all streams, -kvu): slice i reads cache rows rows[i]
            Val     r  = s[5];  // (1, 1, slices, columns). A negative row is padding, read as row 0 and masked out
            int64_t ns = r.s[2], nc = r.s[3];
            if (kc.s[0] != 1) {
                fprintf(stderr, "kv_rows over %lld caches is not handled\n", (long long) kc.s[0]);
                exit(1);
            }
            Val idx          = e.cvt(e.reshape(r, { ns * nc, 1 }), "i64");
            idx              = e.bin("maximum", idx, e.splat(0.0, idx.s, "i64"));
            const int stride = kvu_stride();
            auto      pick   = [&](const Val & x, int k, bool strided) {
                step at(e, "kv_rows gather");
                Val  rows;
                if (!cache_rows(ts[t.src[k]], idx, rows, strided ? &r : nullptr)) {
                    rows = e.gather_rows(e.reshape(x, { x.s[1], x.s[2] * x.s[3] }), idx);
                }
                return e.reshape(rows, { ns, nc, x.s[2], x.s[3] });
            };
            // GGML_XLA_KVU_STRIDE=2: where kv_rows follows the decode order (cache_rows), attention reads the cache
            // as it lies: the prompt's cells scored once for every stream, the cells after it per stream from the
            // (U, ns) block, and no stream's row list written (one relayout of those rows, 17.6 of a 75.3 ms
            // step at 256 streams). Anywhere else the gathered attention runs. GGML_XLA_KVU_STRIDE=3 is an experiment
            // only: the strided attention with no fallback, to time a module without both paths in each layer's if
            //. It is wrong wherever the order does not hold. With
            // strided_order set by the host's check, STRIDE=2 emits the one path that check chose (55.34 ms a
            // step at 256 streams against the gather's 77.47)
            const int mode = stride == 2 && strided_order == 1 ? 3 : stride == 2 && strided_order == 0 ? 0 : stride;
            Val       kt, ka, vt, va;
            if (mode >= 2 && ns >= 2 && s[0].s[0] == ns && (s.size() < 7 || s[6].n.empty()) &&
                cache_table(ts[t.src[1]], kt, ka, true) && cache_table(ts[t.src[2]], vt, va, true) && kt.s == vt.s &&
                kt.dt == vt.dt) {
                int64_t U = strided_u(kt.s[0], ns, nc);
                if (U >= 1) {
                    auto sp = strided_check(r, U);
                    if (mode == 3) {
                        step in(e, "kvu attention strided");
                        return strided_attend(t, s, kt, ka, vt, va, sp.second, U, ns, nc);
                    }
                    return emit_if(
                        sp.first,
                        [&] {
                            step in(e, "kvu attention strided");
                            return strided_attend(t, s, kt, ka, vt, va, sp.second, U, ns, nc);
                        },
                        [&] { return rows_attend(t, s, pick(kc, 1, false), pick(vc, 2, false)); });
                }
            }
            kc = pick(kc, 1, mode == 1);
            vc = pick(vc, 2, mode == 1);
        }
        return rows_attend(t, s, kc, vc);
    }

    // GGML_XLA_ATTN_BF16=1: a bf16 cache is read as bf16 by both dots (Q and the probabilities rounded to bf16, f32
    // accumulate), as vLLM-TPU's kernel does, where f32 copies of K and V are written and read again on every layer
    // and step
    static bool attn_low(const std::string & dt) {
        // on by default (every benchmark ran it). GGML_XLA_ATTN_BF16=0 reads the cache as f32
        static const bool attn_bf16 = !getenv("GGML_XLA_ATTN_BF16") || atoi(getenv("GGML_XLA_ATTN_BF16"));
        return attn_bf16 && dt == "bf16";
    }

    // attention over the strided cache: the scores (S, H, T, nc) put together from the prompt's (one dot for every
    // stream against the view's first nc rows. The columns past P are dropped) and the tail's (each stream against
    // its own U cells of the (U, ns) block, shifted right by P), so the mask and softmax are rows_attend's
    Val strided_attend(const Tensor &     t,
                       std::vector<Val> & s,
                       const Val &        kt,
                       const Val &        ka,
                       const Val &        vt,
                       const Val &        va,
                       const Val &        P,
                       int64_t            U,
                       int64_t            ns,
                       int64_t            nc) {
        const bool low = attn_low(kt.dt);
        Val        q   = low ? e.cvt(s[0], "bf16") : f32(s[0]);
        int64_t S = q.s[0], H = q.s[1], T = q.s[2], D = q.s[3], rl = numel(kt.s) / kt.s[0], KVH = rl / D, rep = H / KVH;
        Val     z  = e.cst(0.0, "i64");
        auto    cv = [&](const Val & x) {
            return low ? x : f32(x);
        };
        auto window = [&](const Val & tab,
                          const Val & at) {  // tab (cells, heads * D) or, heads major, (cells, heads, D)
            Shape            sz = tab.s;
            std::vector<Val> from(tab.s.size(), z);
            sz[0] = nc, from[0] = at;
            return cv(e.reshape(e.dslice(tab, from, sz), { nc, KVH, D }));
        };
        auto block = [&](const Val & tab, const Val & at) {
            return cv(e.reshape(tail_block(tab, at, P, U, ns), { U, ns, KVH, D }));
        };
        Val   q4 = e.reshape(q, { S, KVH, rep * T, D });
        Shape g{ S, H, T, nc };
        Val   pre  = e.reshape(e.transpose(dotg(q4, window(kt, ka), { 1 }, { 1 }, 3, 2, "f32"), { 1, 0, 2, 3 }), g);
        Val   tl   = e.reshape(dotg(q4, block(kt, ka), { 0, 1 }, { 1, 2 }, 3, 3, "f32"), { S, H, T, U });
        Val   sh   = e.dslice(e.concat({ e.splat(0.0, g, "f32"), tl, e.splat(0.0, { S, H, T, nc - U }, "f32") }, 3),
                              { z, z, z, e.bin("subtract", e.cst((double) nc, "i64"), P) }, g);
        Val   in_p = e.bcast(e.icmp("LT", e.iota({ nc }, 0, "i64"), e.bcast(P, { nc }, {})), g, { 3 });
        Val   p    = softmax_of(t, s, e.select(in_p, pre, sh), T, low);
        // the probabilities split the same way: the prompt's columns against the shared rows, the tail's per stream
        Val   pp   = e.select(in_p, p, e.splat(0.0, g, p.dt));
        Val   o1 = e.transpose(dotg(e.reshape(pp, { S, KVH, rep * T, nc }), window(vt, va), { 1 }, { 1 }, 3, 0, "f32"),
                               { 1, 0, 2, 3 });
        Val   pt = e.dslice(e.concat({ p, e.splat(0.0, { S, H, T, U }, p.dt) }, 3), { z, z, z, P }, { S, H, T, U });
        Val   o2 = dotg(e.reshape(pt, { S, KVH, rep * T, U }), block(vt, va), { 0, 1 }, { 1, 2 }, 3, 0, "f32");
        Val   o  = e.reshape(e.bin("add", o1, o2), { S, H, T, D });
        return e.transpose(o, { 0, 2, 1, 3 });  // (S, H, T, D) -> (S, T, H, D)
    }

    Val rows_attend(const Tensor & t, std::vector<Val> & s, const Val & kc, const Val & vc) {
        const bool low = attn_low(kc.dt) && vc.dt == "bf16";
        Val        q = low ? e.cvt(s[0], "bf16") : f32(s[0]), k = low ? kc : f32(kc), v = low ? vc : f32(vc);
        // grouped heads: query head h reads K/V head h / rep, so (S, H, T, D) is (S, KVH, rep * T, D) as laid out, and
        // each K/V head is read once instead of copied rep times
        int64_t    S = q.s[0], H = q.s[1], T = q.s[2], KVH = k.s[2], rep = H / KVH;
        Val att = e.reshape(e.dot(e.reshape(q, { S, KVH, rep * T, q.s[3] }), k, 3, 3, "f32", 2), { S, H, T, k.s[1] });
        Val p   = softmax_of(t, s, att, T, low);
        Val o   = e.reshape(e.dot(e.reshape(p, { S, KVH, rep * T, p.s[3] }), v, 3, 1, "f32", 2), { S, H, T, v.s[3] });
        return e.transpose(o, { 0, 2, 1, 3 });  // (S, H, T, D) -> (S, T, H, D)
    }

    // scale, softcap, ggml's mask and the softmax over scores (S, H, T, KV). Bf16 out where the cache is read as bf16
    Val softmax_of(const Tensor & t, std::vector<Val> & s, Val att, int64_t T, bool low) {
        bool  masked = s.size() > 3 && !s[3].n.empty();  // a graph may attend over every position, with no mask
        float scale = as_f32(t.p[0]), max_bias = as_f32(t.p[1]), softcap = as_f32(t.p[2]);
        if (max_bias != 0.0f) {
            fprintf(stderr, "ALiBi is not handled\n");
            exit(1);
        }
        const bool sinks = s.size() > 4 && !s[4].n.empty();
        att              = e.scale(att, scale);  // (S, H, T, KV)
        if (softcap != 0.0f) {
            att = e.scale(e.un("tanh", e.scale(att, 1.0 / softcap)), softcap);
        }
        if (masked) {
            // a model's mask holds 0 or -inf, so it selects. A finite value is a bias, added under the select
            // (test-backend-ops' masks hold [-1, 1] with -inf blocks: , all 873 masked cases failed on the select
            // alone). The select once kept the add out for fusion. Whether the add costs speed is measured
            Val   mask = f32(s[3]);
            Val   m    = e.slice(mask, { 0, 0, 0, 0 }, { mask.s[0], mask.s[1], T, mask.s[3] });
            // ggml repeats a mask over fewer sequences or heads than the scores (index mod its size: test-backend-ops'
            // mask_ne23=[2,2] against 4 x 32, ). A broadcast stretches only a size-1 dim, so those dims tile
            Shape rep  = m.s;
            for (int d = 0; d < 2; d++) {
                rep[d] = m.s[d] == 1 ? 1 : att.s[d];
            }
            m = e.tile(m, rep);
            if (s.size() > 7 && !s[6].n.empty()) {
                // an indexed bias (Qwen4's indexer): mask[s, h, t, c] += bias[s*T + t, h, idx[s*T + t, c]], so the
                // mask is per head. Set_bias_validate fixes the mask at (S, 1, T, KV) and the bias at (S*T, H, bins)
                int64_t S = att.s[0], H = att.s[1], KV = att.s[3], nb = s[6].s[3];
                Shape   g{ S * T, H, KV };
                Val     idx = e.bcast(e.reshape(e.cvt(s[7], "i64"), { S * T, KV }), g, { 0, 2 });
                Val     at  = e.bin(
                    "add",
                    e.scale(e.bin("add", e.scale(e.iota(g, 0, "i64"), (double) H), e.iota(g, 1, "i64")), (double) nb),
                    idx);
                Val b = e.gather_flat(e.reshape(f32(s[6]), { S * T * H * nb }), e.reshape(at, { S * T * H * KV, 1 }));
                b     = e.transpose(e.reshape(b, { S, T, H, KV }), { 0, 2, 1, 3 });
                m     = e.bin("add", e.bcast(m, att.s, { 0, 1, 2, 3 }), b);
            }
            Val         floor = e.splat(-1e30, m.s, "f32"),
                        never = e.splat(-3.0e38, att.s, "f32");  // emitted before the lines using them
            std::string keep  = e.fresh();
            e.body << "    " << keep << " = stablehlo.compare GT, " << m.n << ", " << floor.n << ", FLOAT : ("
                   << e.ty(m) << ", " << e.ty(m) << ") -> " << e.ty(m.s, "i1") << e.loc() << "\n";
            Val k = e.bcast({ keep, m.s, "i1" }, att.s, { 0, 1, 2, 3 });
            att   = e.bin("add", att, e.bcast(m, att.s, { 0, 1, 2, 3 }));
            att   = e.op1("stablehlo.select " + k.n + ", " + att.n + ", " + never.n + " : " + e.ty(att.s, "i1") + ", " +
                              e.ty(att),
                          att.s, "f32");
        }
        Shape row{ att.s[0], att.s[1], att.s[2] };
        Val   top = e.reduce(att, 3, "maximum");
        Val   sk;  // a sink: one logit per head with no value, in the softmax's max and its sum only (ggml's CPU)
        if (sinks) {
            sk  = e.bcast(e.reshape(f32(s[4]), { att.s[1] }), row, { 1 });
            top = e.bin("maximum", top, sk);
        }
        Val ex  = e.un("exponential", e.bin("subtract", att, e.bcast(top, att.s, { 0, 1, 2 })));
        Val sum = e.reduce(ex, 3, "add");
        if (sinks) {
            sum = e.bin("add", sum, e.un("exponential", e.bin("subtract", sk, top)));
        }
        Val p = e.bin("divide", ex, e.bcast(sum, att.s, { 0, 1, 2 }));
        if (masked && !sinks) {  // a row with every key masked is zeros, as ggml's CPU leaves it (its sum is 0)
            Val alive = e.fcmp("GT", top, e.splat(-1e30, row, "f32"));
            p         = e.select(e.bcast(alive, att.s, { 0, 1, 2 }), p, e.splat(0.0, att.s, "f32"));
        }
        return low ? e.cvt(p, "bf16") : p;
    }

    Val op_glu(const Tensor & t, std::vector<Val> & s, bool gelu) {
        Val g = f32(s[0]), u;
        if (s.size() < 2 || s[1].n.empty()) {  // one fused tensor: halves along ne0, op_params[1] swaps them
            int64_t h  = g.s[3] / 2;
            Val     lo = e.slice(g, { 0, 0, 0, 0 }, { g.s[0], g.s[1], g.s[2], h }),
                    hi = e.slice(g, { 0, 0, 0, h },
                                 { g.s[0], g.s[1], g.s[2], 2 * h });  // an odd last element is dropped, as ggml does
            g          = t.p[1] ? hi : lo;
            u          = t.p[1] ? lo : hi;
        } else {
            u = f32(s[1]);
        }
        Val act = gelu ? gelu_tanh(g) : e.bin("multiply", g, e.un("logistic", g));
        return e.bin("multiply", act, u);
    }

    Val gelu_tanh(const Val & x) {  // ggml's gelu is the tanh form
        Val x3    = e.bin("multiply", e.bin("multiply", x, x), x);
        Val inner = e.scale(e.bin("add", x, e.scale(x3, 0.044715)), 0.7978845608028654);
        Val t     = e.bin("add", e.splat(1.0, x.s, "f32"), e.un("tanh", inner));
        return e.bin("multiply", e.scale(x, 0.5), t);
    }

    void set_rows(const Tensor & t, std::vector<Val> & s) {
        // t is a view of the destination. Destination row idx[j] takes source row j
        Val rows = s[0], idx = s[1];
        if (t.ne[2] != 1 || t.ne[3] != 1) {
            fprintf(stderr, "SET_ROWS into a 3-D or 4-D view is not handled yet\n");
            exit(1);
        }
        int64_t es = elem_size(t.type), n = numel(idx.s), ne0 = t.ne[0];
        if (!ts[base(t)].node) {
            written.insert(base(t));
        }
        Val & buf = mem.at(base(t));
        if (buf.s.size() > 1) {
            buf = e.reshape(buf, { numel(buf.s) });  // a shaped argument is written through its flat bytes
        }
        int64_t rs = t.nb[1] / es, at = t.view_offs / es, N = buf.s[0];
        if (t.nb[0] == es && t.nb[1] % es == 0 && t.view_offs % es == 0 && rs >= ne0 && N % rs == 0 &&
            at % rs + ne0 <= rs) {
            // contiguous rows at a fixed stride: one (row, column) index per written row (a TPU scatter's cost is per index)
            Shape         n1{ n, 1 };
            Val           row  = e.bin("add", e.cvt(e.reshape(idx, n1), "i64"), e.splat((double) (at / rs), n1, "i64"));
            // a whole row takes a row index only: with a (row, column) index the TPU writes the rows one at a time in a loop
            Val           ij   = ne0 == rs ? row : e.concat({ row, e.splat((double) (at % rs), n1, "i64") }, 1);
            const Shape & held = arg_dims(ts[base(t)]);
            if (ne0 == rs && held.size() == 3 &&
                held[1] * held[2] == rs) {  // whole rows into a cache held [cells, heads, head dim]
                // one index a row, ~70 ns each. A write by runs needs a stablehlo.if that returns the whole cache,
                // 5x slower at 256 streams, since which cells a call writes is known only on the device.
                // With the runs read on the host (write_run, an experiment): one index a run of L cells, its window
                if (write_run > 1 && n % write_run == 0) {
                    const int64_t R     = n / write_run;
                    Val           start = e.slice(e.reshape(row, { R, write_run }), { 0, 0 }, { R, 1 });
                    buf = e.reshape(e.scatter_runs(e.reshape(buf, held), start,
                                                   e.reshape(e.cvt(rows, buf.dt), { R, write_run, held[1], held[2] })),
                                    { N });
                    return;
                }
                buf = e.reshape(
                    e.scatter_rows(e.reshape(buf, held), ij, e.reshape(e.cvt(rows, buf.dt), { n, held[1], held[2] })),
                    { N });
                return;
            }
            buf = e.reshape(
                e.scatter_rows(e.reshape(buf, { N / rs, rs }), ij, e.reshape(e.cvt(rows, buf.dt), { n, ne0 })), { N });
            return;
        }
        Shape s2{ n, ne0 };
        Val   target = e.scale(e.bcast(e.cvt(e.reshape(idx, { n }), "i64"), s2, { 0 }), (double) (t.nb[1] / es));
        target       = e.bin("add", target, e.scale(e.iota(s2, 1, "i64"), (double) (t.nb[0] / es)));
        target       = e.bin("add", target, e.splat((double) (t.view_offs / es), s2, "i64"));
        buf = e.scatter_flat(buf, e.reshape(target, { n * ne0, 1 }), e.reshape(e.cvt(rows, buf.dt), { n * ne0 }));
    }

    // the module's arguments go to args (tensor ids, in order). Its results are outs' values, then the
    // flat buffer of each source tensor the graph wrote, whose ids go to results after outs
    std::string run(const std::vector<int> & outs, std::vector<int> & args, std::vector<int> & results) {
        std::vector<int> roots = outs;
        if (live_cache) {  // a write into a source buffer (the cache) outlives the graph, read here or not
            for (auto & t : ts) {
                if (t.node && !VIEW_OPS.count(t.op) && t.view_src >= 0 && !ts[t.view_src].node) {
                    roots.push_back(t.id);
                }
            }
        }
        if (roots.empty()) {
            throw std::runtime_error("a graph with no outputs and no writes");
        }
        int           out = *std::max_element(roots.begin(), roots.end());  // nothing past the last root is computed
        std::set<int> lv  = live(roots);
        find_row_tables();
        kv_head.clear();
        argmax_rows.clear();
        for (auto & t : ts) {
            if (t.node && t.op == "FLASH_ATTN_EXT") {
                for (int k : { 1, 2 }) {
                    if (t.src[k] < 0) {
                        continue;
                    }
                    const Tensor &v = ts[t.src[k]], &b = ts[base(v)];
                    if (!b.node && b.qtype.empty() && v.ne[0] > 1 && b.ne[0] % v.ne[0] == 0) {
                        kv_heads_by_name()[b.name] = v.ne[0];  // ne[2] is streams
                    }
                }
            }
        }
        // by name, for every graph of the process: a graph whose attention doesn't read a cache declares it the same shape,
        // or its device copy goes through the host each call
        for (auto & t : ts) {
            if (!t.node && t.view_src < 0 && kv_heads_by_name().count(t.name) &&
                t.ne[0] % kv_heads_by_name().at(t.name) == 0) {
                kv_head[t.id] = kv_heads_by_name().at(t.name);
            }
        }
        std::vector<Val> arg_vals;
        for (auto & t : ts) {
            if (t.node || t.view_src >= 0 || !lv.count(t.id)) {
                continue;
            }
            int64_t n = t.data_len ? t.data_len / elem_size(t.type) : numel(shape_of(t));
            if (!live_cache && t.name.rfind("cache_", 0) == 0) {
                mem[t.id] = e.splat(0.0, { n }, t.type);
                continue;
            }
            std::string dt   = t.weight && t.type == "f16" && !wdtype.empty() ? wdtype : t.type;
            Shape       dims = arg_dims(t);
            Val         a{ "%arg" + std::to_string(args.size()), dims.size() > 1 ? dims : Shape{ n }, dt };
            if (!t.qtype.empty()) {
                a         = { a.n, arg_dims(t), t.row_width ? "ui32" : "ui8" };
                raw[t.id] = a;
            }
            arg_vals.push_back(a);
            args.push_back(t.id);
            if (t.qtype.empty()) {
                mem[t.id] = a;  // a K-quant is decoded at the first node that reads it (decode_at)
            }
        }
        for (auto & t : ts) {
            n_dyn = std::max(n_dyn, t.dyn + 1);
        }
        if (n_dyn) {  // after the tensors: the caller passes lift_offsets' values with each call
            offsets = { "%arg" + std::to_string(arg_vals.size()), { n_dyn }, "i64" };
            arg_vals.push_back(offsets);
        }
        for (auto & t : ts) {
            if (!t.node || VIEW_OPS.count(t.op) || !lv.count(t.id)) {
                continue;
            }
            if (!numel(shape_of(
                    t))) {  // an empty selection (Gemma 4's shared-KV layers in a ubatch with no outputs): no work
                Val v = e.splat(0.0, shape_of(t), t.type);
                if (t.view_src >= 0) {
                    write(t, v);
                } else {
                    mem[t.id] = e.reshape(v, { 0 });
                }
                if (t.id == out) {
                    break;
                }
                continue;
            }
            e.scope = t.name + "|" + t.op;
            std::vector<Val> s;
            for (int i : t.src) {
                s.push_back(i >= 0 && mem.count(base(ts[i])) ? read(ts[i]) : Val{});
            }
            decode_at(t, s);
            while (!s.empty() && s.back().n.empty()) {
                s.pop_back();
            }
            if (t.op == "SET_ROWS") {
                set_rows(t, s);
                if (t.id == out) {
                    break;
                }
                continue;
            }
            Val v;
            if (t.op == "GET_ROWS") {
                v = op_get_rows(t, s);
            } else if (t.op == "DUP" || t.op == "CPY" || t.op == "CONT") {
                v = op_cpy(t, s);
            } else if (t.op == "RMS_NORM") {
                v = op_rms_norm(t, s);
            } else if (t.op == "MUL") {
                v = op_binary("multiply", s);
            } else if (t.op == "ADD") {
                v = op_binary("add", s);
            } else if (t.op == "MUL_MAT") {
                v = op_mul_mat(t, s);
            } else if (t.op == "ROPE") {
                v = op_rope(t, s);
            } else if (t.op == "FLASH_ATTN_EXT") {
                v = op_flash_attn_ext(t, s);
            } else if (t.op == "SWIGLU") {
                v = op_glu(t, s, false);
            } else if (t.op == "GEGLU") {
                v = op_glu(t, s, true);
            } else if (t.op == "GELU") {
                v = gelu_tanh(f32(s[0]));
            } else if (t.op == "TANH") {
                v = e.un("tanh", f32(s[0]));
            } else if (t.op == "ABS" || t.op == "SGN" || t.op == "SQRT") {  // SGN: 0 at 0, as ggml's
                v = e.un(t.op == "ABS" ? "abs" : t.op == "SGN" ? "sign" : "sqrt", f32(s[0]));
            } else if (t.op == "SCALE") {                                   // x * s + b
                Val x = f32(s[0]);
                v     = e.bin("add", e.scale(x, as_f32(t.p[0])), e.splat(as_f32(t.p[1]), x.s, "f32"));
            } else if (t.op == "FILL") {
                v = op_fill(t);
            } else if (t.op == "SIGMOID") {
                v = e.un("logistic", f32(s[0]));
            } else if (t.op == "SILU") {  // x * sigmoid(x)
                Val x = f32(s[0]);
                v     = e.bin("multiply", x, e.un("logistic", x));
            } else if (t.op == "SOFTPLUS") {  // ggml's CPU: x above 20, else log1p(exp(x))
                Val         x = f32(s[0]), lim = e.splat(20.0, x.s, "f32");
                Val         sp = e.un("log_plus_one", e.un("exponential", x));
                std::string gt = e.fresh();
                e.body << "    " << gt << " = stablehlo.compare GT, " << x.n << ", " << lim.n << ", FLOAT : ("
                       << e.ty(x) << ", " << e.ty(lim) << ") -> " << e.ty(x.s, "i1") << e.loc() << "\n";
                v = e.op1(
                    "stablehlo.select " + gt + ", " + x.n + ", " + sp.n + " : " + e.ty(x.s, "i1") + ", " + e.ty(x), x.s,
                    "f32");
            } else if (t.op == "LOG") {
                v = e.un("log", f32(s[0]));
            } else if (t.op == "L2_NORM") {
                v = op_l2_norm(t, s);
            } else if (t.op == "REPEAT") {  // ggml's repeat tiles the whole tensor along each dim
                v = e.tile(f32(s[0]), shape_of(t));
            } else if (t.op == "DIV") {
                v = op_binary("divide", s);
            } else if (t.op == "SUM_ROWS") {
                Val x = f32(s[0]);
                v     = e.reshape(e.reduce(x, 3, "add"), { x.s[0], x.s[1], x.s[2], 1 });
            } else if (t.op == "CLAMP") {
                Val x = f32(s[0]);
                v     = e.bin("minimum", e.bin("maximum", x, e.splat(as_f32(t.p[0]), x.s, "f32")),
                              e.splat(as_f32(t.p[1]), x.s, "f32"));
            } else if (t.op == "ARGSORT") {
                v = e.argsort(f32(s[0]), t.p[0] == 1);  // ggml's sort order: 0 ascending, 1 descending
            } else if (t.op == "ARGMAX") {
                v = op_argmax(t, s);
            }
            // the ops llama.cpp's backend samplers build (top_k, top_p, temp, dist, greedy): with every stream sampled
            // here, only token ids come back, not the logits
            else if (t.op == "SUB") {
                v = op_binary("subtract", s);
            } else if (t.op == "STEP") {  // 1 where x > 0, else 0
                Val         x = f32(s[0]), z = e.splat(0.0, x.s, "f32"), one = e.splat(1.0, x.s, "f32");
                std::string gt = e.fresh();
                e.body << "    " << gt << " = stablehlo.compare GT, " << x.n << ", " << z.n << ", FLOAT : (" << e.ty(x)
                       << ", " << e.ty(z) << ") -> " << e.ty(x.s, "i1") << e.loc() << "\n";
                v = e.op1(
                    "stablehlo.select " + gt + ", " + one.n + ", " + z.n + " : " + e.ty(x.s, "i1") + ", " + e.ty(x),
                    x.s, "f32");
            } else if (t.op == "SUM") {
                Val x = f32(s[0]);
                v     = e.reshape(e.reduce(e.reshape(x, { numel(x.s) }), 0, "add"), shape_of(t));
            } else if (t.op == "SOFT_MAX") {
                v = op_soft_max(t, s);
            } else if (t.op == "CUMSUM") {
                v = op_cumsum(f32(s[0]));
            } else if (t.op ==
                       "TOP_K") {  // the k largest along the last dim, largest first (ggml leaves the order open)
                Val     x    = f32(s[0]);
                int64_t last = (int64_t) x.s.size() - 1, k = shape_of(t)[last];
                Shape   lim = x.s;
                lim[last]   = k;
                v = k == 1 ? e.reshape(e.argmax(x), lim) : e.slice(e.argsort(x, true), Shape(x.s.size(), 0), lim);
            } else if (t.op == "MUL_MAT_ID") {
                v = op_mul_mat_id(t, s);
            } else if (t.op == "CONCAT") {
                v = op_concat(t, s);
            } else if (t.op == "PAD") {
                v = op_pad(t, s);
            } else if (t.op == "SSM_CONV") {
                v = op_ssm_conv(t, s);
            } else if (t.op == "CONV_2D_DW") {
                v = op_conv_2d_dw(t, s);
            } else if (t.op == "GATED_DELTA_NET") {
                v = op_gated_delta_net(t, s);
            } else if (t.op == "DSV4_HC_PRE") {
                v = op_hc_pre(t, s);
            } else if (t.op == "DSV4_HC_POST") {
                v = op_hc_post(t, s);
            } else if (t.op == "DSV4_HC_COMB") {
                v = op_hc_comb(t, s);
            } else if (t.op == "TOP_K_MASK") {
                v = op_top_k_mask(t, s);
            } else if (t.op == "LIGHTNING_INDEXER") {
                v = op_lightning_indexer(t, s);
            } else {
                fprintf(stderr, "op %s (node %d %s) is not handled yet\n", t.op.c_str(), t.id, t.name.c_str());
                exit(1);
            }
            if (v.s != shape_of(t)) {
                fprintf(stderr, "node %d %s %s: got %s, ggml says %s\n", t.id, t.name.c_str(), t.op.c_str(),
                        Emitter::ty(v).c_str(), Emitter::ty(shape_of(t), v.dt).c_str());
                exit(1);
            }
            v = e.cvt(v, t.type);
            if (t.view_src >= 0) {
                write(t, v);
            } else {
                mem[t.id] = e.reshape(v, { numel(v.s) });
            }
            if (t.id == out) {
                break;
            }
        }
        e.scope = "results";
        std::vector<Val> res;
        for (int o : outs) {  // shaped as the same tensor is as an argument: a result may be the next module's argument
            res.push_back(e.reshape(read(ts[o]), arg_dims(ts[o])));
            results.push_back(o);
        }
        if (live_cache) {
            for (int b : written) {
                res.push_back(e.reshape(mem.at(b), arg_dims(ts[b])));
                results.push_back(b);
            }
        }
        for (auto & r : res) {
            result_dims.push_back(r.s);
        }
        std::string names, tys;
        for (size_t i = 0; i < res.size(); i++) {
            names += (i ? ", " : "") + res[i].n;
            tys += (i ? ", " : "") + Emitter::ty(res[i]);
        }
        // GGML_XLA_DONATE: a written buffer (the cache) aliases its result,
        // so XLA updates it in place instead of writing a whole new copy each call
        static const bool donate = !getenv("GGML_XLA_DONATE") || atoi(getenv("GGML_XLA_DONATE"));
        // GGML_XLA_TP=N: split over N chips by query heads: q, gate and up
        // by output rows, o and down by input columns, a cache (cells, KV heads, D) by heads and its aliased result
        // with it. Anything else whole on every chip, left to XLA's propagation. Raw and i8s weights split q, gate and
        // up by rows too, experts by experts. Packed (kernel) weights stay whole.
        const int         tp     = chips();
        auto              split  = [&](int id) -> std::string {
            // a whole argument says so: one left open let Shardy split attn_v by the cache's heads, and the
            // executable then wanted half of the whole copy passed in
            const int   a = split_axis(id);
            std::string s = "[";
            for (size_t d = 0; d < arg_dims(ts[id]).size(); d++) {
                s += std::string(d ? ", " : "") + ((int) d == a ? "{\"x\"}" : "{}");
            }
            return s + "]";
        };
        std::vector<std::string> res_split(res.size()), res_layout(res.size());
        result_axes.assign(res.size(), -1);
        std::ostringstream sig;
        for (size_t i = 0; i < arg_vals.size(); i++) {
            sig << (i ? ", " : "") << arg_vals[i].n << ": " << Emitter::ty(arg_vals[i]);
            std::vector<std::string> attrs;
            const std::string        sp = tp > 1 && i < args.size() ? split(args[i]) : "";
            if (!sp.empty()) {
                attrs.push_back("sdy.sharding = #sdy.sharding<@mesh, " + sp + ">");
            }
            const bool hm = i < args.size() && split_axis(args[i]) == head_major_axis;
            if (hm) {
                attrs.push_back(std::string("mhlo.layout_mode = \"") + head_major_layout + "\"");
            }
            for (size_t k = outs.size(); hm && k < results.size(); k++) {
                if (results[k] == args[i]) {  // the written cache comes back in the layout it went in
                    res_layout[k]  = head_major_layout;
                    result_axes[k] = head_major_axis;
                }
            }
            for (size_t k = outs.size(); donate && i < args.size() && k < results.size(); k++) {
                if (results[k] == args[i] && Emitter::ty(res[k]) == Emitter::ty(arg_vals[i])) {
                    attrs.push_back("tf.aliasing_output = " + std::to_string(k) + " : i32");
                    if (!sp.empty()) {
                        res_split[k] = sp,
                        result_axes[k] =
                            split_axis(args[i]);  // or the update in place becomes a copy of the whole shard
                    }
                }
            }
            for (size_t a = 0; a < attrs.size(); a++) {
                sig << (a ? ", " : " {") << attrs[a] << (a + 1 == attrs.size() ? "}" : "");
            }
        }
        // a graph output a row-split weight's matmul made (the LM head's logits) stays split along its last axis: the
        // host reads each chip's part (pjrt_rt to_host), and nothing gathers 155.6 MB onto every chip
        for (size_t i = 0; tp > 1 && i < outs.size(); i++) {
            const int a = (int) res[i].s.size() - 1;
            if (res_split[i].empty() && a >= 0 && res[i].s[a] % tp == 0 &&
                from_row_split(ts[results[i]], res[i].s[a])) {
                res_split[i] = "[";
                for (int d = 0; d <= a; d++) {
                    res_split[i] += std::string(d ? ", " : "") + (d == a ? "{\"x\"}" : "{}");
                }
                res_split[i] += "]";
                result_axes[i] = a;
                // row-major on each chip: left to the compiler, each part came out transposed and the host
                // re-laid 155.6 MB out itself, one chip after another
                res_layout[i]  = "{";
                for (int d = a; d >= 0; d--) {
                    res_layout[i] += std::to_string(d) + (d ? "," : "}");
                }
            }
        }
        // any other result whole on every chip: left to propagation, the logits came out split by vocabulary
        // and chip 0's buffer held an eighth of them
        for (size_t i = 0; tp > 1 && i < res.size(); i++) {
            if (res_split[i].empty()) {
                res_split[i] = "[";
                for (size_t d = 0; d < res[i].s.size(); d++) {
                    res_split[i] += d ? ", {}" : "{}";
                }
                res_split[i] += "]";
            }
        }
        std::string res_tys;
        for (size_t i = 0; i < res.size(); i++) {  // one attribute dictionary a result
            std::vector<std::string> attrs;
            if (!res_split[i].empty()) {
                attrs.push_back("sdy.sharding = #sdy.sharding<@mesh, " + res_split[i] + ">");
            }
            if (!res_layout[i].empty()) {
                attrs.push_back("mhlo.layout_mode = \"" + res_layout[i] + "\"");
            }
            res_tys += (i ? ", " : "") + Emitter::ty(res[i]);
            for (size_t a = 0; a < attrs.size(); a++) {
                res_tys += (a ? ", " : " {") + attrs[a] + (a + 1 == attrs.size() ? "}" : "");
            }
        }
        std::ostringstream m;
        m << "module @ggml attributes {mhlo.num_partitions = " << std::max(tp, 1)
          << " : i32, mhlo.num_replicas = 1 : i32} {\n";
        if (tp > 1) {
            m << "  sdy.mesh @mesh = <[\"x\"=" << tp << "]>\n";
        }
        m << "  func.func public @main(" << sig.str() << ") -> "
          << (res.size() > 1 || tp > 1 || (res.size() == 1 && !res_layout[0].empty()) ? "(" + res_tys + ")" : res_tys)
          << " {\n";
        m << e.body.str();
        m << "    return " << names << " : " << tys << "\n  }\n";
        for (auto & [name, body] : kernels) {
            m << body;
        }
        m << "}\n";
        return m.str();
    }

    // GGML_XLA_KVU_STRIDE: how -kvu attention reads kv_rows. 2, the default: strided where the host finds the
    // decode order, the gather elsewhere (/1.39x the row copy's step at 256 streams, 1.51x at 64, equal text.
    // the switch mid-run, equal text). 0: the row copy, the default before. 1: a strided row read. 3: experiment
    static int kvu_stride() {
        static const int s = getenv("GGML_XLA_KVU_STRIDE") ? atoi(getenv("GGML_XLA_KVU_STRIDE")) : 2;
        return s;
    }

    // GGML_XLA_KV_HEADMAJOR=1 (one chip): a cache (cells, KV heads, D) is held on the device with heads major, the
    // layout attention's dots read, so the step stops relaying the whole cache out and back (112 copies of
    // bf16[4224,8,8,128] between {3,2,1,0} and {3,1,2,0}, 18.5 of a 55.3 ms step at 256 streams). Its split axis
    // carries it to the upload and the device copy: head_major_axis, never a real axis
    static constexpr int          head_major_axis   = -2;
    static constexpr const char * head_major_layout = "{2,0,1}";

    // GGML_XLA_TP=N: the chips a module is split over (1: one chip, no shardings)
    static int chips() {
        static const int n = getenv("GGML_XLA_TP") ? std::max(1, atoi(getenv("GGML_XLA_TP"))) : 1;
        return n;
    }

    // the axis of an argument's module shape that GGML_XLA_TP splits, -1 for whole on every chip: q, gate and up by
    // output rows, o and down by input columns, a cache (cells, KV heads, D) by heads. Packed weights stay whole.
    int split_axis(int id) const {
        const int tp = chips();
        if (tp < 2) {  // one chip: whole, and a cache head-major under GGML_XLA_KV_HEADMAJOR
            static const bool hm = getenv("GGML_XLA_KV_HEADMAJOR") && atoi(getenv("GGML_XLA_KV_HEADMAJOR"));
            return hm && kv_head.count(id) && arg_dims(ts[id]).size() == 3 ? head_major_axis : -1;
        }
        const Tensor & t     = ts[id];
        const Shape    d     = arg_dims(t);
        auto           named = [&](std::initializer_list<const char *> l) {
            for (const char * p : l) {
                if (t.name.find(p) != std::string::npos) {
                    return true;
                }
            }
            return false;
        };
        if (d.size() == 3 && kv_head.count(id)) {
            return d[1] % tp == 0 ? 1 : -1;
        }
        // experts (ffn_*_exps, E in ne[2]) outermost in every form (raw or i8s bytes, decoded [E, N, K]): each chip holds
        // E/tp whole experts, the routed gather and the all-experts contraction partitioned by XLA
        if (t.weight && t.view_src < 0 && t.ne[3] == 1 && t.ne[2] > 1 && t.ne[2] % tp == 0 && named({ "_exps." }) &&
            (d.size() == 1 || (d.size() == 2 && d[0] == t.ne[2]) || (d.size() == 3 && d[0] == t.ne[2]))) {
            return 0;
        }
        // raw blocks and i8s are flat bytes in output-row order: q, gate and up cut into whole rows a chip, the decode
        // in the graph split with them
        if (t.weight && d.size() == 1 && !t.qtype.empty() && t.view_src < 0 && t.ne[2] == 1 && t.ne[3] == 1) {
            return named({ "attn_q.", "ffn_gate.", "ffn_up." }) && t.ne[1] % tp == 0 ? 0 : -1;
        }
        // 2D packed Mosaic weights [R_tot, N]: q/gate/up split by N (axis 1), o/down split by K-tiles (axis 0)
        if (t.weight && d.size() == 2 && packed_rows(t.qtype, t.ne[0]) > 0 && t.view_src < 0 && t.ne[2] == 1 &&
            t.ne[3] == 1) {
            if (named({ "attn_q.", "ffn_gate.", "ffn_up." }) && t.ne[1] % (128 * tp) == 0) {
                return 1;
            }
            if (named({ "attn_output.", "ffn_down." }) && t.ne[0] % (128 * tp) == 0 && d[0] % tp == 0) {
                return 0;
            }
            return -1;
        }
        if (!t.weight || d.size() != 2 || d[0] != t.ne[1] || d[1] != t.ne[0]) {
            return -1;
        }
        if (named({ "attn_q.", "ffn_gate.", "ffn_up." })) {
            return d[0] % tp == 0 ? 0 : -1;
        }
        if (named({ "attn_output.", "ffn_down." })) {
            return d[1] % tp == 0 ? 1 : -1;
        }
        // the vocabulary's rows: lm_head's logits come out split by token id, the embedding's lookup reads one chip's rows
        if (t.name.rfind("token_embd.", 0) == 0 || t.name.rfind("output.", 0) == 0) {
            return d[0] % tp == 0 ? 0 : -1;
        }
        return -1;
    }

    // whether t's values are a MUL_MAT's against a weight split_axis splits by output rows, through copies and views
    // that keep a row of `width` whole: its last axis is then split over the chips as the weight's rows are
    bool from_row_split(const Tensor & t, int64_t width) const {
        const Tensor * x = &t;
        while (x->op == "CPY" || x->op == "CONT" || x->op == "RESHAPE" || x->op == "VIEW" || x->op == "PAD") {
            if (x->src[0] < 0 || x->ne[0] != width) {
                return false;
            }
            x = &ts[x->src[0]];
        }
        return x->op == "MUL_MAT" && x->ne[0] == width && x->src[0] >= 0 && split_axis(x->src[0]) == 0;
    }

    // elements of an argument as the module takes it: bytes for a K-quant's raw blocks
    // a dense tensor (a weight, a cache, an input) goes in and comes back with its own shape (leading 1s dropped), so
    // the device keeps it tiled for the ops that read it. A flat one is re-tiled on every call. A K-quant or a view is flat
    Shape arg_dims(const Tensor & t) const {
        if (row_tables.count(t.id)) {
            return { t.ne[1], t.row_width / 4 };  // 32-bit words (find_row_tables)
        }
        if (int64_t rows = packed_rows(t.qtype, t.ne[0])) {
            if (t.ne[2] > 1 && t.ne[3] == 1) {
                return { t.ne[2], rows, t.ne[1] };  // 3D MoE Mosaic slab [E, R_total, N]
            }
            return { rows, t.ne[1] };
        }
        if (!t.qtype.empty() && t.view_src < 0 && t.ne[2] > 1 && t.ne[3] == 1 && t.qbytes % t.ne[2] == 0) {
            return { t.ne[2],
                     t.qbytes / t.ne[2] };  // MoE experts native 2D [E, per]: avoids 1D->2D TPU relayout while loop
        }
        int64_t es    = elem_size(t.type);
        bool    dense = t.qtype.empty() && t.view_src < 0 && t.nb[0] == es;
        for (int d = 1; d < 4 && dense; d++) {
            dense = t.nb[d] == t.nb[d - 1] * t.ne[d - 1];
        }
        if (!dense || arg_count(t) != numel(shape_of(t))) {
            return { arg_count(t) };
        }
        Shape s = shape_of(t);
        if (kv_head.count(t.id)) {
            return { numel(s) / t.ne[0], t.ne[0] / kv_head.at(t.id),
                     kv_head.at(t.id) };  // every stream's cells in one axis
        }
        while (s.size() > 1 && s[0] == 1) {
            s.erase(s.begin());
        }
        return s;
    }

    int64_t soa_shards(const Tensor & t) const {
        int bsz = 0;
        if (!soa_on() || t.qtype.empty() || t.row_width || row_tables.count(t.id) || soa_fields(t.qtype, bsz).empty()) {
            return 0;
        }
        int64_t sh = split_axis(t.id) == 0 ? chips() : 1;
        if (t.ne[2] == 1 && t.ne[3] == 1 && t.ne[0] * t.ne[1] > 2 * chunk_values * sh && sh > 1) {
            return 0;
        }
        int64_t B = t.qbytes / bsz;
        if (t.ne[2] > 1 && t.ne[3] == 1) {
            return B % t.ne[2] == 0 ? t.ne[2] : 0;
        }
        return B % sh == 0 ? sh : 0;
    }

    int64_t arg_count(const Tensor & t) const {
        if (t.row_width) {
            return t.ne[1] * t.row_width;
        }
        if (!t.qtype.empty()) {
            return t.qbytes;
        }
        return t.data_len ? t.data_len / elem_size(t.type) : numel(shape_of(t));
    }

    std::string arg_type(const Tensor & t) const {
        if (!t.qtype.empty()) {
            return t.qtype;
        }
        return t.weight && t.type == "f16" && !wdtype.empty() ? wdtype : t.type;
    }
};
