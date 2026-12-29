// pjrt_rt.h: the few PJRT C API calls a StableHLO runner needs (load a plugin such as libtpu.so, compile,
// move buffers, execute), shared by pjrt_run.cc and the ggml-xla backend. Builds against pjrt_c_api.h from
// openxla/xla at the commit make_cxx_proof.py pins. A PJRT error throws std::runtime_error.
#pragma once
#include "pjrt_c_api.h"

#include <dlfcn.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

// xla CompileOptionsProto for one device, serialized once with JAX (make_cxx_proof.py carries the same bytes)
static const char PJRT_COMPILE_OPTIONS_HEX[] =
    "1afe0808ffffffffffffffffff011ada08f80103980201e00301ea030e2e2f637564615f73646b5f6c6962b00401b80401c804008806009806"
    "00"
    "a00600b00601c80601d00600a00700c00701c80701d00701d80704f00701880801980800a008ffffffffffffffffff01c80800d00800e00800"
    "f008"
    "ffffffffffffffffff01800900a80900e8098780800f980affffffffffffffffff01a00a01b00a01d00a01a80b00b00b00c80b01d80b00e00b"
    "01e8"
    "0b01f00b01d80c00e80c01800d05880d01920d00a00d8780800fa80d8780800fc00d01d80d00800e008d0ecdcc8c3fa00e80808004e00e00e8"
    "0eff"
    "ffffffffffffff7f800f00b00f00b80f01c00f00d00f01d80f0fe00f01e80f01f00f00f80f008010008810009210080d050208030709019810"
    "01a0"
    "105faa1000b01000c810a08d06d81000e81000801101881100901100a81100c01101d81164e01100e81100f81100801200901200981200a812"
    "10b0"
    "1203c01200e81200801301881300a0138002b21300b81310c01300d81300e81300f01305981420a01401b8140ac0141ec81400d81440ea1400"
    "f814"
    "008015018815009815ffffffffffffffffff01a01500a81501b01501b81500c01500c81500d81500e01500e81500f01500f81500881600a016"
    "01aa"
    "16130a0d6368756e6b5f707265705f757312022d31aa16160a106368756e6b5f73697a655f627974657312022d31aa16130a0d677075735f70"
    "6572"
    "5f6e6f646512022d31aa16170a116e63636c5f6f705f6c61756e63685f757312022d31aa16140a0e6e69635f73706565645f6762707312022d"
    "31aa"
    "160c0a067274745f757312022d31b81601d01601d81600e81600f01600801700901700a01700b01700b81701ca1700d0178780800fd81700e0"
    "1700"
    "e81701f01700fa1700801800b01801b81814c01828c81800d81800e81800881900981900a01902b01900c01900c81901d01901d81900e01900"
    "f019"
    "00f81901881a28901a14981a00a81a00b21a03040503c81a01d01a00e01a00e81a00f81a00801b00a01b01a81b01b01b880eb81b00c01b00c8"
    "1b00"
    "e01b00801c00881c808080029a1c03696e66a01c01a81c00b01c00b81c00c81c00d81c20e01c01e81c8010f01c01f81c00881d02901d01a81d"
    "00b0"
    "1d00b81d00c01d00c81d01d81d01e01d01f01d00f81d01901e01981e02a01e00a81e01b01e00b81e00c01e00c81e01d01e00e01e00e81e01f0"
    "1e01"
    "f81e018a1f0108901f00a81f01b01f00c01f01c81f01d01f00f01f00802000882000902080808020982001a2200101a82000b02000b82002c0"
    "2000"
    "c82000d020ffffffffffffffffff01d82000e02000e82000f02000f8200180218050882101902100982100a02100a82100b02101b82101c221"
    "00d0"
    "2101d82100ea210108f021ffffffffffffffff7ffa2100822200882200902201982200a82200b02200b82200c02200ca2203696e66d22200d8"
    "2200"
    "e02201e82200f82200822300882300902301a02300b02300b82300c02301cd23ae47613ed02301d82303e02300ea2310010204060708090a0b"
    "0d0e"
    "1011121314f523cdcccc3d20012801300162010092010100980101b80101c8011d28ffffffffffffffffff01";

struct Pjrt {
    const PJRT_Api *           api    = nullptr;
    PJRT_Client *              client = nullptr;
    PJRT_Device *              device = nullptr;
    std::string                opts;
    // open(plugin, N > 1): a module runs on N chips (GGML_XLA_TP). A caller's PJRT_Buffer * is chip 0's. Split_of
    // holds the same array's buffers on chips 1..N-1 and its split axis (-1: a whole copy on every chip)
    std::vector<PJRT_Device *> devices;

    struct shards {
        int                        axis = -1;
        std::vector<PJRT_Buffer *> rest;
    };

    mutable std::map<PJRT_Buffer *, shards> split_of;

    // GGML_XLA_TOPOLOGY=<name> (v5e:2x2): compile only, with no chip and no client. A module compiles for that topology
    // (offchip_compile's PJRT_Compile) and goes to GGML_XLA_CACHE as usual, with its memory report on a failure. A
    // buffer is a stand-in holding its dims, and an execute hands back stand-ins read as zeros. The run walks the
    // programs a chip would compile, since the calls' shapes, not their values, pick them
    PJRT_TopologyDescription * topo = nullptr;

    struct stand_in {
        std::vector<int64_t> dims;
        PJRT_Buffer_Type     type;
    };

    // what a compiled program leaves behind once its executable is freed: its bytes and its results' shapes
    struct offline_program {
        std::string                       bytes;
        std::vector<std::vector<int64_t>> dims;
        std::vector<PJRT_Buffer_Type>     types;
    };

    mutable std::map<PJRT_Buffer *, stand_in>                  stand_ins;
    mutable std::map<PJRT_LoadedExecutable *, offline_program> offline;
    mutable size_t                                             stand_in_bytes = 0;  // every chip's, summed

    static size_t stand_in_size(const stand_in & s) {
        size_t k = elem_bytes(s.type);
        for (int64_t d : s.dims) {
            k *= (size_t) d;
        }
        return k;
    }

    struct StandInHandle {
        uint8_t tag = 0;
    };

    PJRT_Buffer * stand(std::vector<int64_t> dims, PJRT_Buffer_Type type) const {
        auto * b     = reinterpret_cast<PJRT_Buffer *>(new StandInHandle);
        stand_ins[b] = { std::move(dims), type };
        stand_in_bytes += stand_in_size(stand_ins[b]);
        return b;
    }

    void check(PJRT_Error * err, const char * what) const {
        if (!err) {
            return;
        }
        PJRT_Error_Message_Args m{ PJRT_Error_Message_Args_STRUCT_SIZE };
        m.error = err;
        api->PJRT_Error_Message(&m);
        std::string msg = std::string("PJRT error in ") + what + ": " + std::string(m.message, m.message_size);
        PJRT_Error_Destroy_Args d{ PJRT_Error_Destroy_Args_STRUCT_SIZE };
        d.error = err;
        api->PJRT_Error_Destroy(&d);
        throw std::runtime_error(msg);
    }

    void await(PJRT_Event * ev, const char * what) const {
        if (!ev) {
            return;
        }
        PJRT_Event_Await_Args a{ PJRT_Event_Await_Args_STRUCT_SIZE };
        a.event = ev;
        check(api->PJRT_Event_Await(&a), what);
        PJRT_Event_Destroy_Args d{ PJRT_Event_Destroy_Args_STRUCT_SIZE };
        d.event = ev;
        check(api->PJRT_Event_Destroy(&d), "event destroy");
    }

    // load the plugin and make a client on its first device (its first n_chips devices)
    void open(const char * plugin, int n_chips = 1) {
        void * lib = dlopen(plugin, RTLD_NOW | RTLD_LOCAL);
        if (!lib) {
            throw std::runtime_error(std::string("dlopen: ") + dlerror());
        }
        auto get_api = (const PJRT_Api * (*)()) dlsym(lib, "GetPjrtApi");
        if (!get_api) {
            throw std::runtime_error(std::string("no GetPjrtApi in ") + plugin);
        }
        api = get_api();
        if (api->PJRT_Plugin_Initialize) {
            PJRT_Plugin_Initialize_Args init{ PJRT_Plugin_Initialize_Args_STRUCT_SIZE };
            check(api->PJRT_Plugin_Initialize(&init), "plugin initialize");
        }
        if (const char * name = getenv("GGML_XLA_TOPOLOGY")) {
            PJRT_TopologyDescription_Create_Args tc{ PJRT_TopologyDescription_Create_Args_STRUCT_SIZE };
            tc.topology_name      = name;
            tc.topology_name_size = strlen(name);
            check(api->PJRT_TopologyDescription_Create(&tc), "topology create");
            topo = tc.topology;
            devices.assign(n_chips, nullptr);
        } else {
            PJRT_Client_Create_Args cc{ PJRT_Client_Create_Args_STRUCT_SIZE };
            check(api->PJRT_Client_Create(&cc), "client create");
            client = cc.client;
            PJRT_Client_AddressableDevices_Args ad{ PJRT_Client_AddressableDevices_Args_STRUCT_SIZE };
            ad.client = client;
            check(api->PJRT_Client_AddressableDevices(&ad), "addressable devices");
            if (!ad.num_addressable_devices) {
                throw std::runtime_error("the PJRT plugin has no devices");
            }
            device = ad.addressable_devices[0];
            if ((size_t) n_chips > ad.num_addressable_devices) {
                throw std::runtime_error("asked for " + std::to_string(n_chips) + " chips, the plugin has " +
                                         std::to_string(ad.num_addressable_devices));
            }
            devices.assign(ad.addressable_devices, ad.addressable_devices + n_chips);
        }
        // PJRT_COMPILE_OPTIONS=<file>: a CompileOptionsProto serialized by JAX under XLA_FLAGS, whose debug options
        // (XLA's dumps) a plugin client otherwise never reads. For N chips, one with N partitions, SPMD partitioning
        // and these devices in order (the built-in options are one device's)
        if (n_chips > 1 && !getenv("PJRT_COMPILE_OPTIONS")) {
            throw std::runtime_error("a module on " + std::to_string(n_chips) +
                                     " chips needs PJRT_COMPILE_OPTIONS with as many partitions");
        }
        if (const char * path = getenv("PJRT_COMPILE_OPTIONS")) {
            std::ifstream f(path, std::ios::binary);
            if (!f) {
                throw std::runtime_error(std::string("cannot read PJRT_COMPILE_OPTIONS ") + path);
            }
            opts.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
            return;
        }
        for (size_t i = 0; i + 1 < sizeof(PJRT_COMPILE_OPTIONS_HEX); i += 2) {
            opts.push_back((char) std::stoi(std::string(PJRT_COMPILE_OPTIONS_HEX + i, 2), nullptr, 16));
        }
    }

    PJRT_LoadedExecutable * compile(const std::string & mlir) const {
        PJRT_Program prog{ PJRT_Program_STRUCT_SIZE };
        prog.code        = const_cast<char *>(mlir.data());
        prog.code_size   = mlir.size();
        prog.format      = "mlir";
        prog.format_size = 4;
        if (topo) {
            PJRT_Compile_Args c{ PJRT_Compile_Args_STRUCT_SIZE };
            c.topology             = topo;
            c.program              = &prog;
            c.compile_options      = opts.data();
            c.compile_options_size = opts.size();
            check(api->PJRT_Compile(&c), "compile");
            offline_program                       p;
            PJRT_Executable_OutputDimensions_Args od{ PJRT_Executable_OutputDimensions_Args_STRUCT_SIZE };
            od.executable = c.executable;
            check(api->PJRT_Executable_OutputDimensions(&od), "output dims");
            PJRT_Executable_OutputElementTypes_Args ot{ PJRT_Executable_OutputElementTypes_Args_STRUCT_SIZE };
            ot.executable = c.executable;
            check(api->PJRT_Executable_OutputElementTypes(&ot), "output types");
            const int64_t * d = od.dims;
            for (size_t k = 0; k < od.num_outputs; d += od.dim_sizes[k], k++) {
                p.dims.emplace_back(d, d + od.dim_sizes[k]);
                p.types.push_back(ot.output_types[k]);
            }
            PJRT_Executable_Serialize_Args sa{ PJRT_Executable_Serialize_Args_STRUCT_SIZE };
            sa.executable = c.executable;
            check(api->PJRT_Executable_Serialize(&sa), "serialize");
            p.bytes.assign(sa.serialized_bytes, sa.serialized_bytes_size);
            sa.serialized_executable_deleter(sa.serialized_executable);
            // the fit check: one chip's program memory next to what the chip already holds (an average over chips)
            PJRT_Executable_GetCompiledMemoryStats_Args ms{ PJRT_Executable_GetCompiledMemoryStats_Args_STRUCT_SIZE };
            ms.executable = c.executable;
            if (!api->PJRT_Executable_GetCompiledMemoryStats(&ms)) {
                fprintf(stderr,
                        "ggml-xla: compile only: program args %lld out %lld alias %lld temp %lld code %lld "
                        "total %lld peak %lld; held per chip %zu\n",
                        (long long) ms.argument_size_in_bytes, (long long) ms.output_size_in_bytes,
                        (long long) ms.alias_size_in_bytes, (long long) ms.temp_size_in_bytes,
                        (long long) ms.generated_code_size_in_bytes, (long long) ms.total_size_in_bytes,
                        (long long) ms.peak_memory_in_bytes, stand_in_bytes / devices.size());
            }
            PJRT_Executable_Destroy_Args de{ PJRT_Executable_Destroy_Args_STRUCT_SIZE };
            de.executable = c.executable;
            check(api->PJRT_Executable_Destroy(&de), "executable destroy");
            auto * h   = reinterpret_cast<PJRT_LoadedExecutable *>(new StandInHandle);
            offline[h] = std::move(p);
            return h;
        }
        PJRT_Client_Compile_Args comp{ PJRT_Client_Compile_Args_STRUCT_SIZE };
        comp.client               = client;
        comp.program              = &prog;
        comp.compile_options      = opts.data();
        comp.compile_options_size = opts.size();
        check(api->PJRT_Client_Compile(&comp), "compile");
        if (devices.size() >
            1) {  // execute hands chip d the d-th argument list: the options' devices must match this client's devices, in order
            PJRT_LoadedExecutable_AddressableDevices_Args a{
                PJRT_LoadedExecutable_AddressableDevices_Args_STRUCT_SIZE
            };
            a.executable = comp.executable;
            check(api->PJRT_LoadedExecutable_AddressableDevices(&a), "executable devices");
            if (a.num_addressable_devices != devices.size() ||
                !std::equal(devices.begin(), devices.end(), a.addressable_devices)) {
                throw std::runtime_error("the compiled module's devices are not the first " +
                                         std::to_string(devices.size()) + " in order");
            }
        }
        return comp.executable;
    }

    // a compiled executable's bytes, which load() turns back into it on the same plugin and chip type
    std::string serialize(PJRT_LoadedExecutable * exe) const {
        if (topo) {
            return offline.at(exe).bytes;
        }
        PJRT_LoadedExecutable_GetExecutable_Args g{ PJRT_LoadedExecutable_GetExecutable_Args_STRUCT_SIZE };
        g.loaded_executable = exe;
        check(api->PJRT_LoadedExecutable_GetExecutable(&g), "get executable");
        PJRT_Executable_Serialize_Args a{ PJRT_Executable_Serialize_Args_STRUCT_SIZE };
        a.executable = g.executable;
        check(api->PJRT_Executable_Serialize(&a), "serialize");
        std::string out(a.serialized_bytes, a.serialized_bytes_size);
        a.serialized_executable_deleter(a.serialized_executable);
        PJRT_Executable_Destroy_Args d{ PJRT_Executable_Destroy_Args_STRUCT_SIZE };
        d.executable = g.executable;
        check(api->PJRT_Executable_Destroy(&d), "executable destroy");
        return out;
    }

    PJRT_LoadedExecutable * load(const std::string & bytes) const {
        if (topo) {
            throw std::runtime_error("compile only (GGML_XLA_TOPOLOGY): nothing loads");
        }
        PJRT_Executable_DeserializeAndLoad_Args a{ PJRT_Executable_DeserializeAndLoad_Args_STRUCT_SIZE };
        a.client                     = client;
        a.serialized_executable      = bytes.data();
        a.serialized_executable_size = bytes.size();
        check(api->PJRT_Executable_DeserializeAndLoad(&a), "deserialize");
        return a.loaded_executable;
    }

    size_t num_outputs(PJRT_LoadedExecutable * exe) const {
        if (topo) {
            return offline.at(exe).dims.size();
        }
        PJRT_LoadedExecutable_GetExecutable_Args g{ PJRT_LoadedExecutable_GetExecutable_Args_STRUCT_SIZE };
        g.loaded_executable = exe;
        check(api->PJRT_LoadedExecutable_GetExecutable(&g), "get executable");
        PJRT_Executable_NumOutputs_Args n{ PJRT_Executable_NumOutputs_Args_STRUCT_SIZE };
        n.executable = g.executable;
        check(api->PJRT_Executable_NumOutputs(&n), "num outputs");
        PJRT_Executable_Destroy_Args d{ PJRT_Executable_Destroy_Args_STRUCT_SIZE };
        d.executable = g.executable;
        check(api->PJRT_Executable_Destroy(&d), "executable destroy");
        return n.num_outputs;
    }

    // copy_now: the client copies the bytes before it returns, so the transfer is not waited for here (an execute waits
    // for its arguments itself). For a call's small inputs. A weight is transferred from the caller's bytes, uncopied
    // On N chips, axis >= 0 gives chip d the d-th of N equal parts along that axis. -1 a whole copy to each
    PJRT_Buffer * to_device(const void *                 data,
                            PJRT_Buffer_Type             type,
                            const std::vector<int64_t> & dims,
                            bool                         copy_now = false,
                            int                          axis     = -1) const {
        const size_t n = devices.size();
        if (n < 2) {  // axis -2: a cache (cells, KV heads, D) held heads major (Translator::head_major_axis)
            return to_chip(device, data, type, dims, copy_now, axis == -2 && dims.size() == 3);
        }
        std::vector<int64_t> part  = dims;
        size_t               outer = 1, inner = elem_bytes(type), rows = 0;
        std::vector<char>    slice;
        if (axis >= 0) {
            if (dims[axis] % (int64_t) n) {
                throw std::runtime_error("axis " + std::to_string(axis) + " does not split over the chips");
            }
            part[axis] = dims[axis] / n;
            for (int d = 0; d < axis; d++) {
                outer *= dims[d];
            }
            for (size_t d = axis + 1; d < dims.size(); d++) {
                inner *= dims[d];
            }
            rows = part[axis];
            slice.resize(outer * rows * inner);
        }
        std::vector<PJRT_Buffer *> bufs;
        for (size_t c = 0; c < n; c++) {
            const void * src = data;
            if (axis >= 0) {  // chip c's rows of every outer block, contiguous
                for (size_t o = 0; o < outer; o++) {
                    memcpy(slice.data() + o * rows * inner, (const char *) data + (o * dims[axis] + c * rows) * inner,
                           rows * inner);
                }
                src = slice.data();
            }
            bufs.push_back(
                to_chip(devices[c], src, type, part, copy_now));  // waits for the host bytes: slice is reused
        }
        split_of[bufs[0]] = { axis, std::vector<PJRT_Buffer *>(bufs.begin() + 1, bufs.end()) };
        return bufs[0];
    }

    static size_t elem_bytes(PJRT_Buffer_Type t) {
        switch (t) {
            case PJRT_Buffer_Type_S64:
            case PJRT_Buffer_Type_U64:
            case PJRT_Buffer_Type_F64:
                return 8;
            case PJRT_Buffer_Type_S32:
            case PJRT_Buffer_Type_U32:
            case PJRT_Buffer_Type_F32:
                return 4;
            case PJRT_Buffer_Type_S16:
            case PJRT_Buffer_Type_U16:
            case PJRT_Buffer_Type_F16:
            case PJRT_Buffer_Type_BF16:
                return 2;
            default:
                return 1;
        }
    }

    PJRT_Buffer * to_chip(PJRT_Device *                dev,
                          const void *                 data,
                          PJRT_Buffer_Type             type,
                          const std::vector<int64_t> & dims,
                          bool                         copy_now,
                          bool                         head_major = false) const {
        if (topo) {
            return stand(dims, type);
        }
        PJRT_Client_BufferFromHostBuffer_Args b{ PJRT_Client_BufferFromHostBuffer_Args_STRUCT_SIZE };
        b.client                        = client;
        b.data                          = data;
        b.type                          = type;
        b.dims                          = dims.data();
        b.num_dims                      = dims.size();
        b.host_buffer_semantics         = copy_now ? PJRT_HostBufferSemantics_kImmutableOnlyDuringCall :
                                                     PJRT_HostBufferSemantics_kImmutableUntilTransferCompletes;
        b.device                        = dev;
        // the host bytes stay row-major. The device copy takes the module's layout_mode "{2,0,1}", tiled as the TPU
        // TPU native tiling: (8, 128), with (2, 1) sub-tiling for 16-bit values
        const int64_t            m2m[3] = { 2, 0, 1 };
        std::vector<int64_t>     tiles{ 8, 128 };
        std::vector<size_t>      ranks{ 2 };
        PJRT_Buffer_MemoryLayout dl{ PJRT_Buffer_MemoryLayout_STRUCT_SIZE };
        if (head_major) {
            if (elem_bytes(type) == 2) {
                tiles.insert(tiles.end(), { 2, 1 });
                ranks.push_back(2);
            }
            dl.type                      = PJRT_Buffer_MemoryLayout_Type_Tiled;
            dl.tiled                     = PJRT_Buffer_MemoryLayout_Tiled{ PJRT_Buffer_MemoryLayout_Tiled_STRUCT_SIZE };
            dl.tiled.minor_to_major      = m2m;
            dl.tiled.minor_to_major_size = 3;
            dl.tiled.tile_dims           = tiles.data();
            dl.tiled.tile_dim_sizes      = ranks.data();
            dl.tiled.num_tiles           = ranks.size();
            b.device_layout              = &dl;
        }
        check(api->PJRT_Client_BufferFromHostBuffer(&b), "buffer from host");
        await(b.done_with_host_buffer, "host transfer");
        return b.buffer;
    }

    // result_axes (on N chips): each result's split axis, -1 for one the module leaves whole on every chip
    // defer: if non-null, appends device_complete_events instead of blocking on await() so multi-layer calls pipeline
    std::vector<PJRT_Buffer *> execute(PJRT_LoadedExecutable *            exe,
                                       const std::vector<PJRT_Buffer *> & args,
                                       size_t                             n_out,
                                       const std::vector<int> *           result_axes = nullptr,
                                       std::vector<PJRT_Event *> *        defer       = nullptr) const {
        const size_t n = devices.size();
        if (topo) {  // each result a stand-in per chip, with the dims the compiled module gives it
            const offline_program &    p = offline.at(exe);
            std::vector<PJRT_Buffer *> outs;
            for (size_t k = 0; k < n_out && k < p.dims.size(); k++) {
                outs.push_back(stand(p.dims[k], p.types[k]));
                if (n > 1) {
                    shards s;
                    s.axis = result_axes && k < result_axes->size() ? (*result_axes)[k] : -1;
                    for (size_t c = 1; c < n; c++) {
                        s.rest.push_back(stand(p.dims[k], p.types[k]));
                    }
                    split_of[outs.back()] = s;
                }
            }
            return outs;
        }
        if (n > 1) {
            std::vector<std::vector<PJRT_Buffer *>> in(n, args), out(n, std::vector<PJRT_Buffer *>(n_out, nullptr));
            for (size_t i = 0; i < args.size(); i++) {
                auto f = split_of.find(args[i]);
                if (f == split_of.end()) {
                    throw std::runtime_error("argument " + std::to_string(i) + " is on chip 0 only");
                }
                for (size_t c = 1; c < n; c++) {
                    in[c][i] = f->second.rest[c - 1];
                }
            }
            std::vector<PJRT_Buffer * const *> al(n);
            std::vector<PJRT_Buffer **>        ol(n);
            std::vector<PJRT_Event *>          done(n, nullptr);
            for (size_t c = 0; c < n; c++) {
                al[c] = in[c].data(), ol[c] = out[c].data();
            }
            PJRT_ExecuteOptions                eo{ PJRT_ExecuteOptions_STRUCT_SIZE };
            PJRT_LoadedExecutable_Execute_Args ex{ PJRT_LoadedExecutable_Execute_Args_STRUCT_SIZE };
            ex.executable             = exe;
            ex.options                = &eo;
            ex.argument_lists         = al.data();
            ex.num_devices            = n;
            ex.num_args               = args.size();
            ex.output_lists           = ol.data();
            ex.device_complete_events = done.data();
            check(api->PJRT_LoadedExecutable_Execute(&ex), "execute");
            if (defer) {
                for (auto * ev : done) {
                    if (ev) {
                        defer->push_back(ev);
                    }
                }
            } else {
                for (auto * ev : done) {
                    await(ev, "execute done");
                }
            }
            for (size_t k = 0; k < n_out; k++) {
                shards s;
                s.axis = result_axes && k < result_axes->size() ? (*result_axes)[k] : -1;
                for (size_t c = 1; c < n; c++) {
                    s.rest.push_back(out[c][k]);
                }
                split_of[out[0][k]] = s;
            }
            return out[0];
        }
        PJRT_ExecuteOptions                eo{ PJRT_ExecuteOptions_STRUCT_SIZE };
        PJRT_Buffer * const *              arg_list = args.data();
        std::vector<PJRT_Buffer *>         outs(n_out, nullptr);
        PJRT_Buffer **                     out_list = outs.data();
        PJRT_Event *                       done     = nullptr;
        PJRT_LoadedExecutable_Execute_Args ex{ PJRT_LoadedExecutable_Execute_Args_STRUCT_SIZE };
        ex.executable             = exe;
        ex.options                = &eo;
        ex.argument_lists         = &arg_list;
        ex.num_devices            = 1;
        ex.num_args               = args.size();
        ex.output_lists           = &out_list;
        ex.device_complete_events = &done;
        check(api->PJRT_LoadedExecutable_Execute(&ex), "execute");
        if (defer) {
            if (done) {
                defer->push_back(done);
            }
        } else {
            await(done, "execute done");
        }
        return outs;
    }

    // row-major and untiled: with no host layout ToHostBuffer copies in the device's layout, which a TPU picks per
    // shape (a small [3,4,5,10] came back permuted)
    struct row_major {
        std::vector<int64_t>     m2m;
        PJRT_Buffer_MemoryLayout layout{ PJRT_Buffer_MemoryLayout_STRUCT_SIZE };
    };

    void host_layout(PJRT_Buffer * buf, row_major & rm) const {
        PJRT_Buffer_Dimensions_Args d{ PJRT_Buffer_Dimensions_Args_STRUCT_SIZE };
        d.buffer = buf;
        check(api->PJRT_Buffer_Dimensions(&d), "buffer dims");
        for (size_t i = d.num_dims; i-- > 0;) {
            rm.m2m.push_back((int64_t) i);
        }
        rm.layout.type                 = PJRT_Buffer_MemoryLayout_Type_Tiled;
        rm.layout.tiled                = PJRT_Buffer_MemoryLayout_Tiled{ PJRT_Buffer_MemoryLayout_Tiled_STRUCT_SIZE };
        rm.layout.tiled.minor_to_major = rm.m2m.data();
        rm.layout.tiled.minor_to_major_size = rm.m2m.size();
    }

    size_t host_size(PJRT_Buffer * buf) const {
        if (topo) {
            const size_t k = stand_in_size(stand_ins.at(buf));
            auto         f = split_of.find(buf);
            return f != split_of.end() && f->second.axis >= 0 ? k * devices.size() : k;
        }
        row_major rm;
        host_layout(buf, rm);
        PJRT_Buffer_ToHostBuffer_Args th{ PJRT_Buffer_ToHostBuffer_Args_STRUCT_SIZE };
        th.src         = buf;
        th.host_layout = &rm.layout;
        check(api->PJRT_Buffer_ToHostBuffer(&th), "output size");
        auto f = split_of.find(buf);  // a split array is its N parts
        return f != split_of.end() && f->second.axis >= 0 ? th.dst_size * devices.size() : th.dst_size;
    }

    void to_host(PJRT_Buffer * buf, void * dst, size_t nbytes) const {
        await(to_host_async(buf, dst, nbytes), "output copy done");
    }

    // the copy started. Await its event before reading dst
    PJRT_Event * to_host_async(PJRT_Buffer * buf, void * dst, size_t nbytes) const {
        if (topo) {
            memset(dst, 0, nbytes);
            return nullptr;
        }
        auto f = split_of.find(buf);
        if (f != split_of.end() &&
            f->second.axis >= 0) {  // a split array: each chip's part read, put back in place (no event)
            const size_t                n = devices.size(), part = nbytes / n;
            PJRT_Buffer_Dimensions_Args d{ PJRT_Buffer_Dimensions_Args_STRUCT_SIZE };
            d.buffer = buf;
            check(api->PJRT_Buffer_Dimensions(&d), "buffer dims");
            size_t outer = 1;
            for (int a = 0; a < f->second.axis; a++) {
                outer *= d.dims[a];
            }
            if (!outer || !part) {  // empty output array (ubatch with no outputs): nothing to copy
                return nullptr;
            }
            const size_t              block = part / outer;  // one outer index's rows of one part
            std::vector<PJRT_Event *> ev(n);
            // copy each shard directly into dst when strided layout allows, else via scratch
            // copy out of a fresh 155.6 MB buffer was most of the 21 ms host get on 4 chips)
            if (strided_ok != 0) {
                std::vector<int64_t> strides(d.num_dims);
                int64_t              s = (int64_t) (nbytes / numel(d) / n);  // the element size
                for (size_t a = d.num_dims; a-- > 0;) {
                    strides[a] = s;
                    s *= d.dims[a] * ((int) a == f->second.axis ? (int64_t) n : 1);
                }
                try {
                    for (size_t c = 0; c < n; c++) {
                        ev[c] = part_to_host(c ? f->second.rest[c - 1] : buf, (char *) dst + c * block,
                                             nbytes - c * block, &strides);
                    }
                    strided_ok = 1;
                } catch (const std::runtime_error &) {
                    if (strided_ok == 1) {
                        throw;
                    }
                    strided_ok = 0;  // the plugin takes no strides: every later read goes through scratch
                }
            }
            if (strided_ok == 0) {
                scratch.resize(nbytes);
                for (size_t c = 0; c < n; c++) {  // every part's copy started, then awaited: the chips copy together.
                    // Each part is read as a whole buffer: chip 0's is buf, itself in split_of
                    ev[c] = part_to_host(c ? f->second.rest[c - 1] : buf, scratch.data() + c * part, part);
                }
            }
            for (size_t c = 0; c < n; c++) {
                await(ev[c], "output copy done");
                for (size_t o = 0; o < outer && strided_ok == 0; o++) {
                    memcpy((char *) dst + (o * n + c) * block, scratch.data() + c * part + o * block, block);
                }
            }
            return nullptr;
        }
        return part_to_host(buf, dst, nbytes);
    }

    mutable int               strided_ok = -1;  // whether the plugin copies to a strided host layout: unknown, no, yes
    mutable std::vector<char> scratch;          // a split array's parts when it does not

    static size_t numel(const PJRT_Buffer_Dimensions_Args & d) {
        size_t k = 1;
        for (size_t a = 0; a < d.num_dims; a++) {
            k *= d.dims[a];
        }
        return k;
    }

    // one chip's buffer to the host, row-major, or at the given byte strides
    PJRT_Event * part_to_host(PJRT_Buffer *                buf,
                              void *                       dst,
                              size_t                       nbytes,
                              const std::vector<int64_t> * strides = nullptr) const {
        row_major rm;
        host_layout(buf, rm);
        if (strides) {
            rm.layout.type    = PJRT_Buffer_MemoryLayout_Type_Strides;
            rm.layout.strides = PJRT_Buffer_MemoryLayout_Strides{ PJRT_Buffer_MemoryLayout_Strides_STRUCT_SIZE };
            rm.layout.strides.byte_strides     = strides->data();
            rm.layout.strides.num_byte_strides = strides->size();
        }
        PJRT_Buffer_ToHostBuffer_Args th{ PJRT_Buffer_ToHostBuffer_Args_STRUCT_SIZE };
        th.src         = buf;
        th.host_layout = &rm.layout;
        th.dst         = dst;
        th.dst_size    = nbytes;
        check(api->PJRT_Buffer_ToHostBuffer(&th), "output copy");
        return th.event;
    }

    // the plugin's own profiler (libtpu's device and host trace), through PJRT's profiler extension. The structs
    // mirror the stable prefix of xla/backends/profiler/plugin/profiler_c_api.h. Collect() returns a serialized
    // XSpace, which xprof turns into a trace.
    struct ProfApi {
        size_t struct_size;
        void * priv;
        void (*error_destroy)(void *);
        void (*error_message)(void *);
        void * error_get_code;
        void * (*create)(void *);
        void * (*destroy)(void *);
        void * (*start)(void *);
        void * (*stop)(void *);
        void * (*collect_data)(void *);
    };

    const ProfApi * prof_api = nullptr;
    void *          profiler = nullptr;

    void prof_check(void * err, const char * what) const {
        if (!err) {
            return;
        }

        struct {
            size_t       struct_size;
            void *       priv;
            const void * error;
            const char * message;
            size_t       message_size;
        } m{ sizeof(m), nullptr, err, nullptr, 0 };

        prof_api->error_message(&m);
        std::string msg = std::string("profiler error in ") + what + ": " + std::string(m.message, m.message_size);

        struct {
            size_t struct_size;
            void * priv;
            void * error;
        } d{ sizeof(d), nullptr, err };

        prof_api->error_destroy(&d);
        throw std::runtime_error(msg);
    }

    // start tracing the host and the device. False when the plugin has no profiler
    bool prof_start() {
        if (!prof_api) {
            for (auto * e = api->extension_start; e; e = e->next) {
                if (e->type == PJRT_Extension_Type_Profiler) {
                    prof_api = *(const ProfApi * const *) (e + 1);
                }
            }
        }
        if (!prof_api) {
            return false;
        }
        // ProfileOptions: host_tracer_level 2, device_tracer_level 1, version 1, enable_hlo_proto (an empty message
        // leaves the device tracer off)
        static const char options[] = "\x10\x02\x18\x01\x28\x01\x38\x01";

        struct {
            size_t       struct_size;
            const char * options;
            size_t       options_size;
            void *       profiler;
        } c{ sizeof(c), options, sizeof(options) - 1, nullptr };

        prof_check(prof_api->create(&c), "create");
        profiler = c.profiler;

        struct {
            size_t struct_size;
            void * profiler;
        } s{ sizeof(s), profiler };

        prof_check(prof_api->start(&s), "start");
        return true;
    }

    // stop tracing and return the trace as a serialized XSpace
    std::string prof_stop() {
        struct {
            size_t struct_size;
            void * profiler;
        } s{ sizeof(s), profiler };

        prof_check(prof_api->stop(&s), "stop");

        // one call: the plugin points buffer at its own copy, which lives until destroy. The header's "call twice with
        // your own buffer" is not what plugin_tracer_impl.cc does (it ignores a second call), nor XLA's PluginTracer
        struct {
            size_t    struct_size;
            void *    profiler;
            uint8_t * buffer;
            size_t    buffer_size_in_bytes;
        } c{ sizeof(c), profiler, nullptr, 0 };

        prof_check(prof_api->collect_data(&c), "collect");
        std::string out(c.buffer ? (const char *) c.buffer : "", c.buffer ? c.buffer_size_in_bytes : 0);
        prof_check(prof_api->destroy(&s), "destroy");
        profiler = nullptr;
        return out;
    }

    // device memory as (free, total) bytes. (0, 0) when the plugin doesn't say
    void memory(size_t & free_b, size_t & total_b) const {
        PJRT_Device_MemoryStats_Args m{ PJRT_Device_MemoryStats_Args_STRUCT_SIZE };
        m.device = device;
        free_b = total_b = 0;
        if (topo) {
            return;
        }
        if (PJRT_Error * err = api->PJRT_Device_MemoryStats(&m)) {
            PJRT_Error_Destroy_Args d{ PJRT_Error_Destroy_Args_STRUCT_SIZE };
            d.error = err;
            api->PJRT_Error_Destroy(&d);
            return;
        }
        if (m.bytes_limit_is_set) {
            total_b = (size_t) m.bytes_limit;
            free_b  = total_b - (size_t) m.bytes_in_use;
        }
    }

    void free(PJRT_Buffer * buf) const {
        if (!buf) {
            return;
        }
        auto f = split_of.find(buf);
        if (f != split_of.end()) {
            for (auto * b : f->second.rest) {
                free(b);
            }
            split_of.erase(f);
        }
        if (topo) {
            stand_in_bytes -= stand_in_size(stand_ins.at(buf));
            stand_ins.erase(buf);
            delete reinterpret_cast<StandInHandle *>(buf);
            return;
        }
        PJRT_Buffer_Destroy_Args bd{ PJRT_Buffer_Destroy_Args_STRUCT_SIZE };
        bd.buffer = buf;
        check(api->PJRT_Buffer_Destroy(&bd), "buffer destroy");
    }

    void free_exe(PJRT_LoadedExecutable * exe) {
        if (!exe) {
            return;
        }
        if (topo) {
            offline.erase(exe);
            delete reinterpret_cast<StandInHandle *>(exe);
            return;
        }
        PJRT_LoadedExecutable_Destroy_Args d{ PJRT_LoadedExecutable_Destroy_Args_STRUCT_SIZE };
        d.executable = exe;
        check(api->PJRT_LoadedExecutable_Destroy(&d), "loaded executable destroy");
    }
};
