// rpa_struct.h: rpa2.py's ragged paged attention kernel written from its structure, op for op in the order Pallas traces
// it (mosaic_emit.h prints it). It replaces mosaic_rpa.h's fitted template: the same body for every shape the template
// covers, checked byte for byte against it, and a shape the template never saw (a head dim of 256) needs no new fit.
// Every op is its own statement: a literal operand's constant is made inside its op's call, after the traced operands
// Python evaluated first, and no call nests two op-making arguments (C++ leaves their order to the compiler).
#pragma once
#include "mosaic_emit.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace rpa {

struct Idx {  // an index operand: a Python int (an inline constant) or a traced i32
    bool    lit;
    int64_t v;

    Idx(int64_t c) : lit(true), v(c) {}

    static Idx val(int id) {
        Idx i(0);
        i.lit = false;
        i.v   = id;
        return i;
    }
};

using Dims = std::vector<int64_t>;

struct K : emit::Builder {
    std::string fm = "fastmath = #arith.fastmath<none>";

    static std::string s(int64_t x) { return std::to_string(x); }

    static std::string dims(const Dims & d) {
        std::string t;
        for (int64_t x : d) {
            t += s(x) + "x";
        }
        return t;
    }

    static std::string mem(const Dims & d, const std::string & e, const std::string & sp) {
        return "memref<" + dims(d) + e + ", #tpu.memory_space<" + sp + ">>";
    }

    static std::string vec(const Dims & d, const std::string & e) { return "vector<" + dims(d) + e + ">"; }

    // the element type and dims of a vector type
    static std::string elt(const std::string & t) { return t.substr(t.rfind('x') + 1, t.size() - t.rfind('x') - 2); }

    static Dims shape(const std::string & t) {
        Dims d;
        for (size_t i = 7, j; (j = t.find('x', i)) != std::string::npos; i = j + 1) {
            d.push_back(std::stoll(t.substr(i, j - i)));
        }
        return d;
    }

    int c32(int64_t v) { return op("arith.constant", {}, "i32", "value = " + s(v) + " : i32"); }

    int cidx(int64_t v) { return op("arith.constant", {}, "index", "value = " + s(v) + " : index"); }

    int cf(const std::string & v) { return op("arith.constant", {}, "f32", "value = " + v + " : f32"); }

    int dense(const std::string & v, const std::string & t) {
        return op("arith.constant", {}, t, "value = dense<" + v + "> : " + t);
    }

    // integer ops: addi/subi/muli carry overflow flags, the rest none
    int ib(const std::string & name, int a, int b) {
        bool of = name == "addi" || name == "subi" || name == "muli" || name == "shli";
        return op("arith." + name, { a, b }, type(a), of ? "overflowFlags = #arith.overflow<none>" : "");
    }

    int ibc(const std::string & name, int a, int64_t c) {  // a op literal
        const int cv = c32(c);
        return ib(name, a, cv);
    }

    int icb(const std::string & name, int64_t c, int a) {  // literal op a (jnp.minimum(P, x))
        const int cv = c32(c);
        return ib(name, cv, a);
    }

    int fb(const std::string & name, int a, int b) { return op("arith." + name, { a, b }, type(a), fm); }

    int exp(int a) { return op("math.exp", { a }, type(a), fm); }

    int cmp(int pred, int a, int b) {
        std::string t = type(a);
        return op("arith.cmpi", { a, b }, t.rfind("vector", 0) ? "i1" : vec(shape(t), "i1"),
                  "predicate = " + s(pred) + " : i64");
    }

    int cmpc(int pred, int a, int64_t c) {
        const int cv = c32(c);
        return cmp(pred, a, cv);
    }

    int select(int c, int a, int b) { return op("arith.select", { c, a, b }, type(a)); }

    int selc(int c, int64_t t, int64_t f) {  // lax.select on two literals: the false one's constant first
        const int fv = c32(f), tv = c32(t);
        return select(c, tv, fv);
    }

    int sel_ac(int c, int a, int64_t f) {
        const int fv = c32(f);
        return select(c, a, fv);
    }

    int sel_ca(int c, int64_t t, int a) {
        const int tv = c32(t);
        return select(c, tv, a);
    }

    int extui(int a) {
        std::string t = type(a);
        return op("arith.extui", { a }, t.rfind("vector", 0) ? "i32" : vec(shape(t), "i32"));
    }

    int cast(int v) { return op("arith.index_cast", { v }, "index"); }

    std::string scalar(int v) { return type(v).rfind("vector", 0) ? type(v) : elt(type(v)); }  // a value's element type

    int bcast(int v, const Dims & d) { return op("vector.broadcast", { v }, vec(d, scalar(v))); }

    int shape_cast(int v, const Dims & d) { return op("vector.shape_cast", { v }, vec(d, scalar(v))); }

    int iota(const Dims & d, int dim) {
        return op("tpu.iota", {}, vec(d, "i32"), "dimensions = array<i32: " + s(dim) + ">");
    }

    // pl.when(cond): the bool made an int and compared with 0
    emit::Op * when(int cond) {
        const int e  = extui(cond);
        const int ne = cmpc(1, e, 0);
        return add("stable_mosaic.scf.if", { ne }, {});
    }

    // an SMEM scalar load, its indices cast (or made constants) in order
    int load(int ref, std::vector<Idx> ix) {
        std::vector<int> ops = { ref };
        for (auto & i : ix) {
            ops.push_back(i.lit ? cidx(i.v) : cast((int) i.v));
        }
        return op("memref.load", ops, "i32");
    }

    // a ref's .at[...]: a memref_slice to the given dims, squeezed of the leading dims that were indices
    struct Ref {
        int         id;
        Dims        d;
        std::string e, sp;
    };

    Ref slice(const Ref & r, const std::vector<int> & starts, Dims d, int squeeze) {
        std::vector<int> o = { r.id };
        o.insert(o.end(), starts.begin(), starts.end());
        int v = op("tpu.memref_slice", o, mem(d, r.e, r.sp),
                   "operandSegmentSizes = array<i32: 1, " + s(starts.size()) + ", 0>");
        if (!squeeze) {
            return { v, d, r.e, r.sp };
        }
        d.erase(d.begin(), d.begin() + squeeze);
        return { op("tpu.memref_squeeze", { v }, mem(d, r.e, r.sp)), d, r.e, r.sp };
    }

    void zeros(std::vector<int> & starts, int n) {
        for (int i = 0; i < n; i++) {
            starts.push_back(c32(0));
        }
    }

    std::vector<int> idxs(const Dims & at) {
        std::vector<int> v;
        for (int64_t x : at) {
            v.push_back(cidx(x));
        }
        return v;
    }

    int vload(int ref, const std::vector<int> & ix, const Dims & d, const std::string & e) {
        std::vector<int> o = { ref };
        o.insert(o.end(), ix.begin(), ix.end());
        return op("vector.load", o, vec(d, e));
    }

    // jnp's integer floor division of a vector by a literal: the truncating divide corrected where the signs differ
    int floordiv(int x, int64_t g) {
        const Dims d  = shape(type(x));
        const int  gc = c32(g);
        const int  gb = bcast(gc, d);
        const int  q  = ib("divsi", x, gb);
        const int  z0 = c32(0), z0b = bcast(z0, d), pos = extui(cmp(4, x, z0b));
        const int  z1 = c32(0), z1b = bcast(z1, d), neg = extui(cmp(2, x, z1b));
        const int  sx   = ib("subi", pos, neg);
        const int  gpos = extui(cmpc(4, gc, 0)), gneg = extui(cmpc(2, gc, 0));
        const int  sg     = ib("subi", gpos, gneg);
        const int  sgb    = bcast(sg, d);
        const int  differ = cmp(1, sx, sgb);
        const int  gb2    = bcast(gc, d);
        const int  r      = ib("remsi", x, gb2);
        const int  z2 = c32(0), z2b = bcast(z2, d);
        const int  inexact = cmp(1, r, z2b);
        const int  fix     = ib("andi", differ, inexact);
        const int  one = c32(1), oneb = bcast(one, d);
        const int  qm = ib("subi", q, oneb);
        return select(fix, qm, q);
    }
};

struct Shape {
    bool    decode;
    int64_t N, T, P, C, KVH, G, D = 128;

    int64_t Pb() const { return std::min<int64_t>(P, 16); }

    int64_t QB() const { return decode ? std::min<int64_t>(8, N) : std::min<int64_t>(128, T); }

    int64_t NB() const { return decode ? (N + QB() - 1) / QB() : (T + 127) / 128; }
};

// the kernel module. Scale is MLIR's f32 text (mosaic::mlir_f32)
static std::string body(const Shape & sh, const std::string & scale) {
    K           k;
    emit::Block top;
    k.at.push_back(&top);
    const int64_t            Pb = sh.Pb(), QB = sh.QB(), G = sh.G, KVH = sh.KVH, H = KVH * G, D = sh.D, NKV = Pb * 128,
                             QG = QB * G;
    const std::string        bf = "bf16";
    std::vector<std::string> at = { "i32",
                                    "i32",
                                    K::mem({ sh.N }, "i32", "smem"),
                                    K::mem({ sh.N, sh.P }, "i32", "smem"),
                                    K::mem({ sh.decode ? sh.N + 1 : 2 }, "i32", "smem"),
                                    K::mem({ 2 }, "i32", "smem"),
                                    K::mem({ 1 }, "i32", "smem"),
                                    K::mem({ QB, H, D }, bf, "vmem"),
                                    K::mem({ sh.C, 128, KVH, D }, bf, "any"),
                                    K::mem({ sh.C, 128, KVH, D }, bf, "any"),
                                    K::mem({ QB, H, D }, bf, "vmem"),
                                    K::mem({ 2, Pb, 128, KVH, D }, bf, "vmem"),
                                    K::mem({ 2, Pb, 128, KVH, D }, bf, "vmem"),
                                    "memref<2x2x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>",
                                    K::mem({ KVH, QG, 128 }, "f32", "vmem"),
                                    K::mem({ KVH, QG, 128 }, "f32", "vmem"),
                                    K::mem({ QB, H, D }, "f32", "vmem") };
    std::string              ft = "(";
    for (size_t i = 0; i < at.size(); i++) {
        ft += (i ? ", " : "") + at[i];
    }
    ft += ") -> ()";
    std::string win = "array<i64: " + K::s(QB) + ", " + K::s(H) + ", " + K::s(D) + ">";
    emit::Op *  fn  = k.add(
        "stable_mosaic.func.func", {}, {},
        "dimension_semantics = [#tpu.dimension_semantics<arbitrary>, #tpu.dimension_semantics<arbitrary>], "
        "function_type = " +
            ft + ", iteration_bounds = array<i64: 1, " + K::s(sh.NB()) +
            ">, scalar_prefetch = 5 : i64, scratch_operands = 6 : i64, sym_name = \"ragged_paged_attention_kernel\", "
            "tpu.core_type = #tpu.core_type<tc>, window_params = [{transform_indices = @transform_0, window_bounds = " +
            win + "}, {}, {}, {transform_indices = @transform_3, window_bounds = " + win + "}]");
    emit::Block *    b = k.begin(fn, 0, at);
    std::vector<int> A = b->args;
    K::Ref           kh{
        A[8], { sh.C, 128, KVH, D },
         bf, "any"
    },
        vh{ A[9], { sh.C, 128, KVH, D }, bf, "any" };
    K::Ref kb{
        A[11], { 2, Pb, 128, KVH, D },
         bf, "vmem"
    },
        vb{ A[12], { 2, Pb, 128, KVH, D }, bf, "vmem" };
    K::Ref sems{
        A[13], { 2, 2 },
         "!tpu.dma_semaphore", "semaphore_mem"
    };

    // prologue
    const int num_seqs    = k.load(A[6], { 0 });
    const int init_seq    = k.load(A[5], { 0 });
    const int init_buf    = k.load(A[5], { 1 });
    const int q_len_start = k.ibc("muli", A[1], QB);
    const int q_len_end   = k.ibc("addi", q_len_start, QB);

    // create_kv_async_copy_descriptors: the page ids at construction, K's then V's. Start() enqueues (or wait() waits on)
    // each page's copy. kv_blk is a Python 0 for the first block's prefetch, else traced.
    auto descriptors = [&](int heads_blk, int seq, int kv_blk, int buf, bool wait) {
        int start = -1;
        if (kv_blk >= 0) {
            start = k.ibc("muli", kv_blk, Pb);
        }
        const int        kv_len      = k.load(A[2], { Idx::val(seq) });
        const int        up          = k.ibc("addi", kv_len, 127);
        const int        cdiv        = k.ibc("divsi", up, 128);
        const int        end         = k.icb("minsi", sh.P, cdiv);
        const int        heads_start = k.ibc("muli", heads_blk, KVH);
        std::vector<int> pages[2];
        for (int w = 0; w < 2; w++) {
            for (int64_t i = 0; i < Pb; i++) {
                int page;
                if (start < 0) {  // i < end with i a Python int: end > i
                    const int c = k.cmpc(4, end, i);
                    page        = k.selc(c, i, 0);
                } else {
                    const int pi = k.ibc("addi", start, i);
                    const int c  = k.cmp(2, pi, end);
                    page         = k.sel_ac(c, pi, 0);
                }
                pages[w].push_back(k.load(A[3], { Idx::val(seq), Idx::val(page) }));
            }
        }
        for (int w = 0; w < 2; w++) {
            for (int64_t i = 0; i < Pb; i++) {
                const int        ci  = k.c32(i);
                const int        cw  = k.c32(w);
                K::Ref           sem = k.slice(sems, { buf, cw }, { 1, 1 }, 2);
                std::vector<int> st  = { buf };
                k.zeros(st, 4);
                K::Ref dst = k.slice(w ? vb : kb, st, { 1, Pb, 128, KVH, D }, 1);
                st         = { ci };
                k.zeros(st, 3);
                dst = k.slice(dst, st, { 1, 128, KVH, D }, 1);
                st.clear();
                k.zeros(st, 2);
                st.push_back(heads_start);
                k.zeros(st, 1);
                K::Ref src = k.slice(w ? vh : kh, st, { sh.C, 128, KVH, D }, 0);
                st         = { pages[w][i] };
                k.zeros(st, 3);
                src = k.slice(src, st, { 1, 128, KVH, D }, 1);
                if (wait) {
                    k.op0("tpu.wait_dma2", { sem.id, src.id, dst.id },
                          "operandSegmentSizes = array<i32: 1, 1, 1, 0, 0>, strict_ordering = false");
                } else {
                    k.op0("tpu.enqueue_dma", { src.id, dst.id, sem.id },
                          "operandSegmentSizes = array<i32: 1, 0, 1, 1, 0, 0, 0>, priority = 0 : i32, strict_ordering "
                          "= false");
                }
            }
        }
    };
    auto when = [&](int cond, auto && then) {
        emit::Op * w = k.when(cond);
        k.begin(w, 0);
        then();
        k.op0("scf.yield", {});
        k.end();
        k.begin(w, 1);
        k.op0("scf.yield", {});
        k.end();
    };

    // @pl.when(heads_blk_idx + q_blk_idx == 0): prefetch_first_kv_blk
    {
        const int hq = k.ib("addi", A[0], A[1]);
        when(k.cmpc(0, hq, 0), [&] { descriptors(A[0], init_seq, -1, init_buf, false); });
    }

    // the q-block loop: (done, seq_idx, buf_idx)
    const int  z     = k.c32(0);
    emit::Op * qloop = k.add("stable_mosaic.scf.while", { z, init_seq, init_buf }, { "i32", "i32", "i32" });
    {
        emit::Block * c      = k.begin(qloop, 0, { "i32", "i32", "i32" });
        const int     cu_end = k.load(A[4], { Idx::val(num_seqs) });
        const int     a      = k.cmp(2, q_len_start, cu_end);
        const int     bq     = k.cmp(2, c->args[1], num_seqs);
        const int     run    = k.ib("andi", a, bq);
        const int     nd     = k.cmpc(0, c->args[0], 0);
        const int     go     = k.ib("andi", nd, run);
        k.op0("scf.condition", { go, c->args[0], c->args[1], c->args[2] });
        k.end();
    }
    emit::Block * qb   = k.begin(qloop, 1, { "i32", "i32", "i32" });
    const int     done = qb->args[0], cur_seq = qb->args[1], cur_buf = qb->args[2];
    const int     q_start = k.load(A[4], { Idx::val(cur_seq) });
    const int     s1      = k.ibc("addi", cur_seq, 1);
    const int     q_end   = k.load(A[4], { Idx::val(s1) });
    const int     q_len   = k.ib("subi", q_end, q_start);
    const int     kv_len  = k.load(A[2], { Idx::val(cur_seq) });

    // the kv-block loop: (kv_blk_idx, buf_idx)
    const int  z2     = k.c32(0);
    emit::Op * kvloop = k.add("stable_mosaic.scf.while", { z2, cur_buf }, { "i32", "i32" });
    {
        emit::Block * c  = k.begin(kvloop, 0, { "i32", "i32" });
        const int     lo = k.ibc("muli", c->args[0], NKV);
        const int     go = k.cmp(2, lo, kv_len);
        k.op0("scf.condition", { go, c->args[0], c->args[1] });
        k.end();
    }
    emit::Block * kb_    = k.begin(kvloop, 1, { "i32", "i32" });
    const int     kv_blk = kb_->args[0], buf = kb_->args[1];
    // get_next_prefetch_ids
    const int     nk           = k.ibc("addi", kv_blk, 1);
    const int     nk_lo        = k.ibc("muli", nk, NKV);
    const int     last_kv      = k.cmp(5, nk_lo, kv_len);
    const int     next_kv      = k.sel_ca(last_kv, 0, nk);
    const int     seq_end_here = k.cmp(3, q_end, q_len_end);
    const int     sp1          = k.ibc("addi", cur_seq, 1);
    const int     ns0          = k.select(seq_end_here, sp1, cur_seq);
    const int     ns1          = k.select(last_kv, ns0, cur_seq);
    const int     last_seq     = k.cmp(0, ns1, num_seqs);
    const int     next_seq     = k.sel_ca(last_seq, 0, ns1);
    const int     hp1          = k.ibc("addi", A[0], 1);
    const int     next_heads   = k.select(last_seq, hp1, A[0]);
    const int     b0           = k.cmpc(0, buf, 0);
    const int     next_buf     = k.selc(b0, 1, 0);
    when(k.cmpc(2, next_heads, 1), [&] { descriptors(next_heads, next_seq, next_kv, next_buf, false); });
    descriptors(A[0], cur_seq, kv_blk, buf, true);

    // the waited block as (pages * 128 * kv heads, D), a 32-bit view of it, and its two bf16 halves
    auto strided = [&](const K::Ref & bufs, int64_t start, int64_t step, int & lo, int & hi) {
        std::vector<int> st = { buf };
        k.zeros(st, 4);
        K::Ref           r  = k.slice(bufs, st, { 1, Pb, 128, KVH, D }, 1);
        const int        rs = k.op("tpu.memref_reshape", { r.id }, K::mem({ NKV * KVH, D }, bf, "vmem"));
        const int        bc = k.op("tpu.memref_bitcast", { rs }, K::mem({ NKV * KVH / 2, D }, "i32", "vmem"));
        std::vector<int> ix = k.idxs({ start / 2, 0 });
        int              v;
        if (step / 2 == 1) {
            v = k.vload(bc, ix, { NKV * KVH / 2 / (step / 2), D }, "i32");
        } else {
            std::vector<int> o = { bc };
            o.insert(o.end(), ix.begin(), ix.end());
            v = k.op("tpu.strided_load", o, K::vec({ NKV * KVH / step, D }, "i32"),
                     "strides = array<i32: " + K::s(step / 2) + ", 1>");
        }
        const Dims d   = K::shape(k.type(v));
        const int  c16 = k.c32(16), c16b = k.bcast(c16, d);
        const int  bk = k.ib("shli", v, c16b);
        const int  cm = k.c32(-65536), cmb = k.bcast(cm, d);
        const int  bv = k.ib("andi", v, cmb);
        const int  fk = k.op("tpu.bitcast", { bk }, K::vec(d, "f32"));
        lo            = k.op("arith.truncf", { fk }, K::vec(d, bf));
        const int fv  = k.op("tpu.bitcast", { bv }, K::vec(d, "f32"));
        hi            = k.op("arith.truncf", { fv }, K::vec(d, bf));
    };
    // load_with_init: the initial value where kv_blk_idx is 0, else the ref. A squeezed view's load is shape-cast back
    auto load_with_init = [&](int ref, const Dims & at_, const Dims & ld, const Dims & view, const std::string & init) {
        const int              is0 = k.cmpc(0, kv_blk, 0);
        const int              iv  = k.cf(init);
        const int              ib  = k.bcast(iv, view);
        const std::vector<int> ix  = k.idxs(at_);
        int                    v   = k.vload(ref, ix, ld, "f32");
        if (ld != view) {
            v = k.shape_cast(v, view);
        }
        return k.select(is0, ib, v);
    };
    auto masked_store = [&](int ref, const Dims & at_, const Dims & ld, int val, int start, int end, int64_t group) {
        const Dims             view = K::shape(k.type(val));
        const int              io   = k.iota(view, 0);
        const int              fd   = k.floordiv(io, group);
        const int              sb   = k.bcast(start, view);
        const int              ge   = k.cmp(5, fd, sb);
        const int              eb   = k.bcast(end, view);
        const int              lt   = k.cmp(2, fd, eb);
        const int              m    = k.ib("andi", ge, lt);
        const std::vector<int> ix   = k.idxs(at_);
        const int              old  = k.vload(ref, ix, ld, "f32");
        k.shape_cast(old, view);
        const int        sv = k.shape_cast(val, ld);
        const int        sm = k.op("vector.shape_cast", { m }, K::vec(ld, "i1"));
        std::vector<int> o  = { sv, ref };
        o.insert(o.end(), ix.begin(), ix.end());
        o.push_back(sm);
        k.op0("tpu.vector_store", o, "add = false, operandSegmentSizes = array<i32: 1, 1, 3, 1>, strides = array<i32>");
    };

    auto flash = [&](int q, int kk, int vv, int64_t h, int64_t qh) {
        const int kv_len_start = k.ibc("muli", kv_blk, NKV);
        const int io           = k.iota({ NKV, D }, 0);
        const int rem          = k.ib("subi", kv_len, kv_len_start);
        const int remb         = k.bcast(rem, { NKV, D });
        const int kv_mask      = k.cmp(2, io, remb);
        int       kv2[2]       = { kk, vv };
        for (int & x : kv2) {
            const int f   = k.op("arith.extf", { x }, K::vec({ NKV, D }, "f32"));
            const int zi  = k.c32(0);
            const int zf  = k.op("arith.sitofp", { zi }, "f32");
            const int zb  = k.bcast(zf, { NKV, D });
            const int sel = k.select(kv_mask, f, zb);
            x             = k.op("arith.truncf", { sel }, K::vec({ NKV, D }, bf));
        }
        k.op0("tpu.trace_start", {}, "level = 10 : i32, message = \"nd,md->nm\"");
        const int acc0 = k.dense("0.000000e+00", K::vec({ QG, NKV }, "f32"));
        const int qk0 =
            k.op("tpu.matmul", { q, kv2[0], acc0 }, K::vec({ QG, NKV }, "f32"),
                 "dimension_numbers = #tpu.dot_dimension_numbers<[1], [1], [0], [0], [0, 0, 1, 0], [], []>, "
                 "transpose_lhs = false, transpose_lhs_hint = false, transpose_rhs = false");
        k.op0("tpu.trace_stop", {});
        const int sc = k.cf(scale), scb = k.bcast(sc, { QG, NKV });
        int       qk          = k.fb("mulf", qk0, scb);
        const int ss          = k.ib("subi", q_start, q_len_start);
        const int store_start = k.ibc("maxsi", ss, 0);
        const int se          = k.ib("subi", q_end, q_len_start);
        const int store_end   = k.ibc("minsi", se, QB);
        const int r0          = k.ib("subi", kv_len, q_len);
        const int r1          = k.ib("addi", r0, q_len_start);
        const int r2          = k.ib("subi", r1, q_start);
        const int ri          = k.iota({ QG, NKV }, 0);
        const int rfd         = k.floordiv(ri, G);
        const int r2b         = k.bcast(r2, { QG, NKV });
        const int row_ids     = k.ib("addi", r2b, rfd);
        const int ci          = k.iota({ QG, NKV }, 1);
        const int ksb         = k.bcast(kv_len_start, { QG, NKV });
        const int col_ids     = k.ib("addi", ksb, ci);
        const int causal      = k.cmp(2, row_ids, col_ids);
        const int mv = k.cf("-2.38197633E+38"), zv = k.cf("0.000000e+00");
        const int mvb = k.bcast(mv, { QG, NKV }), zvb = k.bcast(zv, { QG, NKV });
        const int bias    = k.select(causal, mvb, zvb);
        qk                = k.fb("addf", qk, bias);
        const int ninf    = k.dense("0xFF800000", K::vec({ QG }, "f32"));
        const int mred    = k.op("vector.multi_reduction", { qk, ninf }, K::vec({ QG }, "f32"),
                                 "kind = #vector.kind<maximumf>, reduction_dims = array<i64: 1>");
        const int m_curr0 = k.shape_cast(mred, { QG, 1 });
        const int mb      = k.bcast(m_curr0, { QG, NKV });
        const int d0      = k.fb("subf", qk, mb);
        const int s_curr  = k.exp(d0);
        const int acc1    = k.dense("0.000000e+00", K::vec({ QG, D }, "f32"));
        const int qkv =
            k.op("tpu.matmul", { s_curr, kv2[1], acc1 }, K::vec({ QG, D }, "f32"),
                 "dimension_numbers = #tpu.dot_dimension_numbers<[1], [0], [0], [1], [0, 0, 1, 1], [], []>, "
                 "transpose_lhs = false, transpose_lhs_hint = false, transpose_rhs = false");
        const int mc1    = k.shape_cast(m_curr0, { QG, 1 });
        const int m_curr = k.bcast(mc1, { QG, 128 });
        const int zr     = k.dense("0.000000e+00", K::vec({ QG }, "f32"));
        const int lred   = k.op("vector.multi_reduction", { s_curr, zr }, K::vec({ QG }, "f32"),
                                "kind = #vector.kind<add>, reduction_dims = array<i64: 1>");
        const int l0     = k.shape_cast(lred, { QG, 1 });
        const int l1     = k.shape_cast(l0, { QG, 1 });
        const int l_curr = k.bcast(l1, { QG, 128 });
        const int m_prev = load_with_init(A[15], { h, 0, 0 }, { 1, QG, 128 }, { QG, 128 }, "0xFF800000");
        const int l_prev = load_with_init(A[14], { h, 0, 0 }, { 1, QG, 128 }, { QG, 128 }, "0.000000e+00");
        const int m_next = k.fb("maximumf", m_prev, m_curr);
        masked_store(A[15], { h, 0, 0 }, { 1, QG, 128 }, m_next, store_start, store_end, G);
        const int a0      = k.fb("subf", m_prev, m_next);
        const int alpha   = k.exp(a0);
        const int b0_     = k.fb("subf", m_curr, m_next);
        const int beta    = k.exp(b0_);
        const int l_alpha = k.fb("mulf", alpha, l_prev);
        const int bl      = k.fb("mulf", beta, l_curr);
        const int l_next  = k.fb("addf", l_alpha, bl);
        const int z0 = k.cf("0.000000e+00"), z0b = k.bcast(z0, { QG, 128 });
        const int iz = k.op("arith.cmpf", { l_next, z0b }, K::vec({ QG, 128 }, "i1"), k.fm + ", predicate = 1 : i64");
        const int o1 = k.cf("1.000000e+00"), o1b = k.bcast(o1, { QG, 128 });
        const int l_safe = k.select(iz, o1b, l_next);
        masked_store(A[14], { h, 0, 0 }, { 1, QG, 128 }, l_safe, store_start, store_end, G);
        const int oc     = load_with_init(A[16], { 0, qh, 0 }, { QB, G, D }, { QB, G, D }, "0.000000e+00");
        const int o_curr = k.shape_cast(oc, { QG, D });
        // broadcast_to_shape: the 128-lane m/l values repeated to the head dim (a no-op at 128). Unchecked on a chip
        auto      widen  = [&](int v) {
            if (D == 128) {
                return v;
            }
            return k.op("tpu.concatenate", std::vector<int>(D / 128, v), K::vec({ QG, D }, "f32"),
                        "dimension = 1 : i32");
        };
        const int la = widen(l_alpha), bt = widen(beta), ls = widen(l_safe);
        const int x0   = k.fb("mulf", la, o_curr);
        const int x1   = k.fb("mulf", bt, qkv);
        const int x2   = k.fb("addf", x0, x1);
        const int out  = k.fb("divf", x2, ls);
        const int out3 = k.shape_cast(out, { QB, G, D });
        masked_store(A[16], { 0, qh, 0 }, { QB, G, D }, out3, store_start, store_end, 1);
    };

    for (int64_t chunk = 0; chunk < KVH; chunk += 2) {
        int k_even, k_odd, v_even, v_odd;
        strided(kb, chunk, KVH, k_even, k_odd);
        strided(vb, chunk, KVH, v_even, v_odd);
        for (int step = 0; step < 2; step++) {
            const int64_t          h = chunk + step, qh = h * G;
            const std::vector<int> ix = k.idxs({ 0, qh, 0 });
            int                    ql = k.vload(A[7], ix, { QB, G, D }, bf);
            if (G % 2) {
                ql = k.op("arith.extf", { ql },
                          K::vec({ QB, G, D }, "f32"));  // fold_on_2nd_minor: an odd row count folds as f32
            }
            const int q = k.shape_cast(ql, { QG, D });
            flash(q, step ? k_odd : k_even, step ? v_odd : v_even, h, qh);
        }
    }
    const int nkv = k.ibc("addi", kv_blk, 1);
    k.op0("scf.yield", { nkv, next_buf });
    k.end();

    // the q block's end
    const int le   = k.cmp(3, q_end, q_len_end);
    const int sp   = k.ibc("addi", cur_seq, 1);
    const int nseq = k.select(le, sp, cur_seq);
    const int lt   = k.cmp(2, q_end, q_len_end);
    const int nd   = k.sel_ac(lt, done, 1);
    k.op0("scf.yield", { nd, nseq, kvloop->results[1] });
    k.end();

    // reset seq_idx for the next heads block when out of sequences. O_ref = acc_ref as bf16
    const int ok = k.cmp(2, qloop->results[1], num_seqs);
    const int s0 = k.sel_ac(ok, qloop->results[1], 0);
    const int i0 = k.cidx(0);
    k.op("memref.load", { A[5], i0 }, "i32");
    k.op0("memref.store", { s0, A[5], i0 });
    const int i1 = k.cidx(1);
    k.op("memref.load", { A[5], i1 }, "i32");
    k.op0("memref.store", { qloop->results[2], A[5], i1 });
    const std::vector<int> ia  = k.idxs({ 0, 0, 0 });
    const int              acc = k.vload(A[16], ia, { QB, H, D }, "f32");
    const int              o16 = k.op("arith.truncf", { acc }, K::vec({ QB, H, D }, bf));
    const std::vector<int> io  = k.idxs({ 0, 0, 0 });
    k.vload(A[10], io, { QB, H, D }, bf);
    k.op0("tpu.vector_store", { o16, A[10], io[0], io[1], io[2] },
          "add = false, operandSegmentSizes = array<i32: 1, 1, 3, 0>, strides = array<i32>");
    k.op0("func.return", {});
    k.end();

    // the index maps of q's and o's blocks: (q block, heads block, 0)
    const std::string s1t = K::mem({ sh.N }, "i32", "smem"), spt = K::mem({ sh.N, sh.P }, "i32", "smem"),
                      cut = K::mem({ sh.decode ? sh.N + 1 : 2 }, "i32", "smem"), s2t = K::mem({ 2 }, "i32", "smem"),
                      n1t = K::mem({ 1 }, "i32", "smem");
    for (const char * name : { "transform_0", "transform_3" }) {
        std::vector<std::string> ta  = { "i32", "i32", s1t, spt, cut, s2t, n1t };
        std::string              tft = "(";
        for (size_t i = 0; i < ta.size(); i++) {
            tft += (i ? ", " : "") + ta[i];
        }
        tft += ") -> (i32, i32, i32)";
        emit::Op * t =
            k.add("stable_mosaic.func.func", {}, {}, "function_type = " + tft + ", sym_name = \"" + name + "\"");
        emit::Block * tb = k.begin(t, 0, ta);
        const int     c0 = k.c32(0);
        k.c32(0);
        k.op0("func.return", { tb->args[1], tb->args[0], c0 });
        k.end();
    }
    std::string o = "module attributes {stable_mosaic.version = 17 : i64} {\n" + k.print(top, 2) + "}\n";
    return o;
}

}  // namespace rpa
