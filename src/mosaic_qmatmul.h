// mosaic_qmatmul.h: qmatmul.py's q4p, q4a and i8p kernels as kernel files' text, written in C++ with no JAX.
//
// The same text kernel_file.py gets from JAX's Pallas lowering (stable_mosaic version 17, serialization format 1),
// verified against Pallas lowering at stable_mosaic v17: libtpu accepts the Mosaic body as text, so
// the translator splices this where it read a kernel file. All share the scale planes' unpacking and the accumulator.
// q4p dots two nibble halves, q4a the same less a per-block offset, i8p one signed byte per value. What varies is the
// rows T, the tiles (tk, tn) and the grid, (cdiv(N, tn), K / tk).
#pragma once
#include <algorithm>
#include <cstdint>
#include <map>
#include <string>

namespace mosaic {

static std::string b64(const std::string & s) {
    static const char * a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string         o;
    for (size_t i = 0; i < s.size(); i += 3) {
        uint32_t v = (uint8_t) s[i] << 16 | (i + 1 < s.size() ? (uint8_t) s[i + 1] << 8 : 0) |
                     (i + 2 < s.size() ? (uint8_t) s[i + 2] : 0);
        o += a[v >> 18 & 63];
        o += a[v >> 12 & 63];
        o += i + 1 < s.size() ? a[v >> 6 & 63] : '=';
        o += i + 2 < s.size() ? a[v & 63] : '=';
    }
    return o;
}

// ${name} in t replaced by v[name]
static std::string fill(std::string t, const std::map<std::string, std::string> & v) {
    for (size_t p; (p = t.find("${")) != std::string::npos;) {
        size_t e = t.find('}', p);
        t.replace(p, e + 1 - p, v.at(t.substr(p + 2, e - p - 2)));
    }
    return t;
}

// qmatmul.py's q4p_tiles (i8p takes tk at most 512)
static void q4p_tiles(int64_t K, int64_t N, int64_t & tk, int64_t & tn) {
    tk = 0;
    for (int64_t t : { 1024, 512, 256, 128, 64 }) {
        if (!tk && K % t == 0) {
            tk = t;
        }
    }
    tn = N;
    for (int64_t t = std::min<int64_t>(N, 2048) / 128 * 128; t > 0; t -= 128) {
        if (N % t == 0) {
            tn = t;
            break;
        }
    }
    if (tn < 512 && N > 2048) {
        tn = 2048;
    }
}

// zero the accumulator at the first K tile, then the scales' 4 byte planes (rows S0..S3 of the slab) into f32 %31
static const char * HEAD = R"(module attributes {stable_mosaic.version = 17 : i64} {
  "stable_mosaic.func.func"() ({
  ^bb0(%arg0: i32, %arg1: i32, %arg2: ${X}, %arg3: ${W}, %arg4: ${O}, %arg5: ${O}):
    %0 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %1 = "stable_mosaic.arith.cmpi"(%arg1, %0) {predicate = 0 : i64} : (i32, i32) -> i1
    %2 = "stable_mosaic.arith.extui"(%1) : (i1) -> i32
    %3 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %4 = "stable_mosaic.arith.cmpi"(%2, %3) {predicate = 1 : i64} : (i32, i32) -> i1
    "stable_mosaic.scf.if"(%4) ({
      %${E0} = "stable_mosaic.arith.constant"() {value = 0.000000e+00 : f32} : () -> f32
      %${E1} = "stable_mosaic.vector.broadcast"(%${E0}) : (f32) -> ${ACC}
      %${E2} = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %${E3} = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
${ZERO}
      "stable_mosaic.scf.yield"() : () -> ()
    }, {
      "stable_mosaic.scf.yield"() : () -> ()
    }) : (i1) -> ()
    %5 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %6 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %7 = "stable_mosaic.vector.load"(%arg3, %5, %6) : (${W}, index, index) -> vector<${R}x${TN}xi8>
    %8 = "stable_mosaic.arith.extui"(%7) : (vector<${R}x${TN}xi8>) -> ${BLK}
    %9 = "stable_mosaic.vector.extract_strided_slice"(%8) {offsets = [${S0}, 0], sizes = [${NB}, ${TN}], strides = [1, 1]} : (${BLK}) -> ${SI}
    %10 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %11 = "stable_mosaic.vector.broadcast"(%10) : (i32) -> ${SI}
    %12 = "stable_mosaic.arith.shli"(%9, %11) {overflowFlags = #arith.overflow<none>} : (${SI}, ${SI}) -> ${SI}
    %13 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %14 = "stable_mosaic.vector.broadcast"(%13) : (i32) -> ${SI}
    %15 = "stable_mosaic.arith.addi"(%14, %12) {overflowFlags = #arith.overflow<none>} : (${SI}, ${SI}) -> ${SI}
    %16 = "stable_mosaic.vector.extract_strided_slice"(%8) {offsets = [${S1}, 0], sizes = [${NB}, ${TN}], strides = [1, 1]} : (${BLK}) -> ${SI}
    %17 = "stable_mosaic.arith.constant"() {value = 8 : i32} : () -> i32
    %18 = "stable_mosaic.vector.broadcast"(%17) : (i32) -> ${SI}
    %19 = "stable_mosaic.arith.shli"(%16, %18) {overflowFlags = #arith.overflow<none>} : (${SI}, ${SI}) -> ${SI}
    %20 = "stable_mosaic.arith.addi"(%15, %19) {overflowFlags = #arith.overflow<none>} : (${SI}, ${SI}) -> ${SI}
    %21 = "stable_mosaic.vector.extract_strided_slice"(%8) {offsets = [${S2}, 0], sizes = [${NB}, ${TN}], strides = [1, 1]} : (${BLK}) -> ${SI}
    %22 = "stable_mosaic.arith.constant"() {value = 16 : i32} : () -> i32
    %23 = "stable_mosaic.vector.broadcast"(%22) : (i32) -> ${SI}
    %24 = "stable_mosaic.arith.shli"(%21, %23) {overflowFlags = #arith.overflow<none>} : (${SI}, ${SI}) -> ${SI}
    %25 = "stable_mosaic.arith.addi"(%20, %24) {overflowFlags = #arith.overflow<none>} : (${SI}, ${SI}) -> ${SI}
    %26 = "stable_mosaic.vector.extract_strided_slice"(%8) {offsets = [${S3}, 0], sizes = [${NB}, ${TN}], strides = [1, 1]} : (${BLK}) -> ${SI}
    %27 = "stable_mosaic.arith.constant"() {value = 24 : i32} : () -> i32
    %28 = "stable_mosaic.vector.broadcast"(%27) : (i32) -> ${SI}
    %29 = "stable_mosaic.arith.shli"(%26, %28) {overflowFlags = #arith.overflow<none>} : (${SI}, ${SI}) -> ${SI}
    %30 = "stable_mosaic.arith.addi"(%25, %29) {overflowFlags = #arith.overflow<none>} : (${SI}, ${SI}) -> ${SI}
    %31 = "stable_mosaic.tpu.bitcast"(%30) : (${SI}) -> ${SF}
)";

// Same as HEAD but for i8p's 2-byte-plane bf16 scales (S0 = bits 16..23, S1 = bits 24..31 -> f32 %31)
static const char * HEAD_BF16 = R"(module attributes {stable_mosaic.version = 17 : i64} {
  "stable_mosaic.func.func"() ({
  ^bb0(%arg0: i32, %arg1: i32, %arg2: ${X}, %arg3: ${W}, %arg4: ${O}, %arg5: ${O}):
    %0 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %1 = "stable_mosaic.arith.cmpi"(%arg1, %0) {predicate = 0 : i64} : (i32, i32) -> i1
    %2 = "stable_mosaic.arith.extui"(%1) : (i1) -> i32
    %3 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %4 = "stable_mosaic.arith.cmpi"(%2, %3) {predicate = 1 : i64} : (i32, i32) -> i1
    "stable_mosaic.scf.if"(%4) ({
      %${E0} = "stable_mosaic.arith.constant"() {value = 0.000000e+00 : f32} : () -> f32
      %${E1} = "stable_mosaic.vector.broadcast"(%${E0}) : (f32) -> ${ACC}
      %${E2} = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %${E3} = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
${ZERO}
      "stable_mosaic.scf.yield"() : () -> ()
    }, {
      "stable_mosaic.scf.yield"() : () -> ()
    }) : (i1) -> ()
    %5 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %6 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %7 = "stable_mosaic.vector.load"(%arg3, %5, %6) : (${W}, index, index) -> vector<${R}x${TN}xi8>
    %8 = "stable_mosaic.arith.extui"(%7) : (vector<${R}x${TN}xi8>) -> ${BLK}
    %9 = "stable_mosaic.vector.extract_strided_slice"(%8) {offsets = [${S0}, 0], sizes = [${NB}, ${TN}], strides = [1, 1]} : (${BLK}) -> ${SI}
    %10 = "stable_mosaic.arith.constant"() {value = 16 : i32} : () -> i32
    %11 = "stable_mosaic.vector.broadcast"(%10) : (i32) -> ${SI}
    %12 = "stable_mosaic.arith.shli"(%9, %11) {overflowFlags = #arith.overflow<none>} : (${SI}, ${SI}) -> ${SI}
    %13 = "stable_mosaic.vector.extract_strided_slice"(%8) {offsets = [${S1}, 0], sizes = [${NB}, ${TN}], strides = [1, 1]} : (${BLK}) -> ${SI}
    %14 = "stable_mosaic.arith.constant"() {value = 24 : i32} : () -> i32
    %15 = "stable_mosaic.vector.broadcast"(%14) : (i32) -> ${SI}
    %16 = "stable_mosaic.arith.shli"(%13, %15) {overflowFlags = #arith.overflow<none>} : (${SI}, ${SI}) -> ${SI}
    %17 = "stable_mosaic.arith.addi"(%12, %16) {overflowFlags = #arith.overflow<none>} : (${SI}, ${SI}) -> ${SI}
    %31 = "stable_mosaic.tpu.bitcast"(%17) : (${SI}) -> ${SF}
)";

// the accumulator's zeroing store as the JAX that lowered q4p and i8p wrote it, and as the one that lowered q4a does
// (a load and two no-op shape_casts before the store)
static const char * ZERO_STORE =
    R"(      %${E4} = "stable_mosaic.vector.load"(%arg5, %${E2}, %${E3}) : (${O}, index, index) -> ${ACC}
      "stable_mosaic.tpu.vector_store"(%${E1}, %arg5, %${E2}, %${E3}) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (${ACC}, ${O}, index, index) -> ())";
static const char * ZERO_CAST_STORE =
    R"(      %${E4} = "stable_mosaic.vector.load"(%arg5, %${E2}, %${E3}) : (${O}, index, index) -> ${ACC}
      %${E5} = "stable_mosaic.vector.shape_cast"(%${E4}) : (${ACC}) -> ${ACC}
      %${E6} = "stable_mosaic.vector.shape_cast"(%${E1}) : (${ACC}) -> ${ACC}
      "stable_mosaic.tpu.vector_store"(%${E6}, %arg5, %${E2}, %${E3}) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (${ACC}, ${O}, index, index) -> ())";

// at the last K tile the accumulator to the output. Then the grid's three index maps
static const char * TAIL = R"(    %${T0} = "stable_mosaic.arith.constant"() {value = ${LAST} : i32} : () -> i32
    %${T1} = "stable_mosaic.arith.cmpi"(%arg1, %${T0}) {predicate = 0 : i64} : (i32, i32) -> i1
    %${T2} = "stable_mosaic.arith.extui"(%${T1}) : (i1) -> i32
    %${T3} = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %${T4} = "stable_mosaic.arith.cmpi"(%${T2}, %${T3}) {predicate = 1 : i64} : (i32, i32) -> i1
    "stable_mosaic.scf.if"(%${T4}) ({
      %${E0} = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %${E1} = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %${E2} = "stable_mosaic.vector.load"(%arg5, %${E0}, %${E1}) : (${O}, index, index) -> ${ACC}
      %${E3} = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %${E4} = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
      %${E5} = "stable_mosaic.vector.load"(%arg4, %${E3}, %${E4}) : (${O}, index, index) -> ${ACC}
      "stable_mosaic.tpu.vector_store"(%${E2}, %arg4, %${E3}, %${E4}) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (${ACC}, ${O}, index, index) -> ()
      "stable_mosaic.scf.yield"() : () -> ()
    }, {
      "stable_mosaic.scf.yield"() : () -> ()
    }) : (i1) -> ()
    "stable_mosaic.func.return"() : () -> ()
  }) {dimension_semantics = [#tpu.dimension_semantics<parallel>, #tpu.dimension_semantics<arbitrary>], function_type = (i32, i32, ${X}, ${W}, ${O}, ${O}) -> (), iteration_bounds = array<i64: ${NN}, ${NK}>, scalar_prefetch = 0 : i64, scratch_operands = 1 : i64, sym_name = "${SYM}", tpu.core_type = #tpu.core_type<tc>, window_params = [{transform_indices = @transform_0, window_bounds = array<i64: ${T}, ${TK}>}, {transform_indices = @transform_1, window_bounds = array<i64: ${R}, ${TN}>}, {transform_indices = @transform_2, window_bounds = array<i64: ${T}, ${TN}>}]} : () -> ()
  "stable_mosaic.func.func"() ({
  ^bb0(%arg0: i32, %arg1: i32):
    %0 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %1 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    "stable_mosaic.func.return"(%0, %arg1) : (i32, i32) -> ()
  }) {function_type = (i32, i32) -> (i32, i32), sym_name = "transform_0"} : () -> ()
  "stable_mosaic.func.func"() ({
  ^bb0(%arg0: i32, %arg1: i32):
    %0 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    "stable_mosaic.func.return"(%arg1, %arg0) : (i32, i32) -> ()
  }) {function_type = (i32, i32) -> (i32, i32), sym_name = "transform_1"} : () -> ()
  "stable_mosaic.func.func"() ({
  ^bb0(%arg0: i32, %arg1: i32):
    %0 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %1 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    "stable_mosaic.func.return"(%0, %arg0) : (i32, i32) -> ()
  }) {function_type = (i32, i32) -> (i32, i32), sym_name = "transform_2"} : () -> ()
}
)";

// q4p: the activations, the low nibbles ((blk[:h] & 15) - 8) and the high ((blk[:h] >> 4) - 8) with their halves of
// the scales and of the activations, then a pass each
static const char * Q4P_MID = R"(    %32 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %33 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %34 = "stable_mosaic.vector.load"(%arg2, %32, %33) : (${X}, index, index) -> ${XV}
    %35 = "stable_mosaic.vector.extract_strided_slice"(%8) {offsets = [0, 0], sizes = [${H}, ${TN}], strides = [1, 1]} : (${BLK}) -> ${HI}
    %36 = "stable_mosaic.arith.constant"() {value = 15 : i32} : () -> i32
    %37 = "stable_mosaic.vector.broadcast"(%36) : (i32) -> ${HI}
    %38 = "stable_mosaic.arith.andi"(%35, %37) : (${HI}, ${HI}) -> ${HI}
    %39 = "stable_mosaic.arith.constant"() {value = 8 : i32} : () -> i32
    %40 = "stable_mosaic.vector.broadcast"(%39) : (i32) -> ${HI}
    %41 = "stable_mosaic.arith.subi"(%38, %40) {overflowFlags = #arith.overflow<none>} : (${HI}, ${HI}) -> ${HI}
    %42 = "stable_mosaic.vector.extract_strided_slice"(%31) {offsets = [0, 0], sizes = [${NB2}, ${TN}], strides = [1, 1]} : (${SF}) -> ${SH}
    %43 = "stable_mosaic.vector.extract_strided_slice"(%34) {offsets = [0, 0], sizes = [${T}, ${H}], strides = [1, 1]} : (${XV}) -> ${XH}
    %44 = "stable_mosaic.vector.extract_strided_slice"(%8) {offsets = [0, 0], sizes = [${H}, ${TN}], strides = [1, 1]} : (${BLK}) -> ${HI}
    %45 = "stable_mosaic.arith.constant"() {value = 4 : i32} : () -> i32
    %46 = "stable_mosaic.vector.broadcast"(%45) : (i32) -> ${HI}
    %47 = "stable_mosaic.arith.shrsi"(%44, %46) : (${HI}, ${HI}) -> ${HI}
    %48 = "stable_mosaic.arith.constant"() {value = 8 : i32} : () -> i32
    %49 = "stable_mosaic.vector.broadcast"(%48) : (i32) -> ${HI}
    %50 = "stable_mosaic.arith.subi"(%47, %49) {overflowFlags = #arith.overflow<none>} : (${HI}, ${HI}) -> ${HI}
    %51 = "stable_mosaic.vector.extract_strided_slice"(%31) {offsets = [${NB2}, 0], sizes = [${NB2}, ${TN}], strides = [1, 1]} : (${SF}) -> ${SH}
    %52 = "stable_mosaic.vector.extract_strided_slice"(%34) {offsets = [0, ${H}], sizes = [${T}, ${H}], strides = [1, 1]} : (${XV}) -> ${XH}
${PASS_LO}
${PASS_HI}
)";

// one nibble half's dequantize and dot into the accumulator: ${a} its values, ${b} its scales, ${c} its activations,
// ${n0} its first SSA number
static const char * Q4P_PASS = R"(    %${n0} = "stable_mosaic.arith.sitofp"(%${a}) : (${HI}) -> ${HF}
    %${n1} = "stable_mosaic.vector.shape_cast"(%${n0}) : (${HF}) -> ${G3}
    %${n2} = "stable_mosaic.vector.shape_cast"(%${b}) : (${SH}) -> ${G1}
    %${n3} = "stable_mosaic.vector.broadcast"(%${n2}) : (${G1}) -> ${G3}
    %${n4} = "stable_mosaic.arith.mulf"(%${n1}, %${n3}) {fastmath = #arith.fastmath<none>} : (${G3}, ${G3}) -> ${G3}
    %${n5} = "stable_mosaic.vector.shape_cast"(%${n4}) : (${G3}) -> ${HF}
    %${n6} = "stable_mosaic.arith.truncf"(%${n5}) : (${HF}) -> ${HB}
    %${n7} = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %${n8} = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %${n9} = "stable_mosaic.vector.load"(%arg5, %${n7}, %${n8}) : (${O}, index, index) -> ${ACC}
    %${n10} = "stable_mosaic.arith.constant"() {value = dense<0.000000e+00> : ${ACC}} : () -> ${ACC}
    %${n11} = "stable_mosaic.tpu.matmul"(%${c}, %${n6}, %${n10}) {dimension_numbers = #tpu.dot_dimension_numbers<[1], [0], [0], [1], [0, 0, 1, 1], [], []>, transpose_lhs = false, transpose_lhs_hint = false, transpose_rhs = false} : (${XH}, ${HB}, ${ACC}) -> ${ACC}
    %${n12} = "stable_mosaic.arith.addf"(%${n9}, %${n11}) {fastmath = #arith.fastmath<none>} : (${ACC}, ${ACC}) -> ${ACC}
    %${n13} = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %${n14} = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %${n15} = "stable_mosaic.vector.load"(%arg5, %${n13}, %${n14}) : (${O}, index, index) -> ${ACC}
    "stable_mosaic.tpu.vector_store"(%${n12}, %arg5, %${n13}, %${n14}) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (${ACC}, ${O}, index, index) -> ())";

// i8p: the bytes back to signed values ((blk[:tk] ^ 128) - 128), times their block's scale, then one dot
static const char * I8P_MID =
    R"(    %32 = "stable_mosaic.vector.extract_strided_slice"(%8) {offsets = [0, 0], sizes = [${TK}, ${TN}], strides = [1, 1]} : (${BLK}) -> ${HI}
    %33 = "stable_mosaic.arith.constant"() {value = 128 : i32} : () -> i32
    %34 = "stable_mosaic.vector.broadcast"(%33) : (i32) -> ${HI}
    %35 = "stable_mosaic.arith.xori"(%32, %34) : (${HI}, ${HI}) -> ${HI}
    %36 = "stable_mosaic.arith.constant"() {value = 128 : i32} : () -> i32
    %37 = "stable_mosaic.vector.broadcast"(%36) : (i32) -> ${HI}
    %38 = "stable_mosaic.arith.subi"(%35, %37) {overflowFlags = #arith.overflow<none>} : (${HI}, ${HI}) -> ${HI}
    %39 = "stable_mosaic.arith.sitofp"(%38) : (${HI}) -> ${HF}
    %40 = "stable_mosaic.vector.shape_cast"(%39) : (${HF}) -> ${G3}
    %41 = "stable_mosaic.vector.shape_cast"(%31) : (${SF}) -> ${G1}
    %42 = "stable_mosaic.vector.broadcast"(%41) : (${G1}) -> ${G3}
    %43 = "stable_mosaic.arith.mulf"(%40, %42) {fastmath = #arith.fastmath<none>} : (${G3}, ${G3}) -> ${G3}
    %44 = "stable_mosaic.vector.shape_cast"(%43) : (${G3}) -> ${HF}
    %45 = "stable_mosaic.arith.truncf"(%44) : (${HF}) -> ${HB}
    %46 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %47 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %48 = "stable_mosaic.vector.load"(%arg5, %46, %47) : (${O}, index, index) -> ${ACC}
    %49 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %50 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %51 = "stable_mosaic.vector.load"(%arg2, %49, %50) : (${X}, index, index) -> ${XV}
    %52 = "stable_mosaic.arith.constant"() {value = dense<0.000000e+00> : ${ACC}} : () -> ${ACC}
    %53 = "stable_mosaic.tpu.matmul"(%51, %45, %52) {dimension_numbers = #tpu.dot_dimension_numbers<[1], [0], [0], [1], [0, 0, 1, 1], [], []>, transpose_lhs = false, transpose_lhs_hint = false, transpose_rhs = false} : (${XV}, ${HB}, ${ACC}) -> ${ACC}
    %54 = "stable_mosaic.arith.addf"(%48, %53) {fastmath = #arith.fastmath<none>} : (${ACC}, ${ACC}) -> ${ACC}
    %55 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %56 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %57 = "stable_mosaic.vector.load"(%arg5, %55, %56) : (${O}, index, index) -> ${ACC}
    "stable_mosaic.tpu.vector_store"(%54, %arg5, %55, %56) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (${ACC}, ${O}, index, index) -> ()
)";

// q4a: the offsets' 4 byte planes (S4..S7) into f32 %54, as the scales' into %31. The activations, the low nibbles
// (blk[:h] & 15) and the high (blk[:h] >> 4) with their halves of the scales, the offsets and the activations. A pass each
static const char * Q4A_MID =
    R"(    %32 = "stable_mosaic.vector.extract_strided_slice"(%8) {offsets = [${S4}, 0], sizes = [${NB}, ${TN}], strides = [1, 1]} : (${BLK}) -> ${SI}
    %33 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %34 = "stable_mosaic.vector.broadcast"(%33) : (i32) -> ${SI}
    %35 = "stable_mosaic.arith.shli"(%32, %34) {overflowFlags = #arith.overflow<none>} : (${SI}, ${SI}) -> ${SI}
    %36 = "stable_mosaic.arith.constant"() {value = 0 : i32} : () -> i32
    %37 = "stable_mosaic.vector.broadcast"(%36) : (i32) -> ${SI}
    %38 = "stable_mosaic.arith.addi"(%37, %35) {overflowFlags = #arith.overflow<none>} : (${SI}, ${SI}) -> ${SI}
    %39 = "stable_mosaic.vector.extract_strided_slice"(%8) {offsets = [${S5}, 0], sizes = [${NB}, ${TN}], strides = [1, 1]} : (${BLK}) -> ${SI}
    %40 = "stable_mosaic.arith.constant"() {value = 8 : i32} : () -> i32
    %41 = "stable_mosaic.vector.broadcast"(%40) : (i32) -> ${SI}
    %42 = "stable_mosaic.arith.shli"(%39, %41) {overflowFlags = #arith.overflow<none>} : (${SI}, ${SI}) -> ${SI}
    %43 = "stable_mosaic.arith.addi"(%38, %42) {overflowFlags = #arith.overflow<none>} : (${SI}, ${SI}) -> ${SI}
    %44 = "stable_mosaic.vector.extract_strided_slice"(%8) {offsets = [${S6}, 0], sizes = [${NB}, ${TN}], strides = [1, 1]} : (${BLK}) -> ${SI}
    %45 = "stable_mosaic.arith.constant"() {value = 16 : i32} : () -> i32
    %46 = "stable_mosaic.vector.broadcast"(%45) : (i32) -> ${SI}
    %47 = "stable_mosaic.arith.shli"(%44, %46) {overflowFlags = #arith.overflow<none>} : (${SI}, ${SI}) -> ${SI}
    %48 = "stable_mosaic.arith.addi"(%43, %47) {overflowFlags = #arith.overflow<none>} : (${SI}, ${SI}) -> ${SI}
    %49 = "stable_mosaic.vector.extract_strided_slice"(%8) {offsets = [${S7}, 0], sizes = [${NB}, ${TN}], strides = [1, 1]} : (${BLK}) -> ${SI}
    %50 = "stable_mosaic.arith.constant"() {value = 24 : i32} : () -> i32
    %51 = "stable_mosaic.vector.broadcast"(%50) : (i32) -> ${SI}
    %52 = "stable_mosaic.arith.shli"(%49, %51) {overflowFlags = #arith.overflow<none>} : (${SI}, ${SI}) -> ${SI}
    %53 = "stable_mosaic.arith.addi"(%48, %52) {overflowFlags = #arith.overflow<none>} : (${SI}, ${SI}) -> ${SI}
    %54 = "stable_mosaic.tpu.bitcast"(%53) : (${SI}) -> ${SF}
    %55 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %56 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %57 = "stable_mosaic.vector.load"(%arg2, %55, %56) : (${X}, index, index) -> ${XV}
    %58 = "stable_mosaic.vector.extract_strided_slice"(%8) {offsets = [0, 0], sizes = [${H}, ${TN}], strides = [1, 1]} : (${BLK}) -> ${HI}
    %59 = "stable_mosaic.arith.constant"() {value = 15 : i32} : () -> i32
    %60 = "stable_mosaic.vector.broadcast"(%59) : (i32) -> ${HI}
    %61 = "stable_mosaic.arith.andi"(%58, %60) : (${HI}, ${HI}) -> ${HI}
    %62 = "stable_mosaic.vector.extract_strided_slice"(%31) {offsets = [0, 0], sizes = [${NB2}, ${TN}], strides = [1, 1]} : (${SF}) -> ${SH}
    %63 = "stable_mosaic.vector.extract_strided_slice"(%54) {offsets = [0, 0], sizes = [${NB2}, ${TN}], strides = [1, 1]} : (${SF}) -> ${SH}
    %64 = "stable_mosaic.vector.extract_strided_slice"(%57) {offsets = [0, 0], sizes = [${T}, ${H}], strides = [1, 1]} : (${XV}) -> ${XH}
    %65 = "stable_mosaic.vector.extract_strided_slice"(%8) {offsets = [0, 0], sizes = [${H}, ${TN}], strides = [1, 1]} : (${BLK}) -> ${HI}
    %66 = "stable_mosaic.arith.constant"() {value = 4 : i32} : () -> i32
    %67 = "stable_mosaic.vector.broadcast"(%66) : (i32) -> ${HI}
    %68 = "stable_mosaic.arith.shrsi"(%65, %67) : (${HI}, ${HI}) -> ${HI}
    %69 = "stable_mosaic.vector.extract_strided_slice"(%31) {offsets = [${NB2}, 0], sizes = [${NB2}, ${TN}], strides = [1, 1]} : (${SF}) -> ${SH}
    %70 = "stable_mosaic.vector.extract_strided_slice"(%54) {offsets = [${NB2}, 0], sizes = [${NB2}, ${TN}], strides = [1, 1]} : (${SF}) -> ${SH}
    %71 = "stable_mosaic.vector.extract_strided_slice"(%57) {offsets = [0, ${H}], sizes = [${T}, ${H}], strides = [1, 1]} : (${XV}) -> ${XH}
${PASS_LO}
${PASS_HI}
)";

// one q4a nibble half: scale times value less offset, rounded to bf16, dotted into the accumulator. ${a} its values,
// ${b} its scales, ${o} its offsets, ${c} its activations, ${n0} its first SSA number
static const char * Q4A_PASS = R"(    %${n0} = "stable_mosaic.arith.sitofp"(%${a}) : (${HI}) -> ${HF}
    %${n1} = "stable_mosaic.vector.shape_cast"(%${n0}) : (${HF}) -> ${G3}
    %${n2} = "stable_mosaic.vector.shape_cast"(%${b}) : (${SH}) -> ${G1}
    %${n3} = "stable_mosaic.vector.broadcast"(%${n2}) : (${G1}) -> ${G3}
    %${n4} = "stable_mosaic.arith.mulf"(%${n1}, %${n3}) {fastmath = #arith.fastmath<none>} : (${G3}, ${G3}) -> ${G3}
    %${n5} = "stable_mosaic.vector.shape_cast"(%${o}) : (${SH}) -> ${G1}
    %${n6} = "stable_mosaic.vector.broadcast"(%${n5}) : (${G1}) -> ${G3}
    %${n7} = "stable_mosaic.arith.subf"(%${n4}, %${n6}) {fastmath = #arith.fastmath<none>} : (${G3}, ${G3}) -> ${G3}
    %${n8} = "stable_mosaic.vector.shape_cast"(%${n7}) : (${G3}) -> ${HF}
    %${n9} = "stable_mosaic.arith.truncf"(%${n8}) : (${HF}) -> ${HB}
    %${n10} = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %${n11} = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %${n12} = "stable_mosaic.vector.load"(%arg5, %${n10}, %${n11}) : (${O}, index, index) -> ${ACC}
    %${n13} = "stable_mosaic.arith.constant"() {value = dense<0.000000e+00> : ${ACC}} : () -> ${ACC}
    %${n14} = "stable_mosaic.tpu.matmul"(%${c}, %${n9}, %${n13}) {dimension_numbers = #tpu.dot_dimension_numbers<[1], [0], [0], [1], [0, 0, 1, 1], [], []>, transpose_lhs = false, transpose_lhs_hint = false, transpose_rhs = false} : (${XH}, ${HB}, ${ACC}) -> ${ACC}
    %${n15} = "stable_mosaic.arith.addf"(%${n12}, %${n14}) {fastmath = #arith.fastmath<none>} : (${ACC}, ${ACC}) -> ${ACC}
    %${n16} = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %${n17} = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %${n18} = "stable_mosaic.vector.load"(%arg5, %${n16}, %${n17}) : (${O}, index, index) -> ${ACC}
    %${n19} = "stable_mosaic.vector.shape_cast"(%${n18}) : (${ACC}) -> ${ACC}
    %${n20} = "stable_mosaic.vector.shape_cast"(%${n15}) : (${ACC}) -> ${ACC}
    "stable_mosaic.tpu.vector_store"(%${n20}, %arg5, %${n16}, %${n17}) {add = false, operandSegmentSizes = array<i32: 1, 1, 2, 0>, strides = array<i32>} : (${ACC}, ${O}, index, index) -> ())";

// q2p: four 2-bit quarters per byte ((b >> (2*q)) & 3) - 1 (exact GGML Q2_0), 64 weights per f32 scale, 4 passes
static const char * Q2P_MID = R"(    %32 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %33 = "stable_mosaic.arith.constant"() {value = 0 : index} : () -> index
    %34 = "stable_mosaic.vector.load"(%arg2, %32, %33) : (${X}, index, index) -> ${XV}
    %35 = "stable_mosaic.vector.extract_strided_slice"(%8) {offsets = [0, 0], sizes = [${Q}, ${TN}], strides = [1, 1]} : (${BLK}) -> ${HI}
    %36 = "stable_mosaic.arith.constant"() {value = 3 : i32} : () -> i32
    %37 = "stable_mosaic.vector.broadcast"(%36) : (i32) -> ${HI}
    %38 = "stable_mosaic.arith.constant"() {value = 1 : i32} : () -> i32
    %39 = "stable_mosaic.vector.broadcast"(%38) : (i32) -> ${HI}
    %40 = "stable_mosaic.arith.andi"(%35, %37) : (${HI}, ${HI}) -> ${HI}
    %41 = "stable_mosaic.arith.subi"(%40, %39) {overflowFlags = #arith.overflow<none>} : (${HI}, ${HI}) -> ${HI}
    %42 = "stable_mosaic.vector.extract_strided_slice"(%31) {offsets = [0, 0], sizes = [${NB4}, ${TN}], strides = [1, 1]} : (${SF}) -> ${SH}
    %43 = "stable_mosaic.vector.extract_strided_slice"(%34) {offsets = [0, 0], sizes = [${T}, ${Q}], strides = [1, 1]} : (${XV}) -> ${XH}
    %44 = "stable_mosaic.arith.constant"() {value = 2 : i32} : () -> i32
    %45 = "stable_mosaic.vector.broadcast"(%44) : (i32) -> ${HI}
    %46 = "stable_mosaic.arith.shrsi"(%35, %45) : (${HI}, ${HI}) -> ${HI}
    %47 = "stable_mosaic.arith.andi"(%46, %37) : (${HI}, ${HI}) -> ${HI}
    %48 = "stable_mosaic.arith.subi"(%47, %39) {overflowFlags = #arith.overflow<none>} : (${HI}, ${HI}) -> ${HI}
    %49 = "stable_mosaic.vector.extract_strided_slice"(%31) {offsets = [${NB4}, 0], sizes = [${NB4}, ${TN}], strides = [1, 1]} : (${SF}) -> ${SH}
    %50 = "stable_mosaic.vector.extract_strided_slice"(%34) {offsets = [0, ${Q}], sizes = [${T}, ${Q}], strides = [1, 1]} : (${XV}) -> ${XH}
    %51 = "stable_mosaic.arith.constant"() {value = 4 : i32} : () -> i32
    %52 = "stable_mosaic.vector.broadcast"(%51) : (i32) -> ${HI}
    %53 = "stable_mosaic.arith.shrsi"(%35, %52) : (${HI}, ${HI}) -> ${HI}
    %54 = "stable_mosaic.arith.andi"(%53, %37) : (${HI}, ${HI}) -> ${HI}
    %55 = "stable_mosaic.arith.subi"(%54, %39) {overflowFlags = #arith.overflow<none>} : (${HI}, ${HI}) -> ${HI}
    %56 = "stable_mosaic.vector.extract_strided_slice"(%31) {offsets = [${NB4_2}, 0], sizes = [${NB4}, ${TN}], strides = [1, 1]} : (${SF}) -> ${SH}
    %57 = "stable_mosaic.vector.extract_strided_slice"(%34) {offsets = [0, ${Q2}], sizes = [${T}, ${Q}], strides = [1, 1]} : (${XV}) -> ${XH}
    %58 = "stable_mosaic.arith.constant"() {value = 6 : i32} : () -> i32
    %59 = "stable_mosaic.vector.broadcast"(%58) : (i32) -> ${HI}
    %60 = "stable_mosaic.arith.shrsi"(%35, %59) : (${HI}, ${HI}) -> ${HI}
    %61 = "stable_mosaic.arith.subi"(%60, %39) {overflowFlags = #arith.overflow<none>} : (${HI}, ${HI}) -> ${HI}
    %62 = "stable_mosaic.vector.extract_strided_slice"(%31) {offsets = [${NB4_3}, 0], sizes = [${NB4}, ${TN}], strides = [1, 1]} : (${SF}) -> ${SH}
    %63 = "stable_mosaic.vector.extract_strided_slice"(%34) {offsets = [0, ${Q3}], sizes = [${T}, ${Q}], strides = [1, 1]} : (${XV}) -> ${XH}
${PASS_0}
${PASS_1}
${PASS_2}
${PASS_3}
)";

static const int64_t Q4A = -1;  // qmatmul_kernel_file's B for a q4a matmul
static const int64_t Q2P = -2;  // qmatmul_kernel_file's B for a q2p (Q2_0 ternary) matmul

// the kernel file kernel_file.py writes for a q4p (B 0), q4a (B Q4A), q2p (B Q2P) or i8p<B> matmul of T rows by a (K, N)
// weight: its JSON header line, then the private function the translator splices and calls. tn > 0 overrides q4p_tiles'
static std::string qmatmul_kernel_file(int64_t B, int64_t T, int64_t K, int64_t N, int64_t tn = 0) {
    int64_t tk, tn0;
    q4p_tiles(K, N, tk, tn0);
    if (!tn) {
        tn = tn0;
    }
    const bool i8p = B > 0, q4a = B == Q4A, q2p = B == Q2P;
    if (i8p) {
        tk = std::min<int64_t>(tk, 512);
    }
    int64_t vals = i8p ? tk :
                   q2p ? tk / 4 :
                         tk / 2,
            nb   = tk / (i8p ? B :
                         q2p ? 64 :
                               32),
            P    = std::max<int64_t>(32, (nb + 31) / 32 * 32),
            R    = vals + (q4a ? 8 :
                           i8p ? 2 :
                                 4) *
                              P;
    auto    s    = [](int64_t x) {
        return std::to_string(x);
    };
    auto vec = [&](std::initializer_list<int64_t> d, const char * e) {
        std::string o = "vector<";
        for (int64_t x : d) {
            o += s(x) + "x";
        }
        return o + e + ">";
    };
    auto vmem = [&](int64_t a, int64_t b, const char * e) {
        return "memref<" + s(a) + "x" + s(b) + "x" + e + ", #tpu.memory_space<vmem>>";
    };
    int64_t                            g  = i8p ? nb :
                                            q2p ? nb / 4 :
                                                  nb / 2,
                                       gb = i8p ? B :
                                            q2p ? 64 :
                                                  32,
                                       h  = q2p ? tk / 4 : tk / 2,
                                       t0 = i8p ? 58 :
                                            q4a ? 114 :
                                            q2p ? 128 :
                                                  85;  // t0: the tail's first SSA number
    std::map<std::string, std::string> v  = {
        { "T", s(T) },
        { "TK", s(tk) },
        { "TN", s(tn) },
        { "H", s(h) },
        { "Q", s(tk / 4) },
        { "Q2", s(tk / 2) },
        { "Q3", s(3 * tk / 4) },
        { "NB", s(nb) },
        { "NB2", s(nb / 2) },
        { "NB4", s(nb / 4) },
        { "NB4_2", s(nb / 2) },
        { "NB4_3", s(3 * nb / 4) },
        { "R", s(R) },
        { "S0", s(vals) },
        { "S1", s(vals + P) },
        { "S2", s(vals + 2 * P) },
        { "S3", s(vals + 3 * P) },
        { "S4", s(vals + 4 * P) },
        { "S5", s(vals + 5 * P) },
        { "S6", s(vals + 6 * P) },
        { "S7", s(vals + 7 * P) },
        { "NN", s((N + tn - 1) / tn) },
        { "NK", s(K / tk) },
        { "LAST", s(K / tk - 1) },
        { "SYM", i8p ? "_i8p_kernel" :
                 q4a ? "_q4a_kernel" :
                 q2p ? "_q2p_kernel" :
                       "_q4p_kernel" },
        { "ZERO", q4a ? ZERO_CAST_STORE : ZERO_STORE },
        { "X", vmem(T, tk, "bf16") },
        { "W", vmem(R, tn, "i8") },
        { "O", vmem(T, tn, "f32") },
        { "ACC", vec({ T, tn }, "f32") },
        { "BLK", vec({ R, tn }, "i32") },
        { "SI", vec({ nb, tn }, "i32") },
        { "SF", vec({ nb, tn }, "f32") },
        { "SH", vec({ g, tn }, "f32") },
        { "XV", vec({ T, tk }, "bf16") },
        { "XH", vec({ T, h }, "bf16") },
        { "HI", vec({ vals, tn }, "i32") },
        { "HF", vec({ vals, tn }, "f32") },
        { "HB", vec({ vals, tn }, "bf16") },
        { "G3", vec({ g, gb, tn }, "f32") },
        { "G1", vec({ g, 1, tn }, "f32") },
    };
    for (int i = 0; i < 5; i++) {
        v["T" + s(i)] = s(t0 + i);
    }
    for (int i = 0; i < 7; i++) {
        v["E" + s(i)] = s(t0 + 5 + i);
    }
    auto pass = [&](int a, int b, int o, int c, int n) {
        auto w = v;
        w["a"] = s(a), w["b"] = s(b), w["o"] = s(o), w["c"] = s(c);
        for (int i = 0; i < 21; i++) {
            w["n" + s(i)] = s(n + i);
        }
        return fill(q4a ? Q4A_PASS : Q4P_PASS, w);
    };
    if (q4a) {
        v["PASS_LO"] = pass(61, 62, 63, 64, 72), v["PASS_HI"] = pass(68, 69, 70, 71, 93);
    } else if (q2p) {
        v["PASS_0"] = pass(41, 42, 0, 43, 64);
        v["PASS_1"] = pass(48, 49, 0, 50, 80);
        v["PASS_2"] = pass(55, 56, 0, 57, 96);
        v["PASS_3"] = pass(61, 62, 0, 63, 112);
    } else if (!i8p) {
        v["PASS_LO"] = pass(41, 42, 0, 43, 53), v["PASS_HI"] = pass(50, 51, 0, 52, 69);
    }
    std::string body = fill(i8p ? HEAD_BF16 : HEAD, v) +
                       fill(i8p ? I8P_MID :
                            q4a ? Q4A_MID :
                            q2p ? Q2P_MID :
                                  Q4P_MID,
                            v) +
                       fill(TAIL, v);

    std::string name = (i8p ? "i8p" + s(B) :
                        q4a ? "q4a" :
                        q2p ? "q2p" :
                              "q4p") +
                       "_t" + s(T) + "_k" + s(K) + "_n" + s(N);
    std::string x = "tensor<" + s(T) + "x" + s(K) + "xbf16>", w = "tensor<" + s(K / tk * R) + "x" + s(N) + "xui8>",
                o = "tensor<" + s(T) + "x" + s(N) + "xf32>";
    std::string cfg =
        "{\\22custom_call_config\\22: {\\22body\\22: \\22" + b64(body) +
        "\\22, \\22serialization_format\\22: 1, \\22needs_layout_passes\\22: true}, \\22scoped_memory_configs\\22: "
        "[{\\22memory_space\\22:1, \\22offset\\22: 0, \\22size\\22: 67108864}]}";
    return "// {\"name\": \"" + name + "\", \"operands\": [\"" + x + "\", \"" + w + "\"], \"result\": \"" + o +
           "\"}\n" + "func.func private @" + name + "(%arg0: " + x + ", %arg1: " + w + ") -> " + o + " {\n" +
           "    %0 = stablehlo.custom_call @tpu_custom_call(%arg0, %arg1) {backend_config = \"" + cfg +
           "\", kernel_name = \"" + v["SYM"] +
           "\", mhlo.frontend_attributes = {kernel_metadata = \"{}\"}, operand_layouts = "
           "[dense<[1, 0]> : tensor<2xindex>, dense<[1, 0]> : tensor<2xindex>], result_layouts = [dense<[1, 0]> : "
           "tensor<2xindex>]} : (" +
           x + ", " + w + ") -> " + o + "\n" + "    return %0 : " + o + "\n  }\n";
}

}  // namespace mosaic
