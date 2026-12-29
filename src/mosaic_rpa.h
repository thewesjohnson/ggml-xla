// mosaic_rpa.h: rpa2.py's ragged paged attention (prefill rpa2, decode rpa2d) as kernel_file.py's kernel files, in C++
// with no JAX. rpa_struct.h writes the Mosaic body from the kernel's structure. This wraps it in the file's StableHLO.
#pragma once
#include "mosaic_qmatmul.h"
#include "rpa_struct.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace mosaic {

// an f32 attribute as MLIR prints it: %.6e when that reads back as the same float, else APFloat's 9 significant digits,
// plain from 0.001 to 1 (it pads at most 3 zeros). "" where neither fits (the caller keeps its file)
static std::string mlir_f32(float x) {
    char b[64];
    snprintf(b, sizeof b, "%.6e", (double) x);
    if (strtof(b, nullptr) == x) {
        return b;
    }
    snprintf(b, sizeof b, "%.8e", (double) x);
    std::string m(b, strchr(b, 'e') - b);
    int         e = atoi(strchr(b, 'e') + 1);
    if (x <= 0 || e < -4 || e >= 0) {
        return "";
    }
    m.erase(1, 1);  // the point
    while (m.size() > 1 && m.back() == '0') {
        m.pop_back();
    }
    return "0." + std::string(-e - 1, '0') + m;
}

// the kernel file kernel_file.py writes for rpa2 (prefill, T queries of one sequence) or rpa2d (decode, one query in
// each of N sequences), all but its JSON header line. "" for a shape not yet checked against a chip lowering (a head
// head_dim != 128 is only validated for single-sequence decode unless checked_only is
// false, as rpa_check.cpp asks
static std::string rpa_kernel_file(bool    decode,
                                   int64_t NT,
                                   int64_t cells,
                                   int64_t P,
                                   int64_t KVH,
                                   int64_t H,
                                   int64_t D,
                                   float   scale,
                                   bool    checked_only = true) {
    if ((KVH != 2 && KVH != 4 && KVH != 8) || D % 128 || H % KVH || cells % 128) {
        return "";
    }
    if (checked_only && D != 128) {
        return "";
    }
    const int64_t     N = decode ? NT : 1, T = NT, C = cells / 128;
    const std::string sc = mlir_f32(scale);
    if (sc.empty()) {
        return "";
    }
    std::string body = rpa::body({ decode, N, T, P, C, KVH, H / KVH, D }, sc);
    auto        s    = [](int64_t x) {
        return std::to_string(x);
    };
    std::string name = (decode ? "rpa2d_s" : "rpa2_q") + s(NT) + "_c" + s(cells) + "_p" + s(P) + "_kvh" + s(KVH) +
                       "_h" + s(H) + "_d" + s(D);
    std::string q    = "tensor<" + s(T) + "x" + s(H) + "x" + s(D) + "xbf16>",
                k = "tensor<" + s(C) + "x128x" + s(KVH) + "x" + s(D) + "xbf16>", lens = "tensor<" + s(N) + "xi32>",
                pages = "tensor<" + s(N) + "x" + s(P) + "xi32>",
                cu    = decode ? "tensor<" + s(N + 1) + "xi32>" : "tensor<2xi32>";
    std::string cfg =
        "{\\22custom_call_config\\22: {\\22body\\22: \\22" + b64(body) +
        "\\22, \\22serialization_format\\22: 1, \\22needs_layout_passes\\22: true}, \\22scoped_memory_configs\\22: "
        "[{\\22memory_space\\22:1, \\22offset\\22: 0, \\22size\\22: 67108864}]}";
    std::string inner =
        "  func.func private @" + name + "__ragged_paged_attention(%arg0: " + q + ", %arg1: " + k + ", %arg2: " + k +
        ", %arg3: " + lens + ", %arg4: " + pages + ", %arg5: " + cu + ", %arg6: tensor<1xi32>) -> " + q + " {\n" +
        "    %c = stablehlo.constant dense<0> : tensor<2xi32>\n" +
        "    %0 = stablehlo.custom_call @tpu_custom_call(%arg3, %arg4, %arg5, %c, %arg6, %arg0, %arg1, %arg2) "
        "{backend_config = \"" +
        cfg +
        "\", kernel_name = \"ragged_paged_attention_kernel\", mhlo.frontend_attributes = {kernel_metadata = \"{}\"}, "
        "operand_layouts = [dense<0> : tensor<1xindex>, dense<[1, 0]> : tensor<2xindex>, dense<0> : tensor<1xindex>, "
        "dense<0> : tensor<1xindex>, dense<0> : tensor<1xindex>, dense<[2, 1, 0]> : tensor<3xindex>, dense<[3, 2, 1, "
        "0]> : "
        "tensor<4xindex>, dense<[3, 2, 1, 0]> : tensor<4xindex>], result_layouts = [dense<[2, 1, 0]> : "
        "tensor<3xindex>]} : (" +
        lens + ", " + pages + ", " + cu + ", tensor<2xi32>, tensor<1xi32>, " + q + ", " + k + ", " + k + ") -> " + q +
        "\n" + "    return %0 : " + q + "\n  }\n";
    std::string call =
        "(" + q + ", " + k + ", " + k + ", " + lens + ", " + pages + ", " + cu + ", tensor<1xi32>) -> " + q;
    if (decode) {
        return "func.func private @" + name + "(%arg0: " + q + ", %arg1: " + k + ", %arg2: " + k + ", %arg3: " + pages +
               ", %arg4: " + lens + ") -> " + q + " {\n" + "    %c = stablehlo.constant dense<" + s(N) +
               "> : tensor<1xi32>\n" + "    %0 = stablehlo.iota dim = 0 : " + cu + "\n" + "    %2 = call @" + name +
               "__ragged_paged_attention(%arg0, %arg1, %arg2, %arg4, %arg3, %0, %c) : " + call + "\n" +
               "    return %2 : " + q + "\n  }\n" + inner;
    }
    return "func.func private @" + name + "(%arg0: " + q + ", %arg1: " + k + ", %arg2: " + k + ", %arg3: " + pages +
           ", %arg4: tensor<i32>) -> " + q + " {\n" + "    %c = stablehlo.constant dense<[0, " + s(T) +
           "]> : tensor<2xi32>\n" + "    %c_0 = stablehlo.constant dense<1> : tensor<1xi32>\n" +
           "    %0 = stablehlo.reshape %arg4 : (tensor<i32>) -> tensor<1xi32>\n" + "    %1 = call @" + name +
           "__ragged_paged_attention(%arg0, %arg1, %arg2, %0, %arg3, %c, %c_0) : " + call + "\n" +
           "    return %1 : " + q + "\n  }\n" + inner;
}

}  // namespace mosaic
