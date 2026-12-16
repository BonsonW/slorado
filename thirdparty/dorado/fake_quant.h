#pragma once

// Fake (simulated) quantisation of a tensor along its last (reduction) dim: quantise, then dequantise, so the
// result has the same dtype as the input but only takes values the format can represent. Used by TxModel.cpp.
//   fp8_e4m3, fp8_e5m2      one scale per row: row absmax / format max (448 or 57344)
//   mxfp8_e4m3, mxfp8_e5m2, mxfp4
//                           OCP MX v1.0: one shared power-of-two scale per block of 32 along the row
//   mxfp4_43                mxfp4 with 4/3 times that scale (MR-GPTQ, IST-DASLab/FP-Quant commit d2e3092,
//                           src/quantization/quantizer.py): the block max lands in [3, 6) and is never clipped; in
//                           hardware the 4/3 is a per-tensor constant applied after the matmul
//
// The reference libraries are Python-only, so this is a libtorch port of the same arithmetic. It was compared
// against them (commit 7318b1d, "fake quant compared against tensorcast and microsoft microscaling"; the
// comparison scripts were not committed), with round half to even.
//
// MX formats follow the OCP MX v1.0 scheme as implemented in Microsoft microxcaling (commit 7bc4195):
//   shared scale 2^(floor(log2(block absmax)) - emax_elem), clamped to the e8m0 range:
//     https://github.com/microsoft/microxcaling/blob/7bc41952de394f5cc5e782baf132e7c7542eb4e4/mx/mx_ops.py#L49  (_shared_exponents)
//     https://github.com/microsoft/microxcaling/blob/7bc41952de394f5cc5e782baf132e7c7542eb4e4/mx/mx_ops.py#L173 (_quantize_mx)
//   per-element exponent clipped to emin (subnormals), mantissa round, saturating clamp:
//     https://github.com/microsoft/microxcaling/blob/7bc41952de394f5cc5e782baf132e7c7542eb4e4/mx/elemwise_ops.py#L82 (_quantize_elemwise_core)
//   element emax / max values:
//     https://github.com/microsoft/microxcaling/blob/7bc41952de394f5cc5e782baf132e7c7542eb4e4/mx/formats.py#L61  (_get_format_params)
//   Note microxcaling's default rounding is "nearest" (ties away from zero); we use round half to even.
//
// AMD TensorCast (commit c4d9b1d) implements the same MX scheme and also the per-row float-scaled formats
// (scale = row absmax / maxfloat), matching our fp8 path:
//     https://github.com/ROCm/tensorcast/blob/c4d9b1d2f0d3590f236635ae6756430a17df4820/tcast/cast.py#L63  (_get_scales)
//     https://github.com/ROCm/tensorcast/blob/c4d9b1d2f0d3590f236635ae6756430a17df4820/tcast/cast.py#L105 (_apply_scales)
//
// Where libtorch has the format natively we use it instead: round trips through kFloat8_e4m3fn /
// kFloat8_e5m2 for fp8 elements.

#include <ATen/ATen.h>

#include <string>

// Round to a sign-magnitude minifloat grid (RNE, saturating, with subnormals).
static at::Tensor round_minifloat(const at::Tensor &x, int emin, int mbits, float max) {
    auto step = at::exp2(at::floor(at::log2(x.abs())).clamp_min_(emin).sub_(mbits));
    return at::round(x / step).mul_(step).clamp_(-max, max);
}

// format: fp8_e4m3 | fp8_e5m2 | mxfp8_e4m3 | mxfp8_e5m2 | mxfp4 | mxfp4_43
static at::Tensor fake_quant(const at::Tensor &x, const std::string &format) {
    const int64_t K = x.size(-1);
    const auto rows = x.reshape({-1, K}).to(at::kFloat);
    at::Tensor y;
    if (format == "fp8_e4m3" || format == "fp8_e5m2") {
        // one scale per row
        const bool e4m3 = format == "fp8_e4m3";
        auto scale = std::get<0>(rows.abs().max(1, true)).div_(e4m3 ? 448.f : 57344.f).clamp_min_(1e-12f);
        y = (rows / scale).to(e4m3 ? at::kFloat8_e4m3fn : at::kFloat8_e5m2).to(at::kFloat).mul_(scale);
    } else {
        // one scale per block of 32: 2^(floor(log2(block absmax)) - emax), emax of the element format
        TORCH_CHECK(K % 32 == 0, "MX fake quant needs reduction dim divisible by 32, got ", K);
        const int emax = format == "mxfp8_e4m3" ? 8 : format == "mxfp8_e5m2" ? 15 : 2;
        auto blocks = rows.view({-1, K / 32, 32});
        auto amax = std::get<0>(blocks.abs().max(-1, true));
        auto scale = at::exp2(at::floor(at::log2(amax)).sub_(emax).clamp_(-127, 127));
        if (format == "mxfp4_43") scale.mul_(4.f / 3.f);
        auto v = blocks / scale;
        if (format == "mxfp8_e4m3")      v = v.clamp_(-448, 448).to(at::kFloat8_e4m3fn).to(at::kFloat);
        else if (format == "mxfp8_e5m2") v = v.clamp_(-57344, 57344).to(at::kFloat8_e5m2).to(at::kFloat);
        else                             v = round_minifloat(v, 0, 1, 6.f);  // mxfp4, mxfp4_43 (e2m1)
        y = v.mul_(scale).view({-1, K});
    }
    return y.reshape(x.sizes()).to(x.dtype());
}
