// Real (hardware) low-precision GEMMs on the tensor cores for the quantised linear layers (FQ_FORMAT in TxModel.cpp).
// Two steps, both on the default stream:
//
//   quantise  fp16 x [rows, K] -> the quantised elements and scales, in the layout the GEMM reads (fp8: the row
//                scales from row_scale)
//   gemm      d [M, N] = A [M, K] x B [N, K]^T * row_scale_a[m] * row_scale_b[n] + bias[n], accumulated in fp32
//                by the tensor cores, then rounded to fp16 (or kept fp32)
//
// A is the activations, B the weights (nn.Linear layout); both are quantised along K. The row scales and the bias
// are applied in fp32 in the GEMM's epilogue, in that order; any of them can be NULL (a factor of 1 / no bias).
//
// Formats (the FQ_FORMAT names):
//   fp8_e4m3, fp8_e5m2        plain fp8. quantise divides each row by an fp32 row scale (row absmax / fp8 max,
//                             from row_scale), and gemm multiplies them back in.
//   mxfp8_e4m3, mxfp8_e5m2,   OCP MX: every block of 32 elements along K gets a power-of-two scale stored as an
//   mxfp4                     e8m0 byte s (a factor of 2^(s - 127)), computed here. gemm applies the scales in
//                             hardware, so d is the final product.
//
// The GEMMs are NVIDIA CUTLASS's own kernels for sm_120 (GeForce Blackwell): the block-scaled GEMM of
// cutlass/examples/79_blackwell_geforce_gemm for the MX formats, the plain fp8 GEMM otherwise, with the epilogue
// above built from CUTLASS's epilogue visitor nodes (cutlass/epilogue/fusion). Elements are stored
// packed as CUTLASS expects (fp8 one per byte, fp4 two per byte) and the MX scales in
// CUTLASS's interleaved scale-factor layout (Sm1xxBlockScaledConfig), which quantise writes directly.
//
// Built for sm_120a only (this machine's RTX 5060), GPU 0. K must be a multiple of 128.

#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/detail/sm100_blockscaled_layout.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"

using namespace cute;

enum Format { FP8_E4M3, FP8_E5M2, MXFP8_E4M3, MXFP8_E5M2, MXFP4, UNKNOWN };

static Format parse_format(const char *f) {
    if (strcmp(f, "fp8_e4m3") == 0)   return FP8_E4M3;
    if (strcmp(f, "fp8_e5m2") == 0)   return FP8_E5M2;
    if (strcmp(f, "mxfp8_e4m3") == 0) return MXFP8_E4M3;
    if (strcmp(f, "mxfp8_e5m2") == 0) return MXFP8_E5M2;
    if (strcmp(f, "mxfp4") == 0)      return MXFP4;
    return UNKNOWN;
}

__host__ __device__ bool is_mx(Format F) { return F >= MXFP8_E4M3; }

__host__ __device__ int element_bits(Format F) { return F == MXFP4 ? 4 : 8; }

// The MX scale-factor layout: (row, k, 0) -> byte offset, for a [rows, K] operand (CUTLASS uses the same layout
// for SFA with rows = M and SFB with rows = N).
using ScaleConfig = cutlass::detail::Sm1xxBlockScaledConfig<32>;
using ScaleLayout = decltype(ScaleConfig::tile_atom_to_shape_SFA(make_shape(0, 0, 0, 1)));

static ScaleLayout scale_layout(int rows, int K) {
    return ScaleConfig::tile_atom_to_shape_SFA(make_shape(rows, 0, K, 1));
}

/* ----------------------------------------------------------------------------------------------------------------
 * Quantisation: one thread per block of 32 elements of a row.
 * -------------------------------------------------------------------------------------------------------------- */

// The element format's largest power of two (emax): the MX shared scale is 2^(floor(log2(block absmax)) - emax).
__device__ int element_emax(Format F) {
    return F == MXFP8_E4M3 ? 8 : F == MXFP8_E5M2 ? 15 : 2;  // e2m1: 2
}

// v rounded to the element format (round half to even, saturating at the largest finite value), as its bit pattern
__device__ uint8_t encode(Format F, float v) {
    switch (F) {
        case FP8_E4M3: case MXFP8_E4M3: return __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
        case FP8_E5M2: case MXFP8_E5M2: return __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E5M2);
        default:                        return __nv_cvt_float_to_fp4(v, __NV_E2M1, cudaRoundNearest);
    }
}

__global__ void quantise_kernel(Format F, const __half *x, const float *row_scale, int64_t rows, int64_t K,
                                uint8_t *elements, uint8_t *scales, ScaleLayout layout) {
    const int64_t blocks_per_row = K / 32;
    const int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (i >= rows * blocks_per_row) return;
    const int64_t row = i / blocks_per_row, k = (i % blocks_per_row) * 32;

    float v[32];
    for (int j = 0; j < 32; j++) v[j] = __half2float(x[row * K + k + j]);

    // the scale this block is divided by (the same arithmetic as the fake_quant branch's fake_quant.h)
    float scale;
    if (is_mx(F)) {
        float amax = 0;
        for (int j = 0; j < 32; j++) amax = fmaxf(amax, fabsf(v[j]));
        const float e = fminf(fmaxf(floorf(log2f(amax)) - element_emax(F), -127.f), 127.f);
        scale = exp2f(e);
        scales[layout(row, k, 0)] = (uint8_t)(e + 127);
    } else {
        scale = row_scale[row];
    }

    // pack: element j of the block starts at bit j * bits, little endian (fp4: two per byte, low nibble first),
    // into 32 * bits / 32 = bits words of 32 bits, written out whole
    const int bits = element_bits(F);
    uint32_t words[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int j = 0; j < 32; j++) words[j * bits / 32] |= (uint32_t)encode(F, v[j] / scale) << (j * bits % 32);
    uint32_t *out = (uint32_t *)(elements + (row * K + k) * bits / 8);  // 4-byte aligned: k is a multiple of 32
    for (int w = 0; w < bits; w++) out[w] = words[w];
}

/* ----------------------------------------------------------------------------------------------------------------
 * fp8 row scales: one warp per row. Computed here rather than with torch: on this GPU, torch's version (abs, max over
 * each row, divide, clamp) intermittently hung (CUDA launch timeout) about once per 10^5 calls at the model's shapes,
 * which crashed long fp8 basecalling runs; these kernels ran 2 * 10^6 calls without one.
 * -------------------------------------------------------------------------------------------------------------- */

// max that keeps NaN, like torch's max
__device__ float nan_max(float a, float b) {
    return (b > a || isnan(b)) ? b : a;
}

// the absmax of each row of x [rows, K] into amax[row], or, if tensor_amax is not NULL, the absmax of all of x into
// *tensor_amax (as its bits, which order as the values do since absmaxes are not negative; *tensor_amax starts 0)
__global__ void absmax_kernel(const __half *x, int64_t rows, int64_t K, float *amax, unsigned int *tensor_amax) {
    const int64_t row = (blockIdx.x * (int64_t)blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    if (row >= rows) return;  // whole warps return together
    float m = 0;
    for (int64_t k = lane; k < K; k += 32) m = nan_max(m, fabsf(__half2float(x[row * K + k])));
    for (int offset = 16; offset > 0; offset /= 2) m = nan_max(m, __shfl_xor_sync(0xffffffff, m, offset));
    if (lane != 0) return;
    if (tensor_amax) atomicMax(tensor_amax, __float_as_uint(m));
    else amax[row] = m;
}

// scale[row] = max(amax / fp8 max, 1e-12), in place: amax is scale[row], or the one value *tensor_amax. Multiplies by
// 1 / fp8 max, as torch's division by a scalar does, so the scales equal torch's (TxModel's earlier code) bit for bit.
__global__ void row_scale_kernel(float *scale, const unsigned int *tensor_amax, int64_t rows, float fp8_max) {
    const int64_t row = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const float v = (tensor_amax ? __uint_as_float(*tensor_amax) : scale[row]) * (1.f / fp8_max);
    scale[row] = isnan(v) ? v : fmaxf(v, 1e-12f);  // NaN stays NaN, as in torch's clamp_min
}

// the per-tensor absmax of row_scale (as its bits); one caller at a time (TxModel.cpp has one model runner)
__device__ unsigned int tensor_absmax;

/* ----------------------------------------------------------------------------------------------------------------
 * The CUTLASS GEMMs: A row-major [M, K], B column-major [K, N] (i.e. [N, K] row-major), D row-major fp32 [M, N].
 * -------------------------------------------------------------------------------------------------------------- */

template <class Element, bool MX, int Alignment, class ElementD>
struct CutlassGemm {
    using OperatorClass = std::conditional_t<MX, cutlass::arch::OpClassBlockScaledTensorOp, cutlass::arch::OpClassTensorOp>;
    using TileShape = Shape<_128, _128, _128>;
    using ClusterShape = Shape<_1, _1, _1>;

    // The epilogue, d = acc * row_scale_a (one per row of d) * row_scale_b (one per column) + bias (one per column)
    template <template <class> class Op, class Out = float>
    using Compute = cutlass::epilogue::fusion::Sm90Compute<Op, Out, float, cutlass::FloatRoundStyle::round_to_nearest>;
    using PerRow = cutlass::epilogue::fusion::Sm90ColBroadcast<0, TileShape, float, float, Stride<_1, _0, int64_t>, 1>;
    using PerColumn = cutlass::epilogue::fusion::Sm90RowBroadcast<0, TileShape, float, float, Stride<_0, _1, int64_t>, 1>;
    using Acc = cutlass::epilogue::fusion::Sm90AccFetch;
    using ScaledA = cutlass::epilogue::fusion::Sm90EVT<Compute<cutlass::multiplies>, Acc, PerRow>;
    using ScaledAB = cutlass::epilogue::fusion::Sm90EVT<Compute<cutlass::multiplies>, ScaledA, PerColumn>;
    using Fusion = cutlass::epilogue::fusion::Sm90EVT<Compute<cutlass::plus, ElementD>, ScaledAB, PerColumn>;

    using Epilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
        cutlass::arch::Sm120, OperatorClass, TileShape, ClusterShape, cutlass::epilogue::collective::EpilogueTileAuto,
        float, float,                                                         // accumulator, epilogue compute
        void, cutlass::layout::RowMajor, 128 / cutlass::sizeof_bits<ElementD>::value,   // no C
        ElementD, cutlass::layout::RowMajor, 128 / cutlass::sizeof_bits<ElementD>::value,
        cutlass::epilogue::collective::EpilogueScheduleAuto, Fusion>::CollectiveOp;

    using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
        cutlass::arch::Sm120, OperatorClass,
        Element, cutlass::layout::RowMajor, Alignment,
        Element, cutlass::layout::ColumnMajor, Alignment,
        float, TileShape, ClusterShape,
        cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename Epilogue::SharedStorage))>,
        cutlass::gemm::collective::KernelScheduleAuto>::CollectiveOp;

    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<
        cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, Mainloop, Epilogue, void>>;
};

template <class Config, bool MX>
static int run_gemm(const void *A, const void *B, const void *scale_a, const void *scale_b, const float *row_scale_a,
                    const float *row_scale_b, const float *bias, void *d, int M, int N, int K) {
    using Gemm = typename Config::Gemm;
    using Kernel = typename Gemm::GemmKernel;

    // (row, column, batch) strides in elements: A [M, K], B [N, K] and D [M, N] are all row-major, one batch
    const typename Kernel::StrideA stride_a = make_stride(int64_t(K), _1{}, int64_t(0));
    const typename Kernel::StrideB stride_b = make_stride(int64_t(K), _1{}, int64_t(0));
    const typename Kernel::StrideD stride_d = make_stride(int64_t(N), _1{}, int64_t(0));

    typename Gemm::Arguments args;
    using ElementA = std::remove_pointer_t<decltype(args.mainloop.ptr_A)>;  // the packed element type
    using ElementB = std::remove_pointer_t<decltype(args.mainloop.ptr_B)>;
    args.mode = cutlass::gemm::GemmUniversalMode::kGemm;
    args.problem_shape = {M, N, K, 1};
    if constexpr (MX) {
        using Mainloop = typename Kernel::CollectiveMainloop;
        args.mainloop = {(ElementA *)A, stride_a, (ElementB *)B, stride_b,
                         (const typename Mainloop::ElementSF *)scale_a,
                         Mainloop::Sm1xxBlkScaledConfig::tile_atom_to_shape_SFA(make_shape(M, N, K, 1)),
                         (const typename Mainloop::ElementSF *)scale_b,
                         Mainloop::Sm1xxBlkScaledConfig::tile_atom_to_shape_SFB(make_shape(M, N, K, 1))};
    } else {
        args.mainloop = {(ElementA *)A, stride_a, (ElementB *)B, stride_b};
    }
    // the arguments of each node of Fusion, children first: {{{acc, row_scale_a}, row_scale_b}, bias}; each pointer
    // given with the value used instead when it is NULL
    args.epilogue.thread = {{{{}, {row_scale_a, 1.f, {_1{}, _0{}, 0}}, {}},
                             {row_scale_b, 1.f, {_0{}, _1{}, 0}}, {}},
                            {bias, 0.f, {_0{}, _1{}, 0}}, {}};
    args.epilogue.ptr_C = nullptr;
    args.epilogue.ptr_D = (decltype(args.epilogue.ptr_D))d;
    args.epilogue.dD = stride_d;

    Gemm op;
    if (op.can_implement(args) != cutlass::Status::kSuccess) {
        fprintf(stderr, "[gemm] CUTLASS cannot run M=%d N=%d K=%d\n", M, N, K);
        return -2;
    }
    void *workspace = nullptr;
    const size_t workspace_size = Gemm::get_workspace_size(args);
    if (workspace_size > 0 && cudaMalloc(&workspace, workspace_size) != cudaSuccess) return -3;
    cutlass::Status status = op.initialize(args, workspace);
    if (status == cutlass::Status::kSuccess) status = op.run();
    if (workspace) cudaFree(workspace);
    if (status != cutlass::Status::kSuccess) {
        fprintf(stderr, "[gemm] CUTLASS error: %s\n", cutlass::cutlassGetStatusString(status));
        return -4;
    }
    return 0;
}

template <class ElementD>
static int gemm_for_format(Format F, const void *A, const void *B, const void *scale_a, const void *scale_b,
                           const float *row_scale_a, const float *row_scale_b, const float *bias, void *d,
                           int M, int N, int K) {
    using namespace cutlass;
#define RUN(Element, MX, Alignment) \
    run_gemm<CutlassGemm<Element, MX, Alignment, ElementD>, MX>(A, B, scale_a, scale_b, row_scale_a, row_scale_b, bias, d, M, N, K)
    switch (F) {
        case FP8_E4M3:   return RUN(float_e4m3_t, false, 16);
        case FP8_E5M2:   return RUN(float_e5m2_t, false, 16);
        case MXFP8_E4M3: return RUN(mx_float8_t<float_e4m3_t>, true, 16);
        case MXFP8_E5M2: return RUN(mx_float8_t<float_e5m2_t>, true, 16);
        case MXFP4:      return RUN(mx_float4_t<float_e2m1_t>, true, 128);
        default:         return -1;
    }
#undef RUN
}

/* ----------------------------------------------------------------------------------------------------------------
 * The interface (all pointers are GPU memory; everything runs on the default stream).
 * -------------------------------------------------------------------------------------------------------------- */

static int check_cuda(const char *what) {
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) fprintf(stderr, "[%s] CUDA error: %s\n", what, cudaGetErrorString(err));
    return err;
}

// Bytes of the quantised elements and of the MX scales (0 for fp8) of a [rows, K] operand, or -1 for an unknown format.
extern "C" int64_t element_bytes(const char *format, int64_t rows, int64_t K) {
    const Format F = parse_format(format);
    return F == UNKNOWN ? -1 : rows * K * element_bits(F) / 8;
}

extern "C" int64_t scale_bytes(const char *format, int64_t rows, int64_t K) {
    const Format F = parse_format(format);
    if (F == UNKNOWN) return -1;
    return is_mx(F) ? (int64_t)size(filter_zeros(scale_layout(rows, K))) : 0;
}

// Quantises fp16 x [rows, K] into elements (element_bytes) and, for MX formats, scales (scale_bytes).
// row_scale [rows] fp32: the fp8 scale of each row (NULL for MX formats).
// Returns 0 on success, -1 for an unknown format or K not a multiple of 32, else the CUDA error code.
extern "C" int quantise(const char *format, const void *x, const float *row_scale, int64_t rows, int64_t K,
                        void *elements, void *scales) {
    const Format F = parse_format(format);
    if (F == UNKNOWN || K % 32 != 0) return -1;
    if (rows == 0) return 0;
    if (is_mx(F)) cudaMemset(scales, 0, scale_bytes(format, rows, K));  // the layout's padding: zero scales
    const int64_t threads = rows * (K / 32);
    quantise_kernel<<<(threads + 255) / 256, 256>>>(F, (const __half *)x, row_scale, rows, K, (uint8_t *)elements,
                                                    (uint8_t *)scales, scale_layout(rows, K));
    return check_cuda("quantise");
}

// The fp8 scale of each row of fp16 x [rows, K], into scale [rows] fp32 (the row_scale quantise takes): the row's
// absmax / the fp8 format's largest value (448 for e4m3, 57344 for e5m2), at least 1e-12. With per_tensor, every row
// gets the scale of the absmax of all of x. Returns 0 on success, -1 for a format that is not plain fp8, else the
// CUDA error code.
extern "C" int row_scale(const char *format, const void *x, int64_t rows, int64_t K, int per_tensor, float *scale) {
    const Format F = parse_format(format);
    if (F != FP8_E4M3 && F != FP8_E5M2) return -1;
    if (rows == 0) return 0;
    unsigned int *t = nullptr;
    if (per_tensor) {
        cudaGetSymbolAddress((void **)&t, tensor_absmax);
        cudaMemsetAsync(t, 0, sizeof(*t));
    }
    absmax_kernel<<<(rows * 32 + 255) / 256, 256>>>((const __half *)x, rows, K, scale, t);
    row_scale_kernel<<<(rows + 255) / 256, 256>>>(scale, t, rows, F == FP8_E4M3 ? 448.f : 57344.f);
    return check_cuda("row_scale");
}

// d [M, N] = A [M, K] x B [N, K]^T * row_scale_a[m] * row_scale_b[n] + bias[n] in `format`, from quantise outputs
// (scale_a, scale_b: NULL for fp8). row_scale_a [M], row_scale_b [N], bias [N] are fp32 and may each be NULL.
// d is fp16 if d_fp16, else fp32. Returns 0 on success, -1 for an unknown format, -2 if CUTLASS cannot run the
// shape, else another error code.
extern "C" int gemm(const char *format, const void *A, const void *B, const void *scale_a, const void *scale_b,
                    const float *row_scale_a, const float *row_scale_b, const float *bias, void *d, int d_fp16,
                    int64_t M, int64_t N, int64_t K) {
    if (M == 0 || N == 0) return 0;
    const int ret = d_fp16 ? gemm_for_format<cutlass::half_t>(parse_format(format), A, B, scale_a, scale_b, row_scale_a, row_scale_b, bias, d, M, N, K)
                           : gemm_for_format<float>(parse_format(format), A, B, scale_a, scale_b, row_scale_a, row_scale_b, bias, d, M, N, K);
    return ret ? ret : check_cuda("gemm");
}
