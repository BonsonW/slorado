"""Checks the real fp8 / MX quantisation and GEMM (thirdparty/dorado/real_quant.cu) against Microsoft microxcaling.

Random fp16 x [M, K] and w [N, K] are quantised by quantise and multiplied by gemm (CUTLASS), and compared with
microxcaling's quantisation of the same inputs:
  test_quantise_matches_microxcaling  multiplies x by the identity matrix, which gives x's quantised values exactly;
                                      they must equal microxcaling's bit for bit
  test_gemm_matches_microxcaling      the GEMM must equal an fp64 matmul of microxcaling's quantised values to within
                                      fp32 accumulation error (K * 2^-24 of sum |a * b|)
  test_epilogue                       the same with the row scales and bias applied by the GEMM and fp16 output
                                      (as TxModel.cpp uses it), to within that plus fp16 rounding
  test_row_scale                      row_scale's fp8 scales (per row and per tensor) must equal torch's bit for bit

  MX formats: mx.mx_ops._quantize_mx (OCP MX, blocks of 32 along K, 8-bit shared scale), applied in hardware.
  fp8 (per-row scales): mx.elemwise_ops._quantize_elemwise_core on x / (row absmax / fp8 max). quantise gets the
              same row scales; the first two tests leave them out of gemm and compare the raw element product.
Rounding is round half to even (round="even"), as in real_quant.cu; microxcaling's default is ties away from zero.

Setup (once, from the slorado directory):
  python3 -m venv test/tools/pyenv
  test/tools/pyenv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu132
  test/tools/pyenv/bin/pip install numpy pytest
  git clone https://github.com/microsoft/microxcaling test/tools/microxcaling
  git -C test/tools/microxcaling checkout 7bc41952de394f5cc5e782baf132e7c7542eb4e4
  git submodule update --init thirdparty/cutlass
  make cuda=1 build/libreal_quant.so
Run (on this machine's RTX 5060):
  test/tools/pyenv/bin/pytest test/python/test_real_quant.py -v
"""
import ctypes
import os
import sys

import pytest
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.environ.get("MX_DIR", os.path.join(ROOT, "test", "tools", "microxcaling")))
from mx.elemwise_ops import _quantize_elemwise_core  # noqa: E402
from mx.formats import ElemFormat, _get_format_params  # noqa: E402
from mx.mx_ops import _quantize_mx  # noqa: E402

lib = ctypes.CDLL(os.path.join(ROOT, "build", "libreal_quant.so"))
P, I64 = ctypes.c_void_p, ctypes.c_int64
lib.element_bytes.argtypes = lib.scale_bytes.argtypes = [ctypes.c_char_p, I64, I64]
lib.element_bytes.restype = lib.scale_bytes.restype = I64
lib.quantise.argtypes = [ctypes.c_char_p, P, P, I64, I64, P, P]
lib.row_scale.argtypes = [ctypes.c_char_p, P, I64, I64, ctypes.c_int, P]
lib.gemm.argtypes = [ctypes.c_char_p, P, P, P, P, P, P, P, P, ctypes.c_int, I64, I64, I64]

FORMATS = {  # name: microxcaling element format
    "fp8_e4m3":   ElemFormat.fp8_e4m3,
    "fp8_e5m2":   ElemFormat.fp8_e5m2,
    "mxfp8_e4m3": ElemFormat.fp8_e4m3,
    "mxfp8_e5m2": ElemFormat.fp8_e5m2,
    "mxfp4":      ElemFormat.fp4_e2m1,
}
SHAPES = [(1000, 1536, 512), (333, 512, 2048), (130, 136, 128), (17, 8, 256), (1, 4, 128)]  # M, N, K


def pointer(t):
    return None if t is None else ctypes.c_void_p(t.data_ptr())


def reference(x, name):
    """microxcaling's quantisation of x [R, K] -> (quantised values, fp8 row scales or None).
    For fp8 the values are the elements (x / row scale, rounded); for MX they include the block scales."""
    ebits, mbits, _, max_norm, _ = _get_format_params(FORMATS[name])
    x = x.float()
    if name.startswith("mx"):
        return _quantize_mx(x, 8, FORMATS[name], axes=[-1], block_size=32, round="even"), None
    scale = (x.abs().amax(1, keepdim=True) / max_norm).clamp_min(1e-12)
    return _quantize_elemwise_core(x / scale, mbits, ebits, max_norm, round="even", saturate_normals=True), scale


def quantise(x, name, row_scale):
    """quantise of fp16 x [R, K] -> (element bytes, scale bytes)."""
    R, K = x.shape
    f = name.encode()
    elements = torch.empty(lib.element_bytes(f, R, K), dtype=torch.uint8, device="cuda")
    scales = torch.empty(max(lib.scale_bytes(f, R, K), 1), dtype=torch.uint8, device="cuda")
    row_scale = None if row_scale is None else row_scale.reshape(-1).contiguous()
    err = lib.quantise(f, pointer(x.contiguous()), pointer(row_scale), R, K, pointer(elements), pointer(scales))
    assert err == 0, f"quantise failed with error {err}"
    return elements, scales


def gemm(name, x, w, x_scale=None, w_scale=None, epilogue=None):
    """quantise both operands, then gemm: fp32 [M, N] = x [M, K] x w [N, K]^T (raw element product for fp8),
    or with epilogue = (row_scale_a [M], row_scale_b [N], bias [N]) fp16 [M, N] = that * row scales + bias."""
    (M, K), N = x.shape, w.shape[0]
    qa, sa = quantise(x, name, x_scale)
    qb, sb = quantise(w, name, w_scale)
    epilogue = [None] * 3 if epilogue is None else [t.float().contiguous() for t in epilogue]
    d = torch.empty(M, N, dtype=torch.half if epilogue[0] is not None else torch.float32, device="cuda")
    err = lib.gemm(name.encode(), pointer(qa), pointer(qb), pointer(sa), pointer(sb), *map(pointer, epilogue),
                      pointer(d), d.dtype == torch.half, M, N, K)
    assert err == 0, f"gemm failed with error {err}"
    torch.cuda.synchronize()
    return d


def random_operands(M, N, K):
    g = torch.Generator(device="cuda").manual_seed(M * 7 + N * 3 + K)
    x = torch.randn(M, K, device="cuda", generator=g) * torch.exp(torch.randn(M, 1, device="cuda", generator=g))
    w = 0.05 * torch.randn(N, K, device="cuda", generator=g) * torch.exp(0.5 * torch.randn(N, 1, device="cuda", generator=g))
    return x.half(), w.half()


@pytest.mark.parametrize("name", list(FORMATS))
@pytest.mark.parametrize("M,K", [(333, 128), (64, 512), (5, 2048)])
def test_quantise_matches_microxcaling(name, M, K):
    x, _ = random_operands(M, 8, K)
    a, x_scale = reference(x, name)
    eye = torch.eye(K, device="cuda", dtype=torch.half)
    _, eye_scale = reference(eye, name)
    out = gemm(name, x, eye, x_scale, eye_scale)
    if x_scale is not None:  # fp8: the identity's elements are the fp8 max (row absmax 1 maps onto it)
        a = a * _get_format_params(FORMATS[name])[3]  # exact (out / max is not: torch divides by the reciprocal)
    assert torch.equal(out, a), f"{(out != a).sum().item()} of {a.numel()} values differ from microxcaling"


@pytest.mark.parametrize("name", list(FORMATS))
@pytest.mark.parametrize("M,N,K", SHAPES)
def test_gemm_matches_microxcaling(name, M, N, K):
    x, w = random_operands(M, N, K)
    a, x_scale = reference(x, name)
    b, w_scale = reference(w, name)

    out = gemm(name, x, w, x_scale, w_scale).double()
    ref = a.double() @ b.double().T
    bound = K * 2.0 ** -24 * (a.double().abs() @ b.double().abs().T) + 1e-30
    worst = ((out - ref).abs() / bound).max().item()
    assert worst <= 1, f"error up to {worst:.2f}x the fp32 accumulation bound"


@pytest.mark.parametrize("name", list(FORMATS))
@pytest.mark.parametrize("M,N,K", SHAPES[:3])
def test_epilogue(name, M, N, K):
    x, w = random_operands(M, N, K)
    a, x_scale = reference(x, name)
    b, w_scale = reference(w, name)
    g = torch.Generator(device="cuda").manual_seed(K)
    if x_scale is None:  # MX: no row scales of their own, so check the epilogue with arbitrary ones
        x_scale = torch.exp(torch.randn(M, 1, device="cuda", generator=g))
        w_scale = torch.exp(torch.randn(N, 1, device="cuda", generator=g))
    bias = torch.randn(N, device="cuda", generator=g)
    out = gemm(name, x, w, x_scale if name.startswith("fp8") else None, w_scale if name.startswith("fp8") else None,
               (x_scale.reshape(-1), w_scale.reshape(-1), bias))
    assert out.dtype == torch.half

    sa, sb = x_scale.double(), w_scale.double().reshape(1, -1)
    ref = (a.double() @ b.double().T) * sa * sb + bias.double()
    bound = (K * 2.0 ** -24 * (a.double().abs() @ b.double().abs().T) * sa * sb  # fp32 accumulation
             + ref.abs() * (2.0 ** -11 + 2.0 ** -20) + 2.0 ** -25)                  # fp32 epilogue, fp16 rounding
    worst = ((out.double() - ref).abs() / bound).max().item()
    assert worst <= 1, f"error up to {worst:.2f}x the bound"


@pytest.mark.parametrize("name", ["fp8_e4m3", "fp8_e5m2"])
@pytest.mark.parametrize("per_tensor", [False, True])
@pytest.mark.parametrize("M,K", [(65536, 512), (333, 2048), (1, 128)])
def test_row_scale(name, per_tensor, M, K):
    x, _ = random_operands(M, 8, K)
    x[0, 0] = 0  # a zero element
    max_norm = _get_format_params(FORMATS[name])[3]
    t = x.reshape(1, -1) if per_tensor else x
    ref = (t.abs().amax(1, keepdim=True).float() / max_norm).clamp_min(1e-12).expand(M, 1)
    out = torch.empty(M, dtype=torch.float32, device="cuda")
    assert lib.row_scale(name.encode(), pointer(x), M, K, per_tensor, pointer(out)) == 0
    torch.cuda.synchronize()
    assert torch.equal(out, ref.reshape(-1)), f"{(out != ref.reshape(-1)).sum().item()} of {M} scales differ"
