#!/usr/bin/env python3
"""QuaRot-style rotation for mxfp4 fake quant of the sup@v5.2.0 transformer, with optional SmoothQuant and GPTQ.

How the rotation works
----------------------
A linear layer computes y = x W^T (x: input [tokens, dim], W: weight [out, dim]). For any orthogonal R
(R R^T = I) the output is unchanged if both sides are rotated:

    y = x W^T = (x R)(W R)^T

Quantising x R and W R instead of x and W gives a smaller error: R spreads outlier channels over the others.
R here is block diagonal: one 32 x 32 randomised Hadamard per mxfp4 block of 32 input channels. So are all the
transforms below, and they are kept as their blocks only, [dim / 32, 32, 32] (files too), and applied block by
block (apply_transform, the same batched multiply as slorado's fq_apply).

The two sides are rotated in different places:
  weights      here, offline: W R is computed, quantised (RTN, or GPTQ with --gptq) and saved in a model copy
  activations  in slorado, at run time: FQ_ROT=<out>/rot makes slorado load the same R (rot/R_<dim>.f32) and
               compute x R before fake-quantising x. FQ_ROT_W=0 stops it rotating the weights a second time,
               and FQ_TARGET=a stops it quantising them a second time.
Those settings are written to <out>/fq.env; fq_sweep.sh ptq runs them (or: env $(cat <out>/fq.env) ./slorado ...).

SmoothQuant (Xiao et al. 2023), --smooth before|after
-----------------------------------------------------
Per input channel j a scale s_j moves quantisation difficulty from the activations to the weights:
x -> x / s, W -> W * s (columns), which also leaves x W^T unchanged. s_j = max|x_j|^alpha / max|W_j|^(1 - alpha)
(alpha 0.5), from the calibration activations' per-channel absmax and the weight's column absmax.
With S = diag(s), smoothing and the rotation combine into one transform per layer: activations x A, weights W B
(act_transform and weight_transform in the code),
    before (smooth, then rotate)   A = S^-1 R   B = S R      max|x_j| of x,   max|W_j| of W
    after  (rotate, then smooth)   A = R S^-1   B = R S      max|x_j| of x R, max|W_j| of W R
and A B^T = I in both, so (x A)(W B)^T = x W^T. A depends on the layer, so it is saved per layer as
rot/<layer>.a.f32, which slorado's FQ_ROT uses instead of the shared R_<dim>.f32.

mxfp4 (OCP MX v1.0, as slorado's fake_quant.h)
----------------------------------------------
Each block of 32 values along a row shares one power-of-two scale, 2^(floor(log2(block absmax)) - 2), and each
value / scale is rounded to the nearest fp4 (e2m1) value: 0, 0.5, 1, 1.5, 2, 3, 4, 6 (and negatives). The weight
scales are fixed from W R before any GPTQ update, exactly as slorado's RTN computes them.

GPTQ (Frantar et al. 2022)
--------------------------
Quantises W B (W R without smoothing) one input column at a time, left to right. After rounding a column, its
rounding error is spread onto the columns not yet quantised, weighted by the inverse Hessian, so the layer output
x W^T changes as little as possible on the calibration data. The Hessian of the transformed input x A is
(x A)^T (x A) = A^T (x^T x) A = A^T H A, with H = x^T x of the layer's calibration input (below).
With H = I there is nothing to spread the error along and GPTQ is exactly RTN (check 3).

MR-GPTQ (Egiazarian et al. 2025), --mrgptq
------------------------------------------
GPTQ as above, with two changes from the reference implementation (IST-DASLab/FP-Quant) for mxfp4:
  scales       4/3 times the OCP scale, so a block's max lands in [3, 6) fp4 units and is never clipped; for the
               activations too: fq.env sets FQ_FORMAT=mxfp4_43
  act order    the columns are quantised in descending order of the Hessian diagonal, with the scales fixed
               beforehand in the original column order ("static activation reordering")
Same rotation as above (the reference uses the plain Hadamard, without random signs). No --smooth.

Calibration, block by block (as the GPTQ reference)
---------------------------------------------------
The calibration statistics (H, and the absmax for SmoothQuant) of each layer are taken from the inputs it gets in
the quantised model, as the GPTQ reference does (IST-DASLab/gptq, llama.py: llama_sequential):
  for block i = 0 .. 17:
    1. run block i, unquantised, on its input X_i, and collect H and absmax of the inputs of its layers
    2. quantise its layers (transform, RTN or GPTQ) from those statistics
    3. run the now quantised block i on X_i (quantised weights, fake-quantised activations, as slorado would):
       its output is X_{i+1}, which carries the quantisation of blocks 0 .. i
X_0, the transformer input for the calibration reads, comes from a slorado dump (CALIB_INPUT, made with FQ_CALIB;
the conv stack before it is never quantised). The blocks run here, in a copy of slorado's transformer block
(tx_model.py, fp16 as slorado; python3 tx_model.py tests it unquantised, --check-model quantised (check 5)).

Checks (stops with CHECK FAILED if one fails)
---------------------------------------------
  1. R R^T = I (each block), and transforming both sides leaves a layer output unchanged (random x)
  2. every saved fp16 weight is on the mxfp4 grid (slorado does not re-quantise it, so it would go unnoticed)
  3. with --gptq: GPTQ with H = I gives exactly RTN
  4. with --check <reads.blow5>: basecalls the reads twice, (a) with this script's transformed RTN weights and
     fq.env, (b) with the original model and slorado transforming (with B, saved for this check as
     check/rot/<layer>.w.f32) and quantising the weights itself. The two fastqs must be identical. Run from the
     slorado directory.
  5. with --check-model: the quantised blocks here (step 3 above) against slorado, as tx_model.py's own test:
     slorado runs the saved model with fq.env on one chunk and dumps every block's input and output
     (FQ_TXDUMP=<out>/check_model); each quantised block here, on slorado's input of that block, must give
     slorado's output (CHECK_MODEL_*). Run from the slorado directory.
  6. with --mrgptq: each layer against the reference's Quantizer and GPTQ (FP-Quant, local clone): same scales,
     same RTN, and the same GPTQ weights, bit for bit, when the reference is given our inverse Hessian (it inverts
     in fp32, we in fp64); with its own inverse the agreement and output error are printed

usage: fq_quarot.py <out dir> [--layers qkv_proj,up_proj,down_proj] [--smooth before|after] [--alpha 0.5]
                    [--gptq | --mrgptq] [--check <reads.blow5>] [--check-model]
"""
import argparse
import filecmp
import os
import shutil
import subprocess
import sys

import numpy as np
import torch

from tx_model import (BATCH, DEPTH, DEV, MODEL, TEST_READS, TOKENS, block_weights, compare_output, load_blocks,
                      load_weight, run_all, run_block)

# X_0: the transformer input of the 1k calibration reads, [chunks, 1024 tokens, 512] fp16. slorado's FQ_CALIB dump
# (gptq_calib_230339/make_calib_rot32.sh).
CALIB_INPUT = '/data/bonwon/dev/gptq_calib_230339/calib_rot32/tx_input.f16'
SEED = 0
FPQUANT = '/data/bonwon/dev/FP-Quant'  # MR-GPTQ reference implementation, IST-DASLab/FP-Quant at d2e3092
WEIGHT_FILE = {  # layer type -> (weight file in the model dir, input dim)
    'qkv_proj': ('transformer_encoder.{i}.self_attn.Wqkv.weight.tensor', 512),
    'up_proj': ('transformer_encoder.{i}.ff.fc1.weight.tensor', 512),
    'down_proj': ('transformer_encoder.{i}.ff.fc2.weight.tensor', 2048),
}
GPTQ_DAMP = 0.01  # added to the Hessian diagonal, as a fraction of its mean, so it can be inverted
GPTQ_BLOCK = 128  # columns per lazy-update block (speed only; the result is the same as one column at a time)
# check 5 (tx_model.compare_output): a quantised block's output against slorado's. Measured (all layers, GPTQ):
# 99.82% to 100% identical. The absolute tolerance is wider than for the unquantised blocks: where the last bit of
# an activation differs, its mxfp4 rounding can go the other way (largest difference seen 2.2e-2).
CHECK_MODEL_RTOL, CHECK_MODEL_ATOL, CHECK_MODEL_IDENTICAL = 2e-3, 1e-1, 0.99

torch.backends.cuda.matmul.fp32_precision = 'ieee'  # fp32 matmuls (H, transforms) in full fp32, not TF32


def fail(msg):
    sys.exit(f'CHECK FAILED: {msg}')


# --- rotation --------------------------------------------------------------------------------------------

def make_rotation(dim, rng):
    """Blocks [dim / 32, 32, 32] of the dim x dim block-diagonal rotation: random signs, then a 32 x 32 Hadamard on
    each block of 32 channels."""
    hadamard = np.array([[1.0]])
    while hadamard.shape[0] < 32:
        hadamard = np.block([[hadamard, hadamard], [hadamard, -hadamard]])  # Sylvester Hadamard, 32 x 32, entries +-1
    hadamard /= np.sqrt(32)  # orthonormal
    signs = rng.choice([-1.0, 1.0], dim).reshape(dim // 32, 32, 1)
    # block b = diag(signs of its 32 channels) . hadamard: x R flips the sign of each channel, then mixes each block
    return signs * hadamard


def apply_transform(x, blocks):
    """x [.., dim] times the block-diagonal transform: each 32-channel block of x times its 32 x 32 block, as one
    batched multiply, exactly as slorado's fq_apply."""
    nb = blocks.shape[0]
    xb = x.reshape(-1, nb, 32).transpose(0, 1)  # [nb, rows, 32]
    return torch.bmm(xb, blocks).transpose(0, 1).reshape(x.shape)


# --- SmoothQuant -----------------------------------------------------------------------------------------
# The scales as in the reference implementation, smooth_ln_fcs in mit-han-lab/smoothquant:
#   https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/smooth.py#L19-L45
# (activation max as get_act_scales, calibration.py#L13-L52). There the 1 / s is folded into the preceding
# LayerNorm; here it cannot be (this model's post-norm also feeds the residual), so it is part of A.

def input_transform(W, rotation, smooth, alpha, stats):
    """(act_transform, weight_transform) = (A, B) for one layer: activations x -> x A, weights W -> W B,
    with A B^T = I so the layer output is unchanged. stats: the layer's calibration statistics (Stats)."""
    if not smooth:
        return rotation, rotation
    dim = W.shape[1]
    if smooth == 'before':
        act_max, w_max = stats.amax, W.abs().amax(0)  # per input channel (W: over the output rows)
    else:
        act_max, w_max = stats.amax_rot, apply_transform(W, rotation).abs().amax(0)
    # one SmoothQuant scale per input channel: x is divided by it, W multiplied
    smooth_scales = (act_max.pow(alpha) / w_max.clamp(min=1e-5).pow(1 - alpha)).clamp(min=1e-5)
    s = smooth_scales.view(dim // 32, 32)
    if smooth == 'before':  # S^-1 R, S R: scale the rows of each rotation block
        return rotation / s[:, :, None], rotation * s[:, :, None]
    # R S^-1, R S: scale the columns of each rotation block
    return rotation / s[:, None, :], rotation * s[:, None, :]


# --- mxfp4 ------------------------------------------------------------------------------------------------
# The arithmetic of slorado's fake_quant.h, which follows Microsoft microxcaling (OCP MX v1.0), commit 7bc4195:
#   shared scale:  https://github.com/microsoft/microxcaling/blob/7bc41952de394f5cc5e782baf132e7c7542eb4e4/mx/mx_ops.py#L49
#                  (_shared_exponents; block quantise: mx_ops.py#L173, _quantize_mx)
#   fp4 rounding:  https://github.com/microsoft/microxcaling/blob/7bc41952de394f5cc5e782baf132e7c7542eb4e4/mx/elemwise_ops.py#L82
#                  (_quantize_elemwise_core; fp4 emax / max 6.0: formats.py#L61, _get_format_params)
# One difference: microxcaling rounds ties away from zero by default, torch.round (and slorado) to even.

def mxfp4_scales(W, four_thirds=False):
    """One scale per row and block of 32 columns: [rows, cols / 32]. 2 is the largest fp4 exponent (6 = 1.5 * 2^2):
    the block max lands in [4, 8) fp4 units and above 6 saturates. four_thirds (MR-GPTQ): 4/3 times that, so the
    block max lands in [3, 6) and nothing saturates (the 4/3 is a per-tensor constant, applied after the matmul)."""
    amax = W.abs().view(W.shape[0], -1, 32).amax(-1)
    scales = torch.exp2((torch.floor(torch.log2(amax)) - 2).clamp(-127, 127))
    return scales * (4 / 3) if four_thirds else scales


def mxfp4_quantise(x, scales):
    """Rounds x to mxfp4, given the scale of each value (scales: x's shape). GPTQ can push a value past its
    block's original max: it saturates at +-6 * scale."""
    scaled = x / scales  # in fp4 units: |scaled| <= 6 unless GPTQ pushed it past
    fp4_step = torch.exp2(torch.floor(torch.log2(scaled.abs())).clamp_min(0) - 1)  # 0.5 below 2, 1 to 4, 2 to 6
    fp4 = (torch.round(scaled / fp4_step) * fp4_step).clamp(-6, 6)
    return fp4 * scales


def per_value(scales):
    """[rows, cols / 32] block scales -> [rows, cols], the scale of each value."""
    return scales.repeat_interleave(32, 1)


def fake_quant_activation(x, act_transform, four_thirds):
    """What slorado does to a quantised layer's input x [.., dim] (fp16; fq() in TxModel.cpp): x A in fp32,
    mxfp4 with one scale per token and 32 channels (four_thirds: FQ_FORMAT=mxfp4_43), back to fp16."""
    xa = apply_transform(x.float(), act_transform).reshape(-1, x.shape[-1])
    return mxfp4_quantise(xa, per_value(mxfp4_scales(xa, four_thirds))).reshape(x.shape).half()


# --- GPTQ -------------------------------------------------------------------------------------------------
# Adapted from the reference implementation, GPTQ.fasterquant in IST-DASLab/gptq:
#   https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/gptq.py#L60-L162
# Same steps and defaults (blocksize 128, percdamp 0.01; dead columns L77-79, damping L98-100, Cholesky L101-104,
# blocked loop L106-143). Differences: the mxfp4 scales are fixed from the whole weight before the loop (as the
# reference's static_groups, one group per 32 columns of each row) instead of its integer grid.
# act_order (MR-GPTQ's "static activation reordering"): the columns are quantised in descending order of the
# Hessian diagonal, with the scales still those of their original 32-column blocks (fixed before reordering).

def gptq_hinv(H):
    """Upper Cholesky factor of the damped H^-1 (fp32): row j holds how column j's error is spread onto
    columns j+1 .. H is the fp64 Hessian, already reordered."""
    H = H + GPTQ_DAMP * torch.mean(torch.diag(H)) * torch.eye(H.shape[0], dtype=H.dtype, device=H.device)
    return torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True).float()


@torch.no_grad()
def gptq(W, H, scales, act_order=False):
    """GPTQ-quantised copy of W [rows, cols] (fp32), with the Hessian H [cols, cols] (fp64) of the layer input and
    the mxfp4 scale of each value [rows, cols] (fixed beforehand, from the unquantised W)."""
    W, H = W.clone(), H.clone()
    dead = torch.diag(H) == 0  # input channels that are always 0: their weights do not matter
    H[dead, dead] = 1
    W[:, dead] = 0

    cols = W.shape[1]
    order = torch.argsort(torch.diag(H), descending=True) if act_order else torch.arange(cols, device=W.device)
    W, H, scales = W[:, order], H[order][:, order], scales[:, order]  # quantised left to right
    Hinv = gptq_hinv(H)

    Q = torch.zeros_like(W)
    for b0 in range(0, cols, GPTQ_BLOCK):
        b1 = min(b0 + GPTQ_BLOCK, cols)
        Wb, Hb = W[:, b0:b1].clone(), Hinv[b0:b1, b0:b1]
        Err = torch.zeros_like(Wb)
        for j in range(b1 - b0):
            q = mxfp4_quantise(Wb[:, j:j + 1], scales[:, b0 + j:b0 + j + 1])  # round this column
            Q[:, b0 + j:b0 + j + 1] = q
            err = (Wb[:, j:j + 1] - q) / Hb[j, j]
            Wb[:, j:] -= err @ Hb[j:j + 1, j:]  # spread its error onto the rest of the block
            Err[:, j:j + 1] = err
        W[:, b1:] -= Err @ Hinv[b0:b1, b1:]  # and the block's errors onto the columns after the block
    return Q[:, torch.argsort(order)]  # back to the original column order


# --- MR-GPTQ reference --------------------------------------------------------------------------------------
# MR-GPTQ (Egiazarian et al. 2025, "Bridging the Gap Between Promise and Performance for Microscaling FP4
# Quantization", arXiv 2509.23202), reference implementation IST-DASLab/FP-Quant, commit d2e3092:
#   Quantizer (mxfp, e8m0 scales with 4/3):  https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/quantizer.py
#   GPTQ (with quantization_order=activation): https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/quantization/gptq.py
#   block Hadamard:                           https://github.com/IST-DASLab/FP-Quant/blob/d2e3092f968262c4de5fb050e1aef568a280dadd/src/transforms/transforms.py#L67

def reference_mrgptq():
    """FP-Quant's Quantizer and GPTQ classes, imported from a local clone. Its gptq.py also imports transformers
    and fast_hadamard_transform for model loading, which is not used here: empty stand-in modules replace them."""
    import types

    class Stub(types.ModuleType):  # any attribute, call or subscript is another stub
        __path__ = []
        def __getattr__(self, name): return Stub(name)
        def __call__(self, *args, **kwargs): return self
        def __getitem__(self, key): return self

    class StubFinder:  # import transformers.<anything> and fast_hadamard_transform as stubs
        @staticmethod
        def find_spec(name, path=None, target=None):
            if name.split('.')[0] in ('transformers', 'fast_hadamard_transform'):
                import importlib.machinery
                return importlib.machinery.ModuleSpec(name, StubFinder)
        @staticmethod
        def create_module(spec): return Stub(spec.name)
        @staticmethod
        def exec_module(module): pass

    if FPQUANT not in sys.path:
        sys.meta_path.insert(0, StubFinder)
        sys.path.insert(0, FPQUANT)
    from src.quantization.gptq import GPTQ
    from src.quantization.quantizer import Quantizer
    return Quantizer, GPTQ


@torch.no_grad()
def check_against_reference(name, Wt, H, Q):
    """check 6: our MR-GPTQ result Q for the transformed weight Wt [rows, cols] and Hessian H (fp64) against the
    reference's. Bit-exact when the reference is given our inverse Hessian (the only step done in different
    precision: the reference inverts in fp32, we in fp64); with its own fp32 inverse it is printed for comparison."""
    Quantizer, GPTQ = reference_mrgptq()
    quantizer = Quantizer(bits=4, format='mxfp', granularity='group', group_size=32, observer='minmax',
                          scale_precision='e8m0')
    scales = mxfp4_scales(Wt, four_thirds=True)
    ref_scales, zeros = quantizer.get_quantization_params(Wt)
    if not torch.equal(ref_scales, scales):
        fail(f'{name}: mxfp4 scales differ from the reference')
    if not torch.equal(quantizer(Wt, ref_scales, zeros), mxfp4_quantise(Wt, per_value(scales))):
        fail(f'{name}: RTN differs from the reference')

    def run(H_ref, our_hinv):
        layer = torch.nn.Linear(Wt.shape[1], Wt.shape[0], bias=False, device=DEV)
        layer.weight.data = Wt.clone()
        handle = GPTQ(layer, quantizer, quantization_order='activation', rel_damp=GPTQ_DAMP, block_size=GPTQ_BLOCK)
        handle.H = H_ref.clone()
        if our_hinv:
            handle._get_hessian_inverse = lambda: gptq_hinv(handle.H)  # handle.H is reordered by then
        return handle.quantize()[0]

    if not torch.equal(run(H, our_hinv=True), Q):
        fail(f'{name}: MR-GPTQ differs from the reference (with our inverse Hessian)')
    ref = run(H.float(), our_hinv=False)

    def output_error(q):  # relative error of x W^T on the calibration data
        d = (q - Wt).double()
        return ((d @ H * d).sum() / ((Wt.double() @ H) * Wt.double()).sum()).item()
    same = (ref == Q).float().mean().item()
    print(f'{name:15s} reference ok; with its fp32 inverse: {same:.2%} of weights equal, '
          f'output error {output_error(ref):.3e} vs ours {output_error(Q):.3e}', flush=True)


class Stats:
    """Calibration statistics of one layer's input x, over all batches: H = x^T x (fp32 per batch, summed in
    fp64), per-channel max|x| and max|x R|."""

    def __init__(self, rotation):
        self.rotation, self.H, self.amax, self.amax_rot = rotation, 0, 0, 0

    def add(self, x):
        x = x.reshape(-1, x.shape[-1]).float()
        self.H = self.H + (x.T @ x).double()
        self.amax = torch.maximum(torch.as_tensor(self.amax, device=DEV), x.abs().amax(0))
        self.amax_rot = torch.maximum(torch.as_tensor(self.amax_rot, device=DEV),
                                      apply_transform(x, self.rotation).abs().amax(0))


def quantised_linear(W, quantised, four_thirds):
    """The linear(t, x) of a block (run_block) with unquantised weights W and quantised layers
    {layer type: (act_transform, quantised fp16 weight)}: as slorado runs the saved model with fq.env
    (four_thirds: FQ_FORMAT=mxfp4_43)."""
    def linear(t, x):
        if t in quantised:
            act_transform, Qh = quantised[t]
            return fake_quant_activation(x, act_transform, four_thirds) @ Qh.T
        return x @ W[t].T
    return linear


# --- model files and slorado ------------------------------------------------------------------------------

def save_model(out, new_weights):
    """Copy of MODEL in <out>: files in new_weights {file: fp16 tensor} replaced, all others symlinked."""
    os.makedirs(out)
    for f in os.listdir(MODEL):
        if f in new_weights:
            mod, p = load_weight(f'{MODEL}/{f}')
            with torch.no_grad():
                p.copy_(new_weights[f].float().cpu())
            torch.jit.save(mod, f'{out}/{f}')
        else:
            os.symlink(f'{MODEL}/{f}', f'{out}/{f}')


def basecall(model, reads, fastq, env, batch=BATCH):
    env = {**{key: val for key, val in os.environ.items() if not key.startswith('FQ_')}, **env}
    with open(fastq + '.log', 'w') as log:
        subprocess.run(['./slorado', 'basecaller', '-x', 'cuda:0', '-C', str(batch), '-o', fastq, model, reads],
                       env=env, stdin=subprocess.DEVNULL, stderr=log, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out')
    ap.add_argument('--layers', default='qkv_proj,up_proj,down_proj', help='layer types, in every block')
    ap.add_argument('--smooth', choices=['before', 'after'], help='SmoothQuant before or after the rotation')
    ap.add_argument('--alpha', type=float, default=0.5, help='SmoothQuant migration strength')
    ap.add_argument('--gptq', action='store_true', help='GPTQ (default RTN)')
    ap.add_argument('--mrgptq', action='store_true', help='MR-GPTQ: GPTQ with act order, and 4/3 scales')
    ap.add_argument('--check', metavar='READS', help='end-to-end check in slorado on these reads (small blow5)')
    ap.add_argument('--check-model', action='store_true', help='check the transformer copy here against slorado')
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    types = a.layers.split(',')
    if a.mrgptq and a.smooth:
        sys.exit('--mrgptq is without --smooth')
    a.gptq = a.gptq or a.mrgptq

    # 1. make rotations for activations, one per input dim size
    # only saved for slorado for fake quant now
    # can be optimised into kernel later
    os.makedirs(f'{out}/rot')
    rng = np.random.default_rng(SEED)
    R = {}  # dim -> rotation blocks [dim / 32, 32, 32]
    for dim in (512, 2048):
        r = make_rotation(dim, rng).astype(np.float32)
        r.tofile(f'{out}/rot/R_{dim}.f32')
        R[dim] = torch.from_numpy(r).to(DEV)
        rd = R[dim].double()
        err = (rd @ rd.transpose(1, 2) - torch.eye(32, device=DEV, dtype=torch.float64)).abs().max().item()
        if err > 1e-5:  # check 1
            fail(f'R_{dim} is not orthogonal: max |R R^T - I| = {err:.1e}')

    # 2. block by block: calibrate on the quantised model's inputs, quantise, run the quantised block
    X = torch.from_numpy(np.fromfile(CALIB_INPUT, dtype=np.float16)).view(-1, TOKENS, 512).to(DEV)  # X_0
    new_weights, rtn_weights, weight_transforms = {}, {}, {}
    quantised_blocks = []  # block -> its quantised layers (for check 5)
    for i in range(DEPTH):
        W = block_weights(i)

        # 2a. statistics of the inputs of block i's layers, block i unquantised
        stats = {t: Stats(R[WEIGHT_FILE[t][1]]) for t in types}

        def linear(t, x):
            if t in stats:
                stats[t].add(x)
            return x @ W[t].T
        for b in range(0, X.shape[0], BATCH):  # (the outputs are not kept)
            run_block(X[b:b + BATCH], W, linear)

        # 2b. quantise block i's layers: transform the weight (rotate, and smooth with --smooth), RTN or GPTQ
        quantised = {}  # layer type -> (act_transform, quantised fp16 weight)
        for t in types:
            name = f'tx{i}.{t}'
            wfile, dim = WEIGHT_FILE[t]
            wfile = wfile.format(i=i)
            Wf = W[t].float()  # fp16 at run time
            act_transform, weight_transform = input_transform(Wf, R[dim], a.smooth, a.alpha, stats[t])
            if a.smooth:  # slorado's FQ_ROT uses it for this layer's x
                act_transform.cpu().numpy().tofile(f'{out}/rot/{name}.a.f32')
                weight_transforms[name] = weight_transform

            Wt = apply_transform(Wf, weight_transform)  # transform the weight's input dim (fp32, as slorado would)
            # from the transformed weight, one per row and 32 columns
            scales = per_value(mxfp4_scales(Wt, four_thirds=a.mrgptq))
            rtn = mxfp4_quantise(Wt, scales)
            if a.gptq:
                act_f64 = torch.block_diag(*act_transform.double())  # the full dim x dim A
                H = act_f64.T @ stats[t].H @ act_f64  # Hessian of the transformed input x A
                Q = gptq(Wt, H, scales, act_order=a.mrgptq)
                eye = torch.eye(dim, device=DEV, dtype=torch.float64)
                if not torch.equal(gptq(Wt, eye, scales, act_order=a.mrgptq), rtn):
                    fail(f'{name}: GPTQ with H = I is not RTN')  # check 3
                if a.mrgptq:
                    check_against_reference(name, Wt, H, Q)  # check 6
            else:
                Q = rtn

            # check 1: same output with both sides transformed (fp64, so fp32 rounding with wide smoothing scales
            # doesn't count)
            x = torch.randn(64, dim, device=DEV, dtype=torch.float64)
            W64 = Wf.double()
            Wt64 = apply_transform(W64, weight_transform.double())
            rel = (apply_transform(x, act_transform.double()) @ Wt64.T - x @ W64.T).norm() / (x @ W64.T).norm()
            if rel > 1e-4:
                fail(f'{name}: the transform changes the output (relative error {rel:.1e})')

            # check 2: the saved weights are on the mxfp4 grid (to fp16 precision: with 4/3 scales the grid values
            # need more mantissa bits than fp16 has, as slorado's fp16 activations do too)
            Qh = Q.half()
            if not torch.equal(mxfp4_quantise(Qh.float(), scales).half(), Qh):
                fail(f'{name}: saved fp16 weights are off the mxfp4 grid')

            new_weights[wfile], rtn_weights[wfile] = Qh, rtn.half()
            quantised[t] = (act_transform.float(), Qh)

        # 2c. X_{i+1}: block i quantised, as slorado runs the saved model with fq.env
        run_all(X, W, quantised_linear(W, quantised, a.mrgptq))
        quantised_blocks.append(quantised)
        print(f'tx{i} ok', flush=True)
    del X

    # 3. the model copy and the slorado settings to run it
    save_model(f'{out}/model', new_weights)
    env = {'FQ_FORMAT': 'mxfp4_43' if a.mrgptq else 'mxfp4', 'FQ_LAYERS': ','.join(f'tx*.{t}' for t in types), 'FQ_TARGET': 'a',
           'FQ_ROT': f'{out}/rot', 'FQ_ROT_W': '0'}
    with open(f'{out}/fq.env', 'w') as f:
        f.writelines(f'{key}={val}\n' for key, val in env.items())

    # 4. check 4: transformed RTN weights from here vs slorado transforming and quantising the weights itself
    if a.check:
        c = f'{out}/check'
        save_model(f'{c}/rtn_model', rtn_weights)
        os.makedirs(f'{c}/rot')  # out/rot plus the weight transforms, for slorado's own weight path
        for f in os.listdir(f'{out}/rot'):
            os.symlink(f'{out}/rot/{f}', f'{c}/rot/{f}')
        for name, weight_transform in weight_transforms.items():
            weight_transform.cpu().numpy().tofile(f'{c}/rot/{name}.w.f32')
        basecall(f'{c}/rtn_model', a.check, f'{c}/here.fastq', env)
        basecall(MODEL, a.check, f'{c}/slorado.fastq', {**env, 'FQ_ROT': f'{c}/rot', 'FQ_TARGET': 'wa', 'FQ_ROT_W': '1'})
        if not filecmp.cmp(f'{c}/here.fastq', f'{c}/slorado.fastq', shallow=False):
            fail(f'fastqs differ, see {c}')
        print('check 4 ok: identical fastqs')

    # 5. check 5: the quantised blocks here against slorado running the saved model
    if a.check_model:
        c = f'{out}/check_model'
        os.makedirs(c)
        basecall(f'{out}/model', TEST_READS, f'{c}/reads.fastq', {**env, 'FQ_TXDUMP': c}, batch=1)
        blocks = load_blocks(f'{c}/tx_blocks.f16')
        for i in range(DEPTH):
            W = block_weights(i)
            out_i = run_block(blocks[i], W, quantised_linear(W, quantised_blocks[i], a.mrgptq))
            identical, max_diff = compare_output(f'tx{i} quantised', out_i, blocks[i + 1], CHECK_MODEL_RTOL,
                                                 CHECK_MODEL_ATOL, CHECK_MODEL_IDENTICAL)
            print(f'tx{i} quantised: {identical:.2%} identical, max difference {max_diff:.1e}')
        print('check 5 ok: every quantised block matches slorado', flush=True)

    print(f'done. run: env $(cat {out}/fq.env) ./slorado basecaller -x cuda:0 {out}/model <reads.blow5>')


if __name__ == '__main__':
    main()
