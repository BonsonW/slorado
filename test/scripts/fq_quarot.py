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
(alpha 0.5), from the calibration dump's per-channel absmax of the activations and the weight's column absmax.
With S = diag(s), smoothing and the rotation combine into one transform per layer: activations x A, weights W B
(act_transform and weight_transform in the code),
    before (smooth, then rotate)   A = S^-1 R   B = S R      max|x_j| of x,   max|W_j| of W
    after  (rotate, then smooth)   A = R S^-1   B = R S      max|x_j| of x R, max|W_j| of W R
and A B^T = I in both, so (x A)(W B)^T = x W^T. A depends on the layer, so it is saved per layer as
rot/<layer>.a.f32, which slorado's FQ_ROT uses instead of the shared R_<dim>.f32. The max of x R for "after" comes
from the slorado calibration dump (FQ_CALIB=1), taken with the same R (checked).

mxfp4 (OCP MX v1.0, as slorado's fake_quant.h)
----------------------------------------------
Each block of 32 values along a row shares one power-of-two scale, 2^(floor(log2(block absmax)) - 2), and each
value / scale is rounded to the nearest fp4 (e2m1) value: 0, 0.5, 1, 1.5, 2, 3, 4, 6 (and negatives). The weight
scales are fixed from W R before any GPTQ update, exactly as slorado's RTN computes them.

GPTQ (Frantar et al. 2022)
--------------------------
Quantises W B (W R without smoothing) one input column at a time, left to right. After rounding a column, its rounding error is spread
onto the columns not yet quantised, weighted by the inverse Hessian, so the layer output x W^T changes as little
as possible on the calibration data. The Hessian of the transformed input x A is
(x A)^T (x A) = A^T (x^T x) A = A^T H A, with H = x^T x from the slorado calibration dump (FQ_CALIB).
With H = I there is nothing to spread the error along and GPTQ is exactly RTN (check 3).

Checks (stops with CHECK FAILED if one fails)
---------------------------------------------
  1. R R^T = I (each block), and transforming both sides leaves a layer output unchanged (random x); with --smooth after,
     the calibration's R is this R
  2. every saved fp16 weight is on the mxfp4 grid (slorado does not re-quantise it, so it would go unnoticed)
  3. with --gptq: GPTQ with H = I gives exactly RTN
  4. with --check <reads.blow5>: basecalls the reads twice, (a) with this script's transformed RTN weights and
     fq.env, (b) with the original model and slorado transforming (with B, saved for this check as
     check/rot/<layer>.w.f32) and quantising the weights itself. The two fastqs must be identical. Run from the
     slorado directory.

usage: fq_quarot.py <out dir> [--layers qkv_proj,up_proj,down_proj] [--smooth before|after] [--alpha 0.5]
                    [--gptq] [--check <reads.blow5>]
"""
import argparse
import filecmp
import os
import subprocess
import sys

import numpy as np
import torch

MODEL = '/data/bonwon/dev/slorado/models/dna_r10.4.1_e8.2_400bps_sup@v5.2.0'
# FQ_CALIB dump (gptq_calib_230339/make_calib_rot32.sh), per layer: <layer>.H.f64 = X^T X of the layer input,
# <layer>.amax.f32 = per-channel max|X|, <layer>.amax_rot.f32 = per-channel max|X R| (R in rot/)
CALIB = '/data/bonwon/dev/gptq_calib_230339/calib_rot32'
DEPTH = 18  # transformer blocks
SEED = 0
WEIGHT_FILE = {  # layer type -> (weight file in the model dir, input dim)
    'qkv_proj': ('transformer_encoder.{i}.self_attn.Wqkv.weight.tensor', 512),
    'up_proj': ('transformer_encoder.{i}.ff.fc1.weight.tensor', 512),
    'down_proj': ('transformer_encoder.{i}.ff.fc2.weight.tensor', 2048),
}
DEV = 'cuda'
GPTQ_DAMP = 0.01  # added to the Hessian diagonal, as a fraction of its mean, so it can be inverted
GPTQ_BLOCK = 128  # columns per lazy-update block (speed only; the result is the same as one column at a time)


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

def input_transform(name, W, rotation, smooth, alpha):
    """(act_transform, weight_transform) = (A, B) for one layer: activations x -> x A, weights W -> W B,
    with A B^T = I so the layer output is unchanged."""
    if not smooth:
        return rotation, rotation
    dim = W.shape[1]
    if smooth == 'before':
        act_max = np.fromfile(f'{CALIB}/{name}.amax.f32', dtype=np.float32)
        w_max = W.abs().amax(0)  # per input channel, over the output rows
    else:
        act_max = np.fromfile(f'{CALIB}/{name}.amax_rot.f32', dtype=np.float32)
        w_max = apply_transform(W, rotation).abs().amax(0)
    act_max = torch.from_numpy(act_max).to(DEV)
    assert act_max.shape == (dim,)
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

def mxfp4_scales(W):
    """One scale per row and block of 32 columns: [rows, cols / 32]. 2 is the largest fp4 exponent (6 = 1.5 * 2^2)."""
    amax = W.abs().view(W.shape[0], -1, 32).amax(-1)
    return torch.exp2((torch.floor(torch.log2(amax)) - 2).clamp(-127, 127))


def mxfp4_quantise(cols, scales, first_col=0):
    """Rounds `cols`, the columns first_col .. first_col + cols.shape[1] - 1 of a weight, to mxfp4 with the
    weight's scales [rows, all cols / 32]. GPTQ can push a value past its block's original max: it saturates
    at +-6 * scale."""
    block = (first_col + torch.arange(cols.shape[1], device=cols.device)) // 32  # the 32-column block of each column
    col_scales = scales[:, block]  # the scale of each value
    scaled = cols / col_scales  # in fp4 units: |scaled| <= 6 unless GPTQ pushed it past
    fp4_step = torch.exp2(torch.floor(torch.log2(scaled.abs())).clamp_min(0) - 1)  # 0.5 below 2, 1 to 4, 2 to 6
    fp4 = (torch.round(scaled / fp4_step) * fp4_step).clamp(-6, 6)
    return fp4 * col_scales


# --- GPTQ -------------------------------------------------------------------------------------------------
# Adapted from the reference implementation, GPTQ.fasterquant in IST-DASLab/gptq:
#   https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/gptq.py#L60-L162
# Same steps and defaults (blocksize 128, percdamp 0.01; dead columns L77-79, damping L98-100, Cholesky L101-104,
# blocked loop L106-143). Differences: the mxfp4 scales are fixed from the whole weight before the loop (as the
# reference's static_groups, one group per 32 columns of each row) instead of its integer grid, and no actorder.

@torch.no_grad()
def gptq(W, H):
    """GPTQ-quantised copy of W [rows, cols] (fp32), with the Hessian H [cols, cols] (fp64) of the layer input."""
    W, H = W.clone(), H.clone()
    scales = mxfp4_scales(W)  # fixed from the unquantised weight

    dead = torch.diag(H) == 0  # input channels that are always 0: their weights do not matter
    H[dead, dead] = 1
    W[:, dead] = 0
    H += GPTQ_DAMP * torch.mean(torch.diag(H)) * torch.eye(H.shape[0], dtype=H.dtype, device=H.device)
    # upper Cholesky factor of H^-1: row j holds how column j's error is spread onto columns j+1 ..
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True).float()

    Q = torch.zeros_like(W)
    cols = W.shape[1]
    for b0 in range(0, cols, GPTQ_BLOCK):
        b1 = min(b0 + GPTQ_BLOCK, cols)
        Wb, Hb = W[:, b0:b1].clone(), Hinv[b0:b1, b0:b1]
        Err = torch.zeros_like(Wb)
        for j in range(b1 - b0):
            q = mxfp4_quantise(Wb[:, j:j + 1], scales, b0 + j)  # round this column
            Q[:, b0 + j:b0 + j + 1] = q
            err = (Wb[:, j:j + 1] - q) / Hb[j, j]
            Wb[:, j:] -= err @ Hb[j:j + 1, j:]  # spread its error onto the rest of the block
            Err[:, j:j + 1] = err
        W[:, b1:] -= Err @ Hinv[b0:b1, b1:]  # and the block's errors onto the columns after the block
    return Q


# --- model files and slorado ------------------------------------------------------------------------------

def load_weight(path):
    """The weight files are TorchScript modules holding one parameter: returns (module, parameter)."""
    m = torch.jit.load(path, map_location='cpu')
    (p,) = list(m.parameters())
    return m, p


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


def basecall(model, reads, fastq, env):
    env = {**{key: val for key, val in os.environ.items() if not key.startswith('FQ_')}, **env}
    with open(fastq + '.log', 'w') as log:
        subprocess.run(['./slorado', 'basecaller', '-x', 'cuda:0', '-o', fastq, model, reads],
                       env=env, stdin=subprocess.DEVNULL, stderr=log, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out')
    ap.add_argument('--layers', default='qkv_proj,up_proj,down_proj', help='layer types, in every block')
    ap.add_argument('--smooth', choices=['before', 'after'], help='SmoothQuant before or after the rotation')
    ap.add_argument('--alpha', type=float, default=0.5, help='SmoothQuant migration strength')
    ap.add_argument('--gptq', action='store_true', help=f'GPTQ with the Hessians in {CALIB} (default RTN)')
    ap.add_argument('--check', metavar='READS', help='end-to-end check in slorado on these reads (small blow5)')
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    types = a.layers.split(',')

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
        if a.smooth == 'after' and not np.array_equal(r, np.fromfile(f'{CALIB}/rot/R_{dim}.f32', dtype=np.float32).reshape(r.shape)):
            fail(f'R_{dim} is not the rotation the calibration max|x R| was taken with ({CALIB}/rot)')

    # 2. every layer: transform the weight (rotate, and smooth with --smooth), quantise it
    new_weights, rtn_weights, weight_transforms = {}, {}, {}
    for i in range(DEPTH):
        for t in types:
            name = f'tx{i}.{t}'
            wfile, dim = WEIGHT_FILE[t]
            wfile = wfile.format(i=i)
            W = load_weight(f'{MODEL}/{wfile}')[1].detach().half().float().to(DEV)  # fp16 at run time
            act_transform, weight_transform = input_transform(name, W, R[dim], a.smooth, a.alpha)
            if a.smooth:  # slorado's FQ_ROT uses it for this layer's x
                act_transform.cpu().numpy().tofile(f'{out}/rot/{name}.a.f32')
                weight_transforms[name] = weight_transform

            Wt = apply_transform(W, weight_transform)  # transform the weight's input dim (fp32, as slorado would)
            scales = mxfp4_scales(Wt)  # from the transformed weight, one per row and 32 columns
            rtn = mxfp4_quantise(Wt, scales)
            if a.gptq:
                H = torch.from_numpy(np.fromfile(f'{CALIB}/{name}.H.f64').reshape(dim, dim)).to(DEV)
                act_f64 = torch.block_diag(*act_transform.double())  # the full dim x dim A
                Q = gptq(Wt, act_f64.T @ H @ act_f64)  # Hessian of the transformed input x A
                if not torch.equal(gptq(Wt, torch.eye(dim, device=DEV, dtype=torch.float64)), rtn):
                    fail(f'{name}: GPTQ with H = I is not RTN')  # check 3
            else:
                Q = rtn

            x = torch.randn(64, dim, device=DEV)  # check 1: same output with both sides transformed
            rel = (apply_transform(x, act_transform) @ Wt.T - x @ W.T).norm() / (x @ W.T).norm()
            if rel > 1e-4:
                fail(f'{name}: the transform changes the output (relative error {rel:.1e})')

            Qh = Q.half()  # check 2: the saved weights are on the mxfp4 grid
            if not torch.equal(mxfp4_quantise(Qh.float(), scales), Qh.float()):
                fail(f'{name}: saved fp16 weights are off the mxfp4 grid')

            new_weights[wfile], rtn_weights[wfile] = Qh, rtn.half()
            print(f'{name:15s} ok', flush=True)

    # 3. the model copy and the slorado settings to run it
    save_model(f'{out}/model', new_weights)
    env = {'FQ_FORMAT': 'mxfp4', 'FQ_LAYERS': ','.join(f'tx*.{t}' for t in types), 'FQ_TARGET': 'a',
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

    print(f'done. run: env $(cat {out}/fq.env) ./slorado basecaller -x cuda:0 {out}/model <reads.blow5>')


if __name__ == '__main__':
    main()
