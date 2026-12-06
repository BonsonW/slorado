#!/usr/bin/env python3
"""GPTQ for the transformer linear layers of a dorado/slorado model, matching slorado's fake quant.

Writes a copy of <model dir> (unchanged files are symlinked) in which the selected weights are replaced
by GPTQ-quantised (stored dequantised) values. Run slorado on it with FQ_TARGET=a (or FQ_FORMAT unset for
weight-only), so the weights are not quantised a second time; activations are fake-quantised as usual.

Hessians come from a slorado calibration dump (FQ_CALIB=<dir>, fp16 model, FQ_FORMAT unset): H = X^T X of
each layer's input over the calibration reads. All layers use H from the unquantised model (non-sequential
GPTQ). Weight scales are fixed from the weights before GPTQ exactly as slorado's RTN does: fp8 formats one per
row (output channel), MX formats one shared E8M0 scale per row and 32-column block (OCP MX v1.0). So
--identity-h (H = I, where GPTQ reduces to RTN) must reproduce slorado's RTN weights exactly:
    model_rtn = fq_gptq.py --identity-h ...;  slorado FQ_TARGET=a on model_rtn == slorado FQ_TARGET=w on model

Weights are fp16 at run time: they are rounded to fp16 first, and the result is cast to fp16 as fake_quant.h does.

usage: fq_gptq.py <model dir> <calib dir> <out dir> --format fp8_e4m3|fp8_e5m2|mxfp8_e4m3|mxfp8_e5m2|mxfp4
                  [--layers tx*.qkv_proj,tx*.up_proj,tx*.down_proj] [--damp 0.01] [--block 128]
                  [--act-order] [--identity-h] [--device cuda]
"""
import argparse
import fnmatch
import json
import os
import re
import sys

import numpy as np
import torch

# slorado layer name (as used by fq()/FQ_LAYERS) -> weight file in the model dir
WEIGHT_FILE = {
    'qkv_proj': 'transformer_encoder.{i}.self_attn.Wqkv.weight.tensor',
    'up_proj': 'transformer_encoder.{i}.ff.fc1.weight.tensor',
    'down_proj': 'transformer_encoder.{i}.ff.fc2.weight.tensor',
}


# --- fake quant, the same arithmetic as thirdparty/dorado/fake_quant.h ---------------------------------
# fp8: one scale per row (gran 0). MX: one E8M0 scale per row and block of 32 columns (gran 32).
FP8_MAX = {'fp8_e4m3': 448.0, 'fp8_e5m2': 57344.0}
MX_EMAX = {'mxfp8_e4m3': 8, 'mxfp8_e5m2': 15, 'mxfp4': 2}
MX_BLOCK = 32


def row_scales(w, fmt):
    """Weight scales fixed before GPTQ: [rows] for fp8 (row absmax / max), [rows, cols / 32] for MX
    (2^(floor(log2(block absmax)) - emax), clamped to the E8M0 range)."""
    if fmt in FP8_MAX:
        return (w.abs().amax(1) / FP8_MAX[fmt]).clamp_min(1e-12)
    if fmt in MX_EMAX:
        assert w.shape[1] % MX_BLOCK == 0, w.shape
        amax = w.abs().view(w.shape[0], -1, MX_BLOCK).amax(-1)
        return torch.exp2((torch.floor(torch.log2(amax)) - MX_EMAX[fmt]).clamp(-127, 127))
    raise ValueError(f'unsupported format {fmt}')


def round_minifloat(x, emin, mbits, mx):
    """Round to a sign-magnitude minifloat grid (RNE, saturating, with subnormals), as fake_quant.h."""
    step = torch.exp2(torch.floor(torch.log2(x.abs())).clamp_min(emin) - mbits)
    return (torch.round(x / step) * step).clamp(-mx, mx)


def quantise(w, scale, fmt, col0=0):
    """Fake-quantise columns w [rows, k] (columns col0 .. col0 + k - 1 of the weight) with the scales from
    row_scales (fp32 in, fp32 out). GPTQ updates can push a weight past its original row / block absmax:
    saturate at the format max. For RTN (no updates) |w / s| <= max already, so this is fake_quant.h."""
    if fmt in FP8_MAX:
        s = scale[:, None]
        m = FP8_MAX[fmt]
        v = (w / s).clamp(-m, m)
        return v.to(torch.float8_e4m3fn if fmt == 'fp8_e4m3' else torch.float8_e5m2).to(torch.float32) * s
    s = scale[:, (col0 + torch.arange(w.shape[1], device=w.device)) // MX_BLOCK]
    v = w / s
    if fmt == 'mxfp8_e4m3':
        v = v.clamp(-448, 448).to(torch.float8_e4m3fn).to(torch.float32)
    elif fmt == 'mxfp8_e5m2':
        v = v.clamp(-57344, 57344).to(torch.float8_e5m2).to(torch.float32)
    else:  # mxfp4 (e2m1)
        v = round_minifloat(v, 0, 1, 6.0)
    return v * s


# --- GPTQ (Frantar et al. 2022, reference implementation structure) -------------------------------------
@torch.no_grad()
def gptq(W, H, fmt, damp=0.01, block=128, act_order=False):
    """W [out, in] fp32, H [in, in] fp64. Returns the fake-quantised W (fp32) and stats."""
    W = W.clone()
    H = H.clone().to(torch.float64)
    scale = row_scales(W, fmt)  # fixed before any update, as slorado RTN
    if act_order:
        assert fmt in FP8_MAX, 'act-order permutes columns, which would mix MX blocks'


    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0

    perm = None
    if act_order:
        perm = torch.argsort(torch.diag(H), descending=True)
        W, H = W[:, perm], H[perm][:, perm]

    H += damp * torch.mean(torch.diag(H)) * torch.eye(H.shape[0], dtype=H.dtype, device=H.device)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True).to(torch.float32)

    Q = torch.zeros_like(W)
    n = W.shape[1]
    for i1 in range(0, n, block):
        i2 = min(i1 + block, n)
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            w = W1[:, i:i + 1]
            q = quantise(w, scale, fmt, i1 + i)
            Q1[:, i:i + 1] = q
            err = (w - q) / Hinv1[i, i]
            W1[:, i:] -= err @ Hinv1[i:i + 1, i:]
            Err1[:, i:i + 1] = err
        Q[:, i1:i2] = Q1
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]

    if perm is not None:
        Q = Q[:, torch.argsort(perm)]
    return Q


def load_weight(path):
    m = torch.jit.load(path, map_location='cpu')
    (p,) = list(m.parameters())
    return m, p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('model')
    ap.add_argument('calib')
    ap.add_argument('out')
    ap.add_argument('--format', required=True, choices=list(FP8_MAX) + list(MX_EMAX))
    ap.add_argument('--layers', default='tx*.qkv_proj,tx*.up_proj,tx*.down_proj')
    ap.add_argument('--damp', type=float, default=0.01)
    ap.add_argument('--block', type=int, default=128)
    ap.add_argument('--act-order', action='store_true')
    ap.add_argument('--identity-h', action='store_true', help='H = I: reduces to RTN (correctness check)')
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()

    pats = a.layers.split(',')
    index = {}
    with open(f'{a.calib}/index.tsv') as f:
        for line in f:
            name, k, n = line.split()
            index[name] = (int(k), int(n))
    names = sorted((n for n in index if any(fnmatch.fnmatchcase(n, p) for p in pats)),
                   key=lambda n: (int(re.match(r'tx(\d+)\.', n).group(1)) if re.match(r'tx\d+\.', n) else -1, n))
    if not names:
        sys.exit(f'no calibrated layer matches {a.layers}')

    os.makedirs(a.out, exist_ok=False)
    model = os.path.abspath(a.model)
    replaced = {}
    for name in names:
        m = re.fullmatch(r'tx(\d+)\.(\w+)', name)
        if not m or m.group(2) not in WEIGHT_FILE:
            sys.exit(f'do not know the weight file of layer {name}')
        wf = WEIGHT_FILE[m.group(2)].format(i=m.group(1))
        k, _ = index[name]
        mod, p = load_weight(f'{model}/{wf}')
        W = p.detach().to(torch.float16).to(torch.float32).to(a.device)  # run-time weights are fp16
        assert W.shape[1] == k, (name, W.shape, k)
        if a.identity_h:
            H = torch.eye(k, dtype=torch.float64, device=a.device)
        else:
            H = torch.from_numpy(np.fromfile(f'{a.calib}/{name}.H.f64', dtype=np.float64).reshape(k, k)).to(a.device)
        Q = gptq(W, H, a.format, a.damp, a.block, a.act_order)
        Qh = Q.to(torch.float16)  # fake_quant.h also computes in fp32 and casts the result to the fp16 weight dtype
        rtn = quantise(W, row_scales(W, a.format), a.format)
        # proxy for layer output error: tr((W-Q) H (W-Q)^T) relative to that of RTN
        Hc = H.to(torch.float32)
        e = lambda D: torch.einsum('ij,jk,ik->', D, Hc, D).item()
        stats = {'w_changed_vs_rtn': (Q != rtn).float().mean().item(),
                 'out_err_rel_rtn': e(W - Q) / max(e(W - rtn), 1e-30)}
        with torch.no_grad():
            p.copy_(Qh.to(torch.float32).cpu())
        torch.jit.save(mod, f'{a.out}/{wf}')
        replaced[wf] = {'layer': name, **stats}
        print(f'{name:16s} -> {wf}: {stats["w_changed_vs_rtn"] * 100:5.1f}% weights differ from RTN, '
              f'output error {stats["out_err_rel_rtn"]:.3f} x RTN', flush=True)

    for f in os.listdir(model):
        if f not in replaced:
            os.symlink(f'{model}/{f}', f'{a.out}/{f}')
    with open(f'{a.out}/gptq_info.json', 'w') as f:
        json.dump({'model': model, 'calib': os.path.abspath(a.calib), 'args': vars(a), 'layers': replaced}, f, indent=1)


if __name__ == '__main__':
    main()
