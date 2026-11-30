#!/usr/bin/env python3
"""GPTQ for the transformer linear layers of a dorado/slorado model, matching slorado's fake quant.

Writes a copy of <model dir> (unchanged files are symlinked) in which the selected weights are replaced
by GPTQ-quantised (stored dequantised) values. Run slorado on it with FQ_TARGET=a (or FQ_FORMAT unset for
weight-only), so the weights are not quantised a second time; activations are fake-quantised as usual.

Hessians come from a slorado calibration dump (FQ_CALIB=<dir>, fp16 model, FQ_FORMAT unset): H = X^T X of
each layer's input over the calibration reads. All layers use H from the unquantised model (non-sequential
GPTQ). Weight scales are per row (output channel), fixed from the weights before GPTQ exactly as slorado's
RTN does, so --identity-h (H = I, where GPTQ reduces to RTN) must reproduce slorado's RTN weights exactly:
    model_rtn = fq_gptq.py --identity-h ...;  slorado FQ_TARGET=a on model_rtn == slorado FQ_TARGET=w on model

Weights are fp16 at run time: they are rounded to fp16 first, and the result is cast to fp16 as fake_quant.h does.

usage: fq_gptq.py <model dir> <calib dir> <out dir> --format int8|fp8_e4m3|fp8_e5m2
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


# --- per-row fake quant, the same arithmetic as thirdparty/dorado/fake_quant.h (gran 0) -----------------
def row_scales(w, fmt):
    """One scale per row, from the row absmax (fake_quant.h)."""
    amax = w.abs().amax(1)
    if fmt == 'int8':
        return (amax / 127).clamp_min(1e-12)
    if fmt in ('fp8_e4m3', 'fp8_e5m2'):
        return (amax / (448.0 if fmt == 'fp8_e4m3' else 57344.0)).clamp_min(1e-12)
    raise ValueError(f'unsupported format {fmt}')


def quantise(w, scale, fmt):
    """Fake-quantise columns w [rows, k] with per-row scale [rows] (fp32 in, fp32 out)."""
    if fmt == 'int8':
        zp = torch.zeros(scale.shape, dtype=torch.int32, device=w.device)
        return torch.fake_quantize_per_channel_affine(w, scale, zp, 0, -127, 127)
    e4m3 = fmt == 'fp8_e4m3'
    s = scale[:, None]
    # GPTQ updates can push a weight past its row's original absmax: saturate like int8's clamp.
    # For RTN (no updates) |w / s| <= max already, so this is the same as fake_quant.h.
    m = 448.0 if e4m3 else 57344.0
    v = (w / s).clamp(-m, m)
    return v.to(torch.float8_e4m3fn if e4m3 else torch.float8_e5m2).to(torch.float32) * s


# --- GPTQ (Frantar et al. 2022, reference implementation structure) -------------------------------------
@torch.no_grad()
def gptq(W, H, fmt, damp=0.01, block=128, act_order=False):
    """W [out, in] fp32, H [in, in] fp64. Returns the fake-quantised W (fp32) and stats."""
    W = W.clone()
    H = H.clone().to(torch.float64)
    scale = row_scales(W, fmt)  # fixed before any update, as slorado RTN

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
            q = quantise(w, scale, fmt)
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
    ap.add_argument('--format', required=True, choices=['int8', 'fp8_e4m3', 'fp8_e5m2'])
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
