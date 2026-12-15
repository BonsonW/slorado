"""A copy of slorado's transformer block (TxEncoderImpl::forward, sup@v5.2.0, fp16), with the linear layers passed
in so a caller can collect their inputs or quantise them.

Test: python3 tx_model.py, from the slorado directory, runs each block on slorado's input of it and compares the
output with slorado's (TEST_DATA, a slorado FQ_TXDUMP of one chunk of TEST_READS).
"""
import sys

import numpy as np
import torch

MODEL = '/data/bonwon/dev/slorado/models/dna_r10.4.1_e8.2_400bps_sup@v5.2.0'
DEPTH = 18  # transformer blocks
DEV = 'cuda'
BATCH = 64  # chunks per forward pass (as slorado -C 64)
TOKENS = 1024  # per chunk: chunksize 12288 / conv stride 12
HEADS, HEAD_DIM = 8, 64
WINDOW = (127, 128)  # attn_window: query t sees keys t - 127 .. t + 128
ATTN_SPLITS = 12  # slorado's num_splits
# TEST_DATA: every block's input and the last block's output for one chunk, fp16 [19, 1, 1024, 512]. Made with
#   FQ_TXDUMP=test/tx_model_dat ./slorado basecaller -x cuda:0 -C 1 -o /dev/null <MODEL> <TEST_READS>
TEST_READS = 'test/PGXXXX230339/reads_1.blow5'
TEST_DATA = 'test/tx_model_dat/tx_blocks.f16'
TEST_RTOL, TEST_ATOL = 2e-3, 1e-3  # a block output value v may differ from slorado's by 1e-3 + 2e-3 |v|
TEST_IDENTICAL = 0.99  # smallest fraction of a block output that is bit-identical to slorado's


def load_weight(path):
    """The weight files are TorchScript modules holding one parameter: returns (module, parameter)."""
    m = torch.jit.load(path, map_location='cpu')
    (p,) = list(m.parameters())
    return m, p


def block_weights(i):
    """Block i's weights, fp16 on the GPU, as slorado runs them."""
    def load(f):
        return load_weight(f'{MODEL}/transformer_encoder.{i}.{f}.tensor')[1].detach().half().to(DEV)
    return {'qkv_proj': load('self_attn.Wqkv.weight'), 'out_w': load('self_attn.out_proj.weight'),
            'out_b': load('self_attn.out_proj.bias'), 'up_proj': load('ff.fc1.weight'),
            'down_proj': load('ff.fc2.weight'), 'norm1': load('norm1.weight'), 'norm2': load('norm2.weight'),
            'alpha': load('deepnorm_alpha').float().item()}


# The rotary angles, cos and sin are computed in fp16 on the GPU, as slorado does (RotaryEmbeddingImpl builds them
# with the model's fp16 options), then kept as fp32. fp16 angles are coarse (steps of 0.5 at position 1023), so
# this is not the same as rounding exact tables.
_inv_freq = torch.pow(10000.0, torch.arange(0, HEAD_DIM, 2, dtype=torch.half, device=DEV) / HEAD_DIM).reciprocal()
_angles = torch.arange(2048, dtype=torch.half, device=DEV).outer(_inv_freq)[:TOKENS]  # [tokens, 32]
ROT_COS, ROT_SIN = torch.cos(_angles).float()[None, :, None, :], torch.sin(_angles).float()[None, :, None, :]
_t = torch.arange(TOKENS, device=DEV)
ATTN_MASK = ((_t[None, :] - _t[:, None]) >= -WINDOW[0]) & ((_t[None, :] - _t[:, None]) <= WINDOW[1])


def rotary(x):
    """x [N, tokens, heads, 64] fp16: rotary embedding on the two halves of each head (openfish rotary_emb)."""
    x0, x1 = x[..., :32].float(), x[..., 32:].float()
    return torch.cat([x0 * ROT_COS - x1 * ROT_SIN, x0 * ROT_SIN + x1 * ROT_COS], -1).half()


def deepnorm(x, residual, alpha, weight):
    """RMSNorm(x + alpha * residual) * weight, in fp32, to fp16 (openfish rmsnorm)."""
    v = x.float() + residual.float() * alpha
    return (v * torch.rsqrt(v.square().mean(-1, keepdim=True) + 1e-5) * weight.float()).half()


def attention(qkv):
    """qkv [3, N, heads, tokens, 64] (slorado's permuted layout) -> attention output [N, tokens, 512], as slorado:
    12 slices of queries, each with its keys qb - 128 .. qe + 126 and its part of the window mask. (So the last
    query of a slice does not see its key t + 128 that the mask allows; slorado does the same.)"""
    N = qkv.shape[1]
    out = torch.empty(N, TOKENS, HEADS * HEAD_DIM, dtype=qkv.dtype, device=qkv.device)
    out_heads = out.view(N, TOKENS, HEADS, HEAD_DIM).transpose(1, 2)
    step = -(-TOKENS // ATTN_SPLITS)
    step = -(-step // 4) * 4  # pad_to(div_round_up(T, num_splits), 4)
    for qb in range(0, TOKENS, step):
        qe = min(TOKENS, qb + step)
        kb, ke = max(0, qb - WINDOW[1]), min(TOKENS, qe + WINDOW[0])
        out_heads[:, :, qb:qe] = torch.nn.functional.scaled_dot_product_attention(
            qkv[0, :, :, qb:qe], qkv[1, :, :, kb:ke], qkv[2, :, :, kb:ke], ATTN_MASK[qb:qe, kb:ke])
    return out


@torch.no_grad()
def run_block(x, W, linear):
    """One transformer block on x [N, tokens, 512] (fp16). W: block_weights(i). linear(t, x) computes layer t
    (qkv_proj, up_proj, down_proj) on its input x: x W[t]^T, or what the quantised layer does."""
    N = x.shape[0]
    qkv = linear('qkv_proj', x).view(N, TOKENS, 3, HEADS, HEAD_DIM)
    qkv[:, :, 0], qkv[:, :, 1] = rotary(qkv[:, :, 0]), rotary(qkv[:, :, 1])  # in place, as openfish
    # (linear adds the bias inside the multiply: one fp16 rounding, where x @ W^T + b has two)
    attn = torch.nn.functional.linear(attention(qkv.permute(2, 0, 3, 1, 4)), W['out_w'], W['out_b'])
    x = deepnorm(attn, x, W['alpha'], W['norm1'])
    up = linear('up_proj', x).float()
    y, gate = up[..., :2048], up[..., 2048:]
    hidden = (gate / (1 + torch.exp(-gate)) * y).half()  # silu(gate) * y (openfish silu_mul)
    return deepnorm(linear('down_proj', hidden), x, W['alpha'], W['norm2'])


def run_all(X, W, linear):
    """run_block over all chunks of X [chunks, tokens, 512], in place (chunks are independent)."""
    for b in range(0, X.shape[0], BATCH):
        X[b:b + BATCH] = run_block(X[b:b + BATCH], W, linear)


# --- test against slorado ---------------------------------------------------------------------------------

def load_blocks(path):
    """slorado's FQ_TXDUMP, [blocks + 1, chunks, tokens, 512] fp16 on the GPU: [i] is slorado's input of block i,
    which is its output of block i - 1."""
    return torch.from_numpy(np.fromfile(path, dtype=np.float16)).view(DEPTH + 1, -1, TOKENS, 512).to(DEV)


def compare_output(name, out, out_slorado, rtol=TEST_RTOL, atol=TEST_ATOL, min_identical=TEST_IDENTICAL):
    """Stops unless block output out is close to slorado's (torch.testing.assert_close) and at least min_identical
    of it is bit-identical. Returns (fraction identical, largest difference)."""
    torch.testing.assert_close(out, out_slorado, rtol=rtol, atol=atol, msg=lambda m: f'{name}: {m}')
    identical = (out == out_slorado).float().mean().item()
    if identical < min_identical:
        sys.exit(f"CHECK FAILED: {name}: only {identical:.2%} of the output is identical to slorado's")
    return identical, (out.float() - out_slorado.float()).abs().max().item()


def main():
    blocks = load_blocks(TEST_DATA)
    for i in range(DEPTH):
        W = block_weights(i)
        out = run_block(blocks[i], W, lambda t, x: x @ W[t].T)
        identical, max_diff = compare_output(f'tx{i}', out, blocks[i + 1])
        print(f'tx{i} ok: {identical:.2%} identical, max difference {max_diff:.1e}')
    print('ok: every block matches slorado')


if __name__ == '__main__':
    main()
