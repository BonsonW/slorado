#include "TxModel.h"
#include "fake_quant.h"

#include <ATen/Functions.h>
#include <ATen/TensorIndexing.h>
#include <c10/core/ScalarType.h>
#include <torch/nn/functional/padding.h>
#include <torch/nn/options/padding.h>
#include <torch/types.h>
#include <torch/version.h>

#include <cmath>
#include <ATen/ops/scaled_dot_product_attention.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <fnmatch.h>
#include <map>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <sstream>

using namespace torch::nn;
using Slice = torch::indexing::Slice;

// ===== Fake quantisation ===================================================================================
// Fake (simulated) post-training quantisation of the inputs and weights of the transformer linear layers
// tx<i>.qkv_proj, tx<i>.up_proj and tx<i>.down_proj (i = 0..depth-1; the names of the timing breakdown).
// out_proj, the linear upsample and the CRF layer are never quantised. Scales (fake_quant.h): fp8 one per row
// (per token for activations, per output channel for weights), MX one per block of 32 along the reduction dim.
// Settings, env vars read once:
//   FQ_FORMAT  none (default) | fp8_e4m3 | fp8_e5m2 | mxfp8_e4m3 | mxfp8_e5m2 | mxfp4
//   FQ_LAYERS  comma-separated glob patterns for the layer names (default "*"), e.g. "tx*.up_proj,tx*.down_proj"
//   FQ_TARGET  wa (default) | w | a: quantise weights and/or activations
//   FQ_ROT     <dir>: input transform before fake quant (see fq_matrix). For every selected layer the input x is
//              multiplied along the reduction dim by A = <dir>/<layer>.a.f32, or the shared <dir>/R_<in>.f32 if
//              there is no per-layer file, and the weight W by B = <dir>/<layer>.w.f32, or R_<in>.f32. With
//              A B^T = I (e.g. A = B = R for a rotation) x W^T = (x A)(W B)^T is unchanged and only the quantisation
//              error differs. Written by test/scripts/fq_quarot.py. Applied even with FQ_FORMAT=none (a check) or
//              FQ_TARGET=a/w: the product is only preserved if both sides are transformed.
//   FQ_ROT_W   0: do not transform weights (already transformed in the model, as fq_quarot.py saves them)
//   FQ_CALIB   1: dump calibration statistics of the layer inputs for GPTQ / SmoothQuant (see fq_calib_add)
// With any of these on, slorado must run on one device (e.g. -x cuda:0; fq() stops otherwise): there is then one
// runner thread, so the matrix cache and the calibration totals below need no locks. Sweeps run one slorado per GPU.
struct fq_cfg_t {
    std::string format = "none";
    std::vector<std::string> layers{"*"};
    bool w = true, a = true;        // FQ_TARGET
    std::string rot_dir;            // FQ_ROT, empty = no transform
    bool rot_w = true;              // FQ_ROT_W
    bool calib = false;             // FQ_CALIB
};

static const fq_cfg_t &fq_cfg() {
    static const fq_cfg_t cfg = [] {
        fq_cfg_t c;
        if (const char *v = getenv("FQ_FORMAT")) c.format = v;
        if (const char *v = getenv("FQ_LAYERS")) {
            c.layers.clear();
            std::stringstream ss(v);
            for (std::string pat; std::getline(ss, pat, ',');) c.layers.push_back(pat);
        }
        if (const char *v = getenv("FQ_TARGET")) c.w = strchr(v, 'w'), c.a = strchr(v, 'a');
        if (const char *v = getenv("FQ_ROT")) c.rot_dir = v;
        if (const char *v = getenv("FQ_ROT_W")) c.rot_w = strcmp(v, "0") != 0;
        if (const char *v = getenv("FQ_CALIB")) c.calib = strcmp(v, "1") == 0;

        const std::vector<std::string> formats = {"none", "fp8_e4m3", "fp8_e5m2", "mxfp8_e4m3", "mxfp8_e5m2", "mxfp4"};
        if (std::find(formats.begin(), formats.end(), c.format) == formats.end()) {
            ERROR("unknown FQ_FORMAT '%s'", c.format.c_str());
            exit(EXIT_FAILURE);
        }
        if (c.format != "none" || !c.rot_dir.empty())
            INFO("fake quant: format=%s layers=%s target=%s%s rot=%s rot_w=%d", c.format.c_str(),
                 getenv("FQ_LAYERS") ? getenv("FQ_LAYERS") : "*", c.w ? "w" : "", c.a ? "a" : "",
                 c.rot_dir.empty() ? "none" : c.rot_dir.c_str(), c.rot_w);
        return c;
    }();
    return cfg;
}

// Input transforms are block diagonal with 32 x 32 blocks (the block32 rotation, also with SmoothQuant scales):
// one block per 32-channel MX block. A file holds only the blocks, fp32 [n / 32, 32, 32] row major, written by
// test/scripts/fq_quarot.py. Loaded once per file: <dir>/<layer>.<kind>.f32 if it exists (a per-layer transform;
// kind "a" for activations, "w" for weights), else the shared rotation <dir>/R_<n>.f32.
static at::Tensor fq_matrix(const std::string &dir, const std::string &layer, const char *kind, int64_t n,
                            const at::Device &device) {
    static std::map<std::string, at::Tensor> cache;  // path -> blocks (on the one device)
    static bool logged_per_layer = false;

    std::string path = dir + "/" + layer + "." + kind + ".f32";
    const bool per_layer = access(path.c_str(), R_OK) == 0;
    if (!per_layer) path = dir + "/R_" + std::to_string(n) + ".f32";

    auto &m = cache[path];
    if (!m.defined()) {
        auto blocks = torch::empty({n / 32, 32, 32}, torch::kFloat);
        FILE *fp = fopen(path.c_str(), "rb");
        const size_t count = blocks.numel();
        // exactly n / 32 blocks: also rejects an old dense [n, n] file
        if (!fp || fread(blocks.data_ptr(), sizeof(float), count, fp) != count || fgetc(fp) != EOF) {
            ERROR("cannot read %s as %ld blocks of 32 x 32 floats", path.c_str(), (long)(n / 32));
            exit(EXIT_FAILURE);
        }
        fclose(fp);
        m = blocks.to(device);
        if (!per_layer) {
            INFO("fake quant: transform %s on %s", path.c_str(), device.str().c_str());
        } else if (!logged_per_layer) {
            INFO("fake quant: per-layer transforms from %s on %s", dir.c_str(), device.str().c_str());
            logged_per_layer = true;
        }
    }
    return m;
}

// x [.., n] (fp32) -> x M: each 32-channel block of x times its 32 x 32 block of M, as one batched multiply.
// test/scripts/fq_quarot.py computes it the same way (apply_transform).
static at::Tensor fq_apply(const at::Tensor &x, const at::Tensor &blocks) {
    const int64_t nb = blocks.size(0);
    const auto xb = x.reshape({-1, nb, 32}).transpose(0, 1);  // [nb, tokens, 32]
    return at::bmm(xb, blocks).transpose(0, 1).reshape(x.sizes());
}

// Calibration dump for GPTQ / SmoothQuant (FQ_CALIB=1). For the input X [tokens, in] of every linear layer that
// goes through fq(), accumulated over the whole run, per layer:
//   H = X^T X               (fp32 per batch, summed in fp64)       -> <layer>.H.f64        [in x in]
//   max|X| per channel                                             -> <layer>.amax.f32     [in]
//   max|X R| per channel    (R = CALIB_ROT_DIR/R_<in>.f32, for     -> <layer>.amax_rot.f32 [in]
//                            SmoothQuant after rotation; statistics only, the forward pass is not rotated)
//   tokens                                                         -> index.tsv: "<layer> <in> <tokens>"
// written to CALIB_DIR when slorado exits. Taken before any fake quant, so run it with FQ_FORMAT unset.
// The last GPU batch may be padded with zero chunks: they add tokens but nothing to H or the maxima.
static const std::string CALIB_DIR = "/data/bonwon/dev/gptq_calib_230339/calib_rot32";
static const std::string CALIB_ROT_DIR = CALIB_DIR + "/rot";

struct fq_calib_t {
    at::Tensor H, amax, amax_rot;  // CPU: fp64, fp32, fp32
    int64_t tokens = 0;
};
// layer name -> statistics so far (one device, so one thread: no lock; also keeps the fp64 sums in a fixed
// order, so the dump is reproducible)
static std::map<std::string, fq_calib_t> calib;

static void write_tensor(const std::string &path, const at::Tensor &t) {
    const auto c = t.contiguous();
    FILE *fp = fopen(path.c_str(), "wb");
    if (!fp || fwrite(c.data_ptr(), c.element_size(), c.numel(), fp) != (size_t)c.numel()) ERROR("cannot write %s", path.c_str());
    if (fp) fclose(fp);
}

static void fq_calib_write() {
    FILE *index = fopen((CALIB_DIR + "/index.tsv").c_str(), "w");
    if (!index) { ERROR("cannot write %s/index.tsv", CALIB_DIR.c_str()); return; }
    for (const auto &[name, c] : calib) {
        write_tensor(CALIB_DIR + "/" + name + ".H.f64", c.H);
        write_tensor(CALIB_DIR + "/" + name + ".amax.f32", c.amax);
        write_tensor(CALIB_DIR + "/" + name + ".amax_rot.f32", c.amax_rot);
        fprintf(index, "%s\t%ld\t%ld\n", name.c_str(), (long)c.amax.numel(), (long)c.tokens);
    }
    fclose(index);
    fprintf(stderr, "fake quant calibration: wrote %zu layers to %s\n", calib.size(), CALIB_DIR.c_str());
}

static void fq_calib_add(const std::string &name, const at::Tensor &t) {
    // this batch's statistics, on the GPU
    const auto x = t.reshape({-1, t.size(-1)}).to(at::kFloat);
    const auto R = fq_matrix(CALIB_ROT_DIR, "", "", x.size(-1), x.device());  // always the shared R_<in>
    const auto H = at::matmul(x.t(), x).to(at::kCPU, at::kDouble);
    const auto amax = std::get<0>(x.abs().max(0)).to(at::kCPU);
    const auto amax_rot = std::get<0>(fq_apply(x, R).abs().max(0)).to(at::kCPU);

    // add them to the totals
    if (calib.empty()) std::atexit(fq_calib_write);  // first call: write everything at exit
    auto &c = calib[name];
    if (c.tokens == 0) {
        c.H = H, c.amax = amax, c.amax_rot = amax_rot;
    } else {
        c.H.add_(H);
        c.amax = at::maximum(c.amax, amax);
        c.amax_rot = at::maximum(c.amax_rot, amax_rot);
    }
    c.tokens += x.size(0);
}

// FQ_ROT: t [.., n] -> t M in fp32, M the layer's activation ("a") or weight ("w") transform, or the shared R_<n>.
// fq() quantises that fp32 result directly and casts once to the dtype of t, so the transform adds no extra fp16
// rounding to a quantised tensor (with FQ_FORMAT=none it is rounded to fp16 once).
static at::Tensor fq_transform(const std::string &name, const at::Tensor &t, bool is_weight) {
    const auto M = fq_matrix(fq_cfg().rot_dir, name, is_weight ? "w" : "a", t.size(-1), t.device());
    return fq_apply(t.to(at::kFloat), M);
}

// Called on the input (is_weight false) and weight (true) of every quantisable linear layer: returns t
// transformed and/or fake-quantised if the settings select this layer and tensor kind, else t unchanged.
static at::Tensor fq(const std::string &name, const at::Tensor &t, bool is_weight) {
    const fq_cfg_t &c = fq_cfg();
    if (c.format == "none" && c.rot_dir.empty() && !c.calib) return t;  // fake quant off: plain slorado

    // one device only (slorado runs one runner thread per device, and nothing here is locked)
    static const at::Device device = t.device();
    if (t.device() != device) {
        ERROR("fake quant (FQ_*) needs a single device, got %s and %s: run e.g. -x cuda:0",
              device.str().c_str(), t.device().str().c_str());
        std::_Exit(EXIT_FAILURE);  // skips atexit handlers, so FQ_CALIB=1 writes no partial dump over CALIB_DIR
    }

    if (!is_weight && c.calib) fq_calib_add(name, t);

    const bool transform = !c.rot_dir.empty() && (!is_weight || c.rot_w);
    const bool quantise = c.format != "none" && (is_weight ? c.w : c.a);
    const bool selected = std::any_of(c.layers.begin(), c.layers.end(),
                                      [&](const std::string &pat) { return fnmatch(pat.c_str(), name.c_str(), 0) == 0; });
    if (!selected || (!transform && !quantise)) return t;

    at::Tensor x = transform ? fq_transform(name, t, is_weight) : t;
    if (quantise) x = fake_quant(x, c.format);
    return x.to(t.scalar_type());
}

void apply_rounding(torch::Tensor &t, int remove_bits) {
    // Round Float16 tensor elements such that the last `remove_bits` of the mantissa are 0s.
    // TODO: this is slightly dangerous as it will turn numbers close to +/-65304 into +/-inf
    t.view(torch::kI16).add_(1 << (remove_bits - 1));
    t.view(torch::kI16).bitwise_and_(0x10000 - (1 << remove_bits));
}

torch::Tensor scaled_dot_product_attention_naive(
    const torch::Tensor &q,
    const torch::Tensor &k,
    const torch::Tensor &v,
    const torch::Tensor &mask
) {
    auto matmul_qk = torch::matmul(q, k.transpose(-2, -1));

    auto d_k = k.size(-1);
    matmul_qk = matmul_qk / std::sqrt(d_k);

    if (mask.defined()) {
        matmul_qk = matmul_qk + (mask.logical_not() * -1e9);
    }

    auto weights = torch::softmax(matmul_qk, -1);
    return torch::matmul(weights, v);
}

RMSNormImpl::RMSNormImpl(int hidden_size_) : hidden_size(hidden_size_) {
    weight = torch::ones({hidden_size});
    register_parameter("weight", weight, false);
}

torch::Tensor RMSNormImpl::forward(torch::Tensor x) {
    torch::Tensor rstd = torch::rsqrt(x.square().mean(-1, true).add_(eps));
    x.mul_(rstd).mul_(weight);
    return x;
}

GatedMLPImpl::GatedMLPImpl(int in_features_, int hidden_features_, tx_stats_t *_model_stats)
    : in_features(in_features_), hidden_features(hidden_features_), model_stats(_model_stats) {
    fc1 = register_module("fc1", Linear(LinearOptions(in_features, 2 * hidden_features).bias(false)));
    fc2 = register_module("fc2", Linear(LinearOptions(hidden_features, in_features).bias(false)));
};

torch::Tensor GatedMLPImpl::forward(const torch::Tensor &x) {
    torch::Tensor t;
    double a, b;
    const auto n1 = fq_name + ".up_proj", n2 = fq_name + ".down_proj";

    a = realtime();
    t = at::linear(fq(n1, x, false), fq(n1, fc1->weight, true), fc1->bias);
    if (!x.device().is_cpu()) torch::cuda::synchronize(x.device().index());
    b = realtime();
    model_stats->time_up_proj += b-a;

    a = realtime();
#ifdef USE_GPU
    auto M = t.size(0) * t.size(1);
    auto K = t.size(2) / 2;
    auto silu_o = torch::empty({t.size(0), t.size(1), K}, t.options());
    openfish_silu_mul_gpu(t.data_ptr(), silu_o.data_ptr(), M, K);
    t = silu_o;
#else
    const auto chunks = t.chunk(2, -1);
    const auto &y = chunks[0];
    const auto &gate = chunks[1];
    t = functional::silu(gate).mul_(y);
#endif
    if (!x.device().is_cpu()) torch::cuda::synchronize(x.device().index());
    b = realtime();
    model_stats->time_swiglu += b-a;

    a = realtime();
    t = at::linear(fq(n2, t, false), fq(n2, fc2->weight, true), fc2->bias);
    if (!x.device().is_cpu()) torch::cuda::synchronize(x.device().index());
    b = realtime();
    model_stats->time_down_proj += b-a;

    return t;
}

RotaryEmbeddingImpl::RotaryEmbeddingImpl(
    int dim_,
    float theta_,
    int max_seq_len_,
    const torch::TensorOptions &options_,
    tx_stats_t *stats
) :
    dim(dim_),
    max_seq_len(max_seq_len_),
    theta(theta_),
    options(options_)
{
    stats_ = stats;
    auto inv_freq = torch::pow(theta, torch::arange(0, dim, 2, options) / dim).reciprocal();
    torch::Tensor freqs = torch::arange(max_seq_len, options).outer(inv_freq);

    auto cos = torch::cos(freqs).to(torch::kFloat32).contiguous();
    auto sin = torch::sin(freqs).to(torch::kFloat32).contiguous();
    cos_buf = cos;
    sin_buf = sin;
};

torch::Tensor RotaryEmbeddingImpl::forward(torch::Tensor &qkv) {
    assert_forward_dims(qkv);
    const int batch_size = qkv.size(0);
    const int seqlen = qkv.size(1);
    const int nheads = qkv.size(3);
    const int head_dim = qkv.size(4);
    const int rotary_dim = 32;
    const int stride_batch = qkv.stride(0);
    const int stride_seq = qkv.stride(1);
    const int stride_head = qkv.stride(3);

    auto qkv_chunks = qkv.chunk(3, 2);

#ifdef USE_GPU
    if (!qkv.device().is_cpu()) {
        openfish_rotary_emb_gpu(
            qkv_chunks[0].data_ptr(),
            sin_buf.data_ptr(),
            cos_buf.data_ptr(),
            batch_size,
            seqlen,
            nheads,
            head_dim,
            rotary_dim,
            stride_batch,
            stride_seq,
            stride_head
        );
        
        openfish_rotary_emb_gpu(
            qkv_chunks[1].data_ptr(),
            sin_buf.data_ptr(),
            cos_buf.data_ptr(),
            batch_size,
            seqlen,
            nheads,
            head_dim,
            rotary_dim,
            stride_batch,
            stride_seq,
            stride_head
        );
    } else
#endif
    {
        openfish_rotary_emb_cpu(
            qkv_chunks[0].data_ptr(),
            sin_buf.data_ptr(),
            cos_buf.data_ptr(),
            batch_size,
            seqlen,
            nheads,
            head_dim,
            rotary_dim,
            stride_batch,
            stride_seq,
            stride_head,
            stats_->nthreads
        );

        openfish_rotary_emb_cpu(
            qkv_chunks[1].data_ptr(),
            sin_buf.data_ptr(),
            cos_buf.data_ptr(),
            batch_size,
            seqlen,
            nheads,
            head_dim,
            rotary_dim,
            stride_batch,
            stride_seq,
            stride_head,
            stats_->nthreads
        );
    }
    
    return qkv;
}

void RotaryEmbeddingImpl::assert_forward_dims(const torch::Tensor &qkv) const {
    // Expected shape: N, seq_len, 3, nhead, head_dim
    const int64_t seq_len = qkv.size(1);
    const int64_t three = qkv.size(2);
    const int64_t head_dim = qkv.size(4);

    bool has_error = false;
    if (seq_len > max_seq_len) {
        has_error = true;
        ERROR("RotE - maximum sequence length exceeded - len:%ld max:%ld - Your chunksize may be too large", seq_len, max_seq_len);
    }
    if (three != 3) {
        has_error = true;
        ERROR("RotE - expected constant size:3 at dim:2 found:%ld", three);
    }
    if (head_dim != dim) {
        has_error = true;
        ERROR("RotE - expected head_dim size:%ld at dim:4 found:%ld", dim, head_dim);
    }
    if (has_error) {
        exit(EXIT_FAILURE);
    }
}

MultiHeadAttentionImpl::MultiHeadAttentionImpl(
    int d_model_,
    int nhead_,
    bool qkv_bias_,
    bool out_bias_,
    const std::pair<int, int> &attn_window_,
    const torch::TensorOptions &options_,
    tx_stats_t *_model_stats
) :
    d_model(d_model_),
    nhead(nhead_),
    head_dim(d_model_ / nhead_),
    // TODO: this may benefit from fine-tuning. 8 gives good performance at chunk size 12k
    num_splits(12),
    attn_window(attn_window_),
    options(options_)
{
    wqkv = register_module("wqkv", Linear(LinearOptions(d_model, 3 * d_model).bias(qkv_bias_)));
    out_proj = register_module("out_proj", Linear(LinearOptions(d_model, d_model).bias(out_bias_)));
    const float theta = 10000.0f;
    const int64_t max_seq_len = 2048;
    rotary_emb = register_module("rotary_emb", RotaryEmbedding(head_dim, theta, max_seq_len, options, _model_stats));
    model_stats = _model_stats;
};


torch::Tensor MultiHeadAttentionImpl::get_attn_window_mask(const int64_t size) {
    const auto key = MaskKey{size, options.device()};
    if (mask_cache.find(key) == mask_cache.end()) {
        mask_cache[key] = build_attn_window_mask(size);
    }
    return mask_cache.at(key);
}

torch::Tensor MultiHeadAttentionImpl::build_attn_window_mask(const int64_t size) const {
    const auto win_upper = std::get<0>(attn_window);
    const auto win_lower = std::get<1>(attn_window);
    torch::Tensor mask = torch::ones({size, size}, options.device());
    mask.triu_(-win_upper).tril_(win_lower);
    mask = mask.to(torch::kBool);
    return mask;
};

torch::Tensor MultiHeadAttentionImpl::forward(torch::Tensor x) {
    const int64_t N = x.size(0);
    const int64_t T = x.size(1);
    const int64_t C = x.size(2);

    double a, b;
    
    a = realtime();
    const auto nqkv = fq_name + ".qkv_proj";
    auto qkv = at::linear(fq(nqkv, x, false), fq(nqkv, wqkv->weight, true), wqkv->bias)
                   .view({N, T, 3, nhead, head_dim});
    if (!x.device().is_cpu()) torch::cuda::synchronize(x.device().index());
    b = realtime();
    model_stats->time_qkv_proj += b-a;

    a = realtime();
    qkv = rotary_emb(qkv);
    if (!x.device().is_cpu()) torch::cuda::synchronize(x.device().index());
    b = realtime();
    model_stats->time_rotary += b-a;

    a = realtime();
    const auto win_upper = std::get<0>(attn_window);
    const auto win_lower = std::get<1>(attn_window);

    torch::Tensor attn_output_ntc;
#if defined USE_GPU && ((TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 4) || TORCH_VERSION_MAJOR >= 3)
    if (model_stats->use_flash) {
        float softmax_scale = 1.0 / std::sqrt(head_dim);

        auto qkv_chunks = qkv.chunk(3, 2);
        auto q = qkv_chunks[0].squeeze(2);
        auto k = qkv_chunks[1].squeeze(2);
        auto v = qkv_chunks[2].squeeze(2);
        
        auto flash_res = at::_flash_attention_forward(
            q, k, v,
            std::nullopt, std::nullopt, // cum_seq_qk
            qkv.size(1), qkv.size(1), // size_qk
            0.0, // dropout
            false, // casual
            false, // return debug mask
            softmax_scale,
            win_lower,
            win_upper,
            std::nullopt, // seqused k
            std::nullopt // alibi slopes
        );
        attn_output_ntc = std::get<0>(flash_res).reshape({N, T, C});
    } else
#endif
    {
        qkv = qkv.permute({2, 0, 3, 1, 4}); // N T 3 H D -> 3 N H T D
        attn_output_ntc = torch::empty({N, T, C}, x.options());
        auto attn_window_mask = get_attn_window_mask(T);
        auto attn_output = attn_output_ntc.view({N, T, nhead, head_dim}).transpose(1, 2);
        // // The MPS backend refuses to work on a span of the mask that doesn't have an
        // // alignment of 4 elements, so pad the amount we process each loop to that.
        const auto elems_per_split = pad_to(div_round_up(T, int64_t{num_splits}), int64_t{4});
        for (int i = 0; i < num_splits; ++i) {
            const auto qb = i * elems_per_split;
            if (qb >= T) {
                break;
            }
            const auto qe = std::min(T, qb + elems_per_split);
            const auto kvb = std::max<int64_t>(0, qb - win_lower);
            const auto kve = std::min<int64_t>(T, qe + win_upper);
            const auto q = qkv[0].slice(-2, qb, qe);
            const auto k = qkv[1].slice(-2, kvb, kve);
            const auto v = qkv[2].slice(-2, kvb, kve);
            const auto mask = attn_window_mask.index({Slice(qb, qe), Slice(kvb, kve)});
            c10::optional<torch::Tensor> opt_mask;
            // Not using the mask gets us significantly better performance, at the cost of some
            // accuracy. Accuracy loss is minimised by larger num_splits.
            opt_mask = mask;
            attn_output.slice(-2, qb, qe) = torch::scaled_dot_product_attention(q, k, v, opt_mask);
        }
    }

    if (!x.device().is_cpu()) torch::cuda::synchronize(x.device().index());
    b = realtime();
    model_stats->time_attn_core += b-a;

    a = realtime();
    x = at::linear(attn_output_ntc, out_proj->weight, out_proj->bias);
    if (!x.device().is_cpu()) torch::cuda::synchronize(x.device().index());
    b = realtime();
    model_stats->time_out_proj += b-a;

    return x;
};

TxEncoderImpl::TxEncoderImpl(const TxEncoderParams &params_, const torch::TensorOptions &options, tx_stats_t *_model_stats) : params(params_) {
    self_attn = register_module("self_attn", MultiHeadAttention(params.d_model, params.nhead, false, true, params.attn_window, options, _model_stats));
    ff = register_module("ff", GatedMLP(params.d_model, params.dim_feedforward, _model_stats));
    norm1 = register_module("norm1", RMSNorm(params.d_model));
    norm2 = register_module("norm2", RMSNorm(params.d_model));
    model_stats = _model_stats;

    const torch::Tensor deepnorm_alpha = torch::tensor(params.deepnorm_alpha);
    register_buffer("deepnorm_alpha", deepnorm_alpha);
};

torch::Tensor TxEncoderImpl::forward(torch::Tensor x) {
    torch::Tensor attn, f;
    const auto deepnorm_alpha = named_buffers()["deepnorm_alpha"];
    double a, b;

    auto run_norm = [&](RMSNorm &norm, const torch::Tensor &in, at::Tensor &weight) {
#if defined USE_GPU
        auto MN = in.size(0) * in.size(1);
        auto output = torch::empty({in.size(0), in.size(1), in.size(2)}, in.options());
        auto K = in.size(2);
        auto eps = 1e-5f;
        
        openfish_rmsnorm_gpu(
            in.contiguous().data_ptr(),
            x.contiguous().data_ptr(),
            weight.contiguous().data_ptr(),
            output.contiguous().data_ptr(),
            MN,
            K,
            deepnorm_alpha.flatten()[0].item<float>(),
            eps
        );
        x = output;
#else
        auto k = in + (x * deepnorm_alpha);
        x = norm(k);
#endif
    };

    a = realtime();
    attn = self_attn(x);
    if (!x.device().is_cpu()) torch::cuda::synchronize(x.device().index());
    b = realtime();
    model_stats->time_attn += b-a;

    a = realtime();
    run_norm(norm1, attn, norm1->weight);
    if (!x.device().is_cpu()) torch::cuda::synchronize(x.device().index());
    b = realtime();
    model_stats->time_attn_norm += b-a;

    a = realtime();
    f = ff(x);
    if (!x.device().is_cpu()) torch::cuda::synchronize(x.device().index());
    b = realtime();
    model_stats->time_mlp += b-a;

    a = realtime();
    run_norm(norm2, f, norm2->weight);
    if (!x.device().is_cpu()) torch::cuda::synchronize(x.device().index());
    b = realtime();
    model_stats->time_mlp_norm += b-a;
    
    return x;
}

TxEncoderStackImpl::TxEncoderStackImpl(const TxEncoderParams &params, const torch::TensorOptions &options, tx_stats_t *model_stats) {
    stack = Sequential();
    for (int i = 0; i < params.depth; ++i) {
        TxEncoder encoder(params, options, model_stats);
        encoder->self_attn->fq_name = encoder->ff->fq_name = "tx" + std::to_string(i);
        stack->push_back(register_module("transformer_encoder" + std::to_string(i), encoder));
    }
};

torch::Tensor TxEncoderStackImpl::forward(const torch::Tensor &x) {
    return stack->forward(x);
}

LinearUpsampleImpl::LinearUpsampleImpl(const EncoderUpsampleParams &params) : scale_factor(params.scale_factor) {
    linear = register_module("linear", Linear(LinearOptions(params.d_model, scale_factor * params.d_model).bias(true)));
};

torch::Tensor LinearUpsampleImpl::forward(const torch::Tensor &x) {
    const int64_t N = x.size(0);
    const int64_t T = x.size(1);
    const int64_t C = x.size(2);
    torch::Tensor out = linear(x).reshape({N, scale_factor * T, C});
    return out;
};

LinearScaledCRFImpl::LinearScaledCRFImpl(const CRFEncoderParams &params) {
    m_params = params;
    linear = register_module("linear", Linear(LinearOptions(m_params.insize, m_params.outsize()).bias(false)));
};

torch::Tensor LinearScaledCRFImpl::forward(const torch::Tensor &x) {
    if (!scale_applied) {
        linear->weight *= m_params.scale;
        scale_applied = true;
    }
    return linear(x);
}

TxModelImpl::TxModelImpl(const CRFModelConfig &config, const torch::TensorOptions &options, tx_stats_t *_model_stats) : m_options(options) {
    convs = register_module("convs", ::ConvStack(config.convs));
    tx_encoder = register_module("transformer_encoder", TxEncoderStack(config.tx->tx, m_options, _model_stats));
    tx_decoder = register_module("transformer_decoder", LinearUpsample(config.tx->upsample));
    crf = register_module("crf", LinearScaledCRF(config.tx->crf));
    model_stats = _model_stats;

}

torch::Tensor TxModelImpl::forward(const torch::Tensor &x) {
    torch::Tensor h;
    double a, b;

    a = realtime();
    h = convs->forward(x);
    if (!x.device().is_cpu()) torch::cuda::synchronize(x.device().index());
    b = realtime();
    model_stats->time_conv_stack += b-a;
    
    a = realtime();
    h = tx_encoder(h);
    if (!x.device().is_cpu()) torch::cuda::synchronize(x.device().index());
    b = realtime();
    model_stats->time_tx_encoder += b-a;

    a = realtime();
    h = tx_decoder(h);
    if (!x.device().is_cpu()) torch::cuda::synchronize(x.device().index());
    b = realtime();
    model_stats->time_tx_decoder += b-a;

    a = realtime();
    h = crf(h);
    if (!x.device().is_cpu()) torch::cuda::synchronize(x.device().index());
    b = realtime();
    model_stats->time_crf += b-a;

    // Returns: NTC
    return h;
}

std::vector<torch::Tensor> load_tx_model_weights(const std::string &dir, const int num_convs, const int depth) {
    auto tensors = std::vector<std::string>{};
    tensors.reserve((size_t)num_convs * 2 + (size_t)depth * 7 + 3);

    // convs
    for (int i = 0; i < num_convs; ++i) {
        const auto conv = "conv." + std::to_string(i) + ".conv.";
        tensors.push_back(conv + "weight.tensor");
        tensors.push_back(conv + "bias.tensor");
    }

    // tx encoder layers
    for (int i = 0; i < depth; ++i) {
        const auto layer = "transformer_encoder." + std::to_string(i) + ".";
        tensors.push_back(layer + "self_attn.Wqkv.weight.tensor");
        tensors.push_back(layer + "self_attn.out_proj.weight.tensor");
        tensors.push_back(layer + "self_attn.out_proj.bias.tensor");
        tensors.push_back(layer + "ff.fc1.weight.tensor");
        tensors.push_back(layer + "ff.fc2.weight.tensor");
        tensors.push_back(layer + "norm1.weight.tensor");
        tensors.push_back(layer + "norm2.weight.tensor");
    }

    // tx decoder
    tensors.push_back("upsample.linear.weight.tensor");
    tensors.push_back("upsample.linear.bias.tensor");

    // linear CRF
    tensors.push_back("crf.linear.weight.tensor");

    return load_tensors(dir, tensors);
}

ModuleHolder<AnyModule> load_tx_model(const CRFModelConfig &model_config, const torch::TensorOptions &options, tx_stats_t *model_stats, bool use_flash, int nthreads) {
    if (model_stats) {
        model_stats->use_flash = use_flash;
        model_stats->nthreads = nthreads;
    }
    auto model = TxModel(model_config, options, model_stats);
    auto state_dict = load_tx_model_weights(model_config.model_path,
                                            (int)model_config.convs.size(),
                                            model_config.tx->tx.depth);
    model->load_state_dict(state_dict);
    model->to(options.dtype().toScalarType());
    model->to(options.device());
    model->eval();

    if (use_flash) {
        INFO("%s", "flash attention enabled");
    } else {
        INFO("%s", "flash attention disabled");
    }

    auto module = AnyModule(model);
    auto holder = ModuleHolder<AnyModule>(module);
    return holder;
}
