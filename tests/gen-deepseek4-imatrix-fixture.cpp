// Generates a minimal but loadable DeepSeek V4 GGUF for the
// llama-imatrix smoke test (see test-deepseek4-imatrix.sh).
//
// Unlike test-llama-archs.cpp, this binary embeds a real byte-level
// BPE vocab so the produced GGUF can flow through llama-imatrix
// end-to-end (the imatrix tool tokenises a calibration corpus and
// therefore rejects "no_vocab" GGUFs).
//
// Hparams are kept tiny (n_layer=2, n_embd=256, 4 routed experts,
// 1 shared) so the fixture runs in <30s on a CPU-only CI runner.

#include "common.h"
#include "log.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "ggml-cpp.h"
#include "llama.h"
#include "llama-cpp.h"

// TODO: replace with #include "llama-ext.h" in the future
#include "../src/llama-arch.h"
#include "../src/llama-model-saver.h"

#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

static void set_tensor_data_scaled(struct ggml_tensor * tensor, void * userdata) {
    const float scale = *(const float *) userdata;
    std::hash<std::string> hasher;
    std::mt19937 gen(hasher(tensor->name));
    std::normal_distribution<float> dis(0.0f, scale);

    const int64_t ne = ggml_nelements(tensor);
    if (tensor->type == GGML_TYPE_F32) {
        std::vector<float> tmp(ne);
        for (int64_t i = 0; i < ne; i++) {
            tmp[i] = dis(gen);
        }
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp(ne);
        for (int64_t i = 0; i < ne; i++) {
            tmp[i] = ggml_fp32_to_fp16(dis(gen));
        }
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else {
        GGML_ABORT("unexpected tensor type in V4 imatrix fixture");
    }
}

// Byte-level BPE: 256 single-byte tokens, no merges. Matches the
// "gpt2" tokenizer model identifier in the GGUF KV namespace, which
// is what llama.cpp's vocab loader treats as a byte-fallback BPE.
static std::vector<std::string> make_byte_tokens() {
    std::vector<std::string> out;
    out.reserve(256);
    for (int i = 0; i < 256; i++) {
        out.emplace_back(1, char(i));
    }
    return out;
}

int main(int argc, char ** argv) {
    common_init();

    if (argc < 2) {
        fprintf(stderr, "usage: %s <out.gguf>\n", argv[0]);
        return 1;
    }
    const std::string out_path = argv[1];

    // Hparams sized for fast CPU-only execution.
    const uint32_t n_ctx           = 128;
    const uint32_t n_embd          = 256;
    const uint32_t n_head          = 4;
    const uint32_t n_ff            = 384;
    const uint32_t n_layer         = 2;
    const uint32_t n_expert        = 4;
    const uint32_t n_expert_used   = 2;
    const uint32_t n_expert_shared = 1;
    const uint32_t n_embd_head     = n_embd / n_head;

    const std::vector<std::string> tokens     = make_byte_tokens();
    const uint32_t                 n_vocab    = uint32_t(tokens.size());
    const std::vector<float>       scores(n_vocab, 0.0f);
    const std::vector<int32_t>     token_type(n_vocab, 1); // LLAMA_TOKEN_TYPE_NORMAL
    const std::vector<std::string> merges{"a b"}; // BPE loader rejects empty merges; one no-op entry is enough

    gguf_context_ptr gguf_ctx(gguf_init_empty());
    llama_model_saver ms(LLM_ARCH_DEEPSEEK4, gguf_ctx.get());

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,      llm_arch_name(LLM_ARCH_DEEPSEEK4));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                n_vocab);
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,            n_ctx);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,          n_embd);
    ms.add_kv(LLM_KV_FEATURES_LENGTH,           n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,               n_layer);
    ms.add_kv(LLM_KV_LEADING_DENSE_BLOCK_COUNT, uint32_t(1));
    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH,       n_ff);
    ms.add_kv(LLM_KV_USE_PARALLEL_RESIDUAL,     false);
    ms.add_kv(LLM_KV_LOGIT_SCALE,               1.0f);
    ms.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL,   uint32_t(2));

    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,        n_head);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,     n_head);
    ms.add_kv(LLM_KV_ATTENTION_MAX_ALIBI_BIAS,    8.0f);
    // Use key/value lengths of 512 so the synthetic fixture hits the same
    // CUDA Flash Attention case as real V4-Flash (case 512 in
    // ggml_cuda_get_best_fattn_kernel). The original fixture used 576/512
    // which falls into the case 576 branch — that branch additionally
    // requires V->ne[0] != 512, but V4's MLA-style KV uses head_dim_k as
    // both K and V dim, so the fixture would never satisfy V=512 with K=576.
    ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,        uint32_t(512));
    ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,     uint32_t(512));
    ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,        uint32_t(64));
    ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_MLA,    uint32_t(192));
    ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_MLA, uint32_t(128));
    ms.add_kv(LLM_KV_ATTENTION_CLAMP_KQV,         1.0f);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_EPS,     1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_GROUPNORM_EPS,     1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_GROUPNORM_GROUPS,  uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_Q_LORA_RANK,       uint32_t(512));
    ms.add_kv(LLM_KV_ATTENTION_KV_LORA_RANK,      uint32_t(512));
    ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW,    n_ctx/8);

    ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, uint32_t(2));

    // Indexer hparams — these are read by the V4 hparams loader; if
    // they ever default to a value the indexer can't size against,
    // the model loader aborts. See gap-4 chain in the V4 PR review.
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, uint32_t(1));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, uint32_t(64));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,      uint32_t(8));

    ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS,
              std::vector<uint32_t>({n_embd_head/4, n_embd_head/4, n_embd_head/4, n_embd_head/4}));

    // MoE — mandatory for DEEPSEEK4.
    ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, n_ff);
    ms.add_kv(LLM_KV_INTERLEAVE_MOE_LAYER_STEP,  uint32_t(2));
    ms.add_kv(LLM_KV_EXPERT_COUNT,               n_expert);
    ms.add_kv(LLM_KV_EXPERT_USED_COUNT,          n_expert_used);
    ms.add_kv(LLM_KV_EXPERT_SHARED_COUNT,        n_expert_shared);
    ms.add_kv(LLM_KV_EXPERT_GATING_FUNC,         uint32_t(2)); // sigmoid
    ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,       1.0f);
    ms.add_kv(LLM_KV_EXPERT_GROUP_SCALE,         1.0f);
    ms.add_kv(LLM_KV_EXPERTS_PER_GROUP,          uint32_t(1));

    // Real BPE-style vocab. Avoids the "no_vocab" path that
    // llama-imatrix can't use.
    ms.add_kv(LLM_KV_TOKENIZER_MODEL,             "gpt2");
    ms.add_kv(LLM_KV_TOKENIZER_PRE,               "default");
    ms.add_kv(LLM_KV_TOKENIZER_LIST,              tokens);
    ms.add_kv(LLM_KV_TOKENIZER_TOKEN_TYPE,        token_type);
    ms.add_kv(LLM_KV_TOKENIZER_SCORES,            scores);
    if (!merges.empty()) {
        ms.add_kv(LLM_KV_TOKENIZER_MERGES,        merges);
    }
    ms.add_kv(LLM_KV_TOKENIZER_BOS_ID,            uint32_t(0));
    ms.add_kv(LLM_KV_TOKENIZER_EOS_ID,            uint32_t(0));
    ms.add_kv(LLM_KV_TOKENIZER_ADD_BOS,           false);
    ms.add_kv(LLM_KV_TOKENIZER_ADD_EOS,           false);

    llama_model_params model_params = llama_model_default_params();
    model_params.split_mode         = LLAMA_SPLIT_MODE_LAYER;

    // Scale ~1/sqrt(n_embd) so logits stay finite end-to-end.
    float init_scale = 1.0f / std::sqrt(float(n_embd));
    llama_model_ptr model(
        llama_model_init_from_user(gguf_ctx.get(), set_tensor_data_scaled, &init_scale, model_params));
    if (!model) {
        fprintf(stderr, "%s: failed to initialise V4 model\n", argv[0]);
        return 2;
    }

    llama_model_save_to_file(model.get(), out_path.c_str());
    fprintf(stderr, "%s: wrote %s\n", argv[0], out_path.c_str());
    return 0;
}
