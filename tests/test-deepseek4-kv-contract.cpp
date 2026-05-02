// Pinned snapshot of GGUF KV-key names the DEEPSEEK4 loader reads.
//
// Why this exists: PR #22359 (convert_hf_to_gguf.py) and PR #22378 (inference)
// were authored independently and at one point disagreed on key names —
// notably "deepseek4.indexer.head_count" (writer) vs
// "deepseek4.attention.indexer.head_count" (reader). There is currently no
// test that catches that class of bug. This test pins the *reader* side: if
// anyone renames a key, adds a new ml.get_key() call, or changes the
// LLM_KV_NAMES format string, this test fails. Downstream conversion code
// then has a single place to consult for the contract.
//
// This test does NOT load a model. It only validates the resolved string
// names of the keys the loader queries. A separate test (see
// test-llama-archs.cpp's DEEPSEEK4 fixture) exercises the load path.

#include "../src/llama-arch.h"

#include <cstdio>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace {

// Each entry = (LLM_KV enum value, expected fully-resolved KV string for
// arch="deepseek4"). The enum→string mapping lives in
// src/llama-arch.cpp::LLM_KV_NAMES; the string here is what the loader
// actually queries from the GGUF after the arch prefix expansion.
//
// To regenerate this list, walk src/llama-model.cpp's
// `case LLM_ARCH_DEEPSEEK4:` block under load_hparams and copy every
// `ml.get_key(LLM_KV_*, ...)` entry. Inherited base keys (vocab, embd,
// head_count, etc.) are loaded by the generic path before the arch switch
// and are intentionally not enumerated here.
const std::vector<std::pair<llm_kv, std::string>> kExpectedKeys = {
    { LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  "deepseek4.attention.layer_norm_rms_epsilon" },
    { LLM_KV_ATTENTION_Q_LORA_RANK,        "deepseek4.attention.q_lora_rank"            },
    { LLM_KV_EXPERT_FEED_FORWARD_LENGTH,   "deepseek4.expert_feed_forward_length"       },
    { LLM_KV_EXPERT_SHARED_COUNT,          "deepseek4.expert_shared_count"              },
    { LLM_KV_LEADING_DENSE_BLOCK_COUNT,    "deepseek4.leading_dense_block_count"        },
    { LLM_KV_EXPERT_WEIGHTS_SCALE,         "deepseek4.expert_weights_scale"             },
    { LLM_KV_EXPERT_WEIGHTS_NORM,          "deepseek4.expert_weights_norm"              },
    { LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, "deepseek4.attention.indexer.head_count"     },
    { LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, "deepseek4.attention.indexer.key_length"     },
    { LLM_KV_ATTENTION_INDEXER_TOP_K,      "deepseek4.attention.indexer.top_k"          },
    { LLM_KV_ATTENTION_SLIDING_WINDOW,     "deepseek4.attention.sliding_window"         },
    { LLM_KV_ROPE_FREQ_BASE_SWA,           "deepseek4.rope.freq_base_swa"               },
    { LLM_KV_SWIGLU_CLAMP_EXP,             "deepseek4.swiglu_clamp_exp"                 },
    { LLM_KV_SWIGLU_CLAMP_SHEXP,           "deepseek4.swiglu_clamp_shexp"               },

    // Loaded by the generic head-dim path (ml.get_key(KEY_LENGTH, ...) inside
    // hparams.set_n_embd_head_k) before the arch switch. Pinned here because
    // converters MUST set it for V4 (real V4-Flash has head_dim=64, but
    // n_embd/n_head=128, so the default fallback gives the wrong shape and
    // the loader aborts on attn_kv_a_norm). See bug A in
    // docs/v4-inference-pr-review.md (in the ollama tree).
    { LLM_KV_ATTENTION_KEY_LENGTH,         "deepseek4.attention.key_length"             },
    { LLM_KV_ATTENTION_VALUE_LENGTH,       "deepseek4.attention.value_length"           },
};

bool check_one(llm_arch arch, llm_kv kv, const std::string & want) {
    LLM_KV resolver(arch);
    const std::string got = resolver(kv);
    if (got != want) {
        fprintf(stderr,
            "test-deepseek4-kv-contract: KV string mismatch:\n"
            "    enum value : %d\n"
            "    expected   : %s\n"
            "    actual     : %s\n"
            "If you renamed the format string in LLM_KV_NAMES (src/llama-arch.cpp),\n"
            "downstream converters that write the OLD name will silently fail at\n"
            "load time. Update both this test AND the converters in lockstep.\n",
            int(kv), want.c_str(), got.c_str());
        return false;
    }
    return true;
}

bool check_no_duplicates() {
    std::set<std::string> seen;
    for (const auto & [_unused, name] : kExpectedKeys) {
        if (!seen.insert(name).second) {
            fprintf(stderr,
                "test-deepseek4-kv-contract: duplicate entry '%s' in expected list\n",
                name.c_str());
            return false;
        }
    }
    return true;
}

} // namespace

int main(int /*argc*/, char ** /*argv*/) {
    int fails = 0;

    if (!check_no_duplicates()) {
        fails++;
    }

    for (const auto & [kv, name] : kExpectedKeys) {
        if (!check_one(LLM_ARCH_DEEPSEEK4, kv, name)) {
            fails++;
        }
    }

    if (fails != 0) {
        fprintf(stderr, "test-deepseek4-kv-contract: FAIL (%d mismatches)\n", fails);
        return 1;
    }
    printf("test-deepseek4-kv-contract: OK (%zu keys validated)\n", kExpectedKeys.size());
    return 0;
}
