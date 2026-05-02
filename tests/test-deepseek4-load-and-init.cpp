// test-deepseek4-load-and-init.cpp
//
// Closes Gap 1 + Gap 2 from docs/v4-inference-pr-review.md by driving a
// converter-produced V4 GGUF through llama_model_load_from_file (Gap 1)
// and llama_init_from_model (Gap 2 - graph build via sched_reserve ->
// llm_build_deepseek4).
//
// The fixture is produced by the ollama side's TestDeepseek4_EndToEnd
// (convert/convert_deepseek4_endtoend_test.go), which writes a synthetic
// V4 safetensors directory and runs the Go converter to emit
// v4-synth.gguf. That GGUF's path is passed in via the
// OLLAMA_V4_SYNTH_GGUF_PATH environment variable; if unset, this test
// SKIPs (exit 0) so the nisparks tree can build cleanly without the
// cross-repo glue.
//
// Wall time on a CPU-only build: a few hundred ms (model is tiny).

#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

static int do_skip(const char * reason) {
    fprintf(stderr, "SKIP: %s\n", reason);
    return 0;
}

int main(int /*argc*/, char ** /*argv*/) {
    const char * model_path = getenv("OLLAMA_V4_SYNTH_GGUF_PATH");
    if (!model_path || !*model_path) {
        return do_skip("OLLAMA_V4_SYNTH_GGUF_PATH not set; "
                       "produce one with `cd <ollama> && go test ./convert/ "
                       "-run TestDeepseek4_EndToEnd -v` and re-export the "
                       "path it logs.");
    }

    if (FILE * f = fopen(model_path, "rb")) {
        fclose(f);
    } else {
        fprintf(stderr, "ERROR: model file at '%s' not readable\n", model_path);
        return 1;
    }

    fprintf(stderr, "test-deepseek4-load-and-init: using '%s'\n", model_path);

    llama_backend_init();

    // ------------------------------------------------------------------
    // Gap 1: load. The converter side previously wrote
    // attn_kv_a_norm.weight with a shape that disagreed with the
    // loader's check_tensor_dims expectation. A converter-produced GGUF
    // is the *only* way to surface this - the inference-side synthetic
    // fixture writes the shape it then reads, so by construction it
    // can't fail here.
    // ------------------------------------------------------------------
    auto mparams = llama_model_default_params();
    mparams.vocab_only = false;
    mparams.use_mmap   = false;

    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (model == nullptr) {
        fprintf(stderr, "FAIL: llama_model_load_from_file returned NULL\n");
        llama_backend_free();
        return 1;
    }
    fprintf(stderr, "Gap 1 OK: model loaded\n");

    // ------------------------------------------------------------------
    // Gap 2: init. llama_init_from_model triggers sched_reserve which
    // builds the worst-case graph via llm_build_deepseek4 - the same
    // path that aborted in ggml_get_rows on a real V4 GGUF. The
    // synthetic fixture in test-llama-archs.cpp uses
    // n_layer=2,n_head=2,n_embd=256 - too small to populate the per-
    // layer compressor/indexer pattern, so it never reaches this abort.
    // The end-to-end fixture has 6 layers with the
    // compressor-on-layer->=1, indexer-on-even-layer->=2 pattern.
    // ------------------------------------------------------------------
    auto cparams = llama_context_default_params();
    cparams.n_ctx    = 64;
    cparams.n_ubatch = 8;
    cparams.n_batch  = 8;

    llama_context * ctx = llama_init_from_model(model, cparams);
    if (ctx == nullptr) {
        fprintf(stderr, "FAIL: llama_init_from_model returned NULL "
                        "(Gap 2 - V4 graph build failed; check "
                        "llm_build_deepseek4)\n");
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }
    fprintf(stderr, "Gap 2 OK: context initialised; V4 graph reserved\n");

    // Optional: a 4-token decode just to be sure decode plumbing is
    // wired. Tokens are arbitrary small ints in the synthetic vocab;
    // we don't care about the output, only that decode returns >= 0.
    llama_token toks[4] = { 0, 1, 2, 3 };
    llama_batch batch   = llama_batch_get_one(toks, 4);
    int rc = llama_decode(ctx, batch);
    if (rc < 0) {
        fprintf(stderr, "WARN: llama_decode returned %d (non-fatal - "
                        "decode coverage is best-effort on the synthetic "
                        "fixture)\n", rc);
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
