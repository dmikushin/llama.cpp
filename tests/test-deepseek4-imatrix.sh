#!/bin/sh
# End-to-end smoke test for `llama-imatrix` against a synthetic
# DeepSeek V4 GGUF. Catches the chain of bugs documented in
# docs/v4-inference-pr-review.md (Gap 4): KV-name mismatches,
# tid2eid I64 type, indexer head_count default, F32+F16 add in
# the V4 build graph, and the inp_tokens-null regression.
#
# Wall-time target: <30s on a CPU-only CI runner.

set -eu

if [ "$#" -lt 1 ]; then
    echo "usage: $0 <build-dir>" >&2
    exit 2
fi

BUILD_DIR=$1

# Locate the fixture generator and the imatrix tool. We accept either
# an in-tree layout (build/bin) or an installed layout.
find_bin() {
    name=$1
    for cand in \
        "$BUILD_DIR/bin/$name" \
        "$BUILD_DIR/$name" \
        "$BUILD_DIR/tests/$name" \
        "$BUILD_DIR/tools/imatrix/$name"; do
        if [ -x "$cand" ]; then
            echo "$cand"
            return 0
        fi
    done
    echo "$0: cannot find $name under $BUILD_DIR" >&2
    return 1
}

GEN=$(find_bin gen-deepseek4-imatrix-fixture)
IMATRIX=$(find_bin llama-imatrix)

TMPDIR=$(mktemp -d -t v4_imatrix_smoke.XXXXXX)
trap 'rm -rf "$TMPDIR"' EXIT INT TERM

GGUF="$TMPDIR/v4_synth.gguf"
CALIB="$TMPDIR/tiny_calib.txt"
OUT="$TMPDIR/v4.imatrix.gguf"
LOG="$TMPDIR/imatrix.stderr"

# Build a ~1 KiB ASCII calibration corpus.
yes "the quick brown fox jumps over the lazy dog. " | head -c 1024 > "$CALIB"

# Generate the synthetic V4 model.
"$GEN" "$GGUF"
if [ ! -s "$GGUF" ]; then
    echo "$0: fixture generator produced no output" >&2
    exit 1
fi

# Run llama-imatrix on the synthetic model with a tiny config.
set +e
"$IMATRIX" \
    -m "$GGUF" \
    -f "$CALIB" \
    -o "$OUT" \
    -c 64 -b 64 --chunks 2 \
    --output-frequency 1 \
    --no-ppl -ngl 0 \
    > "$TMPDIR/imatrix.stdout" 2> "$LOG"
RC=$?
set -e

if [ "$RC" -ne 0 ]; then
    echo "$0: llama-imatrix exited with status $RC" >&2
    echo "--- last 50 lines of stderr ---" >&2
    tail -n 50 "$LOG" >&2 || true
    exit 1
fi

if [ ! -s "$OUT" ]; then
    echo "$0: llama-imatrix produced no output file ($OUT)" >&2
    exit 1
fi

SIZE=$(wc -c < "$OUT")
if [ "$SIZE" -le 1024 ]; then
    echo "$0: imatrix output too small ($SIZE bytes, expected > 1 KiB)" >&2
    exit 1
fi

echo "$0: OK ($SIZE bytes)"
exit 0
