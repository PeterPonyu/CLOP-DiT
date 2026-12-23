#!/bin/bash
# Retrains DiT on 3 CLOP ablation variants to test end-to-end transfer.
#
# Variants: abl_baseline, no_cohesion, no_cell_noise
# Step 1: Project text through each CLOP variant
# Step 2: Train DiT (300 epochs) per variant
# evaluate_variants.sh then generates and evaluates the embeddings.
#
# Estimated GPU time: ~6 hr total on RTX 5090

set -euo pipefail

PYTHON=python
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT"

VARIANT_DIR="experiments/clop_variants"
CACHE_DIR="data/cached_latents"

VARIANTS="abl_baseline no_cohesion no_cell_noise"

echo "=== DiT retraining on CLOP ablation variants ==="
echo "Repository: $REPO_ROOT"
echo "Variants: $VARIANTS"
echo ""

# ── Step 1: Project text through each CLOP variant ──
echo "=== Step 1: Projecting text embeddings ==="
for V in $VARIANTS; do
    echo ""
    echo "--- Projecting: $V ---"
    OUT_DIR="$VARIANT_DIR/projected_text"
    mkdir -p "$OUT_DIR"

    $PYTHON "$VARIANT_DIR/project_text_variant.py" \
        --variant "$V" \
        --output "$OUT_DIR/projected_text_${V}.npy"

    echo "  Saved: $OUT_DIR/projected_text_${V}.npy"
done

echo ""
echo "=== Step 2: Training DiT per variant ==="
for V in $VARIANTS; do
    echo ""
    echo "--- Training DiT: $V ---"
    SAVE_DIR="models/clop_variants/$V"
    PROJ_TEXT="$VARIANT_DIR/projected_text/projected_text_${V}.npy"

    mkdir -p "$SAVE_DIR"

    $PYTHON scripts/training/04b_train_dit.py \
        --config configs/dit.yaml \
        --projected_text "$PROJ_TEXT" \
        --save_dir "$SAVE_DIR" \
        --seed 42 \
        2>&1 | tee "$SAVE_DIR/train_log.txt"

    echo "  DiT trained for $V → $SAVE_DIR"
done

echo ""
echo "=== Done ==="
echo "DiT checkpoints saved under models/clop_variants/"
echo "Next: run generation + evaluation per variant"
