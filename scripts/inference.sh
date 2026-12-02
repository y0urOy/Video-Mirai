#!/usr/bin/env bash
# Run from the repository root. VARIANT selects a downloaded release.
set -euo pipefail

duration=${DURATION:-5s}
case "$duration" in
  5s)  frames=21;  extra=() ;;
  30s) frames=123; extra=(--local_attn_size 126) ;;
  *) echo "DURATION must be 5s or 30s" >&2; exit 2 ;;
esac

case "${VARIANT:-}" in
  chunkwise|framewise)
    config=${CONFIG:-checkpoints/$VARIANT/inference.yaml}
    checkpoint=${CKPT:-checkpoints/$VARIANT/model.pt}
    output=${OUT:-samples/$VARIANT/$duration}
    ;;
  '')
    config=${CONFIG:-configs/video_mirai_dmd_chunkwise.yaml}
    checkpoint=${CKPT:-logs/foresight_chunkwise/checkpoint_model_000100/model.pt}
    output=${OUT:-samples/foresight_chunkwise}
    if [[ "$duration" == 30s && -z "${OUT:-}" ]]; then output+=/30s; fi
    ;;
  *) echo "VARIANT must be chunkwise or framewise" >&2; exit 2 ;;
esac
if [[ -n "${EXTENDED_PROMPTS:-}" ]]; then
  extra+=(--extended_prompt_path "$EXTENDED_PROMPTS")
fi

torchrun --standalone --nproc_per_node="${GPUS:-1}" inference.py \
  --config_path "$config" --checkpoint_path "$checkpoint" \
  --data_path "${PROMPTS:-prompts/demos.txt}" --output_folder "$output" \
  --num_output_frames "$frames" --num_samples "${NUM_SAMPLES:-1}" --seed 0 \
  "${extra[@]}"
