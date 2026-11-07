# Video-Mirai: Autoregressive Video Diffusion Models Need Foresight

<div align="center">

[![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-68448B.svg)](https://neurips.cc/virtual/2026/poster/156098)
[![arXiv](https://img.shields.io/badge/arXiv-2606.03971-b31b1b.svg)](https://arxiv.org/abs/2606.03971)
[![HuggingFace Model](https://img.shields.io/badge/🤗%20HuggingFace-Video--Mirai-yellow)](https://huggingface.co/y0urOy/Video-Mirai)
[![Project Page](https://img.shields.io/badge/Project-Website-green)](https://y0urOy.github.io/Video-Mirai/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

</div>

https://github.com/user-attachments/assets/4d54be50-5221-4c21-aaa5-3710ead3737d

This is the official PyTorch implementation of the paper
**"Video-Mirai: Autoregressive Video Diffusion Models Need Foresight"** (NeurIPS 2026).

> Causal video generators are under-constrained at the segment level: many hidden
> states can generate nearly the same plausible current segment, but only some retain the
> identity, layout, and motion cues that *future* segments will need. Video-Mirai
> closes this representation-level planning gap by letting a frozen bidirectional
> encoder supervise the causal hidden state with **future-aware feature targets**,
> only at training time. At inference, the foresight encoder and predictor are
> discarded; the deployed generator keeps its causal architecture, FLOPs, and
> KV-cache behavior **unchanged**.

---

## 🛠️ Installation

```bash
conda create -n video-mirai python=3.10
conda activate video-mirai
pip install -r requirements.txt

# flash-attn needs a matching CUDA toolchain and is best installed separately
pip install flash-attn --no-build-isolation
```

CUDA 12.x + PyTorch ≥ 2.4 + FSDP-compatible PyTorch is recommended.

---

## ⬇️ Download

Inference only needs §1 and §2 below. Training additionally requires §3 and §4.
All commands below use the `hf` CLI (install with `pip install huggingface_hub[cli]`).

### 1. Wan2.1 model weights (T5 encoder + VAE + DiT)

`utils/wan_wrapper.py` loads the **T5 encoder and VAE from Wan2.1-T2V-1.3B**
and the **DiT backbone from Wan2.1-T2V-14B** (the bidirectional foresight
teacher reuses the same 14B model). You need both:

```bash
hf download Wan-AI/Wan2.1-T2V-1.3B --local-dir wan_models/Wan2.1-T2V-1.3B
hf download Wan-AI/Wan2.1-T2V-14B  --local-dir wan_models/Wan2.1-T2V-14B
```

### 2. Video-Mirai foresight checkpoint (for inference)

Skip §3 and §4 below if you only want to run inference (§1 above is still
required, since `utils/wan_wrapper.py` loads the Wan2.1 backbones at inference
time). With the Wan2.1 backbones in place, download the trained Video-Mirai
checkpoint and run:

```bash
hf download y0urOy/Video-Mirai model.pt --local-dir checkpoints
CKPT=checkpoints/model.pt bash scripts/inference.sh
```

Model card: https://huggingface.co/y0urOy/Video-Mirai

### 3. Causal-Forcing warm-start checkpoint (for training)

The foresight stage distills from a pre-trained causal generator. The YAML
points at `checkpoints/chunkwise/causal_ode.pt`, which is released by the
thu-ml/Causal-Forcing repo:

```bash
hf download zhuhz22/Causal-Forcing chunkwise/causal_ode.pt --local-dir checkpoints
```

Any compatible Causal-Forcing / Self-Forcing checkpoint can be used as the
warm start; update `generator_ckpt` in the YAML accordingly.

### 4. Training prompts (~140 MB)

The training corpus referenced by `data_path` in the YAML is **not** bundled:

```bash
hf download gdhe17/Self-Forcing vidprom_filtered_extended.txt --local-dir prompts
```

This places the file at `prompts/vidprom_filtered_extended.txt`, matching the
`data_path` field.

---

## 🚀 Training

Single canonical recipe: chunk-wise (3 frames per block), with the frozen
Wan-14B bidirectional teacher and a 3-block DiT predictor. Config:
[`configs/video_mirai_dmd_chunkwise.yaml`](configs/video_mirai_dmd_chunkwise.yaml).

Launch on a single 8-GPU node:

```bash
bash scripts/train_chunkwise.sh
```

`GPUS=n bash scripts/train_chunkwise.sh` overrides the GPU count n.
For multi-node, replace `torchrun --standalone` with the appropriate
`--nnodes / --node_rank / --master_addr / --master_port` flags.

**Effective batch size.** The trainer uses
`batch_size × num_gpus × gradient_accumulation_steps`. The canonical recipe in
the YAML sets `batch_size=1` and `gradient_accumulation_steps=8`, so the two
equivalent ways to reach the paper's effective batch of 64 are:

| Setup | `--nproc_per_node` / GPUs | `gradient_accumulation_steps` |
| --- | --- | --- |
| **8 GPUs × 8 grad-accum** (default) | 8 | 8 |
| **64 GPUs × 1 grad-accum** (faster, more hardware) | 64 | 1 |

If you change the GPU count, scale `gradient_accumulation_steps` accordingly
to keep the effective batch the same.

Key foresight knobs (see [`configs/default_config.yaml`](configs/default_config.yaml)
for full list of defaults):

| Key | Value | Description |
| --- | --- | --- |
| `foresight_weight` | 0.2 | Weight on the cosine foresight loss |
| `foresight_student_layer` | 15 | Student block at which the predictor is hooked |
| `foresight_teacher_layer` | 20 | Teacher block providing the target hidden state |
| `foresight_delta` | 1 | Forward offset of the teacher window |
| `foresight_include_current` | true | Include the current block in the teacher window |
| `foresight_delta_mean_pool` | true | Mean-pool teacher hiddens across the window into one target |
| `foresight_projector_type` | dit | 3-block DiT predictor (`projection_layers_num=3`, `ffn_ratio=4`) |

The foresight teacher is always the frozen bidirectional Wan-14B that DMD already
loads as `real_score`, so the encoder adds no new model to the training pipeline.
The encoder and predictor are discarded after training, so inference cost is
unchanged.

`foresight_weight` and `foresight_delta` can be overridden on the command line,
e.g. `--foresight_weight 0.1 --foresight_delta 2`.

---

## ⚡ Inference (short video)

```bash
CKPT=checkpoints/model.pt \
PROMPTS=prompts/demos.txt \
OUT=samples/foresight_chunkwise \
bash scripts/inference.sh
```

Produces 81-frame 480×832 (about 5 s @ 16 fps) videos under `OUT/`, one per
prompt. Pass `GPUS=N` to use multiple GPUs for distributed inference.

---

## 📁 Repository layout

```
configs/      # default + canonical chunk-wise foresight training config
model/        # DMD wrapper + Mirai projectors (base.py, dmd.py)
trainer/      # ScoreDistillationTrainer (DMD with foresight loss)
pipeline/     # causal inference + self-forcing training pipelines
wan/          # Wan2.1 DiT modules (teacher + student backbone)
utils/        # FSDP, dataset, scheduler, wan_wrapper, etc.
demo_utils/   # GPU memory helpers used by inference
prompts/      # bundled prompt lists for training / inference
inference.py  # short-video T2V inference entry point
scripts/      # thin shell wrappers around train / inference
docs/         # static project page (HTML/CSS/JS + bundled mp4 demos), served by GitHub Pages
train.py      # training entry point
```

---

## 🎓 Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{yu2026videomirai,
  title={Video-Mirai: Autoregressive Video Diffusion Models Need Foresight},
  author={Yu, Yonghao and Huang, Lang and Li, Runyi and Wang, Zerun and Yamasaki, Toshihiko},
  booktitle={Advances in Neural Information Processing Systems},
  year={2026}
}
```

## 🙏 Acknowledgements

This codebase is built upon [Self-Forcing](https://github.com/guandeh17/Self-Forcing)
and [Causal-Forcing](https://github.com/thu-ml/Causal-Forcing). The teacher
features are extracted from [Wan2.1](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B).
We thank the authors for their open-source contributions.
