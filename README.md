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

The inference and benchmark commands below run from the repository root.

```bash
git clone https://github.com/y0urOy/Video-Mirai.git
cd Video-Mirai
conda create -n video-mirai python=3.10
conda activate video-mirai
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt transformers==4.49.0

# flash-attn needs a matching CUDA toolchain and is best installed separately
pip install flash-attn --no-build-isolation
```

CUDA 12.x + PyTorch ≥ 2.4 + FSDP-compatible PyTorch is recommended.

---

## ⬇️ Download

Inference only needs §1 and §2 below. Training additionally requires §3 and §4.
All commands below use the `hf` CLI (install with `pip install huggingface_hub[cli]`).

### 1. Wan2.1 backbone

Both released generators use the 1.3B backbone, text encoder and VAE.

```bash
hf download Wan-AI/Wan2.1-T2V-1.3B --local-dir wan_models/Wan2.1-T2V-1.3B
```

Training with the bidirectional teacher also requires `hf download Wan-AI/Wan2.1-T2V-14B --local-dir wan_models/Wan2.1-T2V-14B`.

### 2. Video-Mirai checkpoints for inference

Choose `chunkwise` (three latent frames per step) or `framewise` (one). Each folder contains the generator and its matching inference configuration. [Hugging Face checkpoints](https://huggingface.co/y0urOy/Video-Mirai#checkpoints)

```bash
export VARIANT=chunkwise  # or framewise
hf download y0urOy/Video-Mirai "$VARIANT/model.pt" "$VARIANT/inference.yaml" --local-dir checkpoints
```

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

## Inference

Use the same checkpoint for either duration. The example writes one 832 × 480 MP4 at 16 fps per prompt to `samples/$VARIANT/5s/` or `samples/$VARIANT/30s/`. [Inference code](inference.py)

```bash
echo 'A small orange sailboat crosses a calm blue lake.' > prompt.txt
PROMPTS=prompt.txt DURATION=5s  bash scripts/inference.sh
PROMPTS=prompt.txt DURATION=30s bash scripts/inference.sh
```

The 5s setting generates 21 latent frames (81 video frames). The 30s setting generates 123 latent frames (489 video frames) with a 126-frame attention window. Set `PROMPTS` to a text file with one prompt per line. Set `GPUS` to distribute prompts across GPUs on one machine.

## VBench evaluation

Select the downloaded checkpoint with `VARIANT` as above. Generate the benchmark videos in the Video-Mirai environment. [Benchmark code](scripts/benchmark.py)

```bash
python scripts/benchmark.py generate 5s  --variant "$VARIANT"
python scripts/benchmark.py generate 30s --variant "$VARIANT"
```

| Duration | Prompts and samples | Reported metrics |
| --- | --- | --- |
| 5s | VBench's 946 prompt entries, five seeds per distinct prompt (0–4). Two prompt texts repeat. | All 16 VBench dimensions, normalized with the official weights. Total = 0.8 × Quality + 0.2 × Semantic. |
| 30s | The fixed 200-prompt MovieGen subset, one video per prompt (seed 0). | Subject consistency, background consistency and overall video–text consistency, each on a 0–100 scale. |

Generation uses the expanded prompts. VBench uses the original short prompts for 5s and reads the 30s captions from the video filenames (up to 150 characters). The script downloads the prompt lists automatically. [Source prompts](https://github.com/guandeh17/Self-Forcing/tree/33593df3e81fa3ec10239271dd2c100facac6de1/prompts) · [200 MovieGen indices](prompts/moviegen_200_indices.txt)

Score the videos in a separate VBench environment. From the Video-Mirai root, clone the evaluation revision used for these runs. Install its CUDA-compatible PyTorch, VBench dependencies and Detectron2 for the full 5s suite. [VBench installation](https://github.com/Vchitect/VBench/tree/4ae12ca46cbb7a375c0f10702af6bd7c8831e785#hammer-installation)

```bash
git clone https://github.com/Vchitect/VBench.git
git -C VBench checkout 4ae12ca46cbb7a375c0f10702af6bd7c8831e785
conda create -n mirai-vbench python=3.10 -y
conda activate mirai-vbench
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -e ./VBench
python -m pip install --no-build-isolation 'git+https://github.com/facebookresearch/detectron2.git'

python scripts/benchmark.py score 5s  --variant "$VARIANT"
python scripts/benchmark.py score 30s --variant "$VARIANT"
```

The scorer checks the video filenames, runs VBench and prints percentage scores. It writes per-video results under `evaluation_results/$VARIANT/`. To score an existing set of videos, pass `--videos /path/to/videos`. To use a local prompt checkout, pass `--prompt-dir /path/to/Self-Forcing/prompts`.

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
inference.py  # 5s and 30s T2V inference
scripts/      # training, inference and VBench evaluation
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
