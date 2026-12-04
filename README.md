# Video-Mirai: Autoregressive Video Diffusion Models Need Foresight
<a name="-video-mirai-autoregressive-video-diffusion-models-need-foresight"></a>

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

Set up the Video-Mirai environment for inference and training. Run the commands below from the repository root after cloning.

```bash
git clone https://github.com/y0urOy/Video-Mirai.git
cd Video-Mirai
conda create -n video-mirai python=3.10 -y
conda activate video-mirai
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt transformers==4.49.0

# Build FlashAttention against the installed PyTorch and CUDA toolkit.
python -m pip install flash-attn --no-build-isolation
```

The example uses PyTorch 2.10 with CUDA 12.6. VBench scoring uses a separate environment described below.

---

## ⬇️ Download

For inference and benchmark generation, download the shared backbone and one Video-Mirai checkpoint. The installation above includes the Hugging Face `hf` CLI.

### Wan2.1 backbone
<a name="1-wan21-backbone"></a><a name="-wan21-backbone"></a>

Both variants use Wan2.1-T2V-1.3B for the generator backbone, text encoder and VAE.

```bash
hf download Wan-AI/Wan2.1-T2V-1.3B --local-dir wan_models/Wan2.1-T2V-1.3B
```

### Video-Mirai checkpoints
<a name="2-video-mirai-checkpoints-for-inference"></a><a name="-video-mirai-checkpoints"></a>

Choose `chunkwise` for three latent frames per step or `framewise` for one. Each folder contains `model.pt` and its matching `inference.yaml`. [Checkpoints and scores](https://huggingface.co/y0urOy/Video-Mirai#checkpoints)

```bash
export VARIANT=chunkwise  # or framewise
hf download y0urOy/Video-Mirai "$VARIANT/model.pt" "$VARIANT/inference.yaml" --local-dir checkpoints
```

---

## ⚡ Inference<a name="inference"></a>

Use the checkpoint selected above to generate either duration. Set `PROMPTS` to a text file with one prompt per line. [Inference code](inference.py)

```bash
echo 'A small orange sailboat crosses a calm blue lake.' > prompt.txt
PROMPTS=prompt.txt DURATION=5s  bash scripts/inference.sh
PROMPTS=prompt.txt DURATION=30s bash scripts/inference.sh
```

| `DURATION` | Latent frames | Video frames | Output directory |
| :--- | ---: | ---: | :--- |
| `5s` | 21 | 81 | `samples/$VARIANT/5s/` |
| `30s` | 123 | 489 | `samples/$VARIANT/30s/` |

Both settings write 832 × 480 MP4s at 16 fps. The 30-second rollout uses an attention window of 126 latent frames. Set `GPUS` to distribute prompts across GPUs on one machine.

---

## 📊 VBench evaluation<a name="vbench-evaluation"></a>

| Duration | Prompts and seeds | Videos | Reported scores |
| :--- | :--- | ---: | :--- |
| 5 s | VBench, 944 distinct prompts × 5 seeds (0–4) | 4,720 | Quality, Semantic, Total |
| 30 s | MovieGen, 200 fixed prompts × 1 seed (0) | 200 | Subject, Background, Overall consistency |

VBench's 5-second list contains 946 entries, including two repeated prompts. The scorer normalizes all 16 dimensions and computes Total as 0.8 × Quality + 0.2 × Semantic. For 30 seconds it reports the three consistency scores as percentages. [Benchmark code](scripts/benchmark.py)

Generate videos in the `video-mirai` environment with the `VARIANT` selected above. The script uses expanded prompts for generation. For 30-second scoring, VBench reads the original prompt from the filename, truncated to 150 characters. [Source prompts](https://github.com/guandeh17/Self-Forcing/tree/33593df3e81fa3ec10239271dd2c100facac6de1/prompts) · [200 MovieGen indices](prompts/moviegen_200_indices.txt)

```bash
python scripts/benchmark.py generate 5s  --variant "$VARIANT"
python scripts/benchmark.py generate 30s --variant "$VARIANT"
```

Set up the scoring environment once, from the Video-Mirai root. The full 5-second suite uses Detectron2. [VBench installation](https://github.com/Vchitect/VBench/tree/4ae12ca46cbb7a375c0f10702af6bd7c8831e785#hammer-installation)

```bash
git clone https://github.com/Vchitect/VBench.git
git -C VBench checkout 4ae12ca46cbb7a375c0f10702af6bd7c8831e785
conda create -n mirai-vbench python=3.10 -y
conda activate mirai-vbench
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -e ./VBench
python -m pip install --no-build-isolation 'git+https://github.com/facebookresearch/detectron2.git'
```

Run the scorer in `mirai-vbench`. It reads `samples/$VARIANT/vbench/{5s,30s}/` and saves per-video results under `evaluation_results/$VARIANT/{5s,30s}/`.

```bash
python scripts/benchmark.py score 5s  --variant "$VARIANT"
python scripts/benchmark.py score 30s --variant "$VARIANT"
```

To score existing videos, pass `--videos /path/to/videos`. For a local copy of the prompt lists, pass `--prompt-dir /path/to/Self-Forcing/prompts`.

---

## 🚀 Training

The released training recipe distills a chunk-wise generator with three latent frames per block. It reuses DMD's frozen Wan2.1-14B teacher and trains a three-block DiT predictor alongside the generator. [Training configuration](configs/video_mirai_dmd_chunkwise.yaml)

### Teacher and warm-start checkpoint
<a name="3-causal-forcing-warm-start-checkpoint-for-training"></a><a name="-teacher-and-warm-start-checkpoint"></a>

With the shared 1.3B backbone in place, download the 14B teacher and the Causal-Forcing checkpoint that initializes the generator.

```bash
conda activate video-mirai
hf download Wan-AI/Wan2.1-T2V-14B --local-dir wan_models/Wan2.1-T2V-14B
hf download zhuhz22/Causal-Forcing chunkwise/causal_ode.pt --local-dir checkpoints
```

The recipe reads `checkpoints/chunkwise/causal_ode.pt`. To use another compatible Causal-Forcing or Self-Forcing checkpoint, set `generator_ckpt` in the training configuration.

### Training prompts
<a name="4-training-prompts-140-mb"></a><a name="-training-prompts"></a>

Download the prompts to the `data_path` used by the recipe (about 140 MiB).

```bash
hf download gdhe17/Self-Forcing vidprom_filtered_extended.txt --local-dir prompts
```

### Launch training
<a name="&#xFE0F;-launch-training"></a>

Launch one process per GPU. This eight-GPU example writes checkpoints to `logs/foresight_chunkwise` with W&B logging disabled.

```bash
conda activate video-mirai
torchrun --standalone --nproc_per_node=8 train.py \
  --config_path configs/video_mirai_dmd_chunkwise.yaml \
  --logdir logs/foresight_chunkwise \
  --disable-wandb
```

For runs configured to log to W&B, the shell launcher accepts `GPUS` and `LOGDIR`. [Training launcher](scripts/train_chunkwise.sh)

The effective batch size is `batch_size × total GPUs × gradient_accumulation_steps`. For multi-node training, set `--nnodes`, `--node_rank`, `--master_addr` and `--master_port` in place of `--standalone`. Set `--nproc_per_node` to the number of GPUs on each node.

| Total GPUs | Batch per GPU | Accumulation steps | Effective batch |
| ---: | ---: | ---: | ---: |
| 8 | 1 | 8 | 64 |
| 64 | 1 | 1 | 64 |

The configuration sets the following foresight parameters. To override the loss weight or offset for one run, pass `--foresight_weight` or `--foresight_delta` to `train.py`. [Shared defaults](configs/default_config.yaml)

| Key | Value | Description |
| --- | --- | --- |
| `foresight_weight` | 0.2 | Weight on the cosine foresight loss |
| `foresight_student_layer` | 15 | Student block at which the predictor is hooked |
| `foresight_teacher_layer` | 20 | Teacher block providing the target hidden state |
| `foresight_delta` | 1 | Forward offset of the teacher window |
| `foresight_include_current` | true | Include the current block in the teacher window |
| `foresight_delta_mean_pool` | true | Mean-pool teacher hidden states across the window into one target |
| `foresight_projector_type` | dit | 3-block DiT predictor (`projection_layers_num=3`, `foresight_ffn_ratio=4`) |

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
prompts/      # demo prompts and the 200 MovieGen evaluation indices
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

---

## 🙏 Acknowledgements

This codebase is built upon [Self-Forcing](https://github.com/guandeh17/Self-Forcing)
and [Causal-Forcing](https://github.com/thu-ml/Causal-Forcing). The teacher
features are extracted from [Wan2.1](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B).
We thank the authors for their open-source contributions.

---

## 🖼️ Previous work: Mirai

Our earlier work [**Mirai: Autoregressive Visual Generation Needs Foresight**](https://y0uroy.github.io/Mirai/) (CVPR 2026) introduced training-time foresight for autoregressive image generation. Aligning the generator's internal representations with future-aware features on the 2D token grid speeds up LlamaGen-B's convergence by up to 10× and lowers its ImageNet FID from 5.34 to 4.34, with no architecture change and no extra inference cost.

[Project page](https://y0uroy.github.io/Mirai/) · [Paper](https://openaccess.thecvf.com/content/CVPR2026/html/Yu_Mirai_Autoregressive_Visual_Generation_Needs_Foresight_CVPR_2026_paper.html) · [arXiv](https://arxiv.org/abs/2601.14671) · [Code](https://github.com/y0urOy/Mirai) · [Weights](https://huggingface.co/y0urOy/Mirai)
