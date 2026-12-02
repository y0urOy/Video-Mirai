---
license: apache-2.0
tags:
- video-generation
- text-to-video
- autoregressive
- diffusion
- causal
- wan
- arxiv:2606.03971
pipeline_tag: text-to-video
---

# Video-Mirai

**Autoregressive Video Diffusion Models Need Foresight** · NeurIPS 2026

[Paper](https://arxiv.org/abs/2606.03971) · [Code](https://github.com/y0urOy/Video-Mirai) · [Project page and demos](https://y0uroy.github.io/Video-Mirai/)

Video-Mirai trains a causal video generator to anticipate future segments. Both released models use the 1.3B Causal-Forcing generator. They differ in how many latent frames they generate per autoregressive step.

## Checkpoints

<div style="max-width: 100%; overflow-x: auto;">
<table style="display: table; width: 100%; min-width: 44rem;">
  <caption style="caption-side: bottom; text-align: left;">The 5s total combines quality (80%) and semantic (20%) scores. At 30s, Subject and Background measure how consistent the subject and scene remain across frames. Overall measures how well the video matches its prompt. The table gives the paper’s scores (Tables 5 and 7). On the same 200 MovieGen prompts, the released frame-wise checkpoint scores 79.37 / 86.28 / 23.96 at 30s.</caption>
  <thead style="white-space: nowrap;">
    <tr>
      <th scope="col" style="text-align: left;">Model</th>
      <th scope="col" style="text-align: center;">Latent frames<br>per step</th>
      <th scope="col" style="text-align: center;">VBench 5s<br>Total Score</th>
      <th scope="col" style="text-align: center;">VBench 30s Consistency<br>Subject / Background / Overall</th>
      <th scope="col" style="text-align: center;">Weights</th>
      <th scope="col" style="text-align: center;">Config</th>
    </tr>
  </thead>
  <tbody style="white-space: nowrap;">
    <tr>
      <td style="text-align: left;">Chunk‑wise</td>
      <td style="text-align: center;">3</td>
      <td style="text-align: center;"><strong>84.62</strong></td>
      <td style="text-align: center;">88.47 / 91.94 / 25.03</td>
      <td style="text-align: center;"><a href="https://huggingface.co/y0urOy/Video-Mirai/blob/main/chunkwise/model.pt">model.pt</a></td>
      <td style="text-align: center;"><a href="https://huggingface.co/y0urOy/Video-Mirai/blob/main/chunkwise/inference.yaml">inference.yaml</a></td>
    </tr>
    <tr>
      <td style="text-align: left;">Frame‑wise</td>
      <td style="text-align: center;">1</td>
      <td style="text-align: center;"><strong>83.60</strong></td>
      <td style="text-align: center;">76.90 / 85.07 / 23.66</td>
      <td style="text-align: center;"><a href="https://huggingface.co/y0urOy/Video-Mirai/blob/main/framewise/model.pt">model.pt</a></td>
      <td style="text-align: center;"><a href="https://huggingface.co/y0urOy/Video-Mirai/blob/main/framewise/inference.yaml">inference.yaml</a></td>
    </tr>
  </tbody>
</table>
</div>

Both files load through the default `generator` key. For the frame-wise model, this key contains the EMA weights used for the 5 s evaluation.

## Run inference

Clone the public code and follow its CUDA environment setup. Both durations use the same downloaded checkpoint. [Installation](https://github.com/y0urOy/Video-Mirai#%EF%B8%8F-installation) · [Inference code](https://github.com/y0urOy/Video-Mirai/blob/main/inference.py)

```bash
git clone https://github.com/y0urOy/Video-Mirai.git
cd Video-Mirai
# After setting up the inference environment:
hf download Wan-AI/Wan2.1-T2V-1.3B --local-dir wan_models/Wan2.1-T2V-1.3B
export VARIANT=chunkwise  # or framewise
hf download y0urOy/Video-Mirai "$VARIANT/model.pt" "$VARIANT/inference.yaml" --local-dir checkpoints

echo 'A small orange sailboat crosses a calm blue lake.' > prompt.txt
PROMPTS=prompt.txt DURATION=5s  bash scripts/inference.sh
PROMPTS=prompt.txt DURATION=30s bash scripts/inference.sh
```

Both commands write 832 × 480 videos at 16 fps. The 5s clip has 81 frames and the 30s clip has 489. Outputs are under `samples/$VARIANT/5s/` and `samples/$VARIANT/30s/`.

For scripts that used the former root-level `model.pt`, use `chunkwise/model.pt` or pin the [original file revision](https://huggingface.co/y0urOy/Video-Mirai/blob/16938e80cb18c463832aa5547fa4e24ce8074978/model.pt).

## VBench evaluation

Generate the benchmark videos in the inference environment, then score them in the VBench environment. The 5s run evaluates all 16 dimensions on the standard prompts with five seeds. The 30s run evaluates the three consistency metrics on the fixed 200 MovieGen prompts with one seed. [Evaluation setup and commands](https://github.com/y0urOy/Video-Mirai#vbench-evaluation) · [Benchmark code](https://github.com/y0urOy/Video-Mirai/blob/main/scripts/benchmark.py)

```bash
python scripts/benchmark.py generate 5s  --variant "$VARIANT"
python scripts/benchmark.py generate 30s --variant "$VARIANT"

# After the VBench setup in the evaluation guide:
conda activate mirai-vbench
python scripts/benchmark.py score 5s  --variant "$VARIANT"
python scripts/benchmark.py score 30s --variant "$VARIANT"
```

## License

Video-Mirai is released under Apache 2.0. The backbone is distributed by [Wan-AI](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B).

## Citation

```bibtex
@inproceedings{yu2026videomirai,
  title={Video-Mirai: Autoregressive Video Diffusion Models Need Foresight},
  author={Yu, Yonghao and Huang, Lang and Li, Runyi and Wang, Zerun and Yamasaki, Toshihiko},
  booktitle={Advances in Neural Information Processing Systems},
  year={2026}
}
```
