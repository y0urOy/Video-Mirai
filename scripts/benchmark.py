"""Generate or score the VBench videos used by the Video-Mirai protocols."""
import argparse
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory, mkdtemp
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "https://raw.githubusercontent.com/guandeh17/Self-Forcing/33593df3e81fa3ec10239271dd2c100facac6de1/prompts/"
CONSISTENCY = ("subject_consistency", "background_consistency", "overall_consistency")


def read_prompts(name, prompt_dir):
    if prompt_dir is None:
        with urlopen(SOURCE + name, timeout=30) as response:
            text = response.read().decode("utf-8")
    else:
        text = (prompt_dir / name).read_text(encoding="utf-8")
    return [line.rstrip() for line in text.splitlines()]


def prompt_pairs(duration, prompt_dir):
    """Map each video filename stem to the expanded text used for generation."""
    short = duration == "5s"
    name = "vbench/all_dimension" if short else "MovieGenVideoBench"
    original = read_prompts(name + ".txt", prompt_dir)
    expanded = read_prompts(name + "_extended.txt", prompt_dir)
    if len(original) != len(expanded) or len(original) != (946 if short else 1003):
        raise ValueError("Unexpected prompt lists. Use the revision linked in the README.")
    if short:
        # Two benchmark entries repeat a filename. Generate it once for all its dimensions.
        pairs = {}
        for prompt, conditioning in zip(original, expanded):
            pairs.setdefault(prompt, conditioning)
        return pairs

    index_file = ROOT / "prompts" / "moviegen_200_indices.txt"
    indices = [int(value) for value in index_file.read_text().split()]
    if len(indices) != len(set(indices)) or len(indices) != 200:
        raise ValueError("Expected 200 distinct MovieGen prompt indices")
    pairs = {}
    for index in indices:
        # The reference evaluation recovers the short text from this basename for ViCLIP.
        stem = original[index][:150].replace("/", "_").replace("\\", "_") + "-0"
        pairs[stem] = expanded[index]
    if len(pairs) != len(indices):
        raise ValueError("MovieGen prompts share a video filename")
    return pairs


def generate(args, pairs, videos):
    checkpoint = ROOT / "checkpoints" / args.variant
    with TemporaryDirectory() as directory:
        names = Path(directory) / "names.txt"
        texts = Path(directory) / "conditioning.txt"
        names.write_text("\n".join(pairs) + "\n", encoding="utf-8")
        texts.write_text("\n".join(pairs.values()) + "\n", encoding="utf-8")
        env = dict(os.environ, VARIANT=args.variant, DURATION=args.duration,
                   CONFIG=str(checkpoint / "inference.yaml"), CKPT=str(checkpoint / "model.pt"),
                   PROMPTS=str(names), EXTENDED_PROMPTS=str(texts), OUT=str(videos),
                   NUM_SAMPLES="5" if args.duration == "5s" else "1")
        subprocess.run(["bash", "scripts/inference.sh"], cwd=ROOT, env=env, check=True)


def print_scores(duration, result, scoring):
    if duration == "30s":
        for key in CONSISTENCY:
            print(f"{key}: {100 * result[key][0]:.4f}")
        return
    raw = {key.replace("_", " "): value[0] for key, value in result.items()}
    normalized = scoring["get_nomalized_score"](raw)
    quality = scoring["get_quality_score"](normalized)
    semantic = scoring["get_semantic_score"](normalized)
    total = scoring["get_final_score"](quality, semantic)
    print(f"Quality: {100*quality:.4f}  Semantic: {100*semantic:.4f}  Total: {100*total:.4f}")


def score(args, pairs, videos):
    short = args.duration == "5s"
    suffixes = [f"-{i}.mp4" for i in range(5)] if short else [".mp4"]
    expected = {stem + suffix for stem in pairs for suffix in suffixes}
    actual = {p.name for p in videos.glob("*.mp4") if p.is_file()}
    if expected != actual:
        missing, extra = expected - actual, actual - expected
        raise SystemExit(f"{videos}: {len(missing)} missing, {len(extra)} unexpected videos. "
                         f"Examples: {sorted(missing)[:1]} {sorted(extra)[:1]}")

    vbench = args.vbench_dir.resolve()
    scoring = runpy.run_path(str(vbench / "scripts" / "cal_final_score.py"))
    dimensions = [key.replace(" ", "_") for key in scoring["TASK_INFO"]] if short else CONSISTENCY
    results = ROOT / "evaluation_results" / args.variant / args.duration
    results.mkdir(exist_ok=True, parents=True)
    run = Path(mkdtemp(prefix="run-", dir=results))
    subprocess.run([sys.executable, "evaluate.py", "--videos_path", str(videos),
                    "--output_path", str(run), "--mode", "vbench_standard" if short else "custom_input",
                    "--dimension", *dimensions], cwd=vbench, check=True)
    result_file, = run.glob("*_eval_results.json")
    print_scores(args.duration, json.loads(result_file.read_text()), scoring)
    print(f"Per-video results: {result_file}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("generate", "score"))
    parser.add_argument("duration", choices=("5s", "30s"))
    parser.add_argument("--variant", required=True, choices=("chunkwise", "framewise"))
    parser.add_argument("--videos", type=Path, help="Override the directory of benchmark MP4s")
    parser.add_argument("--vbench-dir", type=Path, default=ROOT / "VBench", help="VBench checkout for scoring")
    parser.add_argument("--prompt-dir", type=Path, help="Use a local Self-Forcing prompts/ directory")
    args = parser.parse_args()
    videos = (args.videos or ROOT / "samples" / args.variant / "vbench" / args.duration).resolve()
    pairs = prompt_pairs(args.duration, args.prompt_dir)
    if args.action == "generate":
        generate(args, pairs, videos)
    else:
        score(args, pairs, videos)


if __name__ == "__main__":
    main()
