"""Score saved RTH-GAN or baseline PNGs against a Landsat JPEG manifest."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.jpeg_pairs import JPEGIntensityDataset
from experiment_utils import file_sha256, git_commit, read_yaml, write_json
from metrics.evaluator import PNG_EVALUATION_INPUT, UnifiedEvaluator


def evaluate_pngs(dataset_config, prediction_dir, output_dir, *, method, seed=None,
                  split="test", device="cpu", evaluation_config=None):
    if dataset_config.get("input_mode") != "jpeg_intensity":
        raise ValueError("Paper PNG evaluation requires a jpeg_intensity dataset")
    manifest = dataset_config["manifest"]
    dataset = JPEGIntensityDataset(manifest, split=split, patch_size=dataset_config.get("patch_size"))
    paths = [path for path in Path(prediction_dir).iterdir() if path.is_file() and path.suffix.lower() == ".png"]
    indexed = {path.stem: path for path in paths}
    if len(indexed) != len(paths) or set(indexed) != set(dataset.frame.pair_id):
        raise ValueError("Expected exactly one prediction PNG per pair_id in the selected split")

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    evaluator = UnifiedEvaluator(evaluation_config, device=device, num_samples=len(dataset))
    for index in range(len(dataset)):
        sample = dataset[index]
        pair_id = sample["pair_id"]
        evaluator.add_png(pair_id, indexed[pair_id], sample["infrared"],
                          dataset=dataset_config["name"], subset=split, method=method)
    metadata = {
        "method": method, "dataset": dataset_config["name"], "split": split, "seed": seed,
        "evaluation_input": PNG_EVALUATION_INPUT, "dataset_manifest_hash": file_sha256(manifest),
        "prediction_dir": str(Path(prediction_dir).resolve()), "git_commit": git_commit(),
    }
    write_json(output / "provenance.json", metadata)
    return evaluator.write(output, metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-config", required=True)
    parser.add_argument("--prediction-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--evaluation-config", default="configs/evaluation/default.yaml")
    args = parser.parse_args()
    evaluate_pngs(read_yaml(args.dataset_config)["dataset"], args.prediction_dir, args.output_dir,
                  method=args.method, seed=args.seed, split=args.split, device=args.device,
                  evaluation_config=read_yaml(args.evaluation_config))


if __name__ == "__main__":
    main()
