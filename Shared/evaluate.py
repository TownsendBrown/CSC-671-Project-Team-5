import argparse
import csv
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import yaml

from Data.data import ACTIVITIES, SPLITS_FILE, load_splits, make_loaders
from Shared.train import MODELS


EVALUATION_DIR = Path("Output/Runs/eval")


def evaluate(model, dataloader):
    # Adapted from compute_accuracy in ClassResources/mlp_xor.ipynb.
    model.eval()
    correct = 0
    total = 0
    confusion = [[0] * len(ACTIVITIES) for _ in ACTIVITIES]

    with torch.inference_mode():
        for features, labels in dataloader:
            logits = model(features)
            predictions = torch.argmax(logits, dim=1)
            correct += (labels == predictions).sum().item()
            total += len(labels)
            for actual, predicted in zip(labels.tolist(), predictions.tolist()):
                confusion[actual][predicted] += 1

    if total == 0:
        raise ValueError("The held-out split contains no windows")
    return correct / total, total, confusion


def train_comparison(output_dir, subjects):
    config_sets = {}
    for variant, directory in (("baseline", "baselines"), ("tuned", "tuned")):
        config_dir = Path("Configs") / directory
        configs = {path.stem.lower(): path for path in config_dir.glob("*.yaml")}
        missing = MODELS.keys() - configs.keys()
        if missing:
            raise FileNotFoundError(f"Missing {config_dir} YAMLs for {', '.join(sorted(missing))}")
        config_sets[variant] = configs

    output_dir.mkdir(parents=True)
    saved_subjects = output_dir / "subjects.json"
    shutil.copyfile(subjects, saved_subjects)

    runs = []
    for model_name in MODELS:
        for variant, configs in config_sets.items():
            run = output_dir / model_name / variant
            print(f"\nTraining {model_name.upper()} ({variant})", flush=True)
            subprocess.run([
                sys.executable, "-u", "-m", "Shared.train",
                "--model", model_name,
                "--config", str(configs[model_name]),
                "--subjects", str(saved_subjects),
                "--run-dir", str(run),
            ], check=True)
            runs.append(run)

    return runs, saved_subjects


def score_runs(runs, subjects, report_dir):
    results = []
    test_loaders = {}
    for run in runs:
        result = json.loads((run / "result.json").read_text(encoding="utf-8"))
        config = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
        model_name = result["model"]
        model_class, input_kind = MODELS[model_name]
        model = model_class(**config.get("model_args", {}))
        model.load_state_dict(torch.load(run / "best.pt", map_location="cpu", weights_only=True))

        if input_kind not in test_loaders:
            splits = load_splits(input_kind, splits_file=subjects)
            _, _, test_loaders[input_kind] = make_loaders(splits, batch_size=config["training"]["batch_size"])

        accuracy, total, confusion = evaluate(model, test_loaders[input_kind])
        results.append({
            **result,
            "variant": run.name,
            "run_dir": str(run.relative_to(report_dir) if report_dir is not None else run),
            "input_kind": input_kind,
            "test_windows": total,
            "test_accuracy": accuracy,
            "confusion_matrix": confusion,
        })
        print(f"{model_name.upper()} ({run.name})  {accuracy:.2%} test accuracy")

    return results


def score_and_save(runs, subjects, output_dir, *, relative_run_paths=False):
    results = score_runs(runs, subjects, output_dir if relative_run_paths else None)
    output = {
        "test_subjects": json.loads(subjects.read_text(encoding="utf-8"))["test"],
        "activities": ACTIVITIES,
        "run_dirs_relative_to_report": relative_run_paths,
        "results": results,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    fields = ["model", "variant", "input_kind", "run_dir", "best_epoch", "best_val_accuracy", "test_accuracy", "test_windows"]
    with (output_dir / "test_accuracy.csv").open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=output_dir, delete=False) as report:
        json.dump(output, report, indent=2)
        report.write("\n")
    Path(report.name).replace(output_dir / "test_metrics.json")


def run_fresh_evaluation(subjects):
    EVALUATION_DIR.parent.mkdir(parents=True, exist_ok=True)
    print(f"Evaluation output {EVALUATION_DIR}", flush=True)
    with tempfile.TemporaryDirectory(prefix=".eval-", dir=EVALUATION_DIR.parent) as directory:
        work_dir = Path(directory)
        new_eval = work_dir / "eval"
        runs, saved_subjects = train_comparison(new_eval, subjects)
        score_and_save(runs, saved_subjects, new_eval, relative_run_paths=True)

        # Replace the published directory after all runs have been scored.
        previous_eval = work_dir / "previous"
        try:
            if EVALUATION_DIR.exists() or EVALUATION_DIR.is_symlink():
                EVALUATION_DIR.replace(previous_eval)
            new_eval.replace(EVALUATION_DIR)
        except (OSError, KeyboardInterrupt):
            if previous_eval.exists() and not EVALUATION_DIR.exists():
                previous_eval.replace(EVALUATION_DIR)
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", type=Path, help="Score these saved runs from Shared.train --run-dir")
    parser.add_argument("--subjects", type=Path, default=Path(SPLITS_FILE), help="Subject split used for training and scoring")
    parser.add_argument("--output-dir", type=Path, help="Report directory when scoring saved runs")
    args = parser.parse_args()

    if args.runs:
        output_dir = args.output_dir or Path("Output/Tables")
        score_and_save(args.runs, args.subjects, output_dir)
    else:
        output_dir = EVALUATION_DIR
        if args.output_dir is not None and args.output_dir.resolve() != output_dir.resolve():
            parser.error(f"Fresh evaluation writes to {output_dir}. Use --output-dir with saved runs.")
        try:
            run_fresh_evaluation(args.subjects)
        except (OSError, subprocess.CalledProcessError) as error:
            parser.error(str(error))
    print(f"Saved evaluation results in {output_dir}")


if __name__ == "__main__":
    main()
