import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def plot_history(model_name, runs, output_dir):
    # Labeled Matplotlib curves as in ClassResources/dl_04_vectorized_perceptron.ipynb.
    figure, (accuracy_axis, loss_axis) = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for trial, best_accuracy, history in runs:
        epochs = [row["epoch"] for row in history]
        accuracy = [100 * row["val_accuracy"] for row in history]
        line, = accuracy_axis.plot(epochs, accuracy, label=f"{trial} ({best_accuracy:.2%})")
        color = line.get_color()
        loss_axis.plot(epochs, [row["train_loss"] for row in history], "--", color=color, label=f"{trial} train")
        loss_axis.plot(epochs, [row["val_loss"] for row in history], color=color, label=f"{trial} validation")

    accuracy_axis.set(xlabel="Epoch", ylabel="Accuracy (%)", title="Validation accuracy")
    loss_axis.set(xlabel="Epoch", ylabel="Cross-entropy loss", title="Training and validation loss")
    for axis in (accuracy_axis, loss_axis):
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.legend(fontsize=8)
        axis.grid(alpha=0.2)
    figure.suptitle(model_name.upper())
    figure.savefig(output_dir / f"{model_name}_history.png", dpi=160)
    plt.close(figure)


def plot_confusion_matrices(evaluation, output_dir):
    activities = evaluation["activities"]
    results = evaluation["results"]
    columns = min(2, len(results))
    rows = (len(results) + columns - 1) // columns
    figure, axes = plt.subplots(
        rows, columns, figsize=(5.8 * columns, 4.8 * rows), layout="constrained", squeeze=False
    )

    for axis, result in zip(axes.flat, results):
        counts = np.array(result["confusion_matrix"])
        percentages = 100 * counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
        image = axis.imshow(percentages, cmap="Blues", vmin=0, vmax=100)
        for actual, predicted in np.ndindex(counts.shape):
            color = "white" if percentages[actual, predicted] > 50 else "black"
            axis.text(predicted, actual, counts[actual, predicted], ha="center", va="center", color=color)

        ticks = range(len(activities))
        axis.set_xticks(ticks, activities, rotation=30, ha="right")
        axis.set_yticks(ticks, activities)
        trial = Path(result["run_dir"]).name
        title = f"{result['model'].upper()} · {trial} ({result['test_accuracy']:.2%})"
        axis.set(xlabel="Predicted activity", ylabel="True activity", title=title)

    for axis in axes.flat[len(results):]:
        axis.set_visible(False)
    figure.colorbar(image, ax=axes.ravel().tolist(), label="Share of true activity (%)", shrink=0.8)
    figure.suptitle("Held-out test confusion matrices")
    figure.savefig(output_dir / "test_confusion_matrices.png", dpi=160)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, epilog="By default, read Output/Runs/eval and save plots in Output/Figures."
    )
    parser.add_argument("runs", nargs="*", type=Path, help="Run directories saved with Shared.train --run-dir")
    parser.add_argument("--evaluation", type=Path, help="test_metrics.json from Shared.evaluate")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    if not args.runs and args.evaluation is None:
        args.evaluation = Path("Output/Runs/eval/test_metrics.json")
        if not args.evaluation.is_file():
            parser.error("Run python3 -m Shared.evaluate to create Output/Runs/eval first.")

    evaluation = json.loads(args.evaluation.read_text(encoding="utf-8")) if args.evaluation else {}
    evaluation_dir = args.evaluation.parent if evaluation.get("run_dirs_relative_to_report") else None
    run_root = evaluation_dir or Path(".")
    runs = args.runs or [run_root / result["run_dir"] for result in evaluation.get("results", [])]
    if not runs:
        parser.error("Provide run directories or --evaluation")
    output_dir = args.output_dir or Path("Output/Figures")

    histories = {}
    for run in runs:
        result = json.loads((run / "result.json").read_text(encoding="utf-8"))
        with (run / "history.jsonl").open(encoding="utf-8") as history_file:
            history = [json.loads(line) for line in history_file]
        histories.setdefault(result["model"], []).append((run.name, result["best_val_accuracy"], history))

    output_dir.mkdir(parents=True, exist_ok=True)
    for model_name, model_runs in histories.items():
        plot_history(model_name, model_runs, output_dir)

    if evaluation:
        plot_confusion_matrices(evaluation, output_dir)
    print(f"Saved plots in {output_dir}")


if __name__ == "__main__":
    main()
