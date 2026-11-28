# CSC-671 Project Team 5

## Dataset

- https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones

## Requirements
Run the commands from the repository root with PyTorch, NumPy, PyYAML, and Matplotlib installed.

## Individual runs

```bash
python3 -m Shared.train --model mlp --config Configs/tuned/MLP.yaml --run-dir Output/Runs/mlp-test
python3 -m Shared.plot_results Output/Runs/mlp-test
```

`--model` selects the model and `--config` loads its YAML.

Use a new `--run-dir` for each trial to save its config, epoch history, validation result, and best checkpoint. The shorter training command without `--run-dir` saves the best checkpoint to `Output/Runs/<model>.pt`.

## Baseline and tuned evaluation

`Configs/baselines/` holds the original settings and `Configs/tuned/` holds the tuned settings.

`python3 -m Shared.evaluate` trains all eight configurations from scratch and scores the validation-selected checkpoints on the held-out subjects. It copies the shared subject split and saves each run under `<model>/baseline` or `<model>/tuned`. After a successful evaluation, it replaces `Output/Runs/eval/` with the new results.

Run evaluation, then plot its results.

```bash
python3 -m Shared.evaluate &&
  python3 -m Shared.plot_results
```

`Output/Runs/eval/` contains `test_accuracy.csv` and `test_metrics.json`. The plot command reads this folder and writes the validation curves, loss curves, and test confusion matrices to `Output/Figures/`. The table reports accuracy as fractions. The matrix colors show percentages within each true activity and the cell labels show counts.

## Score saved checkpoints

Pass one or more saved run directories to score their existing checkpoints. Use `--subjects` for runs trained with a saved subject split and `--output-dir` to choose where their test scores go.

```bash
python3 -m Shared.evaluate Output/Runs/mlp-test --output-dir Output/Runs/mlp-test
```
