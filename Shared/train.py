import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn

from Data.data import SPLITS_FILE, load_splits, make_loaders
from Models.CNN import CNN
from Models.LSTM import LSTM
from Models.MLP import MLP
from Models.transformer import Transformer


MODELS = {
    "cnn": (CNN, "raw"),
    "lstm": (LSTM, "raw"),
    "mlp": (MLP, "features"),
    "transformer": (Transformer, "raw"),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, default="cnn")
    parser.add_argument("--config", help="YAML file with training and model_args settings")
    parser.add_argument("--subjects", type=Path, default=Path(SPLITS_FILE), help="Train, validation, and test subject split")
    parser.add_argument("--run-dir", type=Path, help="New directory for the config, metrics, and checkpoint")
    args = parser.parse_args()

    training = {"learning_rate": 0.001, "batch_size": 64, "epochs": 20, "seed": 0}
    model_args = {}
    if args.config or args.run_dir:
        try:
            import yaml
        except ImportError:
            parser.error("--config and --run-dir require PyYAML. Install it with python3 -m pip install PyYAML.")

    if args.config:
        try:
            with open(args.config, encoding="utf-8") as config_file:
                config = yaml.safe_load(config_file)
        except (OSError, yaml.YAMLError) as error:
            parser.error(f"Cannot load {args.config}: {error}")

        if config is None:
            config = {}
        if not isinstance(config, dict) or config.keys() - {"training", "model_args"}:
            parser.error("Config must be a mapping with optional training and model_args sections")
        overrides = config.get("training", {})
        model_args = config.get("model_args", {})
        if not isinstance(overrides, dict) or not isinstance(model_args, dict):
            parser.error("training and model_args must be mappings")
        unknown = overrides.keys() - training.keys()
        if unknown:
            parser.error(f"Unknown training settings: {', '.join(sorted(map(str, unknown)))}")
        training.update(overrides)

    epochs = training["epochs"]
    if type(epochs) is not int or epochs < 1:
        parser.error("epochs must be a positive integer")

    checkpoint = Path("Output/Runs") / f"{args.model}.pt"
    if args.run_dir:
        try:
            args.run_dir.mkdir(parents=True)
        except FileExistsError:
            parser.error(f"Run directory already exists: {args.run_dir}")
        settings = {"training": training, "model_args": model_args}
        (args.run_dir / "config.yaml").write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
        checkpoint = args.run_dir / "best.pt"

    model_class, input_kind = MODELS[args.model]
    seed = training["seed"]
    torch.manual_seed(seed)
    train_loader, val_loader, _ = make_loaders(
        load_splits(input_kind, splits_file=args.subjects), batch_size=training["batch_size"], seed=seed
    )

    model = model_class(**model_args)
    optimizer = torch.optim.Adam(model.parameters(), lr=training["learning_rate"])
    loss_fn = nn.CrossEntropyLoss()
    best_accuracy = -1.0
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = train_total = 0
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()
            if args.run_dir:
                train_loss += loss.item() * y.size(0)
                train_total += y.size(0)

        model.eval()
        correct = total = 0
        val_loss = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                logits = model(x)
                correct += (logits.argmax(1) == y).sum().item()
                total += y.size(0)
                if args.run_dir:
                    val_loss += loss_fn(logits, y).item() * y.size(0)

        accuracy = correct / total
        print(f"Epoch {epoch}: val accuracy {accuracy:.3f}")
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_epoch = epoch
            if args.run_dir:
                temporary_checkpoint = checkpoint.with_suffix(".tmp")
                torch.save(model.state_dict(), temporary_checkpoint)
                temporary_checkpoint.replace(checkpoint)
            else:
                torch.save(model.state_dict(), checkpoint)

        if args.run_dir:
            metrics = {
                "epoch": epoch,
                "train_loss": train_loss / train_total,
                "val_loss": val_loss / total,
                "val_accuracy": accuracy,
            }
            with (args.run_dir / "history.jsonl").open("a", encoding="utf-8") as history_file:
                history_file.write(json.dumps(metrics) + "\n")

    if args.run_dir:
        result = {"model": args.model, "best_epoch": best_epoch, "best_val_accuracy": best_accuracy}
        (args.run_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
