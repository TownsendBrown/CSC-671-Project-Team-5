import argparse

import torch
import torch.nn as nn

from Data.data import load_splits, make_loaders
from Models.CNN import CNN
from Models.LSTM import LSTM
from Models.MLP import MLP
from Models.transformer import Transformer


def main():
    models = {
        "cnn": (CNN, "raw"),
        "lstm": (LSTM, "raw"),
        "mlp": (MLP, "features"),
        "transformer": (Transformer, "raw"),
    }
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=models, default="cnn")
    parser.add_argument("--config", help="YAML file with training and model_args settings")
    args = parser.parse_args()

    training = {"learning_rate": 0.001, "batch_size": 64, "epochs": 20, "seed": 0}
    model_args = {}
    if args.config:
        try:
            import yaml
        except ImportError:
            parser.error("--config requires PyYAML. Install it with python3 -m pip install PyYAML.")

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

    model_class, input_kind = models[args.model]
    seed = training["seed"]
    torch.manual_seed(seed)
    train_loader, val_loader, _ = make_loaders(
        load_splits(input_kind), batch_size=training["batch_size"], seed=seed
    )

    model = model_class(**model_args)
    optimizer = torch.optim.Adam(model.parameters(), lr=training["learning_rate"])
    loss_fn = nn.CrossEntropyLoss()
    best_accuracy = 0

    for epoch in range(epochs):
        model.train()
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            optimizer.step()

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for x, y in val_loader:
                correct += (model(x).argmax(1) == y).sum().item()
                total += y.size(0)

        accuracy = correct / total
        print(f"Epoch {epoch + 1}: val accuracy {accuracy:.3f}")
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            torch.save(model.state_dict(), f"Output/Runs/{args.model}.pt")


if __name__ == "__main__":
    main()
