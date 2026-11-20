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
    args = parser.parse_args()

    model_class, input_kind = models[args.model]
    torch.manual_seed(0)
    train_loader, val_loader, _ = make_loaders(
        load_splits(input_kind), batch_size=64, seed=0
    )

    model = model_class()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()
    best_accuracy = 0

    for epoch in range(20):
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
