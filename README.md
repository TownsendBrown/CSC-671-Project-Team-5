# CSC-671 Project Team 5

## Dataset

- https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones

## Commands

```bash
python3 -m Shared.train --model mlp --config Configs/MLP.yaml
python3 -m Shared.train --model cnn --config Configs/CNN.yaml
python3 -m Shared.train --model lstm --config Configs/LSTM.yaml
python3 -m Shared.train --model transformer --config Configs/transformer.yaml

python3 -m Shared.train --model example --config Configs/example.yaml --run-dir Output/Runs/example
```

--model selects the model and --config loads its YAML. 

Edit the training section for learning rate, batch size, epochs, and seed. Edit model_args for settings like hidden-layer sizes.

The trainer saves the only the best checkpoint to Output/Runs/modelname.pt by default. Add --run-dir Output/Runs/example for example to save the config, metrics, and best.pt in a new folder for that test.
