# confort

Trains a neural network to play connect four on an 8×8 board, locally or on Azure Machine Learning.

All commands are run from the repository root (PowerShell).

## Local setup

Requires Python 3.12 or newer (developed with 3.14).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

`requirements.txt` points to PyTorch builds for CUDA 12.6. Change `cu126` there if you need another version.

## Play against the model

```powershell
python interactive.py                      # uses weights/confort.pt
python interactive.py path\to\weights.pt
```

Enter a column from 0 to 7 on your turn, or `q` to quit. You are `X`, the model is `O`. Before each game you choose who starts, and the opening move of the model is not random.

## Train locally

```powershell
python main.py
```

This runs bootstrapping only: five phases of 200 epochs with 100 games each, against increasingly strong scripted opponents (see `training/training_config.py`). Training steps use the GPU if there is one; games are played on the CPU.

It **overwrites** `weights/confort.pt` and `stats/training_stats.csv` when it finishes.

## Train on Azure ML

### Prerequisites

- An Azure Machine Learning workspace.
- GPU quota for `Standard_NC4as_T4_v3` in its region (or choose another size with `--vm-size`).
- The Azure CLI: `winget install Microsoft.AzureCLI`, then open a new terminal.

### One-time setup

```powershell
pip install -r azure/requirements.txt
Copy-Item config.template.json config.json
az login
```

Fill in `config.json`, or download it instead: Azure portal → your workspace → **Overview** → **Download config.json**. It is ignored by git.

If `az login` does not find your subscription, use `az login --tenant <TENANT_ID>`. The tenant ID is in the portal under **Microsoft Entra ID** → **Overview**.

### Submit

```powershell
python azure/pipeline.py
```

The script prints a link to the job in ML Studio. If the compute cluster `gpu-cluster` does not exist, it is created with 0 to 1 nodes. **Running nodes cost money**; the cluster scales down after 5 idle minutes.

| Option | Default | Meaning |
|---|---|---|
| `--max-epochs` | 20000 | Limit for training against self |
| `--max-drop` | 15 | Allowed drop in games won per 100 before stopping |
| `--from-version N` | – | Skip bootstrapping and continue from version `N` of `confort` |
| `--compute` | `gpu-cluster` | Compute cluster name |
| `--vm-size` | `Standard_NC4as_T4_v3` | Used only when the cluster is created |
| `--subscription`, `--resource-group`, `--workspace` | – | Use instead of `config.json` (all three) |

For a cheap first test, limit training against self with `--max-epochs 20`. Bootstrapping still runs all 1000 epochs.

### Pipeline steps

1. **bootstrapping:** the same 5 × 200 epochs as local training.
2. **against_self:** plays against a slowly updated copy of itself, with 20% of games against the strongest scripted mix. After every epoch it is evaluated against a frozen reference, at first the model it started with: 200 games from fixed openings, without learning. When it wins at least 80 per 100, it is registered and becomes the new reference. It stops if the last 10 results against the current reference average more than `max-drop` below the reference's result against itself, or if one result is twice that far below.

### Registered models

Both steps register versions of the MLflow model `confort`, told apart by the tag `stage`:

| `stage` | Registered | Content |
|---|---|---|
| `bootstrap` | when bootstrapping finishes | the model after all 1000 epochs. Never replaced |
| `reinforced` | whenever the model wins at least 80 per 100 against the reference | that model, the new reference |
| `reinforced` | when against_self ends, after all epochs or by stopping early | the model with the best result against the current reference, if at least as good as the reference. Ties go to the later one |

The newest `reinforced` version is the current best. Its tags `epoch`, `win_rate` and `reference` (number of earlier reference changes) say how it was reached. If the step is cancelled or fails, the versions registered so far remain and the job output `reinforced` holds the last kept weights (`model.pt`).

With `--from-version`, the chosen version is the first reference and no `bootstrap` version is added. If Azure ML reuses an unchanged bootstrapping step from an earlier run, no new `bootstrap` version is added either.

### Follow progress

In [ML Studio](https://ml.azure.com): **Jobs** → `confort` → pipeline job → step → **Metrics**. The x-axis is the epoch.

| Step | Metrics |
|---|---|
| bootstrapping | `phase`, `games_won`, `total_steps`, `scenario_error` (phase 1) |
| against_self | `games_won`, `win_rate_eval`, `win_rate_saved`, `baseline`, `promotions` |

### Play against a registered model

A registered model is stored as a whole MLflow model, while `interactive.py` expects only the weights. Replace `1` with the version you want:

```powershell
az extension add --name ml
az ml model download --name confort --version 1 --download-path downloaded --resource-group <group> --workspace-name <workspace>
$model = (Get-ChildItem downloaded -Recurse -Filter model.pth).FullName
python -c "import sys, torch; torch.save(torch.load(sys.argv[1], weights_only=False, map_location='cpu').state_dict(), 'weights/registered.pt')" $model
python interactive.py weights/registered.pt
```

Loading `model.pth` runs code stored in the file, so only do this with models from your own workspace.

### Limitations

- An interrupted step starts from the beginning, so avoid low-priority VMs.
- `azure/environment/requirements.txt` pins `mlflow==2.16.2`, because Azure ML does not support model registration with newer versions.

## Layout

| Path | Content |
|---|---|
| `main.py` | Starts local training |
| `interactive.py` | Play in the terminal |
| `game/` | Board rules and their test (`python -m game.game_state_test`) |
| `training/` | Training and evaluation logic (also used by Azure), local training, replay memory, opponent mixes |
| `player/` | Model and players |
| `evaluation/` | Fixed test scenarios |
| `azure/` | Pipeline, job scripts and container definition |
