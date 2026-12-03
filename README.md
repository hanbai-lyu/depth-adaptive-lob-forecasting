# Depth-Adaptive Limit Order Book Forecasting

Functional training and evaluation code for a compact CNN-LSTM that predicts
FI-2010 mid-price movement with partially observed order-book depth.

## Code

| File | Purpose |
| --- | --- |
| `experiments/prepare_data.py` | Download or verify the data archive and prepare the training array. |
| `experiments/pilot.py` | Dataset windows, depth masks, model, metrics, implementation checks, and pilot training. |
| `experiments/final_experiment.py` | Discontinuity screening, validation selection, three-seed training, and held-out evaluation. |
| `requirements-training.txt` | Recorded NumPy and PyTorch versions. |

## Setup

The recorded experiment environment uses Python 3.12.14, NumPy 2.5.4, and
PyTorch 2.15.0+cpu. Commands below use PowerShell from the repository root.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-training.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

Different package versions or CPU backends may change numerical results.

## Prepare data

```powershell
.\.venv\Scripts\python.exe experiments\prepare_data.py --download
```

This downloads the author-distributed archive only if `data/data.zip` is absent,
verifies its SHA-256, and creates `data/train.npy` if needed. To use an existing
archive, place it at `data/data.zip` and omit `--download`.

FI-2010 is attributed to Ntakaris et al. (2017), under CC BY 4.0.
See the [dataset catalog](https://etsin.fairdata.fi/dataset/73eb48d7-4dbc-4a10-a52a-da745b47a649)
and [author archive](https://raw.githubusercontent.com/zcakhaa/DeepLOB-Deep-Convolutional-Neural-Networks-for-Limit-Order-Books/master/data/data.zip).
Expected archive SHA-256:

```text
7a5564290a504bdc104dccaf44aa6c0b3857bf1db6b0517b9b88577c2def3e5f
```

Data, environments, model weights, and generated outputs are excluded from Git.

## Train and evaluate

```powershell
# Verify masks, gradients, metrics, and training/validation support without training.
.\.venv\Scripts\python.exe experiments\final_experiment.py --check-only

# Fit all methods, select checkpoints on validation, then evaluate test files.
.\.venv\Scripts\python.exe experiments\final_experiment.py
```

The full experiment fits 12 models: two seed-230 baselines, four seed-230
consistency weights, and three methods for each of seeds 231 and 232. Each run
receives 20 epochs. The methods are full-depth supervision, depth masking, and
masking with a detached full-view KL consistency target.

Checkpoints and the consistency weight are selected using validation mean
macro-F1 at depths 1, 3, and 5. The selection lock and checkpoint hashes are saved
before test arrays are loaded. Results and selected weights are written under
`results/final/`. Rerunning replaces those outputs; preserve a copy first if
needed. A rerun is a reproduction, not a new untouched-test experiment.

`--check-only` writes `results/final/protocol.json` but does not train or score
test files.

## Protocol

- Training uses released columns `[0,160000)`; validation uses
  `[214750,254750)` of the cumulative training array.
- Inputs contain 100 snapshots, stride 20, with the released horizon-50 label.
  Nominal lookahead is purged at interval boundaries.
- A fixed 1% adjacent-mid-price jump screen excludes windows whose input or
  nominal label support crosses a detected discontinuity.
- Prices are relative to each window's final observed mid-price. Volume
  normalization uses only the training prefix. Missing depth is zeroed after
  preprocessing and marked by an availability channel.
- The three later test files are processed independently. Metrics include
  accuracy, macro-F1, per-class F1, and integer confusion matrices.

This is a custom released-column split, not a verified chronological day/stock
split. Price jumps do not identify every internal boundary. The original
normalization provenance is unaudited, windows overlap, and three training
seeds do not constitute independent market datasets. The code evaluates
classification robustness and does not establish trading profitability.

## Original pilot

```powershell
.\.venv\Scripts\python.exe experiments\pilot.py
.\.venv\Scripts\python.exe experiments\pilot.py --relative
```

The six-epoch pilot uses the same training/validation column blocks without the
discontinuity screen. It scores the final epoch, has no weight sweep, and does
not evaluate the later test files. Outputs go to `results/pilot*.json` and
`results/*.pt`.
