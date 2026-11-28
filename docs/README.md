# Graph-ARI reader guide

Follow this book from installation to data exploration, model training, and
reproducing saved comparisons. Examples use the public API and supplied data;
no parent workspace is required.

## Chapters

| Chapter | What you will learn | Prerequisites |
| --- | --- | --- |
| 1. [Getting started](getting-started.md) | Install and run a first example | Python and a checkout |
| 2. [Data and graphs](data-and-graphs.md) | Schemas, municipality history, graph backends, and tensors | Base installation |
| 3. [Training](training.md) | Train seven models, forecast, reload, and export | Training dependencies |
| 4. [Evaluation](evaluation.md) | Splits, support, metrics, aggregation, precision | A trained or archived result |
| 5. [Manuscript reproducibility](reproducibility.md) | Trace archived inputs to tables and figures | Checkout and notebook dependencies |
| 6. [Troubleshooting](troubleshooting.md) | Resolve installation, device, data, and execution issues | The relevant workflow |

The [API reference](api/README.md) provides exact signatures, defaults, return
types, accepted values, and errors.

## Short reading paths

- **Explore:** chapters 1–2 and [visualize.ipynb](../notebooks/visualize.ipynb).
- **Train:** chapters 1, 3, and 4, then a [model notebook](../notebooks/README.md).
- **Reproduce:** notebook installation in chapter 1, then chapter 5; no PyTorch or GPU required.

## How the pieces fit together

The [input CSVs](../graphari/data/README.md) supply targets, weather, and municipal
topology. Training produces checkpoints and new forecasts. The separate
[archive](../forecasts/README.md) contains fixed historical predictions used by
the reproduction notebook. Its observations are checked against the same bundled
mortality table before scoring.

Reproducing saved metrics and retraining a model answer different questions.
New runs can produce different scores; the archive preserves earlier outputs.
Chapter 5 explains what can be reconstructed from the available files.

Commands assume the repository root is your current directory and the intended
Python environment is active. Interactive notebook paths follow the kernel's
working directory; validators explicitly execute from the repository root.

[Repository overview](../README.md) · [Begin chapter 1 →](getting-started.md)
