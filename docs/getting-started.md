# 1. Getting started

Prerequisites: Python 3.10+ and a checkout. Python 3.12 is the tested environment.
The documented features are local additions under version `1.0.0`; install this
checkout rather than assuming the published version has the same API.
Commands below run from the repository root.

## Create an environment

```bash
git clone https://github.com/AlessandroMilan/Graph-ARI.git
cd Graph-ARI
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

In Windows PowerShell, activate with `.venv\Scripts\Activate.ps1` instead of
`source`. CPU workflows do not need NVIDIA libraries.

```python
import graphari as ga

print(ga.__version__)  # 1.0.0
graph = ga.build_graph(week="2025/53", backend="networkx")
print(graph.backend, len(graph))  # networkx 2478
```

Inputs load from the installed package without a separate data path.

## Notebooks and saved results

```bash
python -m pip install -e '.[notebook]'
python scripts/validate_results.py --results-dir results/first-reproduction
```

This executes the results notebook in a fresh kernel and writes CSV tables and
seven PDF/600 dpi PNG figures. The executed notebook and summary default to
`build/validation`. Choose a fresh results directory for a clear inventory.

Install an interactive notebook application separately:

```bash
python -m pip install jupyterlab
python -m jupyterlab
```

Choose the kernel from the environment where Graph-ARI is installed. The
`notebook` extra installs execution and plotting tools, not JupyterLab.
The [notebook index](../notebooks/README.md) lists all nine notebooks.

## Training

For explicitly CPU-only PyTorch:

```bash
python -m pip install 'torch>=2.10,<3' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[training,notebook]'
python scripts/validate_training.py --model dense --device cpu
```

The validator runs one epoch and two batches per split, then checks inference,
checkpoint reload, and export. Source notebooks retain full training presets.
For CUDA training, install a compatible CUDA PyTorch wheel from the
[PyTorch installer](https://pytorch.org/get-started/locally/), then the training
extra. CUDA training can use CPU graph loading: the two devices are independent.
Continue with the [training chapter](training.md).

## Optional GPU graphs

Choose one CUDA major version per environment:

```bash
# CUDA 12 environment:
python -m pip install -e '.[gpu-cu12,notebook]' --extra-index-url https://pypi.nvidia.com
```

Alternatively use `gpu-cu13`. These extras select RAPIDS 26.10, requiring Python
3.11+ and a supported Linux/WSL2 platform, NVIDIA GPU, and driver. Check
[RAPIDS requirements](https://docs.rapids.ai/install/) before choosing an extra.

```python
import graphari as ga

graph = ga.build_graph(week="2025/53", backend="cugraph")
print(graph.backend, type(graph.backend_graph))
ego = ga.ego_graph(graph, "24028")
```

Forced GPU mode raises on unavailable initialization. `auto` prefers GPU and
otherwise selects CPU, warning when an installed GPU stack fails initialization.
Data and graph-operation failures propagate.

## Match the tested environment

The optional [pinned environment](../requirements-training-cu129.txt) records
Linux/Python 3.12, PyTorch CUDA 12.9, and RAPIDS CUDA 12:

```bash
python -m pip install -r requirements-training-cu129.txt
python -m pip install -e '.[training,notebook,test]'
```

Use it on compatible hardware; the portable CPU setup remains separate.
See [validation commands](../scripts/README.md) for checks and local builds.

[← Contents](README.md) · [Next: data and graphs →](data-and-graphs.md)
