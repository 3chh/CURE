# CURE: Dynamic Memory Curation via Retroactive Eviction for Test-Time OOD Detection

Test-time out-of-distribution (OOD) detection models maintain a deployment memory to adapt to distribution shifts. Standard test-time approaches admit samples immediately upon arrival, risking self-poisoning when ID false alarms contaminate memory.

CURE resolves self-poisoning by decoupling immediate scoring from delayed memory admission. Arrivals are scored via a frozen static detector and held in a non-scoring quarantine buffer. A label-free Beta-Binomial witness test under false discovery rate control (cohort e-BH for batches, anytime e-LOND for online streams) certifies true anomalies into the Curated Dynamic Memory (CDM) and retroactively evicts uncertified false alarms. Scoring combines the static baseline with memory affinity via Cauchy combination, falling back to static detection whenever the CDM is empty.

Full methodology, theoretical guarantees, and empirical analyses are documented in [CURE.pdf](CURE.pdf).

## Thesis Benchmark Summary

Across 81 evaluation groups and 810 ten-seed deployment streams on OpenOOD v1.5 benchmarks (CIFAR-10, CIFAR-100, and ImageNet-200):
- **Detection Quality**: 93.19% AUROC, 24.02% FPR95
- **Harm Control**: 0/81 groups harmed (no group loses more than 0.5 pp AUROC against the static kNN reference; worst group −0.44 pp)
- **Memory Integrity**: 4.83% micro DCR (Dynamic Contamination Rate)

## Installation

```bash
git clone https://github.com/3chh/CURE.git
cd CURE
pip install -e .

# Optional dependencies:
pip install -e ".[extract]"  # Feature extraction from images (pillow)
pip install -e ".[edge]"     # Approximate gallery search (faiss-cpu)
```

Python ≥ 3.10 and PyTorch ≥ 2.3 are supported across Linux, macOS, and Windows. CURE, kNN, and the test-time baselines run on CPU or CUDA; the post-hoc baselines vendored from OpenOOD (MSP, Energy, ViM, ...) require a CUDA GPU.

## Data & Hugging Face Auto-Download

Pre-extracted feature files and model checkpoints are hosted on Hugging Face Hub (`3chh/cure-data`, `3chh/cure-checkpoints`). When a required file is missing locally, CURE downloads it automatically to `HF_HOME`:

```bash
export HF_TOKEN=hf_...  # Set your Hugging Face read-only token
```

Automatic downloading is enabled by default (`CURE_HF_AUTO=1`). Set `CURE_HF_AUTO=0` to work strictly offline.

## Quickstart

### Command-Line Interface

```bash
cure-ood list                  # List registered methods and benchmarks
cure-ood run quick             # Single-stream smoke test (~1 minute)
cure-ood run master10_81       # Thesis main table: 81 groups x 10 seeds = 810 streams
cure-ood report master10_81    # Generate Markdown report and summary JSON
```

### Python API

```python
from cure_ood.data import Benchmark
from cure_ood.methods import build
from cure_ood.eval.metrics import detection_metrics

# Load benchmark and construct evaluation stream
bench = Benchmark.load("cifar10")
stream = bench.stream("svhn", pi=0.20, seed=0)

# Evaluate CURE detector
cure = build("cure").fit(bench)
output = cure.score(stream)
metrics = detection_metrics(stream.y, output.scores)
print(f"AUROC: {metrics['auroc']*100:.2f}%, FPR95: {metrics['fpr95']*100:.2f}%")

# Streaming session (batch-by-batch deployment)
session = build("cure", batch=128).fit(bench).session()
step_output = session.step(stream.feats[:128])
```

## Repository Structure

```
CURE/
├── CURE.pdf               # Full thesis
├── checkpoints/           # Trained model checkpoints (e.g. ResNet-20 CIFAR-10)
├── configs/               # Benchmark, experiment, and training configurations
│   ├── benchmarks/        # Dataset definitions and APS K* specifications
│   ├── experiments/       # Evaluation protocols (main, ablation, realtime)
│   ├── extract/           # Feature extraction parameters
│   ├── train/             # Backbone training pipelines
│   └── oodd_t_out.json    # OODD official T-out mappings
├── notebooks/
│   └── EDA_Benchmark_OpenOOD.ipynb  # Benchmark exploratory data analysis
├── papers/                # Literature review spreadsheet & 56 reference PDFs
└── src/
    └── cure_ood/          # Core package: ops, stats, data, methods, eval, cli
```
