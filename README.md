# CURE: Dynamic memory curation via retroactive eviction for test-time out-of-distribution detection

Test-time out-of-distribution (OOD) detectors that keep a memory of recent anomalies can exploit anomalies that recur in a stream, but storing false alarms distorts later scores (self-poisoning).

CURE separates collecting evidence about an arrival from letting it affect scores. Every arrival is scored by a frozen static detector and also enters a non-scoring audit queue. After a fixed number of later arrivals, a label-free Beta-Binomial witness test with e-value certification (cohort e-BH for batches, e-LOND for single-sample streams) decides whether the candidate enters the Curated Dynamic Memory (CDM) or is evicted. The static rank and the memory rank are combined with a calibrated Cauchy rule, and the score falls back to the static detector whenever the CDM is empty.

The method, guarantees, and full experiments are described in the thesis, [CURE.pdf](CURE.pdf).

## Main result

On OpenOOD v1.5 (CIFAR-10, CIFAR-100, ImageNet-200), over 81 evaluation groups and 810 streams (10 seeds), CURE reaches 93.19% AUROC and 24.02% FPR95, against 90.89% and 29.44% for static kNN. No group mean loses more than 0.50 pp AUROC relative to static kNN (worst group −0.44 pp), and the pooled share of ID samples in active memory (micro DCR) is 4.83%.

## Installation

```bash
git clone https://github.com/3chh/CURE.git
cd CURE
pip install -e .

# Optional extras
pip install -e ".[extract]"  # feature extraction from images (pillow)
pip install -e ".[edge]"     # approximate gallery search (faiss-cpu)
```

Requires Python 3.10+ and PyTorch 2.3+ on Linux, macOS, or Windows. CURE, kNN, and the test-time baselines run on CPU or CUDA; the post-hoc baselines taken from OpenOOD (MSP, Energy, ViM, and others) need a CUDA GPU.

## Data and checkpoints

Pre-extracted features and model checkpoints are hosted on the Hugging Face Hub (`3chh/cure-data`, `3chh/cure-checkpoints`). A missing file is downloaded to `HF_HOME` on first use:

```bash
export HF_TOKEN=hf_...  # read-only Hugging Face token
```

Downloading is on by default (`CURE_HF_AUTO=1`). Set `CURE_HF_AUTO=0` to work offline with files placed in `data/features/` (or the folder given by `CURE_FEATURES`).

## Usage

### Command line

```bash
cure-ood list                  # registered methods and benchmarks
cure-ood run quick             # single-stream smoke test (about 1 minute)
cure-ood run master10_81       # main table: 81 groups x 10 seeds = 810 streams
cure-ood report master10_81    # Markdown report and summary JSON
```

### Python

```python
from cure_ood.data import Benchmark
from cure_ood.methods import build
from cure_ood.eval.metrics import detection_metrics

bench = Benchmark.load("cifar10")
stream = bench.stream("svhn", pi=0.20, seed=0)

cure = build("cure").fit(bench)
output = cure.score(stream)
metrics = detection_metrics(stream.y, output.scores)
print(f"AUROC: {metrics['auroc']*100:.2f}%, FPR95: {metrics['fpr95']*100:.2f}%")

# Batch-by-batch deployment
session = build("cure", batch=128).fit(bench).session()
step_output = session.step(stream.feats[:128])
```

## Repository structure

```
CURE/
├── CURE.pdf               # thesis
├── checkpoints/           # trained checkpoints (ResNet-20 on CIFAR-10)
├── configs/
│   ├── benchmarks/        # dataset definitions and kNN K settings
│   ├── experiments/       # evaluation protocols (main, ablation, realtime, ...)
│   ├── extract/           # feature extraction settings
│   ├── train/             # backbone training settings
│   └── oodd_t_out.json    # OODD official T-out values
├── notebooks/
│   └── EDA_Benchmark_OpenOOD.ipynb
├── papers/                # literature review spreadsheet and 56 reference PDFs
└── src/
    └── cure_ood/          # package: ops, stats, data, methods, eval, cli
```
