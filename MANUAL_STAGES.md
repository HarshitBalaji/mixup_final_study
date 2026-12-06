# Manual execution sequence

All commands start in the project folder. To run one new configuration rather than the whole stage, append `--max-runs 1`. A rerun skips completed configurations and can continue an interrupted epoch sequence from its own `last.pt`. Every command uses **validation** and training data only; holdout is a separate final command.

## Stage 0: Calibration (48 runs total)

The α sensitivity is performed at **10% labels**, with two exploratory seeds (90, 91), at both epoch budgets (20, 30). Per dataset/epoch there are 12 runs: 2 seeds × [none, ordinary, Mixup-only α 0.05, 0.2, 0.4, combined α 0.2]. Since the final main experiment is already large, the sensitivity survey is deliberately small.

```bash
# Check the plan without training
python -m mixup_final.cli calibrate --dataset cifar10 --epochs 20 --dry-run

# 0a. CIFAR-10, 20 epochs
python -m mixup_final.cli calibrate --dataset cifar10 --epochs 20

# 0b. CIFAR-10, 30 epochs
python -m mixup_final.cli calibrate --dataset cifar10 --epochs 30

# 0c. Fashion-MNIST, 20 epochs
python -m mixup_final.cli calibrate --dataset fashion_mnist --epochs 20

# 0d. Fashion-MNIST, 30 epochs
python -m mixup_final.cli calibrate --dataset fashion_mnist --epochs 30

# All calibration results
python -m mixup_final.cli calibration-report
```

**Manual decision:** Use validation macro-F1 and train/val learning curves to choose **one common epoch budget** and **one α per dataset**. Do not select based on old official test or new holdout values. Examples:

```bash
python -m mixup_final.cli lock --epochs 20 \
  --alpha-cifar10 0.2 --alpha-fashion-mnist 0.2 \
  --confirm-validation-only
```

> Adjust the example values to match validation evidence. `lock` is deliberately a one-time action. It also fixes seeds, optimizer, fractions, and whether the targeted locality stage is included.

## Main experiment: 10 manual stages × 16 runs = 160 runs

Each command is a **separate** manually launched batch:

```bash
# Stage 1
python -m mixup_final.cli stage --dataset cifar10 --fraction 5

# Stage 2
python -m mixup_final.cli stage --dataset fashion_mnist --fraction 5

# Stage 3
python -m mixup_final.cli stage --dataset cifar10 --fraction 10

# Stage 4
python -m mixup_final.cli stage --dataset fashion_mnist --fraction 10

# Stage 5
python -m mixup_final.cli stage --dataset cifar10 --fraction 25

# Stage 6
python -m mixup_final.cli stage --dataset fashion_mnist --fraction 25

# Stage 7
python -m mixup_final.cli stage --dataset cifar10 --fraction 50

# Stage 8
python -m mixup_final.cli stage --dataset fashion_mnist --fraction 50

# Stage 9
python -m mixup_final.cli stage --dataset cifar10 --fraction 100

# Stage 10
python -m mixup_final.cli stage --dataset fashion_mnist --fraction 100
```

Inspect the **validation** results after a stage, but **do not change the protocol** in response. For example:

```bash
python -m mixup_final.cli report --dataset cifar10 --fraction 5
python -m mixup_final.cli analyze --split validation
python -m mixup_final.cli plots --split validation
```

Important: `--force` deletes and reruns the matching run directories. Don't use it casually; it is not necessary for normal resume.

## Locality / manifold intrusion (optional predeclared stage 11)

First run the intrusion proxy **using only the training pool** and a clean trained CNN. For instance:

```bash
python -m mixup_final.cli intrusion --dataset cifar10 --fraction 5 --seed 0 --n 500
python -m mixup_final.cli intrusion --dataset fashion_mnist --fraction 5 --seed 0 --n 500
```

Then execute **four** local Mixup stages (16 additional runs total). Each uses the same split/seed/α/epoch budget as its standard Mixup reference, with the nearest-neighbour selection in the clean CNN's feature space. A clean reference model for the same dataset/fraction/seed must already exist.

```bash
python -m mixup_final.cli local-stage --dataset cifar10 --fraction 5
python -m mixup_final.cli local-stage --dataset fashion_mnist --fraction 5
python -m mixup_final.cli local-stage --dataset cifar10 --fraction 10
python -m mixup_final.cli local-stage --dataset fashion_mnist --fraction 10
```

Generate locality reports:

```bash
python -m mixup_final.cli report --dataset cifar10 --fraction 5 --phase variant
python -m mixup_final.cli analyze --phase variant --split validation
python -m mixup_final.cli compare-local
```

The `compare-local` command joins local and standard Mixup runs on `(dataset, fraction, seed)` and writes their paired validation accuracy differences to `workspace/reports/locality_comparison/paired_differences.csv`.

## Final reserved holdout — one intentional evaluation

```bash
python -m mixup_final.cli holdout --dry-run
python -m mixup_final.cli holdout --confirm-final
python -m mixup_final.cli analyze --split holdout
python -m mixup_final.cli plots --split holdout
```

The CLI refuses holdout evaluation if **any predeclared run** is missing. It then records the evaluation in an audit file to prevent accidental retesting. All test metrics are available for the final paper, including accuracy, macro-F1, NLL, Brier, ECE, mean confidence, and confusion matrices.

## Expected run counts

| Phase | New training runs |
|---|---:|
| Stage 0 (2 datasets × 2 epoch budgets × 6 conditions × 2 seeds) | 48 |
| Stages 1–10 (2 datasets × 5 fractions × 4 conditions × 4 seeds) | 160 |
| Stage 11 (2 datasets × 2 fractions × 1 local variant × 4 seeds) | 16 |
| **Total with locality** | **224** |
| **Total without locality** | **208** |

These are model training runs; calibration and final stages are *new independent runs*. Hardware runtime must be measured from calibration `elapsed_seconds` and epoch logs, because speed depends on the RTX 3050 configuration, PyTorch backend, data loading and validation overhead.

## Folder guide

```text
workspace/
  protocol_lock.json
  data/                      downloaded datasets
  splits/                    fixed indices for both datasets
  runs/calibration/          stages 0a–0d
  runs/final/                stages 1–10
  runs/variant/              stage 11
  reports/calibration/       val-only tuning reports
  reports/final/             one folder per manual stage
  reports/variant/           locality validation reports
  reports/intrusion/         example-level diagnostic and summary
  reports/holdout_per_run.csv
  reports/holdout_audit.json
  reports/holdout_final_combined/
```
