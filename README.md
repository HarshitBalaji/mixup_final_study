# When Does Mixup Help? — Restarted Low-Label Image Classification Study

**Purpose:** Reproduce and extend the November 2026 Mixup pilot using a lightweight CNN, answer the five peer reviews, investigate conditions of benefit, and examine accuracy **and** predictive confidence without using the earlier viewed official test sets for model selection.

This is a runnable, *manual-stage* PyTorch experiment, not a report of new experimental findings. **No real CIFAR-10 / Fashion-MNIST runs are included.** The original 36 frozen ResNet-18 runs and 80 earlier CNN runs are **historical/exploratory evidence** and are not imported into this project.

## What the new implementation does

- Fresh **94,762-parameter** CIFAR-10 CNN and **94,186-parameter** Fashion-MNIST CNN, rebuilt independently for each run; no pretrained weights, and no model weights carried between label fractions or conditions.
- Five **nested, class-balanced fractions** (5, 10, 25, 50, 100%) of a fixed, stratified **89% original-training-set pool**. A separate fixed **1% is for validation**; another 10% becomes the new-to-this-study holdout. **Fractions are of the 89% training pool, not the original complete dataset**. Keeping the validation pool small avoids using more validation labels than training labels in the 5% setting.
- Four conditions: `none`, `ordinary`, `mixup_only`, `mixup_ordinary`.
- One **targeted** optional variant: `local_mixup`, which pairs examples with nearest neighbours **within a minibatch in features of an independently trained clean CNN**. This is a *feature-neighbour Mixup proxy*, **not** a faithful implementation of the published Local Mixup loss; do not describe it as such.
- Independent **per-image** λ sampled from Beta(α,α); mixed targets trained via weighted cross-entropy.
- SGD/momentum, cosine schedule, 20 or 30 epochs, **4 final seeds** (0–3). Stage 0 calibrates 20 vs 30 and α∈{0.05,0.2,0.4} with seeds 90 and 91.
- Epoch-by-epoch **clean training accuracy**, validation accuracy/macro-F1/NLL/Brier/ECE/confidence and best validation macro-F1 checkpoint.
- Individual stages, transparent run-directory configuration hashes, strict resume checks, validation-only reports; separately gated final holdout evaluation.
- Optional feature-space intrusion proxy on training-pool images with no reliance on the holdout set.

## Fast start

```bash
unzip mixup_final_study_v1.zip
cd mixup_final_study
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
python -m pytest -q
```

If CUDA says `False`, check the installation instructions at https://pytorch.org/get-started/locally/ for a **matched CUDA torch and torchvision pair**. CPU tests work without CUDA, but real training will be slower.

All commands below assume the extracted `mixup_final_study` folder is the current working directory. They use `workspace/data`, `workspace/splits`, `workspace/runs`, and `workspace/reports` by default. The initial dataset download requires internet.

### Stage 0 — Calibration (4 manual parts)

Each command is independently repeatable; already completed configs skip. These run 12 configurations each on the **10% train-pool fraction** and never evaluate the holdout.

```bash
python -m mixup_final.cli calibrate --dataset cifar10 --epochs 20
python -m mixup_final.cli calibrate --dataset cifar10 --epochs 30
python -m mixup_final.cli calibrate --dataset fashion_mnist --epochs 20
python -m mixup_final.cli calibrate --dataset fashion_mnist --epochs 30
python -m mixup_final.cli calibration-report
```

For a first quick speed check, **before** executing the full calibration:

```bash
python -m mixup_final.cli calibrate --dataset cifar10 --epochs 20 --max-runs 1
```

Then repeat that command without `--max-runs` to finish the remaining configurations. See `MANUAL_STAGES.md` for every command.

Using **validation means across seeds 90 and 91**, select **one global epoch count (20 or 30)** for both datasets and **one alpha per dataset**, carried across all fractions. Compare convergence and ordinary versus clean performance before locking. If no configuration trains sufficiently by epoch 30, document the capacity/optimization limitation rather than pushing beyond the agreed compute cap.

### Freeze the protocol (only once)

**Example** below shows default values. Replace them with decisions made from calibration validation evidence:

```bash
python -m mixup_final.cli lock --epochs 20 \
  --alpha-cifar10 0.2 --alpha-fashion-mnist 0.2 \
  --confirm-validation-only
```

This creates `workspace/protocol_lock.json`. The final run matrix is now fixed; the CLI refuses to overwrite the lock. Use `--skip-local` **at lock time** if the optional 16-run locality study cannot fit your compute budget. Do not delete/edit the lock just to chase holdout results.

### Main Stage 1 — CIFAR-10 5% (16 runs)

```bash
python -m mixup_final.cli stage --dataset cifar10 --fraction 5 --dry-run
python -m mixup_final.cli stage --dataset cifar10 --fraction 5
```

Each stage is **4 conditions × 4 fresh independent seeds**. Results are written to `workspace/reports/final/<dataset>/<fraction>pct/`, including `validation_per_run.csv`, `validation_aggregate.csv`, `validation_pairs.csv`, `status.json`. Runs are saved separately in `workspace/runs/final/.../` with config, indices, best and last checkpoints, epoch CSV and summary. Rerunning the same command resumes interrupted runs or skips completed ones. `--max-runs 1` allows you to execute just the next configuration.

The commands for all 10 stages, the optional locality stage and holdout evaluation are in **`MANUAL_STAGES.md`**.

### Stage 11 — Targeted locality test (if included in the lock)

After the relevant clean reference models are complete:

```bash
python -m mixup_final.cli intrusion --dataset cifar10 --fraction 5 --seed 0
python -m mixup_final.cli local-stage --dataset cifar10 --fraction 5
```

Repeat for both datasets at 5% and 10%. Locality-restricted mixing is exploratory, **not** a proof of manifold intrusion or a reproduction of Baena et al. (2024). Pairing both changes the pairing difficulty and the frequency of same-class pairs; the latter is recorded in the epoch logs.

### The final holdout: deliberate one-time gate

**Do not run until all predeclared main stages and the optional locality stages are complete and the protocol is locked.**

```bash
python -m mixup_final.cli holdout --dry-run
python -m mixup_final.cli holdout --confirm-final
python -m mixup_final.cli analyze --split holdout
python -m mixup_final.cli plots --split holdout
```

Results appear in `workspace/reports/holdout_per_run.csv` and `workspace/reports/holdout_final_combined/`. A `holdout_audit.json` prevents accidental repeat evaluation. Individual per-run `holdout_details.json` files preserve confusion matrices and 15-bin reliability diagrams.

*Research ethics note:* The original official benchmark test sets have already been viewed in earlier experiments. The new 10% holdout comes from the official training datasets and is new to **this protocol**, but some of those images were included in historical model training. New models strictly exclude that holdout. This is a validation of a newly locked protocol, **not an independent external dataset**. Use the old official test results as preliminary context, not as a directly comparable causal control.

## Research interpretation

See **`FINAL_PROTOCOL.md`** for the predeclared contrasts, conditions where Mixup may help, evidence needed for conclusions, exact meaning of the manifold-intrusion proxy, and the limitations from four seeds and a 20–30 epoch ceiling.

See **`REVIEWER_RESPONSE_MAP.md`** for a direct map from reviewer criticisms to the new protocol and remaining limitations.

## No unsupported claims

The code does not demonstrate that Mixup improves accuracy. That requires real training, validation-only configuration selection, locked holdout evaluation, analysis of paired differences, and appropriately cautious interpretation. Calibration can improve even when accuracy falls; report those outcomes separately.

## Files

- `mixup_final/model.py`: compact CNN
- `mixup_final/data.py`: fixed and nested splits; transforms
- `mixup_final/mixing.py`: per-sample Mixup and feature-neighbour pairing
- `mixup_final/metrics.py`: accuracy, macro-F1, NLL, Brier, ECE, confidence and confusion
- `mixup_final/train.py`: independent runs, checkpoint/resume, gated evaluation
- `mixup_final/report.py`: stage summaries and seed-paired differences
- `mixup_final/intrusion.py`: exploratory intrusion proxy
- `mixup_final/cli.py`: manual commands
- `mixup_final/plots.py`: charts
- `tests/`: automated tests
# mixup_final_study
# mixup_final_study
