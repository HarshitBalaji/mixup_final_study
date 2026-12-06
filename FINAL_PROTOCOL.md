# Locked-before-evaluation research protocol

## Research aim

**Question:** When labelled images are scarce, does standard input Mixup improve multiclass image classification over appropriately selected non-Mixup baselines? If any benefit exists, how does it vary with labelled-data budget, ordinary augmentation, mixing strength, training duration, and predictive calibration?

The original frozen ResNet-18 36-run pilot and the already examined 80 CNN runs provide motivation but **are not pooled into the new confirmatory numbers**. Neither the old official test results nor the new heldout results may be used to tune the new protocol.

## Design and capacity

- Dataset A: CIFAR-10, native RGB 32×32. Dataset B: Fashion-MNIST, native grayscale 28×28.
- Stratified split of **each official original training dataset**, fixed across models/seeds: **89% training pool, 1% fixed validation, 10% new holdout**. This uses no official original test data in the new study. The holdout uses images that participated in historical training, but are excluded from ALL models in this fresh experiment.
- Label budgets are **5%, 10%, 25%, 50%, 100% of the 89% training pool** (CIFAR-10: 2,225 / 4,450 / 11,125 / 22,250 / 44,500; Fashion-MNIST: 2,670 / 5,340 / 13,350 / 26,700 / 53,400 training images). The fixed validation pool contains 500 CIFAR-10 / 600 Fashion-MNIST labelled examples and is used only for model selection, not training. Report these additional validation labels separately from each training budget. All validation/holdout images are separate. For each seed, sampled training indices are nested across fractions; train, validation and holdout indices are disjoint.
- A **fresh 3-block CNN** (32/64/128 channels, BN/ReLU, max pooling ×2, global pooling, ten logits) is initialized and optimized independently for each dataset, fraction, condition, and seed.
- Fixed 4 conditions A: `none`, B: `ordinary`, C: `mixup_only`, D: `mixup_ordinary`.
- Ordinary policy: CIFAR-10 reflect-pad 4, random crop 32, horizontal flip 0.5; Fashion-MNIST translation of up to ~2 px, without flips. We **do not** claim these policies are optimal.
- Standard Mixup: a new Beta(α,α) λ **for each training example**, random partner within the minibatch, mixed input, weighted categorical cross-entropy for both source labels. This is equivalent to cross-entropy with a mixed one-hot target. A model's softmax probabilities are **predictions**, not identical to target mixing weights.
- Train with SGD (starting LR 0.01, momentum 0.9, weight decay 0.0005), cosine learning-rate decay, batch size 128. Train up to either **20 or 30 epochs**, selected before final runs; all final conditions share that epoch budget. Best checkpoint chosen by validation macro-F1 (first-best tie break).
- Stage 0 (validation-only): run at 10% label budget with seeds 90/91 and both 20/30 epoch schedules; test Mixup-only α ∈ {0.05,0.2,0.4}, plus no augmentation, ordinary augmentation, and combined α=0.2. Select **one global epoch count** and **one alpha per dataset**. An additional explicit calibration run can examine LR if the architecture has not learned sufficiently; record this as extra search, not as an unseen confirmatory experiment.
- Stages 1–10: fixed protocol, **four final seeds 0–3**, 160 runs. Seed-matched training subsets, initial model states, and minibatch shuffle RNG. Same training run is **never** reused across conditions/fractions.
- Targeted additional locality study: two datasets × 5/10% fractions × four seeds = **16 runs**. `local_mixup` uses the already-trained **clean-only CNN encoder of the matching dataset/fraction/seed** to select one of k=5 nearest non-self points **within the current minibatch**. This changes partner selection, nothing else; the α and augmentation-free policy match standard Mixup-only. This is **not** Baena et al.'s distance-weighted loss. The same-class partner frequency is logged; investigate it as a potential confounder.
- Exploratory intrusion proxy: an interpolation is flagged if its nearest clean training example (excluding source pair) is a **third class**, and the representation-space distance is at most the median nearest-neighbour distance among clean training examples. This is an **imperfect feature-space proxy**, not a definitive statement of manifold intrusion or what a human would label the synthetic image.

## Questions and primary comparisons

| Question | Primary measure | Contrast | Interpretation |
|---|---|---|---|
| H1: Does Mixup improve accuracy in scarce-label settings? | Holdout top-1 accuracy, macro-F1 | C (`mixup_only`) − A (`none`) at 5%,10%, for each dataset | Primary; unaffected by harmful ordinary augmentation |
| H2: Is the Mixup effect different with ordinary augmentation? | Accuracy difference | D (`mixup_ordinary`) − B (`ordinary`) at each fraction; also C−A | Isolate the incremental effect of Mixup within ordinary policy |
| H3: How does label budget affect the Mixup effect? | Paired differences vs fraction | 5,10,25,50,100 | Descriptive interaction; compare separately per dataset |
| H4: Does mixing strength affect performance? | Validation macro-F1 | α 0.05,0.2,0.4 at 10% labels | Calibration/sensitivity, **not** independent holdout proof for every alpha |
| H5: Does longer training reduce the Mixup deficit? | Validation curves and matched C−A | Common 20 vs 30 epoch calibration | Exploratory optimization-schedule hypothesis |
| H6: Does Mixup improve confidence/calibration? | Holdout NLL, Brier, ECE, confidence | C−A and D−B | Distinct from better top-1 accuracy |
| H7: Does pairing locality matter? | Validation/holdout accuracy, same-class rate, intrusion proxy | `local_mixup` − C at 5/10% | Exploratory targeted mechanism test, **not** proof of manifold intrusion |

## Evaluation and inference

- **Training**: log mixed-loss (cannot compare numerically with hard-label loss across arms) and accuracy on a fixed *clean* training subset using evaluation mode.
- **Validation**: clean, deterministic preprocessing, macro-F1 used for checkpoint selection; save top-1, macro-F1, NLL, ECE and Brier at every epoch.
- **Holdout**: only after lock and all selected stage runs are done. Perform one evaluation per run; save per-run holdout metrics, confusion matrix and reliability bins.
- For each dataset/fraction/contrast, compute per-seed paired accuracy difference in **percentage points**, report mean, sample SD and exploratory paired 95% t confidence intervals. A very small difference with an interval spanning zero is **inconclusive**, not proof of no effect. With 4 seeds, stability SD comparisons are descriptive.
- **Benefit decision** for a predeclared low-label comparison: positive paired mean accuracy difference, macro-F1 not meaningfully worse, and uncertainty reported. A strong claim of benefit additionally requires an interval excluding zero (mind multiple comparisons across datasets/fractions). A positive mean alone is tentative.
- For the four scarce-label primary comparisons (two datasets × two fractions), either apply Holm correction for formal tests or explicitly label all per-setting p-values/intervals exploratory. Do not claim a pooled effect treating correlated observations as independent.
- The question **cannot** be answered universally for all data/models by two benchmarks and a single small CNN. The final answer will be conditional: which tested settings help, harm or remain inconclusive; whether calibration benefits exist independently; which explanatory hypotheses received support.

## Manifold intrusion, carefully worded

The mixing weights (e.g., 0.6 and 0.4) define **soft target coefficients**, not true visible object percentages and not the model's predicted confidence. Intrusion means a synthetic interpolation conflicts with real-label manifold structure. Nearest-neighbour disagreement alone does not prove intrusion; feature quality, visual ambiguity and class overlap can create false flags. The locality pairing study is a targeted proxy for a possible causal factor, but it also changes source-pair distribution and same-class mixing frequency. Discuss these alternative explanations.

## What would constitute a concrete paper conclusion?

The final paper must answer separately:

1. **Classification gain?** Which 5/10% conditions, if any, have a reproducible positive C−A or D−B difference on the locked holdout? Quantify effects and uncertainty.
2. **Conditions?** Does ordinary augmentation reverse the sign? How does the effect change across five fractions and between datasets? Does α and 20 vs 30 epochs explain validation trends?
3. **Mechanism?** Do training/validation curves, same-class mixing, calibration metrics, and intrusion proxies support explanations, without equating proxy with proof?
4. **Limits?** 4 seeds, short training, one lightweight architecture, two benchmarks, small calibration α sweep, original official tests already viewed, no direct frozen vs fine-tuned ResNet ablation.

It is valid to conclude *"No reliable accuracy improvement from standard input Mixup was established in the tested scarce-label configurations, although calibration or particular mixing strengths show ..."* if that is what the data show. **Do not construct a result to fit the hypothesis.**

## Literature anchors

- Zhang et al., *mixup: Beyond Empirical Risk Minimization* (ICLR 2018): https://arxiv.org/abs/1710.09412
- Guo, Mao & Zhang, *MixUp as Locally Linear Out-Of-Manifold Regularization* (AAAI 2019): https://arxiv.org/abs/1809.02499
- Thulasidasan et al., *On Mixup Training: Improved Calibration and Predictive Uncertainty for Deep Neural Networks* (NeurIPS 2019): https://papers.neurips.cc/paper_files/paper/2019/hash/36ad8b5f42db492827016448975cc22d-Abstract.html
- Sohn et al., *GenLabel: Mixup Relabeling using Generative Models* (ICML 2022): https://proceedings.mlr.press/v162/sohn22a.html
- Baena, Drumetz & Gripon, *Local Mixup: Interpolation of closest input signals to prevent manifold intrusion* (Signal Processing 2024): https://www.sciencedirect.com/science/article/pii/S0165168424000148
- Yun et al., *CutMix: Regularization Strategy to Train Strong Classifiers with Localizable Features* (ICCV 2019): https://openaccess.thecvf.com/content_ICCV_2019/html/Yun_CutMix_Regularization_Strategy_to_Train_Strong_Classifiers_With_Localizable_Features_ICCV_2019_paper.html
- Verma et al., *Manifold Mixup: Better Representations by Interpolating Hidden States* (ICML 2019): https://proceedings.mlr.press/v97/verma19a.html
