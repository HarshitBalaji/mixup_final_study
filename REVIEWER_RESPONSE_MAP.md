# Map of the five uploaded reviewer PDFs to the fresh experiment

This is based on the actual files `Paper05_Review01.pdf`, `Paper05_Review2.pdf`, `Paper05_Review2 (2).pdf`, `Paper05_Review4.pdf`, and `Paper05_Review5.pdf` contained in the uploaded review archive. The two `Review2` PDFs are **distinct reviews**, not duplicate copies.

| Reviewer observation / request | Experimental response | Remaining limitation |
|---|---|---|
| All reviewers: frozen pretrained ResNet-18 cannot adapt to mixed images | Entirely new, lightweight 3-block CNN trained end-to-end from scratch; original 36 frozen-ResNet runs remain contextual | **Does not isolate freezing** because changing the architecture changes other variables. We cannot claim causal proof that freezing caused the pilot's negative results. |
| Reviews 1, 2(second), 4, 5: ordinary crop/flip unsuitable especially for Fashion-MNIST | Dataset-specific augmentation; factorized four conditions, including **Mixup-only**, and clean baseline | An ordinary augmentation policy can still hurt. Don't assume augmentation is intrinsically helpful. |
| Reviews 1, 2(first), 4, 5: only α=0.2 | Validation-only sweep α=0.05,0.2,0.4 at 10% labels | Small screen does not establish universal α optimum or a cross-fraction response surface. |
| Reviews 1, 2(first), 5: too few seeds | Four matched seeds in 160 new main runs, plus two exploratory calibration seeds | Four seeds remain underpowered for small effects; treat CIs carefully. |
| Review 5: only 5/10% fractions | Five labelled budgets, 5/10/25/50/100% of training pool | Definition differs from original paper due to new holdout and fixed 1% validation; report exact sample counts and validation labels separately. |
| Review 4: 20 epochs and lack of training accuracy prevent diagnosing under-/overfitting | Calibration 20 vs 30 epochs; validation curves + **clean training accuracy** each epoch | Results still limited to max 30 epochs; no claim of convergence when curves are still improving. |
| Review 4: black padding inflated by 224×224 ResNet resize | CNN trains at native 32×32 or 28×28, CIFAR uses reflection padding; Fashion uses only mild translation | Different preprocessing means old pilot and new result magnitudes are not directly comparable. |
| Review 4: feature-level mixing; Review 2(second): Manifold Mixup or unfreeze upper layers | **Deferred** to respect user's request for a single lightweight architecture and one targeted mixing variant. Replaces CutMix extension with feature-neighbour pair selection to investigate locality | Does not reproduce Manifold Mixup, FeLMi, AdaMixup or a fine-tuned ResNet. Describe them in related work. |
| Review 2(second): SGD target/function not explained | `FINAL_PROTOCOL.md` defines SGD, soft targets and weighted cross-entropy; paper methods should describe SGD objective and hyperparameters | Update the paper's prose and equations independently. |
| Review 4: damaged equations, repeated AI statement, mislabeled sections, weak related work | Flagged as **paper-editing tasks**, not numerical changes. Cite Manifold Mixup, CutMix, AdaMixup, Local Mixup and calibration research. | The code doesn't automatically repair the PDF manuscript. |
| Professor: 60% dog / 40% cat, prediction confidence | Model outputs **ten logits**, optimized with weighted cross-entropy; evaluation computes softmax to record maximum confidence, NLL, Brier, ECE and 15-bin reliability statistics | Mixing weights are target proportions, not model confidence or true image-content fractions. |
| Conversation: possible manifold intrusion | Nearest-clean-sample *conflict proxy* and targeted feature-neighbour Mixup at low budgets | Cannot establish that manifold intrusion caused a deficit from kNN behaviour alone; same-class partner shift is another explanation. |

## Writing the final discussion

- First give exact 4-seed paired effects under the locked holdout at each dataset/fraction.
- Then discuss RQ-specific results: ordinary augmentation interactions, Mixup strength screen, 20/30 optimization, calibration and locality.
- Finally revisit the original frozen ResNet pilot as motivation, keeping it methodologically separate.
- Mention **negative findings** explicitly; do not force a general positive conclusion.
