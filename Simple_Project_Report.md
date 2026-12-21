# Simple & Complete Project Report: Teaching AI to Make Structured Decisions Using JEPA

**Project Title:** Design and Development of a Lightweight JEPA-Inspired Model for Structured Decision-Making  
**Date:** November 2026  
**Status:** Research Complete (Original JEPA Architecture Retained)

---

## 1. The Big Idea (In Simple Words)

Imagine you are training an AI assistant to make decisions in complex situations—like choosing the best action in a web browser, judging whether a statement is true or false, or rating the quality of a response.

Normally, there are two common ways to train a language model (here, **DistilBERT**, a fast and lightweight version of BERT):
1. **Supervised Learning (Direct Training):** Give the AI labeled examples ("Here is the situation -> Here is the right decision") and train it directly. This works well when you have lots of labeled data, but labeling data is expensive.
2. **Masked Language Modeling (MLM — Fill-in-the-Blank):** Before giving any decision labels, hide random words in the situation descriptions and ask the AI to guess the exact missing words. This helps the AI learn the vocabulary and grammar of the domain.

**What did this project test?**  
We tested a third idea inspired by **JEPA (Joint-Embedding Predictive Architecture)**, proposed by Yann LeCun and related to *I-JEPA* and *data2vec*. Instead of forcing the AI to guess **exact missing words** (like MLM does), JEPA hides 25% of the situation text and asks the AI to predict the **overall meaning (abstract representation)** of the full, unhidden situation.

**Why try this?**  
Exact wording often doesn't matter for a decision—the *underlying meaning* of the situation does. We wanted to know:
1. Does JEPA pretraining on unlabeled situation text beat direct Supervised training?
2. Does JEPA help especially when we only have a **small amount of labeled data** (like 10% or 25%)?
3. Does JEPA beat **MLM** (the classic fill-in-the-blank pretraining)?
4. Which types of decision tasks benefit most from JEPA?
5. Can we improve JEPA further by changing *what* target meaning it predicts (multi-layer or token-level targets, or training longer)?

---

## 2. The Dataset & Safety Audits (Phase 1 Audit)

We used the **BEV Decision Mix** dataset (`avbiswas/bev-decision`, version `v1.0-150k`), which covers **18 real-world domains** (such as Sentiment/Emotion, Spatial/Logical Reasoning, Retail/Shopping, Tool & Workflow Decisions, Software Engineering, Software Security, Financial Reporting, Game-State Decisions, Browser Interaction, and more).

### Dataset Size & Verified Integrity
| Split | Rows | Unique Situation States | Decision Questions | SHA-256 Verified? |
|---|---:|---:|---:|---|
| **Training** | 125,614 | 116,655 | 239,747 | Yes (`1b163182...`) |
| **Official Test** | 24,386 | 23,352 | 44,162 | Yes (`eba9f9df...`) |

- **Zero State Overlap:** We checked normalized situation text across splits and found **0 shared states** between the training and official test files.
- **Grouped Splitting:** Because one situation can have multiple questions, all questions from the same situation were kept together in the same split so the model couldn't cheat by memorizing a situation from one question and answering another.

### Honest Audit Caveats Found
- **49 Label-String Matches:** A leakage check found 49 cases where exact label strings appeared inside the raw state text, and the automated leakage flag only checked instruction strings. While this doesn't prove target leakage, we note it as a limitation.
- **Transductive Pretraining Exposure:** In Phase 1, JEPA and MLM were pretrained on all eligible unlabeled training-split states—including states whose labels were later used for *downstream validation* (never the official test set, and never any validation labels).
- **Phase 1 Readiness Pilot:** An early smoke-test pilot (`PHASE1_READINESS_PILOT_REPORT.md`) aimed for 15 steps on 256 samples, but only ran **7 steps** (7 batches of size 32) in 2.84s (loss `0.0012`, peak VRAM `3,824.7 MB`). Although all code/gradient/checkpoint checks passed, it was marked **NO-GO** for the 15-step gate because the batch count was too small.

---

## 3. How the Three Models Work

All three models share the exact same **DistilBERT** backbone (768 hidden dimensions, max 256 tokens, masked-mean pooling + L2 normalization) and the exact same downstream decision heads:

1. **Supervised Baseline:** Starts from standard pre-trained `distilbert-base-uncased` and trains directly on labeled decision questions.
2. **MLM (Domain-Adapted Baseline):** First trains DistilBERT for **1 epoch** on the unlabeled situation text using fill-in-the-blank word prediction (final validation loss: **1.2834**), then fine-tunes on labeled decisions.
3. **JEPA (Our Tested Approach):**
   - **Input Views:** Masks contiguous spans of words (25% target rate, up to 4 words per span) for the *Context Encoder*, while keeping the full unmasked text for the *Target Encoder*.
   - **Two Encoders + Predictor:** The *Context Encoder* learns via gradient descent. The *Target Encoder* is a frozen copy updated slowly via **Exponential Moving Average (EMA, momentum = 0.996)**—no gradients flow through it, preventing trivial shortcuts. A **2-layer, 768-dim residual Predictor** tries to predict the Target Encoder's normalized output from the Context Encoder's output using **Normalized MSE loss**.
   - **Pretraining Results (Phase 1):** Trained for **3 epochs** on **89,759** training states and **9,973** validation states. Best validation loss: **0.000114**; final validation loss: **0.000209**. Final epoch telemetry showed healthy spread (mean per-dimension SD: **0.03045**, mean pairwise cosine similarity: **0.21025**), though a separate tiny 4-state check flagged a small-sample collapse warning (SD `0.01815`, cosine `0.588`).

---

## 4. The Three Decision Tasks

Every model is evaluated on **44,162 official test questions** split across three task types:
- **CHOICE (18,554 test questions):** Pick the right option among candidate choices. *(Majority-class baseline: 36.27% accuracy, 5.32% Macro-F1)*
- **NOUL (16,175 test questions):** Binary yes/no or true/false proposition verification. *(Majority-class baseline: 66.15% accuracy, 39.81% Macro-F1)*
- **SCORE (9,433 test questions):** Ordinal 7-level quality/severity rating (also measured by Mean Absolute Error, **MAE**, where lower is better). *(Majority-class baseline: 20.69% accuracy, 4.90% Macro-F1)*

*(Overall mixture majority-class accuracy baseline: 43.89%)*

---

## 5. Main Experiment Results (Phase 2: 36 Runs)

To be thorough and not rely on a single lucky random seed, we ran **36 experiments**:
- **3 Models** (Supervised, JEPA, MLM)
- **4 Label Fractions** (10%, 25%, 50%, 100% of labeled training data)
- **3 Random Seeds** (42, 123, 2026)

Each run trained for 3 downstream epochs (~4.07 GB peak GPU memory; ~3.7 minutes at 10% labels up to ~29 minutes at 100% labels).

### 5.1 Overall Accuracy, Overall Macro-F1, and CHOICE Macro-F1 (Mean ± SD across 3 seeds)

| Label Fraction | Model | Overall Accuracy (%) | Overall Macro-F1 (%) | CHOICE Macro-F1 (%) |
|---:|---|---:|---:|---:|
| **10%** | Supervised | 53.50 ± 1.05 | 39.31 ± 1.14 | 12.07 ± 1.75 |
| **10%** | **JEPA** | 54.18 ± 0.97 | **40.93 ± 1.68** | **20.69 ± 0.30** |
| **10%** | **MLM** | **54.30 ± 0.36** | 40.13 ± 0.11 | 15.12 ± 4.40 |
| **25%** | Supervised | 58.96 ± 0.14 | 49.11 ± 0.77 | 24.07 ± 4.00 |
| **25%** | JEPA | 58.80 ± 0.42 | 48.85 ± 2.89 | 27.82 ± 6.45 |
| **25%** | **MLM** | **62.43 ± 2.01** | **51.28 ± 2.33** | **31.91 ± 6.14** |
| **50%** | Supervised | 64.08 ± 0.69 | 54.34 ± 0.90 | 34.45 ± 3.29 |
| **50%** | JEPA | 61.87 ± 0.80 | 53.70 ± 0.97 | 36.22 ± 2.72 |
| **50%** | **MLM** | **65.24 ± 2.56** | **56.13 ± 5.50** | **40.97 ± 16.19** |
| **100%** | Supervised | 69.17 ± 0.22 | 61.10 ± 1.59 | 50.49 ± 5.40 |
| **100%** | **JEPA** | 68.00 ± 0.49 | **62.97 ± 0.25** | **58.48 ± 1.53** |
| **100%** | **MLM** | **70.16 ± 0.11** | 62.73 ± 2.76 | 54.81 ± 6.94 |

### 5.2 Task-Wise Breakdown (Mean across 3 seeds)

| Label Fraction | Model | CHOICE Acc / F1 | NOUL Acc / F1 | SCORE Acc / F1 / MAE (↓) |
|---:|---|---:|---:|---:|
| **10%** | Supervised | 39.16 / 12.07 | 77.05 / **72.93** | 41.33 / **32.91** / 1.097 |
| **10%** | JEPA | **42.61 / 20.69** | 75.30 / 70.28 | 40.72 / 31.81 / 1.117 |
| **10%** | MLM | 40.69 / 15.12 | **77.19** / 72.64 | **41.80** / 32.63 / **1.061** |
| **25%** | Supervised | 43.44 / 24.07 | **82.34 / 80.02** | **49.39 / 43.24 / 0.876** |
| **25%** | JEPA | 45.54 / 27.82 | 80.84 / 77.81 | 47.10 / 40.92 / 0.911 |
| **25%** | MLM | **51.94 / 31.91** | 82.22 / 79.47 | 49.14 / 42.46 / **0.876** |
| **50%** | Supervised | 52.30 / 34.45 | 83.78 / 81.71 | **53.49 / 46.86 / 0.791** |
| **50%** | JEPA | 48.66 / 36.22 | 82.93 / 80.48 | 51.71 / 44.39 / 0.827 |
| **50%** | MLM | **54.96 / 40.97** | **84.11 / 81.79** | 53.14 / 45.63 / 0.800 |
| **100%** | Supervised | 61.74 / 50.49 | 85.22 / 83.42 | 56.28 / **49.40** / 0.764 |
| **100%** | JEPA | 60.05 / **58.48** | 84.51 / 82.50 | 55.34 / 47.92 / 0.774 |
| **100%** | MLM | **63.42** / 54.81 | **85.90 / 84.25** | **56.44** / 49.12 / **0.756** |

### What Do These Results Tell Us?
- **MLM is the strongest overall accuracy winner:** MLM led overall accuracy at **every single label fraction** (54.30%, 62.43%, 65.24%, 70.16%).
- **JEPA's superpower is CHOICE Macro-F1:** Macro-F1 measures balanced performance across all classes (not just common ones). JEPA beat Supervised on CHOICE Macro-F1 at **all 4 fractions** (+8.62 pp at 10%, +3.76 pp at 25%, +1.78 pp at 50%, +7.99 pp at 100%) and beat MLM at **10%** (+5.57 pp) and **100%** (+3.67 pp). At 100% labels, JEPA also edged out MLM in overall Macro-F1 (62.97% vs 62.73%).
- **JEPA struggles on NOUL & SCORE:** On binary verification (NOUL) and ordinal rating (SCORE), JEPA consistently trailed both Supervised and MLM by ~1–2.5 percentage points and had slightly worse SCORE MAE.
- **No universal low-data breakthrough:** At 10% labels, JEPA beat Supervised slightly (+0.68 pp accuracy, +1.62 pp Macro-F1) but still trailed MLM on accuracy (-0.12 pp).

---

## 6. Testing Improvements to JEPA (Phase 3 Pilots)

Before changing the main JEPA design, we ran two small, isolated **internal-validation pilots** (never touching the official test set):

### Pilot A: Multi-Layer Teacher Target (Averaging Top 4 Layers)
- **Idea:** Instead of predicting only the *last* layer of the Target Encoder, average the top 4 layers (like *data2vec*).
- **Preliminary Seed 42:** Looked promising (+0.25 pp overall accuracy, **+1.11 pp** CHOICE Macro-F1).
- **2 Confirmation Seeds (123 & 2026):** **Failed to reproduce!** Mean paired changes vs. original JEPA:
  - Overall Accuracy: **-0.99 pp** (50.32% -> 49.33%)
  - Overall Macro-F1: **-1.16 pp** (26.31% -> 25.15%)
  - CHOICE Macro-F1: **-1.37 pp** (+0.00 pp in seed 123, -2.74 pp in seed 2026)
  - SCORE Macro-F1: **-2.12 pp** | NOUL Macro-F1: **0.00 pp**
  - **Memory Cost:** Used **+568 MB** more peak GPU memory (2,155 MB vs 1,587 MB).
- **Decision:** **Rejected.** Even though pretraining validation loss was slightly lower, downstream performance dropped.

### Pilot B: Masked Token-Level Target
- **Idea:** Predict the Target Encoder's representations at the *individual masked subword positions* rather than a single pooled sentence representation.
- **Seed 42 Result (800 train / 128 val groups, 854 downstream train / 402 val):**
  - **Exact tie!** Both control and variant hit **45.52% accuracy**, **20.88% mean task Macro-F1**, and identical task Macro-F1s (CHOICE 6.41%, NOUL 40.25%, SCORE 15.98%).
  - **Memory Cost:** Used **+570 MB** more peak GPU memory (2,157 MB vs 1,586 MB, +36%).
- **Decision:** **Rejected** (neutral/inconclusive with clear memory overhead).

---

## 7. Additional & Extended Experiments

### 7.1 Exploratory Token-Level Hybrid Screen
- A separate single-seed screen compared a pooled-target control with a hybrid objective across 10%, 25%, 50%, and 100% labels on the official test set.
- Paired mean-task Macro-F1 differences were tiny (**+0.0000, +0.0002, +0.0001, +0.0006**). Because it was one seed and touched the official test set, it is treated as **exploratory only** and not evidence of improvement.

### 7.2 JEPA Extended 20 (Longer Pretraining on a Clean Corpus)
- **Why?** To test whether training JEPA for **20 epochs** (instead of 3) on a **strictly clean corpus** (removing all 10,896 downstream validation state groups, leaving **80,772 train** and **8,956 val** states) improves representations.
- **Pretraining Results:** Trained for 50,500 steps (~1 hr 52 min on RTX 4000 Ada, 3,370 MB peak VRAM). Validation loss steadily improved by **17.8%** (from `0.000205` at Epoch 1 to `0.000169` at Epoch 20) with **0% collapsed dimensions**. Effective rank peaked around Epochs 9–13 (~115.9–116.2 / 768) before dipping to 89.7 at Epoch 20.
- **Seed-42 Downstream Validation Screen (26,607 internal validation examples; official test set NOT touched):**
  - Compared the historical JEPA encoder against Epochs 5, 8, 10, 15, and 20.
  - At **100% labels**, **Epoch 8** achieved the highest validation accuracy (**68.16%** vs. historical **65.10%**) and highest validation Macro-F1 (**63.73%** vs. historical **62.36%**, CHOICE Macro-F1 **59.89%** vs. **55.84%**).
  - At **10%, 25%, and 50% labels**, the extended checkpoints performed similarly to or slightly below the historical encoder (e.g., 56.29–56.53% vs 56.96% at 10%; 59.19–59.75% vs 59.70% at 25%; 61.66–62.52% vs 62.58% at 50%).
  - *Caveat:* Single-seed validation screen only; differences combine training duration and corpus filtering, so confirmation seeds would be needed before drawing strong conclusions.

---

## 8. Limitations & Final Takeaway

### Key Limitations to Keep in Mind
1. **Small Seed Count (n = 3):** Only 3 seeds in the main matrix, so results are **descriptive** (no formal statistical significance tests).
2. **Repeated Official Test Evaluation:** All 36 main runs were evaluated on the same official test set, which increases the risk of optimistic interpretation.
3. **Transductive Exposure in Phase 1:** Unlabeled validation-split states were visible during Phase 1 pretraining (addressed in `JEPA_Extended_20`, but present in the main 36-run matrix).
4. **Incomplete Leakage Checker & Small Diagnostics:** 49 exact label-string matches existed in raw state text, and the 4-state reusable-encoder collapse check was too small to be conclusive.

### Bottom-Line Conclusion
- **Did JEPA universally win?** **No.** **MLM** (fill-in-the-blank pretraining) is the most reliable all-around winner for overall accuracy across all label amounts.
- **Where does JEPA shine?** **CHOICE Macro-F1**—helping the model make balanced, class-fair selections among candidate options, especially at 10% and 100% labeled data.
- **Why keep the original JEPA?** Both fancier variants (multi-layer and masked-token targets) added ~570 MB of GPU memory without reproducing any downstream gain. Keeping the simpler original JEPA and reporting negative/neutral ablations honestly is solid scientific practice.
