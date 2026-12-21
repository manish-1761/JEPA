# Held-Out Test Results Summary (External / User-Provided Run)

> [!NOTE]
> **Provenance & Seed/Checkpoint Status:**  
> The metrics below were provided directly by the author as a standalone held-out test summary. **No matching metric JSON/CSV, seed, or checkpoint path for these exact values exists in the current repository** (verified against [`Final_Report/consolidation/results/consolidated_36_runs.csv`](../Final_Report/consolidation/results/consolidated_36_runs.csv), [`Phase_2_Downstream_Evaluation/REPORT.md`](../Phase_2_Downstream_Evaluation/REPORT.md), and [`JEPA_Extended_20/metrics/downstream_validation_screen_seed_42.csv`](../JEPA_Extended_20/metrics/downstream_validation_screen_seed_42.csv)).
>
> - **Seed:** *Not recorded in repo (fill in before external submission, e.g., `seed = ...`)*
> - **Checkpoint(s) / Encoder Source:** *Not recorded in repo (fill in exact Phase 1 / Phase 2 checkpoint paths)*
> - **Authoritative Repo Baseline:** For the consolidated three-seed (36-run) results across seeds `42`, `123`, and `2026`, see [`Final_Report/final_report.md`](../Final_Report/final_report.md).

---

## 1. Overall Results

### Held-Out Test Accuracy

| Labels | Supervised Accuracy | JEPA Accuracy | MLM Accuracy | Best |
|---:|---:|---:|---:|---|
| **10%** | 53.57% | **54.66%** | 54.21% | **JEPA** |
| **25%** | 59.59% | 58.67% | **59.76%** | **MLM** |
| **50%** | 62.29% | 62.38% | **65.84%** | **MLM** |
| **100%** | 65.48% | 65.28% | **70.08%** | **MLM** |

### Held-Out Test Macro-F1

| Labels | Supervised | JEPA | MLM | Best |
|---:|---:|---:|---:|---|
| **10%** | 40.05% | **44.33%** | 39.77% | **JEPA** |
| **25%** | 48.07% | 48.06% | **50.96%** | **MLM** |
| **50%** | 51.02% | **55.76%** | 54.63% | **JEPA** |
| **100%** | 56.45% | 61.75% | **63.35%** | **MLM** |

---

## 2. What Do the Results Tell Us?

Three findings stand out from this run:

1. **Finding 1 — JEPA has a promising low-label result (10% labels):**
   - JEPA Accuracy: **54.66%** vs. Supervised Accuracy: **53.57%** (+1.09 pp)
   - JEPA Macro-F1: **44.33%** vs. Supervised Macro-F1: **40.05%** (**+4.28 pp** over Supervised learning)

2. **Finding 2 — MLM becomes increasingly competitive with more labels:**
   - At **100% labels**, MLM achieves **70.08% accuracy** and **63.35% Macro-F1**, outperforming both Supervised (+4.60 pp acc, +6.90 pp Macro-F1) and JEPA (+4.80 pp acc, +1.60 pp Macro-F1).

3. **Finding 3 — JEPA improves class-balanced performance at higher fractions:**
   - At **50% labels**, JEPA improves Macro-F1 by **+4.74 pp** over Supervised learning (55.76% vs. 51.02%) and leads MLM (54.63%).
   - At **100% labels**, JEPA improves Macro-F1 by **+5.30 pp** over Supervised learning (61.75% vs. 56.45%), even though raw accuracy is nearly identical (65.28% vs. 65.48%)—demonstrating that accuracy alone hides much of JEPA's class-balanced gain.
