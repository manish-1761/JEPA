# Phase 3 — Isolated JEPA objective pilots

These experiments were small, exploratory internal-validation pilots. They did not use the official test set, alter the established Phase 1/2 results, or establish statistical significance. The exact pilot runner source, configs, and JSON results are stored beside this report. Large pilot checkpoints are intentionally not copied into the submission bundle.

## Pilot A — Multi-layer teacher targets

The initial seed-42 pilot compared the existing pooled final-layer JEPA target with normalized averaging of the top four teacher layers. It showed +1.11 percentage points in CHOICE Macro-F1, but was preliminary. Two additional paired seeds showed CHOICE Macro-F1 deltas of 0.00 pp and −2.74 pp; their mean was −1.37 pp (sample SD 1.93 pp). Across the two confirmation seeds, mean deltas were −0.99 pp overall accuracy, −1.16 pp overall Macro-F1, and −1.37 pp CHOICE Macro-F1. The multi-layer variant's peak memory was approximately 568 MB higher. Lower pretraining validation loss did not correspond to consistent downstream gains.

**Decision:** not reproducibly beneficial; retain the original pooled target. The two-seed confirmation and preliminary seed are reported separately in `multilayer/confirmation_report.md`.

The complete seed-wise, representation, computational, and final-decision analysis is in [`multilayer/multilayer_jepa_confirmation_analysis.md`](multilayer/multilayer_jepa_confirmation_analysis.md).

## Pilot B — Masked token-level targets

The control used pooled sentence-level targets; the variant predicted the final contextual teacher vectors at corrupted subword positions. Both conditions shared the same initial JEPA checkpoint, data, masks, seed (42), and downstream evaluation. The pilot used 800 pretraining train groups, 128 internal pretraining-validation groups, 854 downstream train examples, and 402 internal validation examples. It ran one pretraining epoch and three downstream epochs.

At the last downstream epoch, both conditions had 45.52% accuracy, 20.88% mean task Macro-F1, and identical CHOICE/NOUL/SCORE Macro-F1 (6.41% / 40.25% / 15.98%). Pretraining validation loss was 0.002172 for control and 0.002204 for variant. Effective rank and variance were similar; neither triggered the pilot collapse warnings. The variant's measured peak GPU memory was 2,157 MB versus 1,586 MB for control (+570 MB).

**Decision:** neutral/inconclusive, with no downstream benefit observed and additional memory cost. A one-seed pilot cannot exclude sampling or optimization noise. This was data2vec-inspired, not a reproduction: it used final-layer targets and existing JEPA components, without data2vec's layer-averaged targets or full training recipe. The required aligned subword masks differed from the original text-level masking for both conditions.

## Technical and publication limits

The pilot populations and schedules were deliberately small. They support implementation/stability checks only, not claims about general model quality. Do not merge the token-level result with multi-layer-target experiments or the Phase 2 matrix. Do not launch additional experiments without a separate research decision.
