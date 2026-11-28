# Handoff: revising the Emotionotopy physiological-decoding paper

Context for continuing this work in a new Claude Code session (e.g. a local
session in the Claude desktop app on the author's own computer).

## Background

- Repo: M.Sc. thesis code. PPG (StudyForrest, 15 participants, 8 movie runs) and
  pupil features, 2-s windows, predict group-level Emotionotopy ratings
  (polarity, complexity, intensity; Lettieri et al. 2019) with CNN / CNN-LSTM.
- Rejected at Communications Psychology and at a NeurIPS 2026 foundation-model
  workshop. Reviewer points: ~1% model differences with no uncertainty, no
  single-task controls, weak multi-task motivation, no foundation-model angle,
  Figure 1 blurry.
- Data files (author's Google Drive, folder "Colab Notebooks"):
  `downsampled_preprocessed_flagged_PPG_diminished.csv` (193 MB),
  `Pupil_Features_diminished.csv`, `emotion_dimension_normalized.csv`,
  `emotion_dimension_normalized_Shifted.csv` (has 74 trailing blank rows; harmless).
  Rows: 15 participants x 3595 windows, aligned by row index (verified consistent).

## Findings so far (pupil + labels only; PPG not yet re-analysed)

1. **Chance level is not 50%.** Majority-class accuracy after thresholding at 0.5,
   on the 47,156 usable windows:
   - Shifted labels: polarity 57.4%, complexity 53.4%, intensity 62.4%, macro 57.7%
     (paper reported 64.5 / 64.9 / 65.2, macro 65.2).
   - Raw labels: 70.6 / 51.0 / 95.3, macro 72.3 (paper: intensity 94.8% = below chance).
   - Reason: labels are right-skewed, so mean-centring at 0.5 leaves the median below 0.5.
2. **Random 80/20 window split leaks.** All participants share the same label at the
   same movie second; a kNN that only sees movie time scores 100% on all targets.
3. **Leave-one-run-out (LORO), pupil GBM, raw labels, per participant x run r,
   bootstrap CI over participants and runs, 200 circular shifts:**
   polarity r = 0.15 [-0.00, 0.28], p_holm = 0.015; complexity r = -0.04 (n.s.);
   intensity r = 0.03 (n.s.). Pupil carries weak polarity information, none for complexity.
4. Methods text vs code mismatches to fix in the manuscript: PPG is decimated
   (`iloc[::5]`), not averaged; pupil is never downsampled (kept at 1000 Hz);
   shifted-label Model 2 lacks ReLU after Dense(216)/Dense(96) and uses a ReLU output,
   unlike the raw-label version; no script produces the shifted-label file.

## Tools already in the repo (branch `claude/loving-lamport-g27svj`)

- `analysis/pupil_baselines.py` — chance level, movie-time leakage demo, pupil LORO + null.
- `analysis/loro_deep_models.py` — CNN / CNN-LSTM with LORO, early stopping on a held-out
  training run, seeds, `--targets` for single/multi-task, `--inputs ppg|pupil|ppg+pupil`,
  `--null-shifts`; saves per-fold predictions. Intended for Colab GPU.
- `analysis/loro_stats.py` — per participant x run scores, seed SD, bootstrap CIs,
  circular-shift p-values with Holm correction, paired model comparison (Wilcoxon).

## Supervisor's requests (session notes, translated)

1. Separate train and test data properly (-> LORO).
2. Uncertainty analysis.
3. Chance level.
4. Single-task vs multi-task comparison.
5. Use a foundation model; make features match commercial wearables
   (e.g. heart rate reported every 2 s).
6. Collaboration with Shima: use the model as a predictive model (premature until LORO
   shows signal).
7. Tabular foundation model "Tab Psm" — presumably **TabPFN**; confirm with the author.

## Plan

1. Extract wearable-style HR from the PPG (beat detection on continuous signal,
   HR over a rolling ~10 s window, reported every 2 s; optionally HRV over longer windows).
2. Tabular models with LORO + full uncertainty: ridge, GBM, TabPFN; inputs HR, pupil, both;
   single- vs multi-task. For TabPFN consider group-averaged physiology per movie window
   (3595 rows) to fit its sample limit and to match the group-level labels.
3. Deep models: run `loro_deep_models.py` in Colab (5 seeds, null shifts), then `loro_stats.py`.
4. Optional: PPG foundation-model embeddings (e.g. PaPaGei, needs ~10 s context) + linear probe.
5. Decide the paper's story and venue from the results (TAC only if complexity beats the
   null; otherwise a methods/limits paper, e.g. leakage under stimulus-locked group labels).
6. Rewrite the manuscript: Methods matching the code, new Results with CIs and nulls,
   vector Figure 1, documentation in README.

Report negative results honestly; do not tune toward the null-free random split.
