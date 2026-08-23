# Experiment: Track Aggregation (main_model)

## Baseline used

Documented temporal baseline spec (60-second segments, 6000 frames @ 100fps,
mean-pool factor 5 -> 1200 steps, TemporalCNN/PhraseMLP/HybridCNN
architecture, weighted CrossEntropyLoss, AdamW, ReduceLROnPlateau, early
stopping, **checkpoint selected by validation loss**, segment-level
evaluation). Literal baseline code files have not yet been supplied for a
file-by-file diff — this audit was performed against the written spec you
provided, with the checkpoint-selection detail confirmed directly.

**This README will need a follow-up pass once the actual `temporal_baseline/`
files are uploaded**, to confirm nothing else was missed.

## What this experiment tests

Whether aggregating segment-level softmax predictions up to the track level
(via `mean_probs`, `majority_vote`, `max_confidence`, or `weighted_mean`)
improves classification performance over raw segment-level predictions. This
is the **intentional** research modification of this model folder — it was
preserved as-is (`track_aggregation.py` unchanged).

## Files changed

| File | Change |
|---|---|
| `model.py` | Renamed from `cnn_model.py`. No logic changes. |
| `temporal_dataset.py` | Added per-segment `ids` passthrough for prediction traceability. No split/scaling logic changed. |
| `track_aggregation.py` | Unchanged — this is the intentional experimental component. |
| `evaluate.py` | Renamed from `evaluate_temporal_model.py`. Fixed stale `TARGET_PAIRS` (removed "Begada", a raga not in the 16-raga set). Added macro-F1, per-class metrics CSV, confusion matrix PNG, predictions CSV. Split segment-level (`full_evaluate`) from track-level (`evaluate_track_aggregated`) so aggregation can never silently affect segment-level numbers. |
| `train.py` | Renamed from `train_temporal_cnn.py`. **Checkpoint selection changed from validation accuracy (optionally track-aggregated) to validation loss**, per confirmed baseline behavior. **Experiment naming changed from a folder-path-derived string to an explicit `--experiment_name` argument** (the old method would have collapsed to the literal string `"main_model"` for every run once moved here). Added seeding (`--seed`, default 42) with documented cudnn determinism tradeoff. Added full `config.json` per the standardized schema. Removed per-epoch full evaluation (was writing a full classification report/confusion matrix to disk every epoch); full evaluation now runs once, on the best checkpoint. |
| `feature_extraction/segmentation.py` | Import path updated to `src.main_model.*`. No logic changes. |
| `feature_extraction/temporal_feature_utils.py` | Unchanged. Flagged: most helper functions in this file (`segment_1d`, `aggregate_1d`, etc.) appear unused by the current pipeline — see remaining uncertainties. |

## Discrepancies fixed (accidental)

1. Checkpoint selection: val-accuracy (optionally track-aggregated) → val-loss.
2. Track aggregation was coupled into the training loop's checkpointing; now strictly a downstream, opt-in evaluation stage.
3. Experiment naming derived from file-system path → explicit CLI argument (latent critical bug for the main_model workflow).
4. Stale/incorrect `TARGET_PAIRS` (included a removed 20-raga class) → replaced with your documented Sankarabharanam↔Mohanam / Kambhoji↔Kharaharapriya / Kalyani↔Hamsadhwani.
5. Missing macro-F1, per-class CSV, confusion matrix image, predictions export → added.
6. Missing seed / config.json → added.

## Intentional modification preserved

Track-level prediction aggregation (`track_aggregation.py`, `evaluate_track_aggregated`), now cleanly separated from segment-level evaluation and from training-time model selection.

## Inputs / features

Depends on `--feature_group` (static: 13ch / movement: 17ch / hybrid: 30ch + 321-d phrase / phrase: 321-d only). Channel/feature name lists are recorded per-run in `config.json["features"]`.

## Evaluation level

Segment-level is always produced (`cnn_{mode}_*` files). Track-level is additionally produced only if `--aggregate_tracks` is passed (`track_cnn_{mode}_*` files), and never influences which checkpoint was selected.

## Feature importance

**Not implemented.** No feature-importance code was present anywhere in the uploaded `temporal_track_aggregation` files. Per your instructions I have not invented one — see "Remaining uncertainties" below.

## Remaining uncertainties

- **I don't have enough information to determine** whether the old `TARGET_PAIRS` (including "Begada") should be preserved as a separate legacy analysis, or were simply stale. Currently replaced outright.
- **I don't have enough information to determine** whether `drop_last=True` on the training DataLoader is intentional given the smaller 16-raga dataset size — left unchanged, flagged.
- **I don't have enough information to determine** whether the unused helper functions in `temporal_feature_utils.py` (`segment_1d`, `segment_2d`, `aggregate_1d`, `aggregate_2d`, `aggregate_embeddings`, naming helpers) are dead code specific to this folder, or are called by something outside the files you've uploaded so far (e.g. the legacy `build_training_matrix_temporal.py` pathway).
- **No feature-importance implementation exists yet** for this model — needs a decision on method (e.g. permutation importance per channel/mean-pooled feature) before it can be added, per your caution in section 16–17 about not blindly assuming one method transfers across architectures.
- This entire audit was done against the **written baseline spec**, not literal baseline code (since the baseline upload hasn't happened yet). Recommend re-diffing once those files arrive.