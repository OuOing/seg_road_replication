# Frozen 13-tile confirmation artifact

Protocol and source IDs were fixed before image access. Every prediction was saved before label acquisition. `summary.json` contains all 13 source results and strict pooled/macro metrics. `candidates.csv.gz` contains all 99,301 undirected candidates, score features, four/eight-meter proxy labels, and four frozen scores. Imagery, GT files, checkpoints and dense NPZ caches are excluded from Git.

From the repository root, with numpy, scipy and scikit-learn installed:

```shell
python code/replay_public_ood.py
```

This CPU-only command checks saved scores, per-source/pooled/macro metrics, 0.5 decisions, and all 39 specified graph-construction conditions. It does not access local data, model weights, GT, or CUDA. It verifies stored proxy labels rather than establishing their validity. Component counts retain isolated nodes. Original edges are exactly the raw scores above 0.5, as also checked against the local frozen NPZ caches.

`images_acquired.json`, `predictions_frozen.json`, and `graphs_acquired.json` retain the phase evidence and publisher/cache hashes. The one-shot curl phase guards prevent label downloads before all 13 predictions are frozen. Historical failed requests are retained separately. These tiles form a systematic subset of 130 official OOD tiles, with geographic and pretraining independence unverified. All are viewed confirmation data after this evaluation; they are not untouched tests for a later tuned method.

Detailed positive and negative findings: [results](../../../2026-12-12_ood_confirmation_results.md). Supplementary replay and source-bootstrap results: `../../2026-12-12/ood_replay/summary.json`. The bootstrap supplements the frozen primary point comparisons and is not a geographic probability-sampling guarantee.
