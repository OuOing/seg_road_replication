---
name: road-reliability-research
description: Plan and run bounded road-network extraction and connection-reliability experiments, preserving graph-label semantics, source-level data separation, frozen evaluation and traceable research artifacts. Use for road segmentation/graph research and paper evidence checks.
---

# Road reliability research

Use this skill to turn an open-ended research request into measured experiments and defensible claims. Locate the current repository README and recent experiment reports before choosing the next experiment. Honor the user's current scope and existing authorizations; this skill does not grant permission for external publishing or additional spending.

## Choose the highest-value experiment

- Identify the missing evidence for the proposed paper claim. A stronger segmentation score alone does not validate calibrated connection probabilities or safe graph repair.
- Write the next bounded protocol before inference or fitting: model/data identity, source-level split roles, candidate/path definition, thresholds, metrics, resource limits, and decision gates. Describe follow-up exploration honestly when earlier results have already been viewed.
- Resolve dependencies with a time limit and a fallback that advances the same claim. Do not repeat package/download attempts or parameter searches merely because budget remains. Use existing independent resources concurrently where practical; do not infer authorization to spawn agents.
- A matching archive hash proves file identity, not stream completeness or matched-data coverage. Check decompression, complete members and image/graph pairing. If recovery is justified, make it explicit, retain the original failure and missing-member inventory, and label the recovered subset and its possible selection bias.
- Treat account usage, elapsed time, GPU time, download size and disk space as different budgets. Report only budgets actually observable or specified.

## Keep the target semantics explicit

- Pixel co-occurrence (PCS), existence of some connecting route, adjacency in a sampled graph, and truth of a specific proposed polyline are different labels.
- Save the actual proposed path. Compare endpoint localization, path support and resulting graph damage separately. Reachable endpoints may still form a false shortcut.
- Preserve original vector coordinates and nonplanar topology. Cropping, rasterization, synthetic boundaries and inserted nodes need explicit rules and synthetic geometry checks.
- Geometrically coincident vertices can encode different roads or turns. Preserve node identity when splitting edges; audit serializers and metric loaders before assuming they retain it. Same-component reachability and high centerline support can coexist with a damaging shortcut.
- Match GSD, input normalization, coordinate order and tolerance units. Do not apply a different backbone's normalization to a frozen model trained with another convention. A shared pixel tolerance need not represent a shared physical distance.

## Keep fitting and assessment roles separate

- Audit model training sources as well as file split names. A published checkpoint may have trained on a folder named validation; unknown provenance is not independent calibration evidence.
- Freeze candidate generation and prediction before assigning final assessment roles. Fit probability maps and risk rules outside final evaluation sources. Group uncertainty by source/region, rather than treating correlated candidates as independent.
- Reused development tests stay development tests. If a new holdout is needed, define roles before accessing labels and preserve the distinction from the official benchmark protocol.
- Check the assumptions and target of any risk bound: conditional fraction, ratio of expectations, mean source loss and observed batch error are not interchangeable. CRC requires an appropriate monotone bounded loss and exchangeability; empirical screening alone is not a statistical guarantee.

## Verify the implementation and results

- Use small counterexamples for geometry and labels: a chain with an intermediate control node; disconnected crossing roads; a detour versus a false direct shortcut; boundaries; empty predictions and empty denominators.
- Validate graph metrics on identical and deliberately altered graphs before evaluating models, then repeat identity checks on the actual representation. Declare tolerances and timeouts before each protocol. A toy-graph pass does not establish large-graph applicability; partial defined results do not become a complete benchmark mean. Keep local diagnostic names distinct from official APLS/TOPO implementations.
- For a monotone repair-loss prototype, keep the node universe, control pairs, matching and weights fixed and only add nested candidate edges. State which errors the loss misses, including baseline errors, missed roads and disconnected reference pairs. Monotonicity alone is not a risk guarantee or a novelty claim.
- Save model/data/config hashes, raw counts, source IDs and probability/path caches when feasible. Replay reported metrics from saved predictions without refitting. Include denominators: a better fraction can result from deleting useful predictions.
- Use meaningful tests for new scientific behavior, then run the relevant evaluation. Do not repeat unchanged suites or inference without a concrete reason.
- Handle empty or unsupported quantities explicitly. Do not turn missing denominators into favorable numbers.
- Test graph-corridor labels on actual GT routes and inspect tolerance sensitivity. A geometry or endpoint tolerance failure is not automatically an illegal turn, bridge, or annotation error. Keep primary definitions fixed and identify post-hoc sensitivity analyses separately.

## Decide and deliver

Proceed to repair only when the predeclared evidence supports it; otherwise diagnose the failed prerequisite. Retain negative results and all planned conditions. Distinguish code capability, successful execution, empirical improvement and publication novelty.

Report measured results with scope limits, update the paper's actual claims, and save a concise handoff with completed work, active jobs, next gated action and unresolved dependencies. Keep data, weights and large caches outside ordinary Git commits unless the user chose a suitable artifact-sharing route. Publish code/results only under existing user authorization.
