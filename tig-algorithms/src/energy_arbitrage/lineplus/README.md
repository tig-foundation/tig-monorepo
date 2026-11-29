# TIG Code Submission

## Submission Details

* **Challenge Name:** energy_arbitrage
* **Algorithm Name:** lineplus
* **Copyright:** 2026 Iain Jackson
* **Identity of Submitter:** Iain Jackson
* **Identity of Creator of Algorithmic Method:** null
* **Unique Algorithm Identifier (UAI):** null

This is harimox_v3 (tilk) with a mid-horizon re-plan added to the value-table engine and to the capstone engine, plus a few settings changes. About 88 lines are new logic (about 0.9% of the roughly 9,700 lines), most of them calls to functions that already exist in harimox_v3 at one extra time step; about 19 more lines change settings. `mod.rs`, `baseline_policy.rs`, `kernels.rs` and `wide.rs` are byte-identical to harimox_v3. Baseline gives bit-identical solutions to harimox_v3.

## Target Tracks & Recommended Hyperparameters

| Track | Recommended Fuel | Recommended HP | Engine |
|---|---|---|---|
| s=baseline | 5T | `null` | harimox_v3 value tables, unchanged (bit-identical results) |
| s=congested | 5T | `null` | harimox_v3 value tables + finer decision table, sharper congestion prices, mid-horizon repricing (2 rounds, 4 rollouts) |
| s=multiday | 5T | `null` | harimox_v3 value tables + finer decision table + mid-horizon repricing (1 round, 4 rollouts) |
| s=dense | 5T | `null` | harimox_v3 value tables + mid-horizon repricing (2 rounds, 1 rollout) |
| s=capstone | 5T | `{"target_quality": T}` | harimox_v2 capstone engine via harimox_v3, with the per-track hyperparameters benchmarkers send to harimox as defaults, and a mid-horizon pilot refresh |

Baseline, congested, multiday and dense take no hyperparameters; any keys sent there are ignored.

`target_quality` (capstone only): T = the lowest value of `qualifier_qualities_by_track["s=capstone"]` in
`/get-challenges` divided by 1e6 (3806936 on chain is 3.806936). Default 3.85, as in harimox_v3. Stop margin 1.0
below T. A missing key uses the default; 0 turns the target off and gives full effort on every nonce. A benchmarker
should send `{"target_quality": T}` with the current T and update T when the line moves by more than 0.1. A stale
value costs qualifiers both ways: above the line it gives up nonces that would qualify, below it spends full effort
on nonces that would qualify anyway. The other harimox_v2 capstone keys still apply on capstone. At block height
1,448,457 (round 144) the lowest qualifying capstone quality was 3835252, so T = 3.835252 at that block; check the
live value before benchmarking.

## Method

Everything is harimox_v3 (tilk) except:
- **Mid-horizon repricing, value-table engine (16 to 80 batteries; congested, multiday, dense).** harimox_v3 estimates the congestion prices that re-price the value tables once, from the initial state. Here, once, at t = h/2, they are re-estimated from the actual fleet state (perturbed congestion rollouts averaged), blended 0.5 new and 0.5 old into the remaining steps, and the tables are recompiled for the remaining steps only (`Planner::refresh`, `T_MIN`). Congested and dense repeat the rollouts a second time on the recompiled tables. One refresh at the half horizon was the best timing tried; earlier or repeated refreshes were measured to hurt. Uses only day-ahead prices, public model parameters and the current state.
- **Mid-horizon repricing, capstone engine.** At t = h/2 the pilot rollouts are re-run from the actual fleet state on the current per-battery DPs (`pilot_derate` takes a start step and start SOCs), the new congestion premiums are blended 0.5 into the remaining steps, and the per-battery DPs are rebuilt for the remaining steps only (`DP_T_MIN`). Skipped when the early-stop tiers are active. A measurement shows the capstone gain does not depend on the state (the same gain from a refresh at step 1), so it is best described as one more damped pilot update.
- **Capstone default hyperparameters** are the per-track values benchmarkers send to harimox (a settings choice, not code).
- **Settings of harimox_v3's own mechanisms:** decision-LP value-table stride 2 for 16 to 59 batteries; dual smoothing window 1 and four rollouts for 16 to 20 batteries.

Non-comment lines against harimox_v3 (three files changed: `value_tables.rs`, `track_t5.rs`, `hyperparameters.rs`): +107 / -20, of which about 88 are new logic and plumbing and about 19 are settings (hand classification).

## Results

`tig-runtime` and `tig-verifier` (c008), 5T fuel, nonces 2000 to 2999 (1,000 per track, no nonce used for any tuning decision), against harimox_v3 at defaults, zero invalid solutions. These are yield-neutral quality and CPU figures measured on one shared server (14 workers); CPU timing carries 1 to 5% session drift that the intervals do not include. Quality band = mean of the 35th to 65th percentile of per-nonce quality; L_t = elasticity x percent change of band quality minus change in ln(CPU per nonce), elasticities 2.1 / 3.0 / 1.3 / 1.8 / 2.7; 90% paired-bootstrap interval.

| | baseline | congested | multiday | dense | capstone |
|---|---|---|---|---|---|
| quality band vs harimox_v3 | 0.000% (identical on 1000/1000) | +0.465% | +0.446% | +0.768% | +0.312% |
| CPU per nonce vs harimox_v3 | 0.992x | 1.34x | 1.20x | 1.24x | 0.99x |
| L_t vs harimox_v3 (90% CI) | +0.008 [+0.005, +0.012] (CPU timing noise only) | +1.104 [+0.732, +1.450] | +0.396 [+0.322, +0.468] | +1.166 [+1.026, +1.306] | +0.858 [+0.699, +1.034] |
| L_t vs harimox, benchmarkers' hp | | | | | +0.424 [+0.344, +0.504] |

Band quality and CPU seconds per nonce, lineplus: baseline 243,046 / 0.042; congested 677,537 / 0.110; multiday 3,184,608 / 0.529; dense 2,508,243 / 0.586; capstone 3,739,114 / 1.462. harimox_v3 CPU seconds per nonce: 0.042 / 0.082 / 0.440 / 0.472 / 1.485.

## References and Acknowledgments

### Code References
- harimox_v3 (c008_a062), tilk, branch `energy_arbitrage/harimox_v3`, commit `47dc8ba`: the whole code base this folder starts from. Copyright remains with tilk.
- linepulse (c008_a058), Iain Jackson: base of the value-table engine (stochastic DP tables, congestion re-pricing, fleet correction, step and endgame LPs, simplex codes).
- harimox_v2 / harimox (c008_a059, c008_a057), tilk: capstone engine; it builds on voltpath (c008_a055), NVX, and wasserwert (c008_a054), Kernelsmith. The capstone default hyperparameters are the values benchmarkers send to harimox.
- gridflow and peakshift (c008_a052, c008_a053), NVX: the technique family linepulse credits.
- energy_v1 capstone baseline policy (tig-challenges energy_arbitrage/baselines/energy_v1/capstone.rs), TIG Foundation.
- Price and congestion model: tig-challenges energy_arbitrage/market.rs and network.rs.
- arb_omega_c2 (ubelai): uses the same decision-LP stride of 2 as the stride setting here. No code was copied.

## License

The files in this folder are under the following licenses:
* TIG Benchmarker Outbound License
* TIG Commercial License
* TIG Inbound Game License
* TIG Innovator Outbound Game License
* TIG Open Data License
* TIG THV Game License

Copies of the licenses can be obtained at:
https://github.com/tig-foundation/tig-monorepo/tree/main/docs/licenses
