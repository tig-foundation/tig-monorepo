# TIG Code Submission

## Submission Details

* **Challenge Name:** energy_arbitrage
* **Algorithm Name:** alpha_voltcrest_v1
* **Copyright:** 2026 Alpha_wp
* **Identity of Submitter:** Alpha_wp
* **Identity of Creator of Algorithmic Method:** null
* **Unique Algorithm Identifier (UAI):** null

This is harimox_v4 (tilk) made faster and with a mid-horizon re-plan. The shared value-table engine of
harimox_v4 (`value_tables.rs`) is split into one solver file per track (`track_t1.rs` to `track_t4.rs`),
each tuned for its own fleet size; the capstone engine (`track_t5.rs`) gets a mid-horizon re-plan and
faster step LPs.

## Target Tracks & Recommended Hyperparameters

| Track | Recommended Fuel | Recommended HP |
|---|---|---|
| s=baseline | 5T | `null` |
| s=congested | 5T | `null` |
| s=multiday | 5T | `null` |
| s=dense | 5T | `null` |
| s=capstone | 5T | `null` (optional `{"target_quality": T}`) |

Routing is on the fleet size (10, 20, 40, 60, 100 batteries). On capstone, `target_quality` defaults to
0 (off: every instance runs the full schedule); T is read as in harimox_v2/v4 (a value above 1000 is divided
by 1e6). The other keys documented by `help()` are tuning options; the defaults are the shipped operating point.

## Method

Based on harimox_v4 (tilk): one solver per track, faster value tables and step LPs, and a mid-horizon
re-plan. Uses only causal information; no access to the instance seed or to any private field.

## Results

Official runtime, 5T fuel, default hyperparameters, zero invalid solutions on every track. Quality: 100
matched inputs per track (10 seeds x 10 nonces), compared input by input with harimox_v4 at defaults.
Time: wall clock of a 32-nonce batch at concurrency 32, both algorithms on the same machine (AMD Ryzen 9
9950X) in the same session.

| | baseline | congested | multiday | dense | capstone |
|---|---|---|---|---|---|
| quality vs harimox_v4 (sum over inputs) | +0.05% | +0.47% | +0.49% | +0.88% | +0.29% |
| inputs higher / lower than harimox_v4 | 54 / 46 | 67 / 33 | 77 / 23 | 86 / 12 | 83 / 17 |
| batch wall clock, ms (harimox_v4 -> alpha_voltcrest_v1) | 257 -> 196 | 330 -> 270 | 1059 -> 765 | 1093 -> 772 | 2960 -> 1863 |
| time vs harimox_v4 | -24% | -18% | -28% | -29% | -37% |

Against lineplus (Iain Jackson) on the same inputs, quality is within ±0.15% on every track (identical on
dense), and every track runs faster on the same machine (batch wall clock, ms, lineplus -> alpha_voltcrest_v1:
baseline 259 -> 196, congested 393 -> 270, multiday 1257 -> 765, dense 1322 -> 772, capstone 2922 -> 1863).

## References and Acknowledgments

### Code References
- harimox_v4 (tilk): the whole code base this folder starts from. `kernels.rs`, `wide.rs` and
  `baseline_policy.rs` are unchanged. Copyright remains with tilk.
- linepulse (c008_a058), Iain Jackson: stochastic value-table and dispatch engine credited by harimox_v4
  (congestion repricing, step dispatch, endgame planning). Copyright remains with Iain Jackson.
- lineplus, Iain Jackson: first published mid-horizon congestion repricing and capstone pilot refresh.
- harimox_v2 / harimox (c008_a059, c008_a057), tilk: capstone engine; it builds on voltpath (c008_a055),
  NVX, and wasserwert (c008_a054), Kernelsmith.
- gridflow and peakshift (c008_a052, c008_a053), NVX: techniques credited by linepulse for storage value
  and dispatch under line limits.
- TIG Foundation: energy_v1 capstone baseline policy, price model (`market.rs`) and network model
  (`network.rs`) in tig-challenges/src/energy_arbitrage.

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
