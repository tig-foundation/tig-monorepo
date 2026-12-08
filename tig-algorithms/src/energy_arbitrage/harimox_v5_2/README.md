# TIG Code Submission

## Submission Details

* **Challenge Name:** energy_arbitrage
* **Algorithm Name:** harimox_v5_2
* **Copyright:** 2026 tilk. Talos code copyright 2026 zhenglcc. Upstream copyrights retained, including tilk, NVX, Kernelsmith and Iain Jackson.
* **Identity of Submitter:** tilk
* **Identity of Creator of Algorithmic Method:** null
* **Unique Algorithm Identifier (UAI):** null

## Target Tracks & Recommended Hyperparameters

| Track | Fuel | Hyperparameters |
|---|---|---|
| s=baseline | 5T | `null` |
| s=congested | 5T | `null` |
| s=multiday | 5T | `null` |
| s=dense | 5T | `null` |
| s=capstone | 5T | `null` |

For Dense, `null` selects grid 25. To use grid 13, send
`{"a060_search":{"t4":{"r73_grid":13}}}`. Talos search options for Multiday,
Dense and Capstone go under `a060_search` in `t3`, `t4` and `t5`, respectively.
A legacy `target_quality` supplied alone uses the default Capstone profile.

## Measured results

The solver build used for timing and its predecessor produced identical
verified scores and decoded dispatches on 80 matched inputs per track with
the official runtime and verifier. Both used grid 25 on Dense, which is the
default in this release.

| Combined solver and verifier CPU ratio to the preceding build | Baseline | Congested | Multiday | Dense | Capstone |
|---|---:|---:|---:|---:|---:|
| Measured ratio | 0.803 | 0.997 | 1.000 | 1.001 | 1.000 |

## Code attribution

- The baseline and congested route uses harimox_v4 by tilk and its linepulse-derived dispatch by Iain Jackson.
- Energy Talos v2 by zhenglcc supplies the multiday, dense and capstone routes. Its `energy_talos_v1` (c008_a060) provides the starting code. Its track dispatcher and solver portfolio descend from tilk's `harimox` (c008_a057). [harimox](https://github.com/tig-foundation/tig-monorepo/tree/371432bbd66402d14ab742e4aea2480d40d05011/tig-algorithms/src/energy_arbitrage/harimox)
- Through harimox, the T1/T3/T5 engine code comes from NVX's `voltpath` (c008_a055), and the T2/T4 engines from Kernelsmith's `wasserwert` (c008_a054). [voltpath](https://github.com/tig-foundation/tig-monorepo/tree/energy_arbitrage/voltpath/tig-algorithms/src/energy_arbitrage/voltpath) | [wasserwert](https://github.com/tig-foundation/tig-monorepo/tree/energy_arbitrage/wasserwert/tig-algorithms/src/energy_arbitrage/wasserwert)
- The shared planner used by the default T2-T4 settings adapts Iain Jackson's `linepulse` (c008_a058), including its congestion-priced value tables and line-constrained linear dispatch. T1 separately implements its fleet marginal-value idea. Linepulse credits NVX's `gridflow` and `peakshift` as related approaches. Copyright 2026 Iain Jackson is retained for the linepulse-derived code. [linepulse](https://github.com/tig-foundation/tig-monorepo/tree/187b069783c4973edc7f4720291f4e0bc0b27613/tig-algorithms/src/energy_arbitrage/linepulse)

## Method references and acknowledgments

- The marginal-value update for stored energy draws on Zheng, Jaworski and Xu. The implementation integrates charge and discharge values over state-of-charge intervals. [Arbitraging Variable Efficiency Energy Storage using Analytical Stochastic Dynamic Programming](https://arxiv.org/abs/2108.06000)
- The optional scenario-consensus policy draws on Rockafellar and Wets. It compares a common first action across price scenarios and allows later actions to differ. This option is off by default. [Scenarios and Policy Aggregation in Optimization Under Uncertainty](https://doi.org/10.1287/moor.16.1.119)

Upstream references include Bertsekas's *Dynamic Programming and Optimal Control* for backward value recursion (linepulse and voltpath), and Bertsimas and Tsitsiklis's *Introduction to Linear Optimization* for dispatch and shadow prices (voltpath). Voltpath also credits the TIG baseline and cites Sioshansi et al. (2009) and Bradbury et al. (2014) for the market context of storage arbitrage. [voltpath](https://github.com/tig-foundation/tig-monorepo/tree/energy_arbitrage/voltpath/tig-algorithms/src/energy_arbitrage/voltpath) | [linepulse](https://github.com/tig-foundation/tig-monorepo/tree/187b069783c4973edc7f4720291f4e0bc0b27613/tig-algorithms/src/energy_arbitrage/linepulse)

The fitted inventory-value and dispatch adjustments use public C008 benchmark proof schedules, including submissions labelled a052 and a057. We thank the benchmarkers who published these schedules. CryptoEconLab's C008 report provided challenge context. [Example public proof](https://mainnet-api.tig.foundation/get-benchmark-data?benchmark_id=0c8f04ecb58008eca9504fe5450a68ae) | [TIG Challenge Owner Report - c008 - Q3 2026](https://zenodo.org/records/24366224)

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
