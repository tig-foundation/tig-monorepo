# TIG Code Submission

## Submission Details

* **Challenge Name:** energy_arbitrage
* **Algorithm Name:** harimox_v7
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

Baseline can refresh its congestion forecast after observing inventory.
Congested uses four forecast rounds. Dense uses a 13-point grid with a
20-step rolling forecast. Its closing dispatch includes the expected
congestion premium. With three periods left it chooses one current action
and plans a response to each of two possible market moves.
Multiday uses a 25-point grid and estimates
the sensitivity of battery bids to price changes. Capstone evaluates
late offers against possible prices in the next period.
For the fixed 25-level Dense planner, send
`{"a060_search":{"t4":{"r73_grid":25}}}`.

## Code attribution

- The Baseline refresh draws on the mid-horizon repricing in Iain Jackson's [Lineplus](https://github.com/tig-foundation/tig-monorepo/tree/bf9a6cf56162f060853acf942c503edd6a814d4a/tig-algorithms/src/energy_arbitrage/lineplus) and the Baseline policy in tilk's harimox_v3. Dense adapts the 13-level single-path rolling forecast in zhenglcc's [Energy Talos v2.1](https://github.com/tig-foundation/tig-monorepo/tree/f7fd125f149fd86ac00e24943f5753f3b887711c/tig-algorithms/src/energy_arbitrage/energy_talos_v2_1).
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
