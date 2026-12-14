# Energy Talos v2.2 — TIG Code Submission

## Submission Details

* **Challenge Name:** energy_arbitrage
* **Algorithm Name:** energy_talos_v2_2
* **Copyright:** 2026 zhenglcc. Upstream copyrights retained, including tilk, NVX, Kernelsmith, Iain Jackson and James Martin.
* **Identity of Submitter:** zhenglcc
* **Identity of Creator of Algorithmic Method:** null
* **Unique Algorithm Identifier (UAI):** null

## Method

Energy Talos v2.2 schedules a fleet of batteries subject to transmission limits. Each track uses a planner that estimates the value of stored energy from public price information and the current grid state.

| Track | Scenario | Default policy |
|---|---|---|
| T1 | baseline | The planner in `planner1.rs` uses scenario value tables and network-constrained dispatch. |
| T2 | congested | The planner in `planner2.rs` adjusts its price scenarios for congestion and uncertainty in line prices. |
| T3 | multiday | Rolling forecasts reuse a 13-point storage grid. The solver checks whether the initial dispatch or one dual simplex pivot solves the current step. |
| T4 | dense | A shared value-table planner evaluates multiple price cases on a 13-point storage grid. |
| T5 | capstone | The solver reuses node premiums and skips storage transitions that cannot change the decision. |

In T3 the planner scans nodes in descending order of their effect on each transmission line. It stops when no remaining node can exhaust the available capacity. It reuses physical delivery limits across forecast steps and skips terms that contribute zero to the storage value update.

Before building the simplex tableau, the T3 solver checks variable bounds, reduced costs and line flows. If these checks establish optimality for the initial dispatch or the first dual simplex pivot, the solver accepts that dispatch. Otherwise it continues with the existing simplex method.

## Hyperparameters

Pass `{}` to use the recommended defaults for the current track.

| Track | Parameter | Default | Meaning |
|---|---|---|---|
| T1 | `variant` | `1` | Selects one of the three modes in `planner1.rs`. |
| T2 | `variant` | `2` | Selects one of the three modes in `planner2.rs`. |
| T3 | `shadow_value_scale` | `0.952552` | Scales the estimated value of congestion in the planner. |
| T3 | `r73_cadence` | `27` | Controls the refresh schedule for rolling forecasts. |
| T4 | `r73_grid` | `13` | Selects the storage grid. Use 13 or 25 points. |
| T5 | `search_pilot_rounds` | `2` | Sets the number of initial planning rounds. |
| T5 | `search_dispatch_segments` | `2` | Sets the number of segments for refined dispatch. |

For T1 and T2, set the top-level integer `variant` to 1, 2 or 3. For example, `{"variant":2}` selects mode 2. For T3 through T5, put overrides under `a060_search` using the lowercase track name. Omitted values keep their defaults. The following example selects a finer storage grid for T4.

```json
{"a060_search":{"t4":{"r73_grid":25}}}
```

On T1 and T2, including `a060_search` selects the earlier portfolio for compatibility. On T3 through T5, a nonempty object without `a060_search` uses legacy settings. Supply only the configuration for the track being run.

## References and Acknowledgments

### Code

This version extends [Energy Talos v2.1](https://github.com/tig-foundation/tig-monorepo/tree/energy_arbitrage/energy_talos_v2_1/tig-algorithms/src/energy_arbitrage/energy_talos_v2_1) (c008_a067, 2026 zhenglcc). It retains upstream copyright notices and incorporates two adapted public planners.

- T1 uses variant 1 in `planner1.rs`, based on [dispatch_moment](https://github.com/tig-foundation/tig-monorepo/tree/c4ecf91b8362098ebb5d056d4e5a2da41f8879fb/tig-algorithms/src/energy_arbitrage/dispatch_moment), copyright 2026 James Martin.
- T2 uses variant 2 in `planner2.rs`, based on [lineplus](https://github.com/tig-foundation/tig-monorepo/tree/bf9a6cf56162f060853acf942c503edd6a814d4a/tig-algorithms/src/energy_arbitrage/lineplus), copyright 2026 Iain Jackson.

These planners build on harimox_v3 (c008_a062, tilk), linepulse (c008_a058, Iain Jackson), and the gridflow and peakshift techniques credited to NVX. Their public references also acknowledge harimox_v2 and harimox (tilk), voltpath and titan_v11 (NVX), wasserwert (Kernelsmith), and TIG Foundation's public energy_arbitrage challenge and baseline policy.

### Components inherited from v2.1

- Our `energy_talos_v1` (c008_a060) provides the starting code. Its track dispatcher and solver portfolio descend from tilk’s `harimox` (c008_a057). [harimox](https://github.com/tig-foundation/tig-monorepo/tree/371432bbd66402d14ab742e4aea2480d40d05011/tig-algorithms/src/energy_arbitrage/harimox)
- Through harimox, the T1/T3/T5 engine code comes from NVX’s `voltpath` (c008_a055), and the T2/T4 engines from Kernelsmith’s `wasserwert` (c008_a054). [voltpath](https://github.com/tig-foundation/tig-monorepo/tree/energy_arbitrage/voltpath/tig-algorithms/src/energy_arbitrage/voltpath) · [wasserwert](https://github.com/tig-foundation/tig-monorepo/tree/energy_arbitrage/wasserwert/tig-algorithms/src/energy_arbitrage/wasserwert)
- In v2.1, T2 through T4 used a shared planner by default. In v2.2, T3 and T4 still use it by default. This planner adapts Iain Jackson’s `linepulse` (c008_a058), including its congestion-priced value tables and line-constrained linear dispatch. The earlier T1 engine implements the fleet marginal-value idea separately. Linepulse credits NVX’s `gridflow` and `peakshift` as related approaches. Copyright 2026 Iain Jackson is retained for the linepulse-derived code. [linepulse](https://github.com/tig-foundation/tig-monorepo/tree/187b069783c4973edc7f4720291f4e0bc0b27613/tig-algorithms/src/energy_arbitrage/linepulse)

### Research behind the implementation

**T3 optimality checks.** OpenAI (2026). [Strongly polynomial linear programming](https://github.com/openai/math/blob/main/preprints/Strongly-polynomial-linear-programming-November-24-2026/paper.pdf). OpenAI Math Release preprint, [24 November 2026 edition](https://github.com/openai/math/blob/main/preprints/Strongly-polynomial-linear-programming-November-24-2026/README.md). The paper’s use of optimality certificates inspired `t3_certify_opening` in `mod.rs`. Our check uses floating-point tolerances for a single dispatch step. It does not implement the full algorithm in the paper or establish a strongly polynomial running time.

**Marginal value of stored energy.** Ningkun Zheng, Joshua Jaworski and Bolun Xu (2022). [Arbitraging Variable Efficiency Energy Storage Using Analytical Stochastic Dynamic Programming](https://doi.org/10.1109/TPWRS.2022.3154353). *IEEE Transactions on Power Systems*, 37(6), 4785–4795. [Open manuscript](https://arxiv.org/abs/2108.06000). We integrate the marginal gains from charging and discharging over intervals of battery state of charge.

**Optional scenario consensus.** R. Tyrrell Rockafellar and Roger J.-B. Wets (1991). [Scenarios and Policy Aggregation in Optimization Under Uncertainty](https://doi.org/10.1287/moor.16.1.119). *Mathematics of Operations Research*, 16(1), 119–147. This policy evaluates a shared first action across price scenarios and lets subsequent actions vary by scenario. It is disabled by default.

### Literature cited by upstream solvers

Both `linepulse` and `voltpath` cite Dimitri P. Bertsekas, *Dynamic Programming and Optimal Control* (Athena Scientific, first published in 1995), for backward value recursion. For linear dispatch and shadow prices, `voltpath` also cites Dimitris Bertsimas and John N. Tsitsiklis, *Introduction to Linear Optimization* (Athena Scientific, 1997, ISBN 9781886529199).

In discussing the economics of electricity storage, [voltpath](https://github.com/tig-foundation/tig-monorepo/tree/energy_arbitrage/voltpath/tig-algorithms/src/energy_arbitrage/voltpath) credits the TIG baseline and cites two studies of price arbitrage.

- Ramteen Sioshansi, Paul Denholm, Thomas Jenkin and Jurgen Weiss (2009). [Estimating the value of electricity storage in PJM: Arbitrage and some welfare effects](https://doi.org/10.1016/j.eneco.2008.10.005). *Energy Economics*, 31(2), 269–277.
- Kyle Bradbury, Lincoln Pratson and Dalia Patiño-Echeverri (2014). [Economic viability of energy storage systems based on price arbitrage potential in real-time U.S. electricity markets](https://doi.org/10.1016/j.apenergy.2013.10.010). *Applied Energy*, 114, 512–519.

### Benchmark data and acknowledgments

We fitted the inventory-value and dispatch adjustments using schedules from public C008 benchmark proofs, including submissions labelled a052 and a057. We thank the benchmarkers who shared these schedules. [Example public proof](https://mainnet-api.tig.foundation/get-benchmark-data?benchmark_id=0c8f04ecb58008eca9504fe5450a68ae).

CryptoEconLab (2026). [TIG Challenge Owner Report – c008 – Q3 2026](https://zenodo.org/records/24366224). Zenodo, 19 November 2026. The report provided background on the challenge. Talos and Codex assisted with development and integration.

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
