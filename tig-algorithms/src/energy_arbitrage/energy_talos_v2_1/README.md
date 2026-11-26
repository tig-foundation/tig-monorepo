# Energy Talos v2.1 — TIG Code Submission

## Submission Details

* **Challenge Name:** energy_arbitrage
* **Algorithm Name:** energy_talos_v2_1
* **Copyright:** 2026 zhenglcc. Upstream copyrights retained, including tilk, NVX, Kernelsmith and Iain Jackson.
* **Identity of Submitter:** zhenglcc
* **Identity of Creator of Algorithmic Method:** null
* **Unique Algorithm Identifier (UAI):** null

## Hyperparameters

Pass `{}` on any C008 track to use its built-in settings. To tune one track, put its overrides under `a060_search` using the lowercase key `t1`, `t2`, `t3`, `t4` or `t5`. Omitted settings keep their defaults. A nonempty top-level object without `a060_search` selects the legacy solver settings for that track.

| Track | Parameter | Default | What it controls |
|---|---|---|---|
| T1 | `rough_window` | `2` | Look ahead 2, 3 or 4 time steps when comparing candidate actions. Set to 0 to disable this check. |
| T1 | `rough_strength` | `0.9` | Weight on the lookahead profit when scoring a change in dispatch, from 0 to 1. The remaining weight goes to immediate profit. |
| T2, T3, T4 | `r69_node` | T2 `0`, T3/T4 `1` | 0 plans each battery separately. 1 groups compatible batteries at the same node. 2 also requires similar capacities. |
| T3 | `shadow_value_scale` | `0.952552` | Multiplier on the estimated congestion price used to value stored energy. Range 0.55–1.35. |
| T4 | `r73_grid` | `13` | Use 13 or 25 state-of-charge points in the storage planner. A finer grid represents more inventory levels. |
| T5 | `search_pilot_rounds` | `2` | Number of preliminary grid-clearing rounds, from 1 to 3. |
| T5 | `search_dispatch_segments` | `2` | Number of linear segments used to value battery actions in refined dispatch, from 1 to 8. |

This example looks ahead three steps on T1 and uses one preliminary clearing round on T5. T2 through T4 use their defaults.

```json
{
  "a060_search": {
    "t1": {"rough_window": 3},
    "t5": {"search_pilot_rounds": 1}
  }
}
```

## Code attribution

- Our `energy_talos_v1` (c008_a060) provides the starting code. Its track dispatcher and solver portfolio descend from tilk’s `harimox` (c008_a057). [harimox](https://github.com/tig-foundation/tig-monorepo/tree/371432bbd66402d14ab742e4aea2480d40d05011/tig-algorithms/src/energy_arbitrage/harimox)
- Through harimox, the T1/T3/T5 engine code comes from NVX’s `voltpath` (c008_a055), and the T2/T4 engines from Kernelsmith’s `wasserwert` (c008_a054). [voltpath](https://github.com/tig-foundation/tig-monorepo/tree/energy_arbitrage/voltpath/tig-algorithms/src/energy_arbitrage/voltpath) · [wasserwert](https://github.com/tig-foundation/tig-monorepo/tree/energy_arbitrage/wasserwert/tig-algorithms/src/energy_arbitrage/wasserwert)
- The shared planner used by the default T2–T4 settings adapts Iain Jackson’s `linepulse` (c008_a058), including its congestion-priced value tables and line-constrained linear dispatch. T1 separately implements its fleet marginal-value idea. Linepulse credits NVX’s `gridflow` and `peakshift` as related approaches. Copyright 2026 Iain Jackson is retained for the linepulse-derived code. [linepulse](https://github.com/tig-foundation/tig-monorepo/tree/187b069783c4973edc7f4720291f4e0bc0b27613/tig-algorithms/src/energy_arbitrage/linepulse)

## Method references and acknowledgments

- The marginal-value update for stored energy draws on Zheng, Jaworski and Xu. The implementation integrates charge and discharge values over state-of-charge intervals. [Arbitraging Variable Efficiency Energy Storage using Analytical Stochastic Dynamic Programming](https://arxiv.org/abs/2108.06000)
- The optional scenario-consensus policy draws on Rockafellar and Wets. It compares a common first action across price scenarios and allows later actions to differ. This option is off by default. [Scenarios and Policy Aggregation in Optimization Under Uncertainty](https://doi.org/10.1287/moor.16.1.119)

Upstream references include Bertsekas’s *Dynamic Programming and Optimal Control* for backward value recursion (linepulse and voltpath), and Bertsimas and Tsitsiklis’s *Introduction to Linear Optimization* for dispatch and shadow prices (voltpath). Voltpath also credits the TIG baseline and cites Sioshansi et al. (2009) and Bradbury et al. (2014) for the market context of storage arbitrage. [voltpath](https://github.com/tig-foundation/tig-monorepo/tree/energy_arbitrage/voltpath/tig-algorithms/src/energy_arbitrage/voltpath) · [linepulse](https://github.com/tig-foundation/tig-monorepo/tree/187b069783c4973edc7f4720291f4e0bc0b27613/tig-algorithms/src/energy_arbitrage/linepulse)

The fitted inventory-value and dispatch adjustments use public C008 benchmark proof schedules, including submissions labelled a052 and a057. We thank the benchmarkers who published these schedules. CryptoEconLab’s C008 report provided challenge context. Talos and Codex assisted development and integration. [Example public proof](https://mainnet-api.tig.foundation/get-benchmark-data?benchmark_id=0c8f04ecb58008eca9504fe5450a68ae) · [TIG Challenge Owner Report – c008 – Q3 2026](https://zenodo.org/records/24366224)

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
