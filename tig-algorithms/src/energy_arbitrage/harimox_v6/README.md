# TIG Code Submission

## Submission Details

* **Challenge Name:** energy_arbitrage
* **Algorithm Name:** harimox_v6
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

## Code attribution

- The baseline and congested route uses harimox_v4 by tilk and its linepulse-derived dispatch by Iain Jackson.
- Energy Talos v2 by zhenglcc supplies the multiday, dense and capstone routes. Its `energy_talos_v1` (c008_a060) provides the starting code. Its track dispatcher and solver portfolio descend from tilk's `harimox` (c008_a057). [harimox](https://github.com/tig-foundation/tig-monorepo/tree/371432bbd66402d14ab742e4aea2480d40d05011/tig-algorithms/src/energy_arbitrage/harimox)
- Through harimox, the T1/T3/T5 engine code comes from NVX's `voltpath` (c008_a055), and the T2/T4 engines from Kernelsmith's `wasserwert` (c008_a054). [voltpath](https://github.com/tig-foundation/tig-monorepo/tree/energy_arbitrage/voltpath/tig-algorithms/src/energy_arbitrage/voltpath) | [wasserwert](https://github.com/tig-foundation/tig-monorepo/tree/energy_arbitrage/wasserwert/tig-algorithms/src/energy_arbitrage/wasserwert)
- The default T2-T4 settings adapt Iain Jackson's linepulse (c008_a058). The T1 route also draws on its fleet marginal-value approach. Linepulse credits NVX's gridflow and peakshift. Copyright 2026 Iain Jackson is retained. [linepulse](https://github.com/tig-foundation/tig-monorepo/tree/187b069783c4973edc7f4720291f4e0bc0b27613/tig-algorithms/src/energy_arbitrage/linepulse)

## References and acknowledgments

- Zheng, Jaworski and Xu, [Arbitraging Variable Efficiency Energy Storage using Analytical Stochastic Dynamic Programming](https://arxiv.org/abs/2108.06000).
- Rockafellar and Wets, [Scenarios and Policy Aggregation in Optimization Under Uncertainty](https://doi.org/10.1287/moor.16.1.119).
- Bertsekas, *Dynamic Programming and Optimal Control*, and Bertsimas and Tsitsiklis, *Introduction to Linear Optimization*, from the linepulse and voltpath references.
- Public C008 benchmark proof schedules from a052 and a057, and CryptoEconLab's [C008 challenge report](https://zenodo.org/records/24366224).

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
