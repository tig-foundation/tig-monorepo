# sat_talos_v2 — TIG Code Submission

## Submission Details

* **Challenge Name:** satisfiability
* **Algorithm Name:** sat_talos_v2
* **Copyright:** 2026 zhenglcc; upstream copyrights retained, including tilk, NVX, ChervovNikita, Fred and testing
* **Identity of Submitter:** zhenglcc
* **Identity of Creator of Algorithmic Method:** zhenglcc
* **Unique Algorithm Identifier (UAI):** null

## Supported Tracks and Hyperparameters

sat_talos_v2 extends Talos (c001_a142) for the five satisfiability tracks. Small instances use a portfolio of stochastic local searches. The two large-instance solvers combine reinforced survey propagation (SP) with local search. Pass `{}` on any track to use the settings below. Omitting hyperparameters has the same effect.

| Track | TIG track ID | Default HP | Search strategy |
|---|---|---|---|
| T1 | `n_vars=5000,ratio=4267` | `{"max_fuel_high":160000000000}` | After a weak main search and an unsuccessful first fallback, the portfolio can start a separately seeded R5 search. R5 stops early if progress stalls. |
| T2 | `n_vars=7500,ratio=4267` | `{"max_fuel_high":250000000000}` | Switch a stalled first attempt to a majority-initialized probSAT search. |
| T3 | `n_vars=10000,ratio=4267` | `{"max_fuel_high":155000000000,"rescue_max_fuel_high":100000000000}` | Compact the list of unsatisfied clauses and reduce redundant sampling. Set primary and rescue budgets independently. |
| T4 | `n_vars=100000,ratio=4150` | `{}` | Use sparse SP updates and sample messages to decide when a full refresh is needed. |
| T5 | `n_vars=100000,ratio=4200` | `{}` | Use adaptive refresh in the first SP attempt and hand off to local search earlier when progress stalls. |

The independent T1 R5 search tracks the lowest number of unsatisfied clauses seen across restarts. It records this minimum at one quarter of its flip budget. At halfway, it stops if the minimum has not improved since the first checkpoint and is at least three. At three quarters, it applies the same test against the halfway minimum with a threshold of two. These checkpoints use flip counts. The default primary budget is 160 billion fuel.

### Hyperparameter overrides

The budgets below estimate solver effort. The runtime sets the outer fuel limit separately. An explicit nonempty HP object goes directly to the selected solver. T4 and T5 derive their settings from the instance and ignore external HP.

| Parameter | Track | Meaning |
|---|---|---|
| `max_fuel_high` | T1–T3 | Nonnegative numeric primary search budget. On T2, the alternative search has its own fixed limit. |
| `rescue_max_fuel_high` | T3 | Nonnegative numeric budget for the conditional rescue. With this key alone, the primary budget is 180000000000. With only `max_fuel_high`, both phases use that value. If a nonempty object omits both keys, the internal primary/rescue budgets are 180000000000/125000000000. |
| `check_interval` | T1 compatibility, T3 | Positive integer. Number of flips between progress checks. The default depends on density. |
| `stagnation_limit` | T1 compatibility | Unsigned integer. Number of checks without progress before perturbation. Default 3. |
| `max_reinits` | T1 compatibility | Unsigned integer. Maximum reinitializations. Default 15, use 0 to disable. |
| `sel_variant` | T1 compatibility | Unsigned integer. Selector variant. Default 2. |
| `probe_max_flips` | T1 compatibility | Optional unsigned integer that overrides the fallback's estimated flip budget. |
| `t4_fuel_b` | T1 complementary search | Unsigned integer. Budget for the first complementary search on T1. Default 50000000000. |

On T1, `{}` or a single valid `max_fuel_high` selects the regular portfolio. Adding another key selects compatibility processing. Passing only `t4_fuel_b` uses the complementary search with a cached fallback.

### Examples

To try a larger primary budget on T2, pass `{"max_fuel_high":260000000000}`. To change the check interval on T3 while keeping both default budgets, pass `{"max_fuel_high":155000000000,"rescue_max_fuel_high":100000000000,"check_interval":100}`.

To view the built-in help from the TIG developer environment, run `help_algorithm sat_talos_v2`.

## Code attribution

Talos (c001_a142), copyright 2026 zhenglcc, provides the portfolio and per-track solvers used as the starting point for this version.

`tekinon` / c001_a135, copyright 2026 tilk: reinforced survey propagation
and probSAT code used by the large-instance solvers.
https://github.com/tig-foundation/tig-monorepo/tree/satisfiability/tekinon/tig-algorithms/src/satisfiability/tekinon

The T2 alternative search adapts majority initialization, short-clause preprocessing, unsatisfied-clause tracking and probSAT search from tekinon_v2 (c001_a140), copyright 2026 tilk. Its shorter SP stall window also informed the T5 handoff. [tekinon_v2 source](https://github.com/tig-foundation/tig-monorepo/blob/f2868750acecfa2bcf01161ff7d586640d3dbd6e/tig-algorithms/src/satisfiability/tekinon_v2/mod.rs)

## References and Acknowledgments

### Academic Papers

1. H. Fu, W. Zhang, G. Wu, Y. Xu and J. Liu, *[Improving stochastic local search for uniform k-SAT by generating appropriate initial assignment](https://doi.org/10.1111/coin.12438)*, Computational Intelligence 37(4), 1706–1744 (2021).
2. Adrian Balint and Uwe Schöning, *[Choosing Probability Distributions for Stochastic Local Search and the Role of Make versus Break](https://link.springer.com/chapter/10.1007/978-3-642-31612-8_3)*, SAT 2012, LNCS 7317, 16–29.
3. Alfredo Braunstein, Marc Mézard and Riccardo Zecchina, *[Survey propagation: an algorithm for satisfiability](https://arxiv.org/abs/cs/0212002)*, Random Structures & Algorithms 27, 201–226 (2005).
4. Joel Chavas, Cyril Furtlehner, Marc Mézard and Riccardo Zecchina, *[Survey-propagation decimation through distributed local computations](https://arxiv.org/abs/cond-mat/0512002)*, Journal of Statistical Mechanics: Theory and Experiment (2005), P11016; DOI: [10.1088/1742-5468/2005/11/P11016](https://doi.org/10.1088/1742-5468/2005/11/P11016).

### Code References

- [flipwave / c001_a130](https://github.com/tig-foundation/tig-monorepo/tree/c7c44b1510faeffb84f11031d86d225bbe397945/tig-algorithms/src/satisfiability/flipwave), copyright 2026 NVX: preprocessing, survey propagation and local-search code.
- `sat_tailwalk_v7` / c001_a128, zhenglcc: composite solver structure.

| Public source | Author / upstream attribution | Reused contribution |
|---|---|---|
| [sat_tailwalk_v6 / c001_a114](https://github.com/tig-foundation/tig-monorepo/tree/6a4da2d7da002bea33e8f3b8ec3fe794761e1d41/tig-algorithms/src/satisfiability/sat_tailwalk_v6) | zhenglcc | Dispatcher and preprocessing. |
| [sat_exact / c001_a125](https://github.com/tig-foundation/tig-monorepo/tree/b3c056ad909a65243314cbae24347cc4d0e9bdd6/tig-algorithms/src/satisfiability/sat_exact) | ChervovNikita | Cached SAT helpers and kernels. |
| [sat_hybrid_v3 / c001_a115](https://github.com/tig-foundation/tig-monorepo/tree/84125f66ca7b8a96430a635983aa97a31e913acc/tig-algorithms/src/satisfiability/sat_hybrid_v3) | NVX | Compatibility SAT kernel. |
| [sat_imp_giveup2 / c001_a112](https://github.com/tig-foundation/tig-monorepo/tree/4a0404680950bb11f97a0f1c8e19c4747bd16e9a/tig-algorithms/src/satisfiability/sat_imp_giveup2) | ChervovNikita | Local-search code. |
| [sat_hybrid_v4 / c001_a118](https://github.com/tig-foundation/tig-monorepo/tree/d2f974477490a028c5e411ffc9c303315dbc16d2/tig-algorithms/src/satisfiability/sat_hybrid_v4) | NVX | Complementary SAT and SP kernels. |
| [sat_hybrid_sp128 / c001_a123](https://github.com/tig-foundation/tig-monorepo/tree/c681d549498d6ddb35dd66861d11da29ff4b9e67/tig-algorithms/src/satisfiability/sat_hybrid_sp128) | Fred; donor copyright NVX | Reinforced SP seeding and local search. |
| [sat_imp_v5 / c001_a119](https://github.com/tig-foundation/tig-monorepo/tree/6fe5e28f5597936c9b3300920bc724519c4ac606/tig-algorithms/src/satisfiability/sat_imp_v5) | testing | Scoring and fused scans. |
| [sat_hybrid / c001_a109](https://github.com/tig-foundation/tig-monorepo/tree/c8fe46d5ad5574ae6eb17ed5d6c3e829da01eb27/tig-algorithms/src/satisfiability/sat_hybrid) | NVX | Hybrid SAT engine ancestry. |

* [sat_imp_v4](https://github.com/tig-foundation/tig-monorepo/tree/b8a95b0d9723ac2e12957830d22dd08293fd76bc/tig-algorithms/src/satisfiability/sat_imp_v4)
* [sat_vanguard_v9](https://github.com/tig-foundation/tig-monorepo/tree/6717cd2e740e664f22da06089fbc252b666ce4cb/tig-algorithms/src/satisfiability/sat_vanguard_v9)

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
