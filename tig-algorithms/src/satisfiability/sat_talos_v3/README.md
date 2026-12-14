# sat_talos_v3 — TIG Satisfiability

## Submission Details

* **Challenge Name:** satisfiability
* **Algorithm Name:** sat_talos_v3
* **Copyright:** 2026 zhenglcc. Upstream copyrights retained, including tilk, NVX, ChervovNikita, Fred and testing
* **Identity of Submitter:** zhenglcc
* **Identity of Creator of Algorithmic Method:** zhenglcc
* **Unique Algorithm Identifier (UAI):** null

## Running the solver

Use `{}` on all five tracks. The solver selects a search strategy from the number of variables and clauses. An explicit budget can change the search path even if it has the same numerical value as the default. This matters especially on T1.

In the TIG developer environment, use the following commands after registering the module.

```bash
build_algorithm sat_talos_v3
help_algorithm sat_talos_v3
test_algorithm sat_talos_v3 'n_vars=5000,ratio=4267' '{}' --nonces 1 --fuel 5000000000000
```

The runtime enforces the outer Fuel limit across all phases. Internal budget parameters guide the allocation of search effort. A walk can stop early without finding a satisfying assignment. This gives no proof of unsatisfiability.

## Track selection

| Track | TIG track ID | Default strategy |
|---|---|---|
| T1 | `n_vars=5000,ratio=4267` | Start with a cached search. Try complementary searches and repair an assignment with one or two unsatisfied clauses when budget permits. |
| T2 | `n_vars=7500,ratio=4267` | Save a checkpoint for weighted restarts. A stalled walk may switch to a clause-vote initialization. |
| T3 | `n_vars=10000,ratio=4267` | Share a flip limit between the main search and a majority-seeded search. The main search can resume with unused flips. |
| T4 | `n_vars=100000,ratio=4150` | Use reinforced survey propagation with sparse refreshes, followed by local search. |
| T5 | `n_vars=100000,ratio=4200` | Extend propagation while the number of conflicts falls quickly, then use local search. |

On T1–T3, a stalled search may evaluate two flips together. It counts each affected clause once when scoring the net change, including both repairs and new conflicts. The second flip can protect several clauses that depend on the first variable. Both flips count toward the search budget.

On T4 and T5, the packed x86-64 path stores messages in 16 bits and performs arithmetic in `f32`. Other architectures use a scalar path. Rounding can affect the starting assignment and the number of retries.

## Hyperparameters

With `{}`, T1 uses a primary budget of 160 billion, T2 uses 250 billion and T3 uses 155 billion for the main search and 100 billion for the rescue. T4 and T5 derive their settings from the instance and ignore overrides.

| Parameter | Track | Meaning |
|---|---|---|
| `max_fuel_high` | T1–T3 | Nonnegative primary search budget. On T2 the value 250000000000 alone also enables the default long schedule. Other values change the schedule. The alternative search has its own fixed limit. |
| `rescue_max_fuel_high` | T3 | Nonnegative numeric budget for the conditional rescue. With this key alone, the primary budget is 180000000000. With only `max_fuel_high`, both phases use that value. If a nonempty object omits both keys, the internal primary/rescue budgets are 180000000000/125000000000. |
| `check_interval` | T1 compatibility, T3 | Positive integer. Number of flips between progress checks. The default depends on density. |
| `stagnation_limit` | T1 compatibility | Unsigned integer. Number of checks without progress before perturbation. Default 3. |
| `max_reinits` | T1 compatibility | Unsigned integer. Maximum reinitializations. Default 15, use 0 to disable. |
| `sel_variant` | T1 compatibility | Unsigned integer. Selector variant. Default 2. |
| `probe_max_flips` | T1 compatibility | Optional unsigned integer that overrides the fallback's estimated flip budget. |
| `t4_fuel_b` | T1 complementary search | Unsigned integer. Budget for the first complementary search on T1. Default 50000000000. |

Passing only a valid `max_fuel_high` on T1 skips the default conflict repair and survey fallback. Adding another key selects compatibility processing. Passing only `t4_fuel_b` uses the complementary search with a cached fallback.

To request a custom primary budget on T2, pass `{"max_fuel_high":260000000000}`. To change the check interval on T3 while keeping both default budgets, pass `{"max_fuel_high":155000000000,"rescue_max_fuel_high":100000000000,"check_interval":100}`.

## References and Acknowledgments

### Code lineage

This version extends sat_talos_v2 (c001_a146) by zhenglcc. It retains the five-track portfolio and adapts the scheduling, local-search and message-passing code.

Talos (c001_a142), copyright 2026 zhenglcc, provides the portfolio and per-track solvers used as the starting point for this version. The longer T2 checkpoint schedule also draws on its [public implementation](https://github.com/tig-foundation/tig-monorepo/blob/9bc915e61e77c51f98807b751a2c2435e996cdbb/tig-algorithms/src/satisfiability/talos/track2.rs).

`tekinon` / c001_a135, copyright 2026 tilk. The large-instance solvers use its reinforced survey propagation and probSAT code.
https://github.com/tig-foundation/tig-monorepo/tree/satisfiability/tekinon/tig-algorithms/src/satisfiability/tekinon

The T2 alternative search adapts majority initialization, short-clause preprocessing, unsatisfied-clause tracking and probSAT search from tekinon_v2 (c001_a140), copyright 2026 tilk. Its shorter SP stall window also informed the T5 handoff. [tekinon_v2 source](https://github.com/tig-foundation/tig-monorepo/blob/f2868750acecfa2bcf01161ff7d586640d3dbd6e/tig-algorithms/src/satisfiability/tekinon_v2/mod.rs)

Survey propagation and unit-propagation decimation for the T1 fallback are adapted from [tekinon_v4](https://github.com/tig-foundation/tig-monorepo/tree/67e89aa8c940a93a91098efb2f0f9d209144a0d5/tig-algorithms/src/satisfiability/tekinon_v4), copyright 2026 tilk.

### Academic Papers

1. H. Fu, W. Zhang, G. Wu, Y. Xu and J. Liu, *[Improving stochastic local search for uniform k-SAT by generating appropriate initial assignment](https://doi.org/10.1111/coin.12438)*, Computational Intelligence 37(4), 1706–1744 (2021).
2. Adrian Balint and Uwe Schöning, *[Choosing Probability Distributions for Stochastic Local Search and the Role of Make versus Break](https://link.springer.com/chapter/10.1007/978-3-642-31612-8_3)*, SAT 2012, LNCS 7317, 16–29.
3. Alfredo Braunstein, Marc Mézard and Riccardo Zecchina, *[Survey propagation: an algorithm for satisfiability](https://arxiv.org/abs/cs/0212002)*, Random Structures & Algorithms 27, 201–226 (2005).
4. Joel Chavas, Cyril Furtlehner, Marc Mézard and Riccardo Zecchina, *[Survey-propagation decimation through distributed local computations](https://arxiv.org/abs/cond-mat/0512002)*, Journal of Statistical Mechanics: Theory and Experiment (2005), P11016. DOI [10.1088/1742-5468/2005/11/P11016](https://doi.org/10.1088/1742-5468/2005/11/P11016).
5. OpenAI, *[Linear Variance of the Random 3-SAT Hitting Time](https://github.com/openai/math/blob/main/preprints/Linear-Variance-of-the-Random-3-SAT-Hitting-Time-October-5-2026/linear-variance-of-the-random-3-sat-hitting-time.pdf)*, October 5, 2026, Sections 2 and 3.2. The shared constraints in the proof motivated the two-flip heuristic. The paper does not propose this solver.

### Code References

- [flipwave / c001_a130](https://github.com/tig-foundation/tig-monorepo/tree/c7c44b1510faeffb84f11031d86d225bbe397945/tig-algorithms/src/satisfiability/flipwave), copyright 2026 NVX. Contributions include preprocessing, survey propagation and local-search code.
- `sat_tailwalk_v7` / c001_a128, zhenglcc. Composite solver structure.

| Public source | Author / upstream attribution | Reused contribution |
|---|---|---|
| [sat_tailwalk_v6 / c001_a114](https://github.com/tig-foundation/tig-monorepo/tree/6a4da2d7da002bea33e8f3b8ec3fe794761e1d41/tig-algorithms/src/satisfiability/sat_tailwalk_v6) | zhenglcc | Dispatcher and preprocessing. |
| [sat_exact / c001_a125](https://github.com/tig-foundation/tig-monorepo/tree/b3c056ad909a65243314cbae24347cc4d0e9bdd6/tig-algorithms/src/satisfiability/sat_exact) | ChervovNikita | Cached SAT helpers and kernels. |
| [sat_hybrid_v3 / c001_a115](https://github.com/tig-foundation/tig-monorepo/tree/84125f66ca7b8a96430a635983aa97a31e913acc/tig-algorithms/src/satisfiability/sat_hybrid_v3) | NVX | Compatibility SAT kernel. |
| [sat_imp_giveup2 / c001_a112](https://github.com/tig-foundation/tig-monorepo/tree/4a0404680950bb11f97a0f1c8e19c4747bd16e9a/tig-algorithms/src/satisfiability/sat_imp_giveup2) | ChervovNikita | Local-search code. |
| [sat_hybrid_v4 / c001_a118](https://github.com/tig-foundation/tig-monorepo/tree/d2f974477490a028c5e411ffc9c303315dbc16d2/tig-algorithms/src/satisfiability/sat_hybrid_v4) | NVX | Complementary SAT and SP kernels. |
| [sat_hybrid_sp128 / c001_a123](https://github.com/tig-foundation/tig-monorepo/tree/c681d549498d6ddb35dd66861d11da29ff4b9e67/tig-algorithms/src/satisfiability/sat_hybrid_sp128) | Fred, donor copyright NVX | Reinforced SP seeding and local search. |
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
