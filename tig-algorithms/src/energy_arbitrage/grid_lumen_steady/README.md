# TIG Code Submission

## Submission Details

* **Challenge Name:** energy_arbitrage
* **Algorithm Name:** grid_lumen_steady
* **Copyright:** 2026 lumen
* **Identity of Submitter:** lumen
* **Identity of Creator of Algorithmic Method:** null
* **Unique Algorithm Identifier (UAI):** null

## References and Acknowledgments

### 1. Academic Papers
- P. Masse, *"Les reserves et la regulation de l'avenir dans la vie economique"*, Hermann, 1946 (water values).
- D. P. Bertsekas, *"Dynamic Programming and Optimal Control"*, Athena Scientific (stochastic dynamic programming).
- D. Bertsimas, J. N. Tsitsiklis, *"Introduction to Linear Optimization"*, Athena Scientific, 1997 (bounded and dual simplex, constraint generation).
- J. J. Forrest, D. Goldfarb, *"Steepest-edge simplex algorithms for linear programming"*, Mathematical Programming 57, 1992 (dual steepest edge).
- J. H. Ward, *"Hierarchical grouping to optimize an objective function"*, Journal of the American Statistical Association 58, 1963 (bank clustering).
- P. J. Acklam, *"An algorithm for computing the inverse normal cumulative distribution function"* (normal quantiles).

## Additional Notes

This version is a rewrite of the hot loops; the method is the same as in the previous version.

* Value tables, rollouts and the step LP are written over a four-lane vector type with padded arrays: AVX2 when the CPU
  has it, plain code with the same results otherwise. The step LP updates its duals and reduced costs after each pivot
  instead of recomputing them, and its rollout form has one segment per battery and direction.
* Tables are stored step by step instead of battery by battery, so a rollout step reads one block of memory.
* Rollouts draw prices only at nodes with a battery, from a table of normal quantiles.
* Two jump bins in the price model instead of nine, two premium bins instead of four on the small fleets.
* Schedules re-tuned for the new costs: 4 rollout rounds on multiday and capstone, 10 refreshes on multiday, 8 on
  congested; on dense the refreshes are bunched toward the end of the run.

Offline paired runs against the previous version (official `tig-runtime` and `tig-verifier`, hyperparameters `null`, a seed
not used for tuning, 0 invalid solutions):

| Track | Nonces | Mean quality (% of 2026-12-21 qualifying line) | CPU |
|---|---|---|---|
| `s=baseline` | 4500 | +0.04 | 0.34x |
| `s=congested` | 3000 | +0.11 | 0.43x |
| `s=multiday` | 1225 | +0.02 | 0.34x |
| `s=dense` | 975 | -0.07 | 0.27x |
| `s=capstone` | 400 | +0.01 | 0.34x |

One code for every active track. Recommended hyperparameters: `null` on all tracks.

| Track | Recommended fuel | Hyperparameters |
|---|---|---|
| `s=baseline` | 2G | `null` |
| `s=congested` | 5G | `null` |
| `s=dense` | 20G | `null` |
| `s=multiday` | 10G | `null` |
| `s=capstone` | 50G | `null` |

Method:

1. Price model. The published real-time price model (day-ahead price, common and idiosyncratic volatility, congestion
   premium, Pareto jumps) is discretised per step and node into conditional-mean atoms. The probability of the
   congestion premium at each node is computed from the exogenous line flows of the previous step.
2. Value tables. For each battery a backward stochastic DP on a state-of-charge grid gives the value of stored
   energy per step. The price is seen before acting, so each step decision is a pair of thresholds on the slope of
   the next value table, and the expectation over prices is accumulated exactly.
3. Deliverability. The tables use the power each battery can move past the exogenous flows, and congestion charges
   from Monte Carlo rollouts of the policy itself (prices from the model, the fleet stepped through the network LP),
   split by the common price factor. A few rounds of rollouts, charges and table rebuilds.
4. Step decision. Each battery's optimum comes from its thresholds. When the fleet violates a line, an LP over the
   piecewise-linear value segments (bounded dual simplex, constraint generation on violated lines) maximises step
   revenue plus continuation value under all line limits.
5. Refresh. Several times during the day the congestion charges of the remaining steps are re-estimated by rollouts
   from the actual fleet state and the remaining tables are rebuilt.
6. Endgame. Over the last few steps one LP over all remaining steps and all line and state-of-charge limits sets
   the action (fleets up to 50 batteries).
7. Large fleets. Fewer rollouts and value segments per step LP, a per-step discount on stored energy, antithetic
   rollout pairs and an iteration cap on the step LPs inside the rollouts. In fleets above 80 batteries, batteries
   at the same node are run as one aggregate battery in the rollouts.

Deterministic; randomness comes from the instance seed. No threads or clocks. The hot loops use AVX2 when the CPU has it
and plain code otherwise; both give the same solution.

Optional hyperparameters (defaults depend on fleet size): `grid`, `grid_ro`, `zbins`, `ebins`, `ebins_cong`, `nz`, `jbins`,
`rounds`, `rollouts`, `anti`, `endgame`, `sprior`, `sdamp`, `sscale`, `cfloor`, `nend`, `fend`, `disc`, `refresh`,
`rf_rollouts`, `rf_blend`, `rf_far`, `rf_tau`, `rf_pow`, `rkeep`, `lp_iter_cap`, `it_short`, `ro_cap`, `live_stride`, `bjam`,
`bfrac`.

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
