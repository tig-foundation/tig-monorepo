# TIG Code Submission

## Submission Details

* **Challenge Name:** energy_arbitrage
* **Algorithm Name:** tidepool
* **Copyright:** 2026 Daniil Demin
* **Identity of Submitter:** Daniil Demin
* **Identity of Creator of Algorithmic Method:** null
* **Unique Algorithm Identifier (UAI):** null

## Method

Tidepool bids for energy using its marginal value in storage. It treats units at a shared bus as a single site. Equal power-to-capacity ratios, efficiencies and starting fractions allow capacity-proportional sharing. For a site with capacity C, m members and net grid energy q, total wear under that rule is m(q/C)².

The full policy covers the 10, 20, 40 and 60 battery tracks.

1. **Future prices.** Each public, lagged exogenous line flow gives a flag probability. Incident line probabilities combine by taking the complement of joint survival. The initial flag vector is zero. Conditional-mean quadrature combines Gaussian noise, the atom at zero and the positive half-normal premium, and a Bernoulli mixture with a Pareto jump. The routine applies price limits and a fitted grid rent. Integration over continuous distributions is approximate.
2. **Storage values.** With piecewise-linear continuation and quadratic wear, the marginal profit from moving further in either direction decreases. Tidepool integrates its positive part over each reachable storage interval. It sweeps ordered price atoms using their mass and first moment, resolving atoms that cross the wear band within a cell. The result handles continuous power choices in the single-site Bellman update. It projects the new marginal values onto nonnegative, decreasing slopes.
3. **Network prices.** Synthetic paths pair opposite common Gaussian shocks. A single synthetic line event flags both endpoints and one premium factor is shared by all flagged buses. Repeated forward dispatch estimates the level of nodal congestion rents and their sensitivity to the common factor. The projected sensitivity changes the volatility in the next backward pass. On large fleets the model also learns separate charge and discharge availability from curtailed requests.
4. **Fleet inventory.** Two transfer LPs at every date estimate how much energy can move through the grid in each direction. A pooled storage model accounts for energy lost when some units buy and others sell. Its marginal value corrects the site bids. The slack bus is excluded from this correction.
5. **Online decisions.** Every six steps the forecast is updated from observed inventory and current prices. An interval-based dual simplex keeps one physical variable per location for ordinary clearing and introduces violated network rows as needed. The last five steps on fleets of up to 40 batteries, or three steps on the 60-battery track, use a receding LP with cumulative energy bounds, three wear secants per direction and zero terminal credit. Only the first action is used. Future LP prices use approximate means.
6. **Safety.** Each component is clipped to the live action box. If necessary the portfolio contracts toward zero, a feasible anchor under c008's exogenous scaling. The final flows are checked through the public verifier. A zero fallback is available.

### Capstone

For 100 batteries and 192 steps, a single backward pass uses 12 storage cells. The price model assigns the conditional mean to the jump component and uses 25 normal bins for the remaining mass. It adds the expected congestion premium. The fleet model estimates import and export capacity from 75% of the remaining slack-bus cut capacity in each direction. It approximates conversion losses at 1.5% of fleet nameplate power. The pooled correction has weight 0.30. This path omits scenario fitting, forecast refreshes and the endgame LP. It retains live, network-constrained dispatch and flow verification at every step.

### Implementation

The clearing engine reuses bid, basis, row and pivot storage across auctions. It resets the basis before each solve. A row is redundant when its absolute exogenous flow plus the sum of absolute PTDF coefficients times nameplate powers lies below its limit by a numerical margin. This screen is limited to the one-step problem. The multi-step LP retains all constraints. Empty buses advance the scenario stream without evaluating the discarded price shocks.

There are no hyperparameters. The solver uses only the published problem data and states from one call to `grid_optimize`. Its synthetic stream is independent of the challenge random stream. No solver state persists between instances.

## Integration

Place this folder at `tig-algorithms/src/energy_arbitrage/tidepool/`. The entry points are `solve_challenge` and `help`. Register the module in the parent challenge registry. No additional crates, build steps or assets are needed by the algorithm.

## References and Acknowledgments

Public TIG code informed the method. The implementation and the clearing engine were written independently for this submission.

* Iain Jackson, `linepulse` (c008_a058), for the precedent of dual-priced storage tables, a fleet correction, row generation and coupled endgame planning.
* ubelai, `arb_omega_c2` (c008_a061), especially the `classic` and `refined` approaches to lagged congestion premiums, degradation secants and feasibility replay.
* tilk, `harimox` (c008_a057), and its donor engines, NVX's `voltpath` (c008_a055) and Kernelsmith's `wasserwert` (c008_a054), for scenario pilots, power derating and rolling planning.
* TIG Foundation, [energy arbitrage challenge](https://github.com/tig-foundation/tig-monorepo/tree/main/tig-challenges/src/energy_arbitrage) and [public algorithm directory](https://github.com/tig-foundation/tig-monorepo/tree/main/tig-algorithms/src/energy_arbitrage). Identifiers above refer to the Round 146 sources. The TIG Open Data License and TIG Innovator Outbound Game License are among the licenses listed in the reference submissions.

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
