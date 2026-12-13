# TIG Code Submission

## Submission Details

* **Challenge Name:** energy_arbitrage
* **Algorithm Name:** volt_convex
* **Copyright:** 2026 sathoshi
* **Identity of Submitter:** sathoshi
* **Identity of Creator of Algorithmic Method:** null
* **Unique Algorithm Identifier (UAI):** null

## Method Overview

Pure-Rust, zero-unsafe, deterministic, strictly causal (`challenge.grid_optimize`) solver for `energy_arbitrage`:

- Evaluates expected real-time battery value over the exact clamped continuous RT price distribution (Normal + Half-Normal congestion premium + Pareto jumps) via upper convex hull and European call-option summation by parts, using a 512-entry cubic table for the unit-normal call, minimax Pareto powers, 6-point Gauss-Half-Normal quadrature, a 32-point quadratic-interpolated Horner call LUT, and 1D quantized SOC transition caches.
- Solves per-step network dispatch with a node-rank-compressed dual simplex solver (`CompressedSimplex`), exact directional L1-norm PTDF pre-screening, a specialized endpoint-only fast path for rollout LPs, contiguous SSE2-friendly pivot elimination, and a flat-tableau `RevLP` endgame solver.
- Estimates line congestion shadow prices using SplitMix64 antithetic spatially-correlated rollouts with L1 directional congestion friction, slack-bus-safe deliverability and empirical power derating, drift-gated online receding-horizon refreshes, and smooth continuous instance-physics scaling (`PhysicsProfile`, no hardcoded track switches).

## References and Acknowledgments

### 1. Academic Papers
- D. P. Bertsekas, *Dynamic Programming and Optimal Control*, Athena Scientific.

### 2. Code References
- Iain Jackson, `linepulse` (`tig-monorepo`, `tig-algorithms/src/energy_arbitrage/linepulse`): structural framework for value-table DP, congestion-priced rollout fixed points, endgame LP, and merit-order feasibility fallback. The continuous call-option Bellman operator, cubic/Horner LUT stack, quantized transition cache, node-rank-compressed simplex with endpoint fast path, directional L1 PTDF pre-screening, antithetic correlated rollouts, L1 congestion friction, empirical power derating, drift-gated online refresh, and continuous physics profile are new to this submission.

## Additional Notes

Tested locally in release mode (5,172 lines, zero `unsafe`, zero warnings under `features = ["c008", "hide_verification"]` with `-D warnings -F unsafe-code`, bit-exact determinism and instance-order independence across all 5 tracks, 0 violations across dev, blind heldout, and 11 synthetic stress regimes):

- Dev (65 instances vs `lineplus`): `+0.36%` avg quality, `avg L_t = +1.65 to +1.66`, `2.65x-2.75x` faster, `41W/0T/24L` (5/5 track sweep).
- Blind heldout (130 unseen instances vs `lineplus`): `+0.18%` avg quality, `avg L_t = +1.19 to +1.23`, `2.48x-2.53x` faster (`50.5s -> 20.4s` / `49.0s -> 19.3s`), `75W/0T/55L` (5/5 `L_t` sweep; `dense +0.23% 1.72x`, `multiday +0.19% 2.18x`, `capstone +0.33% 3.27x`).
- Blind heldout vs other rivals (5/5 sweeps on quality, speed, and `L_t`): `linepulse` (`+1.47%`, `1.66x+`, `109W/21L`), `topos_energy` (`+0.75%`, `1.76x+`, `101W/29L`), `harimox_v4` (`+0.60%`, `2.19x+`, `91W/39L`), `dispatch_moment` (`+0.58%`, `2.32x+`, `86W/44L`).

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
