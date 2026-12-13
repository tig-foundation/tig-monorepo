## Submission Details

* **Challenge Name:** energy_arbitrage
* **Algorithm Name:** ucrh_ea_exact
* **Copyright:** 2026 ucrh
* **Identity of Submitter:** ucrh
* **Identity of Creator of Algorithmic Method:** ucrh
* **Unique Algorithm Identifier (UAI):** null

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

## Overview

ucrh_ea_exact — deterministic CPU solver combining concave-early-exit 1D Bellman SDP (5-point Gauss-Hermite and 4-bin Pareto jump quadrature) with damped congestion-pricing fixed-point rollouts via Bounded-Variable Dual Simplex with lazy line cuts. Online decisions use an exact Step LP with 6-step receding-horizon endgame LP, inward Q_U=0.01 quantization, and verify_flows feasibility guards.
