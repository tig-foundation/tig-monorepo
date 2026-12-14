# TIG Code Submission

## Submission Details

* **Challenge Name:** energy_arbitrage
* **Algorithm Name:** tidal_dispatch
* **Copyright:** 2026 TidalDispatch  
* **Identity of Submitter:** TidalDispatch 
* **Identity of Creator of Algorithmic Method:** null
* **Unique Algorithm Identifier (UAI):** null


## Running the solver

Use the default settings on all five tracks. Pass null or an empty object and allow the standard 5T fuel budget. The solver selects its settings from the fleet size.

## Method

Batteries at the same bus share an inventory value curve. Backward recursion prices the option to trade an extra increment of stored energy. A forward pass clears offers under transmission limits for several common price shocks. The resulting congestion prices update the value curves.

Each dispatch uses one decision variable per occupied bus and a sequence of marginal bids. A dual pivot can move between bid segments without adding a column for each segment. The policy splits each bus dispatch in proportion to battery power.

On each track a dedicated embedded model estimates corrections to the value of stored energy. Each model was fitted offline on simulated episodes. Its inputs use the public grid, the existing plan and the projected inventory after a proposed trade. The solver calls grid_optimize once and needs no external weights or services.

## References and acknowledgments

- Ningkun Zheng, Joshua Jaworski and Bolun Xu, [Arbitraging Variable Efficiency Energy Storage using Analytical Stochastic Dynamic Programming](https://arxiv.org/abs/2108.06000), for marginal storage value recursion.
- Iain Jackson, linepulse (c008_a058), for congestion repricing and a joint terminal planning horizon.
- tilk, harimox_v4 (c008_a071), for related value table methods and a comparative reference for testing the dispatch solver.
- TIG Foundation, [energy arbitrage challenge](https://github.com/tig-foundation/tig-monorepo/tree/main/tig-challenges/src/energy_arbitrage), for the market generator and evaluation model.
- OpenAI Codex developed and tested this implementation.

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