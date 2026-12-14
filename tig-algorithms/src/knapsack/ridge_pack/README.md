# TIG Code Submission

## Submission Details

* **Challenge Name:** knapsack
* **Algorithm Name:** ridge_pack
* **Copyright:** 2026 zhenglcc
* **Identity of Submitter:** zhenglcc
* **Identity of Creator of Algorithmic Method:** null
* **Unique Algorithm Identifier (UAI):** null

## Additional Notes

Ridge Pack v1 is a CPU solver for the TIG quadratic knapsack challenge. Use `{}` for every track. The solver chooses its search strategy from the number of items and the capacity as a fraction of total weight.

The objective includes a reward for each pair of selected items. Splitting a nonnegative pair reward between its endpoints gives a useful upper bound. The allocated shares count a reward in full when both items are selected. When only one item is selected, subtracting its share recovers the true contribution of that pair.

| Items | Budget | Search strategy |
| ---: | ---: | --- |
| 1,000 | 5% | Balance the pair rewards, construct a feasible set and refine the decisions near the capacity cutoff. |
| 1,000 | 10% | Use the same allocation bound with a different seed, search width and branching budget. |
| 1,000 | 25% | Project weak interactions onto the incumbent and search a restricted problem using the original pair rewards. Reprice after changes to the selected set. |
| 5,000 | 10% | Group items linked by strong interactions, price the groups against capacity and refine the selection with exchanges. |
| 5,000 | 25% | Refine the grouped solution with joint insertions and removals, accounting for the interaction between simultaneous changes. |

The searches have finite work budgets. A bound on a restricted problem applies only while the exterior decisions are fixed. The solver does not guarantee a global optimum.

## References and Acknowledgments

* [Packsat Talos](https://github.com/tig-foundation/tig-monorepo/blob/knapsack/packsat_talos/tig-algorithms/src/knapsack/packsat_talos/README.md) (c003_a162, testing) provided the starting point for the public interface and five-track dispatch.
* The upstream solver credits [Satchel](https://github.com/tig-foundation/tig-monorepo/blob/knapsack/satchel/tig-algorithms/src/knapsack/satchel/README.md) (c003_a154) and [Packrun](https://github.com/tig-foundation/tig-monorepo/blob/knapsack/packrun/tig-algorithms/src/knapsack/packrun/README.md) (c003_a156), both by NVX.
* [Vemiral v2](https://github.com/tig-foundation/tig-monorepo/blob/knapsack/vemiral_v2/tig-algorithms/src/knapsack/vemiral_v2/README.md) (c003_a164, tilk) informed the use of quality targets to allocate search effort.
* The baseline estimate follows the TIG [knapsack tabu search](https://github.com/tig-foundation/tig-monorepo/blob/b2b91b1507f959170328b632843dea2aa6e9bc74/tig-challenges/src/knapsack/baselines/tabu_search.rs).

The original authors retain their respective rights. The copyright line above applies to the contributions by zhenglcc.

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