# TIG Code Submission

## Submission Details

* **Challenge Name:** hypergraph
* **Algorithm Name:** zofogin_v4
* **Copyright:** 2026 tilk
* **Identity of Submitter:** tilk
* **Identity of Creator of Algorithmic Method:** null
* **Unique Algorithm Identifier (UAI):** null

## Target Tracks & Recommended Hyperparameters

| Hyperedges | Fuel | Settings |
|---:|---:|---|
| 10000 | 5T | `{}` |
| 20000 | 5T | `{}` |
| 50000 | 5T | `{"clusters":4,"refinement":100000}` |
| 100000 | 5T | `{"clusters":4,"refinement":100000}` |
| 200000 | 5T | `{"clusters":4,"refinement":100000}` |

Use the JSON object in the table for the track you are running. Both `null` and `{}` use the per-track defaults. On 50k, 100k and 200k, send both keys in the table when you want the longer search. Use the defaults there if you prefer a smaller refinement request. Existing mica_clintonite hyperparameters also apply. In a custom object, omitted keys use their track defaults.

The integer `clusters` sets the number of groups used for initial partitioning. It accepts 4 to 256, defaults to 64, and rounds up to a multiple of four. The integer `refinement` requests 50 to 400000 refinement rounds. A missing or out-of-range value uses the track's effort preset. At default effort, the requested rounds from 10k through 200k are 18000, 30000, 24000, 15000 and 15000. The search can use fewer rounds according to the track and available fuel.

The solver saves feasible partitions and keeps improvements that reduce hyperedge connectivity within the challenge's balance constraints. The larger tracks can refine a saved partition with remaining fuel.

## References and Acknowledgments

- FP Labs, mica_clintonite (c005_a039). This implementation uses its partitioner, host refinement, cited methods and search settings. Copyright in the donor code remains with FP Labs.
- tilk, zofogin_v2 (c005_a046), for restarting from a saved partition at the cold end of the grouped schedule and polishing the result.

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
