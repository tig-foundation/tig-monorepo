# TIG Code Submission

## Submission Details

* **Challenge Name:** knapsack
* **Algorithm Name:** alpha_ballast_v2
* **Copyright:** 2026 Alpha_wp
* **Identity of Submitter:** Alpha_wp
* **Identity of Creator of Algorithmic Method:** null
* **Unique Algorithm Identifier (UAI):** null

This solver continues the satchel / packrun line (one engine file per track). `mod.rs` and the
starting points of `track1.rs`, `track4.rs` and `track5.rs` come from packrun; `track2.rs` and
`track3.rs` start from packsat_talos_v5 (testing), which itself derives from satchel and packrun.

## Target Tracks & Recommended Hyperparameters

| Track | Recommended Fuel | Recommended HP |
|---|---|---|
| budget=5, n_items=1000 | 5T | `null` |
| budget=10, n_items=1000 | 5T | `null` |
| budget=25, n_items=1000 | 5T | `null` |
| budget=10, n_items=5000 | 5T | `null` |
| budget=25, n_items=5000 | 5T | `null` |

Routing is on the item count and the budget fraction (see `help()`). The keys documented by `help()` are
tuning options; the defaults are the shipped operating point.

## Method Overview


## Results

Official runtime, 5T fuel, default hyperparameters, zero invalid solutions on every track. Quality: 100
matched inputs per track (10 seeds x 10 nonces), median quality as in the challenge metric. Time: median
wall clock of 32-nonce batches at concurrency 32, every algorithm on the same machine (AMD Ryzen 9 9950X).

| Track | median quality: alpha_ballast_v2 / best public algorithm | batch wall clock: alpha_ballast_v2 | packsat_talos | vemiral_v3 |
|---|---|---|---|---|
| budget=5, n=1000 | 453 500 / 453 500 | 660 ms | 712 ms | 925 ms |
| budget=10, n=1000 | 227 706.5 / 227 706.5 | 693 ms | 1 234 ms | 2 233 ms |
| budget=25, n=1000 | 53 702 / 53 702 | 675 ms | 1 310 ms | 1 781 ms |
| budget=10, n=5000 | 154 170.5 / 154 170.5 | 14 587 ms | 25 540 ms | 17 885 ms |
| budget=25, n=5000 | 48 577 / 48 576.5 | 13 151 ms | 19 542 ms | 28 787 ms |

Median quality equals the best public algorithm on every track and runs faster on every track. Input by
input, quality is slightly lower on average (-0.03 % to -0.4 % depending on the track) against the best
public algorithm of each track.

## References and Acknowledgments

### Academic Papers
- D. Pisinger, *"The quadratic knapsack problem — a survey"*, Discrete Applied Mathematics, 2007.
- A. Caprara, D. Pisinger, P. Toth, *"Exact Solution of the Quadratic Knapsack Problem"*, INFORMS Journal on Computing, 1999.
- H. R. Lourenço, O. C. Martin, T. Stützle, *"Iterated Local Search"*, Handbook of Metaheuristics, 2003.
- R. Bellman, *"Dynamic Programming"*, Princeton University Press, 1957.

### Code References
- packsat_talos_v5 : starting point of `track2.rs` and `track3.rs`, including the reference-value,
  working-band and boundary-exchange helpers. Copyright in those parts remains with its author.
- satchel and packrun (NVX): per-track engines, dispatch
  (`mod.rs`) and the starting point of `track1.rs`, `track4.rs` and `track5.rs`; packsat_talos derives from them.
- TIG Foundation: knapsack challenge and baseline.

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
