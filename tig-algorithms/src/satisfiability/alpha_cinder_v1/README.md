# TIG Code Submission

## Submission Details

* **Challenge Name:** satisfiability
* **Algorithm Name:** alpha_cinder_v1
* **Copyright:** 2026 Alpha_wp
* **Identity of Submitter:** Alpha_wp
* **Identity of Creator of Algorithmic Method:** null
* **Unique Algorithm Identifier (UAI):** null



## Target Tracks & Recommended Hyperparameters

| Track | Recommended Fuel | Recommended HP |
|---|---|---|
| n_vars=5000, ratio=4267 | 5T | `null` |
| n_vars=7500, ratio=4267 | 5T | `null` |
| n_vars=10000, ratio=4267 | 5T | `null` |
| n_vars=100000, ratio=4150 | 5T | `null` |
| n_vars=100000, ratio=4200 | 5T | `null` |

`null` (or `{}`) selects the settings built into each track file; each track's `help()` lists the
optional keys.

## Method

Based on sat_lumen (lumen): one solver per track, retuned per track, with a cheaper flip in the walk.
All randomisation is seeded only from the public instance seed.

## Results

Official runtime, 5T fuel, default hyperparameters, zero invalid solutions on every track. Quality: 100
matched inputs per track (10 seeds x 10 nonces), number of solved inputs. Time: median wall clock of
32-nonce batches at concurrency 32, every algorithm on the same machine (AMD Ryzen 9 9950X). The rival is
the public algorithm that solves the most inputs on the track.

| Track | solved / 100: alpha_cinder_v1 vs rival | batch wall clock: alpha_cinder_v1 vs rival |
|---|---|---|
| n_vars=5000, ratio=4267 | 27 vs 26 (talos) | 233 s vs 311 s |
| n_vars=7500, ratio=4267 | 25 vs 23 (tekinon_v4) | 485 s vs 692 s |
| n_vars=10000, ratio=4267 | 5 vs 3 (sat_exact_sp128) | 157 s vs 191 s |
| n_vars=100000, ratio=4150 | 100 vs 100 (tekinon_v4) | 0.64 s vs 1.01 s |
| n_vars=100000, ratio=4200 | 100 vs 100 (sat_omega_c33) | 0.81 s vs 1.57 s |

On the ratio=4267 tracks the solve counts are within one or two inputs of the rival: alpha_cinder_v1 matches the
best published solve rate at 18 % to 31 % less time. sat_lumen at its default line solves fewer inputs
(13 / 100 on n_vars=5000) at a much lower cost per nonce; it remains the better choice for a low line.

## References and Acknowledgments

### Academic Papers
- M. Mézard, G. Parisi, R. Zecchina, *"Analytic and algorithmic solution of random satisfiability problems"*, Science, 2002.
- A. Braunstein, M. Mézard, R. Zecchina, *"Survey propagation: an algorithm for satisfiability"*, Random Structures & Algorithms, 2005.
- J. Chavas, C. Furtlehner, M. Mézard, R. Zecchina, *"Survey-propagation decimation through distributed local computations"*, J. Stat. Mech., 2005 (reinforcement).
- A. Balint, U. Schöning, *"Choosing Probability Distributions for Stochastic Local Search and the Role of Make versus Break"*, SAT 2012 (probSAT).

### Code References
- sat_lumen (lumen): the code base of every track file (survey propagation with reinforcement and freezing,
  complexity screen, arms and hand-over walks, presets). Copyright remains with lumen.
- tekinon_v3 (tilk): the idea of giving up instances on an SP complexity estimate, credited by sat_lumen
  (no code of tekinon_v3 is used).
- TIG Foundation: satisfiability challenge.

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
