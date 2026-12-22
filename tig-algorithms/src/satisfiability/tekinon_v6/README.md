# TIG Code Submission

## Submission Details

* **Challenge Name:** satisfiability
* **Algorithm Name:** tekinon_v6
* **Copyright:** 2026 tilk
* **Identity of Submitter:** tilk
* **Identity of Creator of Algorithmic Method:** null
* **Unique Algorithm Identifier (UAI):** null

## Target Tracks & Recommended Hyperparameters

| Track | Recommended Fuel | Recommended HP |
|---|---|---|
| n_vars=5000,ratio=4267 | 5T | `null` |
| n_vars=7500,ratio=4267 | 5T | `null` |
| n_vars=10000,ratio=4267 | 5T | `null` |
| n_vars=100000,ratio=4150 | 5T | `null` |
| n_vars=100000,ratio=4200 | 5T | `null` |

Settings are fixed per track. Any map is ignored.

## Method

The solver combines survey propagation with local search across all five tracks.

## Verified results

On matched inputs at 5T with null settings, the reference build solved
516, 411 and 312 out of 5,200 on the 5k, 7.5k and 10k tracks. It solved
all 48 inputs on each 100k track. The official runtime and verifier were used.

## References and Acknowledgments

### 1. Academic Papers
- M. Mezard, G. Parisi, R. Zecchina, *"Analytic and algorithmic solution of random satisfiability problems"*,
  Science 297 (2002) 812-815, DOI: 10.1126/science.1073287
- A. Braunstein, M. Mezard, R. Zecchina, *"Survey propagation: an algorithm for satisfiability"*, Random Structures
  & Algorithms 27 (2005), DOI: 10.1002/rsa.20057
- J. Chavas, C. Furtlehner, M. Mezard, R. Zecchina, *"Survey-propagation decimation through distributed local
  computations"*, J. Stat. Mech. (2005) P11016, DOI: 10.1088/1742-5468/2005/11/P11016
- A. Balint, U. Schoening, *"Choosing Probability Distributions for Stochastic Local Search and the Role of Make
  versus Break"*, SAT 2012, DOI: 10.1007/978-3-642-31612-8_3

### 2. Code References
- sat_lumen (c001_a152, lumen) supplies the survey screen, search schedules, survey propagation and local search implementations. Copyright 2026 lumen remains with the original author.
- tekinon_v3 (tilk) introduced the complexity screening idea cited by sat_lumen.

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
