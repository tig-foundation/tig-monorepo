# TIG Code Submission

## Submission Details

* **Challenge Name:** satisfiability
* **Algorithm Name:** tekinon_v4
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

Settings are fixed per track; any map is ignored.

## Method

Tekinon uses a track-specific search to find satisfying assignments. On the smaller tracks, it can try alternate searches when the primary search does not find a witness. It checks alternate assignments against the original formula before returning them.

## Results

Matched inputs were checked with the official runtime and verifier. The table counts fully satisfied instances.

| Track | tekinon_v4 | Best result among the tested comparisons |
|---|---:|---|
| 5000 | 15/52 | 17/52 (Tailwalk v7 and v8) |
| 7500 | 9/52 | 9/52 (retained search portfolio) |
| 10000 | 13/78 | 11/78 (sat_survey) |
| 100000, ratio 4150 | 24/24 | 24/24 (tekinon and tekinon_v3) |
| 100000, ratio 4200 | 24/24 | 24/24 (tekinon and tekinon_v3) |

## References and Acknowledgments

### 1. Academic Papers
- J. Chavas, C. Furtlehner, M. Mezard, R. Zecchina, "Survey-propagation decimation through distributed local computations", J. Stat. Mech. (2005) P11016.
- A. Braunstein, M. Mezard, R. Zecchina, "Survey propagation: an algorithm for satisfiability", Random Structures & Algorithms 27 (2005) 201-226.
- M. Mezard, G. Parisi, R. Zecchina, "Analytic and algorithmic solution of random satisfiability problems", Science 297 (2002) 812-815.
- A. Balint, U. Schoening, "Choosing Probability Distributions for Stochastic Local Search and the Role of Make versus Break", SAT 2012.

### 2. Code References
- tekinon_v3 (c001_a144, copyright 2026 tilk), derived from tekinon_v2 and tekinon, supplies the primary search.
- Talos (c001_a142, copyright 2026 zhenglcc) supplies the alternate search with paired moves. Original upstream copyrights are retained, including tilk, NVX, ChervovNikita, Fred and testing.
- sat_tailwalk_v8 (c001_a137, zhenglcc) supplies the second alternate search. Its Track2 lineage includes sat_tailwalk_v6 and v7 by zhenglcc and the c001_a112 and c001_a125 stopping rules and cache helpers by ChervovNikita.
- The 5000-variable search adapts engine_e from sat_hybrid_v3, also used in the sat_tailwalk_v8 lineage.
- sat_survey (copyright 2026 testing) supplies the three-sample majority rescue. The shared Track3 implementation and single-sample rescue derive from sat_tailwalk_v8 by zhenglcc and its a112/a125 lineage.
- The SP seed for ratio=4200 was first used in TIG by sat_hybrid_sp128 (c001_a123); no code is reused from it.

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
