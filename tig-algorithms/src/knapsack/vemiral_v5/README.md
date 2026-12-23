# TIG Code Submission

## Submission Details

* **Challenge Name:** knapsack
* **Algorithm Name:** vemiral_v5
* **Copyright:** 2026 tilk. Original copyrights retained by testing and NVX.
* **Identity of Submitter:** tilk
* **Identity of Creator of Algorithmic Method:** null
* **Unique Algorithm Identifier (UAI):** null

## Target Tracks & Recommended Hyperparameters

| Items / budget | Fuel | JSON |
|---|---|---|
| 1000/5 | 5T | `null` |
| 1000/10 | 5T | `null` |
| 1000/25 | 5T | `null` |
| 5000/10 | 5T | `null` |
| 5000/25 | 5T | `null` |

Use `null`, `{}` or `{"polish":true}` for the recommended search.
The optional boolean `polish` defaults to true. Send `{"polish":false}`
to skip additional group search and supplemental restarts. Both settings
use the same 5T fuel limit on all five tracks. No qualifying-line setting
is required. Previous presets and donor tuning parameters are unsupported.

## Verified results

The reference implementation scored higher than Packsat Talos v5 on
100 of 240 matched inputs at 5T and tied on the other 140. The official
runtime and verifier were used. With polish disabled, all 240 scores
and decoded solutions matched Packsat Talos v5.

## References

Derived from Packsat Talos v5 (c003_a167) by testing, based on Packsat Talos (c003_a162)
by testing, Satchel (c003_a154) and Packrun (c003_a156) by NVX.
Original copyrights remain with their respective authors.
The reference calculation follows tig-challenges/src/knapsack/baselines/tabu_search.rs.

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
