# TIG Code Submission

## Submission Details

* **Challenge Name:** hypergraph
* **Algorithm Name:** sigma_freud_v15
* **Copyright:** 2026 Rootz
* **Identity of Submitter:** Rootz
* **Identity of Creator of Algorithmic Method:** Rootz
* **Unique Algorithm Identifier (UAI):** null

## Additional Details

Refinement of sigma_freud_v14. Use `null` for all tracks as hyperparameters.

Main changes: the start-partition search now ranks 64 candidate starts (16 cluster counts x 4 construction variants) by a complete short cooling schedule instead of a hot partial anneal, re-cools the best 4 for longer, and seeds the main search from the winner (10k and 20k; the 200k cluster screen uses the same complete-cooling ranking). Candidate construction runs its greedy assignment on the host. Default refinement rounds and iterated-local-search settings were raised per track and the host refinement stage is off by default.

Validated with null hyperparameters on the exact TIG benchmark instances of the current top solver (mica_clintonite, run with its own benchmark hyperparameters), idle GPU, per-nonce comparison, results deterministic.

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
