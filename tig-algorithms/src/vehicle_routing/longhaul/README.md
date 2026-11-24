# TIG Code Submission

## Submission Details

* **Challenge Name:** vehicle_routing
* **Algorithm Name:** longhaul
* **Copyright:** 2026 Beast
* **Identity of Submitter:** Beast
* **Identity of Creator of Algorithmic Method:** Thibaut Vidal
* **Unique Algorithm Identifier (UAI):** c002_a110

## Target Tracks & Recommended Hyperparameters

| Track | Recommended Fuel | Recommended HP |
|---|---|---|
| n_nodes=600 | 5T | as murelan_v2 (`null` or `{"target_quality": T}`) |
| n_nodes=800 | 5T | as murelan_v2 |
| n_nodes=1000 | 5T | as murelan_v2 |
| n_nodes=2000 | 5T | `null` (or `{"target_quality": T}`) |
| n_nodes=3000 | 5T | `null` (or `{"target_quality": T}`) |

- On n_nodes 600, 800 and 1000 longhaul is murelan_v2 unchanged (same solutions, same stopping).
- On n_nodes 2000 and 3000 the defaults are the settings runners send there today
  (`allow_swap3: true, decomp_nb_phases: 4, decomp_target_size: 200, granularity: 30, granularity2: 40`), so `null`
  gives the same search, plus early stopping and one extension round (below). Any key sent overrides its default.
- `target_quality`: the qualifying quality T of the track as a fraction (or in ppm). Default: the line of block
  1437961 (0.148049 on n_nodes=2000, 0.135219 on n_nodes=3000). Update it when the line moves by more than 0.003.
- `early_stop`: 0 turns stopping and the extension off (plain hgs_epure / murelan search with the settings above).

## Changes from murelan_v2

murelan_v2 has stopping tables only for n_nodes 600-1000; on 2000 and 3000 runners send `early_stop: 0`, so every
nonce runs all 10 decomposition phases. longhaul adds, for n_nodes >= 1500:
1. Give-up: before each phase k, a nonce stops when its quality plus a bound on the quality still to come
   (measured per phase on traced nonces, max x 1.1 + 0.002) is below T. Most nonces cannot reach the line and stop
   after 1-5 phases.
2. Stop above: a nonce stops once its quality is above T + 0.008.
3. Extension: nonces still running after the 10 phases get one more round of 4 deepest-level phases (hgs_epure's
   overtime round), so the fuel saved on hopeless nonces goes to the nonces near the line.
Stopping depends only on solution costs, so runs stay deterministic.

## Results

See the paired table in the author's notes: same fresh nonces, official tig-runtime and tig-verifier, 5T fuel,
qualifying lines of block 1437961; qualifying bundles (bundle median >= line) per CPU-second relative to murelan
with the settings runners send.

## References and Acknowledgments

### Academic Papers

[1] Vidal, T., Crainic, T. G., Gendreau, M., and Prins, C. (2013). *A hybrid genetic algorithm with adaptive diversity management for a large class of vehicle routing problems with time windows*. Computers & Operations Research, 40(1), 475-489. https://doi.org/10.1016/j.cor.2012.07.018

[2] Vidal, T. (2022). *Hybrid genetic search for the CVRP: Open-source implementation and SWAP* neighborhood*. Computers & Operations Research, 140, 105643. https://doi.org/10.1016/j.cor.2021.105643

### Code References

- murelan_v2 (c002_a125) and murelan (c002_a123), tilk: longhaul is murelan_v2 with the changes above.
- hgs_epure (c002_a120), FP Labs. Copyright remains with FP Labs.
- hgs_prometheus and the TIG baseline (vehicle_routing/baselines/solomon.rs).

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
