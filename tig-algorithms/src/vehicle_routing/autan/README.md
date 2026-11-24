# TIG Code Submission

## Submission Details

* **Challenge Name:** vehicle_routing
* **Algorithm Name:** autan
* **Copyright:** 2026 Fred; the copyright of hgs_epure_pierre and of the hgs_epure line remains with FP Labs
* **Identity of Submitter:** Fred
* **Identity of Creator of Algorithmic Method:** Thibaut Vidal
* **Unique Algorithm Identifier (UAI):** c002_a110

## Target Tracks & Recommended Hyperparameters

| Track | Recommended Fuel | Recommended HP |
|---|---|---|
| n_nodes=600 | 5T | `{}` |
| n_nodes=800 | 5T | `{}` |
| n_nodes=1000 | 5T | `{}` |
| n_nodes=2000 | 5T | `{"band_bar": L + 1500}` |
| n_nodes=3000 | 5T | `{"band_bar": L + 1500}` |

- `band_bar`: the quality a nonce aims at, as an integer. L is the qualifying line of the track: the lowest
  value of `qualifier_qualities_by_track[<track>]` in `/get-challenges` (for example 147543). Send L + 1500 and
  update it when the line has moved by more than about 1500. Without the key the built-in values apply:
  149000 on n_nodes=2000 and 137600 on n_nodes=3000 (the lines of block 1432758 plus about 1500). A stale
  value costs qualifiers both ways: above the line it gives up nonces that would qualify, below it stops
  nonces short of the line.
- n_nodes 600, 800 and 1000: autan is hgs_epure_pierre, with the same defaults and the same hyperparameters.
- Every hgs_epure_pierre hyperparameter still applies on every track and overrides the defaults.

## What autan changes

autan is hgs_epure_pierre (c002_a126, FP Labs) with defaults for the n_nodes=2000 and n_nodes=3000 tracks; only
`params.rs` differs (two entries added to the per-size defaults). hgs_epure_pierre has no defaults for these
sizes and runs its generic schedule there. A bundle qualifies when its median nonce quality reaches the line,
so on these tracks autan uses the band and triage controls that the engine already has: a nonce far below
`band_bar` after the first decomposition phases stops, a nonce close to it receives extra phases, and a nonce
stops once it reaches `band_bar`. The solver stays deterministic and anytime.

Defaults: n_nodes=2000 `{"allow_swap3":true,"decomp_target_size":200,"granularity":30,"granularity2":40,"decomp_nb_phases":4,"triage_permille":250,"triage_low":20000,"band_bar":149000,"band_low":9000,"band_high":0,"band_phases":12,"band_stall":0,"post_phases":0}`;
n_nodes=3000 `{"allow_swap3":true,"decomp_target_size":200,"granularity":30,"granularity2":40,"decomp_nb_phases":2,"triage_permille":500,"triage_low":16000,"band_bar":137600,"band_low":11000,"band_high":0,"band_phases":30,"band_stall":0,"post_phases":0}`.

## Results

Local bench, official tig-runtime and tig-verifier 0.0.8, 5T fuel, 96 fresh nonces per track that were not
used for tuning, same nonces for every code, official binaries of the other codes. Lines of block 1432758:
147543 (n_nodes=2000) and 136140 (n_nodes=3000). autan with `{"band_bar": L + 1500}`. Qualifying bundles per
CPU hour are computed from the bundle-median rule (bundles of 10 and 5 nonces) and the mean CPU per nonce.

| n_nodes=2000 | Nonces at or above the line | CPU per nonce | Qualifying bundles per CPU hour |
|---|---|---|---|
| autan | 34 / 96 | 48.5 s | 0.85 |
| murelan (c002_a123), `{"allow_swap3":true,"decomp_nb_phases":4,"decomp_target_size":200,"early_stop":0,"granularity":30,"granularity2":40}` | 22 / 96 | 67.2 s | 0.086 |
| hgs_epure_pierre (c002_a126), null | 13 / 96 | 35.0 s | 0.015 |
| hgs_kairos (c002_a117), null | 13 / 96 | 44.7 s | 0.003 |

| n_nodes=3000 | Nonces at or above the line | CPU per nonce | Qualifying bundles per CPU hour |
|---|---|---|---|
| autan | 20 / 96 | 61.3 s | 0.76 |
| murelan (c002_a123), same hyperparameters as above | 12 / 96 | 109.5 s | 0.106 |
| hgs_epure_pierre (c002_a126), null | 3 / 96 | 58.1 s | 0.004 |
| hgs_kairos (c002_a117), null | 1 / 96 | 68.4 s | 0.000 |

Ratio against murelan with those hyperparameters: 9.9 on n_nodes=2000 (95 % interval 3.7 to 39.6, paired
bootstrap over nonces) and 7.2 on n_nodes=3000 (3.7 to 25.0). With the line 3000 higher and `band_bar`
raised by the same amount, the ratio is 7.0 and 20.7. On n_nodes 600, 800 and 1000 autan with null
hyperparameters returned the same solutions as hgs_epure_pierre on 12 of 12 runs. The lines of the two new
tracks are still moving; these figures hold for the lines above.

## References and Acknowledgments

Hybrid genetic search for vehicle routing with capacity and time window constraints, based on the method and
open-source implementation of Thibaut Vidal. Deterministic and anytime; `{}` selects the intended defaults.

### Code References

- hgs_epure_pierre (c002_a126, FP Labs): the whole engine; autan adds two entries of defaults in `params.rs`.
- The hgs_epure line of FP Labs (hgs_kairos c002_a117, hgs_epure c002_a120, hgs_epure_bois c002_a124) that hgs_epure_pierre continues.
- murelan_v2 (c002_a125, 0xb6014aac): the practice of sending the qualifying line as a hyperparameter.

### Academic Papers

[1] Vidal, T., Crainic, T. G., Gendreau, M., and Prins, C. (2013). *A hybrid genetic algorithm with adaptive diversity management for a large class of vehicle routing problems with time windows*. Computers & Operations Research, 40(1), 475-489. https://doi.org/10.1016/j.cor.2012.07.018

[2] Vidal, T. (2022). *Hybrid genetic search for the CVRP: Open-source implementation and SWAP* neighborhood*. Computers & Operations Research, 140, 105643. https://doi.org/10.1016/j.cor.2021.105643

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
