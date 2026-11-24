# TIG Code Submission

## Submission Details

* **Challenge Name:** vehicle_routing
* **Algorithm Name:** alize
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
| any other n_nodes above 1000 | 5T | `{"band_bar": L + 1500}` |

- `band_bar`: the quality a nonce aims at, as an integer. L is the qualifying line of the track: the lowest
  value of `qualifier_qualities_by_track[<track>]` in `/get-challenges`. Send L + 1500 and update it when the
  line has moved by more than about 1500. A stale value costs qualifiers both ways: above the line it gives up
  nonces that would qualify, below it stops nonces short of the line.
- n_nodes 2000 and 3000 without the key: the built-in values of autan apply, 149000 and 137600 (the lines of
  block 1432758 plus about 1500). The lines were 148700 and 136828 at block 1440977, so send the key.
- Any other size above 1000 without the key: no line is assumed and every nonce runs the same fixed schedule.
- Every hgs_epure_pierre hyperparameter still applies on every track and overrides the defaults.
- `{"generic_defaults": false}` switches off what alize adds; the code then behaves as autan on every size.

## What alize changes

alize is autan (c002_a133) with one file changed, `params.rs`. autan is hgs_epure_pierre (c002_a126,
FP Labs) with defaults for the n_nodes=2000 and n_nodes=3000 tracks. On the sizes that have their own defaults
(600, 700, 800, 900, 1000, 2000, 3000) nothing changes: alize returns the same solutions as autan for the
same hyperparameters.

The change is for the sizes without defaults, where autan and hgs_epure_pierre run the generic five-phase
schedule of the engine:

- From 5000 nodes, the defaults are computed from the size n: sub-problems of max(80, 65 + 350000 / n)
  customers (135 at 5000 nodes, 100 at 10000), min(10, max(2, 250000 / n)) decomposition phases, all at
  level 2, with swap3 on and granularity 30 and 40. When `band_bar` is passed, a nonce far below it after the
  first fifth of the phases stops, a nonce close to it after the last phase receives level-3 phases, and a nonce
  stops once it reaches it. The margins go from 26000 and 7500 at 5000 nodes to 20000 and 4500 at 10000 nodes
  and beyond.
- From 1001 to 4999 nodes, nothing changes unless `band_bar` is passed. With `band_bar`, the defaults of the
  nearest large track apply (those of 2000 up to 2500 nodes, those of 3000 above), with the value passed.

The solver stays deterministic and anytime.

## Results

No track above 3000 nodes exists today. The sizes below are hypothetical tracks: instances from the public
generator of the challenge, with the settings of the n_nodes=3000 track of block 1440977 and only the size
changed. These figures compare two codes at equal cost; they are not qualifier counts.

Local bench, official tig-runtime and tig-verifier 0.0.8, 5T fuel, fresh nonces that were not used for
tuning, same nonces for both codes, null hyperparameters, decision rules written before the runs. All 410
runs of the bench returned a solution accepted by the verifier.

| n_nodes | Nonces | Quality, autan | Quality, alize | Difference (95 % interval) | Nonces improved | CPU per nonce, autan | CPU per nonce, alize |
|---|---|---|---|---|---|---|---|
| 5000 | 24 | 99106 | 101035 | +1929 (+1466 to +2391) | 23 | 107.9 s | 105.0 s |
| 7500 | 16 | 85199 | 87188 | +1989 (+1539 to +2439) | 16 | 170.7 s | 153.5 s |
| 10000 | 24 | 74692 | 77431 | +2740 (+2284 to +3195) | 24 | 246.9 s | 211.9 s |
| 15000 | 8 | 60003 | 62838 | +2835 (+2167 to +3503) | 8 | 437.3 s | 374.1 s |

The rule was tuned at 5000 and 10000 nodes on other nonces; 7500 and 15000 nodes were never used for
tuning. alize used 13 %, 19 %, 24 % and 36 % of the 5T fuel at 5000, 7500, 10000 and 15000 nodes, and
0.3 GB, 0.7 GB, 1.3 GB and 2.9 GB of memory (the same memory as autan).

Identity with autan: 56 of 56 paired runs returned the same solution, with fuel within 0.001 % (null
hyperparameters on 600, 700, 800, 900, 1000, 2000, 3000, 400, 1500, 2500 and 4000 nodes, `band_bar` on 2000
and 3000 nodes, and `{"generic_defaults": false}` on 5000 nodes).

`band_bar` at 5000 and 10000 nodes, with two hypothetical lines per size chosen before the runs, 24 nonces,
`{"band_bar": L + 1500}`. The long schedule is autan with
`{"allow_swap3":true,"decomp_target_size":200,"granularity":30,"granularity2":40,"decomp_nb_phases":8}`.

| Size and hypothetical line L | autan, null | autan, long schedule | alize, null | alize, `band_bar` |
|---|---|---|---|---|
| 5000 nodes, L = 104000 | 5 of 24 at or above L, 107.9 s | 17 of 24, 356.7 s | 7 of 24, 105.0 s | 17 of 24, 160.8 s |
| 5000 nodes, L = 109000 | 2 of 24, 107.9 s | 7 of 24, 356.7 s | 2 of 24, 105.0 s | 8 of 24, 118.6 s |
| 10000 nodes, L = 75000 | 12 of 24, 246.9 s | 20 of 24, 774.2 s | 16 of 24, 211.9 s | 20 of 24, 204.1 s |
| 10000 nodes, L = 80000 | 4 of 24, 246.9 s | 16 of 24, 774.2 s | 7 of 24, 211.9 s | 14 of 24, 237.7 s |

Times are mean CPU per nonce. At 10000 nodes the long schedule ran out of fuel on 24 of 24 nonces and
alize on none (62 % of the fuel at most). On the last row, two nonces that the long schedule brought above
the line were stopped early by alize. `band_bar` on 1500, 2500 and 4000 nodes: 12 of 12 runs valid, 6
stopped early and 6 reached the value passed; this was a check of behaviour, not a measure.

## References and Acknowledgments

Hybrid genetic search for vehicle routing with capacity and time window constraints, based on the method and
open-source implementation of Thibaut Vidal. Deterministic and anytime; `{}` selects the intended defaults.

### Code References

- hgs_epure_pierre (c002_a126, FP Labs): the whole engine, including the decomposition phases and the band
  and triage controls that alize sets.
- The hgs_epure line of FP Labs (hgs_kairos c002_a117, hgs_epure c002_a120, hgs_epure_bois c002_a124) that
  hgs_epure_pierre continues.
- autan (c002_a133, same submitter): hgs_epure_pierre with defaults for 2000 and 3000 nodes; alize adds the
  rule for the sizes without defaults in `params.rs`.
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
