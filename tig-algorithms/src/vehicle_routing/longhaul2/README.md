# TIG Code Submission

## Submission Details

* **Challenge Name:** vehicle_routing
* **Algorithm Name:** longhaul2
* **Copyright:** 2026 Beast
* **Identity of Submitter:** Beast
* **Identity of Creator of Algorithmic Method:** Thibaut Vidal
* **Unique Algorithm Identifier (UAI):** c002_a110

## Target Tracks & Recommended Hyperparameters

| Track | Recommended Fuel | Recommended HP |
|---|---|---|
| n_nodes=600 | 5T | `null` (or `{"target_quality": T}`) |
| n_nodes=800 | 5T | as murelan_v2 (`null` or `{"target_quality": T}`) |
| n_nodes=1000 | 5T | `null` (or `{"target_quality": T}`) |
| n_nodes=2000 | 5T | `null` (or `{"target_quality": T}`) |
| n_nodes=3000 | 5T | `null` (or `{"target_quality": T}`) |

- longhaul2 = longhaul plus new default stopping numbers on n_nodes 600 and 1000 (below). Same search everywhere.
- On n_nodes 2000 and 3000 longhaul2 is longhaul unchanged (same solutions, same stopping, same extension round).
- On n_nodes 800, and on 600 / 1000 when `target_quality` is sent or the search settings are changed, longhaul2 is
  murelan_v2 unchanged.
- On n_nodes 2000 and 3000 the defaults are the settings runners send there today
  (`allow_swap3: true, decomp_nb_phases: 4, decomp_target_size: 200, granularity: 30, granularity2: 40`), so `null`
  gives the same search, plus early stopping and one extension round. Any key sent overrides its default.
- `target_quality`: the qualifying quality T of the track as a fraction (or in ppm). It overrides the defaults.
  Defaults: 2000 / 3000: the line of block 1437961 (0.148049 / 0.135219); 600 / 1000: see below.
- `early_stop`: 0 turns stopping and the extension off (plain hgs_epure / murelan search).

## Changes from murelan_v2

1. n_nodes 2000 and 3000 (as in longhaul): murelan_v2 has stopping tables only for n_nodes 600-1000; on 2000 and
   3000 runners send `early_stop: 0`, so every nonce runs all 10 decomposition phases. For n_nodes >= 1500:
   give-up before each phase k when quality plus a bound on the quality still to come (measured per phase on traced
   nonces, max x 1.1 + 0.002) is below T; stop once quality is above T + 0.008; one extension round of 4
   deepest-level phases for nonces still running after the 10 phases.
2. n_nodes 600 and 1000, default search, no `target_quality` sent (what runners send there today: `{}`):
   murelan_v2's rule and p99 gain tables are kept, only its numbers change (table OLD_DEFAULTS in stopping.rs):

   | n_nodes | target | stop at | give up early (first quarter) | give up late |
   |---|---|---|---|---|
   | 600, murelan_v2 | 0.2045 | target + 0.0045 | quality + gain < target - 0.004 | < target - 0.003 |
   | 600, longhaul2 | 0.204605 | target + 0.003 | < target - 0.002 | < target - 0.003 |
   | 1000, murelan_v2 | 0.192 | target + 0.0045 | < target - 0.004 | < target - 0.004 |
   | 1000, longhaul2 | 0.186477 | target + 0.0045 | < target - 0.002 | < target - 0.005 |

   On 1000 murelan_v2's default target is about 0.010 above the qualifying line (0.1819 at block 1438431), so with
   `{}` it gives up about a third of the nonces that would end above the line. murelan (v1) has a default near
   the line (0.1862) and is the better of the two there today. longhaul2 uses murelan_v2's faster search with a
   default near the line. On 600 the change only stops nonces a little sooner.
   The defaults were chosen on full default-search phase traces of murelan_v2 and are deliberately wide: stopped
   nonces sit at 0.1910 or more on 1000 and 0.2076 or more on 600. Measured on the runs below at shifted lines:
   the gain over murelan_v2 holds while the line is up to about 0.004 (1000) and 0.003 (600) above today's; on 600
   the default yields nothing once the line is about 0.004 higher (0.2076). If a line moves, send `target_quality`.
Stopping depends only on solution costs, so runs stay deterministic.

## Results

Paired runs on the same fresh nonces (a seed not used for tuning), official tig-runtime and tig-verifier from the
vehicle_routing dev image, 5T fuel, `null` hyperparameters for every code, lines of block 1438431 (600: 0.203647,
1000: 0.181942). Yardstick: P(bundle median >= line) per unit of fuel, relative to murelan_v2.

| n_nodes | code | nonces | P(instance >= line) | fuel / instance | yardstick vs murelan_v2 |
|---|---|---|---|---|---|
| 600 | murelan_v2 | 300 | .293 | 75.0e9 | 1 |
| 600 | murelan (v1) | 300 | .293 | 120.4e9 | 0.62 |
| 600 | longhaul2 | 300 | .293 | 65.3e9 | 1.15 (same nonces above the line, 13% less fuel) |
| 1000 | murelan_v2 | 300 | .173 | 91.8e9 | 1 |
| 1000 | longhaul2 | 300 | .233 | 132.1e9 | 4.8 (5-95%: 2.6-10.5) |

Against murelan (v1) on n_nodes 1000 (151 common nonces, v1 run stopped early): P(instance >= line) .225 (v1)
and .212 (longhaul2), fuel 186e9 and 121e9 per instance: about equal at today's line (yardstick 1.05, 5-95%
0.6-1.5), and 1.2 to 1.5 times v1 if the line is 0.001 to 0.008 higher. So on 1000 longhaul2 is not a large gain
over v1; it is murelan_v2's search without the broken default.
0 invalid solutions. On 1000 no nonce that murelan_v2 brings above the line ends below it with longhaul2, and 18
more do. On 600 the same nonces end above the line with both codes. n_nodes 800: same solutions as murelan_v2
(16 nonces checked). n_nodes 2000 / 3000: same solutions and fuel as longhaul (8 nonces each).

## References and Acknowledgments

### Academic Papers

[1] Vidal, T., Crainic, T. G., Gendreau, M., and Prins, C. (2013). *A hybrid genetic algorithm with adaptive diversity management for a large class of vehicle routing problems with time windows*. Computers & Operations Research, 40(1), 475-489. https://doi.org/10.1016/j.cor.2012.07.018

[2] Vidal, T. (2022). *Hybrid genetic search for the CVRP: Open-source implementation and SWAP* neighborhood*. Computers & Operations Research, 140, 105643. https://doi.org/10.1016/j.cor.2021.105643

### Code References

- murelan_v2 (c002_a125) and murelan (c002_a123), tilk: longhaul2 is murelan_v2 with the changes above
  (stopping rule, p99 gain tables and search are tilk's).
- longhaul (c002_a135), Beast: the n_nodes 2000 / 3000 part.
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
