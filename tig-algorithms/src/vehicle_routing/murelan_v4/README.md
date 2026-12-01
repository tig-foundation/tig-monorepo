# TIG Code Submission

## Submission Details

* **Challenge Name:** vehicle_routing
* **Algorithm Name:** murelan_v4
* **Copyright:** 2026 tilk
* **Identity of Submitter:** tilk
* **Identity of Creator of Algorithmic Method:** Thibaut Vidal
* **Unique Algorithm Identifier (UAI):** c002_a110

## Target Tracks & Recommended Hyperparameters

| Track | Recommended solver | Fuel | Settings for murelan_v4 |
|---|---|---:|---|
| n_nodes=600 | murelan_v4 | 5T | `{"target_quality": T}` |
| n_nodes=800 | murelan_v4 | 5T | `{"target_quality": T}` |
| n_nodes=1000 | murelan_v4 | 5T | `{"target_quality": T}` |
| n_nodes=2000 | Murelan (c002_a123) | | |
| n_nodes=3000 | Murelan (c002_a123) | | |

For murelan_v4 compatibility runs at 2000 or 3000 nodes, the tested search settings at 5T are `{"target_quality": T, "allow_swap3": true, "decomp_nb_phases": 4, "decomp_target_size": 200, "granularity": 30, "granularity2": 40}`.

`target_quality` is the qualifying quality as a fraction. Use the lowest value in
`qualifier_qualities_by_track[<track>]` in `/get-challenges` divided by 1e6.
Update T when it is more than 0.003 from the line. A stale target can shorten
search below the line or spend extra search reaching a higher quality.

| n_nodes | 600 | 800 | 1000 | 2000 | 3000 |
|---|---|---|---|---|---|
| Default target | 0.2048 | 0.1917 | 0.1829 | 0.1495 | 0.1371 |
| Stop margin with recommended settings | 0.0045 | 0.0045 | 0.0045 | 0.006 | 0.0045 |

Defaults use the lines at block 1451124 plus about 0.0015. Without a numeric
target, the stop margin is 0.002 on the three smaller tracks (0.0035 with
other search settings) and stays as listed on 2000 and 3000.
`early_stop` set to 0 disables target-based stopping. Missing values use the
defaults. The hgs_epure search keys still apply.

## Method

murelan_v4 builds on murelan_v3. It reduces distance preparation and the work
required to track feasible improvements during decomposed search. On the two
larger tracks it can finish within a phase after finding a solution above
the target plus the stop margin. The smaller tracks also stop when the target
is out of reach. Search and solution reporting are deterministic.

## References and Acknowledgments

- murelan, murelan_v2, and murelan_v3, tilk.
- hgs_epure (c002_a120), FP Labs. Donor copyright remains with FP Labs.
- TIG vehicle_routing baseline in baselines/solomon.rs.
- Vidal et al., Hybrid genetic search for vehicle routing with time windows,
  Computers & Operations Research 40(1), 475-489 (2013).
- Vidal, Hybrid genetic search for the CVRP, Computers & Operations Research
  140, 105643 (2022).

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
