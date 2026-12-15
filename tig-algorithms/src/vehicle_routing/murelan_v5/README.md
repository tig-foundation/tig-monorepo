# TIG Code Submission

## Submission Details

* **Challenge Name:** vehicle_routing
* **Algorithm Name:** murelan_v5
* **Copyright:** 2026 tilk
* **Identity of Submitter:** tilk
* **Identity of Creator of Algorithmic Method:** Thibaut Vidal
* **Unique Algorithm Identifier (UAI):** c002_a110

## Target Tracks & Recommended Hyperparameters

| Track | Recommended fuel | Recommended hyperparameters |
|---|---|---|
| n_nodes=600 | 5T | `null` |
| n_nodes=800 | 5T | `null` |
| n_nodes=1000 | 5T | `null` |
| n_nodes=2000 | 5T | `null` |
| n_nodes=3000 | 5T | `null` |

For a longer search on any track, send `{"quality_mode": true}` with 5T fuel.
This boolean defaults to false. True selects a fixed search for the shortest
feasible solution and ignores all other settings, including the qualifying
line. It can take longer even when a solution already qualifies.

Use null for the track defaults. To update the qualifying line send
`{"target_quality": T}` with T between 0 and 1. Use the lowest value in
`qualifier_qualities_by_track[<track>]` from `/get-challenges` divided by 1e6.
Update T when the line moves by more than the stop margin. A stale value
can end search short of the line or give up on a qualifying solution.

| n_nodes | 600 | 800 | 1000 | 2000 | 3000 |
|---|---|---|---|---|---|
| Default target | 0.205633 | 0.195617 | 0.189800 | 0.153568 | 0.137888 |
| Default stop margin | 0.0045 | 0.007 | 0.0011 | 0.005 | 0.001 |
| Stop margin with T | 0.0045 | 0.007 | 0.0011 | 0.0085 | 0.0026 |

The hgs_epure search keys apply. A target alone keeps the track search
settings. Setting `early_stop` to 0 disables target-based stopping, extra
phases and final improvement.

## Method

The solver uses hybrid genetic search across all five tracks. Quality mode allows a longer search.

## References and Acknowledgments

- murelan, murelan_v2, murelan_v3, and murelan_v4, tilk.
- hgs_epure (c002_a120), FP Labs. Donor copyright remains with FP Labs.
- longhaul2 (c002_a136), Beast, for the idea of large-track progress checks.
- topos_vrp (c002_a139), joseph, for the search schedule and master settings at 2000 and 3000 nodes.
- Vadseth, Andersson, Cordeau and Stalhane (2026), route modification in
  solution pools, Journal of Heuristics 32, 13. doi:10.1007/s10732-026-09583-8.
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
