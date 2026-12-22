# TIG Code Submission

## Submission Details

* **Challenge Name:** vehicle_routing
* **Algorithm Name:** murelan_v6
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
| Default stop margin | 0.0014 | 0.0009 | 0.0007 | 0.0022 | 0.0009 |
| Stop margin with T | 0.0018 | 0.004 | 0.0009 | 0.0085 | 0.0026 |

The hgs_epure search keys apply. A target alone keeps the track search
settings. Setting `early_stop` to 0 disables target-based stopping, extra
phases and final improvement.

## Method

The solver uses hybrid genetic search on all five tracks. It combines compatible routes from several feasible solutions and prioritizes customers with few placement options during repair. The default search saves a feasible solution before trying to improve its margin above the qualifying line. This extra search stops when progress stalls or the margin is sufficient. A supplied target uses the track stop margin without this extra search. At 600, 800 and 1000 nodes the solver also retries close misses with overlapping groups of routes. Quality mode allows a longer search.

## References and Acknowledgments

- murelan, murelan_v2, murelan_v3, murelan_v4, and murelan_v5, tilk.
- hgs_epure (c002_a120), FP Labs. Donor copyright remains with FP Labs.
- longhaul2 (c002_a136), Beast, for the idea of large-track progress checks.
- topos_vrp (c002_a139), joseph, for the search schedule and master settings at 2000 and 3000 nodes.
- Thompson and Psaraftis, Cyclic Transfer Algorithm for Multivehicle Routing
  and Scheduling Problems, Operations Research 41(5), 935-946 (1993).
- Vadseth, Andersson, Cordeau and Stalhane (2026), route modification in
  solution pools, Journal of Heuristics 32, 13. doi:10.1007/s10732-026-09583-8.
- Pisinger and Ropke, A general heuristic for vehicle routing problems,
  regret insertion.
- Kerscher and Minner, Decompose-route-improve framework for solving
  large-scale vehicle routing problems with time windows, doi:10.1016/j.tre.2025.104409.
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
