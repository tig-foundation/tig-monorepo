# TIG Code Submission

## Submission Details

* **Challenge Name:** vehicle_routing
* **Algorithm Name:** route_lumen
* **Copyright:** 2026 lumen
* **Identity of Submitter:** lumen
* **Identity of Creator of Algorithmic Method:** Thibaut Vidal
* **Unique Algorithm Identifier (UAI):** c002_a110

## Supported Tracks and Hyperparameters

One code for every active track; the settings are chosen from the number of nodes.

| Track | Recommended hyperparameters |
|---|---|
| n_nodes=600 | `{"target": <quality to reach>}` |
| n_nodes=800 | `{"target": <quality to reach>}` |
| n_nodes=1000 | `{"target": <quality to reach>}` |
| n_nodes=2000 | `{"target": <quality to reach>}` |
| n_nodes=3000 | `{"target": <quality to reach>}` |

`null` or `{}` uses the built-in default targets (202533, 189833, 181624, 151171, 138407). Pass your own
`target` to change them.

| HP | Value | Effect |
|---|---|---|
| `target` | quality per million, e.g. `202283` | the quality a nonce has to reach; the run ends there |
| `above` | quality per million (default 0) | run on until `target + above` |
| `stop` | 0 | turn the stop rule off: every phase runs on every nonce |

Recommended fuel: 5T on every track. A run ends by itself; the longest ones measured use about 1.1T (600), 1.1T (800),
1.5T (1000), 3.4T (2000) and 4.2T (3000). If a run reaches the cap, the best plan saved up to then stands.

## Method

Deterministic for a given seed; no clocks or threads.

1. *Whole-instance search.* A hybrid genetic search: offspring are made by exchanging runs of routes between two
   parents and improved by a granular local search (relocations of one or two stops, swaps, reversals, exchanges of route ends and exchanges with chosen
   partners) that prices capacity and time-window excess with penalties, adapted to the share of offspring
   without excess. Infeasible offspring get a repaired copy.
2. *Phases.* Routes are ordered by angle and cut into groups of neighbouring routes; each group is searched as
   a smaller instance of its own and the joined plan goes back into the whole-instance population. The effort
   per group grows in three tiers; in the later tiers the group's current routes join its population late.
3. *Stop rule.* A run ends the moment its plan reaches the target, also in the middle of a phase. After the
   fresh plans, after the whole-instance search and after every phase it is given up when its quality plus the
   gain that usually remains from that point is under the target. Plans that are still close to the target
   after the last phase get further phases at the last tier's effort.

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
