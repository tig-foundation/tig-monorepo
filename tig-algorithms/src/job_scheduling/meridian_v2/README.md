# TIG Code Submission

## Submission Details

* **Challenge Name:** job_scheduling
* **Algorithm Name:** meridian_v2
* **Copyright:** 2026 Daniil Demin
* **Identity of Submitter:** Daniil Demin
* **Identity of Creator of Algorithmic Method:** null
* **Unique Algorithm Identifier (UAI):** null

## Target Tracks & Recommended Hyperparameters

| Track | Recommended Fuel | Recommended HP |
|-------|------------------|----------------|
| n=50,s=flow_shop        | 5T | `{}` |
| n=50,s=job_shop         | 5T | `{}` |
| n=50,s=hybrid_flow_shop | 5T | `{}` |
| n=50,s=fjsp_medium      | 5T | `{}` |
| n=50,s=fjsp_high        | 5T | `{}` |

`{}` selects the per-track defaults, which are the intended operating point. The solver is deterministic, CPU-only, requires no external assets or dependencies beyond the standard `tig-algorithms` crate, and checkpoints valid improving schedules continuously so early fuel exhaustion always leaves a valid scoreable incumbent.

## Overview of Method

`meridian_v2` is a track-specialized, incremental disjunctive-graph scheduler built on a shared 32-byte operation node layout with Pearce–Kelly dynamic topological ordering and position-indexed bitset head/tail propagation (`graph.rs`):

1. **Lower Bounds & Scoreable Floor (`mod.rs`, `construct.rs`):** Computes exact single-machine Jackson bounds on forced operations and a Lagrangian machine-price relaxation for flexible routing, then immediately runs the effort-0 dispatch baseline to guarantee a valid, cutoff-passing first checkpoint.
2. **Flow Shop (`flow.rs`):** Combines multi-start NEH (total-work, Kalczyński–Kamburowski, Palmer, Johnson, and bottleneck orders) using exact Taillard insertion with an event-driven 64-bit bitset calendar decoder, Ruiz–Stützle Iterated Greedy + single-pass exhaustive insertion local search, bidirectional non-permutation dispatch seeds for reentrant machines, and disjunctive-graph Carlier single-machine + N5/N7 polish.
3. **Job Shop (`jssp.rs`, `sbp.rs`):** Pairs bidirectional bottleneck-aware Giffler–Thompson dispatch and exact Carlier (`1|r_j,q_j|C_max`) Shifting Bottleneck seeds with a zero-noise single-path Nowicki–Smutnicki N5 engine backed by a flat triangular tabu table, surgical Balas–Vazacopoulos N7 bursts, i-TSAB second-best elite branching, critical-path relinking, and Carlier incumbent reoptimization.
4. **Hybrid Flow Shop & Flexible Job Shop (`fjsp.rs`, `construct.rs`):** Integrates event-driven HFS permutation/IG seeds and consensus-guided bidirectional regret/auction pools with a contiguous L1 `Snap` cache for exact O(1)-amortized Mastrolilli–Gambardella `k`-insertion, critical-block adjacent swaps and N6/N7 relocations, incremental 2-way and 3-way work-saving overlapping slot exchanges, parallel segment reinsertion, elite crossover, critical-path relinking, and bottleneck perturbation.

## References and Acknowledgments

### Academic Papers
- Adams, Balas & Zawack, *"The Shifting Bottleneck Procedure for Job Shop Scheduling"*, Management Science 34(3), 1988, DOI: https://doi.org/10.1287/mnsc.34.3.391
- Balas & Vazacopoulos, *"Guided Local Search with Shifting Bottleneck for Job Shop Scheduling"*, Management Science 44(2), 1998, DOI: https://doi.org/10.1287/mnsc.44.2.262
- Carlier, *"The One-Machine Sequencing Problem"*, European Journal of Operational Research 11(1), 1982, DOI: https://doi.org/10.1016/S0377-2217(82)80007-6
- Glover & Laguna, *"Tabu Search"*, Springer, 1997, DOI: https://doi.org/10.1007/978-1-4615-6089-0
- Johnson, *"Optimal Two- and Three-Stage Production Schedules with Setup Times Included"*, Naval Research Logistics Quarterly 1(1), 1954, DOI: https://doi.org/10.1002/nav.3800010110
- Kalczyński & Kamburowski, *"An Improved NEH Heuristic to Minimize Makespan in Permutation Flow Shops"*, Computers & Operations Research 35(9), 2008, DOI: https://doi.org/10.1016/j.cor.2007.01.002
- Mastrolilli & Gambardella, *"Effective Neighborhood Functions for the Flexible Job Shop Problem"*, Journal of Scheduling 3(1), 2000, DOI: https://doi.org/10.1002/(SICI)1099-1425(200001/02)3:1<3::AID-JOS32>3.0.CO;2-Y
- Nawaz, Enscore & Ham, *"A Heuristic Algorithm for the m-Machine, n-Job Flow-Shop Sequencing Problem"*, Omega 11(1), 1983, DOI: https://doi.org/10.1016/0305-0483(83)90088-9
- Nowicki & Smutnicki, *"A Fast Taboo Search Algorithm for the Job Shop Problem"*, Management Science 42(6), 1996, DOI: https://doi.org/10.1287/mnsc.42.6.797
- Nowicki & Smutnicki, *"An Advanced Tabu Search Algorithm for the Job Shop Problem"*, Journal of Scheduling 8(2), 2005, DOI: https://doi.org/10.1007/s10951-005-6364-5
- Palmer, *"Sequencing Jobs Through a Multi-Stage Process in the Minimum Total Time"*, Journal of the Operational Research Society 16(1), 1965, DOI: https://doi.org/10.1057/jors.1965.8
- Pearce & Kelly, *"A Dynamic Topological Sort Algorithm for Directed Acyclic Graphs"*, ACM JEA 11, 2006, DOI: https://doi.org/10.1145/1187436.1210590
- Ruiz & Stützle, *"A Simple and Effective Iterated Greedy Algorithm for the Permutation Flowshop Scheduling Problem"*, EJOR 177(3), 2007, DOI: https://doi.org/10.1016/j.ejor.2005.12.009
- Taillard, *"Some Efficient Heuristic Methods for the Flow Shop Sequencing Problem"*, EJOR 47(1), 1990, DOI: https://doi.org/10.1016/0377-2217(90)90090-X
- Taillard, *"Parallel Taboo Search Techniques for the Job Shop Scheduling Problem"*, ORSA Journal on Computing 6(2), 1994, DOI: https://doi.org/10.1287/ijoc.6.2.108

### Code References
- TIG challenge specification and baseline `dispatching_rules`.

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
