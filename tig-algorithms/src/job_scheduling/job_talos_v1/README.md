# TIG Code Submission

## Submission Details

* **Challenge Name:** job_scheduling
* **Algorithm Name:** job_talos_v1
* **Copyright:** 2026 zhenglcc for the modifications. FP Labs and other upstream copyrights are retained.
* **Identity of Submitter:** zhenglcc
* **Identity of Creator of Algorithmic Method:** null
* **Unique Algorithm Identifier (UAI):** null

## Usage

Job Talos v1 supports all five n=50 job_scheduling tracks. Use 5 trillion Fuel (5000000000000) and HP `{}` to load the track defaults. Set an individual key at the top level to override it. Omitted keys retain their defaults.

For example, set `{"fh_extra_rescue_quality":0}` to disable the extra T5 rescue window.

## Hyperparameters

| Track | Key | Default | Effect |
| --- | --- | --- | --- |
| T1 Job Shop | `js_probe_start` | `true` | Try short searches to select a starting schedule. Use `false` to skip this step. |
| T2 Flow Shop | `fl_active_bidirectional` | `1` | Use forward and reverse active dispatch seeds. Set to `0` to disable the extra seeds. |
| T3 Hybrid Flow Shop | `hy_pool_tail_g` | `8` | Fuel budget in billions (1–8) for the optional final repair. Set to `0` to disable it. |
| T4 Flexible Job Shop Medium | `fm_pool_hall` | `1` | Check the joint capacity of overlapping machine pools. Set to `0` to use the existing capacity checks. |
| T5 Flexible Job Shop High | `fh_extra_rescue_quality` | `84150` | Upper score bound of the additional rescue window. Set to `0` to disable this window. |

## References and Acknowledgments

### 1. Academic Papers

- **T1 critical-block search.** The tabu search retains the N5-style neighborhood from `ember_pinatubo`. E. Nowicki and C. Smutnicki (1996), *A Fast Taboo Search Algorithm for the Job Shop Problem*, Management Science. [DOI 10.1287/mnsc.42.6.797](https://doi.org/10.1287/mnsc.42.6.797)
- **T2 initial job sequences.** The permutation flow-shop branch retains NEH insertion from `ember_pinatubo`. M. Nawaz, E. E. Enscore Jr., and I. Ham (1983), *A Heuristic Algorithm for the m-Machine, n-Job Flow-Shop Sequencing Problem*, Omega. [DOI 10.1016/0305-0483(83)90088-9](https://doi.org/10.1016/0305-0483%2883%2990088-9)
- **T2 active scheduling.** The extra starting schedules apply the Giffler–Thompson conflict-set rule with solver-specific priorities in forward and reverse time. B. Giffler and G. L. Thompson (1960), *Algorithms for Solving Production-Scheduling Problems*, Operations Research. [DOI 10.1287/opre.8.4.487](https://doi.org/10.1287/opre.8.4.487)

### 2. Code References

- The solver combines five track-specific derivatives of FP Labs' `ember_pinatubo` (`c007_a062`). The upstream submission credits TIG's `dispatching_rules` baseline and continues the `ember` series. Its bibliography also covers the inherited Palmer and Campbell–Dudek–Smith ordering rules in T2. [Upstream submission and full references](https://github.com/tig-foundation/tig-monorepo/blob/9ecb91e9184ab066ee24c62cd5061e80ddf827c1/tig-algorithms/src/job_scheduling/ember_pinatubo/README.md)

### 3. Other References

- **Tabu-search background.** F. Glover and M. Laguna (1997), *Tabu Search* (book). [DOI 10.1007/978-1-4615-6089-0](https://doi.org/10.1007/978-1-4615-6089-0)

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
