# TIG Code Submission

## Submission Details

* **Challenge Name:** job_scheduling
* **Algorithm Name:** job_talos_v8_3
* **Copyright:** 2026 zhenglcc for the modifications. FP Labs, testing and other upstream copyrights are retained.
* **Identity of Submitter:** zhenglcc
* **Identity of Creator of Algorithmic Method:** null
* **Unique Algorithm Identifier (UAI):** null

## Usage

Job Talos v8.3 schedules 50 jobs on each of the five tracks below. The solver chooses a profile from the instance and keeps the best feasible makespan it finds. Use Fuel `5000000000000` and hyperparameters `{}` to run the defaults. Pass a flat JSON object to override individual keys. For example, `{"hy_pool_tail_g":0}` disables the optional final repair on T3.

With the matching official runtime, set `SETTINGS` to the benchmark settings JSON, `SEED` to its random hash and `NONCE` to a valid nonce. Use the shared library for the host architecture.

```sh
mkdir -p out
tig-runtime "$SETTINGS" "$SEED" "$NONCE" ./job_talos_v8_3.so --fuel 5000000000000 --hyperparameters '{}' --output out
tig-verifier "$SETTINGS" "$SEED" "$NONCE" "out/$NONCE.json"
```

## Selected hyperparameters

| Track | Key | Default | Effect |
|---|---|---|---|
| T1 `n=50,s=job_shop` | `js_probe_start` | `true` | Compare short search runs to choose a starting order. Set to `false` to skip the probe. |
| T2 `n=50,s=flow_shop` | `fl_active_bidirectional` | `1` | Add forward and reverse active schedules as seeds. Set to `0` to omit them. |
| T2 | `fl_tabu_at` | `41500` | Set the score around which to try additional tabu repair. Set to `0` to disable that repair. |
| T3 `n=50,s=hybrid_flow_shop` | `hy_pool_tail_g` | `8` | Allow 1 to 8 billion Fuel for a final repair on eligible instances. Use `0` to disable it. |
| T4 `n=50,s=fjsp_medium` | `fs_med` | `880` | Set the medium search scale. After seeding, the main search uses the nearest integer to 0.917 times this value, or 807 by default. |
| T4 | `fm_pool_hall` | `1` | Check joint capacity across overlapping machine pools. Set to `0` to skip this additional bound. |
| T5 `n=50,s=fjsp_high` | `fh_dispatch` | `1` | Use the high-flexibility dispatch solver. Set to `0` to use the alternative pool search. |

On T3, the solver applies machine penalties and route preferences only when it also has job biases. Without job biases, it constructs the schedule directly with or without a target makespan.

On T4, the search evaluates insertions and machine exchanges on an incremental schedule graph. The forward and reverse passes update the schedule labels in place. The shorter post-seeding search leaves the initial pool construction intact and can change which moves the solver reaches. T1 checks schedules with machine-indexed processing times. T5 reflects operations with the precomputed duration table for the source direction.

## References and Acknowledgments

### 1. Academic Papers

- **T1 critical-block search.** The tabu search retains the N5-style neighborhood from `ember_pinatubo`. E. Nowicki and C. Smutnicki (1996), *A Fast Taboo Search Algorithm for the Job Shop Problem*, Management Science. [DOI 10.1287/mnsc.42.6.797](https://doi.org/10.1287/mnsc.42.6.797)
- **T2 initial job sequences.** The permutation flow-shop branch retains NEH insertion from `ember_pinatubo`. M. Nawaz, E. E. Enscore Jr., and I. Ham (1983), *A Heuristic Algorithm for the m-Machine, n-Job Flow-Shop Sequencing Problem*, Omega. [DOI 10.1016/0305-0483(83)90088-9](https://doi.org/10.1016/0305-0483%2883%2990088-9)
- **T2 active scheduling.** The extra starting schedules apply the Giffler–Thompson conflict-set rule with solver-specific priorities in forward and reverse time. B. Giffler and G. L. Thompson (1960), *Algorithms for Solving Production-Scheduling Problems*, Operations Research. [DOI 10.1287/opre.8.4.487](https://doi.org/10.1287/opre.8.4.487)

### 2. Code References

- The solver combines five track-specific derivatives of FP Labs' `ember_pinatubo` (`c007_a062`). The upstream submission credits TIG's `dispatching_rules` baseline and continues the `ember` series. Its bibliography also covers the inherited Palmer and Campbell–Dudek–Smith ordering rules in T2. [Upstream submission and full references](https://github.com/tig-foundation/tig-monorepo/blob/9ecb91e9184ab066ee24c62cd5061e80ddf827c1/tig-algorithms/src/job_scheduling/ember_pinatubo/README.md)

- This version builds on zhenglcc’s `job_talos_v1` (2026) and subsequent Job Talos revisions. The job shop exchange search, high-flexibility beam dispatch and supporting schedule graph adapt code from testing’s [`krakatoa_talos`](https://github.com/tig-foundation/tig-monorepo/tree/f16c0d8fd15172f33a8e1514c899ed1a93fd7f91/tig-algorithms/src/job_scheduling/krakatoa_talos) (2026). Upstream copyrights and licenses are retained.
- The idea of reversing time in the flow-shop search was informed by tilk’s [`lodunek_v4`](https://github.com/tig-foundation/tig-monorepo/tree/7e753c3e54ee08dba8f935710507fc5389588ea4/tig-algorithms/src/job_scheduling/lodunek_v4). The solver implements this idea in the Job Talos flow-shop search.

### 3. Other References

- **Tabu-search background.** F. Glover and M. Laguna (1997), *Tabu Search* (book). [DOI 10.1007/978-1-4615-6089-0](https://doi.org/10.1007/978-1-4615-6089-0)
- The modifications were developed with the assistance of Talos.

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
