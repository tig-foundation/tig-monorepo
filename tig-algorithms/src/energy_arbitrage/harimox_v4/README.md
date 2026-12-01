# TIG Code Submission

## Submission Details

* **Challenge Name:** energy_arbitrage
* **Algorithm Name:** harimox_v4
* **Copyright:** 2026 tilk
* **Identity of Submitter:** tilk
* **Identity of Creator of Algorithmic Method:** null
* **Unique Algorithm Identifier (UAI):** null

## Target Tracks & Recommended Hyperparameters

| Track | Fuel | Hyperparameters |
|---|---|---|
| s=baseline | 5T | `null` |
| s=congested | 5T | `null` |
| s=multiday | 5T | `null` |
| s=dense | 5T | `null` |
| s=capstone | 5T | `{"target_quality": T}` |

The value-table tracks use fixed planning settings. On capstone, set T to the
lowest value of `qualifier_qualities_by_track["s=capstone"]` in
`/get-challenges` divided by 1e6. Block 1451124 gives 3.828038.
The default is 3.85. The stop margin is 1.0 below T, with reduced planning
effort farther from T. Update T when the line moves by more than 0.1.
A stale target can lower output quality near the current line or waste work
on instances far from the line. Send 0 to disable target-based stopping and
reduced planning effort. The other harimox_v2 capstone settings still apply.

## Method

Baseline, congested, multiday and dense plan battery dispatch from expected
storage values and network limits. Capstone uses the harimox_v2 planning
policy. Each track reuses network flow calculations across planning steps.

## Results

With default settings and 5T fuel, the official runtime and verifier
scored 96 matched inputs per track against linepulse (c008_a058).
The counts compare verified scores on individual inputs.

| Track | Higher | Equal | Lower |
|---|---:|---:|---:|
| Baseline | 74 | 0 | 22 |
| Congested | 71 | 0 | 25 |
| Multiday | 76 | 2 | 18 |
| Dense | 79 | 1 | 16 |
| Capstone | 67 | 0 | 29 |

## References and Acknowledgments

- linepulse (c008_a058), Iain Jackson: stochastic value-table and dispatch
  engine, including congestion repricing, step dispatch and endgame planning.
  Copyright remains with Iain Jackson.
- gridflow and peakshift (c008_a052, c008_a053), NVX: techniques credited by
  linepulse for storage value and dispatch under line limits.
- harimox_v2 (c008_a059), tilk: capstone policy derived from voltpath
  (c008_a055), NVX. Voltpath copyright remains with NVX.
- TIG Foundation: energy_v1 capstone baseline, price model and network model
  in tig-challenges/src/energy_arbitrage.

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
