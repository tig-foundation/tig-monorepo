# TIG Code Submission

## Submission Details

* **Challenge Name:** hypergraph
* **Algorithm Name:** cypher_freud
* **Copyright:** 2026 Rootz (base algorithm `sigma_freud_v13`); local modifications 2026
* **Identity of Submitter:** FiveStacks
* **Identity of Creator of Algorithmic Method:** Rootz (`sigma_freud_v13`, on-chain `c005_a043`)
* **Unique Algorithm Identifier (UAI):** null

## Base algorithm and credit

This entry is derived from **`sigma_freud_v13` by Rootz**. The solver architecture,
the device kernels, the refinement chain and the elite-voting / label-propagation
stages are the original author's work and are credited to Rootz without reservation.

The change made in this entry is a **configuration default**, documented below.

## Additional Details

The refinement budget default was raised from a per-track 22,000–50,000 rounds to
**500,000 rounds on every track**. This is the only functional change.

Measured effect (verifier-scored, identical instance/nonce/runtime, fuel reported
beside quality):

| configuration | quality (n_h_edges=10000, nonce 1) | fuel consumed |
| --- | --- | --- |
| previous default (50,000) | 274,379 | 570,033,409 |
| **new default (500,000)** | **277,307** | **1,676,165,673** |

Differential probe confirming the parameter reaches the solve: `effort=0` → 249,293.

## Target Tracks & Recommended Hyperparameters

| Track | Recommended Fuel | Recommended HP |
| --- | --- | --- |
| n_h_edges=10000 | 5T | `{}` |
| n_h_edges=20000 | 5T | `{}` |
| n_h_edges=50000 | 5T | `{}` |
| n_h_edges=100000 | 5T | `{}` |
| n_h_edges=200000 | 5T | `{}` |

> `{}` selects the per-track defaults, which are the intended operating point.
> Every hyperparameter listed by `help()` overrides its default; a missing,
> non-integer or out-of-range value takes the default.
>
> `effort` (0 to 5, default **5**) selects a per-track preset; `refinement`
> (50 to 20000000) overrides the preset's refinement rounds. The per-track default
> refinement is now **2000000** (raised from 500000 after a measured +2,260 on the
> 50k track, replicated across 6 nonces: 6/6 wins, mean +3,885, floor +2,761).
> `ils_iterations` (0–500, default 6) was measured
> to be inert on quality and is left at its default.

The engine is anytime and deterministic: a feasible partition is saved as soon as
one exists, and a saved solution is only ever replaced by a feasible better one.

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
