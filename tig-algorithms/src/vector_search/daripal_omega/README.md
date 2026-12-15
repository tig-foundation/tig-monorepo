# TIG Code Submission

## Submission Details

* **Challenge Name:** vector_search
* **Algorithm Name:** daripal_omega
* **Copyright:** 2026 ubelai
* **Identity of Submitter:** ubelai
* **Identity of Creator of Algorithmic Method:** null
* **Unique Algorithm Identifier (UAI):** null

## Target Tracks & Recommended Hyperparameters

| Track | Fuel | Recommended JSON |
|---|---:|---|
| n_queries=7000 | 5T | `null` |
| n_queries=9000 | 5T | `null` |
| n_queries=11000 | 5T | `null` |
| n_queries=13000 | 5T | `null` |
| n_queries=15000 | 5T | `null` |

`null` and `{}` run 100% exact 1-NN search across all 5 tracks with zero quality drop.

## Method Overview

`daripal_omega` is an exact GPU 1-NN `vector_search` solver with hybrid shared-memory layout dispatch (`LD=16` compact `64 KB` SMEM on `nq <= 11000`, bank-conflict-free `LD=24` `96 KB` SMEM on `nq > 11000`), `sm_70`-compatible immediate-offset PTX `wmma.load.b.sync.aligned.col.m32n8k16.shared.f16` with double-buffered `b0/b1` pipeline, `lop3.b32` + `set.gt.u32.f16x2` top-2 selection, and zero-spill inline shared-memory stores (`0B` stack/spill).

### Code References
- `daripal` (`c004_a111`) and `daripal_v2` (`c004_a113`) by tilk; `there_v11` (`c004_a107`) by Rootz.
- J. Johnson, M. Douze, and H. Jegou, "Billion-scale similarity search with GPUs," IEEE Transactions on Big Data, 2019.
- NVIDIA CUDA C++ Programming Guide, WMMA API.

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
