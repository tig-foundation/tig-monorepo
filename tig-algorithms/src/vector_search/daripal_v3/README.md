# TIG Code Submission

## Submission Details

* **Challenge Name:** vector_search
* **Algorithm Name:** daripal_v3
* **Copyright:** 2026 tilk
* **Identity of Submitter:** tilk
* **Identity of Creator of Algorithmic Method:** Rootz
* **Unique Algorithm Identifier (UAI):** null

## Target Tracks & Recommended Hyperparameters

| Track | Fuel | Recommended JSON | Default strategy |
|---|---:|---|---|
| n_queries=7000 | 5T | `null` | throughput |
| n_queries=9000 | 5T | `null` | conservative |
| n_queries=11000 | 5T | `null` | throughput |
| n_queries=13000 | 5T | `null` | throughput |
| n_queries=15000 | 5T | `null` | throughput |

Omit the parameters or send `null` or `{}` to select the strategy by query count.
The only optional key is `strategy`. Send `{"strategy":"conservative"}` for a wider
stop margin or `{"strategy":"throughput"}` to favor earlier returns. Both settings
use the same decisions at 11000 and 15000 queries. The routing and quality
parameters from daripal_v2 no longer apply.

The GPU must support at least 64 KiB of shared memory per block, including
opt-in memory. The solver selects the amount automatically.

## Method

Daripal v3 checks progress during the search and returns an active partial
answer when it estimates that reaching the qualifying line is unlikely.
Otherwise it continues the search in the same deterministic order. Early
returns can reduce individual scores and cost qualifying bundles, particularly
when two middle scores determine the median.

## Results

The official runtime and verifier measured these strategies against daripal
with `null` and 5T fuel. The test build used `{"strategy":"conservative"}` at
9000 queries and `{}` elsewhere. These measurements precede the change to
automatic strategy selection.

| Metric | 7000 | 9000 | 11000 | 13000 | 15000 |
|---|---:|---:|---:|---:|---:|
| Quality wins/ties/losses | 0/15/33 | 0/18/30 | 0/20/28 | 0/13/35 | 0/7/41 |
| Qualifying line (ppm) | 71846 | 73755 | 75167 | 76491 | 77593 |
| Qualifying bundles retained | 99.95% | 100% | 100% | 100% | 100% |
| Timed nonce pairs | 32 | 24 | 24 | 32 | 24 |
| Runtime plus verification relative to daripal | 99.33% | 98.53% | 97.87% | 97.78% | 93.69% |
| Estimated qualifiers per compute relative to daripal | 100.62% | 101.50% | 102.18% | 102.27% | 106.73% |

The estimate divides the qualifying bundle ratio across all bundle-sized
subsets of 48 matched quality inputs per track by the time ratio on a separate
panel. Only the 15000-query time ratio had a 99% interval entirely below
parity. Changes in the qualifying line can change the tradeoff.

## References and Acknowledgments

### 1. Academic Papers
- J. Johnson, M. Douze, H. Jegou, "Billion-scale similarity search with GPUs", IEEE Transactions on Big Data, 2019.

### 2. Code References
- daripal_v2 and daripal (c004_a111) by tilk contributed the scan and exact rescan.
- daripal_ptx_v2 (c004_a112) by ubelai contributed the immediate WMMA load offsets used in the dynamic scan. Copyright remains with ubelai.
- there_v11 (c004_a107) by Rootz contributed packing, exact distance, reranking and screening. Copyright remains with Rootz.
- tig-challenges/src/vector_search/mod.rs supplies distance calculation and quality rounding.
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
