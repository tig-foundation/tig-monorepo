## Submission Details

* **Challenge Name:** vector_search
* **Algorithm Name:** ucrh_vs_exact
* **Copyright:** 2026 ucrh
* **Identity of Submitter:** ucrh
* **Identity of Creator of Algorithmic Method:** ucrh
* **Unique Algorithm Identifier (UAI):** null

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

## Overview

ucrh_vs_exact — exact 1-NN over FP32 with adaptive tau, FP32 fmaxf, isfinite guards and FP32 fallback. Single-pass early-skip filter plus register-tuned FP32 rerank. Bit-identical indexes to the reference exact baseline, lower fuel on all five tracks.
