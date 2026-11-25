# Kestrel — TIG Code Submission

## Submission Details

* **Challenge Name:** satisfiability
* **Algorithm Name:** kestrel
* **Copyright:** 2026 Ayrton; upstream copyrights retained (tilk)
* **Identity of Submitter:** Ayrton
* **Identity of Creator of Algorithmic Method:** Ayrton
* **Unique Algorithm Identifier (UAI):** null

## Target Tracks & Recommended Hyperparameters

| Track | Recommended Fuel | Recommended HP |
|---|---|---|
| n_vars=5000,ratio=4267 | 5T | `null` |
| n_vars=7500,ratio=4267 | 5T | `null` |
| n_vars=10000,ratio=4267 | 5T | `null` |
| n_vars=100000,ratio=4150 | 5T | `null` |
| n_vars=100000,ratio=4200 | 5T | `null` |

Pass `null` or `{}` on all five tracks.

## Method

- **T1/T2 (`n_vars=5000/7500, ratio=4267`):** Bethe/SP cluster-complexity screen (`screen.rs`) followed by a bounded hybrid multi-restart pipeline: SSE2 reinforced-SP seeding + lean bitwise probSAT (`192M` flips), SP-marginal-initialized probSAT (`160M` flips with early give-up), and backbone-preserving SP restart (`160M` flips).
- **T3 (`n_vars=10000, ratio=4267`):** Deterministic SP-BCP + CDCL/SLS front-end (`sp_bcp.rs`).
- **T4/T5 (`n_vars=100000, ratio=4150/4200`):** Register-resident SSE2 reinforced survey propagation (`WRITE_X` gating, `refresh=1000`) + lean probSAT, with full `aarch64` scalar fallbacks.

## References and Acknowledgments

- `tekinon` / `tekinon_v2` / `tekinon_v3` (`c001_a135`, `c001_a140`, `c001_a144`), copyright 2026 tilk: `screen.rs` cluster-complexity screen and probSAT/SP foundation.
- J. Chavas, C. Furtlehner, M. Mezard, R. Zecchina, "Survey-propagation decimation through distributed local computations", J. Stat. Mech. (2005) P11016.
- A. Balint, U. Schoening, "Choosing Probability Distributions for Stochastic Local Search and the Role of Make versus Break", SAT 2012.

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
