# TIG Code Submission

## Submission Details

* **Challenge Name:** satisfiability
* **Algorithm Name:** ubelos
* **Copyright:** 2026 ubelai
* **Identity of Submitter:** ubelai
* **Identity of Creator of Algorithmic Method:** null
* **Unique Algorithm Identifier (UAI):** null

## Method Overview

`ubelos` routes each `c001` track directly by `(num_variables, clauses.len())`:
- `5000 / 21335` (T1): lean bitwise probSAT (`run_sls_lean`, 4B flip cap) with calibrated early-giveup checkpoints.
- `7500 / 32002` (T2): lean bitwise probSAT (`run_sls_lean`, 3B flip cap) with sharpened early-giveup checkpoints.
- `10000 / 42670` (T3): bounded SP-BCP front-end (`sp_bcp::probe`, 2 trajectories, 20M updates, 4k CDCL, 12M SLS).
- `100000 / 415000` (T4) and `100000 / 420000` (T5): register-resident SSE2 reinforced Survey Propagation (`m128_spr_clean` / `m128_spr_reg`) paired with lean `sls::<u32>` local search cleanup.

Every candidate solution is verified against all clauses before saving, and any unsolved or non-canonical instance emits a valid-length fallback solution for `tig-verifier`.

### Code References
- TIG `c001` public submissions (`tekinon_v2` / `c001_a140` and `tekinon` / `c001_a135` by tilk, `sat_tailwalk_v8` / `c001_a137`, `sat_omega` lineage) under the TIG Open Data License and TIG Innovator Outbound Game License.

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
