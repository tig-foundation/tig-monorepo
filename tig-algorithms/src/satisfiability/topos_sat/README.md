# TIG Code Submission

## Submission Details

* **Challenge Name:** satisfiability
* **Algorithm Name:** topos_sat
* **Copyright:** 2026 joseph
* **Identity of Submitter:** joseph
* **Identity of Creator of Algorithmic Method:** null
* **Unique Algorithm Identifier (UAI):** null

## Method Overview

`topos_sat` targets all 5 active `satisfiability` tracks using a CSR-free `u16` Survey Propagation Bethe cluster screen, 16-bit and 32-bit Abelian XOR clause-state ProbSAT (`(sc << K) | xtrue`) with unpadded occurrence lists and guarded unsat-list updates, and AoSoA `ClauseBlk` zero-damping Survey Propagation with 21-bit `u64` packed clauses.

## References and Acknowledgments

* A. Braunstein, M. Mezard, R. Zecchina, "Survey propagation: an algorithm for satisfiability", Random Structures & Algorithms 27 (2005) 201-226.
* A. Balint, U. Schoening, "Choosing Probability Distributions for Stochastic Local Search and the Role of Make versus Break", SAT 2012.
* Public TIG `c001` submissions (`tekinon_v3`, `tekinon_v2`, `tekinon` / `c001_a135` by tilk) under the TIG Open Data License and TIG Innovator Outbound Game License.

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
