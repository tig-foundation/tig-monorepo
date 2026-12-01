# TIG Code Submission

## Submission Details

* **Challenge Name:** vehicle_routing
* **Algorithm Name:** topos_vrp
* **Copyright:** 2026 joseph
* **Identity of Submitter:** joseph
* **Identity of Creator of Algorithmic Method:** Thibaut Vidal
* **Unique Algorithm Identifier (UAI):** c002_a110

## Method Overview

`topos_vrp` targets all 5 active `vehicle_routing` tracks (`n_nodes=600, 800, 1000, 2000, 3000`) under `{}` default settings, combining calibrated `n=600..3000` track profiles and stopping thresholds with lossless 2.0x `Vec<u16>` + transposed `Vec<u16>` distance-matrix compression and sentinel-safe AVX2 gathers.

## References and Acknowledgments

* T. Vidal, T. G. Crainic, M. Gendreau, C. Prins, "A hybrid genetic algorithm with adaptive diversity management for a large class of vehicle routing problems with time windows", Computers & Operations Research 40 (2013) 475-489.
* T. Vidal, "Hybrid genetic search for the CVRP: Open-source implementation and SWAP* neighborhood", Computers & Operations Research 140 (2022) 105643.
* Public TIG `c002` submissions (`murelan_v3`, `murelan_v2` / `c002_a125`, `murelan` / `c002_a123` by tilk; `hgs_epure` / `c002_a120` by FP Labs) under the TIG Open Data License and TIG Innovator Outbound Game License.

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
