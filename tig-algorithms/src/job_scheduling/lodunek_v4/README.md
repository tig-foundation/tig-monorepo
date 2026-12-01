# TIG Code Submission

## Submission Details

* **Challenge Name:** job_scheduling
* **Algorithm Name:** lodunek_v4
* **Copyright:** 2026 tilk; donor copyrights remain with their respective authors
* **Identity of Submitter:** tilk
* **Identity of Creator of Algorithmic Method:** null
* **Unique Algorithm Identifier (UAI):** null

## Target Tracks & Recommended Hyperparameters

| Track | Recommended fuel | Hyperparameters |
|---|---:|---|
| n=50,s=job_shop | 5T | `{}` |
| n=50,s=flow_shop | 5T | `{}` |
| n=50,s=hybrid_flow_shop | 5T | `{}` |
| n=50,s=fjsp_medium | 5T | `{}` |
| n=50,s=fjsp_high | 5T | `{}` |

Send an empty object to use the track defaults. The solver selects the search from the instance. No qualifying line or per-track setting is required with the recommended JSON.

## Method

Job shop, flow shop, and hybrid flow shop use the Sirocco search. Flexible job shop uses Krakatoa on medium and Pinatubo on high. The solver can search job routes in both directions and return feasible improvements to the makespan. It saves solutions as they improve, subject to the supplied fuel budget.

## References and Acknowledgments

- sirocco (c007_a058), Fred, for the rigid and hybrid scheduling engines and routing.
- ember_krakatoa (c007_a056), ember_pinatubo (c007_a062), ember_vesuvio (c007_a052), ember_etna (c007_a044), and ember_stromboli (c007_a040), FP Labs, for search engines and dispatching floors.
- task_tree_h (c007_a032) and task_tree_j (c007_a036), NVX, and shuttle_bell (c007_a037), stinger, for engines inherited through the Ember line.
- ember_opt (c007_a048), 0xfe2a, and new_adaptive_js (c007_a045), 0x1884, for hybrid scheduling components.
- etna_highcap, etna_highcap_fast, etna_lexwork, etna_lexwork_v3, and Lodunek, tilk, for earlier scheduling and refinement components.
- TIG Foundation, `tig-challenges/src/job_scheduling/baselines/dispatching_rules.rs`, for the dispatching baseline.
- Kacem, Hammadi, and Borne, load-balancing assignment (DOI 10.1109/TSMCC.2002.1009117). Gao, Sun, and Gen, lexicographic workload criterion, Computers & Operations Research 35 (2008).

Donor copyrights remain with their respective authors.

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
