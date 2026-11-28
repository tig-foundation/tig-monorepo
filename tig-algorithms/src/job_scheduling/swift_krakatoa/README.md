# TIG Code Submission

## Submission Details

* **Challenge Name:** job_scheduling
* **Algorithm Name:** swift_krakatoa
* **Copyright:** 2026 panther_zero  
* **Identity of Submitter:** panther_zero 
* **Identity of Creator of Algorithmic Method:** null
* **Unique Algorithm Identifier (UAI):** null


## References and Acknowledgments

### Code References
- FP Labs – `ember_krakatoa` (tig-algorithms/src/job_scheduling/ember_krakatoa). This submission is that algorithm with one change in `job_shop_engine.rs::settle_path`.

## Additional Notes
On the job_shop track, the tabu search now reads the critical path from the current heads by walking back from the makespan node, at O(path length). It no longer re-settles the whole disjunctive graph whenever the path is ambiguous; that full re-settle stays only as a fallback. Each iteration therefore costs fewer instructions, so more of the search finishes before the fuel-based triage checkpoint. Other tracks are unchanged.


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