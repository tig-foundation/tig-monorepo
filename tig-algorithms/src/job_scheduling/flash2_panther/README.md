# TIG Code Submission

## Submission Details

* **Challenge Name:** job_scheduling
* **Algorithm Name:** flash2_panther
* **Copyright:** 2026 panther_zero  
* **Identity of Submitter:** panther_zero 
* **Identity of Creator of Algorithmic Method:** null
* **Unique Algorithm Identifier (UAI):** null

## References and Acknowledgments

### Code References
- FP Labs – `ember_krakatoa` (TIG c007_a056). This submission is that algorithm with the changes listed under Additional Notes.
- FP Labs – `ember_pinatubo` (TIG c007_a062): an idea from it is reused, as described in the notes.
- FP Labs – `ember_tambora` (TIG c007_a065): an idea from it is reused, as described in the notes.

## Additional Notes
Changes, in order, each measured against the version before it on training and unseen instances of the track it targets, with every other track checked for regressions:
- `swift_krakatoa` (TIG c007_a068): Changed only job_shop_engine.rs::settle_path, used only by the job_shop tabu search (tabu_search_phase_impl).
- stop job_shop search once it stops paying, and a cheaper triage baseline
- `lean_panther` (TIG c007_a069): stall-based stops for the job_shop pipeline (early class-0 exit, class-1 old_final stall)
- `rapid_panther` (TIG c007_a070): lean_panther — hybrid_flow_shop: same answers with less work
- rapid_panther — fjsp_high: total-work tie-break + path-based critical blocks
- `sharp_panther` (TIG c007_a071): keen_panther — fjsp_high: reactive (shrinking) tabu tenure in idle stretches of the deep tabu
- `prime_panther` (TIG c007_a072): sharp_panther — hybrid_flow_shop: stop continuations after empty restart cycles, and a no-progress stop for the first phase
- end the final searches once they stop paying
- flow_shop and job_shop savings in one version
- zippy_panther and turbo_panther in one version
- combine several good schedules after the usual search
- skip repeated final searches, stop searches that fall behind, shorter GRASP
- same schedules, fewer simulated steps (exact resume and re-join of trial simulations)
- Dose
- Dose
- `blitz2_panther` (TIG c007_a075): Dose
- blitz2_panther — fjsp_high: scan only each operation's fastest machines in the deep tabu
- `crisp_panther` (TIG c007_a077): cross-machine swap scan tries only each operation's 5 fastest machines
- `astute_panther` (TIG c007_a079): crisp_panther, fjsp_medium: every restart on a noisy landscape (noising method), alternating time direction
- astute_panther and dash2_panther in one version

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