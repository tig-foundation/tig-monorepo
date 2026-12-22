# TIG Code Submission

## Submission Details

* **Challenge Name:** job_scheduling
* **Algorithm Name:** crisp3_panther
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
- `swift_krakatoa` (TIG c007_a068): job_shop: Changed only job_shop_engine.rs::settle_path, used only by the job_shop tabu search (tabu_search_phase_impl).
- job_shop: stop job_shop search once it stops paying, and a cheaper triage baseline
- `lean_panther` (TIG c007_a069): job_shop: stall-based stops for the job_shop pipeline (early class-0 exit, class-1 old_final stall)
- `rapid_panther` (TIG c007_a070): hybrid_flow_shop: same answers with less work
- fjsp_high: total-work tie-break + path-based critical blocks
- `sharp_panther` (TIG c007_a071): fjsp_high: reactive (shrinking) tabu tenure in idle stretches of the deep tabu
- `prime_panther` (TIG c007_a072): hybrid_flow_shop: stop continuations after empty restart cycles, and a no-progress stop for the first phase
- flow_shop: end the final searches once they stop paying
- flow_shop and job_shop savings in one version
- zippy_panther and turbo_panther in one version
- hybrid_flow_shop: combine several good schedules after the usual search
- flow_shop: skip repeated final searches, stop searches that fall behind, shorter GRASP
- flow_shop: same schedules, fewer simulated steps (exact resume and re-join of trial simulations)
- flow_shop: the setting `REJOIN_STEP` tuned by measurement to 64 (was 32)
- job_shop: the setting `RACE_MARGIN` tuned by measurement to 50 (was 55)
- `blitz2_panther` (TIG c007_a075): job_shop: the setting `GRASP_FAR_RUN` tuned by measurement to 2 (was 3)
- fjsp_high: scan only each operation's fastest machines in the deep tabu
- `crisp_panther` (TIG c007_a077): fjsp_high: cross-machine swap scan tries only each operation's 5 fastest machines
- `astute_panther` (TIG c007_a079): fjsp_medium: every restart on a noisy landscape (noising method), alternating time direction
- `flash2_panther` (TIG c007_a082): astute_panther and dash2_panther in one version
- fjsp_medium: shorter idle-stretch tabu tenure in the deep tabu (x2 instead of x3)
- noble_panther and keen2_panther in one version
- fjsp_high: load compaction (loop38_c4) + `#[inline]` on 7 hybrid graph methods
- job_shop: N7 block insertions in every tabu walk, offered only when they improve
- job_shop: long-term frequency memory in every tabu walk — escape moves pay for pairs swapped often (Taillard 1994)
- `apex2_panther` (TIG c007_a087): job_shop: elite-guided escape moves in every tabu walk (proximate optimality principle)
- fjsp_high: elite-guided escape moves in the deep tabu (proximate optimality principle)
- fjsp_high: elite-guided escape — free return to the best machine, third machines pay (proximate optimality principle)
- fjsp_high: stronger kicks from the best in the elite pool (iterated local search perturbation strength) with a racing cut on lagging elite walks
- job_shop: reactive tabu tenure — shorter tabu tenure in idle stretches of every tabu walk (intensification around the best)
- job_shop: symmetry breaking for identical jobs in every tabu walk (canonical twin order)
- fjsp_high quality stop (21 Dec)
- fjsp_high: delay dispatching in the starting schedules (an operation waits for a faster machine; parameterised active schedules)
- fjsp_high: time-slice reassignment at the start of and inside the deep tabu walk (assignment neighbourhood, a very large-scale neighbourhood solved by the Hungarian method)
- fjsp_high: weighted makespan-plus-workload ranking of the deep tabu walk's moves, also inside the cross-machine swap scan
- fjsp_medium: long-term frequency memory in the deep tabu walks — escape moves pay for operations moved often (Taillard 1994)
- fjsp_medium: slack-gap insertions in the deep tabu's machine moves (complete Mastrolilli-Gambardella window), with a stronger long-term frequency penalty (Taillard 1994)
- fjsp_medium: candidate-list rule in the deep tabu step (an improving swap is taken without scanning machine moves), on top of last-resort N7 block insertions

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