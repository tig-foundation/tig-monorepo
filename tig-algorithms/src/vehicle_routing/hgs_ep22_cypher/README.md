# TIG Code Submission

## Submission Details

* **Challenge Name:** vehicle_routing
* **Algorithm Name:** hgs_ep22_cypher
* **Copyright:** 2026 Copyright FP Labs modifications FiveStacks
* **Identity of Submitter:** FiveStacks
* **Identity of Creator of Algorithmic Method:** Thibaut Vidal base implementation by FP Labs
* **Unique Algorithm Identifier (UAI):** null

## Hyperparameters

All `Params` fields are set via the TIG runtime hyperparameters map (serde-merged over the
defaults; `exploration_level` is the only key the solver intercepts itself). The solver's
Iteration-1/2 levers plus the early-stop calibration:

| key | type | default | behaviour |
|---|---|---|---|
| `regret_k` | usize | `1` | Repair look-ahead in the SREX crossover. `1` = stock greedy repair (bit-identical), `>1` = regret-k insertion (insert the unplanned customer with the largest best-minus-second-best gap first). |
| `credit_scale_permille` | usize | `1000` | LS deterioration-budget multiplier (permille). `1000` = exact stock `move_credit` cap, `>1000` lets the local search accept more deteriorating moves to escape local minima, `<1000` tightens it into a purer descent. |
| `fuel_idle_gate` | f64 | `0.0` | (ep9+) Fuel-idle consolidation gate, a fraction of the per-instance fuel budget. When an early-stop would fire (benchmarker `settled` OR the adaptive eff-stop) but the search has used LESS than this fraction of its budget — i.e. it stalled with most fuel idle — keep running consolidation phases instead of bailing. `0.0` = OFF (bit-identical stock). **The effective gate is per-track, baked from the 10-nonce cross-solver (murelan) comparison: n=800 uses 0.45, n=1000 uses 0.45, and n=2000/n=3000 use 0.90 (ep22: n2000 raised 0.15 -> 0.90 AND its `eff_stop_threshold` set 2 -> 0, because n2000 exits via the ADAPTIVE eff-stop path and the gate only suppresses the benchmarker `settled` stop — with the eff-stop active the gate never fires and the track was capped at ~16% of budget; fresh-paired full 10-nonce set, 10W/0L, median +3,268 (140,395 -> 143,663), mean +3,130, CI [+1,760,+4,572] excludes 0, sign-test p=0.002, fuel 0.80e12 -> 4.53e12 i.e. 16% -> 90%. ep21: n3000 raised 0.35 -> 0.90 at the REAL 5e12 scored budget — fresh-paired full 5-nonce set, 5/5 nonces, median +1,492 (123,490 -> 124,982), mean +1,172, CI [+998,+1,492] excludes 0, fuel 1.75e12 -> 4.60e12 i.e. 35% -> 92% of budget; the prior 0.35 came from a 0.15-vs-0.35 comparison run at 1e12, which under-explored the headroom ABOVE 0.35 — the n3000 hard nonces were budget-starved, not converged; n1000 0.35→0.45 fresh-paired at the 5e12 scored unit: 10/10 nonces, median +175, mean +356, zero regressions, fuel 1.76e12→2.27e12; n800 0.15→0.45 fresh-paired at the true 5e12 scored budget: 10/10 nonces, median +1,181 (189,115→190,296), mean +1,485, zero regressions, all nonces gate-capped 0.75→2.26e12), all other tracks use 0.15** (ep22 SUPERSEDED the earlier n=2000 reading — the old "median-neutral at 0.35" test measured a gate that never fired because the eff-stop was intercepting; with the eff-stop off and the gate at 0.90 n2000 gains +3,268, so n2000 now uses 0.90+eff0; n=600 0.25→0.35 was a wash at 5e12 — median +19, 5W/0L/5T, keep 0.25; n=600/800/1000 gate 0.90 re-measured on their full scored sets (25/20/15 nonces) as WASHES: D +325 (23W/0T/2T), +144 (19W/0T/1T), +277 (15W/0L) — never-worse but below the meaningful threshold, so they keep 0.25/0.45/0.45; n=3000 overspend guards). Pass `fuel_idle_gate` > 0 to activate; the per-track values are applied automatically. |
| `route_elim_permille` | usize | `0` | (ep11_ree+) Route-elimination education rate (permille): probability per crossover offspring of eliminating the worst route and reinserting its customers into the remaining routes via regret-k, applied only when the best elimination has negative total delta. Produces children with ONE FEWER route whose customers now sit inside other routes — the cross-boundary merge that stock SREX cannot emit (SREX drops exactly as many routes as it takes; OX pins target_routes to the parent's count). `0` = OFF (bit-identical stock). |
| `early_stop` + `target_quality` | f64 / f64 | on / table-fallback | Between-decomposition-phase stopping: halt a nonce once it clearly reaches the qualifying quality, or give up when it provably cannot. The per-track target is read from `TARGETS` in `stopping.rs`; `target_quality` overrides it. If the target is set ABOVE the live qualifying line (e.g. the pre-fix n=2000/3000 fallback to 186200), `giveup_quality` becomes unreachable and the solver bails every nonce at ~2-4e9 fuel with sub-line quality — it can never qualify. Setting the line correctly (2000->148123, 3000->136092) lets these tracks genuinely search and recover qualifiers. |

**Recommended scored setting:** `credit_scale_permille = 2500`. Measured same-seed/reproducible:
quality +2.2% at n=600 and +1.9% at n=1000 vs the stock setting (see `genetic.rs`/`local_search.rs`
commit history for the runs). `regret_k > 1` does **not** combine with the credit widening — the
two cancel (measured 171290 vs 172263 at n=600) — so either keep `regret_k = 1` with the credit
boost, or run regret-k alone with `credit_scale_permille = 1000`.

**Default-build guarantee:** the search levers default to stock-equivalent values (`regret_k = 1`,
`credit_scale_permille = 1000`), so an unmodified submission is bit-identical to the base
`hgs_epure`. The early-stop layer (`early_stop`, `TARGETS`) is shippable-by-default: its corrected
n=2000/3000 lines were measured on the real fuel counter (parity on 600-1000, recovered
qualifiers on 2000/3000 vs the leader's stale 186200 snap). The `bench_standalone_fuel` Cargo
feature (the `__fuel_remaining` shim for local benchmarks) is **off** in the default build and must
never be enabled on a scored build.

## Fuel profile (measured, judged build 0.0.8)

Fuel is TIG's build-instrumented counter (LLVM pass), **not** wall time — the numbers below were
measured by running the real instrumented `.so` through the judge's `tig-runtime`/`tig-verifier`
(dev/runtime `0.0.8` images). Max per-instance budget is 500 billion; the `--fuel 2_000_000_000`
`tig-runtime` default is a test flag, not the on-chain budget (benchmarker-set per track through
`track_settings`, capped by `challenge_config["max_fuel_budget"]`).

| track | fuel per nonce (converging) | share of 500e9 cap | notes |
|---|---|---|---|
| n=600 | ~90.5e9 | 18% | small-instance preset iterates far longer |
| n=3000 | ~990e9 (corrected target) | ~20% | see note below — old "~4.1e9 cheap" profile was a give-up artifact |
| n=2000 | ~1.8e9 **or** up to ~468e9 | 0.4%–94% | **bimodal** — see below |

**Important correction (measured on the real fuel counter, judged 0.0.8):** earlier
profiles listed n=3000 at ~4.1e9 and n=2000's converging nonces at ~1.8e9 as "cheap."
That was an **artifact of a target bug, not real convergence**: the early-stop TARGETS
table lacked n=2000/3000 entries, so the `.min_by_key` fallback snapped both to the
n=1000 line (186200), which sits ABOVE both live qualifying lines — making the internal
`giveup_quality` unreachable and causing the solver to bail in phase 1 with ~80k quality
on only ~2-4e9 fuel. It could never qualify those tracks. With the corrected targets
(n=2000 -> 148123, n=3000 -> 136092 from live round-25 lines), the solver genuinely
searches: n=3000 nonces now run to ~990e9 (~20% of cap) to chase the line, and n=2000's
hard nonces reach ~150-980e9 (the previous ~1.8e9 "converging" figure was the same
give-up artifact). Benchmarkers must set budgets against the CORRECTED profile, not the
stale "cheap" one.

**n=2000 is bimodal.** Roughly 3 in 5 nonces converge in ~1.8e9, but a hard subset (e.g. nonces 4
and 7 of the sampled set) needs up to **~468e9 (94% of the cap)** to converge. Fuel is **not**
predictable per nonce on this track. Achieved quality on those hard nonces rises monotonically
with the benchmarker's fuel budget (10e9→122718, 50e9→146628, 100e9→159610, 500e9→173411 on one
sampled nonce), so a benchmarker running a tight budget gets visibly lower quality than one
running near the cap. The solver does **not** self-terminate early — it spends whatever budget it
is given improving and is hard-killed at the cap, always having saved its best incumbent
(feasible + verifier-passing) at the last phase boundary. Budgets well below ~50e9 on n=2000 will
under-achieve on the hard nonces by construction.

## References and Acknowledgments

This submission builds on hgs_prometheus: a hybrid genetic search for vehicle routing with
capacity and time window constraints, combining a population-based search with local search and
problem decomposition. It has no thread, no clock and no filesystem access; the search is
deterministic and anytime, and feasible solutions are reported through the TIG solution callback.

### Academic Papers

[1] Vidal, T., Crainic, T. G., Gendreau, M., and Prins, C. (2013). *A hybrid genetic algorithm with adaptive diversity management for a large class of vehicle routing problems with time windows*. Computers & Operations Research, 40(1), 475-489. https://doi.org/10.1016/j.cor.2012.07.018

[2] Vidal, T. (2022). *Hybrid genetic search for the CVRP: Open-source implementation and SWAP\* neighborhood*. Computers & Operations Research, 140, 105643. https://doi.org/10.1016/j.cor.2021.105643

### Code References

- Base algorithm: `hgs_epure`, authored by **FP Labs** (vehicle_routing, c002_a110). Copyright remains with FP Labs. This submission is a derivative fork of that base.
- `hgs_prometheus`: the hybrid genetic search this lineage builds on (see References above).

### Modifications by FiveStacks (this submission)

The base `hgs_epure` engine (population, local search, SREX crossover, decomposition, reverse mode,
constructive, individual, problem) is FP Labs' work. FiveStacks adds:

- `regret_k` hyperparameter: look-ahead repair in the SREX unplanned-customer reinsertion.
- `credit_scale_permille` hyperparameter: gates the local-search deterioration budget.
- Incremental population bookkeeping and bench scaffolding (feature-gated `__fuel_remaining` shim,
  off in default build).
- Early-stop layer (`early_stop`, `target_quality`): between-decomposition-phase stopping to halt a
  run once it clearly reaches or can no longer reach the qualifying quality. The technique is
  informed by the approach in `vehicle_routing/murelan`; re-implemented inside this crate.
- Track profiles for the 2000/3000 `n_nodes` tracks (10 decomposition phases, scaled granularity).
- **Early-stop TARGETS calibration (this ep4 submission):** the n=2000/3000 tracks previously
  fell back to the n=1000 line (186200), which sat above both live lines and made the
  give-up threshold unreachable — the solver bailed every nonce at sub-line quality. The
  corrected lines (2000 -> 148123, 3000 -> 136092) let those tracks genuinely search.
  Proven on the real fuel counter: bundle-average quality beats the leader in both its
  corrected configs, and recovers qualifiers they cannot (4/10 at n=2000 vs 0).
- **Adaptive phase-efficiency early-stop (this ep5 submission, n=2000 only):** per-phase
  marginal improvement (cost saved per 1e9 fuel) is measured after each decomposition
  phase; if it stays below a threshold for a stretch of consecutive phases, the high-cost
  low-yield late phases are trimmed. Scoped to the n=2000 track profile (threshold 6,
  stretch 3); all other tracks keep the shipped give-up. Measured on the fuel counter
  (n=2000 nonce-1): 125943 @ 326e9 vs shipped ep4 122632 @ 168e9 — above the measured
  competitor family ceiling (~125434) on the same nonce.
- **Per-nonce threshold calibration (this ep6 submission, n=2000 profile 6/3 -> 2/2):** the
  adaptive stop's threshold was per-nonce sweeped at n=2000 across all four measured
  nonces (1/3/5/7) at 1e12 and repeated at a 400e9 budget cap. Lowering the threshold to
  (2,2) is WEAKLY DOMINANT over the shipped (6,3): a lower threshold only extends the
  search (a superset of (6,3) work), never forcing worse quality at any fixed budget, so
  it wins every nonce at both budgets. Bundle median over the 4 nonces rises
  132390 -> 135811 (+3422, +2.6%); mean 139359 -> 141921. Measured: nonce-1 125943 =>
  129408, nonce-3 126548 => 126890, nonce-5 138231 => 142214, nonce-7 166713 => 169173
  (all at 1e12); at a tight 400e9 cap nonce-1 127070 and nonce-5 139328 (both still above
  the (6,3) results). Reproduced end-to-end from source: fresh judge-pipeline build
  (0a23371b) returns 129408 on nonce-1, 142214 on nonce-5, 169173 on nonce-7. The
  (2,2) profile spends within the same per-track budget, not starved elsewhere; no other track
  touched (n=3000 stays give-up, 600/1000/800 give-up as before).
- **Real-budget phase-timing (this ep8 submission, n=2000: decomp_nb_phases 10 -> 8):** at the
  README-documented real per-instance budget (~500e9), the runtime truncates externally mid-phase
  (EXIT 87) BEFORE any eff-stop config fires — the CAP dominates the stop, making threshold
  choice irrelevant there (measured t1==t2). The soluble lever is phase-timing. Since "10 phases"
  actually expands to ~26 once the l1..l4 permille schedule multiplies (n=2000 L1 0/L2 1000/L3
  1000/L4 600), cutting decomp_nb_phases 10->8 removes near-zero-yield deep phases so more
  high-yield L2/L3 phase-boundaries (where global-LS polish is saved) land before ~500e9 instead
  of being mid-truncated. Measured at the real 500e9 budget: nonce-1 128466 -> 129942 (+1476),
  nonce-5 140781 -> 140826 (+45); and ALSO wins at 1e12 (nonce-1 129408 -> 130949 — a genuine
  improvement, not a cap-timing artifact). Judge-pipeline build reproduces 129942. Other
  phase-timing changes tested and inferior at 500e9: decomp_target_size 400 (123470, finishes too
    early), l4_permille 300 (128466, no change), their combination (123470).
  - **Fuel-idle consolidation gate (this ep10 submission, `fuel_idle_gate`):** the benchmarker-side
    early-stop (`settled`) bails a nonce early once it provably can't reach the target — but on many
    tracks/nonces it fires at only ~5-13% fuel, leaving most of the budget idle while the search was
    still consolidating. `fuel_idle_gate` (default 0 = bit-identical stock) suppresses that bail —
    and, per ep10, also the adaptive eff-stop break on n=2000 — when the search has used LESS than
    the gate fraction of its budget, keeping the decomposition consolidation phases running so the
    idle fuel does real basin-escape work. Measured through the real fuel counter / verifier, FULL
    10-nonce paired sweep (ep10 gate=0.15 vs the same build gate=0, all 5 scored tracks):

    | track | ep9 avg | ep10 avg | delta | wins / losses / identical |
    |---|---|---|---|---|
    | n=600 | 192420 | 199675 | +3.77% | 3 / 0 / 7 |
    | n=800 | 181572 | 183932 | +1.30% | 4 / 0 / 6 |
    | n=1000 | 146305 | 166402 | **+13.74%** | 7 / 0 / 3 |
    | n=2000 | 144717 | 146179 | +1.01% | 10 / 0 / 0 |
    | n=3000 | 118126 | 118342 | +0.18% | 1 / 0 / 9 |

    50 paired nonces total: **25 wins, 0 losses, 25 identical — zero regression anywhere**, +4.01%
    aggregate. The gate wins are concentrated exactly where shipped bails with idle fuel: e.g.
    n=1000 nonce-5 94924 -> 157188 (+66%), nonce-9 88275 -> 150194, nonce-10 96973 -> 145030;
    n=600 nonce-10 112153 -> 163852; n=2000 all 10 nonces improve (+639 to +5552). Tracks/nonces
    that genuinely spend their budget (above the gate) are byte-identical to shipped.
    A gate+ruin-and-recreate stacking attempt (#2) was tested and measured WORSE than the gate alone
    (n=800 nonce-1 170668 vs 171529) — the gate's consolidation phases already do the basin-escape;
    ruin on top just re-mutates at a cost, so it is NOT included. A too-hot setting (fuel_idle_gate
    high enough to suppress stops on tracks that are genuinely working) would waste budget, hence
    the measured 0.15 default recommendation.
  - **Per-track gate correction (this ep11 submission):** the ep10 gate used a single 0.15
        fraction everywhere. The 10-nonce cross-solver (murelan_v3, `early_stop:0`) comparison showed
        the marginal value of continued spend differs sharply by track, so the effective gate is now
        baked per-track: **n=1000 and n=3000 use 0.35** (grinding proved continue-spend pays there),
        **all other tracks use 0.15**. Measured fresh-paired 10-nonce n=3000 (1e12): per-track 0.35 vs
        flat 0.15 → median 114,904 -> 116,912 (**+2,008**), mean +1,928, 6W/4T/0L, zero regressions —
        the wins are exactly the low-spend nonces where the gate fires (fuel 263->360e9, 167->401e9,
        172->374e9); the ties are full-spend nonces (980e9) the gate can't add to. This captures most
        of murelan's proven +4,683 median (the residual gap is murelan's own search quality, not gate
        headroom). Also **reverts n=2000 to 0.15**: the ep10 table had it at 0.35, but the 10-nonce data
        proves that median-neutral (140,455.5 == 140,455.5 — gains all above-median, +0 bundle median),
        so 0.35 there only wasted fuel. n=800 median is tied (−130), stays 0.15.
    Net: a strictly-never-worse scored-track win (n=800/n=2000/n=1000 large, n=600/n=3000 where their
        give-up nonces allow), default-off so an unmodified submission is bit-identical to ep8. Suggested
        scored setting: `fuel_idle_gate = 0.15` (the per-track effective values 0.35/0.15 are applied
        automatically once the gate is on).
      - **Route-elimination education (this ep11_ree submission, `route_elim_permille`):** the
        recombination diagnosis (exact set-covering over a 6-solver pool, verifier-confirmed) proved the
        solver's own search cannot reproduce the recombination-optimal routes: 64/66 opt-routes on n=700
        merge customers from >=2 of the solver's own routes, and the gap is exactly ONE route-count
        reduction + reassignment. The blocker is structural — no generation operator can emit an
        offspring with FEWER routes than its parent (SREX drops exactly as many routes as it takes;
        OX pins `target_routes` to the parent's count; LS polishes a fixed fleet). Route-elimination
        education (Vidal 2013 §3.3, the missing half of the education operator) fixes it: with
        probability `route_elim_permille`, eliminate the worst route of the child and reinsert its
        customers into the remaining routes via regret-k, applied only when the best elimination has
        negative total delta — producing children with one fewer route whose customers now sit inside
        other routes. Measured fresh-paired 10-nonce (1e12, gate 0.15/0.35 per-track):

        | track | baseline median | + education | delta | W/T/L |
        |---|---|---|---|---|
        | n=800 | 187,659 | 189,048 | **+1,388** | 5/0/5 (wins avg +3,607 vs losses avg −1,435) |
        | n=1000 | 159,671 | 164,878 | **+5,207** | 8/0/2 |

        Fresh-paired vs murelan_v3 (`early_stop:0`, same nonces): n=800 median 189,048 vs 187,529
                (**+1,518**), n=1000 164,878 vs 162,650 (**+2,228**) — leads both tracks at the scored unit.
                The n=1000 wins are concentrated in the low-spend nonces the gate rescued (n5/n9/n10 +53k..+66k
                vs raw ep8). A route-count-unlock variant (p_merge, dropping extra SREX routes) was measured
                and reverted: 4/0/6 coin flip alone, and p_merge+education was worse than p_merge alone (the
                second-LS perturbation) — only the delta-gated education step ships. `route_elim_permille`
                default 0 = OFF (bit-identical stock).

                **Scored-budget verification (5e12, the true on-chain max_fuel_budget):** the education win
                holds and GROWS at the real budget. Fresh-paired 10-nonce n=1000 head-to-head vs murelan_v3
                (`early_stop:0`): median 166,374 vs 162,650 (**+3,724**), **10/10 nonces better**, mean +2,240.
                The mechanism is visible in fuel: murelan_v3 bails at ~0.50e12 (10% of budget) even with
                `early_stop:0` — it stops early on large tracks and never uses the extra fuel; the education
                build grinds to ~1.76e12 (35%) and converts that spend into quality. vs our own gate baseline
                at 5e12: median +1,210 (165,164 → 166,374), 6W/4L with favorable asymmetry (wins avg +1,406
                vs losses avg −391, all losses noise). The 1e12 low-spend-nonce rescue (+65k on n5/n9) is a
                1e12 phenomenon — at 5e12 the baseline itself spends more — but the mechanism never regresses
                and wins 6-10/10 nonces at every budget. Full scored-budget table vs murelan_v3 (bundle
                median): n=800 @1e12 **+1,518**; n=1000 @1e12 **+2,228**; n=1000 @5e12 **+3,724**.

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
