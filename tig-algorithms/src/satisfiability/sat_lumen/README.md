# TIG Code Submission

## Submission Details

* **Challenge Name:** satisfiability
* **Algorithm Name:** sat_lumen
* **Copyright:** 2026 lumen
* **Identity of Submitter:** lumen
* **Identity of Creator of Algorithmic Method:** null
* **Unique Algorithm Identifier (UAI):** null

## Supported Tracks and Hyperparameters

One code for every active track; the track is recognised from the instance.

| Track | Recommended hyperparameters |
|---|---|
| n_vars=5000,ratio=4267 | `null`, or `{"line": L}` |
| n_vars=7500,ratio=4267 | `null`, or `{"line": L}` |
| n_vars=10000,ratio=4267 | `null`, or `{"line": L}` |
| n_vars=100000,ratio=4150 | `null` |
| n_vars=100000,ratio=4200 | `null` |

`null` or `{}` selects the per-track defaults. Recommended fuel: 5T on every track (the code uses a small part of it).

`line` (ratio=4267 tracks) is the number of solved nonces a 13-nonce bundle needs to qualify at the moment, i.e. the
track's qualifying quality times 13 / 1,000,000, rounded up. The code holds one preset per track and line:

| Track | Presets for `line` | Default (`null`) |
|---|---|---|
| n_vars=5000,ratio=4267 | 6, 7, 8, 9 | 6 |
| n_vars=7500,ratio=4267 | 5, 6, 7, 8 | 5 |
| n_vars=10000,ratio=4267 | 3, 4, 5, 6 | 3 |

A higher line makes the code spend more per nonce so that more nonces are solved; values outside the table use the
nearest preset. Nothing else has to be set.

Practical tip: when many bundles tie exactly at the qualifying line, only part of them qualify. Pass `line` =
published line + 1 then; the preset of the next line gives more qualifiers per CPU-second in that situation.

Optional keys for experiments (each overrides one part of the preset; missing keys keep it):

| HP | Meaning |
|---|---|
| `cut` | screen: instances whose complexity estimate is below `cut` are given up at once |
| `vars` | reinforcement settings, one row per arm: `[g0, grate, lam, oms, stall, maxit, 0, gmax]` |
| `stages` | running order, one row per hand-over: `[kind, target, cb, flips, smin, smax, arm]`; kind 1 = run arm `arm` until its assignment leaves at most `target` clauses unsatisfied, then walk for `flips`; kind 0 = long walk from the polarities of the converged surveys; a row runs only if `smin <= estimate < smax` |
| `gu` | give-up rows of the long walk: `[k, m]` = after 2^k flips go on only if at most `m` clauses were unsatisfied at some point |
| `sgu` | give-up rows of the hand-over walks (kind 1), same form as `gu`; `[]` switches them off |
| `it0`, `scr_c` | screen: number of sweeps, start value of the surveys |
| `g0`, `grate`, `gmax`, `lam`, `oms`, `sp_maxit`, `sp_check`, `sp_stall`, `u1`..`f3`, `cbf`, `beta`, `beta_flips`, `max_flips` | n_vars=100000 tracks: reinforcement schedule, stage targets / flip budgets and walk settings |
| `fz_th`, `fz_start`, `fz_every` | n_vars=100000 tracks: freezing threshold on the bias (0 = off), first sweep and interval of the freezing step |

## Method

**n_vars=100000 tracks.** Reinforced survey propagation (one sequential sweep over all clauses per iteration,
reinforcement after every sweep) until the current assignment leaves few clauses unsatisfied, then a break-only
probSAT walk whose flip weights are damped on the variables SP is confident about. On ratio 4200 SP and the walk are
interleaved in stages. Two things give the speed on these tracks: the survey update, the variable update and the
set-up passes are written for the instrumented runtime (four clauses per straight-line block, packed divisions, no
data-dependent branch in any hot loop), and variables whose bias has saturated (|bias| >= 0.995) are frozen during
SP, the clauses they satisfy being compacted out of the sweep, so later sweeps work on a shrinking formula (the walk
still sees the whole formula). On the staged ratio-4200 path the last walk is cut at 16M flips and SP + walk are
redone from fresh random surveys instead of walking on, which removes the rare very long nonces; the reinforcement
and stage parameters of both n_vars=100000 tracks were retuned.

**ratio=4267 tracks.** These instances sit at the SAT/UNSAT threshold: about half have no solution, most of the rest
cannot be solved at a sensible cost, and a bundle qualifies on its number of solved nonces. The code therefore
maximises the probability that a bundle reaches the line per unit of compute, not the solve rate.

1. *Screen.* Survey propagation from a constant start (every survey 0.2) for four sweeps, then the Bethe complexity
   of that state, an estimate of the log-number of solution clusters. From a constant start the estimate is within
   about one unit of the converged value after four sweeps (a random start needs about twenty). An instance below
   the preset's cut is given up at once; it costs little more than loading the instance and saving the output.
2. *Arms.* Reinforced survey propagation with a slow reinforcement schedule. Whenever its current assignment leaves
   at most a target number of clauses unsatisfied, a short probSAT walk tries to finish it; if the walk fails, SP
   resumes towards the next, tighter target. A preset is a short list of arms with different schedules (they reach
   different near-solutions), each open to a band of the complexity estimate. At the default line and the line
   above it a hand-over walk is given up early when, after 2^k flips, it has never been within m unsatisfied
   clauses (a short per-track table); a walk that is not given up runs exactly as an unbroken one.
3. *Long walk* (presets above the default line; none at the default lines). probSAT from the polarities of the
   converged surveys, open to a band of the complexity estimate, with a give-up table on the fewest unsatisfied
   clauses seen so far. At n_vars=5000 the presets for lines 8 and 9 are deep presets: every arm and then a walk of
   up to 2^30 flips run on every instance at or above the cut, because at those lines one more solved nonce is
   worth far more compute than at the default line.

The presets were found by an automated search: 84 reinforcement variants with 8 hand-over targets each were recorded
on a tuning panel, shortlists of 10-11 variants per track were re-measured on nine further panels (4,416 nonces per
track), and for every track and line the list of arms that maximises qualifiers per CPU-second was selected under a
cost model fitted to tig-runtime timings. The number of arms was chosen by leave-one-panel-out cross-validation,
candidate presets were compared only on panels none of them had been fitted on, and the long walk was added to a
preset only where it gained at least 5 % with arms fitted on other panels. The walk part of the two deep presets
was fitted on a further collection (1,536 nonces, check-pointed walks of 2^30 flips, two-fold cross-validation).
The comparisons with other codes below are from a seed on which nothing was fitted; it served only to accept or
reject finished presets.

A full-length assignment is saved before any heavy work, and the solution is saved as soon as one is found, so a
run that is cut short still leaves a valid output. Randomness comes only from `SmallRng::from_seed(challenge.seed)`;
no hash maps and no host math-library calls are on any decision path, so results are the same on every machine.

## Results

All figures are from the official `tig-runtime` and `tig-verifier` (fuel 5T, one process per nonce, every output
verified). The tables that compare with other codes were measured on the predecessor build of this code (same
method, before the walk give-up table, the restart on ratio 4200 and the retuned n_vars=100000 parameters). This
build was then measured against that predecessor build.

### This build against its predecessor build

Both builds ran back-to-back on the same nonces and the same core, order rotated per nonce; 95 % bootstrap
intervals over nonces. The machine differs from the one of the tables further down, so absolute times are not
comparable with them.

| Track | Nonces | This build / predecessor build |
|---|---|---|
| n_vars=100000,ratio=4150 | 600 | CPU time x0.939 [0.923, 0.956]; every nonce solved by both |
| n_vars=100000,ratio=4200 | 4,080 | CPU time x0.952 [0.932, 0.968]; every nonce solved by both; longest single nonce 24 s (predecessor build: 58 s) |
| n_vars=5000,ratio=4267 (line 6) | 16,384 | qualifiers per CPU-second x1.017 [1.003, 1.028] |
| n_vars=7500,ratio=4267 (line 5) | 16,384 | qualifiers per CPU-second x1.036 [1.027, 1.045] |
| n_vars=10000,ratio=4267 (line 3) | 16,384 | qualifiers per CPU-second x1.050 [1.041, 1.058] |

Reproducibility: 1,520 runs over all five tracks gave identical outputs, fuel and runtime signature on four CPU
models (Xeon Gold 6130, Xeon Gold 6240R, Ryzen 5 7600X, Ryzen 7 7700X). The highest fuel of any run was 2.3e11 of the
5e12 budget.

### Predecessor build against other codes

Measured on the predecessor build, on one machine (Ryzen 5 7600X). CPU time is user + system time of `tig-runtime`
per nonce, unsolved nonces included. The seed was not used to fit any preset.

**n_vars=100000 tracks.** 96 nonces per track, all codes interleaved on the same nonces on otherwise idle cores;
every code solved every nonce. Ratio = CPU time of the other code / CPU time of the predecessor build, with a 95 % bootstrap
interval over nonces.

| Code | ratio=4150: CPU s / nonce | ratio to predecessor | ratio=4200: CPU s / nonce | ratio to predecessor |
|---|---|---|---|---|
| predecessor build | 0.121 | 1 | 0.200 | 1 |
| tekinon_v3 | 0.164 | 1.36 [1.28, 1.44] | 0.304 | 1.52 [1.44, 1.62] |
| talos | 0.178 | 1.48 [1.41, 1.53] | 0.409 | 2.05 [1.90, 2.23] |
| tekinon | 0.180 | 1.49 [1.43, 1.55] | 0.321 | 1.61 [1.49, 1.74] |
| sat_omega_c33 | 0.196 | 1.63 [1.54, 1.72] | 0.359 | 1.80 [1.72, 1.88] |

A further 256 nonces per track were all solved (1,000 more per track in a native build of the same source).

**ratio=4267 tracks.** Qualifiers per CPU-hour = P(at least `line` of 13 nonces solved) / (13 x CPU s per nonce)
x 3600: the number of qualifying bundles one core produces per hour when the qualifying line is `line`. The default
presets were measured on 16,384 nonces per track. The presets of the higher lines were measured on 1,800 to 3,900 of
the same nonces and are given as the default result plus the paired difference on those nonces, weighted by band of
the screen estimate to the mix of all 16,384 nonces. Columns "vs": qualifiers per CPU-hour of the predecessor build divided
by those of the other code at the same line, with a 95 % bootstrap interval. The other codes ran with their default
hyperparameters on the first 90 to 256 nonces of the same seed (they need 10 to 190 CPU-seconds per nonce); their
rates are weighted to the same mix, and the intervals are wide because of their small samples.

n_vars=5000:

| Line | Solved | CPU s / nonce | Qualifiers / CPU-h | vs tekinon_v3 | vs tekinon | vs talos |
|---|---|---|---|---|---|---|
| 6 | 10.2 % | 0.067 | 4.19 [3.53, 5.03] | 8.2 [4.5, 14.7] | 6.3 [3.1, 13.9] | 12.8 [7.0, 26] |
| 7 | 10.2 % | 0.067 | 0.462 [0.347, 0.612] | 3.4 [1.69, 6.8] | 1.93 [0.74, 5.5] | 3.3 [1.51, 8.1] |
| 8 | 19.4 % | 3.02 | 0.092 [0.061, 0.139] | 3.4 [1.46, 8.0] | 1.38 [0.42, 4.8] | 2.02 [0.73, 6.6] |
| 9 | 20.2 % | 4.50 | 0.011 [0.0067, 0.018] | 2.68 [1.00, 6.8] | 0.79 [0.18, 3.6] | 0.98 [0.27, 3.8] |

n_vars=7500:

| Line | Solved | CPU s / nonce | Qualifiers / CPU-h | vs tekinon_v3 | vs tekinon | vs talos |
|---|---|---|---|---|---|---|
| 5 | 7.8 % | 0.045 | 13.5 [11.5, 15.8] | 17.9 [10.2, 33] | 25 [10.2, 78] | 75 [32, 246] |
| 6 | 7.8 % | 0.045 | 1.48 [1.09, 1.94] | 7.5 [3.8, 16.8] | 9.7 [3.2, 43] | 29 [9.9, 140] |
| 7 | 8.6 % | 0.065 | 0.165 [0.103, 0.254] | 4.2 [1.62, 11.1] | 4.9 [1.21, 28] | 14.9 [3.7, 104] |
| 8 | 8.6 % | 0.067 | 0.011 [0.0066, 0.018] | 1.89 [0.64, 6.2] | 2.03 [0.40, 16.9] | 6.2 [1.20, 67] |

n_vars=10000:

| Line | Solved | CPU s / nonce | Qualifiers / CPU-h | vs tekinon_v3 | vs tekinon | vs talos |
|---|---|---|---|---|---|---|
| 3 | 6.0 % | 0.049 | 220 [196, 245] | 179 [96, 358] | 310 [159, 801] | 522 [255, 1664] |
| 4 | 6.0 % | 0.049 | 33.6 [27.2, 41.2] | 120 [53, 321] | 180 [68, 625] | 304 [109, 1314] |
| 5 | 7.1 % | 0.070 | 5.72 [3.86, 8.09] | 123 [44, 420] | 158 [46, 858] | 268 [67, 1821] |
| 6 | 7.1 % | 0.070 | 0.569 [0.359, 0.884] | 97 [26, 491] | 107 [21, 958] | 182 [34, 2099] |

The two deep presets (n_vars=5000, lines 8 and 9) were measured on fewer nonces than the others, and at these lines
the result moves with the 8th to 9th power of the solve rate, so their intervals are wide. Paired on the same nonces,
they gave 2.8 [1.35, 6.4] (line 8; 1,822 nonces) and 6.2 [2.5, 16] (line 9; 1,792 nonces) times the qualifiers of the
default preset at those lines. Native runs of the line-8 preset on two other seeds (1,536 nonces each; one of them
is the collection its walk was fitted on) solved 19.4 % and 18.5 %.

Solve rate and CPU s per nonce of the other codes on these tracks (weighted to the same mix):

| Code | n_vars=5000 | n_vars=7500 | n_vars=10000 |
|---|---|---|---|
| tekinon_v3 | 22.3 %, 26.4 s (256 nonces) | 17.4 %, 22.2 s (256 nonces) | 8.9 %, 22.9 s (256 nonces) |
| tekinon | 28.9 %, 60.1 s (104 nonces) | 18.8 %, 40.5 s (104 nonces) | 10.3 %, 55.2 s (104 nonces) |
| talos | 32.9 %, 194 s (90 nonces) | 18.7 %, 120 s (90 nonces) | 10.2 %, 92.6 s (90 nonces) |
| sat_omega_c33 | 17.5 %, 9.39 s (104 nonces) | 8.8 %, 11.3 s (104 nonces) | 0.8 %, 0.606 s (104 nonces) |

## References and Acknowledgments

### 1. Academic Papers
- M. Mezard, G. Parisi, R. Zecchina, *"Analytic and algorithmic solution of random satisfiability problems"*,
  Science 297 (2002) 812-815, DOI: 10.1126/science.1073287
- A. Braunstein, M. Mezard, R. Zecchina, *"Survey propagation: an algorithm for satisfiability"*, Random Structures
  & Algorithms 27 (2005), DOI: 10.1002/rsa.20057
- J. Chavas, C. Furtlehner, M. Mezard, R. Zecchina, *"Survey-propagation decimation through distributed local
  computations"*, J. Stat. Mech. (2005) P11016, DOI: 10.1088/1742-5468/2005/11/P11016
- A. Balint, U. Schoening, *"Choosing Probability Distributions for Stochastic Local Search and the Role of Make
  versus Break"*, SAT 2012, DOI: 10.1007/978-3-642-31612-8_3

### 2. Code References
- tekinon_v3 (c001, tilk) gives up instances by an SP complexity estimate before its walk. The screen here uses the
  same idea in another form (four sweeps from a constant start, a cut per track and line) and was written
  independently. No code of other submissions is used.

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
