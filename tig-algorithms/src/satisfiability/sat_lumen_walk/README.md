# TIG Code Submission

## Submission Details

* **Challenge Name:** satisfiability
* **Algorithm Name:** sat_lumen_walk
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

`line` (ratio=4267 tracks) is the number of solved nonces out of 13 the track asks for at the moment. The code holds
one preset per track and line; values outside the table use the nearest preset.

| Track | Presets for `line` | Default (`null`) |
|---|---|---|
| n_vars=5000,ratio=4267 | 6, 7, 8, 9 | 6 |
| n_vars=7500,ratio=4267 | 5, 6, 7, 8 | 5 |
| n_vars=10000,ratio=4267 | 3, 4, 5, 6 | 4 |

Optional keys for experiments (each overrides one part of the preset; missing keys keep it):

| HP | Meaning |
|---|---|
| `wbeta` | damping exponent of the hand-over walks (0 = plain probSAT weights) |
| `cut` | screen: instances whose complexity estimate is below `cut` are given up at once |
| `vars` | reinforcement settings, one row per arm: `[g0, grate, lam, oms, stall, maxit, 0, gmax]` |
| `stages` | running order, one row per hand-over: `[kind, target, cb, flips, smin, smax, arm]`; kind 1 = run arm `arm` until its assignment leaves at most `target` clauses unsatisfied, then walk for `flips`; kind 0 = long walk from the polarities of the converged surveys; a row runs only if `smin <= estimate < smax` |
| `gu`, `sgu` | give-up rows of the long walk / of the hand-over walks: `[k, m]` = after 2^k flips go on only if at most `m` clauses were unsatisfied at some point; `[]` switches them off |
| `it0`, `scr_c` | screen: number of sweeps, start value of the surveys |
| `g0`, `grate`, `gmax`, `lam`, `oms`, `sp_maxit`, `sp_check`, `sp_stall`, `u1`..`f3`, `cbf`, `beta`, `beta_flips`, `max_flips` | n_vars=100000 tracks: reinforcement schedule, stage targets / flip budgets and walk settings |
| `fz_th`, `fz_start`, `fz_every` | n_vars=100000 tracks: freezing threshold on the bias (0 = off), first sweep and interval of the freezing step |

## Method

**n_vars=100000 tracks.** Same method and settings as sat_lumen: reinforced survey propagation with freezing of
saturated variables, then a break-only probSAT walk; staged on ratio 4200.

**ratio=4267 tracks.** Screen and arms as in sat_lumen: a four-sweep survey propagation screen (Bethe complexity)
gives up instances below the preset's cut; the others go through a short list of reinforced-SP arms, each handing
its assignment over to a short probSAT walk whenever few clauses are left unsatisfied.

New here: the hand-over walks are damped. When a walk starts, every variable gets one of eight weight tables from
the bias the survey state gives it: with k = min(7, 8 |bias|), the probSAT weight of flipping the variable is
multiplied by (1 - k/8)^wbeta. The walk therefore works mostly on the variables the surveys leave open and rarely
undoes the ones they are sure about. wbeta is 1 at n_vars=5000 and 1.5 at n_vars=7500 and 10000. The table row of a
variable is fixed for the whole walk (one 16-bit offset per variable), so a flip costs the same as before. At
n_vars=10000 the preset of line 4 now uses the longer arm list that was the line-5 preset, with the walk give-up
rows. At n_vars=5000 the arms of the default preset reinforce 2.8 times faster (stall and sweep limits
shortened by the same factor): slightly fewer instances are solved, at about 70 % of the compute.

A full-length assignment is saved before any heavy work, and the solution is saved as soon as one is found.
Randomness comes only from `SmallRng::from_seed(challenge.seed)`; no hash maps and no host math-library calls are on
any decision path.

## Results

Official `tig-runtime` and `tig-verifier` (fuel 5T, one process per nonce, every output verified, none invalid).
This code and sat_lumen ran back-to-back on the same nonces in the same worker, order rotated per nonce, on two
seeds that were not used for any setting. ratio=4267 tracks: 16,000 nonces per track and seed; the figure is
P(at least `line` of 13 nonces solved) / CPU time, this code relative to sat_lumen, with a 95 % bootstrap interval
over nonces.

| Track | Seed A | Seed B | Solved, this code / sat_lumen | CPU s per nonce, ratio |
|---|---|---|---|---|
| n_vars=5000,ratio=4267 (line 6) | x1.64 [1.40, 1.93] | x1.61 [1.37, 1.84] | 10.8 % / 10.6 %, 10.5 % / 10.3 % | 0.68 |
| n_vars=7500,ratio=4267 (line 5) | x1.48 [1.34, 1.62] | x1.33 [1.20, 1.46] | 7.9 % / 7.4 %, 8.2 % / 7.8 % | 0.92 |
| n_vars=10000,ratio=4267 (line 4) | x1.54 [1.33, 1.79] | x1.62 [1.41, 1.91] | 7.6 % / 5.9 %, 7.8 % / 6.2 % | 1.45 |

n_vars=100000 tracks (300 nonces per track and seed): every nonce solved by both codes with the same solution; the
code on that path is unchanged and its CPU time is the same within the noise of the machine.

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
