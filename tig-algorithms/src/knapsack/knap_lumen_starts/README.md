# TIG Code Submission

## Submission Details

* **Challenge Name:** knapsack
* **Algorithm Name:** knap_lumen_starts
* **Copyright:** 2026 lumen
* **Identity of Submitter:** lumen
* **Identity of Creator of Algorithmic Method:** null
* **Unique Algorithm Identifier (UAI):** null

## Additional Notes

One code for every active track. Recommended fuel: 5T. Recommended hyperparameters: `null` on all tracks
(n_items=1000 with budget 5, 10, 25; n_items=5000 with budget 10, 25).

Based on knap_lumen (same search). The iterated search runs only on instances whose first descent ends in a
per-track window around the qualifying line; no hyperparameter is needed for that.

Method:

1. Items joined by strong interaction values are merged into groups (union-find, bounded group size). Two groupings
   are built, at link thresholds 30 and 60.
2. Start: all items in, then the lowest gain-per-weight items are dropped until the budget holds; greedy fill.
3. Local search: 1-1 exchanges over candidate windows, a capacity repair move (one outsider in, the cheapest set
   of weak team items out, by a small DP), and an exact 0/1 DP over a core of boundary items.
4. Group DP move: interactions between groups are held at their value against the current team, so each group
   picks one subset (kept, peeled from the whole group, or grown/shrunk from the current one). A multiple-choice
   knapsack DP over the total weight change selects the best combination. Repeated until no gain (the descent).
5. Window: the reference value the quality is measured against (the challenge's greedy fill plus tabu 1-1
   exchanges) is computed, with the same result and tie order, by a faster exchange scan. If the quality of the
   descent's team is outside the track's window, that team is final. The window is a fixed quality range per track around
   the qualities that qualify, extended below by the most the search adds to a descent:

   | Track | Window (quality) |
   |---|---|
   | n_items=1000,budget=5 | 461992 - 471549 |
   | n_items=1000,budget=10 | 232833 - 237870 |
   | n_items=1000,budget=25 | 52480 - 53960 |
   | n_items=5000,budget=10 | 158776 - 170081 |
   | n_items=5000,budget=25 | 48773 - 52148 |

6. Otherwise, iterated search: a few groups of the current team are banned and group values jittered, the DP move
   is re-solved, then descended as in 4. The rounds alternate between the two groupings. Stops after a number of
   rounds without improvement, or as soon as the team is above the window. Instances with up to 2000 items get two
   independent starts, larger ones three; a later start stops once it reaches the best team so far. Teams already searched to a
   stable end under a grouping are remembered and skipped. The final team gets 2-1 and 1-2 exchanges and 1-1
   exchanges over the best few items of every weight (on the budget-10 and 5000-item tracks).

Deterministic; randomness comes from the instance seed. No threads or clocks.

Optional hyperparameters: `line` (a qualifying quality; the window becomes `line` +- `band`), `band` (default 2000,
1500, 800, 2000, 1200 by track; `0` runs the iterated search on every instance), and as in knap_lumen: `effort`,
`stall`, `restarts`, `noise`, `nban`, `dmax`, `th`, `th2`, `th3`, `gmax`, `pk`, `dall`, `xopt`, `prune`, `full`,
`win`, `low`, `inlim`, `core`, `k1`, `k22`, `agree`, `memo`, `wcls`, `wend`, `refill`, `refill_k`, `refill_gate`.

## Results

Official `tig-runtime` and `tig-verifier`, hyperparameters `null`, fuel 5T, one process per nonce, every output
verified (0 invalid). This code and knap_lumen ran back-to-back on the same nonces, order rotated per nonce; 400
nonces per n_items=1000 track, 200 on n_items=5000,budget=10 and 2,064 on n_items=5000,budget=25. CPU = user +
system time of `tig-runtime` per nonce, which includes generating the instance (most of it). Ratios with 95 %
bootstrap intervals over nonces.

| Track | CPU s / nonce | CPU vs knap_lumen |
|---|---|---|
| n_items=1000,budget=5 | 1.235 | 0.961 [0.956, 0.966] |
| n_items=1000,budget=10 | 1.247 | 0.929 [0.924, 0.935] |
| n_items=1000,budget=25 | 1.261 | 0.907 [0.902, 0.912] |
| n_items=5000,budget=10 | 25.9 | 0.985 [0.973, 0.997] |
| n_items=5000,budget=25 | 25.5 | 0.977 [0.973, 0.979] |

On every one of these nonces this code and knap_lumen are on the same side of the qualifying line of 2026-12-15.
On an earlier seed, two n_items=5000,budget=25 instances of 220 on which the first start ended 700 to 1,400 quality
units below the other starts were recovered by the extra starts.

The reference value computed by the code equals the challenge's on every instance checked (900 instances on the
n_items=1000 tracks and 20 on the n_items=5000 tracks, native build of the predecessor source; that part is
unchanged).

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
