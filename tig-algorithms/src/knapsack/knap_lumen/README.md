# TIG Code Submission

## Submission Details

* **Challenge Name:** knapsack
* **Algorithm Name:** knap_lumen
* **Copyright:** 2026 lumen
* **Identity of Submitter:** lumen
* **Identity of Creator of Algorithmic Method:** null
* **Unique Algorithm Identifier (UAI):** null

## Additional Notes

One code for every active track. Recommended fuel: 5T. Recommended hyperparameters: `null` on all tracks
(n_items=1000 with budget 5, 10, 25; n_items=5000 with budget 10, 25).

Method:

1. Items joined by strong interaction values are merged into groups (union-find, bounded group size). Two groupings
   are built, at link thresholds 30 and 60.
2. Start: all items in, then the lowest gain-per-weight items are dropped until the budget holds; greedy fill.
3. Local search: 1-1 exchanges over candidate windows, a capacity repair move (one outsider in, the cheapest set
   of weak team items out, by a small DP), and an exact 0/1 DP over a core of boundary items. The final team also
   gets 2-1 and 1-2 exchanges.
4. Group DP move: interactions between groups are held at their value against the current team, so each group
   picks one subset (kept, peeled from the whole group, or grown/shrunk from the current one). A multiple-choice
   knapsack DP over the total weight change selects the best combination. Repeated until no gain.
5. Iterated search: a few groups of the current team are banned and group values jittered, the DP move is
   re-solved, then descended as in 4. The rounds alternate between the two groupings, so an exchange that one
   grouping splits over several groups is a single group move in the other. Stops after a number of rounds without
   improvement. Instances with up to 2000 items get two independent starts; the better team is kept, and the
   second start stops once it reaches the team of the first. Teams already searched to a stable end under a
   grouping are remembered and skipped.
6. Final team: 1-1 exchanges over the best few items of every weight (on the budget-10 and 5000-item tracks).

Deterministic; randomness comes from the instance seed. No threads or clocks.

Optional hyperparameters: `effort` (percent of the default stop rule, default 100), `stall`, `restarts`, `noise`,
`nban`, `dmax`, `th`, `th2`, `th3`, `gmax`, `pk`, `dall`, `xopt`, `prune`, `full`, `win`, `low`, `inlim`, `core`, `k1`,
`k22`, `agree`, `memo`, `wcls` (1-1 exchanges over the best few items of every weight during the search, default off),
`wend` (the same exchanges once on the final team; default 6 on n_items=1000 budget 10 and on n_items=5000, else 0),
`refill` (`true`: each group of the final team is taken out in turn and the rest re-solved by the DP move; better teams at
a higher cost, default off), `refill_k`, `refill_gate`.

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
