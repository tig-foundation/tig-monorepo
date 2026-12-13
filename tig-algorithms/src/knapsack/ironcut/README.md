# TIG Code Submission

## Submission Details

* **Challenge Name:** knapsack
* **Algorithm Name:** ironcut
* **Copyright:** 2026 Daniil Demin
* **Identity of Submitter:** Daniil Demin
* **Identity of Creator of Algorithmic Method:** null
* **Unique Algorithm Identifier (UAI):** null

## References and Acknowledgments

Ironcut extends the transferred Balancut v2 implementation of price balancing and projected neighbourhood search. Two public c003 implementations are performance references.

* NVX, [satchel](https://github.com/tig-foundation/tig-monorepo/tree/0a01edb10a32c803b7df63d2c1eb58c36f5c4b07/tig-algorithms/src/knapsack/satchel), c003_a154.
* testing, [packsat_talos](https://github.com/tig-foundation/tig-monorepo/tree/c843364871f3c0b20ac1aea88ad1f9b116e28b78/tig-algorithms/src/knapsack/packsat_talos), c003_a162.

## Additional Notes

Use `null` on all five tracks. The solver assumes the c003 generator's zero individual values, symmetric nonnegative pair values up to 1000, zero diagonal, weights from 1 to 10 and at most 5000 items. It uses integer arithmetic, resolves score ties by index and saves the sorted solution once.

### Method

A four-row scan of the upper triangle computes all row totals and identifies strong interactions. The solver splits each strong pair's profit between its endpoints. A batch of coordinate updates balances the endpoint loads per unit of weight. A common denominator of 2520 permits exact integer transfers for all ten weights. Integer demand queries find the capacity price without sorting the entire instance.

A small core near that price uses a dynamic program with one representative per weight. It charges interactions with earlier decisions and can optionally explore additional assignments by branch and bound. Weak pairs enter the pricing model through marginal values. The objective always includes every pair. The first update computes masked dot products in blocks of 128. Small changes then update just the flipped rows, cancelling the strong neighbours' contribution to the pricing update.

The final search takes the union of a signed price window and an alternative window using true switching costs. On large instances, the alternative also considers strong neighbours that can move together. Items outside the union are fixed. Inside it, the solver retains every pair and transfers the contribution of selected outside items to individual values. A price bound and conditional cut costs fix decisions or prune nodes. The search can branch while projecting forced decisions.

Only a completed tree certifies the optimum within that window. If the tree stops without a gain, the solver tries the first 112 signed price candidates with five balancing passes and 600000 work units. On exhaustion it also searches the two component windows separately from the original incumbent. Only strict improvements replace the saved best. Core selection, merging by weight and the finite limits are heuristic. There is no global optimality guarantee.

### Hparams

`Hparams::from_map` accepts unsigned JSON integers. Values are clamped to the ranges below. Missing keys, invalid types and unknown keys leave defaults unchanged. Track order is (1000, 5), (1000, 10), (1000, 25), (5000, 10), (5000, 25).

| Key | Range | Defaults in track order | Effect |
| --- | --- | --- | --- |
| cutoff | 20–120 | 40 | Minimum pair value retained explicitly in the main pricing graph |
| core | 12–96 | 32, 40, 48, 48, 48 | Core size, capped at 32 during the first two rounds |
| rounds | 1–24 | 12, 12, 16, 14, 14 | Main round limit, also used in fallback balancing |
| passes | 4–32 | 4 | Initial balance sweeps, then one quarter rounded down |
| nodes | 0–50000 | 0 | Optional branch nodes per main round from the third round onwards |
| width | 24–128 | 112 | Narrow window size, also the alternative size for expanded 1000-item searches |
| finish | 0–200000 | 55000, 55000, 140000, 180000, 180000 | Contribution to joint work and fallback limit when expansion is off |
| expand | 0–500000 | 0, 0, 90000, 160000, 160000 | Enables expanded windows, contributes to joint work and sets the expanded fallback limit |

Zero `nodes` skips the optional main branch search. With zero `expand`, both windows have size `width`. Positive `expand` selects sizes `width` and 196 at 1000 items, or 224 and 320 at 5000 items. Setting both `finish` and `expand` to zero skips final search.

The union receives `14 * (finish + expand)` work units. A projection node with n live vertices and m live edges costs `80 + 9*n + 5*m`. The depth limit is 384. The two separate fallback searches each use the active fallback limit as a node count, except that the large alternative uses a projection budget of `floor(45 * limit / 4)` work units.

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
