# TIG Code Submission

## Submission Details

* **Challenge Name:** knapsack
* **Algorithm Name:** vemiral_v3
* **Copyright:** 2026 tilk
* **Identity of Submitter:** tilk
* **Identity of Creator of Algorithmic Method:** null
* **Unique Algorithm Identifier (UAI):** null

## Target Tracks & Recommended Hyperparameters

| Items | Budget (%) | Recommended fuel | Recommended hyperparameters |
|---:|---:|---:|---|
| 1000 | 5 | 5T | `null` |
| 1000 | 10 | 5T | `null` |
| 1000 | 25 | 5T | `null` |
| 5000 | 10 | 5T | `{"search_mode":"fast"}` |
| 5000 | 25 | 5T | `null` |

Use `null` or `{}` to select the recommended setting for the current track. No qualifying line is required.

On 5000 items with a 10 percent budget, use `{"search_mode":"fast"}` when time per nonce matters. Use `{"search_mode":"full"}` when the priority is the highest solution quality. Full search generally takes longer. A single nonce can score higher in either mode.

Set the mode independently for this track. The other four tracks use their standard settings and need no mode parameter. If you already supply custom hyperparameters on 5000/10, omitting `search_mode` keeps full search. To use fast mode with those settings, add `"search_mode":"fast"` to the same object.

## References

- Packsat Talos (c003_a162), testing, derived from Satchel (c003_a154) and Packrun (c003_a156, NVX).
- Axiom Quasar (c003_a163), ubelai, derived from Axiom Pulsar (c003_a160), Vemiral (c003_a159), Packrun and Satchel.
- Earlier Vemiral implementations, tilk.
- Original copyrights remain with the respective authors.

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
