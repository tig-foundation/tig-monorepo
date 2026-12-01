# TIG Code Submission

## Submission Details

* **Challenge Name:** vector_search
* **Algorithm Name:** daripal_v2
* **Copyright:** 2026 tilk
* **Identity of Submitter:** tilk
* **Identity of Creator of Algorithmic Method:** Rootz
* **Unique Algorithm Identifier (UAI):** null

## Target Tracks & Recommended Hyperparameters

| Track | Fuel | Recommended JSON | Default target quality |
|---|---:|---|---:|
| n_queries=7000 | 5T | `{"route_mode":"full"}` | 0.071848 |
| n_queries=9000 | 5T | `{"route_mode":"full"}` | 0.073718 |
| n_queries=11000 | 5T | `{"route_mode":"fast_retry","query_norm_threshold":76.44,"min_quality":68500,"target_quality":75220}` | 0.075220 |
| n_queries=13000 | 5T | `{"route_mode":"full"}` | 0.076494 |
| n_queries=15000 | 5T | `{"route_mode":"fast","min_quality":68500,"target_quality":77653}` | 0.077653 |

Both `null` and `{}` use the solver defaults, including `"route_mode":"fast"`. Send `"full"` explicitly on 7k, 9k, and 13k. On 15k, leave `query_norm_threshold` unset to use the automatic threshold. In a custom object, omitted keys keep their defaults.

Use `"full"` to search the whole database on every nonce. `"fast"` allows a shorter search and keeps its answer. `"fast_retry"` repeats the shortened search in full if the answer falls below the activation floor. Shortened searches can reduce quality. `"immediate"` returns index zero for unresolved queries and can reduce bundle activation.

Set `target_quality` to the lowest track qualifying quality over the previous 24 hours, scaled from `qualifier_qualities_by_track` in `/get-challenges` by dividing by 1000000. Set `min_quality` to the track activation floor on the same scale. The table gives these qualities as integer millionths. Decimal values from 0 to 1 are also accepted. The default targets are from block 1445998 and the default floor is 0.0685. `min_active_quality` is an alias. `min_quality` takes precedence.

Optional routing controls are `query_norm_threshold` (a finite nonnegative mean squared query norm) or `query_sample_percent` (1 to 99 percent, inclusive). The automatic norm threshold is 76.40418639590094 at the default targets and rises for lower targets. Set at most one routing control. Invalid routing settings or a target at or below the floor select full search.

## References

- Earlier daripal implementations, including daripal (c004_a111), tilk.
- there_v11 (c004_a107), Rootz. Original copyright remains with Rootz.
- TIG vector_search challenge source for distance calculation and quality rounding.
- J. Johnson, M. Douze, and H. Jegou, "Billion-scale similarity search with GPUs," IEEE Transactions on Big Data, 2019.
- NVIDIA CUDA C++ Programming Guide, WMMA API.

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
