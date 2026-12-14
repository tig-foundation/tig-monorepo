# TIG Code Submission

## Submission Details

* **Challenge Name:** energy_arbitrage
* **Algorithm Name:** flux_reserve
* **Copyright:** 2026 Iain Jackson (lineplus), 2026 Lochlan (modifications)
* **Identity of Submitter:** Lochlan
* **Identity of Creator of Algorithmic Method:** null
* **Unique Algorithm Identifier (UAI):** null

## Method Overview

Derived from lineplus, © 2026 Iain Jackson, tig-monorepo commit bf9a6cf56162f060853acf942c503edd6a814d4a.
The direct parent is lineplus (c008_a068), branch `energy_arbitrage/lineplus`. The references and license below are reproduced from that submission.

The goal is higher throughput. The value tables can change individual solutions on all four smaller tracks, including baseline. Some changes reduce quality. The capstone changes preserve the planning policy. The measurements below cover a fixed sample and do not establish a qualification or reward advantage.

## Target Tracks & Recommended Hyperparameters

| Track | Recommended fuel | Recommended setting | Planning method |
|---|---:|---|---|
| s=baseline | 5T | Omit | Marginal value tables, two initial repricing rounds |
| s=congested | 5T | Omit | Value tables, two refresh rounds with four rollouts each |
| s=multiday | 5T | Omit | Value tables, one refresh round with four rollouts |
| s=dense | 5T | Omit | Value tables, two refresh rounds with one rollout each |
| s=capstone | 5T | `{"target_quality":3.85}` or current target | Battery programs with an eligible midpoint refresh |

For the first four tracks, omit `--hyperparameters`. The inherited help text uses "send null" to mean no settings. The command line expects a JSON object when the flag is present. Literal JSON `null` fails to parse. The first four tracks ignore map entries.

For capstone, divide the lowest current `qualifier_qualities_by_track["s=capstone"]` in the c008 entry of `/get-challenges` by 1,000,000. For example, 3831709 gives `{"target_quality":3.831709}`. Values above 1000 are divided by 1,000,000 internally. The example in `help()` illustrates the units. Check the current line before use and update the target if it moves by more than 0.1. A missing key defaults to 3.85. Zero disables target-based effort reduction. The stop margin is 1.0 below the target.

## Changes from lineplus

* In `value_tables.rs`, the backward calculation estimates marginal buy and sell values over 24 intervals on the same 25 state-of-charge knots. Fractional energy shifts replace the capped action search in that calculation. The approximation assumes concavity and omits quadratic wear in the table recursion. The challenge still accounts for wear. Fleets of at most 15 batteries use two initial repricing rounds instead of four.
* The linear programs reuse basis and tableau storage, screen transmission lines using power bounds and process rows in blocks. Each constraint round can add four rows per step or eight in the endgame. Dispatch can skip the full flow calculation when the active lines have sufficient slack. Close cases retain the network check.
* In `track_t5.rs`, repeated battery transitions share interpolation data and power costs. The step solver reuses scratch space for sampling and constructing the upper hull. Pilot passes avoid computing unused outputs. The original 0.45 upper light margin and single midpoint refresh remain. The refresh blends new premiums at weight 0.5 and skips the light and give-up tiers.
* The dispatcher, baseline policy, default settings, kernels and wide arithmetic are unchanged apart from credit notices.

## Results

Each track used 100 matched nonces (0 through 99) at default settings. All 1,000 primary executions across flux_reserve and lineplus verified, with zero invalid solutions. Both versions ran again on the same inputs. Each implementation reproduced its own solution hashes, integer qualities, fuel and runtime signatures on every replay.

The host was an AMD EPYC 7502 running Linux x86_64 with 14 workers on CPUs 2 through 15. CPU is the sum of user and system time in tig-runtime and tig-verifier, measured per child process and averaged over the 100 nonces. Fuel is mean fuel_consumed in billions. Ratios divide lineplus totals by flux_reserve totals. Timing varies with machine load.

Paired columns list flux_reserve first and lineplus second. Quality is the sample median in verifier units. Equal counts require both the same serialized solution and the same quality.

| Track | Median quality | Equal / 100 | CPU ms | CPU ratio | Fuel (billions) | Fuel ratio |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 242,427.0 / 242,868.5 | 1 | 25.84 / 86.86 | 3.36x | 0.0477 / 0.3273 | 6.87x |
| congested | 705,524.0 / 705,405.0 | 0 | 59.74 / 201.39 | 3.37x | 0.2288 / 0.8375 | 3.66x |
| multiday | 3,001,544.0 / 2,998,451.0 | 0 | 378.22 / 987.01 | 2.61x | 1.3611 / 3.8243 | 2.81x |
| dense | 2,491,615.5 / 2,494,571.0 | 0 | 384.65 / 1027.63 | 2.67x | 1.6998 / 4.3080 | 2.53x |
| capstone | 3,707,931.0 / 3,707,931.0 | 100 | 2352.89 / 2586.45 | 1.10x | 33.1300 / 41.1775 | 1.24x |

On baseline, 48 of 100 scores fell and 50 rose. The largest relative loss there was 12.16%. Capstone matched all 100 lineplus solutions and scores. These samples are smaller than full competition bundles. They do not establish equal population medians.

On capstone nonces 0 through 9, both implementations also ran with an empty map and with target_quality set to 3.85, 3.831709, 3831709 and 4.50. At each setting the two implementations returned identical solutions and qualities. Omitting the flag, passing an empty map and explicitly choosing 3.85 agreed. The two forms of 3.831709 agreed.
At 4.50, 9 of the 10 capstone solutions differed from the default in this sample.

## Reproduction

Use TIG's amd64 energy_arbitrage development image (dev:0.0.8) with Rust nightly 2025-02-10 and tig-monorepo main at `0a01edb10a32`. Build each implementation in a separate clean checkout. Place its source directory under `tig-algorithms/src/energy_arbitrage/`. Use the energy_arbitrage module registry from `bf9a6cf56162` for lineplus. For flux_reserve replace the two occurrences of `lineplus` in that registry with `flux_reserve` for the local build only. This does not assign an on-chain identifier.

Run the following from the checkout root, setting `name` to the implementation being tested. The same dummy local benchmark settings, including the fixed algorithm ID, generate the same instances for both binaries. Hyperparameters are omitted for all primary measurements. The loop reproduces the inputs sequentially. The timing run interleaved implementations across 14 workers.

```bash
set -eu
export CHALLENGE=energy_arbitrage RAYON_NUM_THREADS=1
name=flux_reserve
build_algorithm "$name"
lib="tig-algorithms/lib/$CHALLENGE/amd64/$name.so"
while read -r track seed; do
  settings=$(printf '{"algorithm_id":"c008_a058","challenge_id":"c008","track_id":"s=%s","player_id":"","block_id":""}' "$track")
  out="results/$name/$track"
  mkdir -p "$out"
  for n in {0..99}; do
    tig-runtime "$settings" "$seed" "$n" "$lib" --fuel 5000000000000 --output "$out"
    tig-verifier "$settings" "$seed" "$n" "$out/$n.json"
  done
done <<'SEEDS'
baseline aabe5507f5c4021cd512cdcd1838e4eb
congested 45761f76d17d4fa173d83fdca6d7cea8
multiday 8a2a26cad0b3c0f015165df9b20638c8
dense ac737e0589d04464370667241ca231a0
capstone 59e49a03e834e1f565e6a94b0338e19b
SEEDS
```

## References and Acknowledgments

### Code References
- harimox_v3 (c008_a062), tilk, branch `energy_arbitrage/harimox_v3`, commit `47dc8ba`: the whole code base this folder starts from. Copyright remains with tilk.
- linepulse (c008_a058), Iain Jackson: base of the value-table engine (stochastic DP tables, congestion re-pricing, fleet correction, step and endgame LPs, simplex codes).
- harimox_v2 / harimox (c008_a059, c008_a057), tilk: capstone engine; it builds on voltpath (c008_a055), NVX, and wasserwert (c008_a054), Kernelsmith. The capstone default hyperparameters are the values benchmarkers send to harimox.
- gridflow and peakshift (c008_a052, c008_a053), NVX: the technique family linepulse credits.
- energy_v1 capstone baseline policy (tig-challenges energy_arbitrage/baselines/energy_v1/capstone.rs), TIG Foundation.
- Price and congestion model: tig-challenges energy_arbitrage/market.rs and network.rs.
- arb_omega_c2 (ubelai): uses the same decision-LP stride of 2 as the stride setting here. No code was copied.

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
