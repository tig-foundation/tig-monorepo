# TIG Code Submission

## Submission Details

* **Challenge Name:** energy_arbitrage
* **Algorithm Name:** stormvault3
* **Copyright:** 2026 Beast
* **Identity of Submitter:** Beast
* **Identity of Creator of Algorithmic Method:** null
* **Unique Algorithm Identifier (UAI):** null


## References and Acknowledgments

### 2. Code References
- harimox (c008_a057), tilk: the code base. stormvault3 is harimox with mod.rs changed and two files added; every
  harimox engine file (hyperparameters.rs, kernels.rs, track_t1.rs, track_t3.rs, track_t5.rs, wasserwert.rs,
  wide.rs) is harimox's, unchanged. Copyright of that code remains with tilk.
- linepulse (c008_a058), Iain Jackson (player 0x4a4298): linepulse_engine.rs is linepulse's mod.rs, unchanged
  except for a header comment naming its origin; it solves s=multiday. Copyright of that code remains with its author.
- energy_talos_v1 (c008_a060), zhenglcc (player 0xe99283): talos_t1.rs is its track_t1.rs, unchanged except for a
  header comment naming its origin; it solves s=baseline. Copyright of that code remains with its author.
- voltpath (c008_a055), NVX: track_t1 / track_t3 / track_t5 engines (via harimox). Copyright remains with NVX.
- wasserwert (c008_a054), Kernelsmith: wasserwert engine (via harimox, selectable with engine=2). Copyright remains with Kernelsmith.

### 3. Other
What changed against harimox (mod.rs, plus the added linepulse_engine.rs and talos_t1.rs):

| Track | harimox | stormvault3 |
|---|---|---|
| s=baseline | track_t1 | energy_talos_v1's baseline engine (talos_t1.rs, unchanged) with harimox's track_t1 defaults |
| s=congested | wasserwert | track_t3 (harimox's track_t3 defaults) |
| s=multiday | track_t3 | linepulse engine (linepulse_engine.rs, unchanged) |
| s=dense | wasserwert | track_t5 with rt_prem_scale 1.0 |
| s=capstone | track_t5 | track_t5 with rt_prem_scale 1.0, dp_action_levels 9, dp_power_scale 0.45, dp_soc_levels 29, dp_value_curv_coef 0.75, pilot_gamma 0.6, pilot_prem_scale 0.8, pilot_prem_win 1, pilot_soc_levels 25, policy_action_levels 69, prem_split 0.3 |

rt_prem_scale 1.0 adds the expected congestion premium, 20 * E[max(z,0)] * P(node congested | lagged exogenous
flows), to the real-time price table of track_t5. The capstone values are settings that runners already send
to harimox on that track, now the defaults. On s=multiday the linepulse engine gives about 0.25% lower mean
quality than the earlier stormvault track_t3 setting in about 35% of the time, so more qualifying bundles per CPU-hour.
On s=baseline the energy_talos_v1 engine gives a slightly higher mean quality than track_t1 (+0.0007, se 0.0003, 500
instances) and more instances at the qualifying line, in about half the time.


## Additional Notes

Recommended fuel 5T, hyperparameters `null` or `{}` on every track.

Hyperparameters: every harimox hyperparameter still applies to its engine, and a key you send always wins over
the stormvault3 default for that track (keys you do not send keep the stormvault3 default). The optional key
`engine` (1 = track_t1, 2 = wasserwert, 3 = track_t3, 5 = track_t5, 6 = linepulse engine, 7 = energy_talos_v1
baseline engine) forces an engine.
The linepulse engine ignores all hyperparameters, so on s=multiday any keys you send have no effect unless you
also send `"engine": 3`, which runs track_t3 with dp_soc_cap 15, ct_decay 1, ct_eta 0.02, ct_fit_levels 13,
ct_rebuild 10, ct_replan 20, ct_rounds 60, dp_action_levels 9 (the earlier stormvault multiday setting).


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
