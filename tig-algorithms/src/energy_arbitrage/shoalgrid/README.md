# TIG Code Submission

## Submission Details

* **Challenge Name:** energy_arbitrage
* **Algorithm Name:** shoalgrid
* **Copyright:** 2026 Akiyama
* **Identity of Submitter:** Akiyama
* **Identity of Creator of Algorithmic Method:** null
* **Unique Algorithm Identifier (UAI):** null

## References and Acknowledgments

### Code references

- Iain Jackson, lineplus (c008_a068), copyright 2026. The complete solver is derived from this entry. The changes are confined to value_tables.rs. https://github.com/tig-foundation/tig-monorepo/tree/bf9a6cf56162f060853acf942c503edd6a814d4a/tig-algorithms/src/energy_arbitrage/lineplus
- tilk, harimox_v4 (c008_a071), copyright 2026. This version also adapts its initial dispatch test, exogenous flow calculation and split pivot row updates. https://github.com/tig-foundation/tig-monorepo/tree/2f5abe89d30dca126607cf56a28cb49adede5ddf/tig-algorithms/src/energy_arbitrage/harimox_v4
- tilk, harimox_v3 (c008_a062), harimox_v2 (c008_a059) and harimox (c008_a057). These are the upstream solvers for the value tables and capstone policy.
- Iain Jackson, linepulse (c008_a058). Stochastic value tables, congestion repricing, fleet correction, dispatch and final planning.
- NVX, voltpath (c008_a055), gridflow (c008_a052) and peakshift (c008_a053). Kernelsmith, wasserwert (c008_a054). These works are credited by the upstream authors for the capstone solver and storage dispatch techniques.
- TIG Foundation, energy_v1 capstone baseline and the price and network models in tig-challenges. The lineplus notes also credit ubelai, arb_omega_c2, for using the same decision stride.

The submission copyright applies only to new contributions. Prior copyrights and notices remain with their respective holders. AI tools assisted development and testing.

## Additional Notes

The value-table solver evaluates several price scenarios in parallel while retaining the order of actions within a scenario. It reuses transition calculations and stores network coefficients in blocks of eight lines. For each time step it bounds the contribution of every battery to each line in both directions. The violation search can skip a line only when the action is in the power box and both bounds leave a safety margin. The final feasibility checks are retained.

Use a fuel limit of 5000000000000. For baseline, congested, dense and multiday, use the default parameters. The capstone policy is inherited from lineplus. Its optional target_quality is the current capstone qualifying value divided by 1000000. For example, a value of 3806936 corresponds to 3.806936. Its default is 3.85.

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

### TIG Inbound Game License notice

```text
Copyright 2026 Akiyama

Identity of Submitter Akiyama

Identity of Creator of the Algorithmic Method null

UAI null

Licensed under the TIG Inbound Game License v3.0 or (at your option) any later
version (the "License"); you may not use this file except in compliance with the
License. You may obtain a copy of the License at

https://github.com/tig-foundation/tig-monorepo/tree/main/docs/licenses

Unless required by applicable law or agreed to in writing, software distributed
under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
CONDITIONS OF ANY KIND, either express or implied. See the License for the specific
language governing permissions and limitations under the License.
```

### TIG Open Data License notice

```text
Copyright 2026 Akiyama

Licensed under the TIG Open Data License v3.0 or (at your option) any later version
(the "License"); you may not use this file except in compliance with the License.
You may obtain a copy of the License at

https://github.com/tig-foundation/tig-monorepo/tree/main/docs/licenses

Unless required by applicable law or agreed to in writing, software distributed
under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
CONDITIONS OF ANY KIND, either express or implied. See the License for the specific
language governing permissions and limitations under the License.
```
