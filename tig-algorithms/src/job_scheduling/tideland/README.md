# TIG Code Submission

## Submission Details

* **Challenge Name:** job_scheduling
* **Algorithm Name:** tideland
* **Copyright:** 2026 Akiyama
* **Identity of Submitter:** Akiyama
* **Identity of Creator of Algorithmic Method:** null
* **Unique Algorithm Identifier (UAI):** null

## References and Acknowledgments

### Scheduling research

- Nowicki and Smutnicki, A Fast Taboo Search Algorithm for the Job Shop Problem. https://pubsonline.informs.org/doi/10.1287/mnsc.42.6.797
- Xie, Li, Gao and Gui, A new neighborhood structure for job shop scheduling problems. https://arxiv.org/abs/2109.02843

### Code references

- FP Labs, ember_krakatoa. https://github.com/tig-foundation/tig-monorepo/tree/0a01edb10a32c803b7df63d2c1eb58c36f5c4b07/tig-algorithms/src/job_scheduling/ember_krakatoa
- FP Labs, ember_pinatubo. https://github.com/tig-foundation/tig-monorepo/tree/0a01edb10a32c803b7df63d2c1eb58c36f5c4b07/tig-algorithms/src/job_scheduling/ember_pinatubo
- TIG job scheduling reference dispatch rules. https://github.com/tig-foundation/tig-monorepo/blob/0a01edb10a32c803b7df63d2c1eb58c36f5c4b07/tig-challenges/src/job_scheduling/baselines/dispatching_rules.rs
- Public comparison implementation krakatoa_talos, submitted as testing. https://github.com/tig-foundation/tig-monorepo/tree/f16c0d8fd15172f33a8e1514c899ed1a93fd7f91/tig-algorithms/src/job_scheduling/krakatoa_talos

- TIG job scheduling challenge interface and validation rules. https://github.com/tig-foundation/tig-monorepo/blob/0a01edb10a32c803b7df63d2c1eb58c36f5c4b07/tig-challenges/src/job_scheduling/mod.rs

### Origin of the code

The four solvers for flow shop, hybrid flow shop, job shop and medium flexibility, their supporting components and the reference constructors are derived from krakatoa_talos (copyright 2026 testing). That work credits ember_krakatoa (copyright 2026 FP Labs). This implementation reorganizes the imports, shares the internal engines and replaces the track selector and the high-flexibility solver. For these four solvers a private in-memory data structure orders the machine choices by index. Its internal consistency check examines each machine schedule in a fixed order. The public input, output and official verifier are unchanged. The original notices and licenses remain applicable to the corresponding work. The copyright line above refers to new contributions only.

The new high-flexibility search uses dual machine prices, perturbations and an incremental precedence graph. The initial dispatch routine implements the challenge's validity rules. Both FP Labs implementations informed this work. AI tools assisted with development and testing.

## Usage

Pass an empty parameter map. The solver selects a method using the permitted machines and the ordering of operations. For high flexibility, the optional integer effort accepts 1, 3 or 5. The default is 1. Larger multipliers increase the number of search steps within the configured fuel limit.

## Local comparison

On 40 synthetic instances of n=50,s=fjsp_high, the default implementation reduced makespan by 9.0748% on average relative to the challenge reference. The published krakatoa_talos binary averaged 8.5495% on the same instances. The new solver produced a shorter makespan on all 40. It also took 1.90 times as long on average in this environment.

The comparison used the TIG AMD64 runtime and verifier locally, with an empty parameter map for both algorithms and a fuel limit of 5000000000000. This is a single batch of 40, specific to high flexibility. The other four tracks reuse the existing solvers. Timing in an emulated environment may differ from native hardware.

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
