# TIG Code Submission

## Submission Details

* **Challenge Name:** vehicle_routing
* **Algorithm Name:** hgs_talos_v3
* **Copyright:** 2026 testing
* **Identity of Submitter:** testing
* **Identity of Creator of Algorithmic Method:** Thibaut Vidal
* **Unique Algorithm Identifier (UAI):** c002_a110

## Additional Details

This is an improved version of murelan, achieving higher qualifying bundles across all tracks within faster runtime.
Tested on live network instances and bundle sizes.

It used the new Talos system from TIG with ideas in the `--description` flag, aimed at increasing quality while 
maintaining runtime as close as possible. The LLM used was GPT 6 Sol on `medium` thinking.

No hyperparameters are needed, as the defaults are set to the best performing sets.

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

The 2000- and 3000-node search groups routes using the travel cost of potential customer transfers. It gives another group priority when two nearby customers have already been searched together in recent phases.
