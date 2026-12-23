mod baselines;
mod battery;
pub use battery::*;
pub mod constants;
mod market;
pub use market::*;
mod network;
pub use network::*;
mod scenarios;
pub use scenarios::*;
mod utils;

use crate::QUALITY_PRECISION;
use anyhow::{anyhow, Result};
use battery::*;
use market::*;
use network::*;
use rand::{
    rngs::{SmallRng, StdRng},
    Rng, SeedableRng,
};
use scenarios::*;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicBool, Ordering};

#[cfg(not(feature = "hide_verification"))]
pub static CALLED_GRID_OPTIMIZE: AtomicBool = AtomicBool::new(false);
#[cfg(feature = "hide_verification")]
static CALLED_GRID_OPTIMIZE: AtomicBool = AtomicBool::new(false);

impl_kv_string_serde! {
    Track {
        s: Scenario
    }
}

impl_base64_serde! {
    Solution {
        schedule: Vec<Vec<f64>>,
    }
}

impl Solution {
    pub fn new() -> Self {
        Self {
            schedule: Vec::new(),
        }
    }
}

/// Simulation state visible to innovators.
/// Contains only what an algorithm needs to make its next decision.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct State {
    /// Current time step index (0-based)
    pub time_step: usize,
    /// Current state-of-charge for each battery (MWh)
    pub socs: Vec<f64>,
    /// Real-time nodal prices at the current time step ($/MWh)
    pub rt_prices: Vec<f64>,
    /// Exogenous nodal injections at the current time step (MWh)
    pub exogenous_injections: Vec<f64>,
    /// Action bounds for each battery (MWh)
    pub action_bounds: Vec<(f64, f64)>,
    /// Total profit from arbitrage until the current time step ($)
    pub total_profit: f64,
}

#[derive(Serialize, Clone)]
pub struct Challenge {
    pub seed: [u8; 32],
    #[serde(skip_serializing)]
    hidden_seed: [u8; 32],
    pub num_steps: usize,
    pub num_batteries: usize,
    pub network: Network,
    pub batteries: Vec<Battery>,
    pub exogenous_injections: Vec<Vec<f64>>,
    pub market: Market,
}

impl std::fmt::Debug for Challenge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Challenge")
            .field("seed", &self.seed)
            .field("num_steps", &self.num_steps)
            .field("num_batteries", &self.num_batteries)
            .finish_non_exhaustive()
    }
}

pub enum NextRTPrices {
    Override(Vec<f64>),
    Generate([u8; 32]),
}

impl Challenge {
    /// Generate a connected network with given parameters
    pub fn generate_instance(seed: &[u8; 32], track: &Track) -> Result<Self> {
        let mut rng = SmallRng::from_seed(StdRng::from_seed(seed.clone()).r#gen());
        let ScenarioConfig {
            num_nodes,
            num_lines,
            num_batteries,
            num_steps,
            gamma_cong,
            sigma,
            rho_jump,
            alpha,
            heterogeneity,
        } = track.s.clone().into();

        let network = Network::generate_instance(&mut rng, num_nodes, num_lines, gamma_cong);
        let batteries = (0..num_batteries)
            .map(|_| Battery::generate_instance(&mut rng, num_nodes, heterogeneity))
            .collect();
        let exogenous_injections = network.generate_exogenous_injections(&mut rng, num_steps);
        let market = Market::generate_instance(
            &mut rng,
            MarketParams {
                volatility: sigma,
                jump_probability: rho_jump,
                tail_index: alpha,
            },
            num_nodes,
            num_steps,
        );
        Ok(Self {
            seed: rng.r#gen(),
            hidden_seed: rng.r#gen(),
            num_steps,
            num_batteries,
            network,
            batteries,
            exogenous_injections,
            market,
        })
    }

    fn initial_state(&self, rng: &mut impl Rng) -> State {
        let congestion: Vec<bool> = vec![false; self.network.num_nodes];
        State {
            time_step: 0,
            socs: self.batteries.iter().map(|b| b.soc_initial_mwh).collect(),
            rt_prices: self.market.generate_rt_prices(rng, 0, &congestion),
            exogenous_injections: self.exogenous_injections[0].clone(),
            action_bounds: self
                .batteries
                .iter()
                .map(|b| b.compute_action_bounds(b.soc_initial_mwh))
                .collect(),
            total_profit: 0.0,
        }
    }

    /// Compute total nodal injections (exogenous + batteries) with slack balancing
    pub fn compute_total_injections(&self, state: &State, action: &[f64]) -> Vec<f64> {
        let mut injections = vec![0.0; self.network.num_nodes];

        // Add exogenous injections
        for i in 0..self.network.num_nodes {
            if i != self.network.slack_bus {
                injections[i] = state.exogenous_injections[i];
            }
        }

        // Add storage injections
        for (battery, action) in self.batteries.iter().zip(action.iter()) {
            injections[battery.node] += action;
        }

        // Slack bus balances the system
        let mut sum = 0.0;
        for i in 0..self.network.num_nodes {
            if i != self.network.slack_bus {
                sum += injections[i];
            }
        }
        injections[self.network.slack_bus] = -sum;

        injections
    }

    /// Compute per-step portfolio profit per spec equation (3.7)
    pub fn compute_profit(&self, state: &State, action: &[f64]) -> f64 {
        let transaction_cost_per_mwh = constants::KAPPA_TX; // Transaction cost ($/MWh) - κ_tx
        let degradation_scale = constants::KAPPA_DEG; // Degradation scale ($) - κ_deg
        let degradation_exponent = constants::BETA_DEG; // Degradation exponent - β
        let dt = constants::DELTA_T;
        let mut total_profit = 0.0;

        for (battery, &u) in self.batteries.iter().zip(action.iter()) {
            if u == 0.0 {
                continue;
            }
            let price = state.rt_prices[battery.node];

            // Revenue: u * λ * Δt
            let revenue = u * price * dt;

            // Friction: φ_b(u) = κ_tx|u|Δt + κ_deg(|u|Δt/E̅_b)^β
            let abs_u = u.abs();
            let tx_cost = transaction_cost_per_mwh * abs_u * dt;
            let deg_base = (abs_u * dt) / battery.capacity_mwh;
            let deg_cost = degradation_scale * deg_base.powf(degradation_exponent);

            total_profit += revenue - tx_cost - deg_cost;
        }

        total_profit
    }

    /// Simulate one time step without commitment (for innovator use).
    ///
    /// Validates the action, applies it to the state, and returns the next state
    /// using the provided RT prices. No seed advancement or commitment chain update.
    ///
    /// `rt_prices_override` is required — innovators must provide their own
    /// price forecast/scenario for the next step.
    ///
    /// Returns `Err` if the action violates any constraint.
    pub fn take_step(
        &self,
        state: &State,
        action: &[f64],
        next_rt_prices: NextRTPrices,
    ) -> Result<State> {
        if action.len() != self.batteries.len() {
            return Err(anyhow!(
                "Action length ({}) does not match number of batteries ({})",
                action.len(),
                self.batteries.len()
            ));
        }
        for (i, (&a, bounds)) in action.iter().zip(state.action_bounds.iter()).enumerate() {
            if a < bounds.0 || a > bounds.1 {
                return Err(anyhow!(
                    "Action ({}) on battery {} is out of bounds ({}, {})",
                    a,
                    i,
                    bounds.0,
                    bounds.1
                ));
            }
        }
        let injections = self.compute_total_injections(state, &action);
        let flows = self.network.compute_flows(&injections);
        self.network.verify_flows(&flows)?;
        let next_time_step = state.time_step + 1;
        let next_total_profit = state.total_profit + self.compute_profit(state, action);
        Ok(if next_time_step < self.num_steps {
            let next_rt_prices = match next_rt_prices {
                NextRTPrices::Override(prices) => {
                    if prices.len() != self.network.num_nodes {
                        return Err(anyhow!(
                            "Override RT prices length ({}) does not match number of nodes ({})",
                            prices.len(),
                            self.network.num_nodes
                        ));
                    }
                    prices
                }
                NextRTPrices::Generate(seed) => {
                    let mut rng = SmallRng::from_seed(seed);
                    let congestion = self
                        .network
                        .generate_congestion_indicators(&mut rng, &state.exogenous_injections);
                    self.market
                        .generate_rt_prices(&mut rng, next_time_step, &congestion)
                }
            };
            let next_exogenous_injections = self.exogenous_injections[next_time_step].clone();
            let next_socs: Vec<f64> = action
                .iter()
                .enumerate()
                .map(|(i, &a)| self.batteries[i].apply_action_to_soc(a, state.socs[i]))
                .collect();
            let next_action_bounds: Vec<(f64, f64)> = next_socs
                .iter()
                .enumerate()
                .map(|(i, &soc)| self.batteries[i].compute_action_bounds(soc))
                .collect();

            State {
                time_step: next_time_step,
                socs: next_socs,
                rt_prices: next_rt_prices,
                exogenous_injections: next_exogenous_injections,
                action_bounds: next_action_bounds,
                total_profit: next_total_profit,
            }
        } else {
            State {
                time_step: next_time_step,
                socs: vec![],
                rt_prices: vec![],
                exogenous_injections: vec![],
                action_bounds: vec![],
                total_profit: next_total_profit,
            }
        })
    }

    /// Run the full rollout loop with commitment chain.
    ///
    /// Calls `policy` at each step to produce actions. If any action violates
    /// constraints, the error propagates immediately (terminates the rollout).
    ///
    /// The commitment chain is handled internally — innovators cannot access or bypass it.
    fn simulate(
        &self,
        policy: &dyn Fn(&Challenge, &State) -> Result<Vec<f64>>,
    ) -> Result<(Vec<Vec<f64>>, State)> {
        let mut rng = SmallRng::from_seed(StdRng::from_seed(self.hidden_seed.clone()).r#gen());
        let mut state = self.initial_state(&mut rng);
        let mut schedule = Vec::with_capacity(self.num_steps);

        for _ in 0..self.num_steps {
            let action = policy(self, &state)?;
            state = self.take_step(&state, &action, NextRTPrices::Generate(rng.r#gen()))?;
            schedule.push(action);
        }

        Ok((schedule, state))
    }

    /// Run the full rollout loop with commitment chain and return the solution.
    pub fn grid_optimize(
        &self,
        policy: &dyn Fn(&Challenge, &State) -> Result<Vec<f64>>,
    ) -> Result<Solution> {
        // Attempt to flip it from false to true
        let already_set = CALLED_GRID_OPTIMIZE.swap(true, Ordering::SeqCst);
        if already_set {
            return Err(anyhow::anyhow!("Can only call grid_optimize once"));
        }

        let (schedule, _) = self.simulate(policy)?;
        Ok(Solution { schedule })
    }

    conditional_pub!(
        fn evaluate_total_profit(&self, solution: &Solution) -> Result<f64> {
            if solution.schedule.len() != self.num_steps {
                return Err(anyhow!(
                    "Schedule length ({}) does not match number of steps ({})",
                    solution.schedule.len(),
                    self.num_steps
                ));
            }
            let (_, state) =
                self.simulate(&|_, state: &State| Ok(solution.schedule[state.time_step].clone()))?;
            Ok(state.total_profit)
        }
    );

    conditional_pub!(
        fn compute_baseline(&self) -> Result<(Solution, f64)> {
            let (schedule, state) = self.simulate(&baselines::energy_v1::policy)?;
            Ok((
                Solution {
                    schedule,
                },
                state.total_profit,
            ))
        }
    );

    conditional_pub!(
        fn evaluate_solution(&self, solution: &Solution) -> Result<i32> {
            let total_profit = self.evaluate_total_profit(solution)?;
            let (_, baseline_total_profit) = self.compute_baseline()?;
            let quality = (total_profit as f64 - baseline_total_profit as f64)
                / (baseline_total_profit as f64 + 1e-6);
            let quality = quality.clamp(-10.0, 10.0) * QUALITY_PRECISION as f64;
            let quality = quality.round() as i32;
            Ok(quality)
        }
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn challenge_iter() -> impl Iterator<Item = Challenge> {
        (0..5).flat_map(|i| {
            let seed = [i as u8; 32];
            [
                Scenario::BASELINE,
                Scenario::CONGESTED,
                Scenario::MULTIDAY,
                Scenario::DENSE,
                Scenario::CAPSTONE,
            ]
            .into_iter()
            .map(move |s| Challenge::generate_instance(&seed.clone(), &Track { s }).unwrap())
        })
    }

    #[test]
    fn test_hidden_seed_not_serialized() {
        let challenge = Challenge::generate_instance(
            &[0; 32],
            &Track {
                s: Scenario::BASELINE,
            },
        )
        .unwrap();
        let mut different_hidden_seed = challenge.clone();
        different_hidden_seed.hidden_seed[0] ^= 1;

        let serialized = serde_json::to_value(&challenge).unwrap();
        assert!(serialized.get("hidden_seed").is_none());
        assert_eq!(serialized["seed"], serde_json::to_value(challenge.seed).unwrap());
        assert_eq!(
            serialized,
            serde_json::to_value(&different_hidden_seed).unwrap()
        );
        assert_eq!(
            bincode::serialize(&challenge).unwrap(),
            bincode::serialize(&different_hidden_seed).unwrap()
        );
    }

    #[test]
    fn test_hidden_seed_not_in_debug_output() {
        let challenge = Challenge::generate_instance(
            &[0; 32],
            &Track {
                s: Scenario::BASELINE,
            },
        )
        .unwrap();
        let mut different_hidden_seed = challenge.clone();
        different_hidden_seed.hidden_seed[0] ^= 1;

        let debug = format!("{:?}", challenge);
        let pretty_debug = format!("{:#?}", challenge);
        assert!(!debug.contains("hidden_seed"));
        assert!(!pretty_debug.contains("hidden_seed"));
        assert_eq!(debug, format!("{:?}", different_hidden_seed));
        assert_eq!(pretty_debug, format!("{:#?}", different_hidden_seed));
    }

    #[test]
    fn test_zero_profit() {
        fn policy(_: &Challenge, s: &State) -> Result<Vec<f64>> {
            Ok(vec![0.0; s.action_bounds.len()])
        }
        for challenge in challenge_iter() {
            let (schedule, final_state) = challenge.simulate(&policy).unwrap();
            let solution = Solution { schedule };
            let total_profit = challenge.evaluate_total_profit(&solution).unwrap();
            assert_eq!(total_profit, 0.0);
            assert_eq!(total_profit, final_state.total_profit);
        }
    }

    #[test]
    fn test_non_zero_profit() {
        fn policy(_: &Challenge, s: &State) -> Result<Vec<f64>> {
            Ok(vec![0.00001; s.action_bounds.len()])
        }
        for challenge in challenge_iter() {
            let (schedule, final_state) = challenge.simulate(&policy).unwrap();
            let solution = Solution { schedule };
            let total_profit = challenge.evaluate_total_profit(&solution).unwrap();
            assert!(total_profit > 0.0);
            assert_eq!(total_profit, final_state.total_profit);
        }
    }

    #[test]
    fn test_faulty_policy() {
        fn policy(_: &Challenge, _: &State) -> Result<Vec<f64>> {
            Err(anyhow!("Faulty policy"))
        }
        for challenge in challenge_iter() {
            CALLED_GRID_OPTIMIZE.store(false, Ordering::SeqCst);
            let result = challenge.grid_optimize(&policy);
            assert!(result.is_err());
        }
    }

    #[test]
    fn test_greedy_baseline() {
        for challenge in challenge_iter() {
            let result = challenge.compute_baseline();
            assert!(result.is_ok());
            let (_, total_profit) = result.unwrap();
            assert!(total_profit > 0.0);
        }
    }

    /// Capstone instances where the energy_v1 baseline used to emit an action
    /// whose recomputed line flow exceeded the limit by ~1e-15 (rounding drift
    /// between its incrementally tracked flows and the verifier's recomputation),
    /// failing verification for every solution on those nonces.
    #[test]
    fn test_capstone_baseline_flow_rounding() {
        let seeds: [[u8; 32]; 3] = [
            // nonce 60356: "Line 91 flow limit violated: |23.59| > 23.59"
            [
                66, 33, 191, 121, 177, 154, 135, 0, 29, 175, 254, 68, 173, 90, 93, 152, 95, 9,
                100, 115, 22, 119, 144, 216, 226, 23, 99, 89, 246, 38, 230, 173,
            ],
            // nonce 35777: "Line 140 flow limit violated: |17.89| > 17.89"
            [
                227, 30, 184, 237, 86, 58, 50, 204, 113, 85, 56, 239, 254, 153, 146, 172, 6,
                237, 139, 240, 205, 113, 141, 88, 242, 234, 37, 195, 181, 99, 221, 104,
            ],
            // nonce 47963: "Line 117 flow limit violated: |22.20| > 22.20"
            [
                96, 123, 76, 212, 38, 129, 230, 157, 96, 40, 197, 140, 217, 126, 67, 49, 173, 46,
                128, 164, 204, 67, 217, 173, 221, 64, 0, 42, 98, 156, 118, 106,
            ],
        ];
        for seed in seeds {
            let challenge = Challenge::generate_instance(
                &seed,
                &Track {
                    s: Scenario::CAPSTONE,
                },
            )
            .unwrap();
            if let Err(e) = challenge.compute_baseline() {
                panic!("capstone baseline failed for seed {:?}: {}", seed, e);
            }
        }
    }

    #[test]
    fn benchmark_baselines() {
        let scenarios = [
            ("BASELINE", Scenario::BASELINE),
            ("CONGESTED", Scenario::CONGESTED),
            ("MULTIDAY", Scenario::MULTIDAY),
            ("DENSE", Scenario::DENSE),
            ("CAPSTONE", Scenario::CAPSTONE),
        ];
        let num_seeds = 5;

        println!("\n{:<12} {:>12} {:>12} {:>12} {:>10}", "Track", "Greedy($)", "Conserv.($)", "Best Baseline", "Time(ms)");
        println!("{}", "-".repeat(62));

        for (name, scenario) in &scenarios {
            let mut greedy_total = 0.0_f64;
            let mut conservative_total = 0.0_f64;
            let mut total_ms = 0u64;

            for i in 0..num_seeds {
                let seed = [i as u8; 32];
                let challenge = Challenge::generate_instance(&seed, &Track { s: *scenario }).unwrap();

                let start = std::time::Instant::now();
                let (greedy_sched, greedy_state) = challenge.simulate(&baselines::greedy::policy).unwrap();
                let (_, conservative_state) = challenge.simulate(&baselines::conservative::policy).unwrap();
                total_ms += start.elapsed().as_millis() as u64;

                greedy_total += greedy_state.total_profit;
                conservative_total += conservative_state.total_profit;
            }

            let avg_greedy = greedy_total / num_seeds as f64;
            let avg_conservative = conservative_total / num_seeds as f64;
            let (best, best_name) = if avg_greedy >= avg_conservative {
                (avg_greedy, "greedy")
            } else {
                (avg_conservative, "conserv.")
            };
            let avg_ms = total_ms as f64 / (num_seeds * 2) as f64;

            println!(
                "{:<12} {:>12.2} {:>12.2} {:>12.2} ({}) {:>8.1}",
                name, avg_greedy, avg_conservative, best, best_name, avg_ms
            );
        }
        println!();
    }

    #[test]
    fn test_policy_independent_rt_prices() {
        for challenge in challenge_iter() {
            let mut rng =
                SmallRng::from_seed(StdRng::from_seed(challenge.hidden_seed.clone()).r#gen());
            let seeds = (0..challenge.num_steps)
                .map(|_| rng.r#gen())
                .collect::<Vec<[u8; 32]>>();
            let initial_state = challenge.initial_state(&mut rng);

            let mut rt_prices1 = Vec::with_capacity(challenge.num_steps);
            let mut state = initial_state.clone();
            for s in seeds.iter() {
                let action = baselines::greedy::policy(&challenge, &state).unwrap();
                state = challenge
                    .take_step(&state, &action, NextRTPrices::Generate(s.clone()))
                    .unwrap();
                rt_prices1.push(state.rt_prices.clone());
            }

            let mut rt_prices2 = Vec::with_capacity(challenge.num_steps);
            let mut state = initial_state.clone();
            for s in seeds.iter() {
                let action = baselines::conservative::policy(&challenge, &state).unwrap();
                state = challenge
                    .take_step(&state, &action, NextRTPrices::Generate(s.clone()))
                    .unwrap();
                rt_prices2.push(state.rt_prices.clone());
            }
            assert_eq!(rt_prices1, rt_prices2);
        }
    }
}
