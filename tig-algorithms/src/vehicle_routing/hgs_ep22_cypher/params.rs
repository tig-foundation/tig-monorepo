use super::problem::Problem;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

const DEFAULT_EXPLORATION_LEVEL: usize = 4;

#[derive(Serialize, Deserialize, Clone, Copy, Debug)]
pub struct Params {
    pub exploration_level: usize,
    pub allow_swap3: bool,
    pub granularity: usize,
    pub granularity2: usize,
    pub swapstar_capa_filter: f64,
    pub penalty_tw: usize,
    pub penalty_capa: usize,
    pub target_ratio: f64,
    pub max_it_noimprov: usize,
    pub max_it_total: usize,
    pub nb_it_adapt_penalties: usize,
    pub nb_it_compression: usize,
    pub mu: usize,
    pub mu_start: usize,
    pub lambda: usize,
    pub nb_close: usize,
    pub nb_elite: usize,
    pub crossover_srex_percent: usize,
    pub max_cli_srex: usize,
    /// Repair look-ahead: 1 = greedy (bit-identical to stock SREX repair); >1 picks
    /// the unplanned customer with the largest (best - second-best) insertion-cost
    /// gap first. Kept in Params so it flows through the hyperparameter map merge.
    pub regret_k: usize,
    pub max_credit_deterioration: usize,
    /// Per-offspring deterioration-budget multiplier (permille): 1000 = exact stock
    /// behaviour. >1000 widens `move_credit` (escape local minima, more fuel per
    /// offspring); <1000 tightens it into a purer descent. Bench A/B knob.
    pub credit_scale_permille: usize,
    pub selection_weight_feasible: usize,
    pub factor_split: f64,
    pub decomp_target_size: usize,
    pub decomp_nb_phases: usize,
    #[serde(default)]
    pub stop_distance: i64,
    #[serde(default)]
    pub giveup_at: f64,
    #[serde(default)]
    pub giveup_distance: i64,
    /// Denominator scale for fuel progress.
    #[serde(default)]
    pub fuel_use: f64,
    #[serde(default)]
    pub ot_max: i64,
    #[serde(default)]
    pub ot_cap: f64,
    #[serde(default)]
    pub ot_window: i64,
    #[serde(default = "no_phase")]
    pub l1_permille: usize,
    #[serde(default = "one_thousand")]
    pub l2_permille: usize,
    #[serde(default = "one_thousand")]
    pub l3_permille: usize,
    #[serde(default = "six_hundred")]
    pub l4_permille: usize,
    #[serde(default = "thirty_two_hundred")]
    pub sub_it_permille: usize,
    #[serde(default = "one_thousand")]
    pub sub_mu_permille: usize,
    #[serde(default = "eight")]
    pub inh_k: usize,
    #[serde(default = "four")]
    pub inh_min_level: usize,
    /// Null uses `sub_it_permille`.
    #[serde(default = "default_sub_it_l4_permille")]
    pub sub_it_l4_permille: Option<usize>,
    /// Adaptive phase-efficiency early-stop: after each master phase, measure the cost
    /// improvement this phase won per unit of fuel burned (cost / 1e9 fuel). If that marginal
    /// efficiency stays below this threshold for `eff_stop_stretch` consecutive phases, end the
    /// decomp search early (late phases burn fuel for near-zero improvement). 0 = feature off.
    #[serde(default)]
    pub eff_stop_threshold: i64,
    /// Consecutive below-threshold phases required to trigger `eff_stop_threshold`.
        #[serde(default)]
        pub eff_stop_stretch: usize,
        /// (b)-mechanism E: fuel-idle consolidation gate (fraction of the fuel budget). When the
        /// phase schedule is exhausted but the search has used LESS than this fraction of its
        /// budget, append one more consolidation phase (deepest level) to convert idle fuel into
        /// basin-escape work. 0 = OFF (bit-identical stock; no extra phases appended). Tracks that
        /// give up with most budget idle (n800 ~7%) get the extra work; tracks that already spend
        /// more (n600 ~22%, n3000 ~26%) are untouched because they cross the gate (and n2000 exits
        /// via the eff-stop path, so the gate does not fire there).
        #[serde(default)]
        pub fuel_idle_gate: f64,
        /// Seed salt for trajectory diversification (best-of-k restart probe). XORs the per-instance
        /// seed so a run explores an INDEPENDENT basin. 0 = OFF (bit-identical stock: the seed is
        /// used unmodified). Used to MEASURE the per-run quality dispersion, which is the
        /// precondition for a best-of-k restart portfolio to pay.
        #[serde(default)]
        pub seed_salt: usize,
        /// SREX route-count unlock: probability of dropping EXTRA p1 routes
        /// beyond the select-count so the child can have FEWER routes than
        /// p1 (the merged-route structure stock SREX cannot emit).
        /// 0.0 = OFF (bit-identical stock).
        #[serde(default)]
        pub p_merge: f64,
        /// Route-elimination education rate (permille): probability per offspring of
        /// trying to eliminate the worst route and reinsert its customers into the
        /// remaining routes (regret-k). Produces children with one fewer route — the
        /// cross-boundary merge stock SREX cannot emit. 0 = OFF (bit-identical stock).
        #[serde(default)]
        pub route_elim_permille: usize,
    }

fn one_thousand() -> usize {
    1000
}

fn four() -> usize {
    4
}

fn no_phase() -> usize {
    0
}

fn six_hundred() -> usize {
    600
}

fn thirty_two_hundred() -> usize {
    3200
}

fn eight() -> usize {
    8
}

fn default_sub_it_l4_permille() -> Option<usize> {
    Some(1400)
}

struct Preset {
    allow_swap3: bool,
    granularity: usize,
    granularity2: usize,
    max_it_noimprov: usize,
    max_it_total: usize,
    nb_it_adapt_penalties: usize,
    nb_it_compression: usize,
    mu: usize,
    mu_start: usize,
    lambda: usize,
    nb_close: usize,
    nb_elite: usize,
    max_cli_srex: usize,
    decomp_target_size: usize,
    decomp_nb_phases: usize,
}

#[rustfmt::skip]
const PRESETS_BY_EXPLORATION_LEVEL: [Preset; 7] = [
    Preset { allow_swap3: true,  granularity: 30, granularity2: 40, max_it_noimprov:    0, max_it_total:     0,
             nb_it_adapt_penalties: 20, nb_it_compression:  75, mu:  2, mu_start:  1, lambda:  1,
             nb_close: 1, nb_elite: 1, max_cli_srex: 50, decomp_target_size: 250, decomp_nb_phases: 2 },
    Preset { allow_swap3: true,  granularity: 30, granularity2: 40, max_it_noimprov:    0, max_it_total:     0,
             nb_it_adapt_penalties: 20, nb_it_compression:  75, mu:  2, mu_start: 20, lambda:  1,
             nb_close: 1, nb_elite: 1, max_cli_srex: 50, decomp_target_size: 250, decomp_nb_phases: 2 },
    Preset { allow_swap3: true,  granularity: 30, granularity2: 40, max_it_noimprov:   40, max_it_total:   150,
             nb_it_adapt_penalties: 20, nb_it_compression:  75, mu:  3, mu_start:  6, lambda:  3,
             nb_close: 1, nb_elite: 1, max_cli_srex: 50, decomp_target_size: 250, decomp_nb_phases: 2 },
    Preset { allow_swap3: false, granularity: 20, granularity2: 30, max_it_noimprov:  100, max_it_total:   400,
             nb_it_adapt_penalties: 20, nb_it_compression:  75, mu:  7, mu_start: 10, lambda:  3,
             nb_close: 2, nb_elite: 2, max_cli_srex: 50, decomp_target_size: 250, decomp_nb_phases: 2 },
    Preset { allow_swap3: false, granularity: 20, granularity2: 30, max_it_noimprov:  200, max_it_total:  2000,
             nb_it_adapt_penalties: 50, nb_it_compression:  75, mu: 15, mu_start: 20, lambda:  5,
             nb_close: 2, nb_elite: 3, max_cli_srex: 50, decomp_target_size: 250, decomp_nb_phases: 2 },
    Preset { allow_swap3: false, granularity: 25, granularity2: 35, max_it_noimprov: 2000, max_it_total: 20000,
             nb_it_adapt_penalties: 50, nb_it_compression: 100, mu: 25, mu_start: 50, lambda: 40,
             nb_close: 5, nb_elite: 4, max_cli_srex: 75, decomp_target_size: 500, decomp_nb_phases: 3 },
    Preset { allow_swap3: false, granularity: 25, granularity2: 35, max_it_noimprov: 5000, max_it_total: 50000,
             nb_it_adapt_penalties: 50, nb_it_compression: 150, mu: 25, mu_start: 50, lambda: 40,
             nb_close: 5, nb_elite: 4, max_cli_srex: 75, decomp_target_size: 500, decomp_nb_phases: 8 },
];

struct TrackProfile {
    nb_nodes: usize,
    allow_swap3: bool,
    granularity: usize,
    granularity2: usize,
    swapstar_capa_filter: f64,
    max_credit_deterioration: usize,
    decomp_target_size: usize,
    decomp_nb_phases: usize,
    l4_permille: usize,
    eff_stop_threshold: i64,
    eff_stop_stretch: usize,
    /// Per-track route-elimination education rate (permille). The n600 rate sweep
    /// (fresh-paired 10-nonce) showed the optimum is track-dependent: n600 peaks at
    /// 300 (median +1,560 vs baseline, beating flat-200's +960 by +600, 5W/1T/4L
    /// with wins avg +1,825 vs losses avg -1,108) while n3000 peaks at 200 (~250
    /// routes vs ~50 — fewer routes means each elimination is a bigger structural
    /// change, so more education attempts pay off). Applied as the default in
    /// defaults(); a hyperparameter route_elim_permille still overrides it.
    route_elim_permille: usize,
}

#[rustfmt::skip]
const TRACK_PROFILES: [TrackProfile; 7] = [
    TrackProfile { nb_nodes:  600, allow_swap3: true, granularity: 35, granularity2: 45,
                   swapstar_capa_filter: 0.6, max_credit_deterioration: 25,
                   decomp_target_size: 200, decomp_nb_phases:  9, l4_permille: 600, eff_stop_threshold: 0, eff_stop_stretch: 0, route_elim_permille: 300 },
    TrackProfile { nb_nodes:  700, allow_swap3: true, granularity: 30, granularity2: 45,
                   swapstar_capa_filter: 0.4, max_credit_deterioration: 30,
                   decomp_target_size: 233, decomp_nb_phases:  8, l4_permille: 600, eff_stop_threshold: 0, eff_stop_stretch: 0, route_elim_permille: 200 },
    TrackProfile { nb_nodes:  800, allow_swap3: true, granularity: 25, granularity2: 35,
                   swapstar_capa_filter: 0.3, max_credit_deterioration: 10,
                   decomp_target_size: 200, decomp_nb_phases: 11, l4_permille: 600, eff_stop_threshold: 0, eff_stop_stretch: 0, route_elim_permille: 200 },
    TrackProfile { nb_nodes:  900, allow_swap3: true, granularity: 30, granularity2: 40,
                   swapstar_capa_filter: 0.5, max_credit_deterioration: 20,
                   decomp_target_size: 150, decomp_nb_phases: 12, l4_permille: 400, eff_stop_threshold: 0, eff_stop_stretch: 0, route_elim_permille: 200 },
    TrackProfile { nb_nodes: 1000, allow_swap3: true, granularity: 30, granularity2: 40,
                   swapstar_capa_filter: 0.5, max_credit_deterioration: 20,
                   decomp_target_size: 200, decomp_nb_phases: 12, l4_permille: 600, eff_stop_threshold: 2, eff_stop_stretch: 2, route_elim_permille: 200 },
    // New on-chain tracks (n_nodes: 600/800/1000/2000/3000, announced 2026-11-18). Larger
    // instances decompose to moderate cluster counts (k ≈ n/target ≈ 7-9) with more phases
    // than the fallback preset, so the local search still gains from the decomposition that
    // the profiled small tracks get. n=3000 granularity 35/45 VERIFIED at the real 5e12
    // scored budget (judged 0.0.8, 5 nonces): +0.73% mean vs the narrower 20/30, winning 4/5
    // (nonce 3 +2.3%, nonce 5 +2.1%). The result is BUDGET-DEPENDENT: at a tight 100e9 the
    // narrower 20/30 wins 5/6 (wider neighborhood costs more per iteration, starving a small
    // budget) — always A/B at the scored 5e12, never a smaller budget, or you flip the answer.
    // swapstar_capa_filter: 0.3 on 3000 (murelan-tight); raising it is per-nonce non-robust.
    TrackProfile { nb_nodes: 2000, allow_swap3: true, granularity: 25, granularity2: 35,
                   swapstar_capa_filter: 0.5, max_credit_deterioration: 20,
                   decomp_target_size: 250, decomp_nb_phases: 8, l4_permille: 600, eff_stop_threshold: 0, eff_stop_stretch: 0, route_elim_permille: 200 },
    TrackProfile { nb_nodes: 3000, allow_swap3: true, granularity: 35, granularity2: 45,
                       swapstar_capa_filter: 0.3, max_credit_deterioration: 10,
                   decomp_target_size: 350, decomp_nb_phases: 10, l4_permille: 600, eff_stop_threshold: 2, eff_stop_stretch: 2, route_elim_permille: 200 },
];

impl Params {
    pub(super) fn preset(exploration_level: usize, data: &Problem) -> Self {
        let max_dist = data.distance_matrix.iter().copied().max().unwrap_or(1) as f64;
        let max_demand = data
            .node_data
            .iter()
            .skip(1)
            .map(|nd| nd.demand)
            .max()
            .unwrap_or(1) as f64;
        let penalty_capa = (max_dist / max_demand).clamp(1.0, 500.0).round() as usize;

        let preset = match PRESETS_BY_EXPLORATION_LEVEL.get(exploration_level) {
            Some(preset) => preset,
            None => return Self::defaults(data),
        };

        Self {
            exploration_level,
            allow_swap3: preset.allow_swap3,
            granularity: preset.granularity,
            granularity2: preset.granularity2,
            swapstar_capa_filter: 0.3,
            penalty_tw: 10,
            penalty_capa,
            target_ratio: 0.4,
            max_it_noimprov: preset.max_it_noimprov,
            max_it_total: preset.max_it_total,
            nb_it_adapt_penalties: preset.nb_it_adapt_penalties,
            nb_it_compression: preset.nb_it_compression,
            mu: preset.mu,
            mu_start: preset.mu_start,
            lambda: preset.lambda,
            nb_close: preset.nb_close,
            nb_elite: preset.nb_elite,
            crossover_srex_percent: 75,
            max_cli_srex: preset.max_cli_srex,
            regret_k: 1,
            max_credit_deterioration: 10,
            credit_scale_permille: 1000,
            selection_weight_feasible: 2,
            factor_split: 1.3,
            decomp_target_size: preset.decomp_target_size,
            decomp_nb_phases: preset.decomp_nb_phases,
            stop_distance: 0,
            giveup_at: 0.0,
            giveup_distance: 0,
            fuel_use: 0.0,
            ot_max: 0,
            ot_cap: 0.0,
            ot_window: 0,
            l1_permille: no_phase(),
            l2_permille: one_thousand(),
            l3_permille: one_thousand(),
            l4_permille: six_hundred(),
            sub_it_permille: thirty_two_hundred(),
            sub_mu_permille: one_thousand(),
            inh_k: eight(),
            inh_min_level: four(),
            sub_it_l4_permille: default_sub_it_l4_permille(),
            eff_stop_threshold: 0,
                        eff_stop_stretch: 0,
                        fuel_idle_gate: 0.0,
                        seed_salt: 0,
                        p_merge: 0.0,
                        route_elim_permille: 0,
        }
    }

    pub fn defaults(data: &Problem) -> Self {
        let mut params = Self::preset(DEFAULT_EXPLORATION_LEVEL, data);

        if let Some(profile) = TRACK_PROFILES
            .iter()
            .find(|profile| profile.nb_nodes == data.nb_nodes)
        {
            params.allow_swap3 = profile.allow_swap3;
            params.granularity = profile.granularity;
            params.granularity2 = profile.granularity2;
            params.swapstar_capa_filter = profile.swapstar_capa_filter;
            params.max_credit_deterioration = profile.max_credit_deterioration;
            params.decomp_target_size = profile.decomp_target_size;
            params.decomp_nb_phases = profile.decomp_nb_phases;
            params.l4_permille = profile.l4_permille;
            params.eff_stop_threshold = profile.eff_stop_threshold;
            params.eff_stop_stretch = profile.eff_stop_stretch;
            params.route_elim_permille = profile.route_elim_permille;
        }

        params
    }

    fn with_overrides(base: Self, hyperparameters: &Option<Map<String, Value>>, data: &Problem) -> Self {
        let map = match hyperparameters {
            Some(map) if !map.is_empty() => map,
            _ => return base,
        };
        let mut merged_params = serde_json::to_value(base).expect("Params serializable");
        if let Value::Object(ref mut obj) = merged_params {
            for (k, v) in map {
                if k != "exploration_level" {
                    obj.insert(k.clone(), v.clone());
                }
            }
            for (key, default) in [
                ("inh_k", Value::from(eight())),
                ("inh_min_level", Value::from(four())),
                ("sub_it_l4_permille", Value::from(default_sub_it_l4_permille())),
            ] {
                let valid = match obj.get(key) {
                    Some(Value::Null) => key == "sub_it_l4_permille",
                    Some(value) => value
                        .as_u64()
                        .map_or(false, |u| usize::try_from(u).is_ok()),
                    None => false,
                };
                if !valid {
                    obj.insert(key.to_string(), default);
                }
            }
        }
        serde_json::from_value(merged_params).unwrap_or_else(|_| Self::defaults(data))
    }

    pub fn initialize(hyperparameters: &Option<Map<String, Value>>, data: &Problem) -> Self {
        let requested_level = requested_exploration_level(hyperparameters);

        let base_params = match requested_level {
            Some(level) if level != DEFAULT_EXPLORATION_LEVEL => Self::preset(level, data),
            _ => Self::defaults(data),
        };

        Self::with_overrides(base_params, hyperparameters, data)
    }

    pub(super) fn initialize_at_level(
        hyperparameters: &Option<Map<String, Value>>,
        exploration_level: usize,
        data: &Problem,
    ) -> Self {
        Self::with_overrides(Self::preset(exploration_level, data), hyperparameters, data)
    }
}

fn requested_exploration_level(hyperparameters: &Option<Map<String, Value>>) -> Option<usize> {
    hyperparameters
        .as_ref()
        .and_then(|map| map.get("exploration_level"))
        .and_then(|value| match value {
            Value::Number(n) => n.as_u64().map(|u| u as usize),
            Value::String(s) => s.parse::<usize>().ok(),
            _ => None,
        })
}
