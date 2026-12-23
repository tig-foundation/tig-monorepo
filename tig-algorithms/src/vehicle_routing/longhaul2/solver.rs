use super::stopping::Stopping;
use super::genetic::Genetic;
use super::loader_tig::TigLoader;
use super::params::Params;
use super::problem::Problem;
use super::reverse_mode;
use anyhow::Result;
use rand::{rngs::SmallRng, SeedableRng};
use serde_json::{Map, Value};
use tig_challenges::vehicle_routing::*;

pub struct Solver;

/// longhaul: on the large tracks (n_nodes >= 1500) the settings every runner sends there are the defaults; any key
/// sent overrides its default. They also reach the sub-problem searches, as they do when sent.
fn large_track_settings(
    challenge: &Challenge,
    hyperparameters: &Option<Map<String, Value>>,
) -> Option<Map<String, Value>> {
    if challenge.num_nodes < super::stopping::LARGE_MIN_NODES {
        return hyperparameters.clone();
    }
    let mut map = Map::new();
    map.insert("allow_swap3".to_string(), Value::from(true));
    map.insert("decomp_nb_phases".to_string(), Value::from(4));
    map.insert("decomp_target_size".to_string(), Value::from(200));
    map.insert("granularity".to_string(), Value::from(30));
    map.insert("granularity2".to_string(), Value::from(40));
    if let Some(sent) = hyperparameters {
        for (k, v) in sent {
            map.insert(k.clone(), v.clone());
        }
    }
    Some(map)
}

impl Solver {
    fn solve(
        data: Problem,
        params: Params,
        hyperparameters: &Option<Map<String, Value>>,
        save_solution: Option<&dyn Fn(&Solution) -> Result<()>>,
        stopping: Option<Stopping>,
    ) -> Result<Option<Solution>> {
        if params.decomp_nb_phases > 0 {
            return reverse_mode::solve_reversed_mode(data, params, hyperparameters, save_solution, stopping);
        }

        let mut rng = SmallRng::from_seed(data.seed);
        let mut ga = Genetic::new(data, params);
        Ok(ga
            .run(&mut rng, save_solution, None)
            .map(|individual| Solution { routes: individual.routes }))
    }

    pub fn solve_challenge_instance(
        challenge: &Challenge,
        hyperparameters: &Option<Map<String, Value>>,
        save_solution: Option<&dyn Fn(&Solution) -> Result<()>>,
    ) -> Result<Option<Solution>> {
        let data = TigLoader::load(challenge);
        let effective = large_track_settings(challenge, hyperparameters);
        let params = Params::initialize(&effective, &data);
        let stopping = Stopping::new(challenge, hyperparameters);

        match Self::solve(data, params, &effective, save_solution, stopping) {
            Ok(Some(solution)) => Ok(Some(solution)),
            Ok(None) => Ok(None),
            Err(_) => Ok(None),
        }
    }
}
