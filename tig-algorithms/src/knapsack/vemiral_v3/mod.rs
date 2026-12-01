#![allow(dead_code,unused_imports,unused_variables,unused_mut,non_snake_case,clippy::all,dangerous_implicit_autorefs)]
mod axiom;
mod donor;
use anyhow::Result;
use serde_json::{Map,Value};
use tig_challenges::knapsack::{Challenge,Solution};
fn solve_quasar(ch:&Challenge,save:&dyn Fn(&Solution)->Result<()>,hp:&Option<Map<String,Value>>,seeds:&FlowSeeds)->Result<()>{
 let mut params=hp.clone().unwrap_or_default();
 for (key,value) in [("lookahead_relink",1u64),("ils_rounds_t42",0),("t42_elites",4),("t43_elites",3)] {
  params.entry(key.to_owned()).or_insert(Value::from(value));
 }
 let matrix=std::sync::OnceLock::new();
 let stored=std::cell::RefCell::new(None);
 axiom::solve_challenge(ch,&|s|{*stored.borrow_mut()=Some(s.clone());save(s)},&Some(params),&matrix,seeds)?;
 let initial=stored.into_inner().ok_or_else(||anyhow::anyhow!("base solver saved no solution"))?;
 if ch.num_items==5000 {
  let sum_w:u64=ch.weights.iter().map(|&w|w as u64).sum();
  let budget=if sum_w>0{(ch.max_weight as u64*100/sum_w) as u32}else{10};
  let cand=if budget<=17 {
   drop(matrix);
   donor::block_search::improve(ch,&initial)
  }else{
   donor::block_search::improve_with(ch,&initial,|c,s|{
    let (q,_,min_q)=matrix.get_or_init(||axiom::build_q_flat(c));
    let mut st=axiom::FlatState::from_items(c,q,&s.items);
    axiom::polish_stage_b2_hybrid(&mut st,c,q,*min_q,48,38,18,30);
    st.to_solution()
   })
  };
  if cand.items != initial.items && donor::aim::feasible(ch,&cand.items) && donor::aim::value(ch,&cand.items)>donor::aim::value(ch,&initial.items){save(&cand)?;}
 }
 Ok(())
}

mod core_search;
mod talos;

type FlowKey = (usize, usize, usize, i32);

#[derive(Default)]
struct FlowSeeds(std::sync::OnceLock<(FlowKey, axiom::track1::QKPResult)>);

impl FlowSeeds {
    fn get(
        &self,
        key: FlowKey,
        compute: impl FnOnce() -> axiom::track1::QKPResult,
    ) -> std::borrow::Cow<'_, axiom::track1::QKPResult> {
        use std::borrow::Cow;
        if let Some((stored, result)) = self.0.get() {
            return if *stored == key { Cow::Borrowed(result) } else { Cow::Owned(compute()) };
        }
        Cow::Borrowed(&self.0.get_or_init(|| (key, compute())).1)
    }
}

type InteractionRows = Vec<Option<Option<Vec<(u16, i32)>>>>;
thread_local! {
    static UPDATE_ROWS: std::cell::RefCell<InteractionRows> = const { std::cell::RefCell::new(Vec::new()) };
}

struct UpdateScope(Option<InteractionRows>);

impl UpdateScope {
    fn new(count: usize) -> Self {
        Self(Some(UPDATE_ROWS.with(|cell| {
            cell.replace((0..count).map(|_| Default::default()).collect())
        })))
    }
}

impl Drop for UpdateScope {
    fn drop(&mut self) {
        if let Some(previous) = self.0.take() {
            UPDATE_ROWS.with(|cell| *cell.borrow_mut() = previous);
        }
    }
}

fn update_contributions(
    contributions: &mut [i32],
    matrix: &[Vec<i32>],
    items: &[usize],
    add: bool,
    dense: fn(&mut [i32], &[Vec<i32>], &[usize], bool) -> i64,
) -> i64 {
    UPDATE_ROWS.with(|cell| {
        let mut rows = cell.borrow_mut();
        if rows.len() != contributions.len() || rows.is_empty() {
            return dense(contributions, matrix, items, add);
        }
        let mut change = 0i64;
        let mut dense_start = 0;
        for (position, &item) in items.iter().enumerate() {
            let sparse = rows[item].get_or_insert_with(|| {
                let row = &matrix[item][..contributions.len()];
                let limit = row.len() / 12;
                let mut pairs = Vec::new();
                for (index, &value) in row.iter().enumerate() {
                    if value != 0 {
                        if pairs.len() == limit { return None; }
                        pairs.push((index as u16, value));
                    }
                }
                Some(pairs)
            });
            if let Some(pairs) = sparse {
                if dense_start < position {
                    change = change.wrapping_add(dense(contributions, matrix, &items[dense_start..position], add));
                }
                let value = i64::from(contributions[item]);
                change = if add { change.wrapping_add(value) } else { change.wrapping_sub(value) };
                for &(index, interaction) in pairs.iter() {
                    let slot = &mut contributions[usize::from(index)];
                    *slot = if add { slot.wrapping_add(interaction) } else { slot.wrapping_sub(interaction) };
                }
                dense_start = position + 1;
            }
        }
        if dense_start < items.len() {
            change = change.wrapping_add(dense(contributions, matrix, &items[dense_start..], add));
        }
        change
    })
}

type Solver =
    fn(&Challenge, &dyn Fn(&Solution) -> Result<()>, &Option<Map<String, Value>>, &FlowSeeds) -> Result<()>;

fn run_solver(
    solve: impl FnOnce(&Challenge, &dyn Fn(&Solution) -> Result<()>, &Option<Map<String, Value>>, &FlowSeeds) -> Result<()>,
    challenge: &Challenge,
    save: &dyn Fn(&Solution) -> Result<()>,
    parameters: &Option<Map<String, Value>>,
    previous: Option<u32>,
    seeds: &FlowSeeds,
) -> Result<(u32, Solution)> {
    let best = std::cell::RefCell::new(None);
    solve(
        challenge,
        &|solution| {
            let value = challenge.evaluate_total_value(solution)?;
            let mut best = best.borrow_mut();
            if best.as_ref().map_or(true, |(score, _)| value > *score) {
                if previous.map_or(true, |score| value > score) {
                    save(solution)?;
                }
                *best = Some((value, solution.clone()));
            }
            Ok(())
        },
        parameters,
        seeds,
    )?;
    best.into_inner()
        .ok_or_else(|| anyhow::anyhow!("Solver returned no solution"))
}

pub fn solve_challenge(
    challenge: &Challenge,
    save: &dyn Fn(&Solution) -> Result<()>,
    parameters: &Option<Map<String, Value>>,
) -> Result<()> {
    let total_weight: u64 = challenge
        .weights
        .iter()
        .map(|&weight| u64::from(weight))
        .sum();
    let low_budget = total_weight == 0 || 100 * u64::from(challenge.max_weight) < 18 * total_weight;
    let _update_scope = UpdateScope::new(if challenge.num_items == 5000 && low_budget { 5000 } else { 0 });
    let talos_first =
        challenge.num_items == 1000 && 100 * u64::from(challenge.max_weight) >= 8 * total_weight;
    let (first, second): (Solver, Solver) = if talos_first {
        (talos::solve_challenge, solve_quasar)
    } else {
        (solve_quasar, talos::solve_challenge)
    };
    let seeds = FlowSeeds::default();
    let fast = challenge.num_items == 5000 && low_budget && parameters.as_ref().map_or(true, |params| {
        params.is_empty() || params.get("search_mode").and_then(Value::as_str) == Some("fast")
    });
    let defaults;
    let primary_parameters = if fast && parameters.as_ref().map_or(true, Map::is_empty) {
        defaults = Some(Map::from_iter([("search_mode".into(), Value::from("fast"))]));
        &defaults
    } else {
        parameters
    };
    let first = run_solver(first, challenge, save, primary_parameters, None, &seeds)?;
    let second = if fast {
        run_solver(|ch, emit, hp, _| talos::track4::solve_from(ch, emit, hp, &first.1),
                   challenge, save, parameters, Some(first.0), &seeds)?
    } else {
        run_solver(second, challenge, save, parameters, Some(first.0), &seeds)?
    };
    let ((value, incumbent), (_, guide)) = if second.0 > first.0 {
        (second, first)
    } else {
        (first, second)
    };
    let candidate = core_search::recombine(challenge, &incumbent, &guide);
    if candidate.items != incumbent.items && challenge.evaluate_total_value(&candidate)? > value {
        save(&candidate)?;
    }
    Ok(())
}

pub fn help() {
    println!("Send null for track defaults. On 5000/10 use {{\"search_mode\":\"fast\"}} for speed or {{\"search_mode\":\"full\"}} for quality.");
}
