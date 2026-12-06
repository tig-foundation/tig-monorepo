// packsat_talos - quadratic knapsack solver.
// Dispatch by (num_items, budget fraction) to a dedicated per-track engine:
// iterated local search + dynamic-programming refinement, with population search
// and an exact branch-and-bound core on the hardest tracks. Randomisation is seeded
// only from the public instance seed. Tuning is read in from_map; defaults ship.

pub mod track1;
pub mod track2;
pub mod track3;
pub mod track4;
pub mod track5;

use anyhow::Result;
use serde_json::{Map, Value};
use tig_challenges::knapsack::*;

#[derive(Clone, Debug, Default)]
pub struct Hparams {}

impl Hparams {
    pub fn for_track1() -> Self { Self::default() }
    pub fn for_track2() -> Self { Self::default() }
    pub fn for_track4() -> Self { Self::default() }
    pub fn for_track3() -> Self { Self::default() }
    pub fn for_track5() -> Self { Self::default() }
}

pub fn help() {
    println!(
        "Quadratic Knapsack solver — per-track ILS, DP, and population search\n\
         \n\
         Routing by (num_items, budget_pct):\n\
           n_items=1000, budget_pct<= 7  ->  track1\n\
           n_items=1000, budget_pct<=17  ->  track2\n\
           n_items=1000, budget_pct> 17  ->  track3\n\
           n_items=5000, budget_pct<=17  ->  track4\n\
           n_items=5000, budget_pct> 17  ->  track5\n\
         \n\
         Hyperparameters accepted by all tracks:\n\
           ils_rounds            Number of iterated-local-search perturbation rounds.\n\
           window_k               Candidate-window size for local-search exchanges.\n\
           core_half_dp           Half-width of the DP refinement core.\n\
         \n\
         Additional hyperparameters accepted by tracks 1, 2, and 3:\n\
           n_lambda_values        Resolution of the parametric breakpoint seed search.\n\
         \n\
         Additional hyperparameters accepted by track3 (1000 items, budget>17%):\n\
           n_random_starts        Number of randomized construction seeds.\n\
           n_crossover_gen        Number of population crossover generations.\n\
           sa_rounds              Simulated-annealing temperature rounds per selected member.\n\
           sa_iter                Simulated-annealing moves attempted per temperature round.\n\
           n_sa_members           Population members improved by simulated annealing.\n\
           ils_restart_interval   Stalled ILS rounds before restarting from the population.\n\
           perturb_base_frac      Base fraction of selected items removed by perturbation.\n\
           perturb_max_frac       Upper bound on perturbation removal intensity.\n\
           ils_vnd_level          Local-search mode selector.\n\
           bounded_2_2_k          Candidate limit for bounded 2-for-2 exchanges.\n\
           n_full_restarts        Number of independent population/ILS restarts.\n\
         \n\
         Example: {{\"ils_rounds\":100,\"window_k\":300,\"core_half_dp\":60}}"
    );
}

fn compute_budget_pct(challenge: &Challenge) -> u32 {
    let sum_w: u64 = challenge.weights.iter().map(|&w| w as u64).sum();
    if sum_w > 0 {
        ((challenge.max_weight as u64) * 100 / sum_w) as u32
    } else {
        10
    }
}

pub fn solve_challenge(
    challenge: &Challenge,
    save:      &dyn Fn(&Solution) -> Result<()>,
    hp:        &Option<Map<String, Value>>,
) -> Result<()> {

    let n          = challenge.num_items;
    let budget_pct = compute_budget_pct(challenge);

    match (n, budget_pct) {
        (1000, b) if b <= 7  => track1::solve(challenge, save, hp),
        (1000, b) if b <= 17 => track2::solve(challenge, save, hp),
        (1000, _)            => track3::solve(challenge, save, hp),

        (5000, b) if b <= 17 => track4::solve(challenge, save, hp),
        (5000, _)            => track5::solve(challenge, save, hp),

        _ => Err(anyhow::anyhow!(
            "QKBP dispatcher: unknown track config \
             (num_items={}, budget_pct={}). \
             Expected num_items in {{1000, 5000}}.",
            n, budget_pct
        )),
    }

}

// Reconstruct the reference value without scanning every pair of candidates
// on every exchange. For each minimum removal weight, retain the weakest
// admissible item, breaking ties in current packing order. A zero interaction
// makes this a tight bound. Only coupled pairs need the full neighbourhood.
fn reference_value(c: &Challenge) -> i64 {
    let n = c.num_items;
    let w = &c.weights;
    let q = &c.interaction_values;
    let mut order: Vec<_> = (0..n).map(|i| {
        let v = c.values[i] as i32 + q[i].iter().sum::<i32>();
        (i, v as f32 / w[i] as f32)
    }).collect();
    order.sort_by(|a,b| b.1.total_cmp(&a.1));
    let mut inside = Vec::with_capacity(n);
    let mut outside = Vec::with_capacity(n);
    let mut slack = c.max_weight;
    let mut score = 0_i64;
    let mut profit: Vec<i32> = c.values.iter().map(|&x| x as i32).collect();
    for (i,_) in order {
        if w[i] > slack { outside.push(i); continue; }
        score += i64::from(profit[i]);
        slack -= w[i];
        inside.push(i);
        for (v,&a) in profit.iter_mut().zip(&q[i]) { *v += a; }
    }
    let mut frozen = vec![0_u8;n];
    let max_w = w.iter().copied().max().unwrap_or(0) as usize;
    let mut floor = vec![(i32::MAX,usize::MAX);max_w+1];
    for turn in 0..100_u8 {
        floor.fill((i32::MAX,usize::MAX));
        for (pos,&i) in inside.iter().enumerate() {
            if frozen[i] <= turn {
                let slot = &mut floor[w[i] as usize];
                *slot = (*slot).min((profit[i],pos));
            }
        }
        for k in (0..max_w).rev() { floor[k] = floor[k].min(floor[k+1]); }
        let mut best = (0_i32,0usize,0usize);
        for (op,&i) in outside.iter().enumerate() {
            if frozen[i] > turn { continue; }
            let need = w[i].saturating_sub(slack);
            let (bound,jp) = floor[need as usize];
            if jp == usize::MAX || profit[i]-bound <= best.0 { continue; }
            if q[i][inside[jp]] == 0 {
                best = (profit[i]-bound,op,jp);
            } else {
                for (pos,&j) in inside.iter().enumerate() {
                    if w[j] < need || frozen[j] > turn { continue; }
                    let gain = profit[i]-profit[j]-q[i][j];
                    if gain > best.0 { best = (gain,op,pos); }
                }
            }
        }
        if best.0 == 0 { break; }
        let a = outside.swap_remove(best.1);
        let b = inside.swap_remove(best.2);
        inside.push(a); outside.push(b);
        slack = slack + w[b] - w[a];
        score += i64::from(best.0);
        frozen[a]=turn+3; frozen[b]=turn+3;
        for ((v,&x),&y) in profit.iter_mut().zip(&q[a]).zip(&q[b]) { *v += x-y; }
    }
    score
}

// Quality estimates are in millionths. Search remains deterministic and
// needs no network access. Explicit profiles retain the original behaviour.
fn search_reference(c:&Challenge, hp:&Option<Map<String,Value>>) -> i64 {
    if hp.as_ref().is_some_and(|m| !m.is_empty()) { return 0; }
    reference_value(c)
}
fn worth_continuing(value:i64, base:i64, track:u8, rounds:usize) -> bool {
    if base<=0 || value<=0 { return true; }
    let q = (value-base)*1_000_000/base;
    let (target, headroom, mut reach) = match track {
        1 => (467_500, 1_600, 18_000),
        2 => (235_500, 900, 11_000),
        3 => (53_400, 380, 3_800),
        4 => (164_500, 1_450, 8_500),
        _ => (50_900, 600, 3_300),
    };
    if rounds >= 6 { reach=reach*2/3; }
    if rounds >= 14 { reach/=2; }
    if rounds >= 28 { reach/=2; }
    q < target+headroom && q >= target-reach
}


// The first local optimum gives a useful, but less precise, progress signal
// than a completed population. Leave a wider range for possible improvements.
fn needs_population(value:i64, base:i64, track:u8) -> bool {
    if base <= 0 || value <= 0 { return true; }
    let quality = (value-base)*1_000_000/base;
    match track {
        1 => (430_000..469_100).contains(&quality),
        2 => (214_000..236_400).contains(&quality),
        3 => quality < 53_780,
        _ => true,
    }
}

#[derive(Clone,Copy)]
struct Group { merit:i64, ids:[usize;3], len:usize }
impl Group {
    fn items(&self) -> &[usize] { &self.ids[..self.len] }
}

// Construct two weight-indexed lists of small changes. For either an
// insertion or a deletion the edges inside a group are positive corrections
// to the sum of signed marginal gains. Edges across the two groups can only
// lower the combined gain, so the sorted lists give inexpensive upper bounds.
fn exchanges(c:&Challenge, gain:&[i64], inside:&[bool], remove:bool) -> Vec<Vec<Group>> {
    let mut by_weight = vec![Vec::new();11];
    for i in 0..c.num_items {
        if inside[i] == remove { by_weight[c.weights[i] as usize].push(i); }
    }
    let sign = if remove { -1 } else { 1 };
    let mut pool=Vec::new();
    for bucket in &mut by_weight {
        bucket.sort_unstable_by_key(|&i|(-sign*gain[i],i));
        pool.extend(bucket.iter().copied().take(6));
    }
    let mut best:Vec<Vec<Group>>=vec![Vec::new();31];
    let mut push=|weight:usize,g:Group| {
        let band=&mut best[weight];
        if band.len()==12 && g.merit<=band[11].merit {return;}
        let pos=band.partition_point(|other|other.merit>=g.merit);
        band.insert(pos,g);
        band.truncate(12);
    };
    push(0,Group{merit:0,ids:[0;3],len:0});
    let q=&c.interaction_values;
    for (u,&a) in pool.iter().enumerate() {
        let wa=c.weights[a] as usize;
        let ga=sign*gain[a];
        push(wa,Group{merit:ga,ids:[a,0,0],len:1});
        for (v,&b) in pool.iter().enumerate().skip(u+1) {
            let wab=wa+c.weights[b] as usize;
            let gab=ga+sign*gain[b]+i64::from(q[a][b]);
            push(wab,Group{merit:gab,ids:[a,b,0],len:2});
            for &d in &pool[v+1..] {
                let g=gab+sign*gain[d]+i64::from(q[a][d]+q[b][d]);
                push(wab+c.weights[d] as usize,Group{merit:g,ids:[a,b,d],len:3});
            }
        }
    }
    best
}

// Use a dense membership vector and fixed summation order here. Building
// a randomly seeded hash table in a metered algorithm changes fuel across runs.
fn checked_value(c:&Challenge, s:&Solution) -> Option<i64> {
    let mut seen=vec![false;c.num_items];
    let mut remaining=c.max_weight;
    let mut result=0_i64;
    for (pos,&i) in s.items.iter().enumerate() {
        if i>=c.num_items || seen[i] {return None;}
        seen[i]=true;
        remaining=remaining.checked_sub(c.weights[i])?;
        result+=i64::from(c.values[i]);
        let row=&c.interaction_values[i];
        for &j in &s.items[..pos] {result+=i64::from(row[j]);}
    }
    Some(result)
}

fn refine_boundary(c:&Challenge, solution:Option<Solution>, base:i64, track:u8) -> Option<Solution> {
    let Some(mut sol)=solution else{return None};
    if base<=0 {return Some(sol);}
    let (target,width)=match track {
        1=>(467_500,7_000), 2=>(235_500,4_000), 3=>(53_400,1_500),
        4=>(164_500,4_000), _=>(50_900,1_800)
    };
    let mut score=checked_value(c,&sol)?;
    for _ in 0..2 {
        let gap=target-(score-base)*1_000_000/base;
        if !(-width/4..=width).contains(&gap) {break;}
        let mut inside=vec![false;c.num_items];
        let mut gain:Vec<i64>=c.values.iter().map(|&x|i64::from(x)).collect();
        let mut slack=c.max_weight as usize;
        for &i in &sol.items {
            inside[i]=true;
            slack-=c.weights[i] as usize;
            for (a,&b) in gain.iter_mut().zip(&c.interaction_values[i]) {*a+=i64::from(b);}
        }
        let take=exchanges(c,&gain,&inside,true);
        let add=exchanges(c,&gain,&inside,false);
        let mut best=0;
        let mut choice=None;
        for (w,removes) in take.iter().enumerate() {
            for inserts in add.iter().take(w+slack+1) {
                for r in removes {
                    for a in inserts {
                        let mut delta=r.merit+a.merit;
                        if delta<=best {break;}
                        for &i in r.items() {
                            for &j in a.items(){delta-=i64::from(c.interaction_values[i][j]);}
                        }
                        if delta>best {choice=Some((*r,*a));best=delta;}
                    }
                }
            }
        }
        let Some((r,a))=choice else{break};
        let mut items=sol.items.clone();
        items.retain(|i|!r.items().contains(i));
        items.extend_from_slice(a.items());
        let next=Solution{items};
        if checked_value(c,&next)!=Some(score+best) {break;}
        score+=best;
        sol=next;
    }
    Some(sol)
}
