// v6 Track2 lineage with a112 give-up reference, a125 cache helpers and v7-family controller/rescue changes.
// vars is a deferred snapshot while an attempt searches. Gain/loss
// orientation, not vars, drives flips; restore only before original observations.
// In COMPACT mode all appearance/age penalties lie in [-50,255].
// After excluding zero counts and consuming the ORIGINAL noise word, the
// first break-one variable strictly beats every candidate whose count>=2.
// The original greedy loop stops on minimum one, so later ties are not read.
// Raw degrees>255 retain the original full arithmetic branch unchanged.
// Integer equivalence: x<best && x<=12 iff x<min(best,13).
// best changes only on strict baseline record events; cache this derived limit
// on every such write, including initial state, periodic checks and attempt end.
// Copies and best_unsat values stay at exactly the same events.
use super::donor_kernel::phase_div;
use super::donor_kernel::exact_coin::ExactCoin;
// Retained-clause degree<=nc<=32002 on this track, so u16 appearances
// preserve every value. Age is only observed through min(age/2,50); u8 and
// u16 saturation are indistinguishable after age 100 and reset identically.
use super::donor_kernel::paged_flip_ranges::FlipRanges;
// Best snapshots are copied only on the baseline's strict-improvement events.
// best_unsat strictly decreases globally, so the total number of copies is
// bounded by its initial value. No per-flip history is necessary: the saved
// snapshot is not read by move selection within an attempt.
use super::donor_kernel::paged_small_order::ClauseOrder;
use super::donor_kernel::exact_div;
use super::donor_kernel::paged_cache::{SmallBreakCache,Byte13BreakCache,CacheOps};
use rand::{rngs::SmallRng, Rng, SeedableRng};
use tig_challenges::satisfiability::Challenge;

// Capture only at the first original segment boundary. The live baseline
// continues from the same state; a failed best-unsat==1 case may later resume
// the independent fixed-restart branch without replaying its common prefix.
struct RestartCheckpoint {
    rng: SmallRng,
    best_vars: Vec<bool>,
    best_unsat: usize,
    order: ClauseOrder,
    consumed_rounds: usize,
    giveup_latched: bool,
}
const ENABLE_RESCUE: bool = true;


#[inline(always)]
unsafe fn apply_flip<C:CacheOps,const PACKED_METADATA:bool>(
    v_idx: usize,
    all_data:&[u32],
    ranges:&mut FlipRanges,
    cache: &mut C,
    residual: &mut Vec<u32>,
    unsat_count: &mut usize,
    metadata: &mut [u16],
    var_age: &mut [u8],
) {

    let (is,ie,ds,de)=ranges.flip(v_idx);
    let ia=all_data;let da=all_data;

    let gains=cache.gain_many(ia.get_unchecked(is..ie),v_idx);
    residual.reserve(de-ds);
    let old_len=residual.len();
    let appended=cache.lose_many(da.get_unchecked(ds..de),v_idx,residual.as_mut_ptr().add(old_len));
    residual.set_len(old_len+appended);
    cache.set_break(v_idx,gains);
    *unsat_count=*unsat_count+appended-gains as usize;

    set_selector_age::<PACKED_METADATA>(v_idx, 0, metadata, var_age);

}

#[inline(always)]
unsafe fn set_selector_age<const PACKED_METADATA:bool>(
    v: usize, value: u8, metadata: &mut [u16], var_age: &mut [u8],
) {
    if PACKED_METADATA {
        let word = metadata.get_unchecked_mut(v);
        *word = (*word & 0xff00) | value as u16;
    } else {
        *var_age.get_unchecked_mut(v) = value;
    }
}

#[inline(always)]
unsafe fn increment_selector_age<const PACKED_METADATA:bool>(
    v: usize, metadata: &mut [u16], var_age: &mut [u8],
) {
    if PACKED_METADATA {
        let word = metadata.get_unchecked_mut(v);
        let age = (*word as u8).saturating_add(1);
        *word = (*word & 0xff00) | age as u16;
    } else {
        let age = var_age.get_unchecked_mut(v);
        *age = age.saturating_add(1);
    }
}

/// Solves the SAT problem using SLS with Adaptive Phase Saving on Restarts.
/// Variables with higher appearance counts or polarity skew have a higher
/// probability of maintaining their phase (`best_vars`) during restarts.
pub(super) fn solve(
    challenge: &Challenge,
) -> Option<Vec<bool>> {
    let nv=challenge.num_variables;
    let mut degree=vec![0u32;nv];
    for orig in &challenge.clauses {for &l in orig {degree[(l.abs()-1)as usize]+=1;}}
    if nv<=8192 && degree.iter().all(|&d|d<=255) {
        if (nv, challenge.clauses.len()) == (7500, 32002) {
            solve_impl::<Byte13BreakCache,true,false,true>(challenge,None)
        } else {
            solve_impl::<Byte13BreakCache,true,false,false>(challenge,None)
        }
    } else {solve_impl::<SmallBreakCache,false,false,false>(challenge,None)}
}
fn solve_impl<C:CacheOps,const COMPACT:bool,const WEIGHTED_RESCUE:bool,const PACKED_METADATA:bool>(
    challenge: &Challenge,
    resume: Option<RestartCheckpoint>,
) -> Option<Vec<bool>> {
    let resumed = resume.is_some();
    let nv = challenge.num_variables;
    let neutral_tabu = !WEIGHTED_RESCUE
        && (nv, challenge.clauses.len()) == (7500, 32002);
    let mut rng = SmallRng::seed_from_u64(u64::from_le_bytes(challenge.seed[..8].try_into().unwrap()));

    let mut p_cnt = vec![0u32; nv];
    let mut n_cnt = vec![0u32; nv];
    let mut compact_clauses = Vec::with_capacity(challenge.clauses.len());
    let mut compact_len = Vec::with_capacity(challenge.clauses.len());
    let mut total_lits = 0usize;

    for orig in &challenge.clauses {
        let (a, b, c) = (orig[0], orig[1], orig[2]);
        if a == -b || a == -c || b == -c { continue; }

        let mut lits = [0i32; 3];
        let mut len = 1usize;
        lits[0] = a;

        let va = (a.abs() - 1) as usize;
        if a > 0 { p_cnt[va] += 1; } else { n_cnt[va] += 1; }

        if b != a {
            lits[len] = b;
            len += 1;
            let vb = (b.abs() - 1) as usize;
            if b > 0 { p_cnt[vb] += 1; } else { n_cnt[vb] += 1; }
        }
        if c != a && c != b {
            lits[len] = c;
            len += 1;
            let vc = (c.abs() - 1) as usize;
            if c > 0 { p_cnt[vc] += 1; } else { n_cnt[vc] += 1; }
        }

        total_lits += len;
        compact_clauses.push(lits);
        compact_len.push(len as u8);
    }

    let nc = compact_clauses.len();

    let mut p_off = vec![0u32; nv + 1];
    let mut n_off = vec![0u32; nv + 1];
    for v in 0..nv {
        p_off[v + 1] = p_off[v] + p_cnt[v];
        n_off[v + 1] = n_off[v] + n_cnt[v];
    }
    let mut p_data = vec![0u32; p_off[nv] as usize];
    let mut n_data = vec![0u32; n_off[nv] as usize];

    let mut p_pos = p_off[..nv].to_vec();
    let mut n_pos = n_off[..nv].to_vec();
    let mut cl = Vec::with_capacity(total_lits);
    let mut co = Vec::with_capacity(nc + 1);
    co.push(0u32);
    for (ci, lits) in compact_clauses.iter().enumerate() {
        let ci_u32 = ci as u32;
        let len = compact_len[ci] as usize;
        for j in 0..len {
            let lit = lits[j];
            let v = (lit.abs() - 1) as usize;
            if lit > 0 {
                p_data[p_pos[v] as usize] = ci_u32;
                p_pos[v] += 1;
            } else {
                n_data[n_pos[v] as usize] = ci_u32;
                n_pos[v] += 1;
            }
        }
        cl.extend_from_slice(&lits[..len]);
        co.push(cl.len() as u32);
    }

    let density = nc as f64 / nv as f64;
    let max_fuel = super::DONOR_SEARCH_BUDGET;

    let mut var_appearances: Vec<u16> = (0..nv)
        .map(|v| (p_cnt[v] + n_cnt[v]) as u16)
        .collect();

    let max_app = *var_appearances.iter().max().unwrap_or(&1) as f64;
    let base_keep_prob = if nv <= 20000 { 0.15 } else { 0.09 };

    let phase_save_threshold: Vec<u32> = (0..nv).map(|v| {
        let app = var_appearances[v] as f64;
        let np = p_cnt[v] as f64;
        let nn = n_cnt[v] as f64;
        let skew = if np + nn > 0.0 { (np - nn).abs() / (np + nn) } else { 0.0 };
        let prob = (base_keep_prob + 0.35 * (app / max_app) + 0.25 * skew).clamp(0.0, 0.90);
        (prob * 4294967295.0) as u32
    }).collect();

    // Only the exact COMPACT primary route packs these words. Raw degrees
    // are at most 255; phase-save probabilities above use the original counts.
    if PACKED_METADATA {
        for appearance in &mut var_appearances {
            *appearance <<= 8;
        }
    }

    let avg_clause_size = cl.len() as f64 / nc as f64;
    let difficulty_factor = density * avg_clause_size.sqrt();
    let scale_factor = if nv > 25000 { 1.5 } else { 1.0 };
    let base_fuel = (2000.0 + 100.0 * difficulty_factor) * (nv as f64).sqrt() * scale_factor;
    let flip_fuel = (200.0 + difficulty_factor) / scale_factor;
    let remaining = (max_fuel - base_fuel).max(0.0);
    let max_flips = if flip_fuel > 0.0 { (remaining / flip_fuel) as usize } else { 0 };

    let nad = 1.0;
    let random_threshold = if nv >= 30000 { 0.01 } else { 0.003 };

    let base_prob: f64 = 0.52;
    let max_random_prob: f64 = 0.9;
    let smoothing_factor: f64 = 0.8;

    let large_problem_scale = ((nv as f64 - 25000.0) / 35000.0).max(0.0).min(1.0);
    let base_interval = 60.0 - 30.0 * large_problem_scale;
    let min_interval = if large_problem_scale > 0.0 { 15.0 } else { 25.0 };
    let density_factor_ci = if density > 4.0 { 1.2 } else { 1.0 };
    let check_interval = (base_interval * density_factor_ci * (1.0 + (density / 3.0).ln().max(0.0))).max(min_interval) as usize;
    let variance_interval = 1000usize;

    let raw_restarts = if nv <= 12000 { 4usize } else if nv <= 40000 { 3usize } else { 2usize };
    let restart_attempts = raw_restarts
        .saturating_sub(if density > 5.0 { 1 } else { 0 })
        .max(1)
        .min(max_flips.max(1));

    let mut best_unsat = nc + 1;
    let mut record_limit=best_unsat.min(13);
    let mut best_vars = vec![false; nv];
    let mut vars = vec![false; nv];
    let mut num_good = vec![0u8; nc];
    let mut residual: Vec<u32> = Vec::with_capacity(nc);
    let mut var_age = vec![0u8; if PACKED_METADATA { 0 } else { nv }];

    let mut order = ClauseOrder::new(&cl, &co);
    let mut all_off=Vec::with_capacity(nv+1);let mut p_bound=Vec::with_capacity(nv);
    let mut all_data=Vec::with_capacity(p_data.len()+n_data.len());all_off.push(0u32);
    for v in 0..nv {
        all_data.extend_from_slice(&p_data[p_off[v]as usize..p_off[v+1]as usize]);
        p_bound.push(all_data.len()as u32);
        all_data.extend_from_slice(&n_data[n_off[v]as usize..n_off[v+1]as usize]);
        all_off.push(all_data.len()as u32);
    }
    let all_data=super::donor_kernel::large_buffer::from_slice(&all_data);
    let mut giveup_latched = false;
    let mut giveup_abandon = false;
    let mut consumed_rounds = 0usize;
    let mut checkpoint: Option<RestartCheckpoint> = None;
    let start_attempt = if let Some(saved) = resume {
        rng = saved.rng;
        best_vars = saved.best_vars;
        best_unsat = saved.best_unsat;
        record_limit = best_unsat.min(13);
        order = saved.order;
        consumed_rounds = saved.consumed_rounds;
        giveup_latched = saved.giveup_latched;
        1
    } else { 0 };
    for attempt in start_attempt..restart_attempts {
        if consumed_rounds >= max_flips { break; }
        let mut attempt_budget = if restart_attempts == 1 {
            max_flips
        } else {
            max_flips / restart_attempts
                + if attempt < (max_flips % restart_attempts) { 1 } else { 0 }
        };
        attempt_budget = attempt_budget.min(max_flips - consumed_rounds);
        let attempt_random_threshold = if attempt == 0 {
            random_threshold
        } else {
            (random_threshold * (1.0 + 0.45 * attempt as f64)).min(0.08)
        };
        let attempt_relax = if attempt == 0 {
            0.0
        } else {
            (0.06 * attempt as f64).min(0.18)
        };

        vars.fill(false);
        for v in 0..nv {
            let np = p_cnt[v] as usize;
            let nn = n_cnt[v] as usize;
            if nn == 0 && np > 0 { vars[v] = true; continue; }
            if np == 0 && nn > 0 { continue; }
            let vad = if nn > 0 { np as f64 / nn as f64 } else { nad + 1.0 };
            if vad <= nad {
                vars[v] = rng.gen_bool(attempt_random_threshold);
            } else {
                let bias_prob = (np as f64 + 0.25) / ((np + nn) as f64 + 1.2);
                let prob = (bias_prob * (1.0 - attempt_relax) + 0.5 * attempt_relax).clamp(0.0, 1.0);
                vars[v] = rng.gen_bool(prob);
            }
        }

        if attempt > 0 && best_unsat < nc {
            for v in 0..nv {
                if p_cnt[v] > 0 && n_cnt[v] > 0 && rng.gen::<u32>() < phase_save_threshold[v] {
                    vars[v] = best_vars[v];
                }
            }
        }


        num_good.fill(0);
        residual.clear();
        for i in 0..nc {
            let s = co[i] as usize;
            let e = co[i + 1] as usize;
            let mut ng = 0u8;
            for j in s..e {
                let l = cl[j];
                let v = (l.abs() - 1) as usize;
                if (l > 0 && vars[v]) || (l < 0 && !vars[v]) {
                    ng += 1;
                }
            }
            num_good[i] = ng;
            if ng == 0 {
                residual.push(i as u32);
            }
        }
        let mut unsat_count = residual.len();

        if unsat_count < best_unsat {
            best_unsat = unsat_count;
                        record_limit=best_unsat.min(13);
            best_vars.copy_from_slice(&vars);
        }
        if unsat_count == 0 {
            return super::verified_assignment(challenge, vars);
        }

        let mut current_prob = base_prob;
        if PACKED_METADATA {
            for metadata in &mut var_appearances {
                *metadata &= 0xff00;
            }
        } else {
            var_age.fill(0);
        }
        let mut rounds = 0usize;
        // Restarts and checkpoint resumes start with empty flip history.
        let mut last_var = usize::MAX;
        let mut last_neutral = false;
        let mut stagnation = 0usize;
        let mut max_unsat_window = unsat_count;
        let mut min_unsat_window = unsat_count;
        let mut extension_best = unsat_count;
        // The old loop checks control once before its periodic events. A kick
        // can change unsat at the same round without a second control check.
        // Batching must not accidentally observe that intermediate state.
        let mut observed_round = usize::MAX;

        let mut coin=ExactCoin::new(current_prob);
        let mut cache = C::new(nv, &cl, &co, &vars);
        let mut ranges=FlipRanges::new(&all_off,&p_bound,&vars);
        let mut pair_search=super::donor_pairs::Pairs::new();
        let mut next_pair=65536usize;
        let mut next_check_interval = check_interval;
        let mut next_variance_interval = variance_interval;
        unsafe {
            // The control events occur before the flip at their exact
            // original round. Capacity-only boundaries do not trigger events.
            if rounds<attempt_budget && unsat_count>0{
                if check_interval==0{let _=rounds%check_interval;}
                if variance_interval==0{let _=rounds%variance_interval;}
            }
            let max_loss_per_flip=(0..nv).map(|v|(p_bound[v]-all_off[v]).max(all_off[v+1]-p_bound[v])as usize).max().unwrap_or(0);
            let capacity_batch_limit=(4096usize/max_loss_per_flip.max(1)).max(1).min(64);
            macro_rules! observe_original_round {
                ($exit:lifetime) => {
                    if observed_round != rounds {
                        if unsat_count == 0 { break $exit; }
                        extension_best = extension_best.min(unsat_count);
                        if rounds >= attempt_budget {
                            if resumed { break $exit; }
                            if ENABLE_RESCUE && attempt == 0 && checkpoint.is_none()
                                && extension_best <= 16 && consumed_rounds + rounds < max_flips {
                                let phase = if unsat_count < best_unsat {
                                    ranges.restore_variables(&all_off,&p_bound,&mut vars);
                                    vars.clone()
                                } else { best_vars.clone() };
                                checkpoint = Some(RestartCheckpoint {
                                    rng: rng.clone(), best_vars: phase,
                                    best_unsat: best_unsat.min(unsat_count), order: order.clone(),
                                    consumed_rounds: consumed_rounds + rounds, giveup_latched,
                                });
                            }
                            let remaining = max_flips - consumed_rounds - rounds;
                            if remaining == 0 || extension_best > 16 { break $exit; }
                            attempt_budget += (max_flips / restart_attempts).max(1).min(remaining);
                            extension_best = unsat_count;
                        }
                        if !giveup_latched {
                            if unsat_count <= 16 { giveup_latched = true; }
                            else if rounds >= 67_500_000 {
                                giveup_abandon = true;
                                break $exit;
                            }
                        }
                        observed_round = rounds;
                    }
                }
            }
            'attempt_search: loop{
                observe_original_round!('attempt_search);
                // Every budget/deadline event is a batch boundary. Inside the
                // phase, only unsat minima and the monotone latch can change.
                let mut event_end=next_check_interval.min(next_variance_interval).min(attempt_budget);
                if !giveup_latched { event_end=event_end.min(67_500_000); }
                if rounds>=next_pair {
                    next_pair=rounds.saturating_add(65536);
                    if unsat_count>0 && unsat_count<=7 && rounds+1<event_end {
                        ranges.restore_variables(&all_off,&p_bound,&mut vars);
                        let mut bad:Vec<u32>=residual.iter().copied().filter(|&c|cache.good(c as usize)==0).collect();bad.sort_unstable();bad.dedup();assert_eq!(bad.len(),unsat_count);
                        if let Some(m)=pair_search.select(&cl,&co,&all_off,&all_data,&vars,&bad,best_unsat,|v|cache.breaks_of(v)) {
                            let before=unsat_count;
                            apply_flip::<C,PACKED_METADATA>(m.first,&all_data,&mut ranges,&mut cache,&mut residual,&mut unsat_count,&mut var_appearances,&mut var_age);
                            set_selector_age::<PACKED_METADATA>(m.first,1,&mut var_appearances,&mut var_age);
                            assert_eq!(unsat_count,before);assert!(cache.breaks_of(m.second)<m.second_make);
                            apply_flip::<C,PACKED_METADATA>(m.second,&all_data,&mut ranges,&mut cache,&mut residual,&mut unsat_count,&mut var_appearances,&mut var_age);
                            set_selector_age::<PACKED_METADATA>(m.second,1,&mut var_appearances,&mut var_age);
                            let _:usize=rng.gen();let _:usize=rng.gen();rounds+=2;
                            debug_assert_eq!(unsat_count as i32-before as i32,m.expected_delta);
                            if neutral_tabu {
                                last_var = m.second;
                                last_neutral = false;
                            }
                            extension_best=extension_best.min(unsat_count);giveup_latched=true;
                            max_unsat_window=max_unsat_window.max(before);min_unsat_window=min_unsat_window.min(unsat_count);
                            if unsat_count<record_limit {best_unsat=unsat_count;record_limit=best_unsat.min(13);ranges.restore_variables(&all_off,&p_bound,&mut vars);best_vars.copy_from_slice(&vars);}
                            continue;
                        }
                    }
                }
                event_end=event_end.min(next_pair);
                let phase_start=rounds;
                let steps=(event_end-rounds).min(capacity_batch_limit);
                residual.reserve(steps*max_loss_per_flip);
                let batch_end=rounds+steps;
                // Events/kicks are outside this bounded main phase.
                // At most steps*max_loss_per_flip new IDs can be appended.
                let small=residual.len().checked_add(steps*max_loss_per_flip).map_or(false,|n|n<phase_div::LIMIT);
                if small{
                while (rounds<batch_end) & (unsat_count!=0){
                // The boundary controller already observed phase_start, before
                // any same-round kick. Observe only subsequent main-loop entries.
                if rounds!=phase_start {
                    extension_best=extension_best.min(unsat_count);
                    if !giveup_latched && unsat_count<=16 { giveup_latched=true; }
                }
                if unsat_count > max_unsat_window { max_unsat_window = unsat_count; }
                if unsat_count < min_unsat_window { min_unsat_window = unsat_count; }

                let rand_val = rng.gen::<usize>();
                // Positive exact unsat_count at main-loop entry proves
                // at least one live residual ID. Removing only satisfied IDs
                // cannot empty the list before a valid clause is selected.
                let cid=loop{
                    let id=phase_div::rem_nonzero_small(rand_val,residual.len());
                    let c=*residual.get_unchecked(id)as usize;
                    if cache.good(c)>0{
                        let last=residual.len()-1;let ptr=residual.as_mut_ptr();ptr.add(id).write(*ptr.add(last));residual.set_len(last);
                    }else{break c;}
                };


                let cs = 0usize;
                let ce = order.len(cid);
                let clen = ce - cs;

                let pivot_word = if COMPACT && PACKED_METADATA && neutral_tabu
                    && clen == 3 && residual.len() % 3 == 0 {
                    rand_val ^ (rand_val >> (usize::BITS / 2))
                } else { rand_val };
                if clen>1{order.swap(cid,0,exact_div::clause_rem(pivot_word,clen));}

            let vv=order.variables(cid);
            let v_idx=if COMPACT && PACKED_METADATA && neutral_tabu && last_neutral && clen==3 {
                let tabu0 = vv[0] == last_var;
                let tabu1 = vv[1] == last_var;
                let tabu2 = vv[2] == last_var;
                if tabu0 | tabu1 | tabu2 {
                    let a=if tabu0{vv[1]}else{vv[0]};
                    let b=if tabu2{vv[1]}else{vv[2]};
                    choose_shape::<C,COMPACT,2>([a,b,0],2,&cache,&coin,&mut rng,&var_appearances,&var_age)
                } else {
                    choose_shape::<C,COMPACT,3>(vv,clen,&cache,&coin,&mut rng,&var_appearances,&var_age)
                }
            } else if neutral_tabu && last_neutral && clen>1 && vv[..clen].contains(&last_var) {
                let mut candidates = [0usize; 3];
                let mut candidate_count = 0usize;
                for &v in &vv[..clen] {
                    if v != last_var {
                        candidates[candidate_count] = v;
                        candidate_count += 1;
                    }
                }
                choose_shape::<C,COMPACT,0>(candidates,candidate_count,&cache,&coin,&mut rng,&var_appearances,&var_age)
            } else {
                if WEIGHTED_RESCUE {choose_weighted::<C,COMPACT,0>(vv,clen,&cache,&coin,&mut rng,&var_appearances,&var_age)} else {if clen==3{choose_shape::<C,COMPACT,3>(vv,clen,&cache,&coin,&mut rng,&var_appearances,&var_age)}else{choose_short::<C,COMPACT>(vv,clen,&cache,&coin,&mut rng,&var_appearances,&var_age)}}
            };
                let before = unsat_count;
                apply_flip_main(
                    v_idx,
                    &all_data,&mut ranges,

                    &mut cache,
                    &mut residual,
                    &mut unsat_count,
                    &mut var_age,

                );
                update_selector_ages::<PACKED_METADATA>(v_idx,vv,clen,&mut var_appearances,&mut var_age);


                if neutral_tabu {
                    last_var = v_idx;
                    last_neutral = unsat_count == before;
                }
                rounds += 1;
                if unsat_count < record_limit {
                    best_unsat = unsat_count;
                        record_limit=best_unsat.min(13);
                    ranges.restore_variables(&all_off,&p_bound,&mut vars);
                    best_vars.copy_from_slice(&vars);
                }

                }
                }else{
                while (rounds<batch_end) & (unsat_count!=0){
                // The boundary controller already observed phase_start, before
                // any same-round kick. Observe only subsequent main-loop entries.
                if rounds!=phase_start {
                    extension_best=extension_best.min(unsat_count);
                    if !giveup_latched && unsat_count<=16 { giveup_latched=true; }
                }
                if unsat_count > max_unsat_window { max_unsat_window = unsat_count; }
                if unsat_count < min_unsat_window { min_unsat_window = unsat_count; }

                let rand_val = rng.gen::<usize>();
                // Positive exact unsat_count at main-loop entry proves
                // at least one live residual ID. Removing only satisfied IDs
                // cannot empty the list before a valid clause is selected.
                let cid=loop{
                    let id=exact_div::rem(rand_val,residual.len());
                    let c=*residual.get_unchecked(id)as usize;
                    if cache.good(c)>0{
                        let last=residual.len()-1;let ptr=residual.as_mut_ptr();ptr.add(id).write(*ptr.add(last));residual.set_len(last);
                    }else{break c;}
                };


                let cs = 0usize;
                let ce = order.len(cid);
                let clen = ce - cs;

                let pivot_word = if COMPACT && PACKED_METADATA && neutral_tabu
                    && clen == 3 && residual.len() % 3 == 0 {
                    rand_val ^ (rand_val >> (usize::BITS / 2))
                } else { rand_val };
                if clen>1{order.swap(cid,0,exact_div::clause_rem(pivot_word,clen));}

            let vv=order.variables(cid);
            let v_idx=if COMPACT && PACKED_METADATA && neutral_tabu && last_neutral && clen==3 {
                let tabu0 = vv[0] == last_var;
                let tabu1 = vv[1] == last_var;
                let tabu2 = vv[2] == last_var;
                if tabu0 | tabu1 | tabu2 {
                    let a=if tabu0{vv[1]}else{vv[0]};
                    let b=if tabu2{vv[1]}else{vv[2]};
                    choose_shape::<C,COMPACT,2>([a,b,0],2,&cache,&coin,&mut rng,&var_appearances,&var_age)
                } else {
                    choose_shape::<C,COMPACT,3>(vv,clen,&cache,&coin,&mut rng,&var_appearances,&var_age)
                }
            } else if neutral_tabu && last_neutral && clen>1 && vv[..clen].contains(&last_var) {
                let mut candidates = [0usize; 3];
                let mut candidate_count = 0usize;
                for &v in &vv[..clen] {
                    if v != last_var {
                        candidates[candidate_count] = v;
                        candidate_count += 1;
                    }
                }
                choose_shape::<C,COMPACT,0>(candidates,candidate_count,&cache,&coin,&mut rng,&var_appearances,&var_age)
            } else {
                if WEIGHTED_RESCUE {choose_weighted::<C,COMPACT,0>(vv,clen,&cache,&coin,&mut rng,&var_appearances,&var_age)} else {if clen==3{choose_shape::<C,COMPACT,3>(vv,clen,&cache,&coin,&mut rng,&var_appearances,&var_age)}else{choose_short::<C,COMPACT>(vv,clen,&cache,&coin,&mut rng,&var_appearances,&var_age)}}
            };
                let before = unsat_count;
                apply_flip_main(
                    v_idx,
                    &all_data,&mut ranges,

                    &mut cache,
                    &mut residual,
                    &mut unsat_count,
                    &mut var_age,

                );
                update_selector_ages::<PACKED_METADATA>(v_idx,vv,clen,&mut var_appearances,&mut var_age);


                if neutral_tabu {
                    last_var = v_idx;
                    last_neutral = unsat_count == before;
                }
                rounds += 1;
                if unsat_count < record_limit {
                    best_unsat = unsat_count;
                        record_limit=best_unsat.min(13);
                    ranges.restore_variables(&all_off,&p_bound,&mut vars);
                    best_vars.copy_from_slice(&vars);
                }

                }
                }
                if unsat_count==0{break 'attempt_search;}
                if rounds<event_end{continue;}
                observe_original_round!('attempt_search);
                if unsat_count > max_unsat_window { max_unsat_window = unsat_count; }
                if unsat_count < min_unsat_window { min_unsat_window = unsat_count; }


                if rounds==next_check_interval{
                    next_check_interval=next_check_interval.checked_add(check_interval).unwrap_or(usize::MAX);


                    if unsat_count < best_unsat {
                        best_unsat = unsat_count;
                        record_limit=best_unsat.min(13);
                        ranges.restore_variables(&all_off,&p_bound,&mut vars);
                    best_vars.copy_from_slice(&vars);
                    }

                }
                if rounds==next_variance_interval{
                    next_variance_interval=next_variance_interval.checked_add(variance_interval).unwrap_or(usize::MAX);


                    let variance = max_unsat_window.saturating_sub(min_unsat_window);

                    if variance <= 2 {
                        stagnation += 1;
                        current_prob = (current_prob + 0.15).min(max_random_prob);
                    } else if variance <= 6 {
                        stagnation += 1;
                        current_prob = (current_prob + 0.05).min(max_random_prob);
                    } else if variance >= 20 {
                        stagnation = 0;
                        current_prob = base_prob;
                    } else {
                        stagnation = 0;
                        current_prob = current_prob * smoothing_factor + base_prob * (1.0 - smoothing_factor);
                    }

                    if stagnation >= 3 {
                        let kicks = if stagnation >= 6 { 8 } else { 4 };
                        for _ in 0..kicks {
                            if residual.is_empty() || unsat_count == 0 { break; }
                            let rid = exact_div::rem(rng.gen::<usize>(), residual.len());
                            let pcid = *residual.get_unchecked(rid) as usize;
                            if cache.good(pcid) > 0 {
                                residual.swap_remove(rid);
                                continue;
                            }
                            let pcs = 0usize;
                            let pce = order.len(pcid);
                            if pcs == pce { continue; }
                            let lit = order.lit(pcid, pcs + exact_div::clause_rem(rng.gen::<usize>(), pce - pcs));
                            let v = (lit.abs() - 1) as usize;

                            let before = unsat_count;
                            apply_flip::<C,PACKED_METADATA>(
                                v,
                                &all_data,&mut ranges,

                                &mut cache,
                                &mut residual,
                                &mut unsat_count,
                                &mut var_appearances,
                                &mut var_age,

                            );
                            if neutral_tabu {
                                last_var = v;
                                last_neutral = unsat_count == before;
                            }
                        }
                        stagnation = 0;
                    }

                    coin=ExactCoin::new(current_prob);
                    max_unsat_window = unsat_count;
                    min_unsat_window = unsat_count;

                }
                // The original post-kick terminal cleanup consumes this one
                // word but makes no further flip or RNG draw when already solved.
                if unsat_count==0{let _:usize=rng.gen();break;}
            }
        }

        consumed_rounds += rounds;
        if unsat_count < best_unsat {
            best_unsat = unsat_count;
                        record_limit=best_unsat.min(13);
            ranges.restore_variables(&all_off,&p_bound,&mut vars);
                    best_vars.copy_from_slice(&vars);
        }
        if unsat_count == 0 {
            ranges.restore_variables(&all_off,&p_bound,&mut vars);
            return super::verified_assignment(challenge, vars);
        }
        if giveup_abandon { break; }
    }

    if !resumed && best_unsat > 0 {
        if let Some(saved) = checkpoint {
            return solve_impl::<C,COMPACT,true,false>(challenge, Some(saved));
        }
    }
    None
}

#[inline(always)]
unsafe fn update_selector_ages<const PACKED_METADATA:bool>(
    v_idx: usize, vv: [usize;3], clen: usize,
    metadata: &mut [u16], var_age: &mut [u8],
) {
    if PACKED_METADATA && clen==3 {
        let a=if vv[0]==v_idx{vv[1]}else{vv[0]};
        let b=if vv[2]==v_idx{vv[1]}else{vv[2]};
        let selected_word = *metadata.get_unchecked(v_idx);
        let a_word = *metadata.get_unchecked(a);
        let b_word = *metadata.get_unchecked(b);

        let selected_next = (selected_word & 0xff00) | 1u16;
        let a_next = (a_word & 0xff00) | ((a_word as u8).saturating_add(1) as u16);
        let b_next = (b_word & 0xff00) | ((b_word as u8).saturating_add(1) as u16);

        *metadata.get_unchecked_mut(v_idx) = selected_next;
        *metadata.get_unchecked_mut(a) = a_next;
        *metadata.get_unchecked_mut(b) = b_next;
        return;
    }
    set_selector_age::<PACKED_METADATA>(v_idx,1,metadata,var_age);
    if clen==3 {
        let a=if vv[0]==v_idx{vv[1]}else{vv[0]};
        let b=if vv[2]==v_idx{vv[1]}else{vv[2]};
        increment_selector_age::<PACKED_METADATA>(a,metadata,var_age);
        increment_selector_age::<PACKED_METADATA>(b,metadata,var_age);
    } else if clen==2 {
        let a=if vv[0]==v_idx{vv[1]}else{vv[0]};
        increment_selector_age::<PACKED_METADATA>(a,metadata,var_age);
    }
}

#[inline(always)]
unsafe fn apply_flip_main<C:CacheOps>(
    v_idx: usize,
    all_data:&[u32],
    ranges:&mut FlipRanges,
    cache: &mut C,
    residual: &mut Vec<u32>,
    unsat_count: &mut usize,
    var_age: &mut [u8],
) {

    let (is,ie,ds,de)=ranges.flip(v_idx);
    let ia=all_data;let da=all_data;

    let gains=cache.gain_many(ia.get_unchecked(is..ie),v_idx);
    // Main-flip capacity is proven once per bounded phase batch.
    let old_len=residual.len();
    let appended=cache.lose_many(da.get_unchecked(ds..de),v_idx,residual.as_mut_ptr().add(old_len));
    residual.set_len(old_len+appended);
    cache.set_break(v_idx,gains);
    *unsat_count=*unsat_count+appended-gains as usize;

    // Main path commits the effective post-increment age of one.

}

#[inline(always)]
unsafe fn selector_penalty(v:usize,var_appearances:&[u16],var_age:&[u8])->i32 {
    // Only the packed primary specialization passes an empty age slice.
    let metadata = *var_appearances.get_unchecked(v);
    let (appearance, age) = if var_age.is_empty() {
        (metadata >> 8, metadata as u8)
    } else {
        (metadata, *var_age.get_unchecked(v))
    };
    appearance as i32 - (((age as usize) / 2).min(50) as i32)
}

#[inline(always)]
unsafe fn choose_shape<C:CacheOps,const COMPACT:bool,const LENGTH:usize>(vv:[usize;3],length:usize,cache:&C,coin:&ExactCoin,rng:&mut SmallRng,var_appearances:&[u16],var_age:&[u8])->usize{
 let clen=if LENGTH==0{length}else{LENGTH};
            let b0=cache.breaks_of(vv[0]);
            let b1=if clen>1{cache.breaks_of(vv[1])}else{1};
            let b2=if clen>2{cache.breaks_of(vv[2])}else{1};
            let zero_mask=((b0==0)as usize)|(((b1==0)as usize)<<1)|(((b2==0)as usize)<<2);
            let chosen_result=if zero_mask!=0 {
                if zero_mask&1!=0{vv[0]}else if zero_mask&2!=0{vv[1]}else{vv[2]}
            }else if b0==1{let _:u64=rng.gen();vv[0]}else if coin.draw(rng){vv[0]}
            else if COMPACT && clen>1 && b1==1{vv[1]}
            else if COMPACT && clen>2 && b2==1{vv[2]}else{
                // COMPACT is selected only when every raw degree<=255. Then
                // 1000*(one count) dominates the full [-50,255] penalty range.
                if COMPACT {
                let mut selected=vv[0];
                let mut min_sad=b0;
                let mut penalty=selector_penalty(vv[0],var_appearances,var_age);
                if clen>1 && min_sad>1 {
                    let p=selector_penalty(vv[1],var_appearances,var_age);
                    if b1<min_sad || p<penalty {selected=vv[1];min_sad=b1.min(min_sad);penalty=p;}
                }
                if clen>2 && min_sad>1 {
                    let p=selector_penalty(vv[2],var_appearances,var_age);
                    if b2<min_sad || p<penalty {selected=vv[2];min_sad=b2.min(min_sad);penalty=p;}
                }
                selected
                }else{
let mut selected=vv[0];
                let mut min_sad=b0;
                let mut min_weight=(b0)*1000+(*var_appearances.get_unchecked(vv[0]) as usize)-(((*var_age.get_unchecked(vv[0]) as usize)/2).min(50));
                if clen>1 && min_sad>1 {
                    let sad=b1.min(min_sad);
                    let weight=(sad)*1000+(*var_appearances.get_unchecked(vv[1]) as usize)-(((*var_age.get_unchecked(vv[1]) as usize)/2).min(50));
                    if weight<min_weight {selected=vv[1];min_sad=sad;min_weight=weight;}
                }
                if clen>2 && min_sad>1 {
                    let sad=b2.min(min_sad);
                    let weight=(sad)*1000+(*var_appearances.get_unchecked(vv[2]) as usize)-(((*var_age.get_unchecked(vv[2]) as usize)/2).min(50));
                    if weight<min_weight {selected=vv[2];min_sad=sad;min_weight=weight;}
                }
                selected
                }
            };


 chosen_result
}
#[inline(always)]
unsafe fn choose_weighted<C:CacheOps,const COMPACT:bool,const LENGTH:usize>(vv:[usize;3],length:usize,cache:&C,coin:&ExactCoin,rng:&mut SmallRng,var_appearances:&[u16],var_age:&[u8])->usize{
 // Development: positive break values select by probability, not hard ranking.
 let clen=if LENGTH==0{length}else{LENGTH};
 if clen<=1{return vv[0];}
 let b0=cache.breaks_of(vv[0]);
 let b1=cache.breaks_of(vv[1]);
 let b2=if clen>2{cache.breaks_of(vv[2])}else{1};
 if b0==0{return vv[0];} if b1==0{return vv[1];} if clen>2 && b2==0{return vv[2];}
 let word=rng.gen::<u32>();
 if clen==3{
   vv[super::donor_kernel::integer_three(b0,b1,b2,word)]
 }else{
   const W:[u32;16]=[2535,551,233,127,80,55,41,30,24,19,16,13,11,9,8,7];
   let w0=W[b0.min(15)];let w1=W[b1.min(15)];
   if word%(w0+w1)<w0{vv[0]}else{vv[1]}
 }
}

#[cold]#[inline(never)]
unsafe fn choose_short<C:CacheOps,const COMPACT:bool>(vv:[usize;3],length:usize,cache:&C,coin:&ExactCoin,rng:&mut SmallRng,var_appearances:&[u16],var_age:&[u8])->usize{
 choose_shape::<C,COMPACT,0>(vv,length,cache,coin,rng,var_appearances,var_age)
}
