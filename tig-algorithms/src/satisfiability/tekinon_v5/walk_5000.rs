// Adapted from sat_hybrid_v3 engine_e, copyright 2026 NVX.
use rand::{rngs::SmallRng, Rng, SeedableRng};
use tig_challenges::satisfiability::Challenge;
use super::{donor_pairs::Pairs, repair_5000::Formula};

struct Continuation {
    rng: SmallRng,
    vars: Vec<bool>,
    order: Vec<i32>,
    cache: BreakCache,
    bad: Vec<u32>,
    positions: Vec<u32>,
    rounds: usize,
    best: usize,
    residual: usize,
    stagnation: usize,
}

#[derive(Clone)]
struct BreakCache {
    clauses: Vec<u32>,
    breaks: Vec<u32>,
}

impl BreakCache {
    fn new(vars: &[bool], literals: &[i32], offsets: &[u32]) -> Self {
        let mut breaks = vec![0; vars.len().next_power_of_two()];
        let mut clauses = Vec::with_capacity(offsets.len() - 1);
        for bounds in offsets.windows(2) {
            let mut state = 0;
            for &literal in &literals[bounds[0] as usize..bounds[1] as usize] {
                let v = literal.unsigned_abs() - 1;
                if vars[v as usize] == (literal > 0) {
                    state = (state + (1 << 16)) ^ v;
                }
            }
            if state >> 16 == 1 {
                breaks[(state & 0xffff) as usize] += 1;
            }
            clauses.push(state);
        }
        Self { clauses, breaks }
    }

    #[inline(always)]
    fn choose(&self, clause: &[i32], random: usize, weights: &[u32; 16]) -> usize {
        let a = clause[0].unsigned_abs() as usize - 1;
        let b = clause[1].unsigned_abs() as usize - 1;
        let c = clause[2].unsigned_abs() as usize - 1;
        let x = self.breaks[a] as usize;
        let y = self.breaks[b] as usize;
        let z = self.breaks[c] as usize;
        if (x == 0) | (y == 0) | (z == 0) {
            let free = (x == 0) as usize + (y == 0) as usize + (z == 0) as usize;
            let rank = if free == 1 { 0 } else { random % free };
            if rank < (x == 0) as usize {
                return a;
            }
            return if rank < (x == 0) as usize + (y == 0) as usize { b } else { c };
        }
        let first = weights[x.min(15)];
        let second = first + weights[y.min(15)];
        let draw = random as u32 % (second + weights[z.min(15)]);
        if draw < first { a } else if draw < second { b } else { c }
    }
}

#[inline(always)]
fn apply_move(
    v: usize, offsets: &[u32], middle: &[u32], occurrences: &[u32],
    vars: &mut [bool], cache: &mut BreakCache, bad: &mut Vec<u32>, positions: &mut [u32],
) {
    let positive = offsets[v] as usize..middle[v] as usize;
    let negative = middle[v] as usize..offsets[v + 1] as usize;
    let (gain, loss) = if vars[v] { (negative, positive) } else { (positive, negative) };
    let mut made = 0;
    for &id in &occurrences[gain] {
        let c = id as usize;
        let state = cache.clauses[c];
        cache.breaks[(state & 0xffff) as usize] -= (state >> 16 == 1) as u32;
        cache.clauses[c] = (state + (1 << 16)) ^ v as u32;
        if state == 0 {
            made += 1;
            let pos = positions[c] as usize;
            bad.swap_remove(pos);
            if pos < bad.len() {
                positions[bad[pos] as usize] = pos as u32;
            }
            positions[c] = u32::MAX;
        }
    }
    for &id in &occurrences[loss] {
        let c = id as usize;
        let state = (cache.clauses[c] - (1 << 16)) ^ v as u32;
        cache.clauses[c] = state;
        cache.breaks[(state & 0xffff) as usize] += (state >> 16 == 1) as u32;
        if state == 0 {
            positions[c] = bad.len() as u32;
            bad.push(id);
        }
    }
    cache.breaks[v] = made;
    vars[v] = !vars[v];
}

struct Prepared {
    rng: SmallRng,
    nv: usize,
    nc: usize,
    density: f64,
    p_cnt: Vec<u32>,
    n_cnt: Vec<u32>,
    all_off: Vec<u32>,
    p_bound: Vec<u32>,
    all_data: Vec<u32>,
    cl: Vec<i32>,
    co: Vec<u32>,
}

#[inline(always)]
fn preprocess(challenge: &Challenge) -> Prepared {
    let nv = challenge.num_variables;
    let rng = SmallRng::seed_from_u64(u64::from_le_bytes(
        challenge.seed[..8].try_into().unwrap(),
    ));

    let mut p_cnt = vec![0u32; nv];
    let mut n_cnt = vec![0u32; nv];
    let mut good_clauses = 0u32;

    for orig in &challenge.clauses {
        let (a, b, c) = (orig[0], orig[1], orig[2]);
        if a == -b || a == -c || b == -c { continue; }
        good_clauses += 1;
        let va = (a.abs() - 1) as usize;
        if a > 0 { p_cnt[va] += 1; } else { n_cnt[va] += 1; }
        if b != a {
            let vb = (b.abs() - 1) as usize;
            if b > 0 { p_cnt[vb] += 1; } else { n_cnt[vb] += 1; }
        }
        if c != a && c != b {
            let vc = (c.abs() - 1) as usize;
            if c > 0 { p_cnt[vc] += 1; } else { n_cnt[vc] += 1; }
        }
    }

    let nc = good_clauses as usize;

    let mut all_off = vec![0u32; nv + 1];
    for v in 0..nv {
        all_off[v + 1] = all_off[v] + p_cnt[v] + n_cnt[v];
    }
    let total_entries = all_off[nv] as usize;
    let mut all_data = vec![0u32; total_entries];
    let mut p_bound = vec![0u32; nv];
    let mut cl = Vec::with_capacity(nc * 3);
    let mut co = Vec::with_capacity(nc + 1);
    co.push(0u32);

    {
        let mut p_pos = vec![0u32; nv];
        let mut n_pos = vec![0u32; nv];
        for v in 0..nv {
            p_pos[v] = all_off[v];
            n_pos[v] = all_off[v] + p_cnt[v];
            p_bound[v] = n_pos[v];
        }
        let mut ci = 0u32;
        for orig in &challenge.clauses {
            let (a, b, c) = (orig[0], orig[1], orig[2]);
            if a == -b || a == -c || b == -c { continue; }
            let va = (a.abs() - 1) as usize;
            if a > 0 { all_data[p_pos[va] as usize] = ci; p_pos[va] += 1; }
            else { all_data[n_pos[va] as usize] = ci; n_pos[va] += 1; }
            if b != a {
                let vb = (b.abs() - 1) as usize;
                if b > 0 { all_data[p_pos[vb] as usize] = ci; p_pos[vb] += 1; }
                else { all_data[n_pos[vb] as usize] = ci; n_pos[vb] += 1; }
            }
            if c != a && c != b {
                let vc = (c.abs() - 1) as usize;
                if c > 0 { all_data[p_pos[vc] as usize] = ci; p_pos[vc] += 1; }
                else { all_data[n_pos[vc] as usize] = ci; n_pos[vc] += 1; }
            }
            cl.push(a);
            if b != a { cl.push(b); }
            if c != a && c != b { cl.push(c); }
            co.push(cl.len() as u32);
            ci += 1;
        }
    }

    let density = nc as f64 / nv as f64;

    Prepared { rng, nv, nc, density, p_cnt, n_cnt, all_off, p_bound, all_data, cl, co }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Walk {
    Opening,
    Classic,
    Repair,
}

pub(super) fn solve(challenge: &Challenge, primary: Vec<bool>, walk: Walk) -> Vec<bool> {
    let Prepared {
        mut rng,
        nv,
        nc,
        density,
        p_cnt,
        n_cnt,
        all_off,
        p_bound,
        all_data,
        mut cl,
        co,
    } = preprocess(challenge);

    let nad = 1.0;
    let random_threshold = 0.003;
    let mut vars = vec![false; nv];
    for v in 0..nv {
        let np = p_cnt[v] as usize;
        let nn = n_cnt[v] as usize;
        if nn == 0 && np > 0 { vars[v] = true; continue; }
        if np == 0 && nn > 0 { continue; }
        let vad = if nn > 0 { np as f64 / nn as f64 } else { nad + 1.0 };
        if vad <= nad {
            vars[v] = rng.gen_bool(random_threshold);
        } else {
            let prob = (np as f64 + 0.25) / ((np + nn) as f64 + 1.2);
            vars[v] = rng.gen_bool(prob);
        }
    }

    let mut cache = BreakCache::new(&vars, &cl, &co);
    let mut unsat_list = Vec::with_capacity(nc);
    let mut unsat_pos = vec![u32::MAX; nc];
    for (c, &state) in cache.clauses.iter().enumerate() {
        if state == 0 {
            unsat_pos[c] = unsat_list.len() as u32;
            unsat_list.push(c as u32);
        }
    }

    if unsat_list.is_empty() {
        return if super::is_witness(challenge, &vars) { vars } else { primary };
    }

    let original = cl.clone();
    let formula = Formula {
        literals: &original, offsets: &co, starts: &all_off, occurrences: &all_data,
    };
    let mut last_selected = vec![0usize; nc];
    let mut pairs = Pairs::new();
    let mut alternate: Option<Continuation> = None;
    let mut aged = false;

    let density_factor = if density > 4.0 { 1.2 } else { 1.0 };
    let check_interval = (60.0 * density_factor * (1.0 + (density / 3.0).ln().max(0.0))).max(25.0) as usize;

    let mut last_check_residual = unsat_list.len();
    let mut rounds = 0usize;
    let mut stagnation = 0usize;
    const STAGNATION_LIMIT: usize = 3;

    let probs_break: [u32; 16] = [2535, 551, 233, 127, 80, 55, 41, 30, 24, 19, 16, 13, 11, 9, 8, 7];

    const REINIT_STAGNATION: usize = 2_000_000;
    const REINIT_MIN_UNSAT: usize = 10;
    const MAX_REINITS: usize = 15;

    let mut best_unsat = unsat_list.len();
    let mut stagnation_count: usize = 0;
    let mut reinit_count: usize = 0;

    const N_BON_RESTARTS: usize = 5;
    let mut bon_candidate = vec![false; nv];
    let mut bon_num_good = vec![0u8; nc];

    let difficulty = density * (cl.len() as f64 / nc as f64).sqrt();
    let setup_cost = (2000.0 + 100.0 * difficulty) * (nv as f64).sqrt();
    let total_rounds = ((160_000_000_000.0 - setup_cost) / (200.0 + difficulty)) as usize;
    unsafe {
        loop {
            if unsat_list.is_empty() { break; }
            if rounds >= total_rounds {
                let Some(branch) = alternate.take() else { break; };
                rng = branch.rng;
                vars = branch.vars;
                cl = branch.order;
                cache = branch.cache;
                unsat_list = branch.bad;
                unsat_pos = branch.positions;
                rounds = branch.rounds;
                best_unsat = branch.best;
                last_check_residual = branch.residual;
                stagnation = branch.stagnation;
                aged = true;
            }
            if walk == Walk::Repair && !aged && alternate.is_none()
                && (best_unsat < REINIT_MIN_UNSAT || reinit_count >= MAX_REINITS)
            {
                alternate = Some(Continuation {
                    rng: rng.clone(), vars: vars.clone(), order: cl.clone(), cache: cache.clone(),
                    bad: unsat_list.clone(), positions: unsat_pos.clone(), rounds, best: best_unsat,
                    residual: last_check_residual, stagnation,
                });
            }
            if walk == Walk::Opening && rounds == 100_000_000 { break; }

            if !aged && stagnation_count >= REINIT_STAGNATION && best_unsat >= REINIT_MIN_UNSAT && reinit_count < MAX_REINITS {
                reinit_count += 1;

                let mut best_cand_unsat = usize::MAX;
                for _ in 0..N_BON_RESTARTS {
                    for v in 0..nv { bon_candidate[v] = false; }
                    for v in 0..nv {
                        let np = p_cnt[v] as usize;
                        let nn = n_cnt[v] as usize;
                        if nn == 0 && np > 0 { bon_candidate[v] = true; continue; }
                        if np == 0 && nn > 0 { continue; }
                        let vad = if nn > 0 { np as f64 / nn as f64 } else { nad + 1.0 };
                        if vad <= nad {
                            bon_candidate[v] = rng.gen_bool(random_threshold);
                        } else {
                            let prob = (np as f64 + 0.25) / ((np + nn) as f64 + 1.2);
                            bon_candidate[v] = rng.gen_bool(prob);
                        }
                    }
                    bon_num_good.fill(0);
                    for c in 0..nc {
                        let s = co[c] as usize;
                        let e = co[c + 1] as usize;
                        let mut g = 0u8;
                        for j in s..e {
                            let l = cl[j];
                            let v = (l.abs() - 1) as usize;
                            if (l > 0 && bon_candidate[v]) || (l < 0 && !bon_candidate[v]) { g += 1; }
                        }
                        bon_num_good[c] = g;
                    }
                    let cand_unsat = bon_num_good.iter().filter(|&&x| x == 0).count();
                    if cand_unsat < best_cand_unsat {
                        best_cand_unsat = cand_unsat;
                        vars.copy_from_slice(&bon_candidate);
                    }
                }

                cache = BreakCache::new(&vars, &cl, &co);
                unsat_list.clear();
                unsat_pos.fill(u32::MAX);
                for c in 0..nc {
                    if cache.clauses[c] == 0 {
                        unsat_pos[c] = unsat_list.len() as u32;
                        unsat_list.push(c as u32);
                    }
                }

                best_unsat = unsat_list.len();
                stagnation_count = 0;
            }

            if rounds % check_interval == 0 && rounds > 0 {
                let progress = last_check_residual as i64 - unsat_list.len() as i64;

                if progress <= 0 {
                    stagnation += 1;

                    if stagnation >= STAGNATION_LIMIT {
                        let kicks = if stagnation >= 8 { 6 } else { 3 };
                        for _ in 0..kicks {
                            if unsat_list.is_empty() { break; }

                            let rid = rng.gen::<usize>() % unsat_list.len();
                            let pcid = *unsat_list.get_unchecked(rid) as usize;
                            let pcs = *co.get_unchecked(pcid) as usize;
                            let pce = *co.get_unchecked(pcid + 1) as usize;
                            if pcs == pce { continue; }
                            let lit = *cl.get_unchecked(pcs + rng.gen::<usize>() % (pce - pcs));
                            let v = (lit.abs() - 1) as usize;

                            apply_move(v, &all_off, &p_bound, &all_data, &mut vars, &mut cache,
                                &mut unsat_list, &mut unsat_pos);
                        }
                        stagnation = 0;
                    }
                } else {
                    stagnation = 0;
                }

                last_check_residual = unsat_list.len();
            }

            if unsat_list.is_empty() { break; }

            let rand_val = rng.gen::<usize>();

            let cid = {
                let uc = unsat_list.len();
                let i1 = (rand_val as u32 as usize) % uc;
                let c1 = *unsat_list.get_unchecked(i1) as usize;
                if aged && uc > 1 {
                    let c2 = unsat_list[(rand_val >> 32) % uc] as usize;
                    if last_selected[c2] < last_selected[c1] { c2 } else { c1 }
                } else {
                    c1
                }
            };

            let cs = *co.get_unchecked(cid) as usize;
            let ce = *co.get_unchecked(cid + 1) as usize;
            let clen = ce - cs;

            if clen > 1 {
                let ri = rand_val % clen;
                cl.swap(cs, cs + ri);
            }

            if aged {
                if rounds > 0 && rounds & 65535 == 0 && unsat_list.len() <= 7 {
                    let remaining = (total_rounds - rounds).min(check_interval - rounds % check_interval);
                    if let Some((moves, len)) = formula.repair(
                        &mut pairs, &vars, &cache.clauses, &unsat_list, best_unsat, remaining,
                    ) {
                        for (i, &v) in moves[..len].iter().enumerate() {
                            if i != 0 { let _: usize = rng.gen(); }
                            apply_move(v, &all_off, &p_bound, &all_data, &mut vars, &mut cache,
                                &mut unsat_list, &mut unsat_pos);
                        }
                        rounds += len;
                        best_unsat = best_unsat.min(unsat_list.len());
                        continue;
                    }
                }
                last_selected[cid] = rounds + 1;
            }

            let v_idx = if clen == 3 {
                cache.choose(&cl[cs..ce], rand_val, &probs_break)
            } else {
                // ── SCAN-FUSION (P_fusion_single_pass : v9 t38/i7, t1/i8+i9) ──────
                // AVANT : deux balayages des listes d'occurrences.
                //   scan#1 (`'outer_h`) : early-exit au 1er `num_good[c]==1` → freebie ?
                //   scan#2 (fallback, exécuté SSI zero_cnt==0) : `sad` exact par littéral.
                // À α=4.267 (t4 = le α le plus dur des 5 tracks) le régime no-freebie
                // DOMINE ⇒ le fallback se déclenche presque toujours ⇒ les mêmes listes
                // d'occurrences sont relues DEUX fois par flip.
                //
                // APRÈS : UN SEUL passage calcule `sad` exact ; `freebie ⇔ sad == 0`.
                // `zero_buf` est rempli dans le MÊME ordre `j` qu'avant, `pw_*` aussi
                // (le scan#2 itérait déjà `cs..ce` en entier), et `rand_val` est
                // consommé aux mêmes endroits ⇒ **sélection byte-identique**.
                // Contrepartie : dans le régime freebie on perd l'early-exit du scan#1.
                // C'est exactement ce qui a tué le port sur t3 (α=4.15 EASY,
                // freebie-dominant, +36.5 % — dead-list v9 i17) ; ici α=4.267 est le
                // régime opposé, celui où le pattern a été KEPT (t38 −20.5 %, t1 i8).
                //
                // `sad` est accumulé BRANCHLESS (t1/i9, t5/i20) : le substrat est
                // `num_good: Vec<u8>` direct — celui où le branchless gagne. (Le
                // contre-exemple t3/i8 portait sur un substrat 2-bit packé, où la
                // latence de decode domine le mispredict : non transférable ici.)
                const BUF: usize = 8; // majorant de clen (3-SAT ⇒ clen ≤ 3) — borne les 3 tampons
                let mut zero_buf: [usize; BUF] = [0; BUF];
                let mut zero_cnt: usize = 0;
                let mut pw_weights: [u32; BUF] = [0; BUF];
                let mut pw_vars: [usize; BUF] = [0; BUF];
                let mut pw_cnt: usize = 0;
                let mut total_pw: u32 = 0;

                for j in cs..ce.min(cs + BUF) {
                    let l = *cl.get_unchecked(j);
                    let abs_l = (l.abs() - 1) as usize;
                    let (os, oe) = if *vars.get_unchecked(abs_l) {
                        (*all_off.get_unchecked(abs_l) as usize, *p_bound.get_unchecked(abs_l) as usize)
                    } else {
                        (*p_bound.get_unchecked(abs_l) as usize, *all_off.get_unchecked(abs_l + 1) as usize)
                    };

                    let mut sad = 0usize;
                    for k in os..oe {
                        let c = *all_data.get_unchecked(k) as usize;
                        sad += (*cache.clauses.get_unchecked(c) >> 16 == 1) as usize;
                    }

                    if sad == 0 {
                        *zero_buf.get_unchecked_mut(zero_cnt) = abs_l;
                        zero_cnt += 1;
                    }

                    let b_idx = sad.min(15);
                    let pw = *probs_break.get_unchecked(b_idx);
                    *pw_weights.get_unchecked_mut(pw_cnt) = pw;
                    *pw_vars.get_unchecked_mut(pw_cnt) = abs_l;
                    total_pw += pw;
                    pw_cnt += 1;
                }

                if zero_cnt > 0 {
                    if zero_cnt == 1 {
                        *zero_buf.get_unchecked(0)
                    } else {
                        *zero_buf.get_unchecked(rand_val % zero_cnt)
                    }
                } else {
                    let mut r = (rand_val as u32) % total_pw.max(1);
                    let mut chosen = *pw_vars.get_unchecked(0);
                    for i in 0..pw_cnt {
                        let pw = *pw_weights.get_unchecked(i);
                        if r < pw {
                            chosen = *pw_vars.get_unchecked(i);
                            break;
                        }
                        r -= pw;
                    }
                    chosen
                }
            };
            apply_move(v_idx, &all_off, &p_bound, &all_data, &mut vars, &mut cache,
                &mut unsat_list, &mut unsat_pos);
            rounds += 1;

            let cur = unsat_list.len();
            if cur < best_unsat {
                best_unsat = cur;
                stagnation_count = 0;
            } else {
                stagnation_count += 1;
            }
        }
    }

    if unsat_list.is_empty() && super::is_witness(challenge, &vars) {
        return vars;
    }
    primary
}
