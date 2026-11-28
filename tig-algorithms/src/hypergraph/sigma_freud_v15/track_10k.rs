use cudarc::{
    driver::{safe::LaunchConfig, CudaModule, CudaStream, PushKernelArg},
    runtime::sys::cudaDeviceProp,
};
use serde_json::{Map, Value};
use std::sync::Arc;
use tig_challenges::hypergraph::*;

pub fn solve(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> anyhow::Result<()>,
    hyperparameters: &Option<Map<String, Value>>,
    module: Arc<CudaModule>,
    stream: Arc<CudaStream>,
    prop: &cudaDeviceProp,
) -> anyhow::Result<()> {
    let block_size = std::cmp::min(128, prop.maxThreadsPerBlock as u32);
    let t_solve = std::time::Instant::now();

    let hyperedge_cluster_kernel = module.load_function("hyperedge_clustering_10k")?;
    let hyperedge_cluster_mh_kernel = module.load_function("hyperedge_clustering_mh_10k")?;
    let compute_preferences_kernel = module.load_function("compute_node_preferences_10k")?;
    let execute_assignments_kernel = module.load_function("execute_node_assignments_10k")?;
    let precompute_edge_flags_kernel = module.load_function("precompute_edge_flags_10k")?;
    let compute_moves_kernel = module.load_function("compute_refinement_moves_lanes_10k")?;
    let compute_moves_orig_kernel = module.load_function("compute_refinement_moves_optimized_10k")?;
    let compute_exact_heavy_moves_kernel = module.load_function("compute_exact_heavy_moves_10k")?;
    let filter_fused_kernel = module.load_function("filter_fused_10k")?;
    let round_fused_kernel = module.load_function("round_fused_10k")?;
    let rounds_fused_kernel = module.load_function("rounds_fused_10k")?;
    let balance_kernel = module.load_function("balance_final_10k")?;
    let compute_connectivity_kernel = module.load_function("compute_connectivity_10k")?;
    let connectivity_reduce_kernel = module.load_function("connectivity_reduce_10k")?;
    let connectivity_eval_out_kernel = module.load_function("connectivity_eval_out_10k")?;
    let compute_swap_gains_kernel = module.load_function("compute_swap_gains_extended_10k")?;
    let consensus_hedge_order_kernel = module.load_function("consensus_hedge_order_10k")?;
    let pg_mark_hedges_kernel = module.load_function("pg_mark_hedges_10k")?;
    let pg_expand_kernel = module.load_function("pg_expand_10k")?;
    let pg_build_keys_kernel = module.load_function("pg_build_keys_10k")?;
    let pg_bitonic_kernel = module.load_function("pg_bitonic_10k")?;
    let pg_counts_kernel = module.load_function("pg_counts_10k")?;
    let pg_reinsert_kernel = module.load_function("pg_reinsert_10k")?;
    let louvain_kernel = module.load_function("louvain_seed_10k")?;
    let fm_pass_kernel = module.load_function("fm_pass_10k")?;
    let ejection_moves_kernel = module.load_function("compute_ejection_moves_10k")?;

    let exact_loop_kernel = module.load_function("exact_round_loop_10k").ok();
    let mut d_frozen = stream.alloc_zeros::<u8>(challenge.num_nodes as usize)?;
    let mut fz_end: usize = 0;

    let cfg = LaunchConfig {
        grid_dim: (
            (challenge.num_nodes as u32 + block_size - 1) / block_size,
            1,
            1,
        ),
        block_dim: (block_size, 1, 1),
        shared_mem_bytes: 0,
    };

    let one_thread_cfg = LaunchConfig {
        grid_dim: (1, 1, 1),
        block_dim: (1, 1, 1),
        shared_mem_bytes: 0,
    };

    let mlanes_raw: i64 = hyperparameters
        .as_ref()
        .and_then(|p| p.get("mlanes").and_then(|v| v.as_i64()))
        .unwrap_or(4);
    let use_lanes_kernel = mlanes_raw != 0;
    let moves_lanes: i32 = {
        let v = mlanes_raw.clamp(2, 32) as i32;
        1 << (31 - (v as u32).leading_zeros())
    };
    let cfg_moves_orig = cfg.clone();
    let tiebreak: i32 = hyperparameters
        .as_ref()
        .and_then(|p| p.get("tiebreak").and_then(|v| v.as_i64()))
        .map(|v| v.clamp(0, 2) as i32)
        .unwrap_or(0);
    let tabu_exec = hyperparameters
        .as_ref()
        .and_then(|p| p.get("tabu_exec").and_then(|v| v.as_i64()))
        .unwrap_or(0)
        != 0;
    let swap_scale: u64 = hyperparameters
        .as_ref()
        .and_then(|p| p.get("swap_scale").and_then(|v| v.as_i64()))
        .map(|v| v.clamp(0, 400) as u64)
        .unwrap_or(100);
    let moves_groups = 256u32 / moves_lanes as u32;
    let moves_grid_max = (challenge.num_nodes as u32 + 7) / 8;
    let moves_grid_default = (challenge.num_nodes as u32 + 2 * moves_groups - 1) / (2 * moves_groups);
    let moves_grid_x = hyperparameters
        .as_ref()
        .and_then(|p| p.get("mblocks").and_then(|v| v.as_i64()))
        .map(|v| (v.max(1) as u32).min(moves_grid_max))
        .unwrap_or(moves_grid_default.max(1));
    let cfg_moves = LaunchConfig {
        grid_dim: (moves_grid_x, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };

    let use_host_flags = hyperparameters
        .as_ref()
        .and_then(|p| p.get("hostflags").and_then(|v| v.as_i64()))
        .unwrap_or(0)
        != 0;

    let hedge_cfg = LaunchConfig {
        grid_dim: (
            (challenge.num_hyperedges as u32 + block_size - 1) / block_size,
            1,
            1,
        ),
        block_dim: (block_size, 1, 1),
        shared_mem_bytes: 0,
    };

    let connectivity_reduce_cfg = LaunchConfig {
        grid_dim: (
            (challenge.num_hyperedges as u32 + block_size * 2 - 1) / (block_size * 2),
            1,
            1,
        ),
        block_dim: (block_size, 1, 1),
        shared_mem_bytes: (block_size as usize * std::mem::size_of::<i32>()) as u32,
    };

    let mut num_hedge_clusters = if let Some(params) = hyperparameters {
        params
            .get("clusters")
            .and_then(|v| v.as_i64())
            .map(|v| v.clamp(4, 256) as i32)
            .unwrap_or(64)
    } else {
        64
    };
    if num_hedge_clusters % 4 != 0 {
        num_hedge_clusters += 4 - (num_hedge_clusters % 4);
    }

    let mut d_hyperedge_clusters = stream.alloc_zeros::<i32>(challenge.num_hyperedges as usize)?;
    let mut d_partition = stream.alloc_zeros::<i32>(challenge.num_nodes as usize)?;
    let mut d_nodes_in_part = stream.alloc_zeros::<i32>(challenge.num_parts as usize)?;
    let mut d_pref_parts = stream.alloc_zeros::<i32>(challenge.num_nodes as usize)?;
    let mut d_pref_priorities = stream.alloc_zeros::<i32>(challenge.num_nodes as usize)?;

    let mut d_move_priorities = stream.alloc_zeros::<i32>(challenge.num_nodes as usize)?;
    let mut d_edge_flags_all = stream.alloc_zeros::<u64>(challenge.num_hyperedges as usize)?;
    let mut d_edge_flags_double = stream.alloc_zeros::<u64>(challenge.num_hyperedges as usize)?;
    let mut d_connectivity = stream.alloc_zeros::<i32>(challenge.num_hyperedges as usize)?;
    let mut d_total_connectivity = stream.alloc_zeros::<i32>(4096)?;



    let swap_buf_size = 3 * challenge.num_nodes as usize;
    let mut d_swap_gains = stream.alloc_zeros::<i32>(swap_buf_size)?;

    let num_parts_usize = challenge.num_parts as usize;
    let is_sparse = (challenge.num_nodes as usize) > 4 * (challenge.num_hyperedges as usize + 1);

    let effort = hyperparameters
        .as_ref()
        .and_then(|p| p.get("effort").and_then(|v| v.as_i64()))
        .unwrap_or(5);

    let (base_refine, base_ils, base_ils_quick, base_polish, base_post_balance) = match effort {
        5 => (250000, 16, 200, 300, 0),
        4 => (5000, 5, 60, 200, 0),
        3 => (3000, 5, 50, 150, 64),
        2 => (2000, 5, 50, 100, 64),
        1 => (1000, 3, 25, 40, 32),
        0 => (500, 3, 20, 30, 32),
        _ => (2000, 5, 50, 150, 64),
    };

    let refinement_rounds = hyperparameters
        .as_ref()
        .and_then(|p| p.get("refinement").and_then(|v| v.as_i64()))
        .map(|v| v.clamp(50, 500_000) as usize)
        .unwrap_or(base_refine);

    let ils_iterations = hyperparameters
        .as_ref()
        .and_then(|p| p.get("ils_iterations").and_then(|v| v.as_i64()))
        .map(|v| v.clamp(0, 500) as usize)
        .unwrap_or(base_ils);

    let ils_quick_refine = hyperparameters
        .as_ref()
        .and_then(|p| p.get("ils_quick_refine").and_then(|v| v.as_i64()))
        .map(|v| v.clamp(10, 500) as usize)
        .unwrap_or(base_ils_quick);

    let post_ils_polish = hyperparameters
        .as_ref()
        .and_then(|p| p.get("post_ils_polish").and_then(|v| v.as_i64()))
        .map(|v| v.clamp(20, 500) as usize)
        .unwrap_or(base_polish);

    let cinit_hp = hyperparameters
        .as_ref()
        .and_then(|p| p.get("cinit").and_then(|v| v.as_i64()))
        .unwrap_or(1);
    let init_restart_id_hp = hyperparameters
        .as_ref()
        .and_then(|p| p.get("init_restart_id").and_then(|v| v.as_i64()))
        .map(|v| v.clamp(0, 16) as i32)
        .unwrap_or(0);
    let init_random_seed = u32::from_le_bytes([
        challenge.seed[0],
        challenge.seed[1],
        challenge.seed[2],
        challenge.seed[3],
    ]);
    let k_hashes: i32 = 4;
    let mut hash_a = vec![0i32; k_hashes as usize];
    let mut hash_b = vec![0i32; k_hashes as usize];
    {
        let mut rng = init_random_seed;
        for i in 0..k_hashes as usize {
            rng = rng.wrapping_mul(1103515245).wrapping_add(12345);
            hash_a[i] = (rng & 0x7FFFFFFF) as i32;
            rng = rng.wrapping_mul(1103515245).wrapping_add(12345);
            hash_b[i] = (rng & 0x7FFFFFFF) as i32;
        }
    }
    let d_hash_a = stream.memcpy_stod(&hash_a)?;
    let d_hash_b = stream.memcpy_stod(&hash_b)?;
    let hp_i64g = |name: &str, def: i64| -> i64 { hyperparameters.as_ref().and_then(|p| p.get(name).and_then(|v| v.as_i64())).unwrap_or(def) };
    let hp_mlinit: i64 = hyperparameters.as_ref().and_then(|p| p.get("mlinit").and_then(|v| v.as_i64())).unwrap_or(0);
    let hp_ml_stop: usize = hyperparameters.as_ref().and_then(|p| p.get("ml_stop").and_then(|v| v.as_i64())).unwrap_or(600).clamp(64, 100000) as usize;
    let ninit: usize = hyperparameters
        .as_ref()
        .and_then(|p| p.get("ninit").and_then(|v| v.as_i64()))
        .map(|v| v.clamp(1, 16) as usize)
        .unwrap_or(1);
    let probe_rounds: usize = hyperparameters
        .as_ref()
        .and_then(|p| p.get("probe_rounds").and_then(|v| v.as_i64()))
        .map(|v| v.clamp(10, 50_000) as usize)
        .unwrap_or(400);
    let init_candidates: Vec<(i64, i32)> = {
        let mut v: Vec<(i64, i32)> = vec![(cinit_hp, init_restart_id_hp)];
        for &c in &[(1i64, 0i32), (2, 0), (0, 0), (1, 1), (0, 1), (1, 7), (0, 7), (1, 2), (0, 2), (1, 3), (0, 3), (1, 4), (0, 4), (1, 5), (0, 5), (1, 6), (0, 6)] {
            if v.len() >= ninit {
                break;
            }
            if !v.contains(&c) {
                v.push(c);
            }
        }
        v
    };
    let nfull: usize = hyperparameters
        .as_ref()
        .and_then(|p| p.get("nfull").and_then(|v| v.as_i64()))
        .map(|v| v.clamp(1, 16) as usize)
        .unwrap_or(1)
        .min(ninit);
    let n_passes = if ninit > 1 { ninit + nfull } else { 1 };
    let mut probe_results: Vec<(usize, i64)> = Vec::new();
    let mut ranked_candidates: Vec<usize> = Vec::new();
    let mut full_results: Vec<(usize, i64)> = Vec::new();
    let mut best_full: Option<(i64, usize, Vec<i32>, Vec<i32>)> = None;
    let mut full_pop: Vec<(i64, Vec<i32>)> = Vec::new();
    let mut probe_pop: Vec<(i64, Vec<u32>)> = Vec::new();
    let dbg_on: bool = hyperparameters.as_ref().and_then(|p| p.get("dbg").and_then(|v| v.as_i64())).unwrap_or(0) != 0;
    let hp_recomb: i64 = hyperparameters
        .as_ref()
        .and_then(|p| p.get("recomb").and_then(|v| v.as_i64()))
        .unwrap_or(1);
    let full_refinement_rounds = refinement_rounds;
    let cscreen: i32 = hyperparameters
        .as_ref()
        .and_then(|p| p.get("cscreen").and_then(|v| v.as_i64()))
        .map(|v| v.clamp(0, 5_000) as i32)
        .unwrap_or(3000);

    let tabu_tenure: usize = hyperparameters
        .as_ref()
        .and_then(|p| p.get("tabu_tenure").and_then(|v| v.as_i64()))
        .map(|v| v.clamp(1, 30) as usize)
        .unwrap_or(8);

    let tabu_fail_tenure = 3usize;
    let tabu_mark_base = 2048usize;
    let tabu_mark_mult = 16usize;
    let tabu_fail_mark_len = 2048usize;

    let extra_window = 49152usize;
    let slack_early = 8usize;
    let slack_mid = 4usize;
    let slack_late = 2usize;

    let move_limit: usize = hyperparameters
        .as_ref()
        .and_then(|p| p.get("move_limit").and_then(|v| v.as_i64()))
        .map(|v| v.clamp(256, 1_000_000) as usize)
        .unwrap_or(if is_sparse {
            262_144
        } else if challenge.num_hyperedges as usize >= 150_000
            || challenge.num_nodes as usize >= 250_000
        {
            131_072
        } else {
            200_000
        });

    let neg_gain_thresh: i32 = 5;
    let scan_limit_swap = 32usize;

    let mut part_to_part: Vec<Vec<(usize, i32)>> = vec![vec![]; num_parts_usize * num_parts_usize];
    let mut swap_gains_host: Vec<i32> = vec![0i32; swap_buf_size];
    let mut partition_host_swap: Vec<i32> = vec![0i32; challenge.num_nodes as usize];
    let mut partition_mut_swap: Vec<i32> = vec![0i32; challenge.num_nodes as usize];
    let mut partition_host_refine: Vec<i32> = vec![0i32; challenge.num_nodes as usize];
    let mut used_ba_buf: Vec<bool> = Vec::with_capacity(1024);
    let mut nodes_in_part_host: Vec<i32> = vec![0i32; num_parts_usize];
    let mut move_keys_host: Vec<i32> = vec![0i32; challenge.num_nodes as usize];

    let hedge_offsets_host = stream.memcpy_dtov(&challenge.d_hyperedge_offsets)?;
    let hyperedge_nodes_host = stream.memcpy_dtov(&challenge.d_hyperedge_nodes)?;
    let mut hedge_sizes_host: Vec<i32> = Vec::with_capacity(challenge.num_hyperedges as usize);
    for h in 0..(challenge.num_hyperedges as usize) {
        let sz = hedge_offsets_host[h + 1] - hedge_offsets_host[h];
        hedge_sizes_host.push(sz);
    }

    let build_high_hedge_ids =
        |connectivity: &[i32], num_high_hedges: usize| -> Vec<i32> {
            let mut impact: Vec<(i32, i32, i32)> = connectivity
                .iter()
                .enumerate()
                .map(|(i, &c)| (c, hedge_sizes_host[i], i as i32))
                .collect();
            impact.sort_unstable_by(|a, b| {
                b.0.cmp(&a.0)
                    .then_with(|| b.1.cmp(&a.1))
                    .then_with(|| a.2.cmp(&b.2))
            });
            impact
                .into_iter()
                .take(num_high_hedges)
                .map(|t| t.2)
                .collect()
        };

    let n_he_host = challenge.num_hyperedges as usize;
    let node_offsets_host: Vec<i32> = stream.memcpy_dtov(&challenge.d_node_offsets)?;
    let node_hyperedges_host: Vec<i32> = stream.memcpy_dtov(&challenge.d_node_hyperedges)?;
    let mut edge_part_cnt: Vec<u16> = vec![0u16; if use_host_flags { n_he_host * 64 } else { 0 }];
    let mut flags_all_host: Vec<u64> = vec![0u64; n_he_host];
    let mut flags_double_host: Vec<u64> = vec![0u64; n_he_host];
    let mut host_flags_valid = false;

    macro_rules! rebuild_host_flags {
        () => {{
            edge_part_cnt.fill(0);
            let nn = challenge.num_nodes as u32;
            for e in 0..n_he_host {
                let s = hedge_offsets_host[e] as usize;
                let t = hedge_offsets_host[e + 1] as usize;
                let base = e * 64;
                let mut fa = 0u64;
                let mut fd = 0u64;
                for k in s..t {
                    let v = hyperedge_nodes_host[k];
                    if (v as u32) < nn {
                        let p = partition_host_refine[v as usize];
                        if (p as u32) < 64 {
                            let bit = 1u64 << p;
                            fd |= fa & bit;
                            fa |= bit;
                            edge_part_cnt[base + p as usize] += 1;
                        }
                    }
                }
                flags_all_host[e] = fa;
                flags_double_host[e] = fd;
            }
            host_flags_valid = true;
        }};
    }

    macro_rules! update_host_flags_for_move {
        ($node:expr, $from:expr, $to:expr) => {{
            let s = node_offsets_host[$node] as usize;
            let t = node_offsets_host[$node + 1] as usize;
            let ba = 1u64 << $from;
            let bb = 1u64 << $to;
            for k in s..t {
                let e = node_hyperedges_host[k] as usize;
                let base = e * 64;
                edge_part_cnt[base + $from] -= 1;
                edge_part_cnt[base + $to] += 1;
                let ca = edge_part_cnt[base + $from];
                let cb = edge_part_cnt[base + $to];
                let mut fa = flags_all_host[e];
                let mut fd = flags_double_host[e];
                if ca >= 1 { fa |= ba; } else { fa &= !ba; }
                if ca >= 2 { fd |= ba; } else { fd &= !ba; }
                fa |= bb;
                if cb >= 2 { fd |= bb; } else { fd &= !bb; }
                flags_all_host[e] = fa;
                flags_double_host[e] = fd;
            }
        }};
    }

    let mut exec_nodes: Vec<i32> = Vec::with_capacity(65536);
    let mut part_upd_host: Vec<i32> = Vec::with_capacity(2 * challenge.num_nodes as usize);
    let mut defer_part_upload = false;
    macro_rules! exec_moves_mirror {
        ($move_nodes:expr, $move_parts:expr) => {{
            let mut executed = 0i32;
            exec_nodes.clear();
            for i in 0..$move_nodes.len() {
                let node = $move_nodes[i];
                let target_part = $move_parts[i];
                if node < 0 || target_part < 0 {
                    continue;
                }
                let node_usize = node as usize;
                if node_usize >= partition_host_refine.len() {
                    continue;
                }
                let current_part = partition_host_refine[node_usize];
                if current_part >= 0
                    && (current_part as usize) < num_parts_usize
                    && (target_part as usize) < num_parts_usize
                    && nodes_in_part_host[target_part as usize] < challenge.max_part_size as i32
                    && nodes_in_part_host[current_part as usize] > 1
                {
                    partition_host_refine[node_usize] = target_part;
                    nodes_in_part_host[current_part as usize] -= 1;
                    nodes_in_part_host[target_part as usize] += 1;
                    if host_flags_valid {
                        update_host_flags_for_move!(node_usize, current_part as usize, target_part as usize);
                    }
                    exec_nodes.push(node);
                    if defer_part_upload {
                        part_upd_host.push(node);
                        part_upd_host.push(target_part);
                    }
                    executed += 1;
                }
            }
            if executed > 0 {
                if !defer_part_upload {
                    stream.memcpy_htod(&partition_host_refine, &mut d_partition)?;
                }
                stream.memcpy_htod(&nodes_in_part_host, &mut d_nodes_in_part)?;
            }
            executed
        }};
    }

    let simulate_execute_moves =
        |partition_mirror: &mut [i32],
         nodes_in_part_mirror: &mut [i32],
         move_nodes: &[i32],
         move_parts: &[i32]|
         -> i32 {
            let mut moves_executed = 0i32;
            for i in 0..move_nodes.len() {
                let node = move_nodes[i];
                let target_part = move_parts[i];
                if node < 0 || target_part < 0 {
                    continue;
                }
                let node_usize = node as usize;
                if node_usize >= partition_mirror.len() {
                    continue;
                }
                let current_part = partition_mirror[node_usize];
                if current_part >= 0
                    && (current_part as usize) < nodes_in_part_mirror.len()
                    && (target_part as usize) < nodes_in_part_mirror.len()
                    && nodes_in_part_mirror[target_part as usize] < challenge.max_part_size as i32
                    && nodes_in_part_mirror[current_part as usize] > 1
                {
                    partition_mirror[node_usize] = target_part;
                    nodes_in_part_mirror[current_part as usize] -= 1;
                    nodes_in_part_mirror[target_part as usize] += 1;
                    moves_executed += 1;
                }
            }
            moves_executed
        };

    let perturb_on_host =
        |partition_mirror: &mut [i32],
         nodes_in_part_mirror: &mut [i32],
         perturb_strength: i32,
         seed: u64| {
            let mut sizes = vec![0i32; nodes_in_part_mirror.len()];
            let mut countable = true;
            for &part in partition_mirror.iter() {
                if part < 0 || (part as usize) >= sizes.len() {
                    countable = false;
                    break;
                }
                sizes[part as usize] += 1;
            }
            let cap = challenge.max_part_size as i32;
            if !countable || sizes.iter().any(|&size| size < 1 || size > cap) {
                return;
            }
            nodes_in_part_mirror.copy_from_slice(&sizes);
            let mut state = seed;
            let mut moves_made = 0i32;
            let target_moves = (challenge.num_nodes as i32 * perturb_strength) / 100;
            for _attempt in 0..(challenge.num_nodes as usize) {
                if moves_made >= target_moves {
                    break;
                }
                state = state
                    .wrapping_mul(6364136223846793005u64)
                    .wrapping_add(1442695040888963407u64);
                let node = (state % challenge.num_nodes as u64) as usize;
                let current_part = partition_mirror[node];
                if current_part < 0 || current_part >= challenge.num_parts as i32 {
                    continue;
                }
                if nodes_in_part_mirror[current_part as usize] <= 1 {
                    continue;
                }
                state = state
                    .wrapping_mul(6364136223846793005u64)
                    .wrapping_add(1442695040888963407u64);
                let target_part = (state % challenge.num_parts as u64) as i32;
                if target_part != current_part
                    && nodes_in_part_mirror[target_part as usize] < challenge.max_part_size as i32
                {
                    partition_mirror[node] = target_part;
                    nodes_in_part_mirror[current_part as usize] -= 1;
                    nodes_in_part_mirror[target_part as usize] += 1;
                    moves_made += 1;
                }
            }
        };
    let repair_part_bounds = |partition: &mut [i32]| -> Vec<i32> {
        let np = num_parts_usize;
        let cap = challenge.max_part_size as i32;
        for part in partition.iter_mut() {
            if *part < 0 || (*part as usize) >= np {
                *part = 0;
            }
        }
        let mut members: Vec<Vec<usize>> = vec![Vec::new(); np];
        for (node, &part) in partition.iter().enumerate() {
            members[part as usize].push(node);
        }
        let mut sizes: Vec<i32> = members.iter().map(|m| m.len() as i32).collect();
        for part in 0..np {
            while sizes[part] < 1 {
                let donor = (0..np).find(|&other| other != part && sizes[other] > 1);
                let Some(donor) = donor else { break };
                let Some(node) = members[donor].pop() else { break };
                partition[node] = part as i32;
                members[part].push(node);
                sizes[donor] -= 1;
                sizes[part] += 1;
            }
        }
        for part in 0..np {
            while sizes[part] > cap {
                let dest = (0..np).find(|&other| other != part && sizes[other] < cap);
                let Some(dest) = dest else { break };
                let Some(node) = members[part].pop() else { break };
                partition[node] = dest as i32;
                members[dest].push(node);
                sizes[part] -= 1;
                sizes[dest] += 1;
            }
        }
        sizes
    };

    let mut sorted_move_nodes: Vec<i32> = Vec::with_capacity(challenge.num_nodes as usize);
    let mut sorted_move_parts: Vec<i32> = Vec::with_capacity(challenge.num_nodes as usize);
    let mut valid_moves: Vec<(usize, i32)> = Vec::with_capacity(challenge.num_nodes as usize);

    let mut stagnant_rounds = 0usize;
    let max_stagnant_rounds = 30usize;

    let mut node_tabu_until: Vec<usize> = vec![0; challenge.num_nodes as usize];

    let mut tgt_used: Vec<usize> = vec![0; num_parts_usize];
    let mut tgt_quota: Vec<usize> = vec![0; num_parts_usize];

    let mut total_moves_executed = 0usize;
    let mut total_perturbations = 0usize;

    let mut main_valid_moves: Vec<u64> = Vec::with_capacity(challenge.num_nodes as usize);
    let mut tgt_buckets: Vec<Vec<u64>> = (0..num_parts_usize)
        .map(|_| Vec::with_capacity(1024))
        .collect();
    let mut gen_accepted: Vec<u64> = Vec::with_capacity(65536);
    let mv_node = |v: u64| (v & 0xFFFF_FFFF) as usize;
    let mv_key = |v: u64| !((v >> 32) as u32) as i32;

    let gfloor: i32 = hyperparameters
        .as_ref()
        .and_then(|p| p.get("gfloor").and_then(|v| v.as_i64()))
        .map(|v| v.clamp(-32768, 0) as i32)
        .unwrap_or(-3);
    let gfloor_off: i32 = -32768;

    let use_gfilter = hyperparameters
        .as_ref()
        .and_then(|p| p.get("gfilter").and_then(|v| v.as_i64()))
        .map(|v| v != 0)
        .unwrap_or(true);
    let reheat_cycles: usize = hyperparameters
        .as_ref()
        .and_then(|p| p.get("reheat").and_then(|v| v.as_i64()))
        .map(|v| v.clamp(1, 16) as usize)
        .unwrap_or(1);
    let reheat_temp: u64 = hyperparameters
        .as_ref()
        .and_then(|p| p.get("reheat_temp").and_then(|v| v.as_i64()))
        .map(|v| v.clamp(1, 100) as u64)
        .unwrap_or(50);
    let cycle_len = std::cmp::max(1, refinement_rounds / reheat_cycles);
    let sched_exp: u32 = hyperparameters
        .as_ref()
        .and_then(|p| p.get("sched_exp").and_then(|v| v.as_i64()))
        .map(|v| v.clamp(1, 4) as u32)
        .unwrap_or(2);
    let pen_mul: u64 = hyperparameters
        .as_ref()
        .and_then(|p| p.get("pen_mul").and_then(|v| v.as_i64()))
        .map(|v| v.clamp(0, 64) as u64)
        .unwrap_or(5);
    let mut best_loop_conn: i32;
    let mut best_loop_partition: Vec<i32> = Vec::new();
    let mut best_loop_nodes_in_part: Vec<i32> = Vec::new();

    let filt_blocks = cfg.grid_dim.0 as usize;
    let mut d_tabu_until = stream.alloc_zeros::<u32>(challenge.num_nodes as usize)?;
    let mut tabu_mirror: Vec<u32> = vec![0u32; challenge.num_nodes as usize];
    let mut tabu_dirty: bool;
    let mut d_filt_stats = stream.alloc_zeros::<i32>(filt_blocks * 8)?;
    let mut d_filt_off = stream.alloc_zeros::<u32>(filt_blocks)?;
    let mut d_filt_hdr = stream.alloc_zeros::<i32>(40)?;
    let mut filt_hdr_host: Vec<i32> = vec![0i32; 40];
    let filt_hdr_zero: Vec<i32> = vec![0i32; 40];
    let mut d_cand_out = stream.alloc_zeros::<u64>(challenge.num_nodes as usize)?;
    let fused_max_per_sm = filter_fused_kernel
        .occupancy_max_active_blocks_per_multiprocessor(block_size, 0, None)
        .unwrap_or(1)
        .max(1);
    let fused_grid = std::cmp::min(
        filt_blocks as u32,
        (prop.multiProcessorCount as u32).max(1) * fused_max_per_sm,
    )
    .max(1);
    let fused_cfg = LaunchConfig {
        grid_dim: (fused_grid, 1, 1),
        block_dim: (block_size, 1, 1),
        shared_mem_bytes: 0,
    };
    let use_round_fused = hyperparameters
        .as_ref()
        .and_then(|p| p.get("rfuse").and_then(|v| v.as_i64()))
        .unwrap_or(1)
        != 0
        && use_gfilter
        && use_lanes_kernel
        && !use_host_flags;
    let use_gsort = hyperparameters
        .as_ref()
        .and_then(|p| p.get("gsort").and_then(|v| v.as_i64()))
        .unwrap_or(1)
        != 0
        && use_round_fused;
    let gsort_arg: i32 = if use_gsort { 1 } else { 0 };
    let rmulti: usize = hyperparameters
        .as_ref()
        .and_then(|p| p.get("rmulti").and_then(|v| v.as_i64()))
        .map(|v| v.clamp(1, 256) as usize)
        .unwrap_or(200);
    let use_multi = use_round_fused && use_gsort && rmulti > 1;
    let mut rf_epoch: u32;
    let round_smem_words = std::cmp::max(moves_groups as usize * 64, 8 * 256);
    let round_smem_bytes = (round_smem_words * std::mem::size_of::<u32>()) as u32;
    let round_max_per_sm = if use_multi {
        rounds_fused_kernel
            .occupancy_max_active_blocks_per_multiprocessor(256, round_smem_bytes as usize, None)
            .unwrap_or(1)
            .max(1)
    } else {
        round_fused_kernel
            .occupancy_max_active_blocks_per_multiprocessor(256, round_smem_bytes as usize, None)
            .unwrap_or(1)
            .max(1)
    };
    let round_grid = std::cmp::min(
        moves_grid_x,
        (prop.multiProcessorCount as u32).max(1) * round_max_per_sm,
    )
    .max(1);
    let round_cfg = LaunchConfig {
        grid_dim: (round_grid, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: round_smem_bytes,
    };
    let mut d_edge_flags_pair = stream.alloc_zeros::<u64>(2 * challenge.num_hyperedges as usize)?;
    let rs_nt_max = (challenge.num_nodes as usize + 255) / 256;
    let mut d_tcnt = stream.alloc_zeros::<u32>(64 * rs_nt_max)?;
    let mut d_koff = stream.alloc_zeros::<u32>(rs_nt_max)?;
    let mut d_rf_he_dirty = stream.alloc_zeros::<u32>(challenge.num_hyperedges as usize)?;
    let rf_incr_flags: i32 = 0;
    let packed_edge_offsets: Vec<i32> = stream.memcpy_dtov(&challenge.d_hyperedge_offsets)?;
    let mut count_meta: Vec<u32> = Vec::with_capacity(challenge.num_hyperedges as usize);
    let mut count_words: usize = 0;
    for h in 0..challenge.num_hyperedges as usize {
        let pins = (packed_edge_offsets[h + 1] - packed_edge_offsets[h]) as usize;
        let format = if pins <= 255 {
            0u32
        } else if pins <= 65535 {
            1u32
        } else {
            2u32
        };
        count_meta.push(((count_words as u32) << 2) | format);
        count_words += 16usize << format;
    }
    let d_count_meta = stream.memcpy_stod(&count_meta)?;
    let mut d_part_counts = stream.alloc_zeros::<i32>(count_words.max(1))?;
    let mut kept_host: Vec<u64> = Vec::with_capacity(challenge.num_nodes as usize);
    let mut d_acc = stream.alloc_zeros::<u32>(challenge.num_nodes as usize)?;
    let mut d_acc_off = stream.alloc_zeros::<u32>(filt_blocks)?;
    let mut d_cand_tmp = stream.alloc_zeros::<u64>(challenge.num_nodes as usize)?;
    let mut d_rs_counts = stream.alloc_zeros::<u32>(4 * 256 * rs_nt_max)?;
    let mut rf_soft = false;
    let mut rf_launch_idx: u32;
    let mut d_tabu_upd = stream.alloc_zeros::<u32>(2 * challenge.num_nodes as usize)?;
    let mut tabu_upd_host: Vec<u32> = Vec::with_capacity(2 * challenge.num_nodes as usize);
    let mut d_part_upd = stream.alloc_zeros::<i32>(2 * challenge.num_nodes as usize)?;

    let mut d_fm_locked = stream.alloc_zeros::<i32>(challenge.num_nodes as usize)?;
    let mut d_fm_hdr = stream.alloc_zeros::<i32>(16)?;
    let mut d_fm_barrier = stream.alloc_zeros::<u32>(1)?;
    let mut d_fm_blk_gain = stream.alloc_zeros::<i32>(std::cmp::max(1, prop.multiProcessorCount as usize))?;
    let mut d_fm_blk_node = stream.alloc_zeros::<i32>(std::cmp::max(1, prop.multiProcessorCount as usize))?;
    let mut d_fm_pass_node = stream.alloc_zeros::<i32>(1024)?;
    let mut d_fm_pass_from = stream.alloc_zeros::<i32>(1024)?;
    let mut d_fm_pass_to = stream.alloc_zeros::<i32>(1024)?;
    let mut d_fm_pass_gain = stream.alloc_zeros::<i32>(1024)?;    
    let mut d_eject_any = stream.alloc_zeros::<i32>(challenge.num_nodes as usize)?;
    let mut d_eject_free = stream.alloc_zeros::<i32>(challenge.num_nodes as usize)?;

    let exact_loop_requested = hyperparameters
        .as_ref()
        .and_then(|p| p.get("exact_loop").and_then(|v| v.as_i64()))
        .unwrap_or(1)
        != 0;
    let exact_batch_rounds: u64 = hyperparameters
        .as_ref()
        .and_then(|p| p.get("exact_batch_rounds").and_then(|v| v.as_u64()))
        .unwrap_or(512)
        .clamp(1, 512);
    let exact_block = if hyperparameters
        .as_ref()
        .and_then(|p| p.get("exact_wide").and_then(|v| v.as_i64()))
        .unwrap_or(1)
        != 0
    {
        std::cmp::min(512, prop.maxThreadsPerBlock as u32)
    } else {
        128
    };
    let sm_count = std::cmp::max(1, prop.multiProcessorCount as u32);
    let requested_grid = hyperparameters
        .as_ref()
        .and_then(|p| p.get("exact_grid_cap").and_then(|v| v.as_u64()))
        .unwrap_or(0);
    let exact_max_per_sm = exact_loop_kernel
        .as_ref()
        .and_then(|k| k.occupancy_max_active_blocks_per_multiprocessor(exact_block, 0, None).ok())
        .unwrap_or(1)
        .max(1);
    let exact_grid = if requested_grid == 0 {
        sm_count.saturating_mul(exact_max_per_sm).max(1)
    } else {
        let max_grid = sm_count.saturating_mul(exact_max_per_sm).max(1) as u64;
        std::cmp::max(1, requested_grid.min(max_grid) as u32)
    };
    let exact_cfg = LaunchConfig {
        grid_dim: (exact_grid, 1, 1),
        block_dim: (exact_block, 1, 1),
        shared_mem_bytes: 0,
    };
    let exact_ntiles = ((challenge.num_nodes as u32 + exact_block - 1) / exact_block) as i32;
    let fm_grid = std::cmp::max(1, sm_count);
    let exact_hardware_ok = challenge.num_parts <= 64
        && challenge.num_nodes < 524288
        && prop.sharedMemPerBlock >= 40 * 1024
        && prop.sharedMemPerMultiprocessor >= 80 * 1024
        && challenge.num_nodes >= 256;
    let exact_enabled = exact_loop_requested
        && exact_loop_kernel.is_some()
        && exact_hardware_ok
        && move_limit <= (i32::MAX as usize) / 3;
    let mut exact_used = false;
    let mut exact_active;
    let mut fused_calls: u32 = 0;
    let mut zero_streak: usize;
    let pend_n_a: i32 = 0;
    let pend_until_a: i32 = 0;
    let pend_n_b: i32 = 0;
    let pend_until_b: i32 = 0;
    let run_off: u64 = (hp_i64g("seed", 0).max(0) as u64).wrapping_mul(7919);
    let run_stop: i32 = 0;

    let mut d_grid_barrier = stream.alloc_zeros::<u32>(1)?;
    let mut d_exact_tabu = stream.alloc_zeros::<i32>(challenge.num_nodes as usize)?;
    let mut d_mark_nodes = stream.alloc_zeros::<i32>(2 * challenge.num_nodes as usize + 8)?;
    let mut d_max_gain = stream.alloc_zeros::<i32>(1)?;
    let nblk = exact_grid as usize;
    let ntiles = ((challenge.num_nodes as usize + exact_block as usize - 1) / exact_block as usize)
        .max(1);
    let mut d_blk_elig =
        stream.alloc_zeros::<i32>(std::cmp::max(1, std::cmp::max(nblk, ntiles)))?;
    let mut d_tile_valid =
        stream.alloc_zeros::<i32>(std::cmp::max(1, std::cmp::max(nblk, ntiles)))?;
    let mut d_cand = stream.alloc_zeros::<i32>(1 + 2 * challenge.num_nodes as usize)?;
    let mut d_exact_bucket_keys =
        stream.alloc_zeros::<u64>(std::cmp::max(64 * 4096, challenge.num_nodes as usize))?;
    let mut d_exact_bucket_counts = stream.alloc_zeros::<i32>(128)?;
    let mut d_exact_selected = stream.alloc_zeros::<u64>(challenge.num_nodes as usize)?;
    let mut d_exact_ordered = stream.alloc_zeros::<i32>(challenge.num_nodes as usize)?;
    let mut d_exact_control = stream.alloc_zeros::<i32>(32)?;
    let mut exact_control_host = [0i32; 32];
    let mut exact_tabu_host = vec![0i32; challenge.num_nodes as usize];
    let mut d_count_epoch = stream.alloc_zeros::<i32>(
        std::cmp::max(challenge.num_hyperedges as usize, challenge.num_nodes as usize),
    )?;
    let mut d_count_list = stream.alloc_zeros::<i32>(
        (1 + challenge.num_hyperedges as usize).max(2 * exact_grid as usize + 2),
    )?;
    let mut d_selected_old_parts = stream.alloc_zeros::<i32>(challenge.num_nodes as usize)?;
    let mut d_parallel_data = stream.alloc_zeros::<i32>(577)?;
    let mut d_parallel_events = stream.alloc_zeros::<u64>(1024)?;
    let mut exact_lcg_host = Vec::<u64>::with_capacity(2 * (challenge.num_nodes as usize + 1));
    let (mut lcg_a, mut lcg_c) = (1u64, 0u64);
    for _ in 0..=challenge.num_nodes as usize {
        exact_lcg_host.push(lcg_a);
        exact_lcg_host.push(lcg_c);
        lcg_a = lcg_a.wrapping_mul(6364136223846793005u64);
        lcg_c = lcg_c
            .wrapping_mul(6364136223846793005u64)
            .wrapping_add(1442695040888963407u64);
    }
    let d_exact_lcg_table = stream.memcpy_stod(&exact_lcg_host)?;    
    let ff_warps = (exact_grid as usize) * ((exact_block as usize + 31) / 32).max(1);
    let mv_units: Vec<(i32, i32, i32)> = (0..challenge.num_nodes as usize)
        .map(|n| {
            let s = node_offsets_host[n];
            (n as i32, s, node_offsets_host[n + 1] - s)
        })
        .collect();
    let (mut mv_slots_host, n_mv_tasks) = ff_build_slots(&mv_units, ff_warps);
    let mut fe_units: Vec<(i32, i32, i32)> =
        Vec::with_capacity(challenge.num_hyperedges as usize);
    let mut fe_giant_host: Vec<i32> = Vec::new();
    for h in 0..(challenge.num_hyperedges as usize) {
        let st = hedge_offsets_host[h];
        let sz = hedge_sizes_host[h];
        if sz > 256 {
            fe_giant_host.push(h as i32);
            fe_giant_host.push(st);
            fe_giant_host.push(sz);
            fe_giant_host.push(0);
        } else {
            fe_units.push((h as i32, st, sz));
        }
    }
    let (mut fe_slots_host, n_fe_tasks) = ff_build_slots(&fe_units, ff_warps);
    let n_fe_giant: i32 = (fe_giant_host.len() / 4) as i32;
    if mv_slots_host.is_empty() {
        mv_slots_host.resize(4, 0);
    }
    if fe_slots_host.is_empty() {
        fe_slots_host.resize(4, 0);
    }
    if fe_giant_host.is_empty() {
        fe_giant_host.resize(4, 0);
    }
    let d_mv_slots = stream.memcpy_stod(&mv_slots_host)?;
    let d_fe_slots = stream.memcpy_stod(&fe_slots_host)?;
    let d_fe_giant = stream.memcpy_stod(&fe_giant_host)?;

    macro_rules! flush_part_upd {
        () => {{
            if !part_upd_host.is_empty() {
                stream.memcpy_htod(&partition_host_refine, &mut d_partition)?;
                part_upd_host.clear();
            }
        }};
    }
    macro_rules! refresh_host_mirrors_from_device {
        () => {{
            stream.memcpy_dtoh(&d_partition, &mut partition_host_refine)?;
            stream.memcpy_dtoh(&d_nodes_in_part, &mut nodes_in_part_host)?;
        }};
    }

    macro_rules! launch_exact_budget {
        ($start:expr, $end:expr, $off:expr, $sched_end:expr, $pert_end:expr, $bonus:expr) => {{
            let mut pos: i32 = $start;
            let end: i32 = $end;
            let off: u64 = $off;
            let sched_end: i32 = $sched_end;
            let pert_end: i32 = $pert_end;
            let use_exact_bonus: i32 = $bonus;
            let fz_use: i32 = 0;
            let schedule_exp = sched_exp as i32;
            let mut local_stagnant: i32 = 0;
            let mut local_zero: i32 = 0;
            if let Some(ref exact_loop_kernel) = exact_loop_kernel {
                if exact_enabled {
                    while pos < end {
                        let initial_barrier_base = fused_calls.wrapping_mul(exact_grid);
                        let arg_round0 = pos;
                        let arg_ml = move_limit.min(i32::MAX as usize) as i32;
                        let arg_nh = challenge.num_hyperedges as i32;
                        let arg_cw = count_words as i32;
                        let arg_run_end = end;
                        let left_base = std::cmp::max(0, sched_end) as u64;
                        let prob_den_base: u64 = left_base.saturating_pow(sched_exp as u32);
                        unsafe {
                            stream
                                .launch_builder(exact_loop_kernel)
                                .arg(&(challenge.num_nodes as i32))
                                .arg(&(challenge.num_parts as i32))
                                .arg(&(challenge.max_part_size as i32))
                                .arg(&challenge.d_hyperedge_nodes)
                                .arg(&challenge.d_node_hyperedges)
                                .arg(&mut d_partition)
                                .arg(&mut d_nodes_in_part)
                                .arg(&d_fe_slots)
                                .arg(&n_fe_tasks)
                                .arg(&d_fe_giant)
                                .arg(&n_fe_giant)
                                .arg(&d_mv_slots)
                                .arg(&n_mv_tasks)
                                .arg(&mut d_edge_flags_pair)
                                .arg(&mut d_move_priorities)
                                .arg(&mut d_grid_barrier)
                                .arg(&initial_barrier_base)
                                .arg(&mut d_exact_tabu)
                                .arg(&d_mark_nodes)
                                .arg(&pend_n_a)
                                .arg(&pend_until_a)
                                .arg(&pend_n_b)
                                .arg(&pend_until_b)
                                .arg(&arg_round0)
                                .arg(&off)
                                .arg(&exact_batch_rounds)
                                .arg(&prob_den_base)
                                .arg(&mut d_max_gain)
                                .arg(&mut d_blk_elig)
                                .arg(&mut d_tile_valid)
                                .arg(&exact_ntiles)
                                .arg(&mut d_cand)
                                .arg(&arg_run_end)
                                .arg(&sched_end)
                                .arg(&schedule_exp)
                                .arg(&arg_ml)
                                .arg(&(slack_early as i32))
                                .arg(&(slack_mid as i32))
                                .arg(&(slack_late as i32))
                                .arg(&(tabu_tenure as i32))
                                .arg(&(tabu_mark_base as i32))
                                .arg(&(tabu_mark_mult as i32))
                                .arg(&pert_end)
                                .arg(&run_stop)
                                .arg(&local_stagnant)
                                .arg(&local_zero)
                                .arg(&mut d_exact_bucket_keys)
                                .arg(&mut d_exact_bucket_counts)
                                .arg(&mut d_exact_selected)
                                .arg(&mut d_exact_ordered)
                                .arg(&mut d_exact_control)
                                .arg(&d_exact_lcg_table)
                                .arg(&challenge.d_node_offsets)
                                .arg(&challenge.d_hyperedge_offsets)
                                .arg(&arg_nh)
                                .arg(&mut d_part_counts)
                                .arg(&mut d_count_epoch)
                                .arg(&mut d_count_list)
                                .arg(&mut d_selected_old_parts)
                                .arg(&mut d_parallel_data)
                                .arg(&mut d_parallel_events)
                                .arg(&d_count_meta)
                                .arg(&arg_cw)
                                .arg(&use_exact_bonus)
.arg(&d_frozen)
.arg(&fz_use)
                                .launch(exact_cfg.clone())?;
                        }
                        stream.memcpy_dtoh(&d_exact_control, &mut exact_control_host)?;
                        let reason = exact_control_host[0];
                        let completed = exact_control_host[1] as usize;
                        if exact_control_host[2] < 0 || reason < 0 || reason > 4 {
                            anyhow::bail!("Invalid exact-round control record");
                        }
                        fused_calls = fused_calls.wrapping_add(exact_control_host[2] as u32);
                        total_moves_executed += exact_control_host[3] as usize;
                        local_stagnant = exact_control_host[4];
                        local_zero = exact_control_host[5];
                        pos = pos.saturating_add(completed as i32);
                        match reason {
                            0 => {
                                if completed == 0 {
                                    anyhow::bail!("Exact round batch made no progress");
                                }
                            }
                            _ => break,
                        }
                    }
                    refresh_host_mirrors_from_device!();
                }
            }
            anyhow::Ok(())
        }};
    }
   
    macro_rules! fm_polish_pass {
        ($max_steps:expr) => {{
            let max_steps: i32 = $max_steps;
            let fm_barrier_base: u32 = 0;
            stream.memset_zeros(&mut d_fm_locked)?;
            stream.memset_zeros(&mut d_fm_hdr)?;
            stream.memset_zeros(&mut d_fm_barrier)?;
            let fm_cfg = LaunchConfig {
                grid_dim: (fm_grid, 1, 1),
                block_dim: (exact_block, 1, 1),
                shared_mem_bytes: 0,
            };
            unsafe {
                stream
                    .launch_builder(&fm_pass_kernel)
                    .arg(&(challenge.num_nodes as i32))
                    .arg(&(challenge.num_hyperedges as i32))
                    .arg(&(challenge.num_parts as i32))
                    .arg(&(challenge.max_part_size as i32))
                    .arg(&challenge.d_hyperedge_nodes)
                    .arg(&challenge.d_hyperedge_offsets)
                    .arg(&challenge.d_node_hyperedges)
                    .arg(&challenge.d_node_offsets)
                    .arg(&mut d_partition)
                    .arg(&mut d_nodes_in_part)
                    .arg(&mut d_edge_flags_pair)
                    .arg(&mut d_move_priorities)
                    .arg(&mut d_fm_locked)
                    .arg(&mut d_fm_barrier)
                    .arg(&fm_barrier_base)
                    .arg(&mut d_fm_hdr)
                    .arg(&mut d_fm_blk_gain)
                    .arg(&mut d_fm_blk_node)
                    .arg(&mut d_fm_pass_node)
                    .arg(&mut d_fm_pass_from)
                    .arg(&mut d_fm_pass_to)
                    .arg(&mut d_fm_pass_gain)
                    .arg(&max_steps)
                    .launch(fm_cfg)?;
            }
            anyhow::Ok(())
        }};
    }

    macro_rules! do_ejection_phase {
        () => {{
            let np = num_parts_usize;
            let cap = challenge.max_part_size as i32;
            let nn = challenge.num_nodes as usize;
            stream.memcpy_dtoh(&d_partition, &mut partition_host_refine)?;
            stream.memcpy_dtoh(&d_nodes_in_part, &mut nodes_in_part_host)?;
            unsafe {
                stream
                    .launch_builder(&precompute_edge_flags_kernel)
                    .arg(&(challenge.num_hyperedges as i32))
                    .arg(&(challenge.num_nodes as i32))
                    .arg(&challenge.d_hyperedge_nodes)
                    .arg(&challenge.d_hyperedge_offsets)
                    .arg(&d_partition)
                    .arg(&mut d_edge_flags_all)
                    .arg(&mut d_edge_flags_double)
                    .launch(hedge_cfg.clone())?;
                stream
                    .launch_builder(&ejection_moves_kernel)
                    .arg(&(challenge.num_nodes as i32))
                    .arg(&(challenge.num_parts as i32))
                    .arg(&(challenge.max_part_size as i32))
                    .arg(&challenge.d_node_hyperedges)
                    .arg(&challenge.d_node_offsets)
                    .arg(&d_partition)
                    .arg(&d_nodes_in_part)
                    .arg(&d_edge_flags_all)
                    .arg(&d_edge_flags_double)
                    .arg(&mut d_eject_any)
                    .arg(&mut d_eject_free)
                    .launch(cfg.clone())?;
            }
            let any_host = stream.memcpy_dtov(&d_eject_any)?;
            let free_host = stream.memcpy_dtov(&d_eject_free)?;

            let mut eject_list: Vec<Vec<(usize, usize, i32)>> = vec![Vec::new(); np];
            for u in 0..nn {
                let rec = free_host[u];
                if rec == 0x7FFF_FFFF {
                    continue;
                }
                let g = ((rec >> 16) as i16) as i32;
                let c = (rec & 63) as usize;
                let b = partition_host_refine[u] as usize;
                if b < np && c < np && c != b {
                    eject_list[b].push((u, c, g));
                }
            }
            for l in eject_list.iter_mut() {
                l.sort_unstable_by(|a, b| b.2.cmp(&a.2).then(a.0.cmp(&b.0)));
            }

            let mut incoming: Vec<(usize, usize, i32)> = Vec::new();
            for v in 0..nn {
                let rec = any_host[v];
                if rec == 0x7FFF_FFFF {
                    continue;
                }
                let g = ((rec >> 16) as i16) as i32;
                let b = (rec & 63) as usize;
                let cur = partition_host_refine[v] as usize;
                if b < np && b != cur && cur < np && g > 0 && nodes_in_part_host[b] >= cap {
                    incoming.push((v, b, g));
                }
            }
            incoming.sort_unstable_by(|a, b| b.2.cmp(&a.2).then(a.0.cmp(&b.0)));

            let mut used = vec![false; nn];
            let mut applied = 0i32;
            for &(v, b, gv) in incoming.iter() {
                if used[v] {
                    continue;
                }
                if nodes_in_part_host[b] < cap {
                    continue;
                }
                let cur_v = partition_host_refine[v] as usize;
                if cur_v == b || cur_v >= np {
                    continue;
                }
                if nodes_in_part_host[cur_v] <= 1 {
                    continue;
                }
                let mut chosen_u = usize::MAX;
                let mut chosen_c = usize::MAX;
                for &(u, c, gu) in eject_list[b].iter() {
                    if used[u] || u == v {
                        continue;
                    }
                    if partition_host_refine[u] as usize != b {
                        continue;
                    }
                    if nodes_in_part_host[b] <= 1 {
                        break;
                    }
                    if c >= np || c == b {
                        continue;
                    }
                    if nodes_in_part_host[c] >= cap {
                        continue;
                    }
                    if gv + gu <= 0 {
                        continue;
                    }
                    chosen_u = u;
                    chosen_c = c;
                    break;
                }
                if chosen_u != usize::MAX {
                    let u = chosen_u;
                    let c = chosen_c;
                    if partition_host_refine[u] as usize == b
                        && nodes_in_part_host[b] > 1
                        && nodes_in_part_host[c] < cap
                        && partition_host_refine[v] as usize == cur_v
                        && cur_v != b
                        && nodes_in_part_host[cur_v] > 1
                    {
                        partition_host_refine[u] = c as i32;
                        nodes_in_part_host[b] -= 1;
                        nodes_in_part_host[c] += 1;
                        partition_host_refine[v] = b as i32;
                        nodes_in_part_host[cur_v] -= 1;
                        nodes_in_part_host[b] += 1;
                        used[u] = true;
                        used[v] = true;
                        applied += 1;
                    }
                }
            }
            if applied > 0 {
                stream.memcpy_htod(&partition_host_refine, &mut d_partition)?;
                stream.memcpy_htod(&nodes_in_part_host, &mut d_nodes_in_part)?;
            }
            anyhow::Ok(applied)
        }};
    }

    macro_rules! launch_compute_moves {
        ($floor:expr) => {{
            let floor_arg: i32 = $floor;
            if use_lanes_kernel {
        unsafe {
            stream
                        .launch_builder(&compute_moves_kernel)
                .arg(&(challenge.num_nodes as i32))
                        .arg(&(challenge.num_parts as i32))
                        .arg(&(challenge.max_part_size as i32))
                        .arg(&challenge.d_node_hyperedges)
                        .arg(&challenge.d_node_offsets)
                .arg(&d_partition)
                        .arg(&d_nodes_in_part)
                        .arg(&d_edge_flags_all)
                        .arg(&d_edge_flags_double)
                        .arg(&mut d_move_priorities)
                        .arg(&moves_lanes)
                        .arg(&tiebreak)
                        .arg(&floor_arg)
                        .launch(cfg_moves.clone())?;
                }
            } else {
        unsafe {
            stream
                        .launch_builder(&compute_moves_orig_kernel)
                .arg(&(challenge.num_nodes as i32))
                .arg(&(challenge.num_parts as i32))
                .arg(&(challenge.max_part_size as i32))
                .arg(&challenge.d_node_hyperedges)
                .arg(&challenge.d_node_offsets)
                .arg(&d_partition)
                .arg(&d_nodes_in_part)
                .arg(&d_edge_flags_all)
                .arg(&d_edge_flags_double)
                .arg(&mut d_move_priorities)
                        .arg(&floor_arg)
                        .launch(cfg_moves_orig.clone())?;
                }
            }
            unsafe {
                stream
                    .launch_builder(&compute_exact_heavy_moves_kernel)
                    .arg(&(challenge.num_nodes as i32))
                    .arg(&(challenge.num_parts as i32))
                    .arg(&(challenge.max_part_size as i32))
                    .arg(&challenge.d_hyperedge_nodes)
                    .arg(&challenge.d_hyperedge_offsets)
                    .arg(&challenge.d_node_hyperedges)
                    .arg(&challenge.d_node_offsets)
                    .arg(&d_partition)
                    .arg(&d_nodes_in_part)
                    .arg(&mut d_move_priorities)
                    .arg(&floor_arg)
                    .launch(cfg.clone())?;
            }
        }};
    }

    macro_rules! eval_connectivity {
        () => {{
            flush_part_upd!();
            unsafe {
                stream
                    .launch_builder(&connectivity_reduce_kernel)
                    .arg(&(challenge.num_hyperedges as i32))
                    .arg(&challenge.d_hyperedge_nodes)
                    .arg(&challenge.d_hyperedge_offsets)
                    .arg(&d_partition)
                    .arg(&mut d_total_connectivity)
                    .launch(connectivity_reduce_cfg.clone())?;
            }
            let block_sums = stream.memcpy_dtov(&d_total_connectivity)?;
            let num_blocks =
                ((challenge.num_hyperedges as u32 + block_size * 2 - 1) / (block_size * 2))
                    as usize;
            block_sums[..num_blocks].iter().sum::<i32>()
        }};
    }
    macro_rules! restore_loop_best {
        () => {{
            partition_host_refine.copy_from_slice(&best_loop_partition);
            nodes_in_part_host.copy_from_slice(&best_loop_nodes_in_part);
            stream.memcpy_htod(&partition_host_refine, &mut d_partition)?;
            stream.memcpy_htod(&nodes_in_part_host, &mut d_nodes_in_part)?;
            part_upd_host.clear();
            host_flags_valid = false;
        }};
    }
    macro_rules! note_loop_best {
        () => {{
            let conn = eval_connectivity!();
            if conn < best_loop_conn {
                let mut sizes = vec![0i32; num_parts_usize];
                let mut feasible = true;
                let cap = challenge.max_part_size as i32;
                for &part in partition_host_refine.iter() {
                    if part < 0 || (part as usize) >= num_parts_usize {
                        feasible = false;
                        break;
                    }
                    sizes[part as usize] += 1;
                }
                if feasible && sizes.iter().all(|&size| size >= 1 && size <= cap) {
                    best_loop_conn = conn;
                    best_loop_partition.clear();
                    best_loop_partition.extend_from_slice(&partition_host_refine);
                    best_loop_nodes_in_part.clear();
                    best_loop_nodes_in_part.extend_from_slice(&sizes);
                }
            }
        }};
    }

    if use_round_fused {
        stream.memcpy_htod(&filt_hdr_zero, &mut d_filt_hdr)?;
        tabu_upd_host.clear();
        part_upd_host.clear();
        defer_part_upload = !use_multi;
    }
    let cycle_bounds = |r: usize| -> (usize, usize, usize) {
        if reheat_cycles > 1 {
            let c = std::cmp::min(r / cycle_len, reheat_cycles - 1);
            let s = c * cycle_len;
            let e = if c + 1 == reheat_cycles { refinement_rounds } else { s + cycle_len };
            (c, s, e)
        } else {
            (0usize, 0usize, refinement_rounds)
        }
    };
    let cluster_cfg = LaunchConfig {
        grid_dim: (
            (challenge.num_hyperedges as u32 + block_size - 1) / block_size,
            1,
            1,
        ),
        block_dim: (block_size, 1, 1),
        shared_mem_bytes: 0,
    };
    let zeros_part: Vec<i32> = vec![0; challenge.num_nodes as usize];
    let zeros_nip: Vec<i32> = vec![0; challenge.num_parts as usize];

    macro_rules! mid_swap {
        () => {{
            let np = num_parts_usize;
            stream.memcpy_dtoh(&d_partition, &mut partition_host_swap)?;
            unsafe {
                stream
                    .launch_builder(&precompute_edge_flags_kernel)
                    .arg(&(challenge.num_hyperedges as i32))
                    .arg(&(challenge.num_nodes as i32))
                    .arg(&challenge.d_hyperedge_nodes)
                    .arg(&challenge.d_hyperedge_offsets)
                    .arg(&mut d_partition)
                    .arg(&mut d_edge_flags_all)
                    .arg(&mut d_edge_flags_double)
                    .launch(hedge_cfg.clone())?;
                stream
                    .launch_builder(&compute_swap_gains_kernel)
                    .arg(&(challenge.num_nodes as i32))
                    .arg(&(challenge.num_parts as i32))
                    .arg(&neg_gain_thresh)
                    .arg(&challenge.d_node_hyperedges)
                    .arg(&challenge.d_node_offsets)
                    .arg(&mut d_partition)
                    .arg(&mut d_edge_flags_all)
                    .arg(&mut d_edge_flags_double)
                    .arg(&mut d_swap_gains)
                    .launch(cfg.clone())?;
            }
            for v in part_to_part.iter_mut() {
                v.clear();
            }
            stream.memcpy_dtoh(&d_swap_gains, &mut swap_gains_host)?;
            for node in 0..(challenge.num_nodes as usize) {
                let src = partition_host_swap[node] as usize;
                if src >= np {
                    continue;
                }
                for k in 0..3usize {
                    let val = swap_gains_host[node * 3 + k];
                    if val == 0 {
                        continue;
                    }
                    let tgt = (val & 0xFFFF) as usize;
                    let gain = ((val >> 16) as i16) as i32;
                    if tgt < np && tgt != src {
                        part_to_part[src * np + tgt].push((node, gain));
                    }
                }
            }
            partition_mut_swap.copy_from_slice(&partition_host_swap);
            let mut swap_count = 0usize;
            for a in 0..np {
                for b in (a + 1)..np {
                    let idx_ab = a * np + b;
                    let idx_ba = b * np + a;
                    if part_to_part[idx_ab].is_empty() || part_to_part[idx_ba].is_empty() {
                        continue;
                    }
                    part_to_part[idx_ab].sort_unstable_by(|x, y| y.1.cmp(&x.1));
                    part_to_part[idx_ba].sort_unstable_by(|x, y| y.1.cmp(&x.1));
                    let lab_len = part_to_part[idx_ab].len();
                    let lba_len = part_to_part[idx_ba].len();
                    used_ba_buf.clear();
                    used_ba_buf.resize(lba_len, false);
                    for i in 0..lab_len {
                        let (node_a, gain_a) = part_to_part[idx_ab][i];
                        if partition_mut_swap[node_a] as usize != a {
                            continue;
                        }
                        let sl = std::cmp::min(lba_len, scan_limit_swap);
                        let mut best_j = usize::MAX;
                        for j in 0..sl {
                            if used_ba_buf[j] {
                                continue;
                            }
                            let (node_b, gain_b) = part_to_part[idx_ba][j];
                            if partition_mut_swap[node_b] as usize != b {
                                continue;
                            }
                            if gain_a + gain_b > 0 {
                                best_j = j;
                            }
                            break;
                        }
                        if best_j < lba_len {
                            let (node_b, _) = part_to_part[idx_ba][best_j];
                            partition_mut_swap[node_a] = b as i32;
                            partition_mut_swap[node_b] = a as i32;
                            used_ba_buf[best_j] = true;
                            swap_count += 1;
                        }
                    }
                }
            }
            if swap_count > 0 {
                stream.memcpy_htod(&partition_mut_swap, &mut d_partition)?;
                partition_host_refine.copy_from_slice(&partition_mut_swap);
                part_upd_host.clear();
                host_flags_valid = false;
            }
            swap_count
        }};
    }

    let mut d_louvain_comm = stream.alloc_zeros::<i32>(challenge.num_nodes as usize)?;
    let mut d_louvain_snap = stream.alloc_zeros::<i32>(challenge.num_nodes as usize)?;

    macro_rules! build_louvain_clusters {
        ($c:expr) => {{
            let c_arg: i32 = $c;
            let lv_block = std::cmp::min(512u32, prop.maxThreadsPerBlock as u32).max(64u32);
            let lv_cfg = LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (lv_block, 1, 1),
                shared_mem_bytes: 0,
            };
            let lv_sweeps: i32 = 4;
            unsafe {
                stream
                    .launch_builder(&louvain_kernel)
                    .arg(&(challenge.num_nodes as i32))
                    .arg(&(challenge.num_hyperedges as i32))
                    .arg(&c_arg)
                    .arg(&lv_sweeps)
                    .arg(&challenge.d_hyperedge_offsets)
                    .arg(&challenge.d_hyperedge_nodes)
                    .arg(&challenge.d_node_offsets)
                    .arg(&challenge.d_node_hyperedges)
                    .arg(&mut d_louvain_comm)
                    .arg(&mut d_louvain_snap)
                    .launch(lv_cfg)?;
            }
            let comm_host = stream.memcpy_dtov(&d_louvain_comm)?;
            let ncomm_cap = std::cmp::max(1, c_arg) as usize;
            let mut remap: Vec<i32> = vec![-1; ncomm_cap];
            let mut next_id = 0i32;
            let mut hc_host = vec![0i32; challenge.num_hyperedges as usize];
            for h in 0..challenge.num_hyperedges as usize {
                let s = hedge_offsets_host[h] as usize;
                let e = hedge_offsets_host[h + 1] as usize;
                if e > s {
                    let fp = hyperedge_nodes_host[s] as usize;
                    if fp < comm_host.len() {
                        let c = comm_host[fp];
                        if c >= 0 && (c as usize) < remap.len() {
                            if remap[c as usize] < 0 {
                                remap[c as usize] = next_id;
                                next_id += 1;
                            }
                            hc_host[h] = remap[c as usize];
                        }
                    }
                }
            }
            stream.memcpy_htod(&hc_host, &mut d_hyperedge_clusters)?;
        }};
    }

    for pass in 0..n_passes {
    let probing = ninit > 1 && pass < ninit;
    let full_idx = pass.saturating_sub(ninit);
    let last_full = pass + 1 == n_passes;
    if ninit > 1 && pass == ninit {
        let mut r: Vec<(i64, usize)> = probe_results.iter().map(|&(i, c)| (c, i)).collect();
        r.sort();
        ranked_candidates = r.into_iter().map(|(_, i)| i).collect();
    }
    let cand_idx = if probing {
        pass
    } else if ninit > 1 {
        ranked_candidates[full_idx.min(ranked_candidates.len().saturating_sub(1))]
    } else {
        0
    };
    let (cinit, init_restart_id) = init_candidates[cand_idx];
    let refinement_rounds = if probing {
        probe_rounds.min(full_refinement_rounds)
    } else {
        full_refinement_rounds
    };
    if pass > 0 {
        host_flags_valid = false;
        stagnant_rounds = 0;
        defer_part_upload = !use_multi;
        stream.memcpy_htod(&zeros_part, &mut d_partition)?;
        stream.memcpy_htod(&zeros_nip, &mut d_nodes_in_part)?;
    }
    stream.memcpy_htod(&filt_hdr_zero, &mut d_filt_hdr)?;
    node_tabu_until.fill(0);
    tabu_mirror.fill(0);
    stream.memcpy_htod(&tabu_mirror, &mut d_tabu_until)?;
    tabu_dirty = true;
    tabu_upd_host.clear();
    part_upd_host.clear();
    rf_epoch = 0;
    rf_launch_idx = 0;
    exact_active = exact_enabled;
    fused_calls = 0;
    zero_streak = 0;
    stream.memset_zeros(&mut d_grid_barrier)?;
    stream.memset_zeros(&mut d_exact_control)?;
    stream.memset_zeros(&mut d_exact_tabu)?;
    stream.memset_zeros(&mut d_mark_nodes)?;
    best_loop_partition.clear();
    best_loop_nodes_in_part.clear();
    let mut loop_ckpt_next: usize = 2000;
    let mut hg_next_swap = 5000usize;

    if cinit == 2 {
        build_louvain_clusters!(num_hedge_clusters);
    } else if cinit == 0 {
        unsafe {
            stream
                .launch_builder(&hyperedge_cluster_mh_kernel)
                .arg(&(challenge.num_hyperedges as i32))
                .arg(&(num_hedge_clusters as i32))
                .arg(&challenge.d_hyperedge_offsets)
                .arg(&challenge.d_hyperedge_nodes)
                .arg(&k_hashes)
                .arg(&d_hash_a)
                .arg(&d_hash_b)
                .arg(&mut d_hyperedge_clusters)
                .launch(cluster_cfg)?;
        }
    } else {
        unsafe {
            stream
                .launch_builder(&hyperedge_cluster_kernel)
                .arg(&(challenge.num_hyperedges as i32))
                .arg(&(num_hedge_clusters as i32))
                .arg(&challenge.d_hyperedge_offsets)
                .arg(&challenge.d_hyperedge_nodes)
                .arg(&mut d_hyperedge_clusters)
                .launch(cluster_cfg)?;
        }
    }
    unsafe {
        stream
            .launch_builder(&compute_preferences_kernel)
            .arg(&(challenge.num_nodes as i32))
            .arg(&(challenge.num_parts as i32))
            .arg(&(num_hedge_clusters as i32))
            .arg(&challenge.d_node_hyperedges)
            .arg(&challenge.d_node_offsets)
            .arg(&d_hyperedge_clusters)
            .arg(&challenge.d_hyperedge_offsets)
            .arg(&init_restart_id)
            .arg(&init_random_seed)
            .arg(&mut d_pref_parts)
            .arg(&mut d_pref_priorities)
            .launch(cfg.clone())?;
    }
    let pref_parts = stream.memcpy_dtov(&d_pref_parts)?;
    let pref_priorities = stream.memcpy_dtov(&d_pref_priorities)?;
    let mut indices: Vec<usize> = (0..challenge.num_nodes as usize).collect();
    indices.sort_unstable_by(|&a, &b| {
        pref_priorities[b].cmp(&pref_priorities[a]).then_with(|| a.cmp(&b))
    });
    let sorted_nodes: Vec<i32> = indices.iter().map(|&i| i as i32).collect();
    let sorted_parts: Vec<i32> = indices.iter().map(|&i| pref_parts[i]).collect();
    let d_sorted_nodes = stream.memcpy_stod(&sorted_nodes)?;
    let d_sorted_parts = stream.memcpy_stod(&sorted_parts)?;
    unsafe {
        stream
            .launch_builder(&execute_assignments_kernel)
            .arg(&(challenge.num_nodes as i32))
            .arg(&(challenge.num_parts as i32))
            .arg(&(challenge.max_part_size as i32))
            .arg(&d_sorted_nodes)
            .arg(&d_sorted_parts)
            .arg(&mut d_partition)
            .arg(&mut d_nodes_in_part)
            .launch(one_thread_cfg.clone())?;
    }
    stream.memcpy_dtoh(&d_partition, &mut partition_host_refine)?;
    stream.memcpy_dtoh(&d_nodes_in_part, &mut nodes_in_part_host)?;
    let mut ml_applied = false;
    let mut screen_best_c: i32 = 32;
    if hp_mlinit != 0 && pass == 0 {
        let t_ml = std::time::Instant::now();
        let he_off_ml: Vec<u32> = hedge_offsets_host.iter().map(|&x| x as u32).collect();
        let he_nodes_ml: Vec<u32> = hyperedge_nodes_host.iter().map(|&x| x as u32).collect();
        let fb = move || -> bool { super::fuel_remaining() > 5_000_000_000 };
        if let Some(p) = super::hrefine::ml_construct(
            challenge.num_nodes as usize, challenge.num_hyperedges as usize, challenge.num_parts as usize,
            &he_off_ml, &he_nodes_ml, challenge.max_part_size, init_random_seed as u64, hp_ml_stop, hp_i64g("ml_div", 4) as u32, hp_i64g("ml_fmr", 2) as usize, hp_i64g("ml_fine", 1) as usize, dbg_on, &fb,
        ) {
            let pi: Vec<i32> = p.iter().map(|&x| x as i32).collect();
            let mut sz = vec![0i32; challenge.num_parts as usize];
            for &x in pi.iter() { sz[x as usize] += 1; }
            stream.memcpy_htod(&pi, &mut d_partition)?;
            stream.memcpy_htod(&sz, &mut d_nodes_in_part)?;
            partition_host_refine.copy_from_slice(&pi);
            nodes_in_part_host.copy_from_slice(&sz);
            host_flags_valid = false;
            ml_applied = true;
            if dbg_on { eprintln!("DBG mlinit ok {} ms", t_ml.elapsed().as_millis()); }
        } else if dbg_on { eprintln!("DBG mlinit failed"); }
    }
    if dbg_on {
        eprintln!("DBG pass {} cinit {} init_cut {}", pass, cinit, eval_connectivity!());
    }

            macro_rules! build_cluster_start {
                ($c:expr) => {{
                    let c_arg: i32 = $c;
                    stream.memset_zeros(&mut d_nodes_in_part)?;
                    if cinit == 2 {
                        build_louvain_clusters!(c_arg);
                    } else if cinit == 0 {
                        unsafe {
                            stream
                                .launch_builder(&hyperedge_cluster_mh_kernel)
                                .arg(&(challenge.num_hyperedges as i32))
                                .arg(&c_arg)
                                .arg(&challenge.d_hyperedge_offsets)
                                .arg(&challenge.d_hyperedge_nodes)
                                .arg(&k_hashes)
                                .arg(&d_hash_a)
                                .arg(&d_hash_b)
                                .arg(&mut d_hyperedge_clusters)
                                .launch(cluster_cfg.clone())?;
                        }
                    } else {
                        unsafe {
                            stream
                                .launch_builder(&hyperedge_cluster_kernel)
                                .arg(&(challenge.num_hyperedges as i32))
                                .arg(&c_arg)
                                .arg(&challenge.d_hyperedge_offsets)
                                .arg(&challenge.d_hyperedge_nodes)
                                .arg(&mut d_hyperedge_clusters)
                                .launch(cluster_cfg.clone())?;
                        }
                    }
                    unsafe {
                        stream
                            .launch_builder(&compute_preferences_kernel)
                            .arg(&(challenge.num_nodes as i32))
                            .arg(&(challenge.num_parts as i32))
                            .arg(&c_arg)
                            .arg(&challenge.d_node_hyperedges)
                            .arg(&challenge.d_node_offsets)
                            .arg(&d_hyperedge_clusters)
                            .arg(&challenge.d_hyperedge_offsets)
                            .arg(&init_restart_id)
                            .arg(&init_random_seed)
                            .arg(&mut d_pref_parts)
                            .arg(&mut d_pref_priorities)
                            .launch(cfg.clone())?;
                    }
                    let pref_parts_c = stream.memcpy_dtov(&d_pref_parts)?;
                    let pref_priorities_c = stream.memcpy_dtov(&d_pref_priorities)?;
                    let mut indices_c: Vec<usize> = (0..challenge.num_nodes as usize).collect();
                    indices_c.sort_unstable_by(|&a, &b| {
                        pref_priorities_c[b]
                            .cmp(&pref_priorities_c[a])
                            .then_with(|| a.cmp(&b))
                    });
                    {
                        let np_ = challenge.num_parts as usize;
                        let maxps_ = challenge.max_part_size as i32;
                        let mut part_h = stream.memcpy_dtov(&d_partition)?;
                        let mut nip_h = vec![0i32; np_];
                        for (i, &node) in indices_c.iter().enumerate() {
                            let pref = pref_parts_c[node];
                            if pref >= 0 && (pref as usize) < np_ {
                                let start = if i < np_ { i } else { pref as usize };
                                let mut assigned = false;
                                for att in 0..np_ {
                                    let tp = (start + att) % np_;
                                    if nip_h[tp] < maxps_ {
                                        part_h[node] = tp as i32;
                                        nip_h[tp] += 1;
                                        assigned = true;
                                        break;
                                    }
                                }
                                if !assigned {
                                    let fb = node % np_;
                                    part_h[node] = fb as i32;
                                    nip_h[fb] += 1;
                                }
                            }
                        }
                        stream.memcpy_htod(&part_h, &mut d_partition)?;
                        stream.memcpy_htod(&nip_h, &mut d_nodes_in_part)?;
                    }
                }};
            }

            macro_rules! build_start_with {
                ($ci:expr, $rs:expr, $c:expr) => {{
                    let c_arg: i32 = $c;
                    let cinit_v: i64 = $ci;
                    let rs_v: i32 = $rs;
                    stream.memset_zeros(&mut d_nodes_in_part)?;
                    if cinit_v == 2 {
                        build_louvain_clusters!(c_arg);
                    } else if cinit_v == 0 {
                        unsafe {
                            stream
                                .launch_builder(&hyperedge_cluster_mh_kernel)
                                .arg(&(challenge.num_hyperedges as i32))
                                .arg(&c_arg)
                                .arg(&challenge.d_hyperedge_offsets)
                                .arg(&challenge.d_hyperedge_nodes)
                                .arg(&k_hashes)
                                .arg(&d_hash_a)
                                .arg(&d_hash_b)
                                .arg(&mut d_hyperedge_clusters)
                                .launch(cluster_cfg.clone())?;
                        }
                    } else {
                        unsafe {
                            stream
                                .launch_builder(&hyperedge_cluster_kernel)
                                .arg(&(challenge.num_hyperedges as i32))
                                .arg(&c_arg)
                                .arg(&challenge.d_hyperedge_offsets)
                                .arg(&challenge.d_hyperedge_nodes)
                                .arg(&mut d_hyperedge_clusters)
                                .launch(cluster_cfg.clone())?;
                        }
                    }
                    unsafe {
                        stream
                            .launch_builder(&compute_preferences_kernel)
                            .arg(&(challenge.num_nodes as i32))
                            .arg(&(challenge.num_parts as i32))
                            .arg(&c_arg)
                            .arg(&challenge.d_node_hyperedges)
                            .arg(&challenge.d_node_offsets)
                            .arg(&d_hyperedge_clusters)
                            .arg(&challenge.d_hyperedge_offsets)
                            .arg(&rs_v)
                            .arg(&init_random_seed)
                            .arg(&mut d_pref_parts)
                            .arg(&mut d_pref_priorities)
                            .launch(cfg.clone())?;
                    }
                    let pref_parts_c = stream.memcpy_dtov(&d_pref_parts)?;
                    let pref_priorities_c = stream.memcpy_dtov(&d_pref_priorities)?;
                    let mut indices_c: Vec<usize> = (0..challenge.num_nodes as usize).collect();
                    indices_c.sort_unstable_by(|&a, &b| {
                        pref_priorities_c[b]
                            .cmp(&pref_priorities_c[a])
                            .then_with(|| a.cmp(&b))
                    });
                    {
                        let np_ = challenge.num_parts as usize;
                        let maxps_ = challenge.max_part_size as i32;
                        let mut part_h = stream.memcpy_dtov(&d_partition)?;
                        let mut nip_h = vec![0i32; np_];
                        for (i, &node) in indices_c.iter().enumerate() {
                            let pref = pref_parts_c[node];
                            if pref >= 0 && (pref as usize) < np_ {
                                let start = if i < np_ { i } else { pref as usize };
                                let mut assigned = false;
                                for att in 0..np_ {
                                    let tp = (start + att) % np_;
                                    if nip_h[tp] < maxps_ {
                                        part_h[node] = tp as i32;
                                        nip_h[tp] += 1;
                                        assigned = true;
                                        break;
                                    }
                                }
                                if !assigned {
                                    let fb = node % np_;
                                    part_h[node] = fb as i32;
                                    nip_h[fb] += 1;
                                }
                            }
                        }
                        stream.memcpy_htod(&part_h, &mut d_partition)?;
                        stream.memcpy_htod(&nip_h, &mut d_nodes_in_part)?;
                    }
                }};
            }
    if cscreen > 0 && !probing && !ml_applied {
        if let Some(ref screen_kernel) = exact_loop_kernel {
            let menu = [
                4i32, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64,
            ];
            let mut schedule_end = refinement_rounds as i32;
            let schedule_exp = sched_exp as i32;
            let mut perturb_end = refinement_rounds as i32;
            let mut prob_den_base: u64 = (refinement_rounds as u64).saturating_pow(sched_exp);
            let arg_ml = move_limit.min(i32::MAX as usize) as i32;
            let arg_nh = challenge.num_hyperedges as i32;
            let arg_cw = count_words as i32;
            let screen_end = cscreen;
            let cs_full = hp_i64g("cs_full", 1) != 0;
            let cs_k = hp_i64g("cs_k", 4).clamp(1, 16) as usize;
            let cs_pre = hp_i64g("cs_pre", 400).max(0) as i32;
            let prefix = if cs_pre > 0 {
                cs_pre.min(screen_end)
            } else if screen_end <= 40 {
                screen_end
            } else {
                (screen_end * 2 / 5).clamp(40, screen_end)
            };
            macro_rules! screen_conn {
                () => {{
                    unsafe {
                        stream
                            .launch_builder(&connectivity_reduce_kernel)
                            .arg(&(challenge.num_hyperedges as i32))
                            .arg(&challenge.d_hyperedge_nodes)
                            .arg(&challenge.d_hyperedge_offsets)
                            .arg(&d_partition)
                            .arg(&mut d_total_connectivity)
                            .launch(connectivity_reduce_cfg.clone())?;
                    }
                    let block_sums = stream.memcpy_dtov(&d_total_connectivity)?;
                    let num_blocks = ((challenge.num_hyperedges as u32 + block_size * 2 - 1)
                        / (block_size * 2)) as usize;
                    let conn: i32 = block_sums[..num_blocks].iter().sum();
                    conn
                }};
            }
            macro_rules! race_until {
                ($limit:expr) => {{
                    let limit: i32 = $limit;
                    stream.memset_zeros(&mut d_grid_barrier)?;
                    stream.memset_zeros(&mut d_exact_control)?;
                    stream.memset_zeros(&mut d_exact_tabu)?;
                    stream.memset_zeros(&mut d_mark_nodes)?;
                    stream.memset_zeros(&mut d_part_counts)?;
                    stream.memset_zeros(&mut d_count_epoch)?;
                    stream.memset_zeros(&mut d_count_list)?;
                    stream.memset_zeros(&mut d_exact_bucket_counts)?;
                    stream.memset_zeros(&mut d_parallel_events)?;
                    stream.memset_zeros(&mut d_selected_old_parts)?;
                    stream.memset_zeros(&mut d_max_gain)?;
                    stream.memset_zeros(&mut d_blk_elig)?;
                    stream.memset_zeros(&mut d_tile_valid)?;
                    let mut done = 0i32;
                    let mut stag = 0i32;
                    let mut zstreak = 0i32;
                    let use_exact_bonus: i32 = 1;
                    let fz_use: i32 = 0;
                    let mut screen_fused: u32 = 0;
                    let mut exit_reason = 0i32;
                    while done < limit {
                        let initial_barrier_base = screen_fused.wrapping_mul(exact_grid);
                        let arg_round0 = done;
                        unsafe {
                            stream
                                .launch_builder(screen_kernel)
                                .arg(&(challenge.num_nodes as i32))
                                .arg(&(challenge.num_parts as i32))
                                .arg(&(challenge.max_part_size as i32))
                                .arg(&challenge.d_hyperedge_nodes)
                                .arg(&challenge.d_node_hyperedges)
                                .arg(&mut d_partition)
                                .arg(&mut d_nodes_in_part)
                                .arg(&d_fe_slots)
                                .arg(&n_fe_tasks)
                                .arg(&d_fe_giant)
                                .arg(&n_fe_giant)
                                .arg(&d_mv_slots)
                                .arg(&n_mv_tasks)
                                .arg(&mut d_edge_flags_pair)
                                .arg(&mut d_move_priorities)
                                .arg(&mut d_grid_barrier)
                                .arg(&initial_barrier_base)
                                .arg(&mut d_exact_tabu)
                                .arg(&d_mark_nodes)
                                .arg(&pend_n_a)
                                .arg(&pend_until_a)
                                .arg(&pend_n_b)
                                .arg(&pend_until_b)
                                .arg(&arg_round0)
                                .arg(&run_off)
                                .arg(&exact_batch_rounds)
                                .arg(&prob_den_base)
                                .arg(&mut d_max_gain)
                                .arg(&mut d_blk_elig)
                                .arg(&mut d_tile_valid)
                                .arg(&exact_ntiles)
                                .arg(&mut d_cand)
                                .arg(&limit)
                                .arg(&schedule_end)
                                .arg(&schedule_exp)
                                .arg(&arg_ml)
                                .arg(&(slack_early as i32))
                                .arg(&(slack_mid as i32))
                                .arg(&(slack_late as i32))
                                .arg(&(tabu_tenure as i32))
                                .arg(&(tabu_mark_base as i32))
                                .arg(&(tabu_mark_mult as i32))
                                .arg(&perturb_end)
                                .arg(&run_stop)
                                .arg(&stag)
                                .arg(&zstreak)
                                .arg(&mut d_exact_bucket_keys)
                                .arg(&mut d_exact_bucket_counts)
                                .arg(&mut d_exact_selected)
                                .arg(&mut d_exact_ordered)
                                .arg(&mut d_exact_control)
                                .arg(&d_exact_lcg_table)
                                .arg(&challenge.d_node_offsets)
                                .arg(&challenge.d_hyperedge_offsets)
                                .arg(&arg_nh)
                                .arg(&mut d_part_counts)
                                .arg(&mut d_count_epoch)
                                .arg(&mut d_count_list)
                                .arg(&mut d_selected_old_parts)
                                .arg(&mut d_parallel_data)
                                .arg(&mut d_parallel_events)
                                .arg(&d_count_meta)
                                .arg(&arg_cw)
                                .arg(&use_exact_bonus)
.arg(&d_frozen)
.arg(&fz_use)
                                .launch(exact_cfg.clone())?;
                        }
                        stream.memcpy_dtoh(&d_exact_control, &mut exact_control_host)?;
                        let screen_reason = exact_control_host[0];
                        exit_reason = screen_reason;
                        let completed = exact_control_host[1];
                        if completed < 0
                            || completed > limit - done
                            || exact_control_host[2] < 0
                            || screen_reason < 0
                            || screen_reason > 4
                        {
                            anyhow::bail!("Invalid screen control record");
                        }
                        screen_fused = screen_fused.wrapping_add(exact_control_host[2] as u32);
                        done += completed;
                        stag = exact_control_host[4];
                        zstreak = exact_control_host[5];
                        if completed == 0 || done >= limit {
                            break;
                        }
                        if screen_reason == 2 {
                            refresh_host_mirrors_from_device!();
                            let stopped_round = done.saturating_sub(1);
                            let mini_seed =
                                987654321u64 + stopped_round as u64 * 123456789u64;
                            perturb_on_host(
                                &mut partition_host_refine,
                                &mut nodes_in_part_host,
                                3i32,
                                mini_seed,
                            );
                            stream.memcpy_htod(&partition_host_refine, &mut d_partition)?;
                            stream.memcpy_htod(&nodes_in_part_host, &mut d_nodes_in_part)?;
                            part_upd_host.clear();
                            total_perturbations += 1;
                            stag = 0;
                            zstreak = 0;
                            continue;
                        }
                        if screen_reason != 0 {
                            break;
                        }
                    }
                    (done, exit_reason)
                }};
            }
            if cs_full {
                schedule_end = prefix;
                perturb_end = prefix;
                prob_den_base = (prefix as u64).saturating_pow(sched_exp);
            }
            let cs_var = hp_i64g("cs_var", 4).clamp(1, 8) as i32;
            let var_list: [(i64, i32); 8] = [(1, 0), (1, 1), (0, 0), (2, 0), (1, 2), (0, 1), (2, 1), (1, 3)];
            macro_rules! build_cand {
                ($id:expr) => {{
                    let id_: i32 = $id;
                    if id_ < 1000 {
                        build_cluster_start!(id_);
                    } else {
                        let (ci_, rs_) = var_list[(id_ / 1000) as usize];
                        let c_: i32 = id_ % 1000;
                        build_start_with!(ci_, rs_, c_);
                    }
                }};
            }
            let cs_step = hp_i64g("cs_step", 1).clamp(1, 8) as usize;
            let cs_off = hp_i64g("cs_off", 0).max(0) as usize;
            let cands: Vec<i32> = (0..cs_var).flat_map(|v| menu.iter().enumerate().filter(move |(i, _)| (i + cs_off + v as usize) % cs_step == 0).map(move |(_, &c)| v * 1000 + c)).collect();
            let mut scored: Vec<(i32, i32, i32, bool)> = Vec::with_capacity(cands.len());
            for &c_count in &cands {
                build_cand!(c_count);
                let before = screen_conn!();
                let (race_done, race_reason) = race_until!(prefix);
                let after = screen_conn!();
                let moving = race_done >= prefix && race_reason == 0;
                scored.push((after, (before - after).max(0), c_count, moving));
            }
            let leader = scored.iter().map(|s| s.0).min().unwrap_or(i32::MAX);
            let best_gain = scored
                .iter()
                .filter(|s| s.3)
                .map(|s| s.1)
                .max()
                .unwrap_or_else(|| scored.iter().map(|s| s.1).max().unwrap_or(0));
            let stage2 = (screen_end - prefix).max(0) as i64;
            let optimistic = if prefix > 0 {
                (best_gain as i64).saturating_mul(stage2) / prefix as i64
            } else {
                0
            };
            let mut alive: Vec<(i32, i32)> = scored
                .iter()
                .filter(|s| (s.0 as i64) - (leader as i64) <= optimistic)
                .map(|s| (s.0, s.2))
                .collect();
            if alive.is_empty() {
                if let Some(best) = scored.iter().min_by_key(|s| (s.0, s.2)) {
                    alive.push((best.0, best.2));
                }
            }
            if cs_full {
                alive = scored.iter().map(|s| (s.0, s.2)).collect();
            }
            if dbg_on && cs_full {
                let mut t: Vec<(i32, i32)> = scored.iter().map(|s| (s.0, s.2)).collect();
                t.sort();
                eprintln!("DBG csfull top {:?}", &t[..t.len().min(6)]);
            }
            alive.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
            alive.truncate(if cs_full { cs_k } else { 4 });
            if cs_full {
                schedule_end = screen_end;
                perturb_end = screen_end;
                prob_den_base = (screen_end as u64).saturating_pow(sched_exp);
            }
            let mut best_c = alive.first().map(|s| s.1).unwrap_or(menu[0]);
            let mut screen_ranked: Vec<(i32, i32)> = Vec::new();
            if prefix < screen_end {
                for &(_, c_count) in &alive {
                    build_cand!(c_count);
                    race_until!(screen_end);
                    screen_ranked.push((screen_conn!(), c_count));
                }
                screen_ranked.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
                if let Some(&(_, c_count)) = screen_ranked.first() {
                    best_c = c_count;
                }
            }
            screen_best_c = best_c % 1000;
            build_cand!(best_c);
            stream.memcpy_dtoh(&d_partition, &mut partition_host_refine)?;
            stream.memcpy_dtoh(&d_nodes_in_part, &mut nodes_in_part_host)?;
            part_upd_host.clear();
            host_flags_valid = false;
            stream.memset_zeros(&mut d_grid_barrier)?;
            stream.memset_zeros(&mut d_exact_control)?;
            stream.memset_zeros(&mut d_exact_tabu)?;
            stream.memset_zeros(&mut d_mark_nodes)?;
            stream.memset_zeros(&mut d_part_counts)?;
            stream.memset_zeros(&mut d_count_epoch)?;
            stream.memset_zeros(&mut d_count_list)?;
            stream.memset_zeros(&mut d_exact_bucket_counts)?;
            stream.memset_zeros(&mut d_parallel_events)?;
            stream.memset_zeros(&mut d_selected_old_parts)?;
            stream.memset_zeros(&mut d_max_gain)?;
            stream.memset_zeros(&mut d_blk_elig)?;
            stream.memset_zeros(&mut d_tile_valid)?;
        }
    }

    {
        let mut seeded = stream.memcpy_dtov(&d_partition)?;
        let seeded_sizes = repair_part_bounds(&mut seeded);
        stream.memcpy_htod(&seeded, &mut d_partition)?;
        stream.memcpy_htod(&seeded_sizes, &mut d_nodes_in_part)?;
        partition_host_refine.copy_from_slice(&seeded);
        nodes_in_part_host.copy_from_slice(&seeded_sizes);
        part_upd_host.clear();
        best_loop_conn = eval_connectivity!();
        if dbg_on { eprintln!("DBG seeded cut {} t={}ms rr={}", best_loop_conn, t_solve.elapsed().as_millis(), refinement_rounds); }
        best_loop_partition.clear();
        best_loop_partition.extend_from_slice(&partition_host_refine);
        best_loop_nodes_in_part.clear();
        best_loop_nodes_in_part.extend_from_slice(&nodes_in_part_host);
    }

    let par_k = hp_i64g("par_k", 0).clamp(0, 32) as usize;
    let mut par_only_done = false;
    if par_k > 0 && exact_enabled && !probing {
        if let Some(ref kern) = exact_loop_kernel {
            let t_par = std::time::Instant::now();
            let g = (hp_i64g("par_grid", 8).max(1) as u32).min(exact_grid);
            let limit = hp_i64g("par_rounds", 600).clamp(1, 100000) as i32;
            let sched = hp_i64g("par_sched", 0) as i32;
            let sched_end = if sched > 0 { sched } else { limit };
            let ff_w = (g as usize) * ((exact_block as usize + 31) / 32).max(1);
            let (mut mvs, nmv) = ff_build_slots(&mv_units, ff_w);
            let (mut fes, nfe) = ff_build_slots(&fe_units, ff_w);
            if mvs.is_empty() { mvs.resize(4, 0); }
            if fes.is_empty() { fes.resize(4, 0); }
            let d_mv_r = stream.memcpy_stod(&mvs)?;
            let d_fe_r = stream.memcpy_stod(&fes)?;
            let ntiles_r = ((challenge.num_nodes as u32 + exact_block - 1) / exact_block) as i32;
            let sh = RaceShared {
                challenge,
                kernel: kern,
                lcg: &d_exact_lcg_table,
                count_meta: &d_count_meta,
                mv_slots: &d_mv_r,
                fe_slots: &d_fe_r,
                fe_giant: &d_fe_giant,
                n_mv_tasks: nmv,
                n_fe_tasks: nfe,
                n_fe_giant,
                count_words,
                grid: g,
                block: exact_block,
                ntiles_arg: ntiles_r,
                limit,
                schedule_end: sched_end,
                schedule_exp: sched_exp as i32,
                perturb_end: sched_end,
                prob_den_base: (sched_end as u64).saturating_pow(sched_exp),
                batch_rounds: exact_batch_rounds,
                arg_ml: move_limit.min(i32::MAX as usize) as i32,
                slack: [slack_early as i32, slack_mid as i32, slack_late as i32],
                tabu: [tabu_tenure as i32, tabu_mark_base as i32, tabu_mark_mult as i32],
                sync_every: hp_i64g("par_sync", 0) as i32,
                resample_pct: hp_i64g("par_frac", 50).clamp(0, 100) as usize,
            };
            let start = partition_host_refine.clone();
            let mut starts: Vec<Vec<i32>> = Vec::new();
            let par_div = hp_i64g("par_div", 1) != 0;
            for j in 0..par_k {
                if par_div && j > 0 {
                    let div_list: [(i64, i32); 8] = [(1, 0), (2, 0), (0, 0), (1, 1), (0, 1), (1, 7), (0, 7), (1, 2)];
                    let (ci, rs) = div_list[j % 8];
                    let cc = screen_best_c;
                    build_start_with!(ci, rs, cc);
                    let mut pp = stream.memcpy_dtov(&d_partition)?;
                    let _ = repair_part_bounds(&mut pp);
                    starts.push(pp);
                } else {
                    starts.push(start.clone());
                }
            }
            
            stream.memcpy_htod(&start, &mut d_partition)?;
            {
                let mut sz0 = vec![0i32; challenge.num_parts as usize];
                for &p in start.iter() { sz0[p as usize] += 1; }
                stream.memcpy_htod(&sz0, &mut d_nodes_in_part)?;
            }
            let offs: Vec<u64> = (0..par_k).map(|i| 7919u64 * (i as u64 + 1)).collect();
            let outs = parallel_race(&stream, &sh, &starts, &offs, &perturb_on_host)?;
            let cap = challenge.max_part_size as i32;
            let mut best: Option<(i64, usize)> = None;
            let cur_cut = host_km1(&hedge_offsets_host, &hyperedge_nodes_host, &start);
            let mut cuts: Vec<i64> = Vec::new();
            for (i, o) in outs.iter().enumerate() {
                let mut sz = vec![0i32; challenge.num_parts as usize];
                let mut okp = true;
                for &p in o.iter() { if p < 0 || p as usize >= sz.len() { okp = false; break; } sz[p as usize] += 1; }
                okp = okp && sz.iter().all(|&s| s >= 1 && s <= cap);
                let c = if okp { host_km1(&hedge_offsets_host, &hyperedge_nodes_host, o) } else { i64::MAX };
                cuts.push(c);
                if okp && best.map_or(true, |b| c < b.0) { best = Some((c, i)); }
            }
            if dbg_on { eprintln!("DBG par start {} cuts {:?} t={}ms", cur_cut, cuts, t_par.elapsed().as_millis()); }
            let mut best = best;
            let mut outs = outs;
            if hp_i64g("par_recomb", 1) != 0 && outs.len() > 1 {
                let he_off_r: Vec<u32> = hedge_offsets_host.iter().map(|&x| x as u32).collect();
                let he_nodes_r: Vec<u32> = hyperedge_nodes_host.iter().map(|&x| x as u32).collect();
                let mut order: Vec<usize> = (0..outs.len()).filter(|&i| cuts[i] != i64::MAX).collect();
                order.sort_by_key(|&i| cuts[i]);
                if !order.is_empty() {
                    let mut cur: Vec<u32> = outs[order[0]].iter().map(|&x| x as u32).collect();
                    let fbr = move || -> bool { super::fuel_remaining() > 5_000_000_000 };
                    for (jj, &i) in order.iter().enumerate().skip(1) {
                        let oth: Vec<u32> = outs[i].iter().map(|&x| x as u32).collect();
                        if let Some(ch2) = super::hrefine::recombine(
                            challenge.num_nodes as usize, challenge.num_hyperedges as usize, challenge.num_parts as usize,
                            &he_off_r, &he_nodes_r, challenge.max_part_size, &cur, &oth, 0xC0FFEE + jj as u64, 3, &fbr,
                        ) { cur = ch2; }
                    }
                    let curi: Vec<i32> = cur.iter().map(|&x| x as i32).collect();
                    let cc = host_km1(&hedge_offsets_host, &hyperedge_nodes_host, &curi);
                    if dbg_on { eprintln!("DBG par recomb child {} t={}ms", cc, t_par.elapsed().as_millis()); }
                    if best.map_or(true, |b| cc < b.0) {
                        outs.push(curi);
                        best = Some((cc, outs.len() - 1));
                    }
                }
            }
            if hp_i64g("par_gfz", 0) != 0 {
                if let Some((_, bi)) = best {
                    let nn_ = challenge.num_nodes as usize;
                    let mut fz = vec![1u8; nn_];
                    
                    let kp = challenge.num_parts as usize;
                    let mut aligned: Vec<Vec<i32>> = Vec::new();
                    for (i, o) in outs.iter().enumerate() {
                        if i == bi || cuts.get(i).copied().unwrap_or(i64::MAX) == i64::MAX { continue; }
                        let mut cnt = vec![0u32; kp * kp];
                        for v in 0..nn_ { cnt[(outs[bi][v] as usize) * kp + o[v] as usize] += 1; }
                        let mut pairs: Vec<(u32, usize, usize)> = Vec::with_capacity(kp * kp);
                        for a_ in 0..kp { for b_ in 0..kp { pairs.push((cnt[a_ * kp + b_], a_, b_)); } }
                        pairs.sort_by(|x, y| y.0.cmp(&x.0));
                        let mut map = vec![usize::MAX; kp];
                        let mut used = vec![false; kp];
                        for &(_, a_, b_) in pairs.iter() {
                            if map[b_] == usize::MAX && !used[a_] { map[b_] = a_; used[a_] = true; }
                        }
                        aligned.push(o.iter().map(|&x| map[x as usize] as i32).collect());
                    }
                    let mut nd = 0usize;
                    let mut hist = [0usize; 16];
                    for v in 0..nn_ {
                        let b0 = outs[bi][v];
                        let mut dc = 0usize;
                        for o in aligned.iter() {
                            if o[v] != b0 { dc += 1; }
                        }
                        if dc > hp_i64g("par_thr", 0).max(0) as usize { fz[v] = 0; nd += 1; }
                        hist[dc.min(15)] += 1;
                    }
                    let pad = hp_i64g("par_pad", 0).max(0) as usize;
                    if pad > 0 {
                        
                        let mut fz2 = fz.clone();
                        for e in 0..challenge.num_hyperedges as usize {
                            let s0 = hedge_offsets_host[e] as usize;
                            let s1 = hedge_offsets_host[e + 1] as usize;
                            if hyperedge_nodes_host[s0..s1].iter().any(|&u| fz[u as usize] == 0) {
                                for &u in &hyperedge_nodes_host[s0..s1] { fz2[u as usize] = 0; }
                            }
                        }
                        fz = fz2;
                    }
                    stream.memcpy_htod(&fz, &mut d_frozen)?;
                    fz_end = refinement_rounds;
                    if dbg_on { eprintln!("DBG par gfz free {} of {} (pad {}) t={}ms", fz.iter().filter(|&&x| x == 0).count(), nn_, pad, t_par.elapsed().as_millis()); }
                    let _ = nd;
                    if dbg_on { eprintln!("DBG par gfz hist {:?}", hist); }
                }
            }
            if let Some((c, i)) = best {
                if hp_i64g("par_only", 0) != 0 { par_only_done = true; }
                if c < cur_cut {
                    let o = &outs[i];
                    let mut sz = vec![0i32; challenge.num_parts as usize];
                    for &p in o.iter() { sz[p as usize] += 1; }
                    stream.memcpy_htod(o, &mut d_partition)?;
                    stream.memcpy_htod(&sz, &mut d_nodes_in_part)?;
                    partition_host_refine.copy_from_slice(o);
                    nodes_in_part_host.copy_from_slice(&sz);
                    part_upd_host.clear();
                    host_flags_valid = false;
                    best_loop_conn = eval_connectivity!();
                    best_loop_partition.clear();
                    best_loop_partition.extend_from_slice(&partition_host_refine);
                    best_loop_nodes_in_part.clear();
                    best_loop_nodes_in_part.extend_from_slice(&nodes_in_part_host);
                }
            }
        }
    }

    let par_tail = hp_i64g("par_tail", 0).max(0) as usize;
    let mut clk_acc = [0i64; 3];
    let mut clk_ph = [0i64; 4];
    let mut round_idx = if par_only_done { refinement_rounds.saturating_sub(par_tail) } else { 0usize };
    let rh_n = hp_i64g("fh", 1);
    let rh_pct = hp_i64g("fh_pct", 60).clamp(5, 95) as usize;
    let mut cyc_end: usize = if rh_n > 1 && !probing { (refinement_rounds * rh_pct / 100).max(1) } else { refinement_rounds };
    'rounds: while round_idx < refinement_rounds {
        let round: usize;
        let mut moves_executed: i32;
        let mut rf_device_round = false;
        'body: {
        if exact_active {
            if let Some(ref exact_loop_kernel) = exact_loop_kernel {
                let initial_barrier_base = fused_calls.wrapping_mul(exact_grid);
                let schedule_end = cyc_end as i32;
                let schedule_exp = sched_exp as i32;
                let perturb_end = cyc_end as i32;
                let prob_den_base: u64 = (cyc_end as u64).saturating_pow(sched_exp);
                let arg_round0 = round_idx as i32;
                let arg_ml = move_limit.min(i32::MAX as usize) as i32;
                let arg_nh = challenge.num_hyperedges as i32;
                let arg_cw = count_words as i32;
                let arg_run_end = cyc_end as i32;
                let use_exact_bonus: i32 = 1;
                let fz_use: i32 = if round_idx < fz_end { 1 } else { 0 };
                unsafe {
                    stream
                        .launch_builder(exact_loop_kernel)
                        .arg(&(challenge.num_nodes as i32))
                        .arg(&(challenge.num_parts as i32))
                        .arg(&(challenge.max_part_size as i32))
                        .arg(&challenge.d_hyperedge_nodes)
                        .arg(&challenge.d_node_hyperedges)
                        .arg(&mut d_partition)
                        .arg(&mut d_nodes_in_part)
                        .arg(&d_fe_slots)
                        .arg(&n_fe_tasks)
                        .arg(&d_fe_giant)
                        .arg(&n_fe_giant)
                        .arg(&d_mv_slots)
                        .arg(&n_mv_tasks)
                        .arg(&mut d_edge_flags_pair)
                        .arg(&mut d_move_priorities)
                        .arg(&mut d_grid_barrier)
                        .arg(&initial_barrier_base)
                        .arg(&mut d_exact_tabu)
                        .arg(&d_mark_nodes)
                        .arg(&pend_n_a)
                        .arg(&pend_until_a)
                        .arg(&pend_n_b)
                        .arg(&pend_until_b)
                        .arg(&arg_round0)
                        .arg(&run_off)
                        .arg(&exact_batch_rounds)
                        .arg(&prob_den_base)
                        .arg(&mut d_max_gain)
                        .arg(&mut d_blk_elig)
                        .arg(&mut d_tile_valid)
                        .arg(&exact_ntiles)
                        .arg(&mut d_cand)
                        .arg(&arg_run_end)
                        .arg(&schedule_end)
                        .arg(&schedule_exp)
                        .arg(&arg_ml)
                        .arg(&(slack_early as i32))
                        .arg(&(slack_mid as i32))
                        .arg(&(slack_late as i32))
                        .arg(&(tabu_tenure as i32))
                        .arg(&(tabu_mark_base as i32))
                        .arg(&(tabu_mark_mult as i32))
                        .arg(&perturb_end)
                        .arg(&run_stop)
                        .arg(&(stagnant_rounds as i32))
                        .arg(&(zero_streak as i32))
                        .arg(&mut d_exact_bucket_keys)
                        .arg(&mut d_exact_bucket_counts)
                        .arg(&mut d_exact_selected)
                        .arg(&mut d_exact_ordered)
                        .arg(&mut d_exact_control)
                        .arg(&d_exact_lcg_table)
                        .arg(&challenge.d_node_offsets)
                        .arg(&challenge.d_hyperedge_offsets)
                        .arg(&arg_nh)
                        .arg(&mut d_part_counts)
                        .arg(&mut d_count_epoch)
                        .arg(&mut d_count_list)
                        .arg(&mut d_selected_old_parts)
                        .arg(&mut d_parallel_data)
                        .arg(&mut d_parallel_events)
                        .arg(&d_count_meta)
                        .arg(&arg_cw)
                        .arg(&use_exact_bonus)
.arg(&d_frozen)
.arg(&fz_use)
                        .launch(exact_cfg.clone())?;
                }
                stream.memcpy_dtoh(&d_exact_control, &mut exact_control_host)?;
                clk_acc[0] += exact_control_host[9] as i64; clk_acc[1] += exact_control_host[10] as i64; clk_acc[2] += exact_control_host[1] as i64; for k in 0..4 { clk_ph[k] += exact_control_host[16 + k] as i64; }
                let reason = exact_control_host[0];
                let completed = exact_control_host[1] as usize;
                if completed > refinement_rounds - round_idx
                    || exact_control_host[2] < 0
                    || reason < 0
                    || reason > 4
                {
                    anyhow::bail!("Invalid exact-round control record");
                }
                fused_calls = fused_calls.wrapping_add(exact_control_host[2] as u32);
                total_moves_executed += exact_control_host[3] as usize;
                stagnant_rounds = exact_control_host[4] as usize;
                zero_streak = exact_control_host[5] as usize;
                round_idx += completed;
                exact_used = true;
                match reason {
                    0 => {
                        if completed == 0 {
                            anyhow::bail!("Exact round batch made no progress");
                        }
                        if cyc_end < refinement_rounds && round_idx >= cyc_end {
                            refresh_host_mirrors_from_device!();
                            note_loop_best!();
                            if dbg_on { eprintln!("DBG reheat at {} cut {} best {}", round_idx, best_loop_conn, best_loop_conn); }
                            restore_loop_best!();
                            cyc_end = refinement_rounds;
                            stagnant_rounds = 0;
                            zero_streak = 0;
                            continue 'rounds;
                        }
                        let mut ckpt_stalled = false;
                        if round_idx >= loop_ckpt_next && round_idx < refinement_rounds {
                            loop_ckpt_next += 2000;
                            refresh_host_mirrors_from_device!();
                            let conn_before_ckpt = best_loop_conn;
                            note_loop_best!();
                            ckpt_stalled = !probing && best_loop_conn >= conn_before_ckpt;
                            if dbg_on && round_idx % 10000 < 2000 { eprintln!("DBG trace r={} best={} moves={}", round_idx, best_loop_conn, total_moves_executed); }
                        }
                        let stride_due = !probing
                            && round_idx >= hg_next_swap
                            && round_idx < refinement_rounds;
                        if stride_due {
                            while hg_next_swap <= round_idx {
                                hg_next_swap += 5000;
                            }
                        }
                        if stagnant_rounds >= 3 || stride_due || ckpt_stalled {
                            let nswap = mid_swap!();
                            if nswap > 0 {
                                stagnant_rounds = 0;
                            } else if ckpt_stalled {
                                refresh_host_mirrors_from_device!();
                                note_loop_best!();
                                let stopped_round = round_idx.saturating_sub(1);
                                let mini_seed = 987654321u64 + stopped_round as u64 * 123456789u64;
                                perturb_on_host(
                                    &mut partition_host_refine,
                                    &mut nodes_in_part_host,
                                    3i32,
                                    mini_seed,
                                );
                                stream.memcpy_htod(&partition_host_refine, &mut d_partition)?;
                                stream.memcpy_htod(&nodes_in_part_host, &mut d_nodes_in_part)?;
                                part_upd_host.clear();
                                host_flags_valid = false;
                                total_perturbations += 1;
                                stagnant_rounds = 0;
                            }
                        }
                        continue 'rounds;
                    }
                    1 | 3 => {
                        break 'rounds;
                    }
                    2 => {
                        if !probing {
                            while hg_next_swap <= round_idx {
                                hg_next_swap += 5000;
                            }
                        }
                        let nswap = mid_swap!();
                        if nswap > 0 {
                            stagnant_rounds = 0;
                            continue 'rounds;
                        }
                        refresh_host_mirrors_from_device!();
                        note_loop_best!();
                        let stopped_round = round_idx.saturating_sub(1);
                        let mini_seed = 987654321u64 + stopped_round as u64 * 123456789u64;
                        perturb_on_host(
                            &mut partition_host_refine,
                            &mut nodes_in_part_host,
                            3i32,
                            mini_seed,
                        );
                        stream.memcpy_htod(&partition_host_refine, &mut d_partition)?;
                        stream.memcpy_htod(&nodes_in_part_host, &mut d_nodes_in_part)?;
                        part_upd_host.clear();
                        host_flags_valid = false;
                        total_perturbations += 1;
                        stagnant_rounds = 0;
                        continue 'rounds;
                    }
                    _ => {
                        refresh_host_mirrors_from_device!();
                        stream.memcpy_dtoh(&d_exact_tabu, &mut exact_tabu_host)?;
                        for (dst, src) in tabu_mirror.iter_mut().zip(exact_tabu_host.iter()) {
                            *dst = *src as u32;
                        }
                        stream.memcpy_htod(&tabu_mirror, &mut d_tabu_until)?;
                        tabu_dirty = true;
                        exact_active = false;
                    }
                }
            } else {
                exact_active = false;
            }
        }
        if use_multi {
            let (cycle_idx, cycle_start, cycle_end) = cycle_bounds(round_idx);
            let batch = std::cmp::min(rmulti, cycle_end - round_idx).max(1);
                let n_tabu_upd = (tabu_upd_host.len() / 2) as i32;
            if n_tabu_upd > 0 {
                let n = tabu_upd_host.len();
                stream.memcpy_htod(&tabu_upd_host[..n], &mut d_tabu_upd.slice_mut(0..n))?;
            }
            let n_part_upd = (part_upd_host.len() / 2) as i32;
            if n_part_upd > 0 {
                let n = part_upd_host.len();
                stream.memcpy_htod(&part_upd_host[..n], &mut d_part_upd.slice_mut(0..n))?;
            }
            let (num_mul, den_mul): (u64, u64) = if reheat_cycles > 1 {
                (if cycle_idx > 0 { reheat_temp } else { 100 }, 100)
            } else {
                (1, 1)
            };
            let cyc_len = (cycle_end - cycle_start) as u64;
            let rr = cyc_len.pow(sched_exp).saturating_mul(den_mul);
            let mut prob_den = [0u64; 4];
            for p in 0..4 {
                prob_den[p] = rr.saturating_mul(1 + p as u64 * pen_mul);
            }
            let arg_nh: i32 = challenge.num_hyperedges as i32;
            let arg_nn: i32 = challenge.num_nodes as i32;
            let arg_np: i32 = challenge.num_parts as i32;
            let arg_mps: i32 = challenge.max_part_size as i32;
            let arg_round0: i32 = round_idx as i32;
            let arg_batch: i32 = batch as i32;
            let arg_ml: i32 = move_limit.min(i32::MAX as usize) as i32;
            let arg_ten: i32 = tabu_tenure as i32;
            let arg_mark_base: i32 = tabu_mark_base as i32;
            let arg_mark_mult: i32 = tabu_mark_mult as i32;
            let arg_tabu_exec: i32 = if tabu_exec { 1 } else { 0 };
            let arg_se: i32 = slack_early as i32;
            let arg_sm: i32 = slack_mid as i32;
            let arg_sl: i32 = slack_late as i32;
            let arg_extw: i32 = extra_window as i32;
            let arg_cend: i32 = cycle_end as i32;
            let arg_sexp: i32 = sched_exp as i32;
            let soft: i32 = if rf_soft { 1 } else { 0 };
            let epoch_arg: u32 = rf_epoch;
            if rf_incr_flags != 0 {
                stream.memset_zeros(&mut d_part_counts)?;
            }
            {
                let mut b = stream.launch_builder(&rounds_fused_kernel);
                b.arg(&arg_nh)
                    .arg(&arg_nn)
                    .arg(&arg_np)
                    .arg(&arg_mps)
                    .arg(&challenge.d_hyperedge_nodes)
                    .arg(&challenge.d_hyperedge_offsets)
                    .arg(&challenge.d_node_hyperedges)
                    .arg(&challenge.d_node_offsets)
                    .arg(&mut d_partition)
                    .arg(&mut d_nodes_in_part)
                    .arg(&mut d_edge_flags_pair)
                    .arg(&mut d_move_priorities)
                    .arg(&moves_lanes)
                    .arg(&tiebreak)
                    .arg(&gfloor)
                    .arg(&arg_round0)
                    .arg(&arg_batch)
                    .arg(&arg_ml)
                    .arg(&arg_ten)
                    .arg(&arg_mark_base)
                    .arg(&arg_mark_mult)
                    .arg(&arg_tabu_exec)
                    .arg(&arg_se)
                    .arg(&arg_sm)
                    .arg(&arg_sl)
                    .arg(&arg_extw)
                    .arg(&arg_cend)
                    .arg(&arg_sexp)
                    .arg(&num_mul)
                    .arg(&mut d_tabu_until)
                    .arg(&mut d_filt_stats)
                    .arg(&mut d_filt_off)
                    .arg(&mut d_filt_hdr)
                    .arg(&prob_den[0])
                    .arg(&prob_den[1])
                    .arg(&prob_den[2])
                    .arg(&prob_den[3])
                    .arg(&mut d_cand_out)
                    .arg(&soft)
                    .arg(&epoch_arg)
                    .arg(&n_tabu_upd)
                    .arg(&d_tabu_upd)
                    .arg(&n_part_upd)
                    .arg(&d_part_upd)
                    .arg(&mut d_acc)
                    .arg(&mut d_acc_off)
                    .arg(&mut d_cand_tmp)
                    .arg(&mut d_rs_counts)
                    .arg(&mut d_tcnt)
                    .arg(&mut d_koff)
                    .arg(&mut d_rf_he_dirty)
                    .arg(&rf_incr_flags)
                    .arg(&d_count_meta)
                    .arg(&mut d_part_counts);
                unsafe {
                    if rf_soft {
                        b.launch(round_cfg.clone())?;
                    } else {
                        b.launch_cooperative(round_cfg.clone())?;
                    }
                }
            }
            stream.memcpy_dtoh(&d_filt_hdr, &mut filt_hdr_host)?;
            rf_launch_idx += 1;
            let attempted = (filt_hdr_host[31].max(0) as usize).min(batch);
            let status = filt_hdr_host[25];
            let aborted = filt_hdr_host[28] != 0;
            if rf_soft {
                rf_epoch = rf_epoch.wrapping_add(attempted as u32);
                if aborted {
                    rf_soft = false;
                }
            }
            tabu_upd_host.clear();
            part_upd_host.clear();
            round_idx += attempted;
            total_moves_executed += filt_hdr_host[32].max(0) as usize;
            if aborted {
                continue 'rounds;
            }
            if attempted == 0 {
                break 'rounds;
            }
            if status == 0 {
                round = round_idx - 1;
                moves_executed = 1;
                break 'body;
            }
            if status == 1 {
                break 'rounds;
            }
            if attempted > 1 {
                stagnant_rounds = 0;
            }
            round = round_idx - 1;
            rf_device_round = true;
            refresh_host_mirrors_from_device!();
            host_flags_valid = false;
        } else {
            round = round_idx;
            round_idx += 1;
        }
        if use_round_fused {
        } else if use_host_flags {
            if !host_flags_valid {
                rebuild_host_flags!();
            }
            stream.memcpy_htod(&flags_all_host, &mut d_edge_flags_all)?;
            stream.memcpy_htod(&flags_double_host, &mut d_edge_flags_double)?;
        } else {
            unsafe {
                stream
                    .launch_builder(&precompute_edge_flags_kernel)
                    .arg(&(challenge.num_hyperedges as i32))
                    .arg(&(challenge.num_nodes as i32))
                    .arg(&challenge.d_hyperedge_nodes)
                    .arg(&challenge.d_hyperedge_offsets)
                    .arg(&d_partition)
                    .arg(&mut d_edge_flags_all)
                    .arg(&mut d_edge_flags_double)
                    .launch(hedge_cfg.clone())?;
            }
        }
        if !use_round_fused {
            launch_compute_moves!(gfloor);
        }

        let (cycle_idx, cycle_start, cycle_end) = if reheat_cycles > 1 {
            let c = std::cmp::min(round / cycle_len, reheat_cycles - 1);
            let s = c * cycle_len;
            let e = if c + 1 == reheat_cycles { refinement_rounds } else { s + cycle_len };
            (c, s, e)
        } else {
            (0usize, 0usize, refinement_rounds)
        };
        let (num_mul, den_mul): (u64, u64) = if reheat_cycles > 1 {
            (if cycle_idx > 0 { reheat_temp } else { 100 }, 100)
        } else {
            (1, 1)
        };
        let rounds_left = cycle_end.saturating_sub(round) as u64;
        let prob_num = rounds_left.pow(sched_exp).saturating_mul(num_mul);
        let cyc_len = (cycle_end - cycle_start) as u64;
        let rr = cyc_len.pow(sched_exp).saturating_mul(den_mul);
        let mut prob_den = [0u64; 4];
        let mut prob_inv = [0u64; 4];
        for p in 0..4 {
            prob_den[p] = rr.saturating_mul(1 + p as u64 * pen_mul);
            prob_inv[p] = if prob_den[p] > 0 { u64::MAX / prob_den[p] } else { 0 };
        }
        let prob_accept = |r: u64, p: usize| -> bool {
            let den = prob_den[p];
            if den == 0 {
                return false;
            }
            let q = ((r as u128 * prob_inv[p] as u128) >> 64) as u64;
            let mut rem = r.wrapping_sub(q.wrapping_mul(den));
            while rem >= den {
                rem -= den;
            }
            rem < prob_num
        };

        let mut num_valid_keys = 0usize;
        let mut max_gain = i32::MIN;
        if use_gfilter {
            if tabu_dirty && !use_round_fused {
                stream.memcpy_htod(&tabu_mirror, &mut d_tabu_until)?;
                tabu_dirty = false;
            }
            let seed = 123456789u64.wrapping_add(round as u64);
            if rf_device_round {
            } else if use_round_fused {
                let n_tabu_upd = (tabu_upd_host.len() / 2) as i32;
                if n_tabu_upd > 0 {
                    let n = tabu_upd_host.len();
                    stream.memcpy_htod(&tabu_upd_host[..n], &mut d_tabu_upd.slice_mut(0..n))?;
                }
                let n_part_upd = (part_upd_host.len() / 2) as i32;
                if n_part_upd > 0 {
                    let n = part_upd_host.len();
                    stream.memcpy_htod(&part_upd_host[..n], &mut d_part_upd.slice_mut(0..n))?;
                }
                let arg_nh: i32 = challenge.num_hyperedges as i32;
                let arg_nn: i32 = challenge.num_nodes as i32;
                let arg_np: i32 = challenge.num_parts as i32;
                let arg_mps: i32 = challenge.max_part_size as i32;
                let arg_round: u32 = round as u32;
                let arg_slack: i32 = if round < 64 {
                    slack_early
                } else if round < 256 {
                    slack_mid
                } else {
                    slack_late
                } as i32;
                let arg_alim: i32 = if round < 50 {
                    move_limit / 2
                } else if round < 200 {
                    (move_limit * 3) / 4
                } else {
                    move_limit / 4
                } as i32;
                let arg_extw: i32 = extra_window as i32;
                let mut attempt = 0;
                loop {
                    let soft: i32 = if rf_soft { 1 } else { 0 };
                    let launch_idx_arg: u32 = rf_launch_idx;
                    {
                    let mut b = stream.launch_builder(&round_fused_kernel);
                    b.arg(&arg_nh)
                        .arg(&arg_nn)
                        .arg(&arg_np)
                        .arg(&arg_mps)
                        .arg(&challenge.d_hyperedge_nodes)
                        .arg(&challenge.d_hyperedge_offsets)
                        .arg(&challenge.d_node_hyperedges)
                        .arg(&challenge.d_node_offsets)
                        .arg(&mut d_partition)
                        .arg(&d_nodes_in_part)
                        .arg(&mut d_edge_flags_pair)
                        .arg(&mut d_move_priorities)
                        .arg(&moves_lanes)
                        .arg(&tiebreak)
                        .arg(&gfloor)
                        .arg(&arg_round)
                        .arg(&mut d_tabu_until)
                        .arg(&mut d_filt_stats)
                        .arg(&mut d_filt_off)
                        .arg(&mut d_filt_hdr)
                        .arg(&seed)
                        .arg(&prob_num)
                        .arg(&prob_den[0])
                        .arg(&prob_den[1])
                        .arg(&prob_den[2])
                        .arg(&prob_den[3])
                        .arg(&mut d_cand_out)
                        .arg(&soft)
                        .arg(&launch_idx_arg)
                        .arg(&n_tabu_upd)
                        .arg(&d_tabu_upd)
                        .arg(&n_part_upd)
                        .arg(&d_part_upd)
                        .arg(&mut d_acc)
                        .arg(&mut d_acc_off)
                        .arg(&mut d_cand_tmp)
                        .arg(&mut d_rs_counts)
                        .arg(&gsort_arg)
                        .arg(&mut d_tcnt)
                        .arg(&mut d_koff)
                        .arg(&arg_slack)
                        .arg(&arg_alim)
                        .arg(&arg_extw);
                    unsafe {
                        if rf_soft {
                            b.launch(round_cfg.clone())?;
                        } else {
                            b.launch_cooperative(round_cfg.clone())?;
                        }
                    }
                    }
                    stream.memcpy_dtoh(&d_filt_hdr, &mut filt_hdr_host)?;
                    if rf_soft {
                        rf_launch_idx += 1;
                        if filt_hdr_host[28] != 0 {
                            rf_soft = false;
                            attempt += 1;
                            if attempt < 3 {
                                continue;
                            }
                        }
                    }
            break;
        }
                tabu_upd_host.clear();
                part_upd_host.clear();
            } else {
                unsafe {
                    stream
                        .launch_builder(&filter_fused_kernel)
                        .arg(&(challenge.num_nodes as i32))
                        .arg(&(round as u32))
                        .arg(&d_move_priorities)
                        .arg(&d_tabu_until)
                        .arg(&mut d_filt_stats)
                        .arg(&mut d_filt_off)
                        .arg(&mut d_filt_hdr)
                        .arg(&seed)
                        .arg(&prob_num)
                        .arg(&prob_den[0])
                        .arg(&prob_den[1])
                        .arg(&prob_den[2])
                        .arg(&prob_den[3])
                        .arg(&mut d_cand_out)
                        .launch_cooperative(fused_cfg.clone())?;
                }
                stream.memcpy_dtoh(&d_filt_hdr, &mut filt_hdr_host)?;
            }
            num_valid_keys = filt_hdr_host[0].max(0) as usize;
            max_gain = filt_hdr_host[2];
        } else {
            stream.memcpy_dtoh(&d_move_priorities, &mut move_keys_host)?;
            for &k in move_keys_host.iter() {
                if k as u32 != 0x80000000 {
                    num_valid_keys += 1;
                    let g = k >> 16;
                    if g > max_gain {
                        max_gain = g;
                    }
                }
            }
        }
        if num_valid_keys == 0 {
            break 'rounds;
        }
        let aspiration_threshold = (max_gain * 3) / 4;

        let mut rng_state = 123456789u64.wrapping_add(round as u64);

        let adaptive_limit = if round < 50 {
            move_limit / 2
        } else if round < 200 {
            (move_limit * 3) / 4
        } else {
            move_limit / 4
        };

        let slack = if round < 64 {
            slack_early
        } else if round < 256 {
            slack_mid
        } else {
            slack_late
        };

        for p in 0..num_parts_usize {
            let free = (challenge.max_part_size as i32 - nodes_in_part_host[p]).max(0) as usize;
            tgt_quota[p] = std::cmp::max(1, free.saturating_add(slack));
        }

        sorted_move_nodes.clear();
        sorted_move_parts.clear();
        main_valid_moves.clear();
        let mut k_base = 0usize;
        let mut k_cand = 0usize;
        let mut window_sorted = false;

        let fast_path = !use_gfilter && num_valid_keys <= adaptive_limit;
        if fast_path {
            for b in tgt_buckets.iter_mut() {
                b.clear();
            }
            let mut filtered = 0usize;
            for (node, &key) in move_keys_host.iter().enumerate() {
                if key as u32 != 0x80000000 {
                    let gain = key >> 16;
                    let is_tabu = node_tabu_until[node] > round && gain < aspiration_threshold;
                    if !is_tabu {
                        let mut accept_key: Option<i32> = None;
                        if gain > 0 {
                            accept_key = Some(key);
                        } else if gain >= -3 {
                            let penalty = if gain < 0 { (-gain) as usize } else { 0 };
                            rng_state = rng_state.wrapping_mul(6364136223846793005u64).wrapping_add(1442695040888963407u64);
                            if prob_accept(rng_state, penalty) {
                                accept_key = Some((0 << 16) | (key & 0xFFFF));
                            }
                        }
                        if let Some(k) = accept_key {
                            filtered += 1;
                            let tgt = (k & 63) as usize;
                            if tgt < num_parts_usize {
                                tgt_buckets[tgt].push(((!(k as u32) as u64) << 32) | node as u64);
                            }
                        }
                    }
                }
            }
            if filtered == 0 {
                break 'rounds;
            }
            k_base = filtered;
            k_cand = filtered;
            for t in 0..num_parts_usize {
                let q = tgt_quota[t];
                let b = &mut tgt_buckets[t];
                if b.len() > q {
                    b.select_nth_unstable(q - 1);
                    b.truncate(q);
                }
                main_valid_moves.extend_from_slice(b);
            }
            main_valid_moves.sort_unstable();
            for &v in main_valid_moves.iter() {
                sorted_move_nodes.push(mv_node(v) as i32);
                sorted_move_parts.push((mv_key(v) & 63) as i32);
            }
        }

        macro_rules! fetch_sorted_window {
            ($n:expr) => {{
                let n_: usize = $n;
                main_valid_moves.resize(n_, 0u64);
                if n_ > 0 {
                    if filt_hdr_host[29] == 1 {
                        stream.memcpy_dtoh(&d_cand_tmp.slice(0..n_), &mut main_valid_moves[..n_])?;
                    } else {
                        stream.memcpy_dtoh(&d_cand_out.slice(0..n_), &mut main_valid_moves[..n_])?;
                    }
                }
                window_sorted = true;
            }};
        }
        if use_gsort {
            let cnt = (filt_hdr_host[3].max(0) as usize).min(challenge.num_nodes as usize);
            if cnt == 0 {
                break 'rounds;
            }
            k_base = std::cmp::min(cnt, adaptive_limit);
            k_cand = std::cmp::min(cnt, k_base.saturating_add(extra_window));
            window_sorted = true;
            let kept = (filt_hdr_host[30].max(0) as usize).min(cnt);
            let take = std::cmp::min(kept, k_base);
            if take > 0 {
                kept_host.resize(take, 0u64);
                if filt_hdr_host[29] == 1 {
                    stream.memcpy_dtoh(&d_cand_out.slice(0..take), &mut kept_host[..take])?;
                } else {
                    stream.memcpy_dtoh(&d_cand_tmp.slice(0..take), &mut kept_host[..take])?;
                }
                for &v in kept_host.iter() {
                    sorted_move_nodes.push(mv_node(v) as i32);
                    sorted_move_parts.push((mv_key(v) & 63) as i32);
                }
            }
        if sorted_move_nodes.is_empty() {
                fetch_sorted_window!(k_cand);
            let take = std::cmp::min(k_base, k_cand);
                sorted_move_nodes.extend(main_valid_moves[..take].iter().map(|&v| mv_node(v) as i32));
                sorted_move_parts.extend(main_valid_moves[..take].iter().map(|&v| (mv_key(v) & 63) as i32));
            }
        }

        if sorted_move_nodes.is_empty() && !use_gsort {
            main_valid_moves.clear();
            if use_gfilter {
                let cnt = (filt_hdr_host[3].max(0) as usize).min(challenge.num_nodes as usize);
                if cnt > 0 {
                    main_valid_moves.resize(cnt, 0u64);
                    stream.memcpy_dtoh(&d_cand_out.slice(0..cnt), &mut main_valid_moves[..cnt])?;
                }
            } else {
                rng_state = 123456789u64.wrapping_add(round as u64);
                for (node, &key) in move_keys_host.iter().enumerate() {
                    if key as u32 != 0x80000000 {
                        let gain = key >> 16;
                        let is_tabu = node_tabu_until[node] > round && gain < aspiration_threshold;
                        if !is_tabu {
                            if gain > 0 {
                                main_valid_moves.push(((!(key as u32) as u64) << 32) | node as u64);
                            } else if gain >= -3 {
                                let penalty = if gain < 0 { (-gain) as usize } else { 0 };
                                rng_state = rng_state.wrapping_mul(6364136223846793005u64).wrapping_add(1442695040888963407u64);
                                if prob_accept(rng_state, penalty) {
                                    let new_key = (0 << 16) | (key & 0xFFFF);
                                    main_valid_moves.push(((!(new_key as u32) as u64) << 32) | node as u64);
                                }
                            }
                        }
                    }
                }
            }

            if main_valid_moves.is_empty() {
                break 'rounds;
            }

            k_base = main_valid_moves.len();
            if k_base > adaptive_limit {
                k_base = adaptive_limit;
            }

            k_cand = std::cmp::min(main_valid_moves.len(), k_base.saturating_add(extra_window));

            if k_cand < main_valid_moves.len() {
                main_valid_moves.select_nth_unstable(k_cand - 1);
            }

            for b in tgt_buckets.iter_mut() {
                b.clear();
            }
            for &v in main_valid_moves[..k_cand].iter() {
                let tgt = (mv_key(v) & 63) as usize;
                if tgt < num_parts_usize {
                    tgt_buckets[tgt].push(v);
                }
            }
            gen_accepted.clear();
            for t in 0..num_parts_usize {
                let q = tgt_quota[t];
                let b = &mut tgt_buckets[t];
                if b.len() > q {
                    b.select_nth_unstable(q - 1);
                    b.truncate(q);
                }
                gen_accepted.extend_from_slice(b);
            }
            gen_accepted.sort_unstable();
            gen_accepted.truncate(k_base);
            for &v in gen_accepted.iter() {
                sorted_move_nodes.push(mv_node(v) as i32);
                sorted_move_parts.push((mv_key(v) & 63) as i32);
            }

            if sorted_move_nodes.is_empty() {
                main_valid_moves[..k_cand].sort_unstable();
                window_sorted = true;
                let take = std::cmp::min(k_base, k_cand);
                sorted_move_nodes.extend(main_valid_moves[..take].iter().map(|&v| mv_node(v) as i32));
                sorted_move_parts.extend(main_valid_moves[..take].iter().map(|&v| (mv_key(v) & 63) as i32));
            }
        }


        moves_executed = exec_moves_mirror!(sorted_move_nodes, sorted_move_parts);

        if moves_executed == 0 && k_cand > k_base {
            let fail_mark_len = std::cmp::min(sorted_move_nodes.len(), tabu_fail_mark_len);
            for &node in sorted_move_nodes.iter().take(fail_mark_len) {
                node_tabu_until[node as usize] = round + tabu_fail_tenure;
                tabu_mirror[node as usize] = (round + tabu_fail_tenure) as u32;
                tabu_upd_host.push(node as u32);
                tabu_upd_host.push((round + tabu_fail_tenure) as u32);
            }
            tabu_dirty = true;

            sorted_move_nodes.clear();
            sorted_move_parts.clear();
            if use_gsort && main_valid_moves.len() < k_cand {
                fetch_sorted_window!(k_cand);
            }
            if !window_sorted {
                main_valid_moves[..k_cand].sort_unstable();
            }
            let tail = &main_valid_moves[k_base..k_cand];
            let take = std::cmp::min(tail.len(), k_base);
            sorted_move_nodes.extend(tail.iter().take(take).map(|&v| mv_node(v) as i32));
            sorted_move_parts.extend(tail.iter().take(take).map(|&v| (mv_key(v) & 63) as i32));

            if !sorted_move_nodes.is_empty() {
                moves_executed = exec_moves_mirror!(sorted_move_nodes, sorted_move_parts);
            }
        }

        total_moves_executed += moves_executed as usize;

        if moves_executed > 0 {
            let until = round + tabu_tenure;
            if tabu_exec {
                for &node in exec_nodes.iter() {
                    node_tabu_until[node as usize] = until;
                    tabu_mirror[node as usize] = until as u32;
                    tabu_upd_host.push(node as u32);
                    tabu_upd_host.push(until as u32);
                }
            } else {
            let mark_len = std::cmp::min(
                sorted_move_nodes.len(),
                std::cmp::max(
                    tabu_mark_base,
                    (moves_executed as usize).saturating_mul(tabu_mark_mult),
                ),
            );
            for &node in sorted_move_nodes.iter().take(mark_len) {
                node_tabu_until[node as usize] = until;
                    tabu_mirror[node as usize] = until as u32;
                    tabu_upd_host.push(node as u32);
                    tabu_upd_host.push(until as u32);
                }
            }
            tabu_dirty = true;
        }
        }

        let (_, _, cycle_end_t) = cycle_bounds(round);
        if reheat_cycles > 1 && round + 1 == cycle_end_t {
            if use_multi {
                refresh_host_mirrors_from_device!();
                host_flags_valid = false;
            }
            let conn = eval_connectivity!();
            if conn < best_loop_conn {
                best_loop_conn = conn;
                best_loop_partition.clear();
                best_loop_partition.extend_from_slice(&partition_host_refine);
                best_loop_nodes_in_part.clear();
                best_loop_nodes_in_part.extend_from_slice(&nodes_in_part_host);
            } else if !best_loop_partition.is_empty() {
                restore_loop_best!();
            }
        }

        if moves_executed == 0 {
            stagnant_rounds += 1;
            if stagnant_rounds >= 3 && round < refinement_rounds.saturating_sub(50) {
                note_loop_best!();
                let mini_seed = 987654321u64 + (round as u64) * 123456789u64;
                perturb_on_host(
                    &mut partition_host_refine,
                    &mut nodes_in_part_host,
                    3i32,
                    mini_seed,
                );
                stream.memcpy_htod(&partition_host_refine, &mut d_partition)?;
                stream.memcpy_htod(&nodes_in_part_host, &mut d_nodes_in_part)?;
                part_upd_host.clear();
                host_flags_valid = false;
                total_perturbations += 1;
                stagnant_rounds = 0;
            } else if stagnant_rounds > max_stagnant_rounds {
                break;
            }
        } else {
            stagnant_rounds = 0;
        }
    }
    flush_part_upd!();
    refresh_host_mirrors_from_device!();
    tabu_upd_host.clear();
    {
        let cap = challenge.max_part_size as i32;
        let mut sizes = vec![0i32; num_parts_usize];
        let mut feasible = partition_host_refine
            .iter()
            .all(|&part| part >= 0 && (part as usize) < num_parts_usize);
        if feasible {
            for &part in partition_host_refine.iter() {
                sizes[part as usize] += 1;
            }
            feasible = sizes.iter().all(|&size| size >= 1 && size <= cap);
        }
        if !feasible {
            sizes = repair_part_bounds(&mut partition_host_refine);
            stream.memcpy_htod(&partition_host_refine, &mut d_partition)?;
            stream.memcpy_htod(&sizes, &mut d_nodes_in_part)?;
            nodes_in_part_host.copy_from_slice(&sizes);
            part_upd_host.clear();
        } else {
            nodes_in_part_host.copy_from_slice(&sizes);
            stream.memcpy_htod(&nodes_in_part_host, &mut d_nodes_in_part)?;
        }
        let conn = eval_connectivity!();
        if !best_loop_partition.is_empty() && conn > best_loop_conn {
            restore_loop_best!();
        }
    }
    if dbg_on { eprintln!("DBG clk tot {} ser {} rounds {} phases A(flags+bar) {} B(prefilter+elig) {} C(sort/select) {} E(after serial) {} (x4096 cycles)", clk_acc[0], clk_acc[1], clk_acc[2], clk_ph[0], clk_ph[1], clk_ph[2], clk_ph[3]); }
    if dbg_on { eprintln!("DBG end-of-search cut {} t={}ms", eval_connectivity!(), t_solve.elapsed().as_millis()); }
    if probing {
        let conn = eval_connectivity!() as i64;
        probe_results.push((cand_idx, conn));
        { let pp = stream.memcpy_dtov(&d_partition)?; probe_pop.push((conn, pp.iter().map(|&x| x as u32).collect())); }
        if dbg_on { eprintln!("DBG probe {} cut {}", cand_idx, conn); }
        continue;
    }
    if ninit > 1 && nfull > 1 {
        let conn = eval_connectivity!() as i64;
        let part = stream.memcpy_dtov(&d_partition)?;
        full_results.push((cand_idx, conn));
        full_pop.push((conn, part.clone()));
        if best_full.as_ref().map(|b| conn < b.0).unwrap_or(true) {
            let nip = stream.memcpy_dtov(&d_nodes_in_part)?;
            best_full = Some((conn, cand_idx, part, nip));
        }
        if !last_full {
            continue;
        }
        if let Some((bconn, bidx, part, nip)) = best_full.take() {
            if bidx != cand_idx || bconn < conn {
                stream.memcpy_htod(&part, &mut d_partition)?;
                stream.memcpy_htod(&nip, &mut d_nodes_in_part)?;
                partition_host_refine.copy_from_slice(&part);
                nodes_in_part_host.copy_from_slice(&nip);
                host_flags_valid = false;
            }
        }
        if hp_recomb != 0 && full_pop.len() > 1 {
            full_pop.sort_by_key(|x| x.0);
            let he_off32: Vec<u32> = hedge_offsets_host.iter().map(|&x| x as u32).collect();
            let he_nodes32: Vec<u32> = hyperedge_nodes_host.iter().map(|&x| x as u32).collect();
            let mut cur: Vec<u32> = full_pop[0].1.iter().map(|&x| x as u32).collect();
            for sweep in 0..3usize {
              let mut improved_any = false;
              for j in 1..full_pop.len() {
                let oth: Vec<u32> = full_pop[j].1.iter().map(|&x| x as u32).collect();
                if let Some(child) = super::hrefine::recombine(
                    challenge.num_nodes as usize,
                    challenge.num_hyperedges as usize,
                    challenge.num_parts as usize,
                    &he_off32,
                    &he_nodes32,
                    challenge.max_part_size,
                    &cur,
                    &oth,
                    0xC0FFEEu64 + (sweep * 64 + j) as u64,
                    4,
                    &|| true,
                ) {
                    cur = child;
                    improved_any = true;
                }
              }
              if !improved_any {
                  break;
              }
            }
            let curi: Vec<i32> = cur.iter().map(|&x| x as i32).collect();
            let mut sizes = vec![0i32; num_parts_usize];
            for &p in curi.iter() {
                sizes[p as usize] += 1;
            }
            stream.memcpy_htod(&curi, &mut d_partition)?;
            stream.memcpy_htod(&sizes, &mut d_nodes_in_part)?;
            partition_host_refine.copy_from_slice(&curi);
            nodes_in_part_host.copy_from_slice(&sizes);
            host_flags_valid = false;
        }
    }
    }
    let _ = (host_flags_valid, exact_used);

    macro_rules! do_swap_phase {
        ($d_partition:expr, $d_nodes_in_part:expr,
         $d_edge_flags_all:expr, $d_edge_flags_double:expr,
         $d_swap_gains:expr, $swap_gains_host:expr,
         $partition_host_swap:expr, $partition_mut_swap:expr,
         $part_to_part:expr, $used_ba_buf:expr,
         $max_rounds:expr, $ngt:expr, $scan_lim:expr, $eject:expr) => {{
            let num_nodes_i = challenge.num_nodes as i32;
            let num_parts_i = challenge.num_parts as i32;
            let np = num_parts_usize;
            let mut prev_swap_count = usize::MAX;
            let mut stagnant = 0usize;
            let mut total_swaps = 0usize;
            let mut exact_epoch = 0u32;
            let mut exact_seen = vec![0u32; n_he_host];
            let mut exact_affected: Vec<usize> = Vec::new();
            let mut exact_exchange_gain =
                |partition: &[i32], changes: &[(usize, i32)]| -> i32 {
                    exact_epoch = exact_epoch.wrapping_add(1);
                    if exact_epoch == 0 {
                        exact_seen.fill(0);
                        exact_epoch = 1;
                    }
                    exact_affected.clear();

                    for &(node, _) in changes.iter() {
                        if node >= node_offsets_host.len().saturating_sub(1) {
                            continue;
                        }
                        let start = node_offsets_host[node] as usize;
                        let end = node_offsets_host[node + 1] as usize;
                        for pin in start..end {
                            let hedge = node_hyperedges_host[pin];
                            if (hedge as u32) >= n_he_host as u32 {
                                continue;
                            }
                            let hedge = hedge as usize;
                            if exact_seen[hedge] != exact_epoch {
                                exact_seen[hedge] = exact_epoch;
                                exact_affected.push(hedge);
                            }
                        }
                    }

                    let mut gain = 0i32;
                    for &hedge in exact_affected.iter() {
                        let start = hedge_offsets_host[hedge] as usize;
                        let end = hedge_offsets_host[hedge + 1] as usize;
                        let mut old_mask = 0u64;
                        let mut new_mask = 0u64;

                        for pin in start..end {
                            let node = hyperedge_nodes_host[pin];
                            if (node as u32) >= partition.len() as u32 {
                                continue;
                            }
                            let node = node as usize;
                            let old_part = partition[node];
                            if (old_part as u32) < 64 {
                                old_mask |= 1u64 << old_part;
                            }

                            let mut new_part = old_part;
                            for &(changed_node, target_part) in changes.iter() {
                                if changed_node == node {
                                    new_part = target_part;
                                    break;
                                }
                            }
                            if (new_part as u32) < 64 {
                                new_mask |= 1u64 << new_part;
                            }
                        }

                        let old_conn = old_mask.count_ones().saturating_sub(1) as i32;
                        let new_conn = new_mask.count_ones().saturating_sub(1) as i32;
                        gain += old_conn - new_conn;
                    }
                    gain
                };
            stream.memcpy_dtoh(&mut *$d_partition, $partition_host_swap)?;
            let swap_rounds_eff = ((($max_rounds as u64) * swap_scale) / 100) as usize;
            let mut swap_rounds_done = 0usize;
            for _swap_round in 0..swap_rounds_eff {
                swap_rounds_done += 1;
                unsafe {
                    stream
                        .launch_builder(&precompute_edge_flags_kernel)
                        .arg(&(challenge.num_hyperedges as i32))
                        .arg(&num_nodes_i)
                        .arg(&challenge.d_hyperedge_nodes)
                        .arg(&challenge.d_hyperedge_offsets)
                        .arg(&mut *$d_partition)
                        .arg(&mut *$d_edge_flags_all)
                        .arg(&mut *$d_edge_flags_double)
                        .launch(hedge_cfg.clone())?;
                }
                unsafe {
                    stream
                        .launch_builder(&compute_swap_gains_kernel)
                        .arg(&num_nodes_i)
                        .arg(&num_parts_i)
                        .arg(&$ngt)
                        .arg(&challenge.d_node_hyperedges)
                        .arg(&challenge.d_node_offsets)
                        .arg(&mut *$d_partition)
                        .arg(&mut *$d_edge_flags_all)
                        .arg(&mut *$d_edge_flags_double)
                        .arg(&mut *$d_swap_gains)
                        .launch(cfg.clone())?;
                }
                let num_nodes = num_nodes_i as usize;
                for v in $part_to_part.iter_mut() { v.clear(); }
                stream.memcpy_dtoh(&mut *$d_swap_gains, $swap_gains_host)?;
                for node in 0..num_nodes {
                    let src = $partition_host_swap[node] as usize;
                    if src >= np { continue; }
                    for k in 0..3usize {
                        let val = $swap_gains_host[node * 3 + k];
                        if val == 0 { continue; }
                        let tgt = (val & 0xFFFF) as usize;
                        let gain = ((val >> 16) as i16) as i32;
                        if tgt < np && tgt != src {
                            $part_to_part[src * np + tgt].push((node, gain));
                        }
                    }
                }

                $partition_mut_swap.copy_from_slice($partition_host_swap);
                let mut swap_count = 0usize;

                for a in 0..np {
                    for b in (a + 1)..np {
                        let idx_ab = a * np + b;
                        let idx_ba = b * np + a;
                        if $part_to_part[idx_ab].is_empty() || $part_to_part[idx_ba].is_empty() { continue; }
                        $part_to_part[idx_ab].sort_unstable_by(|x, y| y.1.cmp(&x.1));
                        $part_to_part[idx_ba].sort_unstable_by(|x, y| y.1.cmp(&x.1));
                        let lab_len = $part_to_part[idx_ab].len();
                        let lba_len = $part_to_part[idx_ba].len();
                        $used_ba_buf.clear();
                        $used_ba_buf.resize(lba_len, false);
                        for i in 0..lab_len {
                            let (node_a, gain_a) = $part_to_part[idx_ab][i];
                            if $partition_mut_swap[node_a] as usize != a { continue; }
                            let mut best_exact: Option<(i32, usize)> = None;
                            let sl = std::cmp::min(lba_len, $scan_lim);
                            for j in 0..sl {
                                if $used_ba_buf[j] { continue; }
                                let (node_b, gain_b) = $part_to_part[idx_ba][j];
                                if $partition_mut_swap[node_b] as usize != b { continue; }
                                if gain_a + gain_b <= 0 { continue; }

                                let exact_gain = exact_exchange_gain(
                                    &*$partition_mut_swap,
                                    &[(node_a, b as i32), (node_b, a as i32)],
                                );
                                if exact_gain.is_positive()
                                    && best_exact.map_or(true, |(best_gain, best_index)| {
                                        exact_gain > best_gain
                                            || (exact_gain == best_gain && j < best_index)
                                    })
                                {
                                    best_exact = Some((exact_gain, j));
                                }
                            }
                            if let Some((_, best_j)) = best_exact {
                                let (node_b, _) = $part_to_part[idx_ba][best_j];
                                $partition_mut_swap[node_a] = b as i32;
                                $partition_mut_swap[node_b] = a as i32;
                                $used_ba_buf[best_j] = true;
                                swap_count += 1;
                            }
                        }
                    }
                }

                if $eject {
                    let mut sizes_ej = vec![0i32; np];
                    for &p in $partition_mut_swap.iter() {
                        if p >= 0 && (p as usize) < np {
                            sizes_ej[p as usize] += 1;
                        }
                    }
                    let cap_ej = challenge.max_part_size as i32;
                    for b in 0..np {
                        if sizes_ej[b] < cap_ej { continue; }
                        let mut best_v_a = usize::MAX;
                        let mut best_v_node = usize::MAX;
                        let mut best_v_gain = 0i32;
                        for a in 0..np {
                            if a == b { continue; }
                            if sizes_ej[a] <= 1 { continue; }
                            let idx_ab = a * np + b;
                            for &(node_v, gain_v) in $part_to_part[idx_ab].iter() {
                                if $partition_mut_swap[node_v] as usize != a { continue; }
                                if gain_v > best_v_gain {
                                    best_v_gain = gain_v;
                                    best_v_a = a;
                                    best_v_node = node_v;
                                }
                                break;
                            }
                        }
                        if best_v_a == usize::MAX { continue; }
                        let mut best_u_c = usize::MAX;
                        let mut best_u_node = usize::MAX;
                        let mut best_u_gain = i32::MIN;
                        for c in 0..np {
                            if c == b || c == best_v_a { continue; }
                            if sizes_ej[c] >= cap_ej { continue; }
                            let idx_bc = b * np + c;
                            for &(node_u, gain_u) in $part_to_part[idx_bc].iter() {
                                if $partition_mut_swap[node_u] as usize != b { continue; }
                                if gain_u > best_u_gain {
                                    best_u_gain = gain_u;
                                    best_u_c = c;
                                    best_u_node = node_u;
                                }
                                break;
                            }
                        }
                        let mut applied = false;
                        if best_u_c != usize::MAX && best_u_gain >= 0 && best_v_gain + best_u_gain > 0 {
                            let exact_gain = exact_exchange_gain(
                                &*$partition_mut_swap,
                                &[
                                    (best_u_node, best_u_c as i32),
                                    (best_v_node, b as i32),
                                ],
                            );
                            if exact_gain.is_positive() {
                                $partition_mut_swap[best_u_node] = best_u_c as i32;
                                sizes_ej[b] -= 1;
                                sizes_ej[best_u_c] += 1;
                                $partition_mut_swap[best_v_node] = b as i32;
                                sizes_ej[best_v_a] -= 1;
                                sizes_ej[b] += 1;
                                swap_count += 1;
                                applied = true;
                            }
                        }
                        if !applied {
                            let mut best_total = 0i32;
                            let mut best_c2 = usize::MAX;
                            let mut best_d2 = usize::MAX;
                            let mut best_u1n = usize::MAX;
                            let mut best_u2n = usize::MAX;
                            for c2 in 0..np {
                                if c2 == b || c2 == best_v_a { continue; }
                                if sizes_ej[c2] < cap_ej { continue; }
                                let idx_bc = b * np + c2;
                                let mut u1_gain = i32::MIN;
                                let mut u1_node = usize::MAX;
                                for &(node_u, gain_u) in $part_to_part[idx_bc].iter() {
                                    if $partition_mut_swap[node_u] as usize != b { continue; }
                                    if gain_u > u1_gain {
                                        u1_gain = gain_u;
                                        u1_node = node_u;
                                    }
                                    break;
                                }
                                if u1_node == usize::MAX { continue; }
                                for d2 in 0..np {
                                    if d2 == b || d2 == c2 || d2 == best_v_a { continue; }
                                    if sizes_ej[d2] >= cap_ej { continue; }
                                    let idx_cd = c2 * np + d2;
                                    let mut u2_gain = i32::MIN;
                                    let mut u2_node = usize::MAX;
                                    for &(node_u, gain_u) in $part_to_part[idx_cd].iter() {
                                        if $partition_mut_swap[node_u] as usize != c2 { continue; }
                                        if gain_u > u2_gain {
                                            u2_gain = gain_u;
                                            u2_node = node_u;
                                        }
                                        break;
                                    }
                                    if u2_node == usize::MAX { continue; }
                                    if u2_gain < 0 { continue; }
                                    let total = best_v_gain + u1_gain + u2_gain;
                                    if total > best_total {
                                        best_total = total;
                                        best_c2 = c2;
                                        best_d2 = d2;
                                        best_u1n = u1_node;
                                        best_u2n = u2_node;
                                    }
                                }
                            }
                            if best_c2 != usize::MAX && best_total > 0 {
                                let exact_gain = exact_exchange_gain(
                                    &*$partition_mut_swap,
                                    &[
                                        (best_u2n, best_d2 as i32),
                                        (best_u1n, best_c2 as i32),
                                        (best_v_node, b as i32),
                                    ],
                                );
                                if exact_gain.is_positive() {
                                    $partition_mut_swap[best_u2n] = best_d2 as i32;
                                    sizes_ej[best_c2] -= 1;
                                    sizes_ej[best_d2] += 1;
                                    $partition_mut_swap[best_u1n] = best_c2 as i32;
                                    sizes_ej[b] -= 1;
                                    sizes_ej[best_c2] += 1;
                                    $partition_mut_swap[best_v_node] = b as i32;
                                    sizes_ej[best_v_a] -= 1;
                                    sizes_ej[b] += 1;
                                    swap_count += 1;
                                }
                            }
                        }
                    }
                }

                if swap_count == 0 { break; }
                total_swaps += swap_count;
                if swap_count >= prev_swap_count {
                    stagnant += 1;
                    if stagnant >= 3 { break; }
                } else {
                    stagnant = 0;
                }
                prev_swap_count = swap_count;
                stream.memcpy_htod($partition_mut_swap, &mut *$d_partition)?;
                $partition_host_swap.copy_from_slice($partition_mut_swap);
            }
            anyhow::Ok(swap_rounds_done * 1_000_000 + total_swaps)
        }};
    }

    do_swap_phase!(
        &mut d_partition, &mut d_nodes_in_part,
        &mut d_edge_flags_all, &mut d_edge_flags_double,
        &mut d_swap_gains, &mut swap_gains_host,
        &mut partition_host_swap, &mut partition_mut_swap,
        &mut part_to_part, &mut used_ba_buf,
        100, neg_gain_thresh, scan_limit_swap, false
    )?;
    partition_host_refine.copy_from_slice(&partition_host_swap);

    if exact_enabled && exact_loop_kernel.is_some() {
        launch_exact_budget!(0i32, 30i32, 0u64, 30i32, 30i32, 0i32)?;
    } else {
    for _post_swap_round in 0..30 {
        unsafe {
            stream
                .launch_builder(&precompute_edge_flags_kernel)
                .arg(&(challenge.num_hyperedges as i32))
                .arg(&(challenge.num_nodes as i32))
                .arg(&challenge.d_hyperedge_nodes)
                .arg(&challenge.d_hyperedge_offsets)
                .arg(&d_partition)
                .arg(&mut d_edge_flags_all)
                .arg(&mut d_edge_flags_double)
                .launch(hedge_cfg.clone())?;
        }
        launch_compute_moves!(gfloor_off);
        stream.memcpy_dtoh(&d_move_priorities, &mut move_keys_host)?;
        valid_moves.clear();
        for (node, &key) in move_keys_host.iter().enumerate() {
            if key as u32 != 0x80000000 {
                let gain = key >> 16;
                if gain > 0 { valid_moves.push((node, key)); }
            }
        }
        if valid_moves.is_empty() { break; }
        let cmp = |a: &(usize, i32), b: &(usize, i32)| b.1.cmp(&a.1).then(a.0.cmp(&b.0));
        let k_base = std::cmp::min(valid_moves.len(), move_limit / 2);
        let k_cand = std::cmp::min(valid_moves.len(), k_base + extra_window / 2);
        if k_cand > 1 {
            valid_moves.select_nth_unstable_by(k_cand - 1, cmp);
            valid_moves[..k_cand].sort_unstable_by(cmp);
        }
        tgt_used.fill(0);
        for p in 0..num_parts_usize {
            let free = (challenge.max_part_size as i32 - nodes_in_part_host[p]).max(0) as usize;
            tgt_quota[p] = std::cmp::max(1, free + slack_mid);
        }
        sorted_move_nodes.clear();
        sorted_move_parts.clear();
        for &(node, key) in valid_moves[..k_cand].iter() {
            if sorted_move_nodes.len() >= k_base { break; }
            let tgt = (key & 63) as usize;
            if tgt < num_parts_usize && tgt_used[tgt] < tgt_quota[tgt] {
                tgt_used[tgt] += 1;
                sorted_move_nodes.push(node as i32);
                sorted_move_parts.push(tgt as i32);
            }
        }
        if sorted_move_nodes.is_empty() {
            let take = std::cmp::min(k_base, k_cand);
            sorted_move_nodes.extend(valid_moves[..take].iter().map(|(n, _)| *n as i32));
            sorted_move_parts.extend(valid_moves[..take].iter().map(|(_, key)| (key & 63) as i32));
        }
        let me = simulate_execute_moves(
            &mut partition_host_refine,
            &mut nodes_in_part_host,
            &sorted_move_nodes,
            &sorted_move_parts,
        );
        if me > 0 {
            stream.memcpy_htod(&partition_host_refine, &mut d_partition)?;
            stream.memcpy_htod(&nodes_in_part_host, &mut d_nodes_in_part)?;
        }
        if me == 0 { break; }
    }
    }

    do_swap_phase!(
        &mut d_partition, &mut d_nodes_in_part,
        &mut d_edge_flags_all, &mut d_edge_flags_double,
        &mut d_swap_gains, &mut swap_gains_host,
        &mut partition_host_swap, &mut partition_mut_swap,
        &mut part_to_part, &mut used_ba_buf,
        50, neg_gain_thresh, scan_limit_swap, false
    )?;

    let perturb_strength = 3;

    let mut best_partition_host = stream.memcpy_dtov(&d_partition)?;
    let best_sizes = repair_part_bounds(&mut best_partition_host);
    stream.memcpy_htod(&best_partition_host, &mut d_partition)?;
    stream.memcpy_htod(&best_sizes, &mut d_nodes_in_part)?;
    partition_host_refine.copy_from_slice(&best_partition_host);
    nodes_in_part_host.copy_from_slice(&best_sizes);
    part_upd_host.clear();
    let mut best_connectivity: i32 = eval_connectivity!();
    let mut best_nodes_in_part_host = best_sizes;

    macro_rules! retain_global_incumbent {
        () => {{
            {
                let mut candidate = stream.memcpy_dtov(&d_partition)?;
                let sizes = repair_part_bounds(&mut candidate);
                stream.memcpy_htod(&candidate, &mut d_partition)?;
                stream.memcpy_htod(&sizes, &mut d_nodes_in_part)?;
                partition_host_refine.copy_from_slice(&candidate);
                nodes_in_part_host.copy_from_slice(&sizes);
                part_upd_host.clear();
            }
            let candidate_connectivity = eval_connectivity!();
            if candidate_connectivity < best_connectivity {
                best_connectivity = candidate_connectivity;
                best_partition_host = stream.memcpy_dtov(&d_partition)?;
                best_nodes_in_part_host = stream.memcpy_dtov(&d_nodes_in_part)?;
                partition_host_refine.copy_from_slice(&best_partition_host);
                nodes_in_part_host.copy_from_slice(&best_nodes_in_part_host);
            } else {
                stream.memcpy_htod(&best_partition_host, &mut d_partition)?;
                stream.memcpy_htod(&best_nodes_in_part_host, &mut d_nodes_in_part)?;
                partition_host_refine.copy_from_slice(&best_partition_host);
                nodes_in_part_host.copy_from_slice(&best_nodes_in_part_host);
            }
            part_upd_host.clear();
            let _ = best_connectivity;
        }};
    }

    let num_high_hedges = std::cmp::min(500usize, challenge.num_hyperedges as usize);
    unsafe {
        stream
            .launch_builder(&compute_connectivity_kernel)
            .arg(&(challenge.num_hyperedges as i32))
            .arg(&challenge.d_hyperedge_nodes)
            .arg(&challenge.d_hyperedge_offsets)
            .arg(&d_partition)
            .arg(&mut d_connectivity)
            .launch(hedge_cfg.clone())?;
    }
    let conn_vec = stream.memcpy_dtov(&d_connectivity)?;
    let mut high_hedge_ids_host: Vec<i32> = build_high_hedge_ids(&conn_vec, num_high_hedges);   
    let pg_cap: usize = {
        let target = std::cmp::max(1usize, challenge.num_nodes as usize);
        let mut c = 1usize;
        while c < target {
            c <<= 1;
        }
        c
    };
    let mut d_pg_flags = stream.alloc_zeros::<i32>(challenge.num_nodes as usize)?;
    let mut d_pg_flags2 = stream.alloc_zeros::<i32>(challenge.num_nodes as usize)?;
    let mut d_pg_keys = stream.alloc_zeros::<u64>(pg_cap)?;
    let mut d_pg_ecounts =
        stream.alloc_zeros::<i32>((challenge.num_hyperedges as usize).max(1) * 64)?;
    let mut d_pg_edistinct =
        stream.alloc_zeros::<i32>((challenge.num_hyperedges as usize).max(1))?;
    let mut d_pg_backup = stream.alloc_zeros::<i32>(challenge.num_nodes as usize)?;
    let mut d_pg_movable = stream.alloc_zeros::<i32>(challenge.num_nodes as usize)?;
    let mut d_pg_ctl = stream.alloc_zeros::<i32>(16)?;
    let mut d_pg_high = stream.alloc_zeros::<i32>(std::cmp::max(1, num_high_hedges))?;
   
    macro_rules! perturb_guided_device {
        () => {{
            let nn_i: i32 = challenge.num_nodes as i32;
            let nh_i: i32 = challenge.num_hyperedges as i32;
            let np_i: i32 = std::cmp::min(num_parts_usize, 64usize) as i32;
            let nhigh = high_hedge_ids_host.len();
            if np_i > 0 && nn_i > 0 && nh_i > 0 && nhigh > 0 {
                stream.memcpy_htod(
                    &high_hedge_ids_host[..nhigh],
                    &mut d_pg_high.slice_mut(0..nhigh),
                )?;
                stream.memset_zeros(&mut d_pg_flags)?;
                stream.memset_zeros(&mut d_pg_flags2)?;
                let mark_blocks = ((nhigh as u32) + 255) / 256;
                let node_blocks = ((challenge.num_nodes as u32) + 255) / 256;
                let cap_blocks = ((pg_cap as u32) + 255) / 256;
                let hedge_blocks = ((challenge.num_hyperedges as u32) + 255) / 256;
                unsafe {
                    stream
                        .launch_builder(&pg_mark_hedges_kernel)
                        .arg(&(nhigh as i32))
                        .arg(&nn_i)
                        .arg(&nh_i)
                        .arg(&d_pg_high)
                        .arg(&challenge.d_hyperedge_offsets)
                        .arg(&challenge.d_hyperedge_nodes)
                        .arg(&mut d_pg_flags)
                        .launch(LaunchConfig {
                            grid_dim: (mark_blocks, 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        })?;
                    stream
                        .launch_builder(&pg_expand_kernel)
                        .arg(&nn_i)
                        .arg(&nh_i)
                        .arg(&challenge.d_node_offsets)
                        .arg(&challenge.d_node_hyperedges)
                        .arg(&challenge.d_hyperedge_offsets)
                        .arg(&challenge.d_hyperedge_nodes)
                        .arg(&d_pg_flags)
                        .arg(&mut d_pg_flags2)
                        .launch(LaunchConfig {
                            grid_dim: (node_blocks, 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        })?;
                    stream
                        .launch_builder(&pg_build_keys_kernel)
                        .arg(&nn_i)
                        .arg(&(pg_cap as i32))
                        .arg(&challenge.d_node_offsets)
                        .arg(&d_pg_flags)
                        .arg(&d_pg_flags2)
                        .arg(&mut d_pg_keys)
                        .launch(LaunchConfig {
                            grid_dim: (cap_blocks, 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        })?;
                }
                let mut kk: usize = 2;
                while kk <= pg_cap {
                    let mut jj: usize = kk >> 1;
                    while jj > 0 {
                        unsafe {
                            stream
                                .launch_builder(&pg_bitonic_kernel)
                                .arg(&mut d_pg_keys)
                                .arg(&(pg_cap as i32))
                                .arg(&(kk as i32))
                                .arg(&(jj as i32))
                                .launch(LaunchConfig {
                                    grid_dim: (cap_blocks, 1, 1),
                                    block_dim: (256, 1, 1),
                                    shared_mem_bytes: 0,
                                })?;
                        }
                        jj >>= 1;
                    }
                    kk <<= 1;
                }
                unsafe {
                    stream
                        .launch_builder(&pg_counts_kernel)
                        .arg(&nh_i)
                        .arg(&nn_i)
                        .arg(&np_i)
                        .arg(&challenge.d_hyperedge_offsets)
                        .arg(&challenge.d_hyperedge_nodes)
                        .arg(&d_partition)
                        .arg(&mut d_pg_ecounts)
                        .arg(&mut d_pg_edistinct)
                        .launch(LaunchConfig {
                            grid_dim: (hedge_blocks, 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        })?;
                    stream
                        .launch_builder(&pg_reinsert_kernel)
                        .arg(&nn_i)
                        .arg(&nh_i)
                        .arg(&np_i)
                        .arg(&(challenge.max_part_size as i32))
                        .arg(&(pg_cap as i32))
                        .arg(&challenge.d_node_offsets)
                        .arg(&challenge.d_node_hyperedges)
                        .arg(&d_pg_keys)
                        .arg(&mut d_partition)
                        .arg(&mut d_nodes_in_part)
                        .arg(&mut d_pg_ecounts)
                        .arg(&mut d_pg_edistinct)
                        .arg(&mut d_pg_backup)
                        .arg(&mut d_pg_movable)
                        .arg(&mut d_pg_ctl)
                        .launch(LaunchConfig {
                            grid_dim: (1, 1, 1),
                            block_dim: (32, 1, 1),
                            shared_mem_bytes: 0,
                        })?;
                }
            }
        }};
    }

    let pool_size = std::cmp::max(1, ils_iterations);
    let mut elite_scores: Vec<i32> = vec![i32::MAX; pool_size];
    let mut elite_flat_host: Vec<i32> = vec![0i32; pool_size * challenge.num_nodes as usize];
    elite_scores[0] = best_connectivity;
    elite_flat_host[..challenge.num_nodes as usize].copy_from_slice(&best_partition_host);
    let mut elite_count: usize = 1;

    let mut use_consensus_next = false;

    let mut ils_graph: Option<super::hrefine::State> = None;
    for ils_iter in 0..ils_iterations {
        let d_partition_restored = stream.memcpy_stod(&best_partition_host)?;
        let d_nodes_in_part_restored = stream.memcpy_stod(&best_nodes_in_part_host)?;
        d_partition = d_partition_restored;
        d_nodes_in_part = d_nodes_in_part_restored;
        partition_host_refine.copy_from_slice(&best_partition_host);
        nodes_in_part_host.copy_from_slice(&best_nodes_in_part_host);

        let seed = 123456789u64 + (ils_iter as u64) * 987654321u64;

        let refreshed_host_from_device = if use_consensus_next && elite_count > 1 {
            let nn = challenge.num_nodes as usize;
            let nh = challenge.num_hyperedges as usize;
            let np = num_parts_usize;

            let mut elite_order_host: Vec<usize> = (0..elite_count).collect();
            elite_order_host.sort_unstable_by(|&a, &b| {
                elite_scores[a]
                    .cmp(&elite_scores[b])
                    .then_with(|| a.cmp(&b))
            });

            if np == 0 || np > 64 || nn == 0 {
                let parent = elite_order_host[0];
                partition_host_refine.copy_from_slice(
                    &elite_flat_host[parent * nn..(parent + 1) * nn],
                );
                nodes_in_part_host.fill(0);
                for &part in partition_host_refine.iter() {
                    if part >= 0 && (part as usize) < np {
                        nodes_in_part_host[part as usize] += 1;
                    }
                }
            } else {
                let reference_parent = elite_order_host[0];
                let reference = &elite_flat_host[reference_parent * nn..(reference_parent + 1) * nn];

                let mut aligned_parents: Vec<Vec<i32>> = Vec::with_capacity(elite_count);
                for &parent in elite_order_host.iter() {
                    let source = &elite_flat_host[parent * nn..(parent + 1) * nn];
                    let mut part_map: Vec<usize> = (0..np).collect();

                    if parent != reference_parent {
                        let mut overlap = vec![0usize; np * np];
                        for node in 0..nn {
                            let from = source[node];
                            let to = reference[node];
                            if from >= 0
                                && to >= 0
                                && (from as usize) < np
                                && (to as usize) < np
                            {
                                overlap[from as usize * np + to as usize] += 1;
                            }
                        }

                        let mut used_from = vec![false; np];
                        let mut used_to = vec![false; np];
                        for _ in 0..np {
                            let mut best: Option<(usize, usize, usize)> = None;
                            for from in 0..np {
                                if used_from[from] {
                                    continue;
                                }
                                for to in 0..np {
                                    if used_to[to] {
                                        continue;
                                    }
                                    let score = overlap[from * np + to];
                                    if best
                                        .map(|(best_score, best_from, best_to)| {
                                            score > best_score
                                                || (score == best_score
                                                    && (from < best_from
                                                        || (from == best_from && to < best_to)))
                                        })
                                        .unwrap_or(true)
                                    {
                                        best = Some((score, from, to));
                                    }
                                }
                            }
                            if let Some((_, from, to)) = best {
                                part_map[from] = to;
                                used_from[from] = true;
                                used_to[to] = true;
                            }
                        }
                    }

                    let mut aligned = vec![0i32; nn];
                    for node in 0..nn {
                        let part = source[node];
                        aligned[node] = if part >= 0 && (part as usize) < np {
                            part_map[part as usize] as i32
                        } else {
                            reference[node]
                        };
                    }
                    aligned_parents.push(aligned);
                }

                let mut aligned_flat = vec![0i32; aligned_parents.len() * nn];
                for (e, parent) in aligned_parents.iter().enumerate() {
                    aligned_flat[e * nn..(e + 1) * nn].copy_from_slice(parent);
                }
                let d_aligned_flat = stream.memcpy_stod(&aligned_flat)?;
                let mut d_consensus_order = stream.alloc_zeros::<i32>(nh * 3)?;
                unsafe {
                    stream
                        .launch_builder(&consensus_hedge_order_kernel)
                        .arg(&(nh as i32))
                        .arg(&(challenge.num_nodes as i32))
                        .arg(&(np as i32))
                        .arg(&(aligned_parents.len() as i32))
                        .arg(&d_aligned_flat)
                        .arg(&challenge.d_hyperedge_offsets)
                        .arg(&challenge.d_hyperedge_nodes)
                        .arg(&mut d_consensus_order)
                        .launch(LaunchConfig {
                            grid_dim: ((nh as u32 + 255) / 256, 1, 1),
                            block_dim: (256, 1, 1),
                            shared_mem_bytes: 0,
                        })?;
                }
                let consensus_order_flat = stream.memcpy_dtov(&d_consensus_order)?;
                let mut hedge_order: Vec<(i32, i32, usize)> = Vec::with_capacity(nh);
                for h in 0..nh {
                    hedge_order.push((
                        consensus_order_flat[3 * h],
                        consensus_order_flat[3 * h + 1],
                        consensus_order_flat[3 * h + 2] as usize,
                    ));
                }
                hedge_order.sort_unstable_by(|a, b| {
                    a.0.cmp(&b.0)
                        .then_with(|| a.1.cmp(&b.1))
                        .then_with(|| a.2.cmp(&b.2))
                });

                let mut hedge_parent = vec![0usize; nh];
                let mut node_region = vec![usize::MAX; nn];
                for &(_, _, hedge) in hedge_order.iter() {
                    let start = hedge_offsets_host[hedge] as usize;
                    let end = hedge_offsets_host[hedge + 1] as usize;
                    let mut chosen_parent = 0usize;
                    let mut chosen_parts = i32::MAX;

                    for parent_id in 0..aligned_parents.len() {
                        let mut mask = 0u64;
                        for pin in start..end {
                            let node = hyperedge_nodes_host[pin];
                            if (node as u32) >= challenge.num_nodes {
                                continue;
                            }
                            let node = node as usize;
                            let owner = node_region[node];
                            let part = if owner == usize::MAX {
                                aligned_parents[parent_id][node]
                            } else {
                                aligned_parents[owner][node]
                            };
                            if part >= 0 && (part as usize) < np {
                                mask |= 1u64 << part;
                            }
                        }
                        let parts = mask.count_ones() as i32;
                        if parts < chosen_parts
                            || (parts == chosen_parts && parent_id < chosen_parent)
                        {
                            chosen_parts = parts;
                            chosen_parent = parent_id;
                        }
                    }

                    hedge_parent[hedge] = chosen_parent;
                    for pin in start..end {
                        let node = hyperedge_nodes_host[pin];
                        if (node as u32) < challenge.num_nodes {
                            let node = node as usize;
                            if node_region[node] == usize::MAX {
                                node_region[node] = chosen_parent;
                            }
                        }
                    }
                }

                let mut candidate_masks = vec![0u64; nn];
                let mut preferred_part = vec![0usize; nn];
                for node in 0..nn {
                    let owner = node_region[node];
                    let preferred = if owner == usize::MAX {
                        aligned_parents[0][node]
                    } else {
                        aligned_parents[owner][node]
                    };
                    preferred_part[node] = if preferred >= 0 && (preferred as usize) < np {
                        preferred as usize
                    } else {
                        0
                    };
                    candidate_masks[node] = 1u64 << preferred_part[node];

                    let start = node_offsets_host[node] as usize;
                    let end = node_offsets_host[node + 1] as usize;
                    for idx in start..end {
                        let hedge = node_hyperedges_host[idx] as usize;
                        if hedge < nh {
                            let part = aligned_parents[hedge_parent[hedge]][node];
                            if part >= 0 && (part as usize) < np {
                                candidate_masks[node] |= 1u64 << part;
                            }
                        }
                    }
                }

                let mut insertion_order: Vec<usize> = (0..nn).collect();
                insertion_order.sort_unstable_by(|&a, &b| {
                    let degree_a = node_offsets_host[a + 1] - node_offsets_host[a];
                    let degree_b = node_offsets_host[b + 1] - node_offsets_host[b];
                    degree_b.cmp(&degree_a).then_with(|| a.cmp(&b))
                });

                let mut edge_part_counts = vec![0i32; nh * np];
                let mut edge_distinct = vec![0i32; nh];
                partition_host_refine.fill(-1);
                nodes_in_part_host.fill(0);

                for node in insertion_order {
                    let start = node_offsets_host[node] as usize;
                    let end = node_offsets_host[node + 1] as usize;
                    let feasible = candidate_masks[node];
                    let mut best_part = usize::MAX;
                    let mut best_loss = i32::MAX;
                    let mut best_preferred = false;

                    for repair_pass in 0..2 {
                        let mut choices = if repair_pass == 0 {
                            feasible
                        } else {
                            if best_part != usize::MAX {
                                break;
                            }
                            if np == 64 {
                                u64::MAX
                            } else {
                                (1u64 << np) - 1
                            }
                        };
                        while choices != 0 {
                            let target = choices.trailing_zeros() as usize;
                            choices &= choices - 1;
                            if nodes_in_part_host[target] >= challenge.max_part_size as i32 {
                                continue;
                            }

                            let mut loss = 0i32;
                            for idx in start..end {
                                let hedge = node_hyperedges_host[idx] as usize;
                                if hedge < nh
                                    && edge_part_counts[hedge * np + target] == 0
                                    && edge_distinct[hedge] > 0
                                {
                                    loss += 1;
                                }
                            }
                            let is_preferred = target == preferred_part[node];
                            if loss < best_loss
                                || (loss == best_loss
                                    && (is_preferred && !best_preferred
                                        || (is_preferred == best_preferred && target < best_part)))
                            {
                                best_loss = loss;
                                best_part = target;
                                best_preferred = is_preferred;
                            }
                        }
                        if best_part != usize::MAX {
                            break;
                        }
                    }

                    if best_part == usize::MAX {
                        best_part = preferred_part[node];
                    }

                    partition_host_refine[node] = best_part as i32;
                    nodes_in_part_host[best_part] += 1;
                    for idx in start..end {
                        let hedge = node_hyperedges_host[idx] as usize;
                        if hedge < nh {
                            let slot = hedge * np + best_part;
                            if edge_part_counts[slot] == 0 {
                                edge_distinct[hedge] += 1;
                            }
                            edge_part_counts[slot] += 1;
                        }
                    }
                }
            }

            stream.memcpy_htod(&partition_host_refine, &mut d_partition)?;
            stream.memcpy_htod(&nodes_in_part_host, &mut d_nodes_in_part)?;
            true
        } else {
            if ils_iter % 2 == 0 {                
                perturb_guided_device!();
                stream.memcpy_dtoh(&d_partition, &mut partition_host_refine)?;
                stream.memcpy_dtoh(&d_nodes_in_part, &mut nodes_in_part_host)?;
            } else {
                perturb_on_host(
                    &mut partition_host_refine,
                    &mut nodes_in_part_host,
                    perturb_strength,
                    seed,
                );
                stream.memcpy_htod(&partition_host_refine, &mut d_partition)?;
                stream.memcpy_htod(&nodes_in_part_host, &mut d_nodes_in_part)?;
            }
            false
        };

        if refreshed_host_from_device {
            stream.memcpy_dtoh(&d_partition, &mut partition_host_refine)?;
            stream.memcpy_dtoh(&d_nodes_in_part, &mut nodes_in_part_host)?;
        }

        let mut kept_cluster = false;
        if ils_iter == 1 || ils_iter == 3 {
            let ils_part: Vec<u32> = partition_host_refine.iter().map(|&part| part as u32).collect();
            let ready = if ils_graph.is_none() {
                let he_off: Vec<u32> = hedge_offsets_host.iter().map(|&offset| offset as u32).collect();
                let he_nodes: Vec<u32> = hyperedge_nodes_host.iter().map(|&node| node as u32).collect();
                let part: Vec<super::hrefine::Block> = ils_part.iter().map(|&node_part| node_part as super::hrefine::Block).collect();
                ils_graph = Some(super::hrefine::State::new(
                    challenge.num_nodes as usize,
                    challenge.num_hyperedges as usize,
                    challenge.num_parts as usize,
                    he_off,
                    he_nodes,
                    part,
                    vec![1u32; challenge.num_nodes as usize],
                    challenge.max_part_size,
                ));
                ils_graph.as_ref().map(|st| st.feasible()).unwrap_or(false)
            } else {
                ils_graph.as_mut().map(|st| super::hrefine::load_partition(st, &ils_part)).unwrap_or(false)
            };
            let improved = ready && ils_graph.as_mut().map(|st| super::hrefine::coarse_improve(st, seed ^ (ils_iter as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))).unwrap_or(false);
            if improved {
                if let Some(st) = ils_graph.as_ref() {
                    kept_cluster = true;
                    for (dst, &block) in partition_host_refine.iter_mut().zip(st.part.iter()) {
                        *dst = block as i32;
                    }
                    nodes_in_part_host.fill(0);
                    for &part in partition_host_refine.iter() {
                        if part >= 0 && (part as usize) < nodes_in_part_host.len() {
                            nodes_in_part_host[part as usize] += 1;
                        }
                    }
                    stream.memcpy_htod(&partition_host_refine, &mut d_partition)?;
                    stream.memcpy_htod(&nodes_in_part_host, &mut d_nodes_in_part)?;
                }
            }
        }

        if !kept_cluster && exact_enabled && exact_loop_kernel.is_some() {
            launch_exact_budget!(
                0i32,
                ils_quick_refine as i32,
                seed,
                ils_quick_refine as i32,
                ils_quick_refine as i32,
                0i32
            )?;
        } else if !kept_cluster {
        for _ in 0..ils_quick_refine {
            unsafe {
                stream
                    .launch_builder(&precompute_edge_flags_kernel)
                    .arg(&(challenge.num_hyperedges as i32))
                    .arg(&(challenge.num_nodes as i32))
                    .arg(&challenge.d_hyperedge_nodes)
                    .arg(&challenge.d_hyperedge_offsets)
                    .arg(&d_partition)
                    .arg(&mut d_edge_flags_all)
                    .arg(&mut d_edge_flags_double)
                    .launch(hedge_cfg.clone())?;
            }
            launch_compute_moves!(gfloor_off);

            stream.memcpy_dtoh(&d_move_priorities, &mut move_keys_host)?;
            valid_moves.clear();
            let mut rng_state = 987654321u64;
            for (node, &key) in move_keys_host.iter().enumerate() {
                if key as u32 != 0x80000000 {
                    let gain = key >> 16;
                    if gain > 0 {
                        valid_moves.push((node, key));
                    } else if gain == 0 {
                        rng_state = rng_state.wrapping_mul(6364136223846793005u64).wrapping_add(1);
                        if (rng_state % 10) < 2 {
                            let new_key = (0 << 16) | (key & 0xFFFF);
                            valid_moves.push((node, new_key));
                        }
                    }
                }
            }
            if valid_moves.is_empty() {
                break;
            }

            let cmp = |a: &(usize, i32), b: &(usize, i32)| b.1.cmp(&a.1).then(a.0.cmp(&b.0));
            let mut k_base = valid_moves.len();
            if k_base > move_limit {
                k_base = move_limit;
            }
            let ils_extra = extra_window / 2;
            let k_cand = std::cmp::min(valid_moves.len(), k_base.saturating_add(ils_extra));

            if k_cand > 1 {
                valid_moves.select_nth_unstable_by(k_cand - 1, cmp);
                valid_moves[..k_cand].sort_unstable_by(cmp);
            } else {
                valid_moves[..k_cand].sort_unstable_by(cmp);
            }

            let slack = slack_mid + 2;

            tgt_used.fill(0);
            for p in 0..num_parts_usize {
                let free = (challenge.max_part_size as i32 - nodes_in_part_host[p]).max(0) as usize;
                tgt_quota[p] = std::cmp::max(1, free.saturating_add(slack));
            }

            sorted_move_nodes.clear();
            sorted_move_parts.clear();
            for &(node, key) in valid_moves[..k_cand].iter() {
                if sorted_move_nodes.len() >= k_base {
                    break;
                }
                let tgt = (key & 63) as usize;
                if tgt < num_parts_usize && tgt_used[tgt] < tgt_quota[tgt] {
                    tgt_used[tgt] += 1;
                    sorted_move_nodes.push(node as i32);
                    sorted_move_parts.push(tgt as i32);
                }
            }
            if sorted_move_nodes.is_empty() {
                let take = std::cmp::min(k_base, k_cand);
                sorted_move_nodes.extend(valid_moves[..take].iter().map(|(n, _)| *n as i32));
                sorted_move_parts.extend(valid_moves[..take].iter().map(|(_, key)| (key & 63) as i32));
            }

            let moves_executed = simulate_execute_moves(
                &mut partition_host_refine,
                &mut nodes_in_part_host,
                &sorted_move_nodes,
                &sorted_move_parts,
            );

            if moves_executed > 0 {
                stream.memcpy_htod(&partition_host_refine, &mut d_partition)?;
                stream.memcpy_htod(&nodes_in_part_host, &mut d_nodes_in_part)?;
            }
            if moves_executed == 0 {
                break;
            }
        }
        }

        {
            do_swap_phase!(
                &mut d_partition, &mut d_nodes_in_part,
                &mut d_edge_flags_all, &mut d_edge_flags_double,
                &mut d_swap_gains, &mut swap_gains_host,
                &mut partition_host_swap, &mut partition_mut_swap,
                &mut part_to_part, &mut used_ba_buf,
                25, neg_gain_thresh, scan_limit_swap, true
            )?;
            partition_host_refine.copy_from_slice(&partition_host_swap);
            nodes_in_part_host.fill(0);
            for &p in partition_host_refine.iter() {
                if p >= 0 && (p as usize) < num_parts_usize {
                    nodes_in_part_host[p as usize] += 1;
                }
            }
            stream.memcpy_htod(&nodes_in_part_host, &mut d_nodes_in_part)?;
        }

        do_ejection_phase!()?;

        unsafe {
            stream
                .launch_builder(&connectivity_eval_out_kernel)
                .arg(&(challenge.num_hyperedges as i32))
                .arg(&challenge.d_hyperedge_nodes)
                .arg(&challenge.d_hyperedge_offsets)
                .arg(&d_partition)
                .arg(&mut d_connectivity)
                .arg(&mut d_total_connectivity)
                .launch(connectivity_reduce_cfg.clone())?;
        }

        let block_sums = stream.memcpy_dtov(&d_total_connectivity)?;
        let num_blocks = ((challenge.num_hyperedges as u32 + block_size * 2 - 1) / (block_size * 2)) as usize;
        let new_connectivity: i32 = block_sums[..num_blocks].iter().sum();

        let mut improved = false;
        if new_connectivity < best_connectivity {
            improved = true;
            best_connectivity = new_connectivity;
            best_partition_host = stream.memcpy_dtov(&d_partition)?;
            best_nodes_in_part_host = stream.memcpy_dtov(&d_nodes_in_part)?;

            let connectivity_vec = stream.memcpy_dtov(&d_connectivity)?;
            high_hedge_ids_host = build_high_hedge_ids(&connectivity_vec, num_high_hedges);
        }

        let slot_opt: Option<usize> = if elite_count < pool_size {
            let s = elite_count;
            elite_count += 1;
            Some(s)
        } else {
            let mut worst_idx = 0usize;
            let mut worst_score = elite_scores[0];
            for i in 1..pool_size {
                if elite_scores[i] > worst_score {
                    worst_score = elite_scores[i];
                    worst_idx = i;
                }
            }
            if new_connectivity < worst_score {
                Some(worst_idx)
            } else {
                None
            }
        };

        if let Some(slot) = slot_opt {
            let src_part: Vec<i32>;
            let src_slice: &[i32] = if improved {
                &best_partition_host
            } else {
                src_part = stream.memcpy_dtov(&d_partition)?;
                &src_part
            };
            let n = challenge.num_nodes as usize;
            elite_flat_host[slot * n..(slot + 1) * n].copy_from_slice(src_slice);
            elite_scores[slot] = new_connectivity;
        }

        use_consensus_next = !improved;
    }

    let d_partition_final = stream.memcpy_stod(&best_partition_host)?;
    let d_nodes_in_part_final = stream.memcpy_stod(&best_nodes_in_part_host)?;
    d_partition = d_partition_final;
    d_nodes_in_part = d_nodes_in_part_final;
    partition_host_refine.copy_from_slice(&best_partition_host);
    nodes_in_part_host.copy_from_slice(&best_nodes_in_part_host);

    do_ejection_phase!()?;
    retain_global_incumbent!();

    if exact_enabled && exact_loop_kernel.is_some() && post_ils_polish > 0 {
        launch_exact_budget!(
            0i32,
            post_ils_polish as i32,
            11223344u64,
            post_ils_polish as i32,
            post_ils_polish as i32,
            0i32
        )?;
    } else {
    for _ in 0..post_ils_polish {
        unsafe {
            stream
                .launch_builder(&precompute_edge_flags_kernel)
                .arg(&(challenge.num_hyperedges as i32))
                .arg(&(challenge.num_nodes as i32))
                .arg(&challenge.d_hyperedge_nodes)
                .arg(&challenge.d_hyperedge_offsets)
                .arg(&d_partition)
                .arg(&mut d_edge_flags_all)
                .arg(&mut d_edge_flags_double)
                .launch(hedge_cfg.clone())?;
        }
        launch_compute_moves!(gfloor_off);

        stream.memcpy_dtoh(&d_move_priorities, &mut move_keys_host)?;
        valid_moves.clear();
        let mut rng_state = 11223344u64;
        for (node, &key) in move_keys_host.iter().enumerate() {
            if key as u32 != 0x80000000 {
                let gain = key >> 16;
                if gain > 0 {
                    valid_moves.push((node, key));
                } else if gain == 0 {
                    rng_state = rng_state.wrapping_mul(6364136223846793005u64).wrapping_add(1);
                    if (rng_state % 20) == 0 {
                        let new_key = (0 << 16) | (key & 0xFFFF);
                        valid_moves.push((node, new_key));
                    }
                }
            }
        }
        if valid_moves.is_empty() {
            break;
        }

        let cmp = |a: &(usize, i32), b: &(usize, i32)| b.1.cmp(&a.1).then(a.0.cmp(&b.0));
        let polish_limit = 100000usize;
        let k_base = std::cmp::min(valid_moves.len(), polish_limit);
        let polish_extra = extra_window / 3;
        let k_cand = std::cmp::min(valid_moves.len(), k_base.saturating_add(polish_extra));

        if k_cand > 1 {
            valid_moves.select_nth_unstable_by(k_cand - 1, cmp);
            valid_moves[..k_cand].sort_unstable_by(cmp);
        } else {
            valid_moves[..k_cand].sort_unstable_by(cmp);
        }

        let slack = slack_mid;

        tgt_used.fill(0);
        for p in 0..num_parts_usize {
            let free = (challenge.max_part_size as i32 - nodes_in_part_host[p]).max(0) as usize;
            tgt_quota[p] = std::cmp::max(1, free.saturating_add(slack));
        }

        sorted_move_nodes.clear();
        sorted_move_parts.clear();
        for &(node, key) in valid_moves[..k_cand].iter() {
            if sorted_move_nodes.len() >= k_base {
                break;
            }
            let tgt = (key & 63) as usize;
            if tgt < num_parts_usize && tgt_used[tgt] < tgt_quota[tgt] {
                tgt_used[tgt] += 1;
                sorted_move_nodes.push(node as i32);
                sorted_move_parts.push(tgt as i32);
            }
        }
        if sorted_move_nodes.is_empty() {
            let take = std::cmp::min(k_base, k_cand);
            sorted_move_nodes.extend(valid_moves[..take].iter().map(|(n, _)| *n as i32));
            sorted_move_parts.extend(valid_moves[..take].iter().map(|(_, key)| (key & 63) as i32));
        }

        let moves_executed = simulate_execute_moves(
            &mut partition_host_refine,
            &mut nodes_in_part_host,
            &sorted_move_nodes,
            &sorted_move_parts,
        );

        if moves_executed > 0 {
            stream.memcpy_htod(&partition_host_refine, &mut d_partition)?;
            stream.memcpy_htod(&nodes_in_part_host, &mut d_nodes_in_part)?;
        }
        if moves_executed == 0 {
            break;
        }
    }
    }
    retain_global_incumbent!();
    if exact_enabled && exact_loop_kernel.is_some() {
        fm_polish_pass!(512i32)?;
        retain_global_incumbent!();
    }
    unsafe {
        stream
            .launch_builder(&balance_kernel)
            .arg(&(challenge.num_nodes as i32))
            .arg(&(challenge.num_parts as i32))
            .arg(&1i32)
            .arg(&(challenge.max_part_size as i32))
            .arg(&mut d_partition)
            .arg(&mut d_nodes_in_part)
            .launch(one_thread_cfg.clone())?;
    }
    stream.memcpy_dtoh(&d_partition, &mut partition_host_refine)?;
    stream.memcpy_dtoh(&d_nodes_in_part, &mut nodes_in_part_host)?;

    let post_balance_rounds = hyperparameters
        .as_ref()
        .and_then(|p| p.get("post_refinement").and_then(|v| v.as_i64()))
        .map(|v| v.clamp(0, 128) as usize)
        .unwrap_or(base_post_balance);

    for _ in 0..post_balance_rounds {
        unsafe {
            stream
                .launch_builder(&precompute_edge_flags_kernel)
                .arg(&(challenge.num_hyperedges as i32))
                .arg(&(challenge.num_nodes as i32))
                .arg(&challenge.d_hyperedge_nodes)
                .arg(&challenge.d_hyperedge_offsets)
                .arg(&d_partition)
                .arg(&mut d_edge_flags_all)
                .arg(&mut d_edge_flags_double)
                .launch(hedge_cfg.clone())?;
        }
        launch_compute_moves!(gfloor_off);

        stream.memcpy_dtoh(&d_move_priorities, &mut move_keys_host)?;
        valid_moves.clear();
        let mut rng_state = 55667788u64;
        for (node, &key) in move_keys_host.iter().enumerate() {
            if key as u32 != 0x80000000 {
                let gain = key >> 16;
                if gain > 0 {
                    valid_moves.push((node, key));
                } else if gain == 0 {
                    rng_state = rng_state.wrapping_mul(6364136223846793005u64).wrapping_add(1);
                    if (rng_state % 20) == 0 {
                        let new_key = (0 << 16) | (key & 0xFFFF);
                        valid_moves.push((node, new_key));
                    }
                }
            }
        }
        if valid_moves.is_empty() {
            break;
        }

        let cmp = |a: &(usize, i32), b: &(usize, i32)| b.1.cmp(&a.1).then(a.0.cmp(&b.0));
        let mut k_base = valid_moves.len();
        let adaptive_limit = move_limit / 2;
        if k_base > adaptive_limit {
            k_base = adaptive_limit;
        }

        let post_extra = extra_window / 3;
        let k_cand = std::cmp::min(valid_moves.len(), k_base.saturating_add(post_extra));

        if k_cand > 1 {
            valid_moves.select_nth_unstable_by(k_cand - 1, cmp);
            valid_moves[..k_cand].sort_unstable_by(cmp);
        } else {
            valid_moves[..k_cand].sort_unstable_by(cmp);
        }

        let slack = slack_mid;

        tgt_used.fill(0);
        for p in 0..num_parts_usize {
            let free = (challenge.max_part_size as i32 - nodes_in_part_host[p]).max(0) as usize;
            tgt_quota[p] = std::cmp::max(1, free.saturating_add(slack));
        }

        sorted_move_nodes.clear();
        sorted_move_parts.clear();
        for &(node, key) in valid_moves[..k_cand].iter() {
            if sorted_move_nodes.len() >= k_base {
                break;
            }
            let tgt = (key & 63) as usize;
            if tgt < num_parts_usize && tgt_used[tgt] < tgt_quota[tgt] {
                tgt_used[tgt] += 1;
                sorted_move_nodes.push(node as i32);
                sorted_move_parts.push(tgt as i32);
            }
        }
        if sorted_move_nodes.is_empty() {
            let take = std::cmp::min(k_base, k_cand);
            sorted_move_nodes.extend(valid_moves[..take].iter().map(|(n, _)| *n as i32));
            sorted_move_parts.extend(valid_moves[..take].iter().map(|(_, key)| (key & 63) as i32));
        }

        let mut moves_executed = simulate_execute_moves(
            &mut partition_host_refine,
            &mut nodes_in_part_host,
            &sorted_move_nodes,
            &sorted_move_parts,
        );

        if moves_executed > 0 {
            stream.memcpy_htod(&partition_host_refine, &mut d_partition)?;
            stream.memcpy_htod(&nodes_in_part_host, &mut d_nodes_in_part)?;
        }

        if moves_executed == 0 && k_cand > k_base {
            sorted_move_nodes.clear();
            sorted_move_parts.clear();
            let tail = &valid_moves[k_base..k_cand];
            let take = std::cmp::min(tail.len(), k_base);
            sorted_move_nodes.extend(tail.iter().take(take).map(|(n, _)| *n as i32));
            sorted_move_parts.extend(tail.iter().take(take).map(|(_, key)| (key & 63) as i32));

            if !sorted_move_nodes.is_empty() {
                moves_executed = simulate_execute_moves(
                    &mut partition_host_refine,
                    &mut nodes_in_part_host,
                    &sorted_move_nodes,
                    &sorted_move_parts,
                );
                if moves_executed > 0 {
                    stream.memcpy_htod(&partition_host_refine, &mut d_partition)?;
                    stream.memcpy_htod(&nodes_in_part_host, &mut d_nodes_in_part)?;
                }
            }
        }

        let _ = (moves_executed, total_moves_executed, total_perturbations);
        if moves_executed == 0 {
            break;
        }
    }

    retain_global_incumbent!();

    do_swap_phase!(
        &mut d_partition, &mut d_nodes_in_part,
        &mut d_edge_flags_all, &mut d_edge_flags_double,
        &mut d_swap_gains, &mut swap_gains_host,
        &mut partition_host_swap, &mut partition_mut_swap,
        &mut part_to_part, &mut used_ba_buf,
        10, neg_gain_thresh, scan_limit_swap, true
    )?;
    retain_global_incumbent!();

    {
        unsafe {
            stream
                .launch_builder(&compute_connectivity_kernel)
                .arg(&(challenge.num_hyperedges as i32))
                .arg(&challenge.d_hyperedge_nodes)
                .arg(&challenge.d_hyperedge_offsets)
                .arg(&d_partition)
                .arg(&mut d_connectivity)
                .launch(hedge_cfg.clone())?;
        }
        let conn_vec_final = stream.memcpy_dtov(&d_connectivity)?;
        high_hedge_ids_host = build_high_hedge_ids(&conn_vec_final, num_high_hedges);
        perturb_guided_device!();
        if exact_enabled && exact_loop_kernel.is_some() {
            launch_exact_budget!(0i32, 30i32, 0u64, 30i32, 30i32, 0i32)?;
        }
        retain_global_incumbent!();
    }

    do_ejection_phase!()?;
    retain_global_incumbent!();

    if exact_enabled && exact_loop_kernel.is_some() {
        fm_polish_pass!(256i32)?;
        retain_global_incumbent!();
    }

    let mut partition = stream.memcpy_dtov(&d_partition)?;
    let repaired_sizes = repair_part_bounds(&mut partition);
    stream.memcpy_htod(&partition, &mut d_partition)?;
    stream.memcpy_htod(&repaired_sizes, &mut d_nodes_in_part)?;
    let partition_u32: Vec<u32> = partition.iter().map(|&x| x as u32).collect();

    save_solution(&Solution {
        partition: partition_u32.clone(),
    })?;

    if dbg_on { eprintln!("DBG pre-host cut {} t={}ms", host_km1(&hedge_offsets_host, &hyperedge_nodes_host, &partition), t_solve.elapsed().as_millis()); }
    let mut partition_u32 = partition_u32;
    let hp_i64 = |name: &str, def: i64| -> i64 {
        hyperparameters
            .as_ref()
            .and_then(|p| p.get(name).and_then(|v| v.as_i64()))
            .unwrap_or(def)
    };
    if hp_i64("href", 0) != 0 {
        let fuel_at_start = super::fuel_remaining();
        let fuel_reserve: u64 = hp_i64("hfuel_reserve", 5_000_000_000).max(0) as u64;
        let fuel_budget: u64 = hp_i64("hfuel_budget", 0).max(0) as u64;
        let budget_ok = move || -> bool {
            let f = super::fuel_remaining();
            if fuel_at_start == 0 {
                return true;
            }
            if f <= fuel_reserve {
                return false;
            }
            if fuel_budget > 0 && fuel_at_start.saturating_sub(f) >= fuel_budget {
                return false;
            }
            true
        };
        let params = super::hrefine::Params {
            fm_rounds: hp_i64("hfm_rounds", 4).clamp(1, 500) as usize,
            fm_noimprove: hp_i64("hfm_noimprove", 12).clamp(1, 5000) as usize,
            fm_deficit: hp_i64("hfm_deficit", 3).clamp(0, 1_000_000) as i32,
            fm_max_steps: hp_i64("hfm_steps", 400).clamp(1, 100_000) as usize,
            fm_seeds: hp_i64("hfm_seeds", 20).clamp(1, 10_000) as usize,
            fm_touch_cap: hp_i64("hfm_touch", 48).clamp(2, 100_000) as usize,
            hcm_max_size: hp_i64("hcm_size", 24).clamp(2, 100_000) as usize,
            hcm_max_pins: hp_i64("hcm_pins", 3).clamp(1, 64) as u32,
            passes: hp_i64("hpasses", 1).clamp(1, 100) as usize,
            ils_iters: hp_i64("hils", 0).clamp(0, 100_000) as usize,
            ils_strength: hp_i64("hils_strength", 24).clamp(1, 1_000_000) as usize,
            flow: hp_i64("hflow", 0) != 0,
            flow_rounds: hp_i64("hflow_rounds", 3).clamp(1, 100) as usize,
            flow_params: super::hflow::FlowParams {
                alpha: hp_i64("hflow_alpha", 4).clamp(1, 64) as u32,
                max_region: hp_i64("hflow_region", 96).clamp(1, 100_000) as usize,
                edge_cap: hp_i64("hflow_ecap", 48).clamp(2, 100_000) as usize,
                min_shared: hp_i64("hflow_min", 3).clamp(1, 1_000_000) as usize,
            },
            flow_in_cycles: hp_i64("hflow_cycles", 0) != 0,
            vcycles: hp_i64("hvcycles", 1).clamp(0, 1000) as usize,
            ml_levels: hp_i64("hml_levels", 3).clamp(1, 20) as usize,
            ml_max_cluster: hp_i64("hml_cluster", 0).clamp(0, 100_000) as u32,
            ml_patience: hp_i64("hml_patience", 2).clamp(1, 1000) as usize,
            ml_fine_full: hp_i64("hml_fine_full", 0) != 0,
            ml_coarse_full: hp_i64("hml_coarse_full", 1) != 0,
            jet_rounds: hp_i64("hjet", 0).clamp(0, 10_000) as usize,
            jet_tolerance: hp_i64("hjet_tol", 6).clamp(1, 10_000) as usize,
            jet_neg_pct: hp_i64("hjet_c", 25).clamp(0, 100) as u32,
            jet_min_gain: hp_i64("hjet_min", 0).clamp(-1_000_000, 1_000_000) as i32,
            jet_stages: hp_i64("hjet_stage", 3).clamp(0, 3) as u32,
            jet_slack: hp_i64("hjet_slack", -1).clamp(-1, 1_000_000) as i32,
            seed: 0x5EED_5EED_1234_ABCDu64
                ^ u64::from_le_bytes([
                    challenge.seed[0], challenge.seed[1], challenge.seed[2], challenge.seed[3],
                    challenge.seed[4], challenge.seed[5], challenge.seed[6], challenge.seed[7],
                ]),
        };
        let he_off: Vec<u32> = hedge_offsets_host.iter().map(|&x| x as u32).collect();
        let he_nodes: Vec<u32> = hyperedge_nodes_host.iter().map(|&x| x as u32).collect();
        if hp_i64("precomb", 1) != 0 && !probe_pop.is_empty() {
            probe_pop.sort_by_key(|x| x.0);
            let np = hp_i64("pn", 8).clamp(0, 16) as usize;
            let tries = hp_i64("ptries", 2).clamp(1, 8) as usize;
            let mut cur = partition_u32.clone();
            for (j, (_, other)) in probe_pop.iter().take(np).enumerate() {
                if !budget_ok() { break; }
                if let Some(child) = super::hrefine::recombine(
                    challenge.num_nodes as usize, challenge.num_hyperedges as usize, challenge.num_parts as usize,
                    &he_off, &he_nodes, challenge.max_part_size, &cur, other, 0xBADC0DE + j as u64, tries, &budget_ok,
                ) {
                    cur = child;
                }
            }
            let mut sz = vec![0u32; challenge.num_parts as usize];
            let mut okp = cur.len() == challenge.num_nodes as usize;
            for &p in cur.iter() { if (p as usize) < sz.len() { sz[p as usize] += 1; } else { okp = false; } }
            okp = okp && sz.iter().all(|&s| s >= 1 && s <= challenge.max_part_size);
            if okp {
                partition_u32 = cur;
                save_solution(&Solution { partition: partition_u32.clone() })?;
            }
        }
        let rep = super::hrefine::improve(
            challenge.num_nodes as usize,
            challenge.num_hyperedges as usize,
            challenge.num_parts as usize,
            he_off,
            he_nodes,
            challenge.max_part_size,
            &mut partition_u32,
            &params,
            &budget_ok,
        );
        if dbg_on { eprintln!("DBG host-stage {} -> {} t={}ms", rep.before, rep.after, t_solve.elapsed().as_millis()); }
        let mut sizes = vec![0u32; challenge.num_parts as usize];
        let mut ok = partition_u32.len() == challenge.num_nodes as usize;
        for &p in partition_u32.iter() {
            if (p as usize) < sizes.len() { sizes[p as usize] += 1; } else { ok = false; }
        }
        ok = ok && sizes.iter().all(|&s| s >= 1 && s <= challenge.max_part_size);
        if ok && rep.after < rep.before {
            save_solution(&Solution {
                partition: partition_u32,
            })?;
        }
    }

    Ok(())
}

const FF_LANES: [usize; 6] = [1, 2, 4, 8, 16, 32];

#[inline]
fn ff_class_of(sz: i32) -> usize {
    if sz <= 4 {
        0
    } else if sz <= 8 {
        1
    } else if sz <= 16 {
        2
    } else if sz <= 32 {
        3
    } else if sz <= 64 {
        4
    } else {
        5
    }
}

fn ff_build_slots(units: &[(i32, i32, i32)], warps: usize) -> (Vec<i32>, i32) {
    let mut by_class: Vec<Vec<(i32, i32, i32)>> = (0..6).map(|_| Vec::new()).collect();
    for &(id, st, sz) in units.iter() {
        by_class[ff_class_of(sz)].push((id, st, sz));
    }
    let mut light: Vec<(usize, usize)> = Vec::new();
    let mut heavy: Vec<(usize, usize)> = Vec::new();
    for c in (0..6).rev() {
        let n = by_class[c].len();
        if n == 0 {
            continue;
        }
        let per_task = 32 / FF_LANES[c];
        let ntask = (n + per_task - 1) / per_task;
        for t in 0..ntask {
            if c == 0 {
                light.push((c, t * per_task));
            } else {
                heavy.push((c, t * per_task));
            }
        }
    }
    let n_tasks = light.len() + heavy.len();
    let extra = if n_tasks > warps { n_tasks - warps } else { 0 };
    let mut order: Vec<(usize, usize)> = Vec::with_capacity(n_tasks);
    if extra > 0 && light.len() >= 2 * extra {
        let head = light.len() - extra;
        order.extend_from_slice(&light[head..]);
        order.extend_from_slice(&heavy);
        order.extend_from_slice(&light[..head]);
    } else {
        order.extend_from_slice(&heavy);
        order.extend_from_slice(&light);
    }
    let mut slots: Vec<i32> = Vec::with_capacity(n_tasks * 32 * 4);
    for &(c, first) in order.iter() {
        let n = by_class[c].len();
        for l in 0..32usize {
            let k = first + (l >> c);
            let (id, st, sz) = by_class[c][std::cmp::min(k, n - 1)];
            slots.push(id);
            slots.push(st);
            slots.push(sz);
            slots.push(c as i32);
        }
    }
    (slots, n_tasks as i32)
}

pub struct RaceShared<'a> {
    pub challenge: &'a Challenge,
    pub kernel: &'a cudarc::driver::CudaFunction,
    pub lcg: &'a cudarc::driver::CudaSlice<u64>,
    pub count_meta: &'a cudarc::driver::CudaSlice<u32>,
    pub mv_slots: &'a cudarc::driver::CudaSlice<i32>,
    pub fe_slots: &'a cudarc::driver::CudaSlice<i32>,
    pub fe_giant: &'a cudarc::driver::CudaSlice<i32>,
    pub n_mv_tasks: i32,
    pub n_fe_tasks: i32,
    pub n_fe_giant: i32,
    pub count_words: usize,
    pub grid: u32,
    pub block: u32,
    pub ntiles_arg: i32,
    pub limit: i32,
    pub schedule_end: i32,
    pub schedule_exp: i32,
    pub perturb_end: i32,
    pub prob_den_base: u64,
    pub batch_rounds: u64,
    pub arg_ml: i32,
    pub slack: [i32; 3],
    pub tabu: [i32; 3],
    pub sync_every: i32,
    pub resample_pct: usize,
}

struct Rep {
    stream: Arc<CudaStream>,
    part: cudarc::driver::CudaSlice<i32>,
    nip: cudarc::driver::CudaSlice<i32>,
    flags: cudarc::driver::CudaSlice<u64>,
    prio: cudarc::driver::CudaSlice<i32>,
    barrier: cudarc::driver::CudaSlice<u32>,
    tabu: cudarc::driver::CudaSlice<i32>,
    mark: cudarc::driver::CudaSlice<i32>,
    maxg: cudarc::driver::CudaSlice<i32>,
    elig: cudarc::driver::CudaSlice<i32>,
    tile: cudarc::driver::CudaSlice<i32>,
    cand: cudarc::driver::CudaSlice<i32>,
    bkeys: cudarc::driver::CudaSlice<u64>,
    bcnt: cudarc::driver::CudaSlice<i32>,
    sel: cudarc::driver::CudaSlice<u64>,
    ord: cudarc::driver::CudaSlice<i32>,
    ctrl: cudarc::driver::CudaSlice<i32>,
    pcnt: cudarc::driver::CudaSlice<i32>,
    cepoch: cudarc::driver::CudaSlice<i32>,
    clist: cudarc::driver::CudaSlice<i32>,
    sold: cudarc::driver::CudaSlice<i32>,
    pdata: cudarc::driver::CudaSlice<i32>,
    pev: cudarc::driver::CudaSlice<u64>,
    done: i32,
    stag: i32,
    zstreak: i32,
    fused: u32,
    off: u64,
    finished: bool,
}

pub fn host_km1(he_off: &[i32], he_nodes: &[i32], part: &[i32]) -> i64 {
    let mut cut = 0i64;
    for e in 0..he_off.len() - 1 {
        let mut mask = 0u64;
        for i in he_off[e]..he_off[e + 1] {
            mask |= 1u64 << (part[he_nodes[i as usize] as usize] as u32 & 63);
        }
        cut += mask.count_ones() as i64 - 1;
    }
    cut
}

pub fn parallel_race(
    parent: &Arc<CudaStream>,
    sh: &RaceShared,
    starts: &[Vec<i32>],
    offsets: &[u64],
    perturb: &dyn Fn(&mut [i32], &mut [i32], i32, u64),
) -> anyhow::Result<Vec<Vec<i32>>> {
    let ch = sh.challenge;
    let ch_off: Vec<i32> = parent.memcpy_dtov(&ch.d_hyperedge_offsets)?;
    let ch_nodes: Vec<i32> = parent.memcpy_dtov(&ch.d_hyperedge_nodes)?;
    let nn = ch.num_nodes as usize;
    let nh = ch.num_hyperedges as usize;
    let g = sh.grid as usize;
    let mut reps: Vec<Rep> = Vec::new();
    for (i, st) in starts.iter().enumerate() {
        let s = parent.fork()?;
        let mut sizes = vec![0i32; ch.num_parts as usize];
        for &p in st.iter() {
            sizes[p as usize] += 1;
        }
        let part = s.memcpy_stod(st)?;
        let nip = s.memcpy_stod(&sizes)?;
        let r = Rep {
            part,
            nip,
            flags: s.alloc_zeros::<u64>(2 * nh)?,
            prio: s.alloc_zeros::<i32>(nn)?,
            barrier: s.alloc_zeros::<u32>(1)?,
            tabu: s.alloc_zeros::<i32>(nn)?,
            mark: s.alloc_zeros::<i32>(2 * nn + 8)?,
            maxg: s.alloc_zeros::<i32>(1)?,
            elig: s.alloc_zeros::<i32>(g.max(sh.ntiles_arg as usize).max(1))?,
            tile: s.alloc_zeros::<i32>(g.max(sh.ntiles_arg as usize).max(1))?,
            cand: s.alloc_zeros::<i32>(1 + 2 * nn)?,
            bkeys: s.alloc_zeros::<u64>((64 * 4096).max(nn))?,
            bcnt: s.alloc_zeros::<i32>(128)?,
            sel: s.alloc_zeros::<u64>(nn)?,
            ord: s.alloc_zeros::<i32>(nn)?,
            ctrl: s.alloc_zeros::<i32>(32)?,
            pcnt: s.alloc_zeros::<i32>(sh.count_words.max(1))?,
            cepoch: s.alloc_zeros::<i32>(nh.max(nn))?,
            clist: s.alloc_zeros::<i32>((1 + nh).max(2 * g + 2))?,
            sold: s.alloc_zeros::<i32>(nn)?,
            pdata: s.alloc_zeros::<i32>(577)?,
            pev: s.alloc_zeros::<u64>(1024)?,
            stream: s,
            done: 0,
            stag: 0,
            zstreak: 0,
            fused: 0,
            off: offsets[i],
            finished: false,
        };
        reps.push(r);
    }
    let zero_i = 0i32;
    let dz = parent.alloc_zeros::<u8>(8)?;
    let bonus = 1i32;
    let run_stop = 0i32;
    let arg_nh = nh as i32;
    let arg_cw = sh.count_words as i32;
    let nnode = ch.num_nodes as i32;
    let nparts = ch.num_parts as i32;
    let maxps = ch.max_part_size as i32;
    let slack = sh.slack;
    let tabu = sh.tabu;
    let step = if sh.sync_every > 0 { sh.sync_every } else { sh.limit };
    let mut target = step.min(sh.limit);
    loop {
        loop {
            let mut any = false;
            for r in reps.iter_mut() {
                if r.finished || r.done >= target {
                    continue;
                }
                any = true;
                let base = r.fused.wrapping_mul(sh.grid);
                let round0 = r.done;
                let stream = r.stream.clone();
                unsafe {
                    stream
                        .launch_builder(sh.kernel)
                        .arg(&nnode)
                        .arg(&nparts)
                        .arg(&maxps)
                        .arg(&ch.d_hyperedge_nodes)
                        .arg(&ch.d_node_hyperedges)
                        .arg(&mut r.part)
                        .arg(&mut r.nip)
                        .arg(sh.fe_slots)
                        .arg(&sh.n_fe_tasks)
                        .arg(sh.fe_giant)
                        .arg(&sh.n_fe_giant)
                        .arg(sh.mv_slots)
                        .arg(&sh.n_mv_tasks)
                        .arg(&mut r.flags)
                        .arg(&mut r.prio)
                        .arg(&mut r.barrier)
                        .arg(&base)
                        .arg(&mut r.tabu)
                        .arg(&r.mark)
                        .arg(&zero_i)
                        .arg(&zero_i)
                        .arg(&zero_i)
                        .arg(&zero_i)
                        .arg(&round0)
                        .arg(&r.off)
                        .arg(&sh.batch_rounds)
                        .arg(&sh.prob_den_base)
                        .arg(&mut r.maxg)
                        .arg(&mut r.elig)
                        .arg(&mut r.tile)
                        .arg(&sh.ntiles_arg)
                        .arg(&mut r.cand)
                        .arg(&target)
                        .arg(&sh.schedule_end)
                        .arg(&sh.schedule_exp)
                        .arg(&sh.arg_ml)
                        .arg(&slack[0])
                        .arg(&slack[1])
                        .arg(&slack[2])
                        .arg(&tabu[0])
                        .arg(&tabu[1])
                        .arg(&tabu[2])
                        .arg(&sh.perturb_end)
                        .arg(&run_stop)
                        .arg(&r.stag)
                        .arg(&r.zstreak)
                        .arg(&mut r.bkeys)
                        .arg(&mut r.bcnt)
                        .arg(&mut r.sel)
                        .arg(&mut r.ord)
                        .arg(&mut r.ctrl)
                        .arg(sh.lcg)
                        .arg(&ch.d_node_offsets)
                        .arg(&ch.d_hyperedge_offsets)
                        .arg(&arg_nh)
                        .arg(&mut r.pcnt)
                        .arg(&mut r.cepoch)
                        .arg(&mut r.clist)
                        .arg(&mut r.sold)
                        .arg(&mut r.pdata)
                        .arg(&mut r.pev)
                        .arg(sh.count_meta)
                        .arg(&arg_cw)
                        .arg(&bonus)
.arg(&dz)
.arg(&zero_i)
                        .launch(LaunchConfig {
                            grid_dim: (sh.grid, 1, 1),
                            block_dim: (sh.block, 1, 1),
                            shared_mem_bytes: 0,
                        })?;
                }
            }
            if !any {
                break;
            }
            for r in reps.iter_mut() {
                if r.finished || r.done >= target {
                    continue;
                }
                let mut c = [0i32; 32];
                r.stream.memcpy_dtoh(&r.ctrl, &mut c)?;
                let reason = c[0];
                let completed = c[1];
                if completed < 0 || completed > target - r.done || c[2] < 0 || reason < 0 || reason > 4 {
                    anyhow::bail!("Invalid replica control record");
                }
                r.fused = r.fused.wrapping_add(c[2] as u32);
                r.done += completed;
                r.stag = c[4];
                r.zstreak = c[5];
                if completed == 0 {
                    r.finished = true;
                    continue;
                }
                if r.done >= target {
                    continue;
                }
                if reason == 2 {
                    let mut p = vec![0i32; nn];
                    let mut z = vec![0i32; ch.num_parts as usize];
                    r.stream.memcpy_dtoh(&r.part, &mut p)?;
                    r.stream.memcpy_dtoh(&r.nip, &mut z)?;
                    perturb(&mut p, &mut z, 3, 987654321u64 + (r.done.saturating_sub(1) as u64) * 123456789u64 + r.off);
                    r.stream.memcpy_htod(&p, &mut r.part)?;
                    r.stream.memcpy_htod(&z, &mut r.nip)?;
                    r.stag = 0;
                    r.zstreak = 0;
                    continue;
                }
                if reason != 0 {
                    r.finished = true;
                }
            }
        }
        if target >= sh.limit || reps.iter().all(|r| r.finished) {
            break;
        }
        if sh.sync_every > 0 && sh.resample_pct > 0 && reps.len() > 1 {
            let mut parts: Vec<Vec<i32>> = Vec::new();
            let mut cuts: Vec<i64> = Vec::new();
            for r in reps.iter() {
                let mut p = vec![0i32; nn];
                r.stream.memcpy_dtoh(&r.part, &mut p)?;
                cuts.push(host_km1(&ch_off, &ch_nodes, &p));
                parts.push(p);
            }
            let mut order: Vec<usize> = (0..reps.len()).collect();
            order.sort_by_key(|&i| cuts[i]);
            let nrep = ((reps.len() * sh.resample_pct + 99) / 100).min(reps.len() - 1);
            let ntop = (reps.len() - nrep).max(1);
            for q in 0..nrep {
                let dst = order[reps.len() - 1 - q];
                let src = order[q % ntop];
                if cuts[src] < cuts[dst] {
                    let mut sz = vec![0i32; ch.num_parts as usize];
                    for &p in parts[src].iter() {
                        sz[p as usize] += 1;
                    }
                    let r = &mut reps[dst];
                    r.stream.memcpy_htod(&parts[src], &mut r.part)?;
                    r.stream.memcpy_htod(&sz, &mut r.nip)?;
                    r.stag = 0;
                    r.zstreak = 0;
                }
            }
        }
        target = (target + step).min(sh.limit);
    }
    let mut out = Vec::new();
    for r in reps.iter() {
        let mut p = vec![0i32; nn];
        r.stream.memcpy_dtoh(&r.part, &mut p)?;
        out.push(p);
    }
    Ok(out)
}

pub fn solve_multi(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> anyhow::Result<()>,
    hyperparameters: &Option<Map<String, Value>>,
    module: Arc<CudaModule>,
    stream: Arc<CudaStream>,
    prop: &cudaDeviceProp,
    chains: usize,
) -> anyhow::Result<()> {
    stream.synchronize()?;
    let gcap = hyperparameters
        .as_ref()
        .and_then(|p| p.get("chain_grid").and_then(|v| v.as_u64()))
        .unwrap_or(8)
        .max(1);
    let mut results: Vec<anyhow::Result<Option<Vec<u32>>>> = Vec::with_capacity(chains);
    for i in 0..chains {
        let st = stream.fork()?;
        let mut hp: Map<String, Value> = hyperparameters.clone().unwrap_or_default();
        hp.insert("exact_grid_cap".to_string(), Value::from(gcap));
        hp.insert("seed".to_string(), Value::from(i as u64));
        hp.insert("chains".to_string(), Value::from(1u64));
        let hpo = Some(hp);
        let slot: std::cell::RefCell<Option<Vec<u32>>> = std::cell::RefCell::new(None);
        let cb = |sol: &Solution| -> anyhow::Result<()> {
            *slot.borrow_mut() = Some(sol.partition.clone());
            Ok(())
        };
        let outcome = (|| {
            solve(challenge, &cb, &hpo, module.clone(), st.clone(), prop)?;
            st.synchronize()?;
            Ok(slot.borrow().clone())
        })();
        results.push(outcome);
    }
    let he_off: Vec<i32> = stream.memcpy_dtov(&challenge.d_hyperedge_offsets)?;
    let he_nodes: Vec<i32> = stream.memcpy_dtov(&challenge.d_hyperedge_nodes)?;
    let cap = challenge.max_part_size as i32;
    let mut best: Option<(i64, Vec<u32>)> = None;
    for r in results.into_iter() {
        if let Ok(Some(p)) = r {
            let pi: Vec<i32> = p.iter().map(|&x| x as i32).collect();
            let mut sz = vec![0i32; challenge.num_parts as usize];
            let mut ok = pi.len() == challenge.num_nodes as usize;
            if ok {
                for &x in pi.iter() {
                    if x < 0 || x as usize >= sz.len() { ok = false; break; }
                    sz[x as usize] += 1;
                }
            }
            if !ok || sz.iter().any(|&s| s < 1 || s > cap) { continue; }
            let c = host_km1(&he_off, &he_nodes, &pi);
            if best.as_ref().map_or(true, |b| c < b.0) { best = Some((c, p)); }
        }
    }
    if let Some((_, p)) = best {
        save_solution(&Solution { partition: p })?;
    }
    Ok(())
}
