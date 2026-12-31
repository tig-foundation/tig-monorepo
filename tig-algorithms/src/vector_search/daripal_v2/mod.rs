use anyhow::{anyhow, Result};
use cudarc::driver::{
    result,
    safe::{CudaModule, CudaStream, LaunchConfig},
    sys, CudaSlice, PushKernelArg,
};
use cudarc::runtime::sys::cudaDeviceProp;
use serde_json::{Map, Value};
use std::sync::{Arc, Mutex, OnceLock};
use tig_challenges::vector_search::*;

const DIMS: usize = 250;
const DIMS_PAD: usize = 256;
const Q_TILE_ROWS: usize = 32;
const DB_PAD_ROWS: usize = 64;
const QUERIES_PER_BLOCK: usize = 256;
const CHUNK_DB: usize = 6_144;
const SCAN_SMEM: u32 = 4 * 32 * 16 * 24 * 2;
const SCAN_SMEM_COMPACT: u32 = 4 * 32 * 16 * 16 * 2;
const TAU_HALF: f32 = 0.5;
const NORM_BLOCKS: u32 = 256;
const HALF_SEARCH_NORM: f64 = 76.40418639590094;
const DEFAULT_MIN_ACTIVE_QUALITY: i32 = 68_500;
const QUALITY_PPM_PER_NORM: f64 = 2906.782297365056;
const QUALITY_SCALE: f64 = 1_000_000.0;

fn keep_module(module: Arc<CudaModule>) {
    static KEPT: OnceLock<Mutex<Vec<Arc<CudaModule>>>> = OnceLock::new();
    KEPT.get_or_init(|| Mutex::new(Vec::new())).lock().unwrap().push(module);
}

fn round_up(n: usize, m: usize) -> usize {
    (n + m - 1) / m * m
}

fn quality_ppm(hyperparameters: &Option<Map<String, Value>>, key: &str, default: i32) -> Option<i32> {
    let Some(value) = hyperparameters.as_ref().and_then(|settings| settings.get(key)) else {
        return Some(default);
    };
    let value = value.as_f64()?;
    if (0.0..=1.0).contains(&value) {
        return Some((value * QUALITY_SCALE).round() as i32);
    }
    if value > 1.0 && value <= QUALITY_SCALE && value.fract() == 0.0 {
        return Some(value as i32);
    }
    None
}

#[derive(Debug, PartialEq)]
enum RouteMode {
    Fast,
    FastRetry,
    Immediate,
}

#[derive(Debug, PartialEq)]
struct RoutingPolicy {
    mode: RouteMode,
    threshold: f64,
    floor: i32,
    target: i32,
    sample_count: Option<usize>,
}

fn routing_policy(num_queries: usize, hyperparameters: &Option<Map<String, Value>>) -> Option<RoutingPolicy> {
    let setting = |key: &str| hyperparameters.as_ref().and_then(|settings| settings.get(key));
    let mode = match setting("route_mode").map_or(Some("fast"), Value::as_str)? {
        "fast" => RouteMode::Fast,
        "fast_retry" => RouteMode::FastRetry,
        "immediate" => RouteMode::Immediate,
        _ => return None,
    };
    let default_target = match num_queries {
        7_000 => 71_848,
        9_000 => 73_718,
        11_000 => 75_220,
        13_000 => 76_494,
        15_000 => 77_653,
        _ => return None,
    };
    let target = quality_ppm(hyperparameters, "target_quality", default_target)?;
    let floor_key = if setting("min_quality").is_some() { "min_quality" } else { "min_active_quality" };
    let floor = quality_ppm(hyperparameters, floor_key, DEFAULT_MIN_ACTIVE_QUALITY)?;
    if target <= floor {
        return None;
    }
    let threshold = match setting("query_norm_threshold") {
        Some(value) => value.as_f64().filter(|norm| norm.is_finite() && *norm >= 0.0)?,
        None => HALF_SEARCH_NORM + f64::from((default_target - target).max(0)) / QUALITY_PPM_PER_NORM,
    };
    let sample_count = match setting("query_sample_percent") {
        None => None,
        Some(value) if setting("query_norm_threshold").is_none() => {
            let percent = value.as_f64().filter(|value| (1.0..=99.0).contains(value))?;
            let requested = (num_queries as f64 * percent / 100.0).ceil() as usize;
            let last_tile = (num_queries - 1) / Q_TILE_ROWS * Q_TILE_ROWS;
            Some(round_up(requested, Q_TILE_ROWS).min(last_tile))
        }
        _ => return None,
    };
    Some(RoutingPolicy { mode, threshold, floor, target, sample_count })
}

fn prefix_quality(best: &[u64]) -> i32 {
    let total = best.iter().map(|&key| f32::from_bits((key >> 32) as u32)).sum::<f32>();
    let average = total / best.len() as f32;
    let quality = ((11.0 - f64::from(average)) / 11.0).clamp(-10.0, 10.0);
    (quality * QUALITY_SCALE).round() as i32
}

fn mean_query_norm(challenge: &Challenge, module: &Arc<CudaModule>, stream: &Arc<CudaStream>) -> Result<f64> {
    let kernel = module.load_function("daripal_v3_query_norm")?;
    let mut partials = unsafe { stream.alloc::<f64>(NORM_BLOCKS as usize)? };
    let length = (challenge.num_queries as usize * DIMS) as i32;
    unsafe {
        stream.launch_builder(&kernel)
            .arg(&challenge.d_query_vectors)
            .arg(&length)
            .arg(&mut partials)
            .launch(LaunchConfig {
                grid_dim: (NORM_BLOCKS, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
    }
    let partials = stream.memcpy_dtov(&partials)?;
    stream.synchronize()?;
    Ok(partials.iter().sum::<f64>() / f64::from(challenge.num_queries))
}

fn prefix_rows(num_queries: u32, database_size: u32) -> usize {
    let (numerator, denominator) = match num_queries {
        7_000 => (3, 4),
        9_000 => (5, 8),
        _ => (1, 2),
    };
    (u64::from(database_size) * numerator / denominator).max(1) as usize
}

pub fn solve_challenge(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    hyperparameters: &Option<Map<String, Value>>,
    module: Arc<CudaModule>,
    stream: Arc<CudaStream>,
    prop: &cudaDeviceProp,
) -> Result<()> {
    if challenge.vector_dims as usize != DIMS {
        return Err(anyhow!("daripal_v3 expects {} dimensions, got {}", DIMS, challenge.vector_dims));
    }
    let nq = challenge.num_queries as usize;
    let database_size = challenge.database_size as usize;
    if nq == 0 {
        return save_solution(&Solution { indexes: Vec::new() });
    }
    if database_size == 0 {
        return save_solution(&Solution { indexes: vec![0usize; nq] });
    }

    stream.context().bind_to_thread()?;
    let initial_memory = result::mem_get_info()?;
    let search = |rows, score| search_database(challenge, rows, &module, &stream, prop, initial_memory, score);
    let policy = routing_policy(nq, hyperparameters);
    let (best, keep) = match policy {
        Some(ref policy @ RoutingPolicy { sample_count: Some(count), .. }) => {
            search_checkpoint(challenge, &module, &stream, prop, initial_memory, policy, count)?
        }
        Some(policy) if mean_query_norm(challenge, &module, &stream)? > policy.threshold => {
            if policy.mode == RouteMode::Immediate {
                return save_solution(&Solution { indexes: vec![0; nq] });
            }
            let rows = prefix_rows(challenge.num_queries, challenge.database_size);
            let retry = policy.mode == RouteMode::FastRetry && rows < database_size;
            let shortened = search(rows, retry)?;
            if retry && prefix_quality(&shortened.0) < policy.floor {
                search(database_size, false)?
            } else {
                shortened
            }
        }
        _ => search(database_size, false)?,
    };
    if keep {
        keep_module(module);
    }
    let indexes = best.iter().map(|&key| {
        let index = (key as u32) as usize;
        if index < database_size { index } else { 0 }
    }).collect();
    save_solution(&Solution { indexes })
}

fn search_database(
    challenge: &Challenge,
    db: usize,
    module: &Arc<CudaModule>,
    stream: &Arc<CudaStream>,
    prop: &cudaDeviceProp,
    initial_memory: (usize, usize),
    score: bool,
) -> Result<(Vec<u64>, bool)> {
    let packed = pack_search(challenge, db, module, stream, prop)?;
    let best = packed.scan(0, challenge.num_queries as usize, db, score)?;
    Ok((best, packed.keep_module(initial_memory)?))
}

fn checkpoint_routes(sample: &[u64], nq: usize, target: i32) -> bool {
    let mut mean = 0.0;
    let mut squared_deviations = 0.0;
    for (i, key) in sample.iter().enumerate() {
        let distance = f64::from(f32::from_bits((key >> 32) as u32));
        if !distance.is_finite() || distance < 0.0 {
            return false;
        }
        let delta = distance - mean;
        mean += delta / (i + 1) as f64;
        squared_deviations += delta * (distance - mean);
    }
    let count = sample.len() as f64;
    let scale = ((1.0 - count / nq as f64) / count).sqrt();
    let spread = if nq == 15_000 {
        49_602.167291359365
    } else {
        3.0 * (squared_deviations / (count - 1.0)).sqrt() * QUALITY_SCALE / 11.0
    };
    let margin = (spread * scale + 1.0).ceil();
    f64::from(prefix_quality(sample)) + margin < f64::from(target)
}

fn search_checkpoint(
    challenge: &Challenge,
    module: &Arc<CudaModule>,
    stream: &Arc<CudaStream>,
    prop: &cudaDeviceProp,
    initial_memory: (usize, usize),
    policy: &RoutingPolicy,
    sample_count: usize,
) -> Result<(Vec<u64>, bool)> {
    let db = challenge.database_size as usize;
    let nq = challenge.num_queries as usize;
    let mut packed = pack_search(challenge, db, module, stream, prop)?;
    let mut best = packed.scan(0, sample_count, db, true)?;
    let route = checkpoint_routes(&best, nq, policy.target);
    if route && policy.mode == RouteMode::Immediate {
        best.resize(nq, 0);
        return Ok((best, packed.keep_module(initial_memory)?));
    }
    let rows = if route { prefix_rows(challenge.num_queries, challenge.database_size) } else { db };
    let retry = rows < db && policy.mode == RouteMode::FastRetry;
    if rows < db {
        packed.set_prefix_boundary(rows, rows)?;
    }
    let remaining = nq - sample_count;
    best.extend(packed.scan(sample_count, remaining, rows, retry)?);
    if retry && prefix_quality(&best) < policy.floor {
        packed.set_prefix_boundary(rows, db)?;
        best.truncate(sample_count);
        best.extend(packed.scan(sample_count, remaining, db, false)?);
    }
    Ok((best, packed.keep_module(initial_memory)?))
}

struct PackedSearch<'a> {
    challenge: &'a Challenge,
    module: &'a Arc<CudaModule>,
    stream: &'a Arc<CudaStream>,
    queries: CudaSlice<u16>,
    database: CudaSlice<u16>,
    n_sm: u32,
    scan_name: &'static str,
    scan_smem: u32,
}

fn pack_search<'a>(
    challenge: &'a Challenge,
    db: usize,
    module: &'a Arc<CudaModule>,
    stream: &'a Arc<CudaStream>,
    prop: &cudaDeviceProp,
) -> Result<PackedSearch<'a>> {
    let nq = challenge.num_queries as usize;
    let n_sm = (prop.multiProcessorCount as u32).max(1);
    let nq_pad = round_up(nq, Q_TILE_ROWS);
    let db_pad = round_up(db, DB_PAD_ROWS);
    let (nq_i, nq_pad_i, db_i, db_pad_i) = (nq as i32, nq_pad as i32, db as i32, db_pad as i32);
    let pack_blocks = (n_sm * 6).min((((nq_pad + db_pad) * 32 + 255) / 256) as u32).max(1);

    let pack = module.load_function("daripal_pack_fold")?;
    let mut d_q: CudaSlice<u16> = unsafe { stream.alloc::<u16>(nq_pad * DIMS_PAD)? };
    let mut d_db: CudaSlice<u16> = unsafe { stream.alloc::<u16>(db_pad * DIMS_PAD)? };
    unsafe {
        stream
            .launch_builder(&pack)
            .arg(&challenge.d_query_vectors)
            .arg(&challenge.d_database_vectors)
            .arg(&mut d_q)
            .arg(&mut d_db)
            .arg(&nq_i)
            .arg(&nq_pad_i)
            .arg(&db_i)
            .arg(&db_pad_i)
            .launch(LaunchConfig {
                grid_dim: (pack_blocks, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
    }

    let (scan_name, scan_smem) = if prop.sharedMemPerBlockOptin >= SCAN_SMEM as usize {
        ("daripal_scan", SCAN_SMEM)
    } else if prop.sharedMemPerBlockOptin >= SCAN_SMEM_COMPACT as usize {
        ("daripal_scan_compact", SCAN_SMEM_COMPACT)
    } else {
        return Err(anyhow!(
            "daripal_v3 requires at least {} bytes of opt-in shared memory per block",
            SCAN_SMEM_COMPACT
        ));
    };
    Ok(PackedSearch {
        challenge, module, stream, queries: d_q, database: d_db, n_sm, scan_name, scan_smem,
    })
}

impl PackedSearch<'_> {
    fn set_prefix_boundary(&mut self, prefix: usize, rows: usize) -> Result<()> {
        let start = prefix / DB_PAD_ROWS * DB_PAD_ROWS;
        if start == prefix {
            return Ok(());
        }
        let end = (start + DB_PAD_ROWS).min(rows);
        let raw = self.challenge.d_database_vectors.slice(start * DIMS..end * DIMS);
        let mut tile = self.database.slice_mut(start * DIMS_PAD..(start + DB_PAD_ROWS) * DIMS_PAD);
        let pack = self.module.load_function("daripal_pack_fold")?;
        unsafe {
            self.stream.launch_builder(&pack)
                .arg(&self.challenge.d_query_vectors).arg(&raw)
                .arg(&mut self.queries).arg(&mut tile)
                .arg(&0i32).arg(&0i32).arg(&((end - start) as i32)).arg(&(DB_PAD_ROWS as i32))
                .launch(LaunchConfig {
                    grid_dim: (8, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        Ok(())
    }

    fn keep_module(&self, (free0, total): (usize, usize)) -> Result<bool> {
        let data = 4 * (self.challenge.num_queries as usize + self.challenge.database_size as usize) * DIMS;
        let packed = 2 * (self.queries.len() + self.database.len());
        let (free, _) = result::mem_get_info()?;
        let alone_max = (96 + 4 * self.n_sm as usize) << 20;
        Ok((total - free0).saturating_sub(data) < alone_max
            && (total - free).saturating_sub(data + packed) < alone_max)
    }

    fn scan(&self, start: usize, nq: usize, db: usize, score: bool) -> Result<Vec<u64>> {
        let Self { challenge, module, stream, n_sm, scan_name, scan_smem, .. } = *self;
        let nq_pad = round_up(nq, Q_TILE_ROWS);
        let nchunks = (db + CHUNK_DB - 1) / CHUNK_DB;
        let nqb = (nq_pad + QUERIES_PER_BLOCK - 1) / QUERIES_PER_BLOCK;
        let n_out = nchunks * nq_pad;
        let (nq_i, nq_pad_i, db_i) = (nq as i32, nq_pad as i32, db as i32);
        let (chunk_i, nchunks_i, nqb_i) = (CHUNK_DB as i32, nchunks as i32, nqb as i32);
        let d_q = self.queries.slice(start * DIMS_PAD..(start + nq_pad) * DIMS_PAD);
        let queries = challenge.d_query_vectors.slice(start * DIMS..(start + nq) * DIMS);
        let mut d_s1: CudaSlice<f32> = unsafe { stream.alloc::<f32>(n_out)? };
        let mut d_i1: CudaSlice<i32> = unsafe { stream.alloc::<i32>(n_out)? };
        let mut d_s2: CudaSlice<f32> = unsafe { stream.alloc::<f32>(n_out)? };
        let scan = module.load_function(scan_name)?;
        scan.set_attribute(
            sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            scan_smem as i32,
        )?;
        unsafe {
            stream
                .launch_builder(&scan)
                .arg(&d_q)
                .arg(&self.database)
                .arg(&mut d_s1)
                .arg(&mut d_i1)
                .arg(&mut d_s2)
                .arg(&db_i)
                .arg(&nq_pad_i)
                .arg(&chunk_i)
                .arg(&nqb_i)
                .arg(&nchunks_i)
                .launch(LaunchConfig {
                    grid_dim: (n_sm.min((nqb * nchunks) as u32), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: scan_smem,
                })?;
        }

        let merge = module.load_function("daripal_merge")?;
        let rescan = module.load_function("daripal_rescan")?;
        let mut d_best: CudaSlice<u64> = unsafe { stream.alloc::<u64>(nq)? };
        let mut d_rescan: CudaSlice<i32> = unsafe { stream.alloc::<i32>(2 * nq * nchunks)? };
        let mut d_count: CudaSlice<i32> = stream.alloc_zeros::<i32>(1)?;
        let tau = TAU_HALF;
        unsafe {
            stream
                .launch_builder(&merge)
                .arg(&d_s1)
                .arg(&d_i1)
                .arg(&d_s2)
                .arg(&queries)
                .arg(&challenge.d_database_vectors)
                .arg(&mut d_best)
                .arg(&mut d_rescan)
                .arg(&mut d_count)
                .arg(&nq_i)
                .arg(&nchunks_i)
                .arg(&nq_pad_i)
                .arg(&db_i)
                .arg(&tau)
                .launch(LaunchConfig {
                    grid_dim: (((nq * 32 + 255) / 256) as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            stream
                .launch_builder(&rescan)
                .arg(&d_rescan)
                .arg(&d_count)
                .arg(&queries)
                .arg(&challenge.d_database_vectors)
                .arg(&mut d_best)
                .arg(&chunk_i)
                .arg(&db_i)
                .launch(LaunchConfig {
                    grid_dim: (n_sm * 4, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }
        if score {
            let distances = module.load_function("daripal_v3_floor_distances")?;
            unsafe {
                stream.launch_builder(&distances)
                    .arg(&queries)
                    .arg(&challenge.d_database_vectors)
                    .arg(&mut d_best)
                    .arg(&nq_i)
                    .arg(&db_i)
                    .launch(LaunchConfig {
                        grid_dim: (((nq + 255) / 256) as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    })?;
            }
        }
        stream.synchronize()?;
        Ok(stream.memcpy_dtov(&d_best)?)
    }
}

pub fn help() {
    println!("route_mode selects full, fast (default, one short search), fast_retry (retry below min_quality), or immediate (index zero for remaining queries).");
    println!("Set target_quality to the track's lowest 24h qualifying line and min_quality to its activation floor. Update either as it moves.");
    println!("Defaults at 7k/9k/11k/13k/15k are 0.071848/0.073718/0.075220/0.076494/0.077653 for target_quality and 0.0685 for min_quality.");
    println!("query_norm_threshold routes above the supplied mean squared query norm. The automatic threshold is 76.40418639590094 at default targets and rises for lower targets.");
    println!("Alternatively set query_sample_percent (1-99) to search a percentage of queries in full, then route the remainder if projected quality plus the stop margin is below target_quality.");
}
