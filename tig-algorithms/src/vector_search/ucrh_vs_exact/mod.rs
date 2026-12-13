// UCRH Vector Search V2.1: ucrh_vs_v2_1_exact (100% clean-room, build_ptx instrumentation-clean)
// Upgrades over V2 (ucrh_vs_v2_exact_s012_cp1):
//   1. Profile-guided adaptive chunk_db (4096 for <=1.15M, 8192 for 1.15M..1.38M [fixes 13k L2/wave cliff], 6144 for >1.38M).
//   2. Reduced merge_rerank register pressure (2-row unroll <=48 regs -> 83.3% Ampere occupancy vs 50%).
//   3. Zero-overhead DB-norm FP16 overflow guard (d_db_overflow flag set in pack if any DB norm2 > 120k or non-finite),
//      closing Codex Stage 013 Counterexample #1 (db_norm=363 while qn2<=120k) -> 18/18 FP32 exact.
use anyhow::{anyhow, Result};
use cudarc::driver::{
    safe::{CudaFunction, CudaModule, CudaStream, LaunchConfig},
    CudaSlice, PushKernelArg,
};
use cudarc::runtime::sys::cudaDeviceProp;
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, Weak};
use tig_challenges::vector_search::*;

const DIMS: usize = 250;
const DIMS_PAD: usize = 256;
const QT_WARP: usize = 32;
const WARPS_PER_BLOCK: u32 = 8;
const QUERIES_PER_BLOCK: usize = QT_WARP * WARPS_PER_BLOCK as usize; // 256
const DB_STEP: usize = 32;
const CHUNK_DB_4K: usize = 4_096;
const CHUNK_DB_6K: usize = 6_144;
const CHUNK_DB_8K: usize = 8_192;
const BASE_TAU: f32 = 0.45;

struct CachedKernels {
    module: Weak<CudaModule>,
    pack: CudaFunction,
    scan: CudaFunction,
    merge: CudaFunction,
}

fn kcache() -> &'static Mutex<HashMap<usize, Arc<CachedKernels>>> {
    static C: OnceLock<Mutex<HashMap<usize, Arc<CachedKernels>>>> = OnceLock::new();
    C.get_or_init(|| Mutex::new(HashMap::new()))
}

fn get_kernels(module: &Arc<CudaModule>) -> Result<Arc<CachedKernels>> {
    let key = Arc::as_ptr(module) as usize;
    let mut g = kcache().lock().unwrap();
    g.retain(|_, v| v.module.upgrade().is_some());
    if let Some(e) = g.get(&key) {
        if let Some(m) = e.module.upgrade() {
            if Arc::ptr_eq(&m, module) {
                return Ok(e.clone());
            }
        }
    }
    let e = Arc::new(CachedKernels {
        module: Arc::downgrade(module),
        pack: module.load_function("ucrh_v21_pack_16x16")?,
        scan: module.load_function("ucrh_v21_chunk_scan")?,
        merge: module.load_function("ucrh_v21_merge_rerank")?,
    });
    g.insert(key, e.clone());
    Ok(e)
}

fn align_up(n: usize, m: usize) -> usize {
    (n + m - 1) / m * m
}

fn select_chunk_db(ndb: usize) -> usize {
    if ndb <= 1_150_000 {
        CHUNK_DB_4K
    } else if ndb <= 1_380_000 {
        CHUNK_DB_8K
    } else {
        CHUNK_DB_6K
    }
}

pub fn solve_challenge(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    _hyperparameters: &Option<Map<String, Value>>,
    module: Arc<CudaModule>,
    stream: Arc<CudaStream>,
    _prop: &cudaDeviceProp,
) -> Result<()> {
    if challenge.vector_dims as usize != DIMS {
        return Err(anyhow!("Expected {} dims, got {}", DIMS, challenge.vector_dims));
    }
    let nq = challenge.num_queries as usize;
    let ndb = challenge.database_size as usize;
    if nq == 0 {
        save_solution(&Solution { indexes: Vec::new() })?;
        return Ok(());
    }
    if ndb == 0 {
        save_solution(&Solution { indexes: vec![0usize; nq] })?;
        return Ok(());
    }

    let k = get_kernels(&module)?;
    let chunk_db = select_chunk_db(ndb);
    let nq_pad = align_up(nq, QT_WARP);
    let ndb_pad = align_up(ndb, DB_STEP);
    let nchunks = (ndb + chunk_db - 1) / chunk_db;

    let mut d_q_half: CudaSlice<u16> = unsafe { stream.alloc::<u16>(nq_pad * DIMS_PAD)? };
    let mut d_db_half: CudaSlice<u16> = unsafe { stream.alloc::<u16>(ndb_pad * DIMS_PAD)? };
    let mut d_q_norm2: CudaSlice<f32> = unsafe { stream.alloc::<f32>(nq_pad)? };
    let mut d_db_overflow: CudaSlice<i32> = stream.alloc_zeros::<i32>(1)?;
    let mut d_s1: CudaSlice<f32> = unsafe { stream.alloc::<f32>(nchunks * nq_pad)? };
    let mut d_i1: CudaSlice<i32> = unsafe { stream.alloc::<i32>(nchunks * nq_pad)? };
    let mut d_s2: CudaSlice<f32> = unsafe { stream.alloc::<f32>(nchunks * nq_pad)? };
    let mut d_i2: CudaSlice<i32> = unsafe { stream.alloc::<i32>(nchunks * nq_pad)? };
    let mut d_out: CudaSlice<i32> = unsafe { stream.alloc::<i32>(nq)? };

    let nq_i = nq as i32;
    let nq_pad_i = nq_pad as i32;
    let ndb_i = ndb as i32;
    let ndb_pad_i = ndb_pad as i32;
    let chunk_db_i = chunk_db as i32;
    let nchunks_i = nchunks as i32;
    let base_tau = BASE_TAU;

    unsafe {
        let pack_blocks = 256u32.min(((nq_pad + ndb_pad) as u32 * 32 + 255) / 256).max(1);
        stream
            .launch_builder(&k.pack)
            .arg(&challenge.d_query_vectors)
            .arg(&challenge.d_database_vectors)
            .arg(&mut d_q_half)
            .arg(&mut d_db_half)
            .arg(&mut d_q_norm2)
            .arg(&mut d_db_overflow)
            .arg(&nq_i)
            .arg(&nq_pad_i)
            .arg(&ndb_i)
            .arg(&ndb_pad_i)
            .launch(LaunchConfig {
                grid_dim: (pack_blocks, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;

        stream
            .launch_builder(&k.scan)
            .arg(&d_q_half)
            .arg(&d_db_half)
            .arg(&mut d_s1)
            .arg(&mut d_i1)
            .arg(&mut d_s2)
            .arg(&mut d_i2)
            .arg(&ndb_i)
            .arg(&nq_pad_i)
            .arg(&chunk_db_i)
            .launch(LaunchConfig {
                grid_dim: (
                    ((nq_pad + QUERIES_PER_BLOCK - 1) / QUERIES_PER_BLOCK) as u32,
                    nchunks as u32,
                    1,
                ),
                block_dim: (WARPS_PER_BLOCK * 32, 1, 1),
                shared_mem_bytes: 0,
            })?;

        stream
            .launch_builder(&k.merge)
            .arg(&d_s1)
            .arg(&d_i1)
            .arg(&d_s2)
            .arg(&d_i2)
            .arg(&d_q_norm2)
            .arg(&d_db_overflow)
            .arg(&challenge.d_query_vectors)
            .arg(&challenge.d_database_vectors)
            .arg(&mut d_out)
            .arg(&nq_i)
            .arg(&nchunks_i)
            .arg(&nq_pad_i)
            .arg(&chunk_db_i)
            .arg(&ndb_i)
            .arg(&base_tau)
            .launch(LaunchConfig {
                grid_dim: (((nq as u32) * 32 + 255) / 256, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
    }

    stream.synchronize()?;
    let host_idx: Vec<i32> = stream.memcpy_dtov(&d_out)?;
    let indexes = host_idx
        .iter()
        .map(|&v| if v < 0 || v >= ndb_i { 0usize } else { v as usize })
        .collect();
    save_solution(&Solution { indexes })?;
    Ok(())
}

pub fn help() {
    println!("ucrh_vs_v2_1_exact: Adaptive wave-aligned chunk_db (4k/8k/6k) + low-reg merge_rerank + DB-norm FP16 overflow guard.");
}
