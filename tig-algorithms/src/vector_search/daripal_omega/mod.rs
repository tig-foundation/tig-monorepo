use anyhow::{anyhow, Result};
use cudarc::driver::{
    result,
    safe::{CudaFunction, CudaModule, CudaStream, LaunchConfig},
    sys, CudaSlice, DeviceRepr, PushKernelArg,
};
use cudarc::runtime::sys::cudaDeviceProp;
use serde_json::{Map, Value};
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, Weak};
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

fn keep_module(module: Arc<CudaModule>) {
    static KEPT: OnceLock<Mutex<Vec<Arc<CudaModule>>>> = OnceLock::new();
    KEPT.get_or_init(|| Mutex::new(Vec::new())).lock().unwrap().push(module);
}

struct KernelTable {
    module: Weak<CudaModule>,
    pack: CudaFunction,
    scan: CudaFunction,
    scan_compact: CudaFunction,
    merge: CudaFunction,
    rescan: CudaFunction,
}

fn kernel_cache() -> &'static Mutex<HashMap<usize, Arc<KernelTable>>> {
    static CACHE: OnceLock<Mutex<HashMap<usize, Arc<KernelTable>>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn get_kernel_table(module: &Arc<CudaModule>, stream: &Arc<CudaStream>) -> Result<Arc<KernelTable>> {
    let mut cache = kernel_cache().lock().unwrap();
    cache.retain(|_, entry| entry.module.upgrade().is_some());
    let key = Arc::as_ptr(module) as usize;
    if let Some(entry) = cache.get(&key) {
        if entry.module.upgrade().is_some_and(|m| Arc::ptr_eq(&m, module)) {
            return Ok(entry.clone());
        }
    }
    if cache.len() >= 8 && !cache.contains_key(&key) {
        cache.clear();
        stream.context().bind_to_thread()?;
    }
    let table = Arc::new(KernelTable {
        module: Arc::downgrade(module),
        pack: module.load_function("daripal_pack_fold")?,
        scan: module.load_function("daripal_scan")?,
        scan_compact: module.load_function("daripal_scan_compact")?,
        merge: module.load_function("daripal_merge")?,
        rescan: module.load_function("daripal_rescan")?,
    });
    let _ = table.scan.set_attribute(
        sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
        SCAN_SMEM as i32,
    );
    let _ = table.scan_compact.set_attribute(
        sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
        SCAN_SMEM_COMPACT as i32,
    );
    cache.insert(key, table.clone());
    Ok(table)
}

#[derive(Default)]
struct Bufs {
    ctx_ptr: usize,
    q: Option<CudaSlice<u16>>,
    db: Option<CudaSlice<u16>>,
    s1: Option<CudaSlice<f32>>,
    i1: Option<CudaSlice<i32>>,
    s2: Option<CudaSlice<f32>>,
    best: Option<CudaSlice<u64>>,
    rescan: Option<CudaSlice<i32>>,
    count: Option<CudaSlice<i32>>,
}

thread_local! {
    static BUFS: RefCell<Bufs> = RefCell::new(Bufs::default());
}

fn reuse<T: DeviceRepr>(slot: &mut Option<CudaSlice<T>>, stream: &Arc<CudaStream>, n: usize) -> Result<CudaSlice<T>> {
    match slot.take() {
        Some(v) if v.len() >= n => Ok(v),
        _ => Ok(unsafe { stream.alloc::<T>(n)? }),
    }
}

fn round_up(n: usize, m: usize) -> usize {
    (n + m - 1) / m * m
}

pub fn solve_challenge(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    _hyperparameters: &Option<Map<String, Value>>,
    module: Arc<CudaModule>,
    stream: Arc<CudaStream>,
    prop: &cudaDeviceProp,
) -> Result<()> {
    if challenge.vector_dims as usize != DIMS {
        return Err(anyhow!("daripal_omega expects {} dimensions, got {}", DIMS, challenge.vector_dims));
    }
    let nq = challenge.num_queries as usize;
    let db = challenge.database_size as usize;
    if nq == 0 {
        return save_solution(&Solution { indexes: Vec::new() });
    }
    if db == 0 {
        return save_solution(&Solution { indexes: vec![0usize; nq] });
    }

    stream.context().bind_to_thread()?;
    let initial_memory = result::mem_get_info().ok();
    let n_sm = (prop.multiProcessorCount as u32).max(1);
    let kernels = get_kernel_table(&module, &stream)?;
    let prefer_wide = nq > 11_000 && prop.sharedMemPerBlockOptin >= SCAN_SMEM as usize;
    let (scan_fn, scan_smem) = if prefer_wide {
        (&kernels.scan, SCAN_SMEM)
    } else if prop.sharedMemPerBlockOptin >= SCAN_SMEM_COMPACT as usize {
        (&kernels.scan_compact, SCAN_SMEM_COMPACT)
    } else {
        return Err(anyhow!(
            "daripal_omega requires at least {} bytes opt-in shared memory",
            SCAN_SMEM_COMPACT
        ));
    };

    let ctx_ptr = Arc::as_ptr(stream.context()) as usize;
    let nq_pad = round_up(nq, Q_TILE_ROWS);
    let db_pad = round_up(db, DB_PAD_ROWS);
    let nchunks = (db + CHUNK_DB - 1) / CHUNK_DB;
    let nqb = (nq_pad + QUERIES_PER_BLOCK - 1) / QUERIES_PER_BLOCK;
    let n_out = nchunks * nq_pad;
    let (nq_i, nq_pad_i, db_i, db_pad_i) = (nq as i32, nq_pad as i32, db as i32, db_pad as i32);
    let (chunk_i, nchunks_i, nqb_i) = (CHUNK_DB as i32, nchunks as i32, nqb as i32);
    let pack_blocks = (n_sm * 6).min((((nq_pad + db_pad) * 32 + 255) / 256) as u32).max(1);

    let (mut d_q, mut d_db, mut d_s1, mut d_i1, mut d_s2, mut d_best, mut d_rescan, mut d_count) =
        BUFS.with(|cell| -> Result<_> {
            let mut b = cell.borrow_mut();
            if b.ctx_ptr != ctx_ptr {
                *b = Bufs { ctx_ptr, ..Bufs::default() };
                stream.context().bind_to_thread()?;
            }
            Ok((
                reuse(&mut b.q, &stream, nq_pad * DIMS_PAD)?,
                reuse(&mut b.db, &stream, db_pad * DIMS_PAD)?,
                reuse(&mut b.s1, &stream, n_out)?,
                reuse(&mut b.i1, &stream, n_out)?,
                reuse(&mut b.s2, &stream, n_out)?,
                reuse(&mut b.best, &stream, nq)?,
                reuse(&mut b.rescan, &stream, 2 * nq * nchunks)?,
                reuse(&mut b.count, &stream, 1)?,
            ))
        })?;
    stream.memset_zeros(&mut d_count)?;

    unsafe {
        stream
            .launch_builder(&kernels.pack)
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
        stream
            .launch_builder(scan_fn)
            .arg(&d_q)
            .arg(&d_db)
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
        let tau = TAU_HALF;
        stream
            .launch_builder(&kernels.merge)
            .arg(&d_s1)
            .arg(&d_i1)
            .arg(&d_s2)
            .arg(&challenge.d_query_vectors)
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
            .launch_builder(&kernels.rescan)
            .arg(&d_rescan)
            .arg(&d_count)
            .arg(&challenge.d_query_vectors)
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
    stream.synchronize()?;
    let best: Vec<u64> = stream.memcpy_dtov(&d_best)?;
    if let (Some((free0, total)), Ok((free, _))) = (initial_memory, result::mem_get_info()) {
        let data = 4 * (nq + db) * DIMS;
        let packed = 2 * (d_q.len() + d_db.len());
        let alone_max = (96 + 4 * n_sm as usize) << 20;
        if total.saturating_sub(free0).saturating_sub(data) < alone_max
            && total.saturating_sub(free).saturating_sub(data + packed) < alone_max
        {
            keep_module(module);
        }
    }
    let indexes = best
        .iter()
        .take(nq)
        .map(|&k| {
            let idx = (k & 0xffff_ffff) as i64;
            if idx < 0 || idx >= db as i64 { 0usize } else { idx as usize }
        })
        .collect();
    let saved = save_solution(&Solution { indexes });
    BUFS.with(|cell| {
        *cell.borrow_mut() = Bufs {
            ctx_ptr,
            q: Some(d_q),
            db: Some(d_db),
            s1: Some(d_s1),
            i1: Some(d_i1),
            s2: Some(d_s2),
            best: Some(d_best),
            rescan: Some(d_rescan),
            count: Some(d_count),
        };
    });
    saved
}

pub fn help() {
    println!("daripal_omega - exact GPU 1-NN with immediate-offset PTX WMMA, lop3 selection, and compact SMEM fallback.");
}
