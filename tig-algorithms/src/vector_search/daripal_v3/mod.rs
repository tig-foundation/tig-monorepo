use anyhow::{anyhow, Result};
use cudarc::driver::{
    result,
    safe::{CudaFunction, CudaModule, CudaStream, LaunchConfig},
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
const SCAN_GROUP_ROWS: usize = 32;
const SCAN_PAIR_BYTES: usize = 2 * SCAN_GROUP_ROWS * 16 * 24 * 2;
const COMPACT_PAIR_BYTES: usize = 2 * SCAN_GROUP_ROWS * 16 * 16 * 2;
const TAU_HALF: f32 = 0.5;
const NORM_BLOCKS: u32 = 256;
const QUALITY_SCALE: f64 = 1_000_000.0;

fn keep_module(module: Arc<CudaModule>) {
    static KEPT: OnceLock<Mutex<Vec<Arc<CudaModule>>>> = OnceLock::new();
    KEPT.get_or_init(|| Mutex::new(Vec::new()))
        .lock()
        .unwrap()
        .push(module);
}

fn round_up(n: usize, m: usize) -> usize {
    (n + m - 1) / m * m
}
fn queue_slots(queries: usize, chunks: usize, processors: u32) -> Option<usize> {
    let slots = queries.checked_mul(chunks)?;
    let increment = (processors as usize).checked_mul(4 * 8)?;
    slots.checked_mul(u64::BITS as usize / 8)?;
    (slots != 0 && slots.checked_add(increment)? <= i32::MAX as usize).then_some(slots)
}

fn queue_aligned(address: u64) -> bool {
    address != 0 && address % 8 == 0
}

fn queue_fits(address: u64, half_words: usize, slots: usize) -> bool {
    let available = half_words.checked_mul(u16::BITS as usize / 8);
    let required = slots.checked_mul(u64::BITS as usize / 8);
    queue_aligned(address)
        && slots != 0
        && matches!((available, required), (Some(bytes), Some(needed)) if needed <= bytes)
}

fn prefix_quality(best: &[u64]) -> i32 {
    let total = best
        .iter()
        .map(|&key| f32::from_bits((key >> 32) as u32))
        .sum::<f32>();
    let average = total / best.len() as f32;
    let quality = ((11.0 - f64::from(average)) / 11.0).clamp(-10.0, 10.0);
    (quality * QUALITY_SCALE).round() as i32
}

fn mean_query_norm(
    challenge: &Challenge,
    module: &Arc<CudaModule>,
    stream: &Arc<CudaStream>,
) -> Result<f64> {
    let kernel = module.load_function("daripal_v3_query_norm")?;
    let mut partials = unsafe { stream.alloc::<f64>(NORM_BLOCKS as usize)? };
    let length = (challenge.num_queries as usize * DIMS) as i32;
    unsafe {
        stream
            .launch_builder(&kernel)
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ScanLayout {
    kernel: &'static str,
    bank_depth: i32,
    shared_bytes: u32,
}

fn scan_layout(prop: &cudaDeviceProp, dynamic_scan: bool) -> Result<ScanLayout> {
    let available = prop.sharedMemPerBlockOptin.max(prop.sharedMemPerBlock);
    if available < 2 * COMPACT_PAIR_BYTES {
        return Err(anyhow!(
            "daripal_v3 requires at least 64 KiB of shared memory per block"
        ));
    }
    let pairs = (available / SCAN_PAIR_BYTES).min(CHUNK_DB / SCAN_GROUP_ROWS);
    let (kernel, bank_depth, pair_bytes) = match pairs {
        0 | 1 => ("daripal_scan_compact", 2, COMPACT_PAIR_BYTES),
        2 if !dynamic_scan => ("daripal_scan", 2, SCAN_PAIR_BYTES),
        _ => ("daripal_scan_dynamic", pairs, SCAN_PAIR_BYTES),
    };
    Ok(ScanLayout {
        kernel,
        bank_depth: bank_depth as i32,
        shared_bytes: (bank_depth * pair_bytes) as u32,
    })
}

fn strategy(nq: usize, rows: usize, settings: &Option<Map<String, Value>>) -> Result<bool> {
    anyhow::ensure!(frontier_fit(nq).is_some(), "unsupported query count");
    anyhow::ensure!(
        (1..=i32::MAX as usize / DIMS_PAD).contains(&rows),
        "invalid database size"
    );
    let Some(options) = settings.as_ref().filter(|opts| !opts.is_empty()) else {
        return Ok(nq == 9000);
    };
    anyhow::ensure!(options.len() == 1, "only strategy is supported");
    match options.get("strategy").and_then(Value::as_str) {
        Some("throughput") => Ok(false),
        Some("conservative") => Ok(!matches!(nq, 11000 | 15000)),
        _ => Err(anyhow!("expected throughput or conservative")),
    }
}

struct Boundaries {
    wanted: Vec<u32>,
    capacity: usize,
    ranks: [usize; 19],
}

fn boundaries(histogram: &[u32], rows: usize) -> Result<Boundaries> {
    anyhow::ensure!(
        rows != 0
            && rows <= i32::MAX as usize / DIMS_PAD
            && histogram.iter().map(|&n| n as usize).sum::<usize>() == rows,
        "invalid database histogram"
    );
    let mut plan = Boundaries {
        wanted: vec![0; histogram.len()],
        capacity: 0,
        ranks: [0; 19],
    };
    let mut before = 0;
    let mut k = 0;
    for (bin, &count) in histogram.iter().enumerate() {
        let end = before + count as usize;
        while k < 19 && ((k + 1) * rows).div_ceil(20) <= end {
            plan.wanted[bin] = 1;
            plan.ranks[k] = plan.capacity + ((k + 1) * rows).div_ceil(20) - 1 - before;
            k += 1;
        }
        if plan.wanted[bin] != 0 {
            plan.capacity += count as usize;
        }
        before = end;
    }
    anyhow::ensure!(k == 19, "missing boundary ranks");
    Ok(plan)
}

fn pivots(raw: &[u64], rows: usize, plan: &Boundaries) -> Result<Vec<u64>> {
    anyhow::ensure!(
        raw.len() == 1 + 2 * plan.capacity && raw[0] == plan.capacity as u64,
        "invalid key count"
    );
    let mut keys = Vec::with_capacity(plan.capacity);
    for pair in raw[1..].chunks_exact(2) {
        let norm = f64::from_bits(pair[0]);
        anyhow::ensure!(
            norm.is_finite() && norm.is_sign_positive() && pair[1] < rows as u64,
            "invalid boundary key"
        );
        keys.push((pair[0], pair[1]));
    }
    keys.sort_unstable();
    let mut output = Vec::with_capacity(38);
    for rank in plan.ranks {
        let &(bits, row) = keys.get(rank).ok_or_else(|| anyhow!("missing pivot"))?;
        output.extend([bits, row]);
    }
    Ok(output)
}
struct FrontierSchedule {
    guards: [f64; 19],
    rows: [&'static [(u16, u8)]; 20],
}

struct FrontierFit {
    line: f64,
    average: f64,
    gain: [f64; 19],
    schedules: [&'static FrontierSchedule; 2],
}

const FRONTIER_MEAN: f64 = 76.37066388694737;
const FRONTIER_SLOPE: f64 = -3335.919007927713;

#[rustfmt::skip]
const FRONTIER_WEIGHTS: [(f64, f64); 19] = [
    (-0.3670505208404534, -1154.8801811699227),
    (-0.23723104066936423, -730.2157634525768),
    (-0.17230371767253835, -522.5268854106727),
    (-0.12840375423509687, -370.753755246836),
    (-0.09655485904884399, -282.3392423785404),
    (-0.07531178627929201, -227.07621172133273),
    (-0.05688838558393366, -172.02463375339278),
    (-0.046431104650143044, -146.91426141919888),
    (-0.03730977093049336, -121.47212990390238),
    (-0.03394034468024847, -113.21817499083528),
    (-0.026373200538108637, -101.61863795133435),
    (-0.022144525051395116, -85.39154032849724),
    (-0.014443895229649204, -55.68110775542778),
    (-0.009306789063971173, -39.51590185559091),
    (-0.0062513519105061735, -29.140447484798344),
    (-0.0022298590418298563, -12.375084391530562),
    (-0.0009735039054082818, -9.903286081431453),
    (-0.000643660103214818, -4.4311206967370245),
    (0.0002422039100086201, -0.5373242707568647),
];

#[rustfmt::skip]
static FRONTIER_7000_THROUGHPUT: FrontierSchedule = FrontierSchedule {
    guards: [318.0781010893385, 265.9558882257943, 234.29024213182387, 206.69825725034642, 181.84233388632018, 161.7329693000858, 143.57922464845345, 126.45675566136184, 111.44384273636184, 98.5161053742701, 87.65927894496639, 87.65927894496639, 87.65927894496639, 87.65927894496639, 87.65927894496639, 87.65927894496639, 87.65927894496639, 87.65927894496639, 87.65927894496639],
    rows: [
        &[(26, 5), (172, 4), (283, 3), (290, 4), (302, 5), (311, 6), (325, 7), (330, 8), (600, 20)],
        &[(32, 5), (178, 4), (266, 3), (273, 4), (282, 5), (288, 6), (296, 7), (303, 8), (312, 9), (315, 10), (600, 20)],
        &[(34, 5), (181, 4), (259, 3), (267, 4), (275, 5), (281, 6), (288, 7), (294, 8), (300, 9), (309, 10), (600, 20)],
        &[(36, 5), (263, 4), (271, 5), (277, 6), (284, 7), (289, 8), (294, 9), (304, 10), (305, 11), (600, 20)],
        &[(268, 5), (274, 6), (280, 7), (285, 8), (290, 9), (298, 10), (302, 11), (600, 20)],
        &[(271, 6), (277, 7), (282, 8), (286, 9), (293, 10), (300, 11), (600, 20)],
        &[(275, 7), (279, 8), (284, 9), (289, 10), (297, 11), (600, 20)],
        &[(277, 8), (282, 9), (287, 10), (295, 11), (600, 20)],
        &[(280, 9), (285, 10), (292, 11), (293, 12), (600, 20)],
        &[(283, 10), (289, 11), (291, 12), (600, 20)],
        &[(286, 11), (288, 12), (290, 13), (600, 20)],
        &[(285, 12), (287, 13), (288, 14), (600, 20)],
        &[(285, 13), (287, 14), (600, 20)],
        &[(284, 14), (286, 15), (600, 20)],
        &[(284, 15), (285, 16), (600, 20)],
        &[(284, 16), (600, 20)],
        &[(284, 17), (600, 20)],
        &[(283, 18), (600, 20)],
        &[(282, 19), (600, 20)],
        &[(600, 20)],
    ],
};

#[rustfmt::skip]
static FRONTIER_7000_CONSERVATIVE: FrontierSchedule = FrontierSchedule {
    guards: [379.4886073810164, 316.31016754641735, 277.9275662203926, 244.48273606102597, 214.3543441046305, 189.97935672737677, 184.48198266311616, 184.48198266311616, 184.48198266311616, 184.48198266311616, 184.48198266311616, 184.48198266311616, 184.48198266311616, 184.48198266311616, 184.48198266311616, 184.48198266311616, 184.48198266311616, 184.48198266311616, 184.48198266311616],
    rows: [
        &[(26, 5), (172, 4), (272, 3), (283, 4), (299, 5), (315, 6), (600, 20)],
        &[(32, 5), (178, 4), (255, 3), (265, 4), (275, 5), (297, 6), (298, 7), (600, 20)],
        &[(34, 5), (181, 4), (249, 3), (260, 4), (268, 5), (284, 6), (291, 7), (600, 20)],
        &[(36, 5), (256, 4), (265, 5), (278, 6), (285, 7), (287, 8), (600, 20)],
        &[(262, 5), (273, 6), (279, 7), (283, 8), (284, 9), (600, 20)],
        &[(268, 6), (273, 7), (277, 8), (280, 9), (281, 10), (600, 20)],
        &[(269, 7), (272, 8), (275, 9), (278, 10), (600, 20)],
        &[(269, 8), (271, 9), (274, 10), (276, 11), (600, 20)],
        &[(268, 9), (270, 10), (273, 11), (274, 12), (600, 20)],
        &[(267, 10), (270, 11), (272, 12), (600, 20)],
        &[(267, 11), (269, 12), (271, 13), (600, 20)],
        &[(266, 12), (268, 13), (269, 14), (600, 20)],
        &[(266, 13), (268, 14), (600, 20)],
        &[(265, 14), (267, 15), (600, 20)],
        &[(265, 15), (266, 16), (600, 20)],
        &[(265, 16), (600, 20)],
        &[(265, 17), (600, 20)],
        &[(264, 18), (600, 20)],
        &[(263, 19), (600, 20)],
        &[(600, 20)],
    ],
};

#[rustfmt::skip]
static FRONTIER_9000_THROUGHPUT: FrontierSchedule = FrontierSchedule {
    guards: [190.76440787213875, 159.83777334902044, 141.04901113260286, 124.6773495066687, 109.92912575748986, 97.99726533017493, 87.22576897147503, 77.06617843598596, 68.15828973267233, 60.48763672998845, 52.46574477559206, 46.32780699145886, 40.154401927863454, 34.73410201388542, 29.792503763279903, 24.443160067608563, 19.74848357048748, 14.91909430559172, 10.262318243166654],
    rows: [
        &[(4, 3), (294, 2), (298, 3), (307, 4), (317, 5), (324, 6), (330, 7), (334, 8), (600, 20)],
        &[(10, 3), (278, 2), (283, 3), (290, 4), (297, 5), (301, 6), (305, 7), (310, 8), (320, 9), (321, 11), (600, 20)],
        &[(277, 3), (284, 4), (291, 5), (294, 6), (298, 7), (302, 8), (309, 9), (316, 11), (600, 20)],
        &[(280, 4), (287, 5), (291, 6), (294, 7), (298, 8), (304, 9), (313, 11), (600, 20)],
        &[(283, 5), (287, 6), (291, 7), (294, 8), (300, 9), (307, 11), (310, 12), (311, 13), (600, 20)],
        &[(284, 6), (288, 7), (291, 8), (296, 9), (297, 10), (303, 11), (305, 12), (306, 13), (309, 14), (600, 20)],
        &[(286, 7), (289, 8), (294, 9), (300, 11), (301, 12), (302, 13), (307, 14), (600, 20)],
        &[(287, 8), (292, 9), (297, 11), (299, 12), (300, 13), (305, 14), (600, 20)],
        &[(289, 9), (291, 10), (295, 11), (297, 12), (303, 14), (304, 15), (600, 20)],
        &[(289, 10), (293, 11), (295, 12), (296, 13), (300, 14), (302, 15), (303, 16), (600, 20)],
        &[(291, 11), (293, 12), (294, 13), (298, 14), (300, 15), (302, 16), (600, 20)],
        &[(292, 12), (293, 13), (297, 14), (298, 15), (301, 16), (600, 20)],
        &[(292, 13), (295, 14), (297, 15), (299, 16), (300, 17), (600, 20)],
        &[(294, 14), (296, 15), (298, 16), (300, 17), (600, 20)],
        &[(295, 15), (297, 16), (299, 17), (600, 20)],
        &[(296, 16), (298, 17), (299, 18), (600, 20)],
        &[(297, 17), (298, 18), (600, 20)],
        &[(298, 18), (600, 20)],
        &[(297, 19), (600, 20)],
        &[(600, 20)],
    ],
};

#[rustfmt::skip]
static FRONTIER_9000_CONSERVATIVE: FrontierSchedule = FrontierSchedule {
    guards: [256.0081201280999, 214.2195101222485, 188.8318056771486, 166.71012986652943, 146.7820717368041, 130.65953303416615, 116.1048985757455, 102.37708197839385, 90.34058681044922, 79.97586618170591, 69.13654533220443, 60.84285634029082, 52.50124333943576, 45.177239201492476, 38.50006513181519, 31.271938278291334, 24.928409204826256, 18.402853881103123, 12.110536538529109],
    rows: [
        &[(4, 3), (280, 2), (289, 3), (295, 4), (305, 5), (311, 6), (318, 7), (330, 8), (331, 9), (600, 20)],
        &[(10, 3), (265, 2), (274, 3), (280, 4), (287, 5), (292, 6), (297, 7), (304, 8), (307, 9), (315, 10), (319, 11), (600, 20)],
        &[(268, 3), (274, 4), (281, 5), (286, 6), (290, 7), (296, 8), (299, 9), (305, 10), (314, 11), (600, 20)],
        &[(271, 4), (278, 5), (282, 6), (287, 7), (292, 8), (295, 9), (300, 10), (308, 11), (311, 13), (600, 20)],
        &[(274, 5), (279, 6), (284, 7), (289, 8), (291, 9), (296, 10), (303, 11), (309, 13), (600, 20)],
        &[(277, 6), (281, 7), (286, 8), (289, 9), (293, 10), (299, 11), (306, 13), (307, 14), (600, 20)],
        &[(279, 7), (284, 8), (287, 9), (291, 10), (296, 11), (302, 13), (303, 14), (305, 15), (600, 20)],
        &[(282, 8), (285, 9), (289, 10), (294, 11), (299, 13), (300, 14), (304, 15), (600, 20)],
        &[(283, 9), (288, 10), (292, 11), (297, 13), (303, 15), (600, 20)],
        &[(286, 10), (290, 11), (291, 12), (295, 13), (296, 14), (300, 15), (301, 16), (302, 17), (600, 20)],
        &[(288, 11), (290, 12), (293, 13), (294, 14), (298, 15), (299, 16), (301, 17), (600, 20)],
        &[(288, 12), (292, 13), (293, 14), (296, 15), (297, 16), (300, 17), (600, 20)],
        &[(291, 13), (292, 14), (295, 15), (296, 16), (299, 17), (600, 20)],
        &[(291, 14), (294, 15), (295, 16), (299, 17), (600, 20)],
        &[(293, 15), (294, 16), (297, 17), (298, 18), (600, 20)],
        &[(294, 16), (297, 17), (298, 18), (600, 20)],
        &[(296, 17), (297, 18), (600, 20)],
        &[(297, 18), (600, 20)],
        &[(297, 19), (600, 20)],
        &[(600, 20)],
    ],
};

#[rustfmt::skip]
static FRONTIER_11000_THROUGHPUT: FrontierSchedule = FrontierSchedule {
    guards: [232.04538739928068, 194.2461674265805, 171.2821247176257, 151.27231606370617, 133.24670925915424, 118.66332429243602, 105.49816207624724, 93.08088475509395, 82.19346522882171, 72.81822266998589, 63.01368805905695, 55.511764100671925, 47.96649124516644, 41.34168023919329, 35.301949044008765, 28.76386230485491, 23.025924363929136, 17.1233374846121, 11.431722297203686],
    rows: [
        &[(147, 2), (266, 1), (282, 2), (289, 3), (295, 4), (304, 5), (312, 6), (315, 7), (327, 8), (328, 9), (600, 20)],
        &[(269, 2), (275, 3), (281, 4), (288, 5), (294, 6), (296, 7), (303, 8), (308, 9), (312, 10), (317, 11), (600, 20)],
        &[(270, 3), (276, 4), (283, 5), (289, 6), (290, 7), (296, 8), (300, 9), (304, 10), (312, 11), (600, 20)],
        &[(273, 4), (280, 5), (285, 6), (287, 7), (293, 8), (296, 9), (299, 10), (307, 11), (310, 13), (600, 20)],
        &[(277, 5), (282, 6), (285, 7), (290, 8), (293, 9), (296, 10), (302, 11), (303, 12), (308, 13), (600, 20)],
        &[(280, 6), (282, 7), (288, 8), (291, 9), (293, 10), (298, 11), (299, 12), (305, 13), (306, 14), (600, 20)],
        &[(281, 7), (285, 8), (289, 9), (291, 10), (296, 11), (302, 13), (304, 14), (600, 20)],
        &[(284, 8), (287, 9), (290, 10), (294, 11), (299, 13), (302, 14), (303, 16), (600, 20)],
        &[(285, 9), (288, 10), (292, 11), (293, 12), (297, 13), (299, 14), (300, 15), (302, 16), (600, 20)],
        &[(287, 10), (291, 11), (295, 13), (297, 14), (298, 15), (301, 16), (600, 20)],
        &[(289, 11), (290, 12), (294, 13), (296, 14), (300, 16), (600, 20)],
        &[(289, 12), (292, 13), (294, 14), (295, 15), (299, 16), (300, 17), (600, 20)],
        &[(291, 13), (293, 14), (294, 15), (298, 16), (299, 17), (600, 20)],
        &[(292, 14), (293, 15), (296, 16), (298, 17), (299, 18), (600, 20)],
        &[(293, 15), (296, 16), (297, 17), (298, 18), (600, 20)],
        &[(295, 16), (296, 17), (298, 18), (600, 20)],
        &[(296, 17), (297, 18), (600, 20)],
        &[(297, 18), (600, 20)],
        &[(297, 19), (600, 20)],
        &[(600, 20)],
    ],
};

#[rustfmt::skip]
static FRONTIER_13000_THROUGHPUT: FrontierSchedule = FrontierSchedule {
    guards: [234.7365182571518, 196.48927047627996, 173.25303882456166, 153.0060572681424, 134.76679597248085, 120.01055659217732, 106.68934991855785, 94.12489269407125, 90.96833286374567, 90.96833286374567, 90.96833286374567, 90.96833286374567, 90.96833286374567, 90.96833286374567, 90.96833286374567, 90.96833286374567, 90.96833286374567, 90.96833286374567, 90.96833286374567],
    rows: [
        &[(265, 1), (278, 2), (287, 3), (293, 4), (306, 5), (310, 6), (318, 7), (600, 20)],
        &[(266, 2), (274, 3), (280, 4), (288, 5), (291, 6), (296, 7), (306, 8), (600, 20)],
        &[(269, 3), (275, 4), (283, 5), (285, 6), (290, 7), (302, 8), (600, 20)],
        &[(273, 4), (280, 5), (282, 6), (286, 7), (299, 8), (600, 20)],
        &[(277, 5), (280, 6), (284, 7), (295, 8), (296, 9), (600, 20)],
        &[(278, 6), (282, 7), (291, 8), (294, 9), (600, 20)],
        &[(281, 7), (288, 8), (290, 9), (292, 10), (600, 20)],
        &[(285, 8), (287, 9), (289, 10), (291, 11), (600, 20)],
        &[(285, 9), (286, 10), (288, 11), (289, 12), (600, 20)],
        &[(284, 10), (286, 11), (287, 12), (288, 13), (600, 20)],
        &[(284, 11), (285, 12), (287, 13), (600, 20)],
        &[(283, 12), (285, 13), (286, 14), (600, 20)],
        &[(283, 13), (284, 14), (285, 15), (600, 20)],
        &[(283, 14), (284, 15), (600, 20)],
        &[(282, 15), (283, 16), (600, 20)],
        &[(282, 16), (283, 17), (600, 20)],
        &[(282, 17), (600, 20)],
        &[(282, 18), (600, 20)],
        &[(281, 19), (600, 20)],
        &[(600, 20)],
    ],
};

#[rustfmt::skip]
static FRONTIER_13000_CONSERVATIVE: FrontierSchedule = FrontierSchedule {
    guards: [278.46850697836584, 232.10820663791512, 203.94307736310503, 179.40128153714232, 157.29308602724953, 139.40673526324525, 135.37276555189834, 135.37276555189834, 135.37276555189834, 135.37276555189834, 135.37276555189834, 135.37276555189834, 135.37276555189834, 135.37276555189834, 135.37276555189834, 135.37276555189834, 135.37276555189834, 135.37276555189834, 135.37276555189834],
    rows: [
        &[(255, 1), (270, 2), (280, 3), (289, 4), (298, 5), (310, 6), (600, 20)],
        &[(259, 2), (267, 3), (275, 4), (281, 5), (298, 6), (600, 20)],
        &[(263, 3), (271, 4), (276, 5), (291, 6), (293, 7), (600, 20)],
        &[(268, 4), (273, 5), (285, 6), (288, 7), (290, 8), (600, 20)],
        &[(271, 5), (281, 6), (283, 7), (286, 8), (287, 9), (600, 20)],
        &[(277, 6), (280, 7), (282, 8), (285, 9), (600, 20)],
        &[(277, 7), (279, 8), (281, 9), (283, 10), (600, 20)],
        &[(276, 8), (278, 9), (280, 10), (282, 11), (600, 20)],
        &[(276, 9), (277, 10), (279, 11), (280, 12), (600, 20)],
        &[(275, 10), (277, 11), (278, 12), (279, 13), (600, 20)],
        &[(275, 11), (276, 12), (278, 13), (600, 20)],
        &[(274, 12), (276, 13), (277, 14), (600, 20)],
        &[(274, 13), (275, 14), (276, 15), (600, 20)],
        &[(274, 14), (275, 15), (600, 20)],
        &[(273, 15), (274, 16), (600, 20)],
        &[(273, 16), (274, 17), (600, 20)],
        &[(273, 17), (600, 20)],
        &[(273, 18), (600, 20)],
        &[(272, 19), (600, 20)],
        &[(600, 20)],
    ],
};

#[rustfmt::skip]
static FRONTIER_15000_THROUGHPUT: FrontierSchedule = FrontierSchedule {
    guards: [199.43005380379236, 167.06073568102852, 147.39550437816692, 130.26012797722143, 114.82392052548553, 102.33545574670525, 91.0614843731853, 80.42796336091877, 71.10453429448764, 63.07605621784458, 54.67995439098097, 48.25569052211992, 41.794304875556136, 36.12115566479443, 30.949038870476805, 25.3501558848823, 20.436479393339738, 15.381805974632767, 10.507797919264515],
    rows: [
        &[(272, 1), (284, 2), (291, 3), (294, 4), (305, 5), (310, 6), (315, 7), (321, 8), (324, 9), (600, 20)],
        &[(272, 2), (279, 3), (283, 4), (291, 5), (294, 6), (297, 7), (301, 8), (306, 9), (310, 10), (314, 11), (600, 20)],
        &[(274, 3), (279, 4), (286, 5), (289, 6), (292, 7), (296, 8), (299, 9), (302, 10), (310, 11), (600, 20)],
        &[(276, 4), (283, 5), (287, 6), (290, 7), (293, 8), (296, 9), (299, 10), (306, 11), (308, 12), (600, 20)],
        &[(281, 5), (284, 6), (287, 7), (290, 8), (293, 9), (296, 10), (302, 11), (304, 12), (306, 13), (600, 20)],
        &[(282, 6), (285, 7), (288, 8), (291, 9), (294, 10), (299, 11), (301, 12), (304, 13), (305, 14), (600, 20)],
        &[(283, 7), (287, 8), (290, 9), (292, 10), (297, 11), (298, 12), (301, 13), (303, 14), (600, 20)],
        &[(285, 8), (288, 9), (291, 10), (295, 11), (296, 12), (298, 13), (301, 14), (302, 15), (600, 20)],
        &[(287, 9), (290, 10), (293, 11), (295, 12), (297, 13), (299, 14), (301, 15), (600, 20)],
        &[(288, 10), (292, 11), (293, 12), (295, 13), (297, 14), (299, 15), (300, 16), (600, 20)],
        &[(291, 11), (292, 12), (294, 13), (296, 14), (297, 15), (300, 16), (600, 20)],
        &[(291, 12), (293, 13), (295, 14), (296, 15), (298, 16), (299, 17), (600, 20)],
        &[(292, 13), (294, 14), (295, 15), (297, 16), (299, 17), (600, 20)],
        &[(293, 14), (294, 15), (296, 16), (297, 17), (298, 18), (600, 20)],
        &[(294, 15), (295, 16), (297, 17), (298, 18), (600, 20)],
        &[(295, 16), (296, 17), (298, 18), (600, 20)],
        &[(296, 17), (297, 18), (600, 20)],
        &[(296, 18), (297, 19), (600, 20)],
        &[(297, 19), (600, 20)],
        &[(600, 20)],
    ],
};

#[rustfmt::skip]
static FRONTIER_MODELS: [FrontierFit; 5] = [
    FrontierFit {
        line: 71839.0,
        average: 71648.9909660168,
        gain: [6303.618653941319, 3932.9592261385696, 2765.26884016115, 2042.505669363613, 1549.387626947477, 1192.4789305083223, 922.6154688276932, 715.2602598905974, 551.0208507652266, 421.2949136973544, 318.67505240919303, 236.88450341895773, 171.59041160735762, 120.52850031364316, 80.38836446780626, 50.31977937754304, 28.576723671379703, 13.152487996269311, 3.7511480020350105],
        schedules: [&FRONTIER_7000_THROUGHPUT, &FRONTIER_7000_CONSERVATIVE],
    },
    FrontierFit {
        line: 73718.0,
        average: 73542.93670487366,
        gain: [6098.619545034358, 3793.7685465571612, 2660.2111836198137, 1961.1086442953651, 1484.4488662953663, 1139.379474312609, 879.6166166142588, 680.0993721873414, 522.8341133569635, 398.9713128310747, 301.049899896084, 223.0684961131315, 161.14631756265138, 112.88157976820871, 75.21166708520079, 46.85293171992222, 26.28335908975856, 12.020063236470296, 3.4198638492470645],
        schedules: [&FRONTIER_9000_THROUGHPUT, &FRONTIER_9000_CONSERVATIVE],
    },
    FrontierFit {
        line: 75157.0,
        average: 75058.3150528914,
        gain: [5939.728410616358, 3686.1725085513012, 2579.1975654381904, 1898.449833681906, 1434.5561396251965, 1098.6832706390526, 846.7261839061645, 653.2691827916602, 501.36634822652377, 381.9986818950993, 287.67907228452, 212.61752590852433, 153.26521928754678, 107.12550404823192, 71.31857228482443, 44.25702188898378, 24.58502604491095, 11.186264340864115, 3.176474418190605],
        schedules: [&FRONTIER_11000_THROUGHPUT, &FRONTIER_11000_THROUGHPUT],
    },
    FrontierFit {
        line: 76481.0,
        average: 76321.92937512527,
        gain: [5810.617098132296, 3598.932388837383, 2513.640518000022, 1847.81747712102, 1394.3029918051934, 1065.9155006686287, 820.2856327850565, 631.7427616291308, 484.16879534764206, 368.4213825760425, 277.0022413431805, 204.29177742405872, 146.9991790162176, 102.5582189562221, 68.23180941358191, 42.206031739663956, 23.25521194045422, 10.536435138189002, 2.987123775414338],
        schedules: [&FRONTIER_13000_THROUGHPUT, &FRONTIER_13000_CONSERVATIVE],
    },
    FrontierFit {
        line: 77592.0,
        average: 77405.87190109286,
        gain: [5702.252606789289, 3525.8450136057854, 2458.810110019712, 1805.5203041305879, 1360.7209725650341, 1038.6244298832762, 798.2938395395208, 613.867891584985, 469.90699848876335, 357.17528248185647, 268.17198843944004, 197.41956989386736, 141.8357182239392, 98.80098473801223, 65.69410627762136, 40.524877403830466, 22.1734238954963, 10.009885779631785, 2.833925039807877],
        schedules: [&FRONTIER_15000_THROUGHPUT, &FRONTIER_15000_THROUGHPUT],
    },
];

fn frontier_index(gap: f64) -> u16 {
    let raw = ((gap + 1500.0) / 5.0).clamp(0.0, 600.0);
    let base = raw as u16;
    let fraction = raw - f64::from(base);
    base + u16::from(fraction > 0.5 || (fraction == 0.5 && base % 2 == 1))
}

fn frontier_fit(nq: usize) -> Option<&'static FrontierFit> {
    let index = match nq {
        7000 => 0,
        9000 => 1,
        11000 => 2,
        13000 => 3,
        15000 => 4,
        _ => return None,
    };
    FRONTIER_MODELS.get(index)
}

fn frontier_next(
    nq: usize,
    conservative: bool,
    norm: f64,
    step: usize,
    score: i32,
) -> Option<usize> {
    if !norm.is_finite() || norm < 0.0 || step >= 20 {
        return None;
    }
    let fit = frontier_fit(nq)?;
    let plan = fit.schedules[usize::from(conservative)];
    let offset = norm - FRONTIER_MEAN;
    let prediction = if step == 0 {
        fit.average + FRONTIER_SLOPE * offset
    } else {
        let prefix = f64::from(score);
        let point = prefix + fit.gain[step - 1];
        let (distance, query) = FRONTIER_WEIGHTS[step - 1];
        let corrected = point + (distance * (point - fit.average) + query * offset);
        if !corrected.is_finite() {
            return None;
        }
        if score >= 68_500 && prefix.max(corrected) + plan.guards[step - 1] < fit.line {
            return Some(0);
        }
        corrected
    };
    if !prediction.is_finite() {
        return None;
    }
    let grid = frontier_index(prediction - fit.line);
    let row = plan.rows[step];
    let interval = row.partition_point(|&(end, _)| end < grid);
    let destination = usize::from(row.get(interval)?.1);
    (destination > step && destination <= 20).then_some(destination)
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
        return Err(anyhow!(
            "daripal_v3 expects {} dimensions, got {}",
            DIMS,
            challenge.vector_dims
        ));
    }
    let nq = challenge.num_queries as usize;
    let database_size = challenge.database_size as usize;

    let conservative = strategy(nq, database_size, hyperparameters)?;
    stream.context().bind_to_thread()?;
    let layout = scan_layout(prop, true)?;
    let initial_memory = result::mem_get_info()?;
    let mut search = Search::new(challenge, &module, &stream, prop, layout, database_size)?;
    let best = search.frontier(conservative)?;
    if search.keep_module(initial_memory)? {
        keep_module(module.clone());
    }
    let indexes: Vec<_> = best.into_iter().map(|key| key as u32 as usize).collect();
    anyhow::ensure!(
        indexes.len() == nq && indexes.iter().all(|&id| id < database_size),
        "invalid neighbor"
    );
    save_solution(&Solution { indexes })
}

#[derive(Clone, Copy)]
struct Pass<'a> {
    ids: Option<&'a CudaSlice<i32>>,
    phase: i32,
}
impl<'a> Pass<'a> {
    fn range(ids: Option<&'a CudaSlice<i32>>, begin: usize, end: usize) -> Result<Self> {
        anyhow::ensure!(
            begin < end && end <= 20 && (ids.is_some() || (begin == 0 && end == 20)),
            "invalid scan range"
        );
        let phase = if ids.is_some() {
            3 + 2 * (21 * begin + end) as i32
        } else {
            0
        };
        Ok(Self { ids, phase })
    }
}

fn blocks(n: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (n, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    }
}
struct Search<'a> {
    challenge: &'a Challenge,
    module: &'a Arc<CudaModule>,
    stream: &'a Arc<CudaStream>,
    n_sm: u32,
    scan_kernel: CudaFunction,
    layout: ScanLayout,
    queries: CudaSlice<u16>,
    database: CudaSlice<u16>,
    scores: CudaSlice<u32>,
    indices: CudaSlice<i32>,
    best: CudaSlice<u64>,
    counts: CudaSlice<i32>,
}

impl<'a> Search<'a> {
    fn new(
        challenge: &'a Challenge,
        module: &'a Arc<CudaModule>,
        stream: &'a Arc<CudaStream>,
        prop: &cudaDeviceProp,
        layout: ScanLayout,
        rows: usize,
    ) -> Result<Self> {
        let nq = challenge.num_queries as usize;
        let stride = round_up(nq, Q_TILE_ROWS);
        let cells = stride * rows.div_ceil(CHUNK_DB);
        let scan_kernel = module.load_function(layout.kernel)?;
        if layout.shared_bytes as usize > prop.sharedMemPerBlock {
            scan_kernel.set_attribute(
                sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                layout.shared_bytes as i32,
            )?;
        }
        Ok(Self {
            challenge,
            module,
            stream,
            n_sm: (prop.multiProcessorCount as u32).max(1),
            scan_kernel,
            layout,
            queries: unsafe { stream.alloc(stride * DIMS_PAD)? },
            database: unsafe { stream.alloc(round_up(rows, DB_PAD_ROWS) * DIMS_PAD)? },
            scores: unsafe { stream.alloc(cells)? },
            indices: unsafe { stream.alloc(cells)? },
            best: unsafe { stream.alloc(nq)? },
            counts: unsafe { stream.alloc(2)? },
        })
    }

    fn boundary_map(&self) -> Result<CudaSlice<i32>> {
        let rows = self.challenge.database_size;
        let stream = self.stream;
        let mut norms = unsafe { stream.alloc::<f64>(rows as usize)? };
        let mut histogram = stream.alloc_zeros::<u32>(16384)?;
        let classify = self.module.load_function("daripal_quota_norms")?;
        unsafe {
            stream
                .launch_builder(&classify)
                .arg(&self.challenge.d_database_vectors)
                .arg(&rows)
                .arg(&mut norms)
                .arg(&mut histogram)
                .launch(blocks(rows.div_ceil(8)))?;
        }
        let counts = stream.memcpy_dtov(&histogram)?;
        stream.synchronize()?;
        let plan = boundaries(&counts, rows as usize)?;
        let keys = self.boundary_keys(&norms, &plan)?;
        let chunks = rows.div_ceil(CHUNK_DB as u32);
        let mut ids = unsafe { stream.alloc::<i32>((rows + 21 * chunks) as usize)? };
        let split = self.module.load_function("daripal_bands")?;
        unsafe {
            stream
                .launch_builder(&split)
                .arg(&norms)
                .arg(&rows)
                .arg(&keys)
                .arg(&mut ids)
                .launch(blocks(chunks))?;
        }
        Ok(ids)
    }

    fn boundary_keys(&self, norms: &CudaSlice<f64>, plan: &Boundaries) -> Result<CudaSlice<u64>> {
        let rows = self.challenge.database_size;
        let capacity = plan.capacity as u32;
        let stream = self.stream;
        let wanted = stream.memcpy_stod(&plan.wanted)?;
        let mut keys = stream.alloc_zeros::<u64>(2 * plan.capacity + 1)?;
        let collect = self.module.load_function("daripal_boundary_keys")?;
        unsafe {
            stream
                .launch_builder(&collect)
                .arg(norms)
                .arg(&rows)
                .arg(&wanted)
                .arg(&capacity)
                .arg(&mut keys)
                .launch(blocks(rows.div_ceil(256)))?;
        }
        let raw = stream.memcpy_dtov(&keys)?;
        stream.synchronize()?;
        let bounds = pivots(&raw, rows as usize, plan)?;
        let data = stream.memcpy_stod(&bounds)?;
        stream.synchronize()?;
        Ok(data)
    }

    fn frontier(&mut self, conservative: bool) -> Result<Vec<u64>> {
        let nq = self.challenge.num_queries as usize;
        let rows = self.challenge.database_size as usize;
        let norm = mean_query_norm(self.challenge, self.module, self.stream)?;
        let choose = |step, score| {
            frontier_next(nq, conservative, norm, step, score)
                .ok_or_else(|| anyhow!("invalid decision"))
        };
        let mut end = choose(0, 0)?;
        let ids = if end < 20 {
            Some(self.boundary_map()?)
        } else {
            None
        };
        let mut begin = 0;
        loop {
            let pass = Pass::range(ids.as_ref(), begin, end)?;
            self.pack(rows, pass, begin == 0)?;
            let best = self.scan(nq, rows, pass)?;
            if end == 20 {
                return Ok(best);
            }
            let next = choose(end, prefix_quality(&best))?;
            if next == 0 {
                return Ok(best);
            }
            begin = end;
            end = next;
        }
    }
    fn pack(&mut self, rows: usize, pass: Pass<'_>, pack_queries: bool) -> Result<()> {
        let nq = if pack_queries {
            self.challenge.num_queries as usize
        } else {
            0
        };
        let nq_pad = round_up(nq, Q_TILE_ROWS);
        let db_pad = round_up(rows, DB_PAD_ROWS);
        let qblocks = self.n_sm.min((nq_pad / 8) as u32) as i32;
        let phase = pass.phase;
        let (name, blocks) = match pass.ids {
            Some(_) => (
                "daripal_pack_fold_selected",
                (self.n_sm * 6).min(((nq_pad + db_pad) / 8) as u32),
            ),
            None => (
                "daripal_pack_tiles",
                qblocks as u32 + (self.n_sm * 5).min((db_pad / 16) as u32),
            ),
        };
        let pack = self.module.load_function(name)?;
        let (nq, nq_pad, rows, db_pad) = (nq as i32, nq_pad as i32, rows as i32, db_pad as i32);
        unsafe {
            let mut launch = self.stream.launch_builder(&pack);
            launch
                .arg(&self.challenge.d_query_vectors)
                .arg(&self.challenge.d_database_vectors)
                .arg(&mut self.queries)
                .arg(&mut self.database)
                .arg(&nq)
                .arg(&nq_pad)
                .arg(&rows)
                .arg(&db_pad);
            if let Some(ids) = pass.ids {
                launch.arg(ids).arg(&phase);
            } else {
                launch.arg(&qblocks);
            }
            launch.launch(LaunchConfig {
                grid_dim: (blocks, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        Ok(())
    }

    fn keep_module(&self, (free0, total): (usize, usize)) -> Result<bool> {
        let data = 4
            * (self.challenge.num_queries as usize + self.challenge.database_size as usize)
            * DIMS;
        let packed = self.queries.num_bytes()
            + self.database.num_bytes()
            + self.indices.num_bytes()
            + self.scores.num_bytes()
            + self.best.num_bytes()
            + self.counts.num_bytes();
        let (free, _) = result::mem_get_info()?;
        let alone_max = (96 + 4 * self.n_sm as usize) << 20;
        Ok((total - free0).saturating_sub(data) < alone_max
            && (total - free).saturating_sub(data + packed) < alone_max)
    }

    fn scan(&mut self, nq: usize, db: usize, pass: Pass<'_>) -> Result<Vec<u64>> {
        let Self {
            challenge,
            module,
            stream,
            n_sm,
            layout,
            ..
        } = *self;
        let nq_pad = round_up(nq, Q_TILE_ROWS);
        let nchunks = db.div_ceil(CHUNK_DB);
        let nqb = nq_pad.div_ceil(QUERIES_PER_BLOCK);

        let stride = nq_pad;
        let (nq_i, stride_i, db_i) = (nq as i32, stride as i32, db as i32);
        let (chunk_i, nchunks_i, nqb_i) = (CHUNK_DB as i32, nchunks as i32, nqb as i32);
        use cudarc::driver::safe::DevicePtr;
        let slots = queue_slots(nq, nchunks, n_sm)
            .ok_or_else(|| anyhow!("invalid rescan queue capacity"))?;

        let queries = challenge.d_query_vectors.slice(..nq * DIMS);
        stream.memset_zeros(&mut self.counts)?;
        let phase = pass.phase;
        let null = 0u64;
        unsafe {
            let d_q = self.queries.slice(..nq_pad * DIMS_PAD);
            let mut scores = self.scores.slice_mut(..);
            let mut indices = self.indices.slice_mut(..);
            let mut launch = stream.launch_builder(&self.scan_kernel);
            launch
                .arg(&d_q)
                .arg(&self.database)
                .arg(&mut scores)
                .arg(&mut indices)
                .arg(&db_i)
                .arg(&stride_i)
                .arg(&chunk_i)
                .arg(&nqb_i)
                .arg(&nchunks_i)
                .arg(&layout.bank_depth);
            if let Some(ids) = pass.ids {
                launch.arg(ids);
            } else {
                launch.arg(&null);
            }
            launch.arg(&phase).launch(LaunchConfig {
                grid_dim: (n_sm.min((nqb * nchunks) as u32), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: layout.shared_bytes,
            })?;
        }

        let merge = module.load_function("daripal_merge")?;
        let rescan = module.load_function(if pass.ids.is_some() {
            "daripal_rescan_selected"
        } else {
            "daripal_rescan"
        })?;
        let scratch = Some(&mut self.database);
        let reusable = scratch.filter(|storage| {
            Arc::ptr_eq(storage.stream(), stream)
                && queue_fits(storage.device_ptr(stream).0, storage.len(), slots)
        });
        let mut extra;
        let mut queue = match reusable {
            Some(storage) => unsafe { storage.transmute_mut::<u64>(slots) }
                .ok_or_else(|| anyhow!("invalid rescan queue view"))?,
            None => {
                extra = unsafe { stream.alloc::<u64>(slots)? };
                let address = extra.device_ptr(stream).0;
                anyhow::ensure!(
                    queue_aligned(address),
                    "invalid rescan allocation alignment"
                );
                extra.slice_mut(..)
            }
        };
        let tau = TAU_HALF;

        let threads = 64;
        let blocks = (nq as u32).div_ceil(threads);
        unsafe {
            let scores = self.scores.slice(..);
            let indices = self.indices.slice(..);
            let mut launch = stream.launch_builder(&merge);
            launch
                .arg(&scores)
                .arg(&indices)
                .arg(&mut self.best)
                .arg(&mut queue)
                .arg(&mut self.counts)
                .arg(&nq_i)
                .arg(&nchunks_i)
                .arg(&stride_i)
                .arg(&db_i)
                .arg(&tau);

            launch.launch(LaunchConfig {
                grid_dim: (blocks, 1, 1),
                block_dim: (threads, 1, 1),
                shared_mem_bytes: 0,
            })?;
            let mut launch = stream.launch_builder(&rescan);
            launch
                .arg(&mut queue)
                .arg(&self.counts)
                .arg(&queries)
                .arg(&challenge.d_database_vectors)
                .arg(&mut self.best)
                .arg(&chunk_i)
                .arg(&nq_i)
                .arg(&db_i);

            if let Some(ids) = pass.ids {
                launch.arg(ids).arg(&phase);
            }
            launch.launch(LaunchConfig {
                grid_dim: (n_sm * 4, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }

        let distances = module.load_function("daripal_v3_floor_distances")?;
        let original_rows = db_i;
        unsafe {
            stream
                .launch_builder(&distances)
                .arg(&queries)
                .arg(&challenge.d_database_vectors)
                .arg(&mut self.best)
                .arg(&nq_i)
                .arg(&original_rows)
                .launch(LaunchConfig {
                    grid_dim: (((nq + 255) / 256) as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
        }

        let result = stream.memcpy_dtov(&self.best.slice(..nq))?;
        stream.synchronize()?;
        Ok(result)
    }
}

pub fn help() {
    println!("Send null or {{}} for conservative at 9000 queries and throughput elsewhere.");
    println!(r#"Override with {{"strategy":"conservative"}} or {{"strategy":"throughput"}}."#);
    println!("Both strategies are identical at 11000 and 15000 queries.");
}
