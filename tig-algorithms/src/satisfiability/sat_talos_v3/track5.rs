use anyhow::Result;
use rand::{rngs::SmallRng, Rng, SeedableRng};
use serde_json::{Map, Value};
use tig_challenges::satisfiability::*;

#[derive(Clone, Debug)]
pub struct P {
    pub sp: bool,
    pub g0: f32,
    pub rate: f32,
    pub gmax: f32,
    pub lam: f32,
    pub damp: f32,
    pub maxit: usize,
    pub check: usize,
    pub stop_u: usize,
    pub refresh: usize,
    pub cb: f64,
    pub max_flips: u64,
    pub attempts: usize,
    pub giveup: Vec<(u64, usize)>,
}

impl P {
    pub fn for_instance(nv: usize, m: usize) -> P {
        let base = P { sp: true, g0: 0.06, rate: 0.001, gmax: 0.5, lam: 0.1, damp: 0.0, maxit: 1000, check: 10,
                       stop_u: 550, refresh: 10, cb: 3.0, max_flips: 30_000_000, attempts: 4, giveup: Vec::new() };
        let ratio = m as f64 / nv.max(1) as f64;
        if nv >= 50_000 && ratio < 4.175 {
            P { g0: 0.12, rate: 0.003, stop_u: 250, ..base }
        } else if nv >= 50_000 {
            P { g0: 0.07, rate: 0.0008, stop_u: 250, ..base }
        } else {
            let (giveup, max_flips) = if nv <= 6000 {
                (vec![(1 << 26, 4), (1 << 29, 1)], 4_000_000_000)
            } else if nv <= 8500 {
                (vec![(1 << 25, 8), (1 << 26, 6), (1 << 28, 2)], 3_000_000_000)
            } else {
                (vec![(1 << 26, 14), (1 << 28, 6), (1 << 29, 2), (1 << 30, 1)], 4_000_000_000)
            };
            P { sp: false, cb: 2.2, max_flips, attempts: 1, giveup, ..base }
        }
    }
}

#[derive(Default, Debug)]
pub struct Stats {
    pub attempts: usize,
    pub sp_it: usize,
    pub sp_u: usize,
    pub flips: u64,
    pub refreshes: usize,
    pub refresh_skips: usize,
}

pub struct Inst {
    pub nv: usize,
    pub nvx: usize,
    pub nc: usize,
    pub lits: Vec<u32>,
    pub deg: Vec<u32>,
    pub off: Vec<u32>,
    pub occ: Vec<u32>,
}

pub fn build(ch: &Challenge) -> Inst {
    let nv = ch.num_variables;
    let m = ch.clauses.len();
    let mut lits = vec![0u32; 3 * m + 3];
    let mut special: Vec<usize> = Vec::new();
    let mut nc = 0usize;
    unsafe {
        let lp = lits.as_mut_ptr();
        for (i, c) in ch.clauses.iter().enumerate() {
            let (a, b, d) = (*c.get_unchecked(0), *c.get_unchecked(1), *c.get_unchecked(2));
            let ea = (((a.abs() - 1) as u32) << 1) | (a > 0) as u32;
            let eb = (((b.abs() - 1) as u32) << 1) | (b > 0) as u32;
            let ed = (((d.abs() - 1) as u32) << 1) | (d > 0) as u32;
            *lp.add(3 * nc) = ea;
            *lp.add(3 * nc + 1) = eb;
            *lp.add(3 * nc + 2) = ed;
            let same = ((ea >> 1) == (eb >> 1)) | ((ea >> 1) == (ed >> 1)) | ((eb >> 1) == (ed >> 1));
            nc += (!same) as usize;
            if same { special.push(i); }
        }
    }
    lits.truncate(3 * nc);
    let mut nvx = nv;
    for &i in &special {
        let mut l = [0u32; 3];
        let mut k = 0;
        let mut taut = false;
        for &x in &ch.clauses[i] {
            let e = (((x.abs() - 1) as u32) << 1) | (x > 0) as u32;
            if l[..k].contains(&e) { continue; }
            if l[..k].contains(&(e ^ 1)) { taut = true; break; }
            l[k] = e;
            k += 1;
        }
        if taut { continue; }
        while k < 3 { l[k] = ((nvx as u32) << 1) | 1; nvx += 1; k += 1; }
        lits.extend_from_slice(&l);
    }
    let nc = lits.len() / 3;
    let ne = 3 * nc;
    let mut deg = vec![0u32; 2 * nvx];
    let mut off = vec![0u32; 2 * nvx + 1];
    unsafe {
        let lp = lits.as_ptr();
        let dp = deg.as_mut_ptr();
        for e in 0..ne { *dp.add(*lp.add(e) as usize) += 1; }
        for l in 0..2 * nvx { off[l + 1] = off[l] + ((*dp.add(l) + 3) & !3); }
    }
    let mut occ = vec![nc as u32; off[2 * nvx] as usize];
    unsafe {
        let lp = lits.as_ptr();
        let mut pos = off.clone();
        let pp = pos.as_mut_ptr();
        let oc = occ.as_mut_ptr();
        for c in 0..nc {
            for q in 0..3 {
                let l = *lp.add(3 * c + q) as usize;
                let k = *pp.add(l);
                *oc.add(k as usize) = c as u32;
                *pp.add(l) = k + 1;
            }
        }
    }
    Inst { nv, nvx, nc, lits, deg, off, occ }
}

#[inline(always)]
unsafe fn g<T: Copy>(v: &[T], i: usize) -> T { *v.get_unchecked(i) }
#[inline(always)]
unsafe fn gm<T>(v: &mut [T], i: usize) -> &mut T { v.get_unchecked_mut(i) }

pub fn unsat_count(inst: &Inst, x: &[u8]) -> usize {
    let mut u = 0usize;
    let lp = inst.lits.as_ptr();
    let xp = x.as_ptr();
    #[inline(always)]
    unsafe fn one(lp: *const u32, xp: *const u8, c: usize) -> usize {
        let l0 = *lp.add(3 * c);
        let l1 = *lp.add(3 * c + 1);
        let l2 = *lp.add(3 * c + 2);
        ((*xp.add((l0 >> 1) as usize) ^ (l0 & 1) as u8)
            & (*xp.add((l1 >> 1) as usize) ^ (l1 & 1) as u8)
            & (*xp.add((l2 >> 1) as usize) ^ (l2 & 1) as u8)) as usize
    }
    unsafe {
        let mut c = 0;
        #[inline(always)]
        unsafe fn one4(lp: *const u32, xp: *const u8, c: usize) -> usize {
            one(lp, xp, c) + one(lp, xp, c + 1) + one(lp, xp, c + 2) + one(lp, xp, c + 3)
        }
        while c + 16 <= inst.nc {
            u += one4(lp, xp, c) + one4(lp, xp, c + 4) + one4(lp, xp, c + 8) + one4(lp, xp, c + 12);
            c += 16;
        }
        while c < inst.nc { u += one(lp, xp, c); c += 1; }
    }
    u
}

fn rand_om(ne: usize, rng: &mut SmallRng, warm: bool) -> Vec<f32> {
    // Start warnings away from saturation without changing the RNG count.
    let (hi, span) = if warm { (0.85f32, 0.20f32) } else { (1.0, 0.999) };
    let mut om = vec![0f32; ne];
    for ch in om.chunks_exact_mut(4) {
        for h in 0..2 {
            let r = rng.gen::<u64>();
            ch[2 * h] = hi - ((r >> 40) as f32) * (1.0 / 16777216.0) * span;
            ch[2 * h + 1] = hi - (((r >> 8) & 0xffffff) as f32) * (1.0 / 16777216.0) * span;
        }
    }
    om
}

#[inline(always)]
unsafe fn unsat_count_transposed(lp: *const u32, xp: *const u8, nc: usize, nc4: usize) -> usize {
    #[inline(always)]
    unsafe fn one(lp: *const u32, xp: *const u8, nc4: usize, c: usize) -> usize {
        let l0 = *lp.add(c);
        let l1 = *lp.add(nc4 + c);
        let l2 = *lp.add(2 * nc4 + c);
        ((*xp.add((l0 >> 1) as usize) ^ (l0 & 1) as u8)
            & (*xp.add((l1 >> 1) as usize) ^ (l1 & 1) as u8)
            & (*xp.add((l2 >> 1) as usize) ^ (l2 & 1) as u8)) as usize
    }
    #[inline(always)]
    unsafe fn one4(lp: *const u32, xp: *const u8, nc4: usize, c: usize) -> usize {
        one(lp, xp, nc4, c) + one(lp, xp, nc4, c + 1)
            + one(lp, xp, nc4, c + 2) + one(lp, xp, nc4, c + 3)
    }
    let mut u = 0usize;
    let mut c = 0usize;
    while c + 16 <= nc {
        u += one4(lp, xp, nc4, c) + one4(lp, xp, nc4, c + 4)
            + one4(lp, xp, nc4, c + 8) + one4(lp, xp, nc4, c + 12);
        c += 16;
    }
    while c < nc { u += one(lp, xp, nc4, c); c += 1; }
    u
}

const REFRESH_SAMPLE_STRIDE: usize = 256;
const REFRESH_SAMPLE_OFFSET: usize = 57;
const MAX_REFRESH_SKIPS: usize = 2;
const REFRESH_REL_ERROR: f32 = 1.0 / 4096.0;

#[inline(never)]
fn remap_first_touch(ls: &mut [u32], nv: usize, nc4: usize) -> Vec<u32> {
    let mut old_to_new = vec![u32::MAX; nv];
    // Reserve sampled variables and their original slots.
    for v in (REFRESH_SAMPLE_OFFSET..nv).step_by(REFRESH_SAMPLE_STRIDE) {
        old_to_new[v] = v as u32;
    }
    let mut next = 0usize;
    let mut assign = |slot: &mut u32| {
        if *slot == u32::MAX {
            while next % REFRESH_SAMPLE_STRIDE == REFRESH_SAMPLE_OFFSET {
                next += 1;
            }
            *slot = next as u32;
            next += 1;
        }
    };

    // Follow the packed traversal order, leaving auxiliary variables and padding intact.
    for c in (0..nc4).step_by(4) {
        for q in 0..3 {
            let base = q * nc4 + c;
            for k in 0..4 {
                let literal = &mut ls[base + k];
                let v = (*literal >> 1) as usize;
                if let Some(slot) = old_to_new.get_mut(v) {
                    assign(slot);
                    *literal = (*slot << 1) | (*literal & 1);
                }
            }
        }
    }
    // Complete the permutation in original variable order.
    for slot in &mut old_to_new {
        assign(slot);
    }

    #[cfg(debug_assertions)]
    {
        let mut seen = vec![false; nv];
        for (old, &new) in old_to_new.iter().enumerate() {
            let new = new as usize;
            debug_assert!(new < nv);
            debug_assert!(!seen[new]);
            seen[new] = true;
            if old % REFRESH_SAMPLE_STRIDE == REFRESH_SAMPLE_OFFSET {
                debug_assert_eq!(new, old);
            }
        }
    }
    old_to_new
}

#[inline(always)]
fn update_biases(pm: f32, pp: f32, o0: f32, o1: f32, lam1: f32, lg: f32) -> (f32, f32, bool) {
    let pip = (1.0 - pp) * pm;
    let pim = (1.0 - pm) * pp;
    let inv = 1.0 / fmax(pip + pim + pp * pm, 1e-30);
    let wp = pip * inv;
    let wm = pim * inv;
    let h1 = lam1 * o1 + lg * wp;
    let h0 = lam1 * o0 + lg * wm;
    (h0, h1, wp > wm)
}

// Keep eleven explicit mantissa bits and shift the exponent range to
// fit a signed i16. The lower bound is the first such f32 above 1e-6.
const OM_MIN_BITS: u32 = 0x35864000;
const OM_BIAS: i32 = 0x38000000;
const OM_ROUND_BIAS: i32 = OM_BIAS - 0x800;

#[inline(always)]
fn encode_message(value: f32) -> i16 {
    let bits = value.max(f32::from_bits(OM_MIN_BITS)).min(1.0).to_bits() as i32;
    ((bits - OM_ROUND_BIAS) >> 12) as i16
}

#[inline(always)]
fn decode_message(code: i16) -> f32 {
    f32::from_bits((OM_BIAS + ((code as i32) << 12)) as u32)
}

#[inline(always)]
unsafe fn read_message<const COMPACT: bool>(omp: *const f32, index: usize) -> f32 {
    if COMPACT {
        decode_message(*omp.cast::<i16>().add(index))
    } else {
        *omp.add(index)
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn load_message4(src: *const i16) -> core::arch::x86_64::__m128 {
    use core::arch::x86_64::*;
    // MOVQ reads exactly four codes without requiring SIMD alignment.
    let codes = _mm_loadl_epi64(src.cast::<__m128i>());
    let high = _mm_unpacklo_epi16(_mm_setzero_si128(), codes);
    let delta = _mm_srai_epi32::<4>(high);
    _mm_castsi128_ps(_mm_add_epi32(delta, _mm_set1_epi32(OM_BIAS)))
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn store_message4(dst: *mut i16, on: core::arch::x86_64::__m128) -> core::arch::x86_64::__m128 {
    use core::arch::x86_64::*;
    // The caller applies MAXPS with the aligned floor, including NaN fallback.
    let bounded = _mm_min_ps(on, _mm_set1_ps(1.0));
    let rounded = _mm_sub_epi32(_mm_castps_si128(bounded), _mm_set1_epi32(OM_ROUND_BIAS));
    let lanes = _mm_srai_epi32::<12>(rounded);
    // All codes lie in [-10140, 30720], so signed packing is exact.
    let codes = _mm_packs_epi32(lanes, lanes);
    _mm_storel_epi64(dst.cast::<__m128i>(), codes);
    let bits = _mm_add_epi32(_mm_slli_epi32::<12>(lanes), _mm_set1_epi32(OM_BIAS));
    _mm_castsi128_ps(bits)
}

struct RefreshProbe {
    edges: Vec<(usize, usize)>,
    reference: Vec<[f32; 2]>,
    incremental: Vec<[f32; 2]>,
}

impl RefreshProbe {
    fn new(literals: &[u32], nv: usize) -> Self {
        let sampled_vars = (REFRESH_SAMPLE_OFFSET..nv).step_by(REFRESH_SAMPLE_STRIDE).len();
        let mut edges = Vec::with_capacity(literals.len() / REFRESH_SAMPLE_STRIDE);
        for (edge, &literal) in literals.iter().enumerate() {
            let literal = literal as usize;
            let v = literal >> 1;
            if v < nv && v % REFRESH_SAMPLE_STRIDE == REFRESH_SAMPLE_OFFSET {
                let sample = (v / REFRESH_SAMPLE_STRIDE) * 2 + (literal & 1);
                edges.push((edge, sample));
            }
        }
        Self {
            edges,
            reference: vec![[0.0; 2]; sampled_vars],
            incremental: vec![[0.0; 2]; sampled_vars],
        }
    }

    // The pointer addresses one entry per edge, i16 for COMPACT, f32 otherwise.
    unsafe fn agrees<const COMPACT: bool>(
        &mut self, pr: &[f32], hp: &[f32], hm: &[f32], omp: *const f32, lam1: f32, lg: f32,
    ) -> bool {
        if self.edges.is_empty() { return false; }
        for (i, reference) in self.reference.iter_mut().enumerate() {
            let v = REFRESH_SAMPLE_OFFSET + i * REFRESH_SAMPLE_STRIDE;
            let pm = pr[2 * v];
            let pp = pr[2 * v + 1];
            let (o0, o1) = (hm[v], hp[v]);
            let (h0, h1, _) = update_biases(pm, pp, o0, o1, lam1, lg);
            *reference = [1.0 - h0, 1.0 - h1];
            self.incremental[i] = [
                pm * (reference[0] / (1.0 - o0)),
                pp * (reference[1] / (1.0 - o1)),
            ];
        }
        let products = self.reference.as_flattened_mut();
        // Accumulate sampled messages in the same order as a full refresh.
        for &(edge, sample) in &self.edges {
            products[sample] *= read_message::<COMPACT>(omp, edge);
        }
        self.incremental.as_flattened().iter().zip(products.iter()).all(|(&actual, &expected)| {
            expected.is_finite()
                && (actual - expected).abs() <= REFRESH_REL_ERROR * expected.abs().max(1e-30)
        })
    }
}

pub fn spr(inst: &Inst, p: &P, rng: &mut SmallRng, st: &mut Stats) -> Vec<u8> {
    spr_kernel::<false>(inst, p, rng, st, false)
}

fn spr_kernel<const FUSED_REFRESH: bool>(
    inst: &Inst, p: &P, rng: &mut SmallRng, st: &mut Stats, probe_refresh: bool,
) -> Vec<u8> {
    let (nv, nvx, nc) = (inst.nv, inst.nvx, inst.nc);
    let nc4 = (nc + 3) & !3;
    let mut ls = vec![(nvx as u32) << 1; 3 * nc4];
    let mut conflict_blocks = Vec::new();
    {
        // Literal indices do not change between sweeps. Record only the blocks
        // that must read back changed probabilities during ordered scatter.
        let mut seen_in_block = vec![u32::MAX; 2 * nvx + 2];
        unsafe {
            let lsm = ls.as_mut_ptr();
            let ilp = inst.lits.as_ptr();
            let mut c = 0;
            while c + 4 <= nc {
                let mut conflict = false;
                for k in 0..4 {
                    for q in 0..3 {
                        let literal = *ilp.add(3 * (c + k) + q);
                        *lsm.add(q * nc4 + c + k) = literal;
                        let seen = seen_in_block.get_unchecked_mut(literal as usize);
                        conflict |= *seen == c as u32;
                        *seen = c as u32;
                    }
                }
                if conflict { conflict_blocks.push(c); }
                c += 4;
            }
            if c < nc {
                // Padding shares a single literal index across the three positions.
                conflict_blocks.push(c);
            }
            while c < nc {
                for q in 0..3 { *lsm.add(q * nc4 + c) = *ilp.add(3 * c + q); }
                c += 1;
            }
        }
    }
    const ENABLE_ZERO_DAMP: bool = true;
    let d = p.damp;
    let zero_damp = cfg!(target_arch = "x86_64") && ENABLE_ZERO_DAMP && d == 0.0;
    let use_packed = FUSED_REFRESH && zero_damp && nvx < (1 << 17);
    let old_to_new = (use_packed && nv % 16 == 0).then(|| remap_first_touch(&mut ls, nv, nc4));
    let mut refresh_probe = (FUSED_REFRESH && probe_refresh).then(|| RefreshProbe::new(&ls, nv));
    let mut consecutive_skips = 0;
    // Compress the reinforcement schedule only on the first large-instance
    // attempt. A restart retains the broad initialization and gentler ramp.
    let accelerate = probe_refresh && st.attempts == 1;
    let (rate, lam) = if accelerate { (0.0011, 0.13) } else { (p.rate, p.lam) };
    let initial_om = rand_om(3 * nc4, rng, accelerate);
    let (mut om, mut compact_om) = if use_packed {
        let codes: Vec<i16> = initial_om.iter().copied().map(encode_message).collect();
        drop(initial_om);
        (Vec::new(), codes)
    } else {
        (initial_om, Vec::new())
    };
    let mut pr = vec![1f32; 2 * nvx + 2];
    let mut hp = vec![0f32; nvx + 1];
    let mut hm = vec![0f32; nvx + 1];
    for dv in nv..nvx { hm[dv] = 1.0; }
    let mut x = vec![0u8; nvx];
    let mut best = vec![0u8; nvx];
    let mut best_u = usize::MAX;
    let mut best_it = 0;
    let (mut prev_u, mut prev_it, mut next_check) = (usize::MAX, 0, p.check);
    let (mut older_it, mut older_u) = (0, usize::MAX);
    let mut extension: Option<(usize, usize)> = None;
    let mut it = 0;
    let d1 = 1.0 - d;
    let lam1 = 1.0 - lam;
    let prp = pr.as_mut_ptr();
    // SAFETY: Both vectors remain live and neither is resized or borrowed again.
    // Packed accesses cast the opaque f32 pointer back to i16 before any offset
    // or dereference. Only the active allocation is accessed through omp.
    let omp = if use_packed {
        compact_om.as_mut_ptr().cast::<f32>()
    } else {
        om.as_mut_ptr()
    };
    let lsp = ls.as_ptr();
    let hpp = hp.as_mut_ptr();
    let hmp = hm.as_mut_ptr();
    let ne = 3 * nc4;
    #[cfg(target_arch = "x86_64")]
    #[repr(C, align(32))]
    struct Block([u8; 32]);
    #[cfg(target_arch = "x86_64")]
    let packed = use_packed.then(|| {
        let mut blocks = Vec::with_capacity(nc4 / 4);
        for c in (0..nc4).step_by(4) {
            let mut bytes = [0u8; 32];
            let mut key = 0u16;
            for q in 0..3 {
                for j in 0..2 {
                    let i = q * nc4 + c + 2 * j;
                    let a = ls[i];
                    let b = ls[i + 1];
                    let w = (a as u64) | ((b as u64) << 22);
                    let off = 10 * q + 5 * j;
                    bytes[off..off + 5].copy_from_slice(&w.to_le_bytes()[..5]);
                    let signs = (a & 1) | ((b & 1) << 1);
                    key |= (signs as u16) << (4 * q + 2 * j);
                }
            }
            bytes[30..].copy_from_slice(&key.to_le_bytes());
            blocks.push(Block(bytes));
        }
        blocks
    });
    unsafe fn refresh<const COMPACT: bool>(prp: *mut f32, hpp: *const f32, hmp: *const f32, omp: *const f32, lsp: *const u32, first_v: usize, nvx: usize, ne: usize) {
        let mut v = first_v;
        while v + 4 <= nvx + 1 {
            for k in 0..4 {
                *prp.add(2 * (v + k)) = 1.0 - *hmp.add(v + k);
                *prp.add(2 * (v + k) + 1) = 1.0 - *hpp.add(v + k);
            }
            v += 4;
        }
        while v <= nvx {
            *prp.add(2 * v) = 1.0 - *hmp.add(v);
            *prp.add(2 * v + 1) = 1.0 - *hpp.add(v);
            v += 1;
        }
        #[inline(always)]
        unsafe fn mul4<const COMPACT: bool>(prp: *mut f32, omp: *const f32, lsp: *const u32, e: usize) {
            for k in 0..4 {
                *prp.add(*lsp.add(e + k) as usize) *= read_message::<COMPACT>(omp, e + k);
            }
        }
        let mut e = 0;
        while e + 16 <= ne {
            mul4::<COMPACT>(prp, omp, lsp, e);
            mul4::<COMPACT>(prp, omp, lsp, e + 4);
            mul4::<COMPACT>(prp, omp, lsp, e + 8);
            mul4::<COMPACT>(prp, omp, lsp, e + 12);
            e += 16;
        }
        while e < ne {
            mul4::<COMPACT>(prp, omp, lsp, e);
            e += 4;
        }
    }
    unsafe {
        if use_packed {
            refresh::<true>(prp, hpp, hmp, omp, lsp, 0, nvx, ne);
        } else {
            refresh::<false>(prp, hpp, hmp, omp, lsp, 0, nvx, ne);
        }
        st.refreshes += 1;
        while it < p.maxit {
            it += 1;
            let gamma = (p.g0 + rate * it as f32).min(p.gmax);
            // Each lane is one clause. Gather all twelve old cavity states
            // before modifying any product. Duplicate literals and padding
            // take the ordered scalar scatter below.
            #[cfg(target_arch = "x86_64")]
            #[inline(always)]
            unsafe fn blk<const DISTINCT: bool, const ZERO: bool, const PACKED: bool>(
                lsp: *const u32, prp: *mut f32, omp: *mut f32, nc4: usize, c: usize, d: f32, d1: f32,
            ) {
                use core::arch::x86_64::*;
                #[inline(always)]
                unsafe fn gather(pr: *const f32, a: u32, b: u32) -> __m128 {
                    // Every variable including the padding slot has two f32 products.
                    let lo = _mm_loadl_epi64(pr.add((a & !1) as usize).cast());
                    let hi = _mm_loadl_epi64(pr.add((b & !1) as usize).cast());
                    _mm_castsi128_ps(_mm_unpacklo_epi64(lo, hi))
                }
                static SIGN_MASKS: [[u32; 4]; 16] = {
                    let mut masks = [[0u32; 4]; 16];
                    let mut key = 0usize;
                    while key < 16 {
                        let mut k = 0usize;
                        while k < 4 {
                            masks[key][k] = 0u32.wrapping_sub(((key >> k) & 1) as u32);
                            k += 1;
                        }
                        key += 1;
                    }
                    masks
                };
                #[inline(always)]
                unsafe fn decode_pair(p: *const u8) -> (u32, u32) {
                    // The overlapping loads cover bits 0..31 and 8..39.
                    let x = p.cast::<u32>().read_unaligned();
                    let y = p.add(1).cast::<u32>().read_unaligned();
                    (x & 0x3ffff, y >> 14)
                }
                let (base, stride, key) = if PACKED {
                    // The last pair ends at byte 29, followed by the sign key.
                    let p = lsp.cast::<Block>().add(c / 4).cast::<u8>();
                    let key = p.add(30).cast::<u16>().read_unaligned() as usize;
                    (p, 10, key)
                } else {
                    (lsp.add(c).cast::<u8>(), nc4 * core::mem::size_of::<u32>(), 0)
                };
                let mut ls = [[0u32; 4]; 3];
                let mut pp = [_mm_setzero_ps(); 3];
                let mut om = pp;
                let mut r = pp;
                let one = _mm_set1_ps(1.0);
                for q in 0..3 {
                    let lp = base.add(q * stride);
                    let ids = if PACKED {
                        let (a0, b0) = decode_pair(lp);
                        let (a1, b1) = decode_pair(lp.add(5));
                        [a0, b0, a1, b1]
                    } else {
                        lp.cast::<[u32; 4]>().read()
                    };
                    ls[q] = ids;
                    let a = gather(prp, ids[0], ids[1]);
                    let b = gather(prp, ids[2], ids[3]);
                    let neg = _mm_shuffle_ps::<0x88>(a, b);
                    let pos = _mm_shuffle_ps::<0xdd>(a, b);
                    let mask = if PACKED {
                        let bits = (key >> (4 * q)) & 15;
                        _mm_castsi128_ps(_mm_loadu_si128(SIGN_MASKS.as_ptr().add(bits).cast()))
                    } else {
                        let index = _mm_loadu_si128(lp.cast());
                        _mm_castsi128_ps(_mm_srai_epi32::<31>(_mm_slli_epi32::<31>(index)))
                    };
                    let swap = _mm_and_ps(mask, _mm_xor_ps(neg, pos));
                    pp[q] = _mm_xor_ps(neg, swap);
                    let opposite = _mm_xor_ps(pos, swap);
                    om[q] = if PACKED {
                        load_message4(omp.cast::<i16>().add(q * nc4 + c))
                    } else {
                        _mm_loadu_ps(omp.add(q * nc4 + c))
                    };
                    let n = _mm_mul_ps(_mm_sub_ps(one, opposite), pp[q]);
                    let den = _mm_add_ps(n, _mm_mul_ps(opposite, om[q]));
                    r[q] = _mm_div_ps(n, _mm_max_ps(den, _mm_set1_ps(1e-30)));
                }
                let pe = [_mm_mul_ps(r[1], r[2]), _mm_mul_ps(r[0], r[2]), _mm_mul_ps(r[0], r[1])];
                for q in 0..3 {
                    let t = _mm_sub_ps(one, pe[q]);
                    let update = if ZERO && PACKED {
                        // Every stored code decodes to a positive, finite message.
                        t
                    } else if ZERO {
                        // Old messages have a positive floor. Mask +Inf and NaN
                        // so MAXPS selects the same floor as the damped expression.
                        let valid = _mm_cmplt_ps(om[q], _mm_set1_ps(f32::INFINITY));
                        _mm_and_ps(t, valid)
                    } else {
                        let from_pe = _mm_mul_ps(_mm_set1_ps(d1), t);
                        _mm_add_ps(_mm_mul_ps(_mm_set1_ps(d), om[q]), from_pe)
                    };
                    let floor = if PACKED { f32::from_bits(OM_MIN_BITS) } else { 1e-6 };
                    let on = _mm_max_ps(update, _mm_set1_ps(floor));
                    let on = if PACKED {
                        store_message4(omp.cast::<i16>().add(q * nc4 + c), on)
                    } else {
                        _mm_storeu_ps(omp.add(q * nc4 + c), on);
                        on
                    };
                    // Use the stored value in the rolling product as well.
                    let ratio = _mm_div_ps(on, om[q]);
                    let scaled = if DISTINCT { _mm_mul_ps(pp[q], ratio) } else { ratio };
                    let mut lane = [0.0f32; 4];
                    _mm_storeu_ps(lane.as_mut_ptr(), scaled);
                    for k in 0..4 {
                        let dst = prp.add(ls[q][k] as usize);
                        if DISTINCT { *dst = lane[k]; } else { *dst *= lane[k]; }
                    }
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            #[inline(always)]
            unsafe fn blk<const DISTINCT: bool>(
                lsp: *const u32, prp: *mut f32, omp: *mut f32, nc4: usize, c: usize, d: f32, d1: f32,
            ) {
                let mut l = [[0u32; 4]; 3];
                let mut pp = [[0f32; 4]; 3];
                let mut bv = [[0f32; 4]; 3];
                let mut o = [[0f32; 4]; 3];
                for q in 0..3 {
                    for k in 0..4 {
                        let li = *lsp.add(q * nc4 + c + k);
                        l[q][k] = li;
                        // The two polarities are adjacent f32 values.
                        let pair = prp.add((li & !1) as usize).cast::<[f32; 2]>().read();
                        let sign = (li & 1) as usize;
                        pp[q][k] = pair[sign];
                        bv[q][k] = pair[sign ^ 1];
                        o[q][k] = *omp.add(q * nc4 + c + k);
                    }
                }
                let mut r = [[0f32; 4]; 3];
                for q in 0..3 {
                    for k in 0..4 {
                        let n = (1.0 - bv[q][k]) * pp[q][k];
                        r[q][k] = n / fmax(n + bv[q][k] * o[q][k], 1e-30);
                    }
                }
                let mut pe = [[0f32; 4]; 3];
                for k in 0..4 {
                    pe[0][k] = r[1][k] * r[2][k];
                    pe[1][k] = r[0][k] * r[2][k];
                    pe[2][k] = r[0][k] * r[1][k];
                }
                let mut ratio = [[0f32; 4]; 3];
                for q in 0..3 {
                    for k in 0..4 {
                        let on = fmax(d * o[q][k] + d1 * (1.0 - pe[q][k]), 1e-6);
                        *omp.add(q * nc4 + c + k) = on;
                        ratio[q][k] = on / o[q][k];
                    }
                }
                for q in 0..3 {
                    for k in 0..4 {
                        let dst = prp.add(l[q][k] as usize);
                        let before = if DISTINCT { pp[q][k] } else { *dst };
                        *dst = before * ratio[q][k];
                    }
                }
            }
            #[inline(always)]
            unsafe fn sweep<const ZERO: bool, const PACKED: bool>(
                lsp: *const u32, prp: *mut f32, omp: *mut f32, nc4: usize,
                conflict_blocks: &[usize], d: f32, d1: f32,
            ) {
                #[cfg(target_arch = "x86_64")]
                let (distinct, ordered) = (blk::<true, ZERO, PACKED>, blk::<false, ZERO, PACKED>);
                #[cfg(not(target_arch = "x86_64"))]
                let (distinct, ordered) = (blk::<true>, blk::<false>);
                let mut c = 0;
                for stop in conflict_blocks.iter().copied().chain(std::iter::once(nc4)) {
                    while c + 16 <= stop {
                        distinct(lsp, prp, omp, nc4, c, d, d1);
                        distinct(lsp, prp, omp, nc4, c + 4, d, d1);
                        distinct(lsp, prp, omp, nc4, c + 8, d, d1);
                        distinct(lsp, prp, omp, nc4, c + 12, d, d1);
                        c += 16;
                    }
                    while c < stop {
                        distinct(lsp, prp, omp, nc4, c, d, d1);
                        c += 4;
                    }
                    if c == nc4 { break; }
                    ordered(lsp, prp, omp, nc4, c, d, d1);
                    c += 4;
                }
            }
            if zero_damp {
                #[cfg(target_arch = "x86_64")]
                if let Some(blocks) = &packed {
                    let ptr = blocks.as_ptr().cast::<u32>();
                    sweep::<true, true>(ptr, prp, omp, nc4, &conflict_blocks, d, d1);
                } else {
                    sweep::<true, false>(lsp, prp, omp, nc4, &conflict_blocks, d, d1);
                }
            } else {
                sweep::<false, false>(lsp, prp, omp, nc4, &conflict_blocks, d, d1);
            }
            let lg = lam * gamma;
            #[inline(always)]
            unsafe fn var<const RESET_PR: bool, const WRITE_X: bool>(prp: *mut f32, hpp: *mut f32, hmp: *mut f32, xp: *mut u8, v: usize, lam1: f32, lg: f32) {
                let pm = *prp.add(2 * v);
                let pp = *prp.add(2 * v + 1);
                let o1 = *hpp.add(v);
                let o0 = *hmp.add(v);
                let (h0, h1, assignment) = update_biases(pm, pp, o0, o1, lam1, lg);
                *hpp.add(v) = h1;
                *hmp.add(v) = h0;
                if WRITE_X { *xp.add(v) = assignment as u8; }
                if RESET_PR {
                    *prp.add(2 * v) = 1.0 - h0;
                    *prp.add(2 * v + 1) = 1.0 - h1;
                } else {
                    *prp.add(2 * v) = pm * ((1.0 - h0) / (1.0 - o0));
                    *prp.add(2 * v + 1) = pp * ((1.0 - h1) / (1.0 - o1));
                }
            }
            #[cfg(target_arch = "x86_64")]
            #[inline(always)]
            unsafe fn var4<const RESET_PR: bool, const WRITE_X: bool>(prp: *mut f32, hpp: *mut f32, hmp: *mut f32, xp: *mut u8, v: usize, lam1: f32, lg: f32) {
                use core::arch::x86_64::*;
                let prod = prp.add(2 * v);
                let lo = _mm_loadu_ps(prod);
                let hi = _mm_loadu_ps(prod.add(4));
                let pm = _mm_shuffle_ps::<0x88>(lo, hi);
                let pp = _mm_shuffle_ps::<0xdd>(lo, hi);
                let o0 = _mm_loadu_ps(hmp.add(v));
                let o1 = _mm_loadu_ps(hpp.add(v));
                let one = _mm_set1_ps(1.0f32);
                let eps30 = _mm_set1_ps(1e-30f32);
                let lam1 = _mm_set1_ps(lam1);
                let lg = _mm_set1_ps(lg);
                let pip = _mm_mul_ps(_mm_sub_ps(one, pp), pm);
                let pim = _mm_mul_ps(_mm_sub_ps(one, pm), pp);
                let den = _mm_add_ps(_mm_add_ps(pip, pim), _mm_mul_ps(pp, pm));
                let inv = _mm_div_ps(one, _mm_max_ps(den, eps30));
                let wp = _mm_mul_ps(pip, inv);
                let wm = _mm_mul_ps(pim, inv);
                let h1 = _mm_add_ps(_mm_mul_ps(lam1, o1), _mm_mul_ps(lg, wp));
                let h0 = _mm_add_ps(_mm_mul_ps(lam1, o0), _mm_mul_ps(lg, wm));
                _mm_storeu_ps(hpp.add(v), h1);
                _mm_storeu_ps(hmp.add(v), h0);
                if WRITE_X {
                    let mask = _mm_castps_si128(_mm_cmpgt_ps(wp, wm));
                    let bits = _mm_srli_epi32::<31>(mask);
                    let words = _mm_packs_epi32(bits, bits);
                    let bytes = _mm_packus_epi16(words, words);
                    xp.add(v).cast::<i32>().write_unaligned(_mm_cvtsi128_si32(bytes));
                }
                let a = _mm_sub_ps(one, h0);
                let b = _mm_sub_ps(one, h1);
                let (next_m, next_p) = if RESET_PR {
                    (a, b)
                } else {
                    (
                        _mm_mul_ps(pm, _mm_div_ps(a, _mm_sub_ps(one, o0))),
                        _mm_mul_ps(pp, _mm_div_ps(b, _mm_sub_ps(one, o1))),
                    )
                };
                _mm_storeu_ps(prod, _mm_unpacklo_ps(next_m, next_p));
                _mm_storeu_ps(prod.add(4), _mm_unpackhi_ps(next_m, next_p));
            }
            #[cfg(not(target_arch = "x86_64"))]
            #[inline(always)]
            unsafe fn var4<const RESET_PR: bool, const WRITE_X: bool>(prp: *mut f32, hpp: *mut f32, hmp: *mut f32, xp: *mut u8, v: usize, lam1: f32, lg: f32) {
                for k in 0..4 { var::<RESET_PR, WRITE_X>(prp, hpp, hmp, xp, v + k, lam1, lg); }
            }
            #[inline(always)]
            unsafe fn vars<const RESET_PR: bool, const WRITE_X: bool>(prp: *mut f32, hpp: *mut f32, hmp: *mut f32, xp: *mut u8, nv: usize, lam1: f32, lg: f32) {
                let mut v = 0;
                while v + 16 <= nv {
                    var4::<RESET_PR, WRITE_X>(prp, hpp, hmp, xp, v, lam1, lg);
                    var4::<RESET_PR, WRITE_X>(prp, hpp, hmp, xp, v + 4, lam1, lg);
                    var4::<RESET_PR, WRITE_X>(prp, hpp, hmp, xp, v + 8, lam1, lg);
                    var4::<RESET_PR, WRITE_X>(prp, hpp, hmp, xp, v + 12, lam1, lg);
                    v += 16;
                }
                while v < nv { var::<RESET_PR, WRITE_X>(prp, hpp, hmp, xp, v, lam1, lg); v += 1; }
            }
            let xp = x.as_mut_ptr();
            if FUSED_REFRESH {
                let mut refresh_due = it % p.refresh == 0;
                if refresh_due && consecutive_skips < MAX_REFRESH_SKIPS {
                    if let Some(probe) = &mut refresh_probe {
                        // Compare both versions of the impending bias update
                        // before either overwrites the current products.
                        let probabilities = std::slice::from_raw_parts(prp, pr.len());
                        let hplus = std::slice::from_raw_parts(hpp, hp.len());
                        let hminus = std::slice::from_raw_parts(hmp, hm.len());
                        let agrees = if use_packed {
                            probe.agrees::<true>(probabilities, hplus, hminus, omp, lam1, lg)
                        } else {
                            probe.agrees::<false>(probabilities, hplus, hminus, omp, lam1, lg)
                        };
                        if agrees {
                            consecutive_skips += 1;
                            st.refresh_skips += 1;
                            refresh_due = false;
                        }
                    }
                }
                if refresh_due {
                    if it == next_check {
                        vars::<true, true>(prp, hpp, hmp, xp, nv, lam1, lg);
                    } else {
                        vars::<true, false>(prp, hpp, hmp, xp, nv, lam1, lg);
                    }
                    if use_packed {
                        refresh::<true>(prp, hpp, hmp, omp, lsp, nv, nvx, ne);
                    } else {
                        refresh::<false>(prp, hpp, hmp, omp, lsp, nv, nvx, ne);
                    }
                    consecutive_skips = 0;
                    st.refreshes += 1;
                } else if it == next_check {
                    vars::<false, true>(prp, hpp, hmp, xp, nv, lam1, lg);
                } else {
                    vars::<false, false>(prp, hpp, hmp, xp, nv, lam1, lg);
                }
            } else {
                vars::<false, true>(prp, hpp, hmp, xp, nv, lam1, lg);
                if it % p.refresh == 0 {
                    refresh::<false>(prp, hpp, hmp, omp, lsp, 0, nvx, ne);
                    st.refreshes += 1;
                }
            }
            if it == next_check {
                let u = if FUSED_REFRESH {
                    unsat_count_transposed(lsp, xp, nc, nc4)
                } else {
                    unsat_count(inst, &x)
                };
                if u < best_u {
                    best_u = u;
                    best_it = it;
                    // Every check rewrites all real assignments. Both buffers retain zero padding.
                    (x, best) = (best, x);
                    if u == 0 { break; }
                } else {
                    // a140's shorter SP stall window only applies once the
                    // first T5 attempt has a near-enough seed for its full SLS.
                    let short_window = FUSED_REFRESH && probe_refresh && p.stop_u == 250
                        && (251..=500).contains(&best_u);
                    let stall_limit = if short_window { 40 } else { 150 };
                    if it - best_it >= stall_limit { break; }
                }
                if best_u <= p.stop_u {
                    let retry_bonus = use_packed && !accelerate && st.attempts == 2;
                    let can_extend = FUSED_REFRESH && (accelerate || retry_bonus) && p.stop_u == 250
                        && p.maxit.saturating_sub(it) >= 2;
                    if !can_extend { break; }
                    if let Some((t0, u0)) = extension {
                        // The first retry gets exactly one two-sweep interval.
                        if retry_bonus || it - t0 >= 10 { break; }
                        let target = ((u0 + 1) / 2).max(120);
                        if u <= target || u >= prev_u || 16 * (prev_u - u) < u0 { break; }
                        if it - t0 == 8 {
                            // Require strong descent in both preceding two-sweep intervals.
                            let bonus = use_packed && u >= 130
                                && older_it > 0 && older_it < prev_it && prev_it < it
                                && prev_it - older_it == 2 && it - prev_it == 2
                                && older_u != usize::MAX && older_u > prev_u && prev_u > u
                                && 12 * (older_u - prev_u) >= u0 && 12 * (prev_u - u) >= u0;
                            if !bonus { break; }
                        }
                    } else {
                        // Require sustained descent across two prior checkpoints.
                        let fast_enough = (140..=250).contains(&u)
                            && older_it > 0 && older_it < prev_it && prev_it < it
                            && older_u != usize::MAX && older_u > prev_u && prev_u > u
                            && it - older_it >= 4
                            && 32 * (older_u - u) >= u * (it - older_it);
                        if !fast_enough { break; }
                        // Require twice the usual descent rate on the first retry.
                        if retry_bonus && (u < 180 || 16 * (older_u - u) < u * (it - older_it)) {
                            break;
                        }
                        extension = Some((it, u));
                    }
                    next_check = it + 2;
                } else {
                    let mut iv = p.check;
                    if prev_it > 0 && u > p.stop_u && u < prev_u {
                        iv = ((u - p.stop_u) * (it - prev_it) / (prev_u - u)).clamp(1, p.check);
                    }
                    next_check = it + iv;
                }
                older_it = prev_it;
                older_u = prev_u;
                prev_u = u;
                prev_it = it;
            }
        }
    }
    st.sp_it += it;
    st.sp_u = best_u;
    if let Some(old_to_new) = old_to_new {
        // Restore original variable order while retaining zero padding.
        for v in 0..nv {
            x[v] = best[old_to_new[v] as usize];
        }
        return x;
    }
    best
}

#[inline(always)]
fn fmax(a: f32, b: f32) -> f32 { if a > b { a } else { b } }

#[inline(always)]
fn range(r: u32, n: usize) -> usize { ((r as u64 * n as u64) >> 32) as usize }

const SENT: u32 = 0x40 << 24;

pub fn sls(inst: &Inst, p: &P, x: &mut [u8], rng: &mut SmallRng, st: &mut Stats) -> bool {
    let (nvx, nc) = (inst.nvx, inst.nc);
    let mask = nvx.next_power_of_two() - 1;
    let poff = &inst.off[..];
    let mut cs = vec![0u32; nc + 1];
    cs[nc] = SENT;
    let mut brk = vec![0u32; mask + 1];
    let mut ul = vec![0u32; nc + 1];
    let mut pos = vec![0u32; nc + 1];
    let mut len = 0usize;
    let lits = &inst.lits[..];
    let mut wt = [0u32; 64];
    for b in 0..63 { wt[b] = ((1u64 << 22) as f64 * (1.0 + b as f64).powf(-p.cb)).max(1.0) as u32; }
    let mut flips = 0u64;
    unsafe {
        for c in 0..nc {
            let mut s = 0u32;
            for q in 0..3 {
                let l = g(lits, 3 * c + q);
                let t = g(x, (l >> 1) as usize) as u32 ^ (l & 1) ^ 1;
                s = (s + (t << 24)) ^ (t.wrapping_neg() & (l >> 1));
            }
            *gm(&mut cs, c) = s;
            *gm(&mut brk, (s & 0xffffff) as usize) += (s >> 24 == 1) as u32;
            *gm(&mut ul, len) = c as u32;
            *gm(&mut pos, c) = len as u32;
            len += (s == 0) as usize;
        }
        for dv in inst.nv..nvx { *gm(&mut brk, dv) = 63; }
        let csp = cs.as_mut_ptr();
        let bp = brk.as_mut_ptr();
        let ulp = ul.as_mut_ptr();
        let psp = pos.as_mut_ptr();
        let op = inst.occ.as_ptr();
        let ncu = nc as u32;
        let mut rl = rng.clone();
        let mut minlen = usize::MAX;
        let mut gi = 0;
        loop {
            let seg = p.max_flips.min(p.giveup.get(gi).map_or(u64::MAX, |g| g.0));
            while (len > 0) & (flips < seg) {
                *csp.add(nc) = SENT;
                let r = rl.gen::<u64>();
                let c = *ulp.add(range(r as u32, len)) as usize;
                let l0 = g(lits, 3 * c);
                let l1 = g(lits, 3 * c + 1);
                let l2 = g(lits, 3 * c + 2);
                let w0 = g(&wt, (*bp.add((l0 >> 1) as usize) as usize).min(63));
                let w1 = g(&wt, (*bp.add((l1 >> 1) as usize) as usize).min(63));
                let w2 = g(&wt, (*bp.add((l2 >> 1) as usize) as usize).min(63));
                let t = (((r >> 32) as u32 as u64 * (w0 + w1 + w2) as u64) >> 32) as u32;
                let s1 = (t >= w0) as u32;
                let s2 = (t >= w0 + w1) as u32;
                let l = l0 ^ ((l0 ^ l1) & s1.wrapping_neg()) ^ ((l1 ^ l2) & s2.wrapping_neg());
                let v = (l >> 1) as usize;
                let xv = g(x, v) as u32;
                *gm(x, v) = (xv ^ 1) as u8;
                let tl = (v << 1) | (xv ^ 1) as usize;
                let fl = tl ^ 1;
                let vv = v as u32;
                let mut bn = 0u32;
                let mut k = g(poff, tl) as usize;
                let ke = g(poff, tl + 1) as usize;
                while k < ke {
                    for j in 0..4 {
                        let cc = *op.add(k + j);
                        let s = *csp.add(cc as usize);
                        let n = s >> 24;
                        bn += (n == 0) as u32;
                        *bp.add((s & 0xffffff) as usize) -= (n == 1) as u32;
                        *csp.add(cc as usize) = (s + (1 << 24)) ^ vv;
                        let m = (n.wrapping_sub(1) as i32 >> 31) as u32;
                        len -= (m & 1) as usize;
                        let last = *ulp.add(len);
                        let pi = *psp.add((ncu ^ ((cc ^ ncu) & m)) as usize);
                        *ulp.add(len ^ ((pi as usize ^ len) & m as usize)) = last;
                        *psp.add((ncu ^ ((last ^ ncu) & m)) as usize) = pi;
                    }
                    k += 4;
                }
                let mut k = g(poff, fl) as usize;
                let ke = g(poff, fl + 1) as usize;
                while k < ke {
                    for j in 0..4 {
                        let cc = *op.add(k + j);
                        let s = (*csp.add(cc as usize) - (1 << 24)) ^ vv;
                        *csp.add(cc as usize) = s;
                        *bp.add((s & 0xffffff) as usize) += (s >> 24 == 1) as u32;
                        let add = (s == 0) as u32;
                        *ulp.add(len) = cc;
                        *psp.add((ncu ^ ((cc ^ ncu) & add.wrapping_neg())) as usize) = len as u32;
                        len += add as usize;
                    }
                    k += 4;
                }
                *bp.add(v) = bn;
                flips += 1;
                minlen = minlen.min(len);
            }
            if (len == 0) | (flips >= p.max_flips) { break; }
            if p.giveup.get(gi).map_or(false, |g| g.0 == flips) {
                if minlen > p.giveup[gi].1 { break; }
                gi += 1;
            }
        }
        *rng = rl;
    }
    st.flips += flips;
    len == 0
}

pub fn run(ch: &Challenge, p: &P, seed: u64) -> (Vec<bool>, bool, Stats) {
    let mut st = Stats::default();
    let inst = build(ch);
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut x = vec![0u8; inst.nvx];
    let mut ok = false;
    for a in 0..p.attempts {
        st.attempts = a + 1;
        if p.sp {
            x = if ch.num_variables == 100_000 && ch.clauses.len() == 420_000 {
                // Preserve v6's full refresh schedule on every restart.
                spr_kernel::<true>(&inst, p, &mut rng, &mut st, a == 0)
            } else {
                spr(&inst, p, &mut rng, &mut st)
            };
        } else {
            for v in 0..inst.nv {
                let pc = inst.deg[2 * v + 1];
                let nc = inst.deg[2 * v];
                x[v] = (if pc == nc { rng.gen() } else { pc > nc }) as u8;
            }
        }
        for d in inst.nv..inst.nvx { x[d] = 0; }
        if sls(&inst, p, &mut x, &mut rng, &mut st) { ok = true; break; }
    }
    (x[..inst.nv].iter().map(|&b| b == 1).collect(), ok, st)
}

pub fn solve_challenge(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    _hyperparameters: &Option<Map<String, Value>>,
) -> Result<()> {
    let p = P::for_instance(challenge.num_variables, challenge.clauses.len());
    let seed = u64::from_le_bytes(challenge.seed[..8].try_into().unwrap());
    let (x, _, _) = run(challenge, &p, seed);
    save_solution(&Solution { variables: x })
}
