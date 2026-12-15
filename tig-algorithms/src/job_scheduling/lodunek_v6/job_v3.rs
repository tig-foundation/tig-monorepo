use anyhow::Result;
use rand::{rngs::SmallRng, Rng};
use serde_json::{Map, Value};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use tig_challenges::job_scheduling::*;

mod aim {
use rand::{rngs::SmallRng, Rng, SeedableRng};
use serde_json::{Map, Value};
use super::gate_floor::gate_dispatch;
use super::Pre;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Flow,
    Job,
    Hybrid,
    FjspMedium,
    FjspHigh,
}

const DEFAULT_TARGET: [f64; 5] = [0.0440, 0.1011, 0.1020, 0.1585, 0.0803];
const GIVE_UP: [f64; 5] = [0.006, 0.010, 0.006, 0.006, 0.006];
const STOP_ABOVE: [f64; 5] = [0.010, 0.004, 0.006, 0.010, 0.004];

pub const ENV_F0: [u64; 5] = [0, 0, 0, 30_000_000_000, 0];
pub const ENV_BIN: [u64; 5] = [1 << 62, 4_000_000_000, 5_000_000_000, 5_000_000_000, 2_000_000_000];
const ENV_MARGIN: [f64; 5] = [0.0, 0.004, 0.004, 0.012, 0.004];
pub const EXT_F: [f64; 5] = [0.0, 1.0, 1.0, 0.0, 0.167];
pub const EXT_W: [f64; 5] = [0.0, 0.008, 0.008, 0.0, 0.001];
pub const EXT_R: [u32; 5] = [1, 8, 1, 1, 1];
pub const EXT_SENT_ONLY: [bool; 5] = [false, false, false, false, true];
pub const ENV_LIN: [&[[f64; 4]]; 5] = [
    &[],
    &[
        [1.00000, 0.00000, 0.00000, 0.00000],
        [0.00753, 0.24832, -0.24507, 0.03015],
        [0.00340, 0.16713, -0.13000, 0.02479],
        [0.00167, 0.11952, -0.06315, 0.02304],
        [0.00237, 0.10314, -0.05607, 0.02002],
        [0.00151, 0.09673, -0.04095, 0.02049],
        [0.00108, 0.09227, -0.03203, 0.01688],
        [-0.00053, 0.10026, -0.03342, 0.01770],
        [-0.00033, 0.10592, -0.05275, 0.01457],
        [-0.00098, 0.09206, -0.03689, 0.01308],
        [-0.00073, 0.07583, -0.02673, 0.01298],
        [-0.00130, 0.06205, -0.00949, 0.01053],
        [-0.00076, 0.05022, -0.00945, 0.00958],
        [-0.00101, 0.03483, 0.00429, 0.01044],
        [-0.00103, 0.03038, 0.00328, 0.00813],
        [-0.00070, 0.02715, -0.00220, 0.00784],
        [-0.00057, 0.01964, 0.00294, 0.00835],
        [-0.00054, 0.01893, -0.00001, 0.00691],
        [-0.00022, 0.01725, -0.00350, 0.00566],
        [0.00007, 0.01549, -0.00653, 0.00538],
        [0.00019, 0.01204, -0.00660, 0.00575],
        [0.00003, 0.00757, -0.00148, 0.00607],
        [-0.00023, 0.00495, 0.00272, 0.00553],
        [-0.00032, 0.00439, 0.00230, 0.00303],
        [-0.00020, 0.00594, -0.00159, 0.00306],
        [-0.00006, 0.00330, -0.00064, 0.00310],
        [-0.00005, 0.00291, -0.00079, 0.00317],
        [-0.00009, 0.00171, -0.00004, 0.00208],
        [0.00033, 0.00244, -0.00479, 0.00202],
        [0.00006, 0.00111, -0.00178, 0.00016],
        [1.00000, 0.00000, 0.00000, 0.00000],
    ],
    &[],
    &[],
    &[],
];
pub const ENV_GAIN: [&[f64]; 5] = [
    &[],
    &[
        1.0, 0.0678, 0.0395, 0.0342, 0.0334, 0.0334, 0.0334, 0.0334, 0.0334, 0.0288, 0.0275, 0.0165, 0.0165,
        0.0139, 0.0122, 0.0118, 0.0084, 0.0084, 0.0079, 0.0079, 0.0079, 0.0052, 0.0042, 0.0042, 0.0042, 0.0028,
        0.0028, 0.0028, 0.0028, 0.0, 0.0, 0.0, 0.0,
    ],
    &[
        1.0, 0.1094, 0.1004, 0.0558, 0.03, 0.0185, 0.013, 0.013, 0.013, 0.012, 0.012, 0.012, 0.012,
        0.0108, 0.0099, 0.0072, 0.0065, 0.0065, 0.0057, 0.0057, 0.0057, 0.0057, 0.0046, 0.0046, 0.0046, 0.0046,
        0.0037, 0.0037, 0.0028, 0.0028, 0.0013, 0.0013, 0.0011, 0.0011, 0.0011, 0.0011, 0.0011, 0.0011, 0.0011,
        0.0,
    ],
    &[
        1.0, 0.1802, 0.1802, 0.1802, 0.1802, 0.1802, 0.1802, 0.1802, 0.1802, 0.1802, 0.1802, 0.1802, 0.1802,
        0.1802, 0.1802, 0.1802, 0.1802, 0.1802, 0.1802, 0.1802, 0.1523, 0.0215, 0.0215, 0.0215, 0.0215, 0.0215,
        0.0215, 0.0215, 0.0215, 0.0215, 0.0215, 0.0215, 0.0215, 0.0192, 0.0178, 0.0178, 0.0178, 0.0178, 0.0178,
        0.0178, 0.0178, 0.0178, 0.0178, 0.0178, 0.0178, 0.0134, 0.0134, 0.0134, 0.0134, 0.0134, 0.0134, 0.0134,
        0.0134, 0.0134, 0.0134, 0.0134, 0.0134, 0.0082, 0.0073, 0.0073, 0.0073, 0.0073, 0.0073, 0.0073, 0.0049,
        0.0049, 0.0049, 0.0049, 0.0049, 0.0049, 0.0049, 0.0049, 0.0049, 0.0049, 0.0049, 0.0047, 0.0018, 0.0011,
        0.0006, 0.0002,
    ],
    &[],
];

pub fn kind(pre: &Pre) -> Kind {
    let n_ops = pre.n_ops.max(1) as f64;
    let flex: usize = pre.job_ops.iter().flat_map(|j| j.iter()).map(|o| o.len()).sum();
    let avg_flex = flex as f64 / n_ops;
    let route = |j: usize| pre.job_ops[j].iter().map(|o| o.iter().map(|&(m, _)| m));
    let one_route = (1..pre.num_jobs).all(|j| {
        pre.job_ops[j].len() == pre.job_ops[0].len() && route(j).zip(route(0)).all(|(a, b)| a.eq(b))
    });
    if pre.max_flex == 1 {
        if one_route { Kind::Flow } else { Kind::Job }
    } else if one_route {
        Kind::Hybrid
    } else if avg_flex >= 6.0 {
        Kind::FjspHigh
    } else {
        Kind::FjspMedium
    }
}

pub struct Aim {
    pub idx: usize,
    pub lower_bound: u32,
    pub sota: u32,
    pub gap: f64,
    pub greedy: u32,
    pub env_margin: f64,
    pub target: f64,
    pub give_up: f64,
    pub above: f64,
    pub sent: bool,
}

impl Aim {
    pub fn read(k: Kind, hp: &Option<Map<String, Value>>) -> Aim {
        let get = |key: &str| hp.as_ref().and_then(|m| m.get(key)).and_then(|v| v.as_f64());
        let idx = match k {
            Kind::Flow => 0,
            Kind::Job => 1,
            Kind::Hybrid => 2,
            Kind::FjspMedium => 3,
            Kind::FjspHigh => 4,
        };
        Aim {
            idx,
            lower_bound: 0,
            sota: 0,
            gap: 0.0,
            greedy: 0,
            env_margin: ENV_MARGIN[idx],
            target: get("aim_target").map(|t| if t > 1.0 { t / 1e6 } else { t }).unwrap_or(DEFAULT_TARGET[idx]),
            give_up: GIVE_UP[idx],
            above: STOP_ABOVE[idx],
            sent: get("aim_target").is_some(),
        }
    }
}

fn makespan(pre: &Pre, s: &tig_challenges::job_scheduling::Solution) -> u32 {
    let mut mk = 0u32;
    for (j, ops) in s.job_schedule.iter().enumerate() {
        if let Some(&(m, st)) = ops.last() {
            let oi = ops.len() - 1;
            let p = pre.job_ops[j][oi].iter().find(|&&(mm, _)| mm == m).map_or(0, |&(_, p)| p);
            mk = mk.max(st + p);
        }
    }
    mk
}

fn jackson(ops: &mut Vec<(u64, u64, u64)>) -> u64 {
    ops.sort_unstable_by_key(|o| o.0);
    let mut heap = std::collections::BinaryHeap::new();
    let (mut t, mut i, mut best) = (0u64, 0usize, 0u64);
    while i < ops.len() || !heap.is_empty() {
        if heap.is_empty() && t < ops[i].0 {
            t = ops[i].0;
        }
        while i < ops.len() && ops[i].0 <= t {
            heap.push((ops[i].2, ops[i].1));
            i += 1;
        }
        let (q, rem) = heap.pop().unwrap();
        let next = if i < ops.len() { ops[i].0 } else { u64::MAX };
        let run = rem.min(next - t);
        t += run;
        if run < rem {
            heap.push((q, rem - run));
        } else {
            best = best.max(t + q);
        }
    }
    best
}

pub fn lower_bound(pre: &Pre) -> u32 {
    let nm = pre.num_machines;
    let minp = |o: &Vec<(usize, u32)>| o.iter().map(|&(_, p)| p as u64).min().unwrap_or(0);
    let job_len: Vec<u64> = pre.job_ops.iter().map(|j| j.iter().map(minp).sum()).collect();
    let mut lb = job_len.iter().copied().max().unwrap_or(0);
    let total: u64 = job_len.iter().sum();
    lb = lb.max((total + nm as u64 - 1) / nm as u64);
    if pre.max_flex == 1 {
        let mut per: Vec<Vec<(u64, u64, u64)>> = vec![Vec::new(); nm];
        for (j, ops) in pre.job_ops.iter().enumerate() {
            let mut head = 0u64;
            for op in ops.iter() {
                let (m, p) = (op[0].0, op[0].1 as u64);
                per[m].push((head, p, job_len[j] - head - p));
                head += p;
            }
        }
        for ops in per.iter_mut() {
            if !ops.is_empty() {
                lb = lb.max(jackson(ops));
            }
        }
    }
    lb.min(u32::MAX as u64) as u32
}

struct Disp<'a> {
    pre: &'a Pre,
    next: Vec<usize>,
    ready: Vec<u32>,
    avail: Vec<u32>,
    rem: Vec<f64>,
    total: Vec<f64>,
    bucket: Vec<Vec<usize>>,
    machines: Vec<usize>,
    cands: Vec<(f64, u32, u32, usize, usize)>,
}

impl<'a> Disp<'a> {
    fn new(pre: &'a Pre) -> Self {
        let nj = pre.num_jobs;
        let nm = pre.num_machines;
        let total = (0..nj)
            .map(|j| (0..pre.job_nops[j]).map(|oi| pre.op_w[pre.job_off[j] + oi]).sum())
            .collect();
        Disp {
            pre,
            next: vec![0; nj],
            ready: vec![0; nj],
            avail: vec![0; nm],
            rem: vec![0.0; nj],
            total,
            bucket: vec![Vec::new(); nm],
            machines: Vec::with_capacity(nm),
            cands: Vec::new(),
        }
    }

    fn pick(&mut self, top_k: usize, rng: &mut Option<&mut SmallRng>) -> usize {
        if top_k > 1 && rng.is_some() {
            let cmp = |a: &(f64, u32, u32, usize, usize), b: &(f64, u32, u32, usize, usize)| {
                b.0.partial_cmp(&a.0)
                    .unwrap()
                    .then(a.1.cmp(&b.1))
                    .then(a.2.cmp(&b.2))
                    .then(a.3.cmp(&b.3))
                    .then(a.4.cmp(&b.4))
            };
            let k = top_k.min(self.cands.len());
            if k < self.cands.len() {
                self.cands.select_nth_unstable_by(k - 1, cmp);
            }
            self.cands[..k].sort_by(cmp);
            return self.cands[rng.as_mut().unwrap().gen_range(0..k)].4;
        }
        let eps = 1e-9f64;
        let mut best = self.cands[0];
        for &c in self.cands.iter().skip(1) {
            let better = if c.0 > best.0 + eps {
                true
            } else if (c.0 - best.0).abs() <= eps {
                (c.1, c.2, c.3, c.4) < (best.1, best.2, best.3, best.4)
            } else {
                false
            };
            if better {
                best = c;
            }
        }
        best.4
    }

    fn run_flat(&mut self, rule: u8, top_k: usize, mut rng: Option<&mut SmallRng>) -> u32 {
        use rand::seq::SliceRandom;
        use std::cmp::Reverse;
        let pre = self.pre;
        let nj = pre.num_jobs;
        let nm = pre.num_machines;
        self.next.iter_mut().for_each(|x| *x = 0);
        self.ready.iter_mut().for_each(|x| *x = 0);
        self.avail.iter_mut().for_each(|x| *x = 0);
        self.rem.copy_from_slice(&self.total);
        for b in self.bucket.iter_mut() {
            b.clear();
        }
        for j in 0..nj {
            if pre.job_nops[j] > 0 {
                self.bucket[pre.job_ops[j][0][0].0].push(j);
            }
        }
        let mut pending: std::collections::BinaryHeap<Reverse<(u32, usize)>> = std::collections::BinaryHeap::new();
        let use_random = top_k > 1 && rng.is_some();
        let mut remaining: usize = pre.n_ops;
        let mut time = 0u32;
        while remaining > 0 {
            while let Some(&Reverse((t, j))) = pending.peek() {
                if t > time {
                    break;
                }
                pending.pop();
                let m = pre.job_ops[j][self.next[j]][0].0;
                let b = &mut self.bucket[m];
                let pos = b.partition_point(|&x| x < j);
                b.insert(pos, j);
            }
            self.machines.clear();
            for m in 0..nm {
                if self.avail[m] <= time {
                    self.machines.push(m);
                }
            }
            if use_random {
                self.machines.shuffle(rng.as_mut().unwrap());
            }
            for mi in 0..self.machines.len() {
                let machine = self.machines[mi];
                if self.bucket[machine].is_empty() {
                    continue;
                }
                self.cands.clear();
                for &job in self.bucket[machine].iter() {
                    let oi = self.next[job];
                    let pt = pre.job_ops[job][oi][0].1;
                    let pr = match rule {
                        0 => self.rem[job],
                        1 => (pre.job_nops[job] - oi) as f64,
                        2 => -1.0,
                        3 => -(pt as f64),
                        _ => pt as f64,
                    };
                    self.cands.push((pr, time + pt, pt, 1, job));
                }
                let job = self.pick(top_k, &mut rng);
                let b = &mut self.bucket[machine];
                let pos = b.partition_point(|&x| x < job);
                b.remove(pos);
                let oi = self.next[job];
                let end = time + pre.job_ops[job][oi][0].1;
                self.next[job] += 1;
                self.ready[job] = end;
                self.avail[machine] = end;
                self.rem[job] -= pre.op_w[pre.job_off[job] + oi];
                if self.rem[job] < 0.0 {
                    self.rem[job] = 0.0;
                }
                if self.next[job] < pre.job_nops[job] {
                    pending.push(Reverse((end, job)));
                }
                remaining -= 1;
            }
            if remaining == 0 {
                break;
            }
            let mut nt = pending.peek().map_or(u32::MAX, |r| r.0 .0);
            for &t in self.avail.iter() {
                if t > time && t < nt {
                    nt = t;
                }
            }
            if nt == u32::MAX {
                return u32::MAX;
            }
            time = nt;
        }
        self.ready.iter().copied().max().unwrap_or(0)
    }

    fn run(&mut self, rule: u8, top_k: usize, mut rng: Option<&mut SmallRng>) -> u32 {
        use rand::seq::SliceRandom;
        let pre = self.pre;
        if pre.max_flex == 1 {
            return self.run_flat(rule, top_k, rng);
        }
        let nj = pre.num_jobs;
        let nm = pre.num_machines;
        self.next.iter_mut().for_each(|x| *x = 0);
        self.ready.iter_mut().for_each(|x| *x = 0);
        self.avail.iter_mut().for_each(|x| *x = 0);
        self.rem.copy_from_slice(&self.total);
        let use_random = top_k > 1 && rng.is_some();
        let mut remaining: usize = pre.n_ops;
        let mut time = 0u32;
        while remaining > 0 {
            self.machines.clear();
            for m in 0..nm {
                if self.avail[m] <= time {
                    self.machines.push(m);
                }
            }
            if use_random {
                self.machines.shuffle(rng.as_mut().unwrap());
            }
            for b in self.bucket.iter_mut() {
                b.clear();
            }
            for j in 0..nj {
                let oi = self.next[j];
                if oi < pre.job_nops[j] && self.ready[j] <= time {
                    for &(m, _) in pre.job_ops[j][oi].iter() {
                        self.bucket[m].push(j);
                    }
                }
            }
            for mi in 0..self.machines.len() {
                let machine = self.machines[mi];
                self.cands.clear();
                for &job in self.bucket[machine].iter() {
                    if self.ready[job] > time {
                        continue;
                    }
                    let oi = self.next[job];
                    let op = &pre.job_ops[job][oi];
                    let mut pt = 0u32;
                    let mut earliest = u32::MAX;
                    for &(m2, p2) in op.iter() {
                        if m2 == machine {
                            pt = p2;
                        }
                        let e = time.max(self.avail[m2]) + p2;
                        if e < earliest {
                            earliest = e;
                        }
                    }
                    let machine_end = time.max(self.avail[machine]) + pt;
                    if machine_end != earliest {
                        continue;
                    }
                    let flex = op.len();
                    let pr = match rule {
                        0 => self.rem[job],
                        1 => (pre.job_nops[job] - oi) as f64,
                        2 => -(flex as f64),
                        3 => -(pt as f64),
                        _ => pt as f64,
                    };
                    self.cands.push((pr, machine_end, pt, flex, job));
                }
                if self.cands.is_empty() {
                    continue;
                }
                let job = self.pick(top_k, &mut rng);
                let oi = self.next[job];
                let pt = pre.job_ops[job][oi].iter().find(|&&(m, _)| m == machine).map_or(0, |&(_, p)| p);
                let end = time.max(self.avail[machine]) + pt;
                self.next[job] += 1;
                self.ready[job] = end;
                self.avail[machine] = end;
                self.rem[job] -= pre.op_w[pre.job_off[job] + oi];
                if self.rem[job] < 0.0 {
                    self.rem[job] = 0.0;
                }
                remaining -= 1;
            }
            if remaining == 0 {
                break;
            }
            let mut nt = u32::MAX;
            for &t in self.avail.iter() {
                if t > time && t < nt {
                    nt = t;
                }
            }
            for j in 0..nj {
                if self.next[j] < pre.job_nops[j] && self.ready[j] > time && self.ready[j] < nt {
                    nt = self.ready[j];
                }
            }
            if nt == u32::MAX {
                return u32::MAX;
            }
            time = nt;
        }
        self.ready.iter().copied().max().unwrap_or(0)
    }
    fn pick_cut(&mut self, top_k: usize, rng: &mut Option<&mut SmallRng>) -> usize {
        if top_k > 1 && rng.is_some() {
            let k = top_k.min(self.cands.len());
            let ahead = |a: &(f64, u32, u32, usize, usize), b: &(f64, u32, u32, usize, usize)| -> bool {
                match b.0.partial_cmp(&a.0).unwrap() {
                    std::cmp::Ordering::Less => true,
                    std::cmp::Ordering::Greater => false,
                    std::cmp::Ordering::Equal => (a.1, a.2, a.3, a.4) < (b.1, b.2, b.3, b.4),
                }
            };
            let mut top: [usize; 8] = [0; 8];
            let mut n = 0usize;
            for i in 0..self.cands.len() {
                let c = self.cands[i];
                if n == k && !ahead(&c, &self.cands[top[n - 1]]) {
                    continue;
                }
                let mut pos = if n < k { n } else { n - 1 };
                while pos > 0 && ahead(&c, &self.cands[top[pos - 1]]) {
                    top[pos] = top[pos - 1];
                    pos -= 1;
                }
                top[pos] = i;
                if n < k {
                    n += 1;
                }
            }
            return self.cands[top[rng.as_mut().unwrap().gen_range(0..k)]].4;
        }
        self.pick(top_k, rng)
    }

    fn run_flat_cut(&mut self, cut: &mut Cut, rule: u8, top_k: usize, mut rng: Option<&mut SmallRng>, limit: u32) -> u32 {
        use rand::seq::SliceRandom;
        use std::cmp::Reverse;
        let pre = self.pre;
        let nj = pre.num_jobs;
        let nm = pre.num_machines;
        self.next.iter_mut().for_each(|x| *x = 0);
        self.ready.iter_mut().for_each(|x| *x = 0);
        self.avail.iter_mut().for_each(|x| *x = 0);
        self.rem.copy_from_slice(&self.total);
        cut.reset();
        let mut step = 0u32;
        for b in self.bucket.iter_mut() {
            b.clear();
        }
        for j in 0..nj {
            if pre.job_nops[j] > 0 {
                self.bucket[pre.job_ops[j][0][0].0].push(j);
            }
        }
        let mut pending: std::collections::BinaryHeap<Reverse<(u32, usize)>> = std::collections::BinaryHeap::new();
        let use_random = top_k > 1 && rng.is_some();
        let mut remaining: usize = pre.n_ops;
        let mut time = 0u32;
        while remaining > 0 {
            step = step.wrapping_add(1);
            if limit != u32::MAX && step & 3 == 0 && cut.bound(time, &self.ready, &self.avail) >= limit {
                return limit;
            }
            while let Some(&Reverse((t, j))) = pending.peek() {
                if t > time {
                    break;
                }
                pending.pop();
                let m = pre.job_ops[j][self.next[j]][0].0;
                let b = &mut self.bucket[m];
                let pos = b.partition_point(|&x| x < j);
                b.insert(pos, j);
            }
            self.machines.clear();
            for m in 0..nm {
                if self.avail[m] <= time {
                    self.machines.push(m);
                }
            }
            if use_random {
                self.machines.shuffle(rng.as_mut().unwrap());
            }
            for mi in 0..self.machines.len() {
                let machine = self.machines[mi];
                if self.bucket[machine].is_empty() {
                    continue;
                }
                self.cands.clear();
                for &job in self.bucket[machine].iter() {
                    let oi = self.next[job];
                    let pt = pre.job_ops[job][oi][0].1;
                    let pr = match rule {
                        0 => self.rem[job],
                        1 => (pre.job_nops[job] - oi) as f64,
                        2 => -1.0,
                        3 => -(pt as f64),
                        _ => pt as f64,
                    };
                    self.cands.push((pr, time + pt, pt, 1, job));
                }
                let job = self.pick_cut(top_k, &mut rng);
                let b = &mut self.bucket[machine];
                let pos = b.partition_point(|&x| x < job);
                b.remove(pos);
                let oi = self.next[job];
                let pt = pre.job_ops[job][oi][0].1;
                let end = time + pt;
                cut.rest[job] -= pt;
                cut.work[machine] -= pt;
                self.next[job] += 1;
                self.ready[job] = end;
                self.avail[machine] = end;
                self.rem[job] -= pre.op_w[pre.job_off[job] + oi];
                if self.rem[job] < 0.0 {
                    self.rem[job] = 0.0;
                }
                if self.next[job] < pre.job_nops[job] {
                    pending.push(Reverse((end, job)));
                }
                remaining -= 1;
            }
            if remaining == 0 {
                break;
            }
            let mut nt = pending.peek().map_or(u32::MAX, |r| r.0 .0);
            for &t in self.avail.iter() {
                if t > time && t < nt {
                    nt = t;
                }
            }
            if nt == u32::MAX {
                return u32::MAX;
            }
            time = nt;
        }
        self.ready.iter().copied().max().unwrap_or(0)
    }

    fn run_cut(&mut self, cut: &mut Cut, rule: u8, top_k: usize, mut rng: Option<&mut SmallRng>, limit: u32) -> u32 {
        use rand::seq::SliceRandom;
        let pre = self.pre;
        if pre.max_flex == 1 {
            return self.run_flat_cut(cut, rule, top_k, rng, limit);
        }
        let nj = pre.num_jobs;
        let nm = pre.num_machines;
        self.next.iter_mut().for_each(|x| *x = 0);
        self.ready.iter_mut().for_each(|x| *x = 0);
        self.avail.iter_mut().for_each(|x| *x = 0);
        self.rem.copy_from_slice(&self.total);
        cut.reset();
        let mut step = 0u32;
        let use_random = top_k > 1 && rng.is_some();
        let mut remaining: usize = pre.n_ops;
        let mut time = 0u32;
        while remaining > 0 {
            step = step.wrapping_add(1);
            if limit != u32::MAX && step & 3 == 0 && cut.bound(time, &self.ready, &self.avail) >= limit {
                return limit;
            }
            self.machines.clear();
            for m in 0..nm {
                if self.avail[m] <= time {
                    self.machines.push(m);
                }
            }
            if use_random {
                self.machines.shuffle(rng.as_mut().unwrap());
            }
            for b in self.bucket.iter_mut() {
                b.clear();
            }
            for j in 0..nj {
                let oi = self.next[j];
                if oi < pre.job_nops[j] && self.ready[j] <= time {
                    for &(m, _) in pre.job_ops[j][oi].iter() {
                        self.bucket[m].push(j);
                    }
                }
            }
            for mi in 0..self.machines.len() {
                let machine = self.machines[mi];
                self.cands.clear();
                for &job in self.bucket[machine].iter() {
                    if self.ready[job] > time {
                        continue;
                    }
                    let oi = self.next[job];
                    let op = &pre.job_ops[job][oi];
                    let mut pt = 0u32;
                    let mut earliest = u32::MAX;
                    for &(m2, p2) in op.iter() {
                        if m2 == machine {
                            pt = p2;
                        }
                        let e = time.max(self.avail[m2]) + p2;
                        if e < earliest {
                            earliest = e;
                        }
                    }
                    let machine_end = time.max(self.avail[machine]) + pt;
                    if machine_end != earliest {
                        continue;
                    }
                    let flex = op.len();
                    let pr = match rule {
                        0 => self.rem[job],
                        1 => (pre.job_nops[job] - oi) as f64,
                        2 => -(flex as f64),
                        3 => -(pt as f64),
                        _ => pt as f64,
                    };
                    self.cands.push((pr, machine_end, pt, flex, job));
                }
                if self.cands.is_empty() {
                    continue;
                }
                let job = self.pick_cut(top_k, &mut rng);
                let oi = self.next[job];
                let pt = pre.job_ops[job][oi].iter().find(|&&(m, _)| m == machine).map_or(0, |&(_, p)| p);
                let end = time.max(self.avail[machine]) + pt;
                let op = &pre.job_ops[job][oi];
                cut.rest[job] -= op.iter().map(|&(_, p)| p).min().unwrap_or(0);
                if op.len() == 1 {
                    cut.work[machine] -= pt;
                }
                self.next[job] += 1;
                self.ready[job] = end;
                self.avail[machine] = end;
                self.rem[job] -= pre.op_w[pre.job_off[job] + oi];
                if self.rem[job] < 0.0 {
                    self.rem[job] = 0.0;
                }
                remaining -= 1;
            }
            if remaining == 0 {
                break;
            }
            let mut nt = u32::MAX;
            for &t in self.avail.iter() {
                if t > time && t < nt {
                    nt = t;
                }
            }
            for j in 0..nj {
                if self.next[j] < pre.job_nops[j] && self.ready[j] > time && self.ready[j] < nt {
                    nt = self.ready[j];
                }
            }
            if nt == u32::MAX {
                return u32::MAX;
            }
            time = nt;
        }
        self.ready.iter().copied().max().unwrap_or(0)
    }

}

pub fn sota(pre: &Pre, seed: &[u8; 32], mut enough: impl FnMut(u32) -> bool, mut greedy: impl FnMut(u32)) -> (u32, bool) {
    let mut disp = Disp::new(pre);
    let mut run = |rule: u8, k: usize, rng: Option<&mut SmallRng>| -> u32 {
        if pre.dur_pos {
            disp.run(rule, k, rng)
        } else {
            gate_dispatch(pre, rule, k, rng).map_or(u32::MAX, |s| makespan(pre, &s))
        }
    };
    let mut best = u32::MAX;
    for rule in 0..5u8 {
        best = best.min(run(rule, 0, None));
    }
    if enough(best) {
        return (best, false);
    }
    let mut top: Vec<(u32, u8, usize, u64)> = Vec::new();
    let mut rng = SmallRng::from_seed(*seed);
    for r in 0..200 {
        let s = rng.gen::<u64>();
        let rule = rng.gen_range(0..5usize) as u8;
        let k = rng.gen_range(2..=5usize);
        let mut local = SmallRng::seed_from_u64(s);
        let mk = run(rule, k, Some(&mut local));
        best = best.min(mk);
        top.push((mk, rule, k, s));
        top.sort_by(|a, b| a.0.cmp(&b.0));
        if top.len() > 2 {
            top.pop();
        }
        if r == 9 {
            greedy(best);
        }
        if enough(best) {
            return (best, false);
        }
    }
    for &(_, rule, k, s) in top.iter() {
        for attempt in 0..4usize {
            let mut local = SmallRng::seed_from_u64(s.wrapping_add(attempt as u64 + 1));
            let lk = match attempt % 3 {
                0 => k,
                1 => k.saturating_sub(1),
                _ => k + 1,
            }
            .max(2);
            best = best.min(run(rule, lk, Some(&mut local)));
            if enough(best) {
                return (best, false);
            }
        }
    }
    (best, true)
}

struct Cut {
    rest0: Vec<u32>,
    work0: Vec<u32>,
    rest: Vec<u32>,
    work: Vec<u32>,
}

impl Cut {
    fn new(pre: &Pre) -> Self {
        let mut rest0 = vec![0u32; pre.num_jobs];
        let mut work0 = vec![0u32; pre.num_machines];
        for j in 0..pre.num_jobs {
            for op in pre.job_ops[j].iter() {
                rest0[j] += op.iter().map(|&(_, p)| p).min().unwrap_or(0);
                if op.len() == 1 {
                    work0[op[0].0] += op[0].1;
                }
            }
        }
        Cut { rest: rest0.clone(), work: work0.clone(), rest0, work0 }
    }

    fn reset(&mut self) {
        self.rest.copy_from_slice(&self.rest0);
        self.work.copy_from_slice(&self.work0);
    }

    fn bound(&self, time: u32, ready: &[u32], avail: &[u32]) -> u32 {
        let mut lb = 0u32;
        for (j, &r) in self.rest.iter().enumerate() {
            lb = lb.max(if r > 0 { time.max(ready[j]) + r } else { ready[j] });
        }
        for (m, &w) in self.work.iter().enumerate() {
            lb = lb.max(if w > 0 { time.max(avail[m]) + w } else { avail[m] });
        }
        lb
    }
}

pub fn sota_cut(pre: &Pre, seed: &[u8; 32], mut enough: impl FnMut(u32) -> bool, mut greedy: impl FnMut(u32)) -> (u32, bool) {
    let mut disp = Disp::new(pre);
    let mut cut = Cut::new(pre);
    let mut run = |rule: u8, k: usize, rng: Option<&mut SmallRng>, limit: u32| -> u32 {
        if pre.dur_pos {
            disp.run_cut(&mut cut, rule, k, rng, limit)
        } else {
            gate_dispatch(pre, rule, k, rng).map_or(u32::MAX, |s| makespan(pre, &s))
        }
    };
    let mut best = u32::MAX;
    for rule in 0..5u8 {
        best = best.min(run(rule, 0, None, u32::MAX));
    }
    if enough(best) {
        return (best, false);
    }
    let mut top: Vec<(u32, u8, usize, u64)> = Vec::new();
    let mut rng = SmallRng::from_seed(*seed);
    for r in 0..200 {
        let s = rng.gen::<u64>();
        let rule = rng.gen_range(0..5usize) as u8;
        let k = rng.gen_range(2..=5usize);
        let mut local = SmallRng::seed_from_u64(s);
        let limit = if top.len() >= 2 { top[1].0 } else { u32::MAX };
        let mk = run(rule, k, Some(&mut local), limit);
        best = best.min(mk);
        top.push((mk, rule, k, s));
        top.sort_by(|a, b| a.0.cmp(&b.0));
        if top.len() > 2 {
            top.pop();
        }
        if r == 9 {
            greedy(best);
        }
        if enough(best) {
            return (best, false);
        }
    }
    for &(_, rule, k, s) in top.iter() {
        for attempt in 0..4usize {
            let mut local = SmallRng::seed_from_u64(s.wrapping_add(attempt as u64 + 1));
            let lk = match attempt % 3 {
                0 => k,
                1 => k.saturating_sub(1),
                _ => k + 1,
            }
            .max(2);
            best = best.min(run(rule, lk, Some(&mut local), best));
            if enough(best) {
                return (best, false);
            }
        }
    }
    (best, true)
}

pub enum Plan {
    GiveUp,
    StopAt(u32),
}

pub fn plan(pre: &Pre, seed: &[u8; 32], aim: &mut Aim) -> Plan {
    aim.lower_bound = lower_bound(pre);
    let lb = aim.lower_bound as f64;
    let line = aim.target - aim.give_up;
    let mut g = u32::MAX;
    let (s, complete) = if aim.idx != 0 {
        sota(pre, seed, |b| (b as f64 - lb) / (b as f64) < line, |b| g = b)
    } else {
        sota_cut(pre, seed, |b| (b as f64 - lb) / (b as f64) < line, |b| g = b)
    };
    aim.greedy = g;
    if !complete {
        return Plan::GiveUp;
    }
    aim.sota = s;
    aim.gap = (s as f64 - lb) / s as f64;
    let stop = ((s as f64) * (1.0 - aim.target - aim.above)).floor();
    Plan::StopAt(stop.max(0.0) as u32)
}
}
#[path = "job_v3_fjsp_high.rs"]
mod fjsp_high;
mod fjsp_pool {
use anyhow::Result;
use rand::{rngs::SmallRng, Rng, SeedableRng};
use crate::{seeded_hasher, HashMap};
use super::{hybrid_engine, Der};
use tig_challenges::job_scheduling::*;

const INF: u32 = u32::MAX / 4;
const FUEL_STOP: u64 = 100_000_000;
const FJSP_WORK_CAP_HIGH: u64 = 105_000_000_000;
const FJSP_WORK_CAP_MEDIUM: u64 = 280_000_000_000;

#[inline(always)]
fn choose_usize(take: bool, yes: usize, no: usize) -> usize {
    let mask = 0usize.wrapping_sub(take as usize);
    (yes & mask) | (no & !mask)
}

#[inline(always)]
fn choose_u32(take: bool, yes: u32, no: u32) -> u32 {
    let mask = 0u32.wrapping_sub(take as u32);
    (yes & mask) | (no & !mask)
}

extern "C" {
    #[allow(non_upper_case_globals)]
    static __fuel_remaining: u64;
}
#[inline]
fn fuel_left() -> u64 {
    unsafe { core::ptr::read_volatile(&__fuel_remaining) }
}

struct Pre {
    seed: [u8; 32],
    num_jobs: usize,
    num_machines: usize,
    job_ops: Vec<Vec<Vec<(usize, u32)>>>,
    job_nops: Vec<usize>,
    n_ops: usize,
    job_off: Vec<usize>,
    op_job: Vec<usize>,
    op_idx: Vec<usize>,
    common_route: bool,
    max_flex: usize,
    op_w: Vec<f64>,
    dur_pos: bool,
    dur_tab: Vec<u32>,
    dur_first: Vec<u32>,
    elig_off: Vec<usize>,
    elig_flat: Vec<(usize, u32)>,
}

impl Pre {
    fn build(challenge: &Challenge, common_route: bool) -> Self {
        let num_jobs = challenge.num_jobs;
        let mut job_ops: Vec<Vec<Vec<(usize, u32)>>> = Vec::with_capacity(num_jobs);
        for (product, &count) in challenge.jobs_per_product.iter().enumerate() {
            let ops = &challenge.product_processing_times[product];
            for _ in 0..count {
                let mut this_job = Vec::with_capacity(ops.len());
                for op in ops.iter() {
                    let mut cands: Vec<(usize, u32)> = op.iter().map(|(&m, &t)| (m, t)).collect();
                    cands.sort_unstable_by_key(|&(m, _)| m);
                    this_job.push(cands);
                }
                job_ops.push(this_job);
            }
        }
        let job_nops: Vec<usize> = job_ops.iter().map(|j| j.len()).collect();
        let mut job_off = Vec::with_capacity(num_jobs);
        let mut op_job = Vec::new();
        let mut op_idx = Vec::new();
        let mut off = 0;
        for (j, &k) in job_nops.iter().enumerate() {
            job_off.push(off);
            for o in 0..k {
                op_job.push(j);
                op_idx.push(o);
            }
            off += k;
        }
        let max_flex = job_ops.iter().flat_map(|j| j.iter()).map(|o| o.len()).max().unwrap_or(1);
        let dur_pos = job_ops.iter().flat_map(|j| j.iter()).flat_map(|o| o.iter()).all(|&(_, t)| t >= 1);
        let mut op_w = Vec::with_capacity(off);
        for ops in job_ops.iter() {
            for op in ops.iter() {
                let s: u32 = op.iter().map(|&(_, t)| t).sum();
                let avg = s as f64 / op.len() as f64;
                let mn = op.iter().map(|&(_, t)| t).min().unwrap_or(0) as f64;
                op_w.push(avg * 0.7 + mn * 0.3);
            }
        }
        let nm = challenge.num_machines;
        let mut dur_tab = vec![u32::MAX; off * nm];
        for (j, ops) in job_ops.iter().enumerate() {
            for (oi, cands) in ops.iter().enumerate() {
                let oid = job_off[j] + oi;
                for &(m, t) in cands { dur_tab[oid * nm + m] = t; }
            }
        }
        let mut dur_first = vec![u32::MAX; off * nm];
        for (j, ops) in job_ops.iter().enumerate() {
            for (oi, cands) in ops.iter().enumerate() {
                let oid = job_off[j] + oi;
                for &(m, t) in cands.iter().rev() { dur_first[oid * nm + m] = t; }
            }
        }
        let mut elig_off = Vec::with_capacity(off + 1);
        let mut elig_flat = Vec::new();
        for ops in &job_ops {
            for op in ops {
                elig_off.push(elig_flat.len());
                elig_flat.extend_from_slice(op);
            }
        }
        elig_off.push(elig_flat.len());
        Pre {
            seed: challenge.seed,
            num_jobs, num_machines: nm, job_ops, job_nops,
            n_ops: off, job_off, op_job, op_idx, common_route, max_flex,
            op_w, dur_pos, dur_tab, dur_first, elig_off, elig_flat,
        }
    }
    #[inline]
    fn op_id(&self, job: usize, oi: usize) -> usize { self.job_off[job] + oi }
    #[inline(always)]
    fn dur_first(&self, o: usize, m: usize) -> u32 {
        unsafe { *self.dur_first.get_unchecked(o * self.num_machines + m) }
    }
    #[inline(always)]
    fn dur_on(&self, o: usize, m: usize) -> u32 {
        unsafe { *self.dur_tab.get_unchecked(o * self.num_machines + m) }
    }
    #[inline(always)]
    fn eligible(&self, o: usize) -> &[(usize, u32)] {
        unsafe {
            let a = *self.elig_off.get_unchecked(o);
            let b = *self.elig_off.get_unchecked(o + 1);
            self.elig_flat.get_unchecked(a..b)
        }
    }
}

#[inline]
fn earliest_end(time: u32, mach_avail: &[u32], op_times: &[(usize, u32)]) -> u32 {
    let mut e = u32::MAX;
    for &(m, pt) in op_times {
        let end = time.max(mach_avail[m]) + pt;
        if end < e { e = end; }
    }
    e
}

fn dispatch_construct(pre: &Pre, rule: u8, rng: Option<&mut SmallRng>, top_k: usize)
    -> (Vec<usize>, Vec<Vec<usize>>) {
    use rand::seq::SliceRandom;
    let n = pre.num_jobs;
    let nm = pre.num_machines;
    let mut job_next = vec![0usize; n];
    let mut job_ready = vec![0u32; n];
    let mut mach_avail = vec![0u32; nm];
    let mut op_machine = vec![0usize; pre.n_ops];
    let mut machine_seq: Vec<Vec<usize>> = vec![Vec::new(); nm];
    let mut rem_work = vec![0f64; n];
    for j in 0..n {
        for oi in 0..pre.job_nops[j] {
            rem_work[j] += pre.op_w[pre.op_id(j, oi)];
        }
    }
    let mut remaining: usize = pre.job_nops.iter().sum();
    let mut time = 0u32;
    let use_random = top_k > 1 && rng.is_some();
    let mut rng = rng;
    let flat = pre.max_flex == 1 && pre.dur_pos;
    let mut bucket: Vec<Vec<usize>> = if flat { vec![Vec::new(); nm] } else { Vec::new() };

    while remaining > 0 {
        let mut avail: Vec<usize> = (0..nm).filter(|&m| mach_avail[m] <= time).collect();
        if use_random { avail.shuffle(rng.as_mut().unwrap()); }
        if flat {
            for b in bucket.iter_mut() { b.clear(); }
            for j in 0..n {
                let oi = job_next[j];
                if oi < pre.job_nops[j] && job_ready[j] <= time {
                    let m = pre.job_ops[j][oi][0].0;
                    if m < nm { bucket[m].push(j); }
                }
            }
        }
        for &machine in &avail {
            let mut cands: Vec<(f64, usize, u32)> = Vec::new();
            if flat {
                for &j in bucket[machine].iter() {
                    let oi = job_next[j];
                    let pt = pre.job_ops[j][oi][0].1;
                    let rem_ops = pre.job_nops[j] - oi;
                    let pr = match rule {
                        0 => rem_work[j],
                        1 => rem_ops as f64,
                        2 => -1.0,
                        3 => -(pt as f64),
                        _ => pt as f64,
                    };
                    cands.push((pr, j, pt));
                }
            }
            for j in 0..(if flat { 0 } else { n }) {
                let oi = job_next[j];
                if oi >= pre.job_nops[j] { continue; }
                if job_ready[j] > time { continue; }
                let op = &pre.job_ops[j][oi];
                let Some(&(_, pt)) = op.iter().find(|&&(m, _)| m == machine) else { continue };
                let machine_end = time.max(mach_avail[machine]) + pt;
                if machine_end != earliest_end(time, &mach_avail, op) { continue; }
                let flex = op.len();
                let rem_ops = pre.job_nops[j] - oi;
                let pr = match rule {
                    0 => rem_work[j],
                    1 => rem_ops as f64,
                    2 => -(flex as f64),
                    3 => -(pt as f64),
                    _ => pt as f64,
                };
                cands.push((pr, j, pt));
            }
            if cands.is_empty() { continue; }
            let spt = pre.max_flex == 1;
            let (_, j, pt) = if use_random {
                if spt {
                    cands.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap()
                        .then(a.2.cmp(&b.2)).then(a.1.cmp(&b.1)));
                } else {
                    cands.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
                }
                let k = top_k.min(cands.len());
                cands[rng.as_mut().unwrap().gen_range(0..k)]
            } else if spt {
                *cands.iter().max_by(|a, b| a.0.partial_cmp(&b.0).unwrap()
                    .then(b.2.cmp(&a.2)).then(b.1.cmp(&a.1))).unwrap()
            } else {
                *cands.iter().max_by(|a, b| a.0.partial_cmp(&b.0).unwrap()
                    .then(b.1.cmp(&a.1))).unwrap()
            };
            let oi = job_next[j];
            let start = time.max(mach_avail[machine]);
            let end = start + pt;
            let oid = pre.op_id(j, oi);
            op_machine[oid] = machine;
            machine_seq[machine].push(oid);
            job_next[j] += 1;
            job_ready[j] = end;
            mach_avail[machine] = end;
            rem_work[j] -= pre.op_w[oid];
            if rem_work[j] < 0.0 { rem_work[j] = 0.0; }
            remaining -= 1;
        }
        if remaining == 0 { break; }
        let mut next: Option<u32> = None;
        for &t in mach_avail.iter() { if t > time { next = Some(next.map_or(t, |b| b.min(t))); } }
        for j in 0..n {
            if job_next[j] < pre.job_nops[j] && job_ready[j] > time {
                let t = job_ready[j]; next = Some(next.map_or(t, |b| b.min(t)));
            }
        }
        match next { Some(t) => time = t, None => break }
    }
    (op_machine, machine_seq)
}

fn kacem_construct(pre: &Pre, rng: Option<&mut SmallRng>) -> (Vec<usize>, Vec<Vec<usize>>) {
    let n = pre.num_jobs;
    let nm = pre.num_machines;
    let mut charge = vec![0u64; nm];
    let mut op_machine = vec![0usize; pre.n_ops];
    let mut order: Vec<(u32, usize)> = (0..pre.n_ops).map(|o| {
        let j = pre.op_job[o]; let oi = pre.op_idx[o];
        let mn = pre.job_ops[j][oi].iter().map(|&(_, t)| t).min().unwrap_or(0);
        (mn, o)
    }).collect();
    order.sort_unstable();
    let jitter = rng.is_some();
    let mut rng = rng;
    for &(_, o) in &order {
        let j = pre.op_job[o]; let oi = pre.op_idx[o];
        let mut best_k = pre.job_ops[j][oi][0].0;
        let mut best_p = pre.job_ops[j][oi][0].1;
        let mut best_c = u64::MAX;
        for &(k, p) in &pre.job_ops[j][oi] {
            let mut c = charge[k] + p as u64;
            if jitter { c += (rng.as_mut().unwrap().gen::<u8>() as u64) & 3; }
            if c < best_c { best_c = c; best_k = k; best_p = p; }
        }
        op_machine[o] = best_k;
        charge[best_k] += best_p as u64;
    }
    let mut job_next = vec![0usize; n];
    let mut job_ready = vec![0u32; n];
    let mut mach_avail = vec![0u32; nm];
    let mut machine_seq: Vec<Vec<usize>> = vec![Vec::new(); nm];
    let mut remaining: usize = pre.job_nops.iter().sum();
    let mut op_dur = vec![0u32; pre.n_ops];
    for o in 0..pre.n_ops {
        let j = pre.op_job[o]; let oi = pre.op_idx[o];
        let m = op_machine[o];
        op_dur[o] = pre.job_ops[j][oi].iter().find(|&&(mm, _)| mm == m).map(|&(_, t)| t).unwrap();
    }
    while remaining > 0 {
        let mut best_end = u32::MAX;
        let mut best_j = usize::MAX;
        for j in 0..n {
            let oi = job_next[j];
            if oi >= pre.job_nops[j] { continue; }
            let o = pre.op_id(j, oi);
            let m = op_machine[o];
            let end = job_ready[j].max(mach_avail[m]) + op_dur[o];
            if end < best_end || (end == best_end && j < best_j) { best_end = end; best_j = j; }
        }
        let j = best_j;
        let oi = job_next[j];
        let o = pre.op_id(j, oi);
        let m = op_machine[o];
        let start = job_ready[j].max(mach_avail[m]);
        let e = start + op_dur[o];
        machine_seq[m].push(o);
        job_next[j] += 1;
        job_ready[j] = e;
        mach_avail[m] = e;
        remaining -= 1;
    }
    (op_machine, machine_seq)
}

struct Graph<'a> {
    pre: &'a Pre,
    op_machine: Vec<usize>,
    op_dur: Vec<u32>,
    machine_seq: Vec<Vec<usize>>,
    heads: Vec<u32>,
    hend: Vec<u32>,
    qend: Vec<u32>,
    topo: Vec<usize>,
    mp: Vec<usize>,
    ms: Vec<usize>,
    mpos: Vec<usize>,
    indeg0: Vec<u8>,
    dur_pos: bool,
    js: Vec<u32>,
    nd: Vec<[u32; 8]>,
}

impl<'a> Graph<'a> {
    fn new(pre: &'a Pre, op_machine: Vec<usize>, machine_seq: Vec<Vec<usize>>) -> Self {
        let n = pre.n_ops;
        let mut op_dur = vec![0u32; n];
        for oid in 0..n {
            let j = pre.op_job[oid];
            let o = pre.op_idx[oid];
            let m = op_machine[oid];
            op_dur[oid] = pre.job_ops[j][o].iter().find(|&&(mm, _)| mm == m).map(|&(_, t)| t).unwrap_or(0);
        }
        let dur_pos = pre.dur_pos && op_dur.iter().all(|&d| d >= 1);
        let mut g = Graph {
            pre, op_machine, op_dur, machine_seq,
            heads: vec![0; n], hend: vec![0; n], qend: vec![0; n],
            topo: vec![0; n],
            mp: vec![usize::MAX; n], ms: vec![usize::MAX; n], mpos: vec![0; n],
            indeg0: vec![0; n], dur_pos,
            js: (0..n).map(|oid| {
                let j = pre.op_job[oid];
                if pre.op_idx[oid] + 1 < pre.job_nops[j] { (oid + 1) as u32 } else { u32::MAX }
            }).collect(),
            nd: vec![[0u32; 8]; n],
        };
        g.sync_arcs();
        g
    }

    fn reset(&mut self, op_machine: &[usize], machine_seq: &[Vec<usize>]) {
        self.op_machine.copy_from_slice(op_machine);
        let mut dur_pos = self.pre.dur_pos;
        for oid in 0..self.op_machine.len() {
            let j = self.pre.op_job[oid];
            let o = self.pre.op_idx[oid];
            let m = self.op_machine[oid];
            let d = self.pre.job_ops[j][o].iter().find(|&&(mm, _)| mm == m)
                .map(|&(_, t)| t).unwrap_or(0);
            if d == 0 { dur_pos = false; }
            self.op_dur[oid] = d;
        }
        self.dur_pos = dur_pos;
        for (dst, src) in self.machine_seq.iter_mut().zip(machine_seq.iter()) {
            dst.clear();
            dst.extend_from_slice(src);
        }
        self.sync_arcs();
    }

    fn sync_arcs(&mut self) {
        let n = self.pre.n_ops;
        self.mp.fill(usize::MAX);
        self.ms.fill(usize::MAX);
        let nm = self.machine_seq.len();
        for m in 0..nm {
            let len = self.machine_seq[m].len();
            for i in 0..len {
                let a = self.machine_seq[m][i];
                self.mpos[a] = i;
                if i + 1 < len {
                    let b = self.machine_seq[m][i + 1];
                    self.ms[a] = b;
                    self.mp[b] = a;
                }
            }
        }
        for oid in 0..n {
            let mut d = 0u8;
            if self.pre.op_idx[oid] > 0 { d += 1; }
            if self.mp[oid] != usize::MAX { d += 1; }
            self.indeg0[oid] = d;
        }
    }

    fn repair_machine(&mut self, m: usize) {
        self.repair_span(m, 0, self.machine_seq[m].len());
    }

    #[inline(always)]
    fn repair_span(&mut self, m: usize, from: usize, to: usize) {
        let len = self.machine_seq[m].len();
        for i in from..to {
            unsafe {
                let seq = &self.machine_seq[m];
                let o = *seq.get_unchecked(i);
                let p = *seq.get_unchecked(i.saturating_sub(1)) | 0usize.wrapping_sub((i == 0) as usize);
                let sc = *seq.get_unchecked((i + 1).min(len - 1)) | 0usize.wrapping_sub((i + 1 == len) as usize);
                *self.mpos.get_unchecked_mut(o) = i;
                *self.mp.get_unchecked_mut(o) = p;
                *self.ms.get_unchecked_mut(o) = sc;
                *self.indeg0.get_unchecked_mut(o) = (*self.pre.op_idx.get_unchecked(o) > 0) as u8 + (i > 0) as u8;
            }
        }
    }

    #[inline(always)]
    fn repair_adjacent(&mut self, m: usize, p: usize) {
        self.repair_span(m, p.saturating_sub(1), (p + 3).min(self.machine_seq[m].len()));
    }

    #[inline(always)]
    fn hd(&self, o: usize) -> u32 { unsafe { *self.heads.get_unchecked(o) } }
    #[inline(always)]
    fn he(&self, o: usize) -> u32 { unsafe { *self.hend.get_unchecked(o) } }
    #[inline(always)]
    fn qe(&self, o: usize) -> u32 { unsafe { *self.qend.get_unchecked(o) } }
    #[inline(always)]
    fn du(&self, o: usize) -> u32 { unsafe { *self.op_dur.get_unchecked(o) } }
    #[inline(always)]
    fn oidx(&self, o: usize) -> usize { unsafe { *self.pre.op_idx.get_unchecked(o) } }
    #[inline(always)]
    fn ojob(&self, o: usize) -> usize { unsafe { *self.pre.op_job.get_unchecked(o) } }
    #[inline(always)]
    fn jnops(&self, j: usize) -> usize { unsafe { *self.pre.job_nops.get_unchecked(j) } }

    fn eval(&mut self) -> Option<u32> {
        let n = self.pre.n_ops;
        const NONE: u32 = u32::MAX;
        {
            let nd = &mut self.nd;
            for o in 0..n {
                let ms = self.ms[o];
                nd[o] = [0, self.op_dur[o], self.js[o], if ms == usize::MAX { NONE } else { ms as u32 }, self.indeg0[o] as u32, 0, 0, 0];
            }
        }
        let mut tl = 0usize;
        for &oid in self.pre.job_off.iter() {
            if self.nd[oid][4] == 0 { self.topo[tl] = oid; tl += 1; }
        }
        let mut qi = 0;
        let mut makespan = 0u32;
        while qi < tl {
            let u = self.topo[qi]; qi += 1;
            let ru = self.nd[u];
            let end_u = ru[0] + ru[1];
            self.nd[u][6] = end_u;
            if end_u > makespan { makespan = end_u; }
            let js = ru[2];
            if js != NONE {
                let js = js as usize;
                let r = &mut self.nd[js];
                if end_u > r[0] { r[0] = end_u; }
                r[4] -= 1;
                if r[4] == 0 { self.topo[tl] = js; tl += 1; }
            }
            let mu = ru[3];
            if mu != NONE {
                let mu = mu as usize;
                let r = &mut self.nd[mu];
                if end_u > r[0] { r[0] = end_u; }
                r[4] -= 1;
                if r[4] == 0 { self.topo[tl] = mu; tl += 1; }
            }
        }
        if tl != n { return None; }
        for idx in (0..tl).rev() {
            let u = self.topo[idx];
            let ru = self.nd[u];
            let mut t = 0u32;
            if ru[2] != NONE { t = t.max(self.nd[ru[2] as usize][5]); }
            if ru[3] != NONE { t = t.max(self.nd[ru[3] as usize][5]); }
            self.nd[u][5] = t + ru[1];
        }
        for o in 0..n {
            let r = self.nd[o];
            self.heads[o] = r[0];
            self.hend[o] = r[6];
            self.qend[o] = r[5];
        }
        Some(makespan)
    }

    fn to_solution(&self) -> Solution {
        let mut job_schedule: Vec<Vec<(usize, u32)>> =
            self.pre.job_nops.iter().map(|&k| Vec::with_capacity(k)).collect();
        for oid in 0..self.pre.n_ops {
            let j = self.pre.op_job[oid];
            job_schedule[j].push((self.op_machine[oid], self.heads[oid]));
        }
        Solution { job_schedule }
    }
}

#[inline(always)]
fn swap_estimate(g: &Graph, m: usize, p: usize) -> u32 {
    let seq = &g.machine_seq[m];
    let a = unsafe { *seq.get_unchecked(p) };
    let b = unsafe { *seq.get_unchecked(p + 1) };
    let comp = |o: usize| g.he(o);
    let tailc = |o: usize| g.qe(o);
    let jp_comp = |o: usize| -> u32 { comp(o.saturating_sub(1)) & 0u32.wrapping_sub((g.oidx(o) > 0) as u32) };
    let js_tail = |o: usize| -> u32 {
        let j = g.ojob(o);
        tailc((o + 1).min(g.pre.n_ops - 1)) & 0u32.wrapping_sub((g.oidx(o) + 1 < g.jnops(j)) as u32)
    };
    let pm_comp = comp(unsafe { *seq.get_unchecked(p.saturating_sub(1)) }) & 0u32.wrapping_sub((p > 0) as u32);
    let sm_tail = tailc(unsafe { *seq.get_unchecked((p + 2).min(seq.len() - 1)) }) & 0u32.wrapping_sub((p + 2 < seq.len()) as u32);
    let h_b = jp_comp(b).max(pm_comp);
    let h_a = jp_comp(a).max(h_b + g.du(b));
    let t_a = js_tail(a).max(sm_tail);
    let t_b = js_tail(b).max(g.du(a) + t_a);
    (h_a + g.du(a) + t_a).max(h_b + g.du(b) + t_b)
}

fn insert_pos(g: &Graph, mt: usize, o: usize) -> usize {
    let ho = g.heads[o];
    let seq = &g.machine_seq[mt];
    for (i, &x) in seq.iter().enumerate() {
        if g.heads[x] > ho { return i; }
    }
    seq.len()
}

fn critical_path(g: &Graph, makespan: u32, path: &mut Vec<usize>) {
    let n = g.pre.n_ops;
    let crit = |o: usize| g.hd(o) + g.qe(o) == makespan;
    let mut start = usize::MAX;
    if g.dur_pos {
        for &o in g.pre.job_off.iter() {
            if crit(o) && g.hd(o) == 0 { start = o; break; }
        }
    } else {
        for o in 0..n {
            if crit(o) && g.heads[o] == 0 { start = o; break; }
        }
    }
    if start == usize::MAX {
        let mut best = u32::MAX;
        for o in 0..n { if crit(o) && g.heads[o] < best { best = g.heads[o]; start = o; } }
    }
    path.clear();
    let mut cur = start;
    loop {
        path.push(cur);
        let end = g.he(cur);
        let mut next = usize::MAX;
        let msc = unsafe { *g.ms.get_unchecked(cur) };
        if msc != usize::MAX {
            let v = msc;
            if crit(v) && g.hd(v) == end { next = v; }
        }
        if next == usize::MAX {
            if g.oidx(cur) + 1 < g.jnops(g.ojob(cur)) {
                let v = cur + 1;
                if crit(v) && g.hd(v) == end { next = v; }
            }
        }
        if next == usize::MAX { break; }
        cur = next;
    }
}

fn n5_moves(g: &Graph, path: &[usize], moves: &mut Vec<(usize, usize)>, blk: &mut Vec<(u32, u32)>) {
    blk.clear();
    moves.clear();
    let mut s0 = 0usize;
    for i in 1..path.len() {
        let o = unsafe { *path.get_unchecked(i) };
        let prev = unsafe { *path.get_unchecked(i - 1) };
        if !(unsafe { *g.op_machine.get_unchecked(o) == *g.op_machine.get_unchecked(prev) } && unsafe { *g.mpos.get_unchecked(o) == *g.mpos.get_unchecked(prev) + 1 }) {
            blk.push((s0 as u32, i as u32));
            s0 = i;
        }
    }
    if !path.is_empty() { blk.push((s0 as u32, path.len() as u32)); }

    let nb = blk.len();
    for bi in 0..nb {
        let bs = blk[bi].0 as usize;
        let be = blk[bi].1 as usize;
        if be - bs < 2 { continue; }
        let m = g.op_machine[path[bs]];
        if bi != 0 {
            moves.push((m, g.mpos[path[bs]]));
        }
        if bi != nb - 1 {
            let p = g.mpos[path[be - 2]];
            if !(bi != 0 && p == g.mpos[path[bs]]) { moves.push((m, p)); }
        }
    }
}

#[inline]
fn sweep_cap(pre: &Pre) -> usize {
    debug_assert!(pre.max_flex > 1);
    if !pre.common_route { 60 } else { 80 }
}

#[inline]
fn patience(pre: &Pre) -> usize {
    debug_assert!(pre.max_flex > 1);
    if !pre.common_route { 150_000 }
    else { 3_000 }
}

type HGraph = hybrid_engine::graph::Graph;
type HModel = hybrid_engine::model::Model;

fn mirror_load(hg: &mut HGraph, hm: &HModel, g: &Graph) -> bool {
    let mut sched: Vec<Vec<(usize, u32)>> = g.pre.job_nops.iter().map(|&k| vec![(0usize, 0u32); k]).collect();
    for m in 0..g.machine_seq.len() {
        for (i, &o) in g.machine_seq[m].iter().enumerate() {
            let j = g.pre.op_job[o];
            let k = g.pre.op_idx[o];
            sched[j][k] = (m, i as u32);
        }
    }
    hg.load_schedule(hm, &sched)
}

#[inline(always)]
fn mirror_eval(g: &mut Graph, hg: &mut HGraph) -> Option<u32> {
    let mk = hg.evaluate_tracked_js()?;
    hg.compute_tails_tracked_js();
    if hg.chg_full {
        let n = g.pre.n_ops;
        for o in 0..n {
            unsafe {
                let h = *hg.head.get_unchecked(o);
                *g.heads.get_unchecked_mut(o) = h;
                *g.hend.get_unchecked_mut(o) = h + *hg.dur.get_unchecked(o);
                *g.qend.get_unchecked_mut(o) = *hg.qend.get_unchecked(o);
            }
        }
    } else {
        for i in 0..hg.chg_n {
            unsafe {
                let o = *hg.chg.get_unchecked(i) as usize;
                let h = *hg.head.get_unchecked(o);
                *g.heads.get_unchecked_mut(o) = h;
                *g.hend.get_unchecked_mut(o) = h + *hg.dur.get_unchecked(o);
                *g.qend.get_unchecked_mut(o) = *hg.qend.get_unchecked(o);
            }
        }
    }
    hg.chg_n = 0;
    hg.chg_full = false;
    Some(mk)
}

fn tabu_run(
    g: &mut Graph, max_iter: usize, tenure: usize,
    full: bool, max_kicks: usize, fuel_floor: u64, rng: &mut SmallRng,
    hm: &HModel, use_gap: bool, abandon_above: u32,
) -> Option<u32> {
    let mut cur_real = g.eval()?;
    let mut hg = HGraph::new(hm);
    let mut inc = mirror_load(&mut hg, hm, g);
    if inc {
        match mirror_eval(g, &mut hg) { Some(mk) => { debug_assert_eq!(mk, cur_real); cur_real = mk; } None => { inc = false; } }
        if !inc { cur_real = g.eval()?; }
    }
    let mut best_om: Vec<usize> = g.op_machine.clone();
    let mut best_ms: Vec<Vec<usize>> = g.machine_seq.clone();
    let mut best_real = cur_real;
    let mut re_exp: Vec<usize> = vec![0; g.pre.n_ops];
    let mut swap_tabu: HashMap<(usize, usize), usize> = HashMap::with_hasher(seeded_hasher(&g.pre.seed));
    let mut tabu_hi: Vec<usize> = vec![0; g.pre.n_ops];
    let mut no_improve = 0usize;
    let mut kick_failed = false;
    let max_no_improve = if max_kicks > 0 { patience(g.pre) } else { 8 * tenure + 400 };
    let sweep_cap = sweep_cap(g.pre);
    let mut kicks_left = max_kicks;
    let n_ops = g.pre.n_ops;
    let mut snap = Snap::new(n_ops, g.machine_seq.len());
    let mut path: Vec<usize> = Vec::with_capacity(n_ops);
    let mut moves: Vec<(usize, usize)> = Vec::with_capacity(n_ops + 2);
    let mut blk: Vec<(u32, u32)> = Vec::with_capacity(n_ops);

    for it in 0..max_iter {
        if use_gap && it == 15_000 && best_real > abandon_above { break; }
        if fuel_left() <= fuel_floor || super::halted() { break; }
        snap.fill(g, true);
        critical_path(g, cur_real, &mut path);
        if path.len() < 2 { break; }
        if full { n5_moves_full(g, cur_real, &mut moves) } else { n5_moves(g, &path, &mut moves, &mut blk) };
        if moves.is_empty() { break; }
        let mut best_pos = (0usize, 0usize);
        let mut best_est = INF;
        let mut best_pair = (0usize, 0usize);
        let mut fb_pos = (0usize, 0usize);
        let mut fb_est = INF;
        let mut fb_pair = (0usize, 0usize);
        for &(m, p) in &moves {
            let seq = unsafe { g.machine_seq.get_unchecked(m) };
            let a = unsafe { *seq.get_unchecked(p) };
            let b = unsafe { *seq.get_unchecked(p + 1) };
            let pair = (a.min(b), a.max(b));
            let est = swap_estimate(g, m, p);
            let is_tabu = if unsafe { (*tabu_hi.get_unchecked(a) <= it) | (*tabu_hi.get_unchecked(b) <= it) } { false }
                          else { swap_tabu.get(&pair).map_or(false, |&exp| exp > it) };
            debug_assert_eq!(is_tabu, swap_tabu.get(&pair).map_or(false, |&exp| exp > it));
            let take = (!is_tabu | (est < best_real)) & (est < best_est);
            best_est = choose_u32(take, est, best_est);
            best_pos.0 = choose_usize(take, m, best_pos.0);
            best_pos.1 = choose_usize(take, p, best_pos.1);
            best_pair.0 = choose_usize(take, pair.0, best_pair.0);
            best_pair.1 = choose_usize(take, pair.1, best_pair.1);
            let take_fb = est < fb_est;
            fb_est = choose_u32(take_fb, est, fb_est);
            fb_pos.0 = choose_usize(take_fb, m, fb_pos.0);
            fb_pos.1 = choose_usize(take_fb, p, fb_pos.1);
            fb_pair.0 = choose_usize(take_fb, pair.0, fb_pair.0);
            fb_pair.1 = choose_usize(take_fb, pair.1, fb_pair.1);
        }
        let mut best_swap = (best_est < INF).then_some(best_pos);
        let fb_swap = (fb_est < INF).then_some(fb_pos);
        let mm = best_machine_move_mg(g, &snap, &path, best_real, &re_exp, it, &tabu_hi, sweep_cap);
        let mm_l = mm.map_or(INF, |(_, _, _, l)| l);
        let xs = if best_est >= cur_real && mm_l >= cur_real {
            best_machine_swap_mg(g, &snap, &path, best_real, &re_exp, it, &tabu_hi, sweep_cap)
        } else { None };
        let xs_l = xs.map_or(INF, |(_, _, l)| l);
        if best_swap.is_none() && mm.is_none() && xs.is_none() {
            if let Some((m, p)) = fb_swap {
                best_swap = Some((m, p));
                best_est = fb_est;
                best_pair = fb_pair;
            } else {
                break;
            }
        }
        let mut mg_revert: Option<(usize, usize, usize, u32)> = None;
        let mut swap_revert: Option<(usize, usize)> = None;
        let mut xs_revert: Option<(usize, usize, usize, u32, usize, usize, usize, u32)> = None;
        let mut xs_hg: Option<((u32, usize, u32), (u32, usize, u32))> = None;
        let mut hg_old: (u32, usize, u32) = (0, 0, 0);
        if xs_l < cur_real {
            let (v, u, _) = xs.unwrap();
            let mv = g.op_machine[v];
            let k = g.op_machine[u];
            debug_assert_ne!(mv, k);
            debug_assert_eq!(Some(g.mpos[v]), g.machine_seq[mv].iter().position(|&x| x == v));
            debug_assert_eq!(Some(g.mpos[u]), g.machine_seq[k].iter().position(|&x| x == u));
            let pv = g.mpos[v];
            let pu = g.mpos[u];
            let dv_old = g.op_dur[v];
            let du_old = g.op_dur[u];
            let dv_new = g.pre.dur_first(v, k);
            let du_new = g.pre.dur_first(u, mv);
            g.machine_seq[mv].remove(pv);
            g.machine_seq[k].remove(pu);
            g.machine_seq[k].insert(pu, v);
            g.machine_seq[mv].insert(pv, u);
            g.op_machine[v] = k;
            g.op_dur[v] = dv_new;
            g.op_machine[u] = mv;
            g.op_dur[u] = du_new;
            g.repair_machine(mv);
            g.repair_machine(k);
            if inc {
                let t1 = hg.reassign_at(v, k as u32, pu, dv_new);
                let t2 = hg.reassign_at(u, mv as u32, pv, du_new);
                xs_hg = Some((t1, t2));
            }
            re_exp[v] = it + tenure;
            re_exp[u] = it + tenure;
            tabu_hi[v] = tabu_hi[v].max(it + tenure);
            tabu_hi[u] = tabu_hi[u].max(it + tenure);
            xs_revert = Some((v, mv, pv, dv_old, u, k, pu, du_old));
        } else if mm_l < best_est {
            let (v, k, pos, _) = mm.unwrap();
            let m_old = g.op_machine[v];
            debug_assert_eq!(Some(g.mpos[v]), g.machine_seq[m_old].iter().position(|&x| x == v));
            let p_old = g.mpos[v];
            let old_dur = g.op_dur[v];
            let dt = g.pre.dur_first(v, k);
            g.machine_seq[m_old].remove(p_old);
            g.op_machine[v] = k;
            g.op_dur[v] = dt;
            g.machine_seq[k].insert(pos, v);
            g.repair_machine(m_old);
            g.repair_machine(k);
            if inc { hg_old = hg.reassign_at(v, k as u32, pos, dt); }
            re_exp[v] = it + tenure;
            tabu_hi[v] = tabu_hi[v].max(it + tenure);
            mg_revert = Some((v, m_old, p_old, old_dur));
        } else if let Some((m, p)) = best_swap {
            g.machine_seq[m].swap(p, p + 1);
            g.repair_adjacent(m, p);
            if inc { hg.swap_adjacent(best_pair.0 as u32, best_pair.1 as u32); }
            swap_tabu.insert(best_pair, it + tenure);
            tabu_hi[best_pair.0] = tabu_hi[best_pair.0].max(it + tenure);
            tabu_hi[best_pair.1] = tabu_hi[best_pair.1].max(it + tenure);
            swap_revert = Some((m, p));
        } else {
            break;
        }
        let ev = if inc { mirror_eval(g, &mut hg) } else { g.eval() };
        if inc {
            if let Some((v, _, _, _)) = mg_revert { g.hend[v] = g.heads[v] + g.op_dur[v]; }
            if let Some((v, _, _, _, u, _, _, _)) = xs_revert {
                g.hend[v] = g.heads[v] + g.op_dur[v];
                g.hend[u] = g.heads[u] + g.op_dur[u];
            }
        }
        cur_real = match ev {
            Some(r) => r,
            None => {
                if let Some((v, mv, pv, dv_old, u, k, pu, du_old)) = xs_revert {
                    debug_assert_eq!(g.machine_seq[mv][pv], u);
                    debug_assert_eq!(g.machine_seq[k][pu], v);
                    g.machine_seq[mv].remove(pv);
                    g.machine_seq[k].remove(pu);
                    g.machine_seq[k].insert(pu, u);
                    g.machine_seq[mv].insert(pv, v);
                    g.op_machine[v] = mv;
                    g.op_dur[v] = dv_old;
                    g.op_machine[u] = k;
                    g.op_dur[u] = du_old;
                    g.repair_machine(mv);
                    g.repair_machine(k);
                    if inc { if let Some((t1, t2)) = xs_hg { hg.undo_reassign(u, t2); hg.undo_reassign(v, t1); } }
                } else if let Some((v, m_old, p_old, old_dur)) = mg_revert {
                    let k = g.op_machine[v];
                    debug_assert_eq!(Some(g.mpos[v]), g.machine_seq[k].iter().position(|&x| x == v));
                    let pn = g.mpos[v];
                    g.machine_seq[k].remove(pn);
                    g.op_machine[v] = m_old;
                    g.op_dur[v] = old_dur;
                    g.machine_seq[m_old].insert(p_old, v);
                    g.repair_machine(k);
                    g.repair_machine(m_old);
                    if inc { hg.undo_reassign(v, hg_old); }
                } else if let Some((m, p)) = swap_revert {
                    let a = g.machine_seq[m][p]; let b = g.machine_seq[m][p + 1];
                    g.machine_seq[m].swap(p, p + 1);
                    g.repair_adjacent(m, p);
                    if inc { hg.swap_adjacent(a as u32, b as u32); }
                }
                let ev2 = if inc { mirror_eval(g, &mut hg) } else { g.eval() };
                if inc {
                    if let Some((v, _, _, _)) = mg_revert { g.hend[v] = g.heads[v] + g.op_dur[v]; }
                    if let Some((v, _, _, _, u, _, _, _)) = xs_revert {
                        g.hend[v] = g.heads[v] + g.op_dur[v];
                        g.hend[u] = g.heads[u] + g.op_dur[u];
                    }
                }
                match ev2 { Some(r) => r, None => break }
            }
        };
        if cur_real < best_real {
            best_real = cur_real;
            best_om.copy_from_slice(&g.op_machine);
            for (dst, src) in best_ms.iter_mut().zip(g.machine_seq.iter()) {
                dst.clear();
                dst.extend_from_slice(src);
            }
            no_improve = 0;
            kick_failed = false;
        } else {
            no_improve += 1;
            if no_improve >= max_no_improve {
                if kicks_left == 0 || kick_failed { break; }
                g.reset(&best_om, &best_ms);
                kick_critical(g, 3 + (max_kicks - kicks_left), rng);
                if inc { inc = mirror_load(&mut hg, hm, g); }
                cur_real = match if inc { mirror_eval(g, &mut hg) } else { g.eval() } { Some(r) => r, None => break };
                re_exp.fill(0);
                swap_tabu.clear();
                for h in tabu_hi.iter_mut() { *h = 0; }
                no_improve = 0;
                kicks_left -= 1;
                kick_failed = true;
            }
        }
    }
    g.reset(&best_om, &best_ms);
    g.eval();
    Some(best_real)
}

fn kick(g: &mut Graph, k: usize, rng: &mut SmallRng) {
    if g.eval().is_none() { return; }
    let nm = g.pre.num_machines;
    let mut applied = 0usize;
    let mut attempts = 0usize;
    while applied < k && attempts < k * 5 {
        attempts += 1;
        if rng.gen_bool(0.7) {
            let m = rng.gen_range(0..nm);
            let len = g.machine_seq[m].len();
            if len < 2 { continue; }
            let p = rng.gen_range(0..len - 1);
            g.machine_seq[m].swap(p, p + 1);
            g.repair_machine(m);
            if g.eval().is_none() { g.machine_seq[m].swap(p, p + 1); g.repair_machine(m); } else { applied += 1; }
        } else {
            let o = rng.gen_range(0..g.pre.n_ops);
            let j = g.pre.op_job[o];
            let oi = g.pre.op_idx[o];
            let flex = g.pre.job_ops[j][oi].len();
            if flex < 2 { continue; }
            let m_old = g.op_machine[o];
            let (k2, dt) = g.pre.job_ops[j][oi][rng.gen_range(0..flex)];
            if k2 == m_old { continue; }
            debug_assert_eq!(Some(g.mpos[o]), g.machine_seq[m_old].iter().position(|&x| x == o));
            let p_old = g.mpos[o];
            let dur_old = g.op_dur[o];
            g.machine_seq[m_old].remove(p_old);
            g.op_machine[o] = k2;
            g.op_dur[o] = dt;
            let pins = insert_pos(g, k2, o);
            g.machine_seq[k2].insert(pins, o);
            g.repair_machine(m_old);
            g.repair_machine(k2);
            if g.eval().is_none() {
                debug_assert_eq!(Some(g.mpos[o]), g.machine_seq[k2].iter().position(|&x| x == o));
                let pn = g.mpos[o];
                g.machine_seq[k2].remove(pn);
                g.op_machine[o] = m_old;
                g.op_dur[o] = dur_old;
                g.machine_seq[m_old].insert(p_old, o);
                g.repair_machine(k2);
                g.repair_machine(m_old);
            } else {
                applied += 1;
            }
        }
    }
    let _ = g.eval();
}

fn kick_critical(g: &mut Graph, strength: usize, rng: &mut SmallRng) {
    let cur = match g.eval() { Some(r) => r, None => return };
    let mut path: Vec<usize> = Vec::new();
    critical_path(g, cur, &mut path);
    if path.len() < 2 { kick(g, strength, rng); return; }
    let mut cands: Vec<(usize, usize)> = Vec::with_capacity(path.len() * 2);
    for &u in &path {
        let m = g.op_machine[u];
        debug_assert_eq!(Some(g.mpos[u]), g.machine_seq[m].iter().position(|&x| x == u));
        {
            let pos = g.mpos[u];
            if pos > 0 { cands.push((m, pos - 1)); }
            if pos + 1 < g.machine_seq[m].len() { cands.push((m, pos)); }
        }
    }
    cands.sort_unstable();
    cands.dedup();
    if cands.is_empty() { kick(g, strength, rng); return; }
    let mut applied = 0usize;
    let mut attempts = 0usize;
    while applied < strength && attempts < strength * 5 {
        attempts += 1;
        let (m, pos) = cands[rng.gen_range(0..cands.len())];
        if pos + 1 < g.machine_seq[m].len() {
            g.machine_seq[m].swap(pos, pos + 1);
            g.repair_machine(m);
            if g.eval().is_none() { g.machine_seq[m].swap(pos, pos + 1); g.repair_machine(m); } else { applied += 1; }
        }
    }
    let _ = g.eval();
}

#[inline]
fn best_second_counts_ref(time: u32, avail: &[u32], elig: &[(usize, u32)]) -> (u32, u32, usize) {
    let mut best = INF;
    let mut second = INF;
    let mut cnt = 0usize;
    for &(m, pt) in elig {
        let end = time.max(avail[m]).saturating_add(pt);
        if end < best { second = best; best = end; cnt = 1; }
        else if end == best { cnt += 1; }
        else if end < second { second = end; }
    }
    if cnt > 1 { second = best; }
    (best, second, cnt.max(1))
}

fn fjsp_construct_ref(pre: &Pre, der: &Der, k: usize, rng: &mut SmallRng, route: Option<&[Vec<f32>]>)
    -> (Vec<usize>, Vec<Vec<usize>>) {
    let nj = pre.num_jobs;
    let nm = pre.num_machines;
    let mut job_next = vec![0usize; nj];
    let mut job_ready = vec![0u32; nj];
    let mut avail = vec![0u32; nm];
    let mut load = der.machine_load0.clone();
    let mut work = vec![0u64; nm];
    let mut op_machine = vec![0usize; pre.n_ops];
    let mut machine_seq: Vec<Vec<usize>> = vec![Vec::new(); nm];
    let mut remaining = pre.n_ops;
    let mut time = 0u32;
    let use_rand = k > 1;
    let js = der.jobshopness;
    let fl = 1.0 - js;
    let mut cands: Vec<(f64, usize, u32, usize)> = Vec::new();

    while remaining > 0 {
        let idle: Vec<usize> = (0..nm).filter(|&m| avail[m] <= time).collect();
        let sum_work: u64 = work.iter().sum();
        let avg_work = sum_work as f64 / (nm as f64).max(1.0);
        for &m in &idle {
            cands.clear();
            for j in 0..nj {
                let oi = job_next[j];
                if oi >= pre.job_nops[j] || job_ready[j] > time { continue; }
                let elig = &pre.job_ops[j][oi];
                let Some(&(_, pt)) = elig.iter().find(|&&(mm, _)| mm == m) else { continue };
                let (best_end, second_end, cnt) = best_second_counts_ref(time, &avail, elig);
                if time.max(avail[m]).saturating_add(pt) != best_end { continue; }
                let oid = pre.op_id(j, oi);
                let flex = elig.len() as f64;
                let flex_inv = 1.0 / flex;
                let regret = if second_end >= INF { der.avg_op_min * 2.6 } else { (second_end - best_end) as f64 };
                let reg_n = (regret / der.avg_op_min.max(1.0)).clamp(0.0, 6.0);
                let scar_urg = 1.0 / (cnt as f64).max(1.0);
                let load_n = load[m] / der.avg_machine_load.max(1e-9);
                let scar_n = der.machine_scarcity[m] / der.avg_machine_scarcity;
                let scarce_match = scar_n * (flex_inv - 1.0 / der.flex_avg);
                let end_n = best_end as f64 / der.time_scale.max(1.0);
                let proc_n = pt as f64 / der.avg_op_min.max(1.0);
                let rem_min_n = der.suf_min[j][oi] as f64 / der.horizon.max(1.0);
                let progress = 1.0 - remaining as f64 / (pre.n_ops as f64).max(1.0);
                let end_w = (0.90 * fl + 0.72 * js) + (0.62 + 0.12 * fl) * progress + 0.18 * der.high_flex;
                let reg_w = (0.50 * fl + 0.78 * js) + 0.18 * (1.0 - progress);
                let load_w = if der.flex_avg >= 5.0 { -(0.45 * fl + 0.75 * js) * der.flex_factor }
                             else { (0.45 * fl + 0.75 * js) * der.flex_factor };
                let pop_pen = if der.chaotic_like && elig.len() >= 2 {
                    (0.07 + 0.15 * (1.0 - progress)).clamp(0.05, 0.24) * der.machine_best_pop[m] * der.flex_factor
                } else { 0.0 };
                let bal_pen = if der.chaotic_like {
                    let dw = (avg_work + (der.avg_op_min * 3.0).max(1.0)).max(1.0);
                    let r = work[m] as f64 / dw;
                    -0.07 * (r / (r + 1.0)).clamp(0.0, 1.0)
                } else { 0.0 };
                let jitter = if use_rand { rng.gen::<f64>() * 1e-9 } else { 0.0 };
                let route_bonus = route.map_or(0.0, |r| 0.90 * r[oid][m] as f64 * der.flex_factor);
                let score = 1.05 * rem_min_n
                    + reg_w * der.flex_factor * reg_n
                    + 0.62 * der.flex_factor * flex_inv
                    + 0.55 * der.flex_factor * scarce_match
                    + load_w * load_n
                    + 0.20 * der.flex_factor * scar_urg
                    - end_w * end_n
                    - (0.18 * fl + 0.12 * js) * proc_n
                    - pop_pen
                    + bal_pen
                    + route_bonus
                    + jitter;
                cands.push((score, j, pt, oid));
            }
            if cands.is_empty() { continue; }
            let (_, j, pt, oid) = if use_rand {
                cands.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
                if der.chaotic_like {
                    let progress = 1.0 - remaining as f64 / (pre.n_ops as f64).max(1.0);
                    let k_eff = if progress > 0.80 { 1 } else if progress > 0.60 { (k + 1) / 2 } else { k };
                    let kk = k_eff.max(1).min(cands.len()).min(8);
                    if kk <= 1 {
                        cands[0]
                    } else {
                        let smin = cands[kk - 1].0;
                        let mut wsum = 0.0f64;
                        for i in 0..kk { let d = cands[i].0 - smin; wsum += d * d; }
                        if wsum <= 1e-18 {
                            cands[rng.gen_range(0..kk)]
                        } else {
                            let mut r = rng.gen::<f64>() * wsum;
                            let mut sel = kk - 1;
                            for i in 0..kk { let d = cands[i].0 - smin; let wgt = d * d; if r < wgt { sel = i; break; } r -= wgt; }
                            cands[sel]
                        }
                    }
                } else {
                    let kk = k.min(cands.len());
                    cands[rng.gen_range(0..kk)]
                }
            } else {
                *cands.iter().max_by(|a, b| a.0.partial_cmp(&b.0).unwrap().then(b.1.cmp(&a.1))).unwrap()
            };
            let oi = job_next[j];
            let start = time.max(avail[m]);
            let end = start + pt;
            op_machine[oid] = m;
            machine_seq[m].push(oid);
            job_next[j] += 1;
            job_ready[j] = end;
            avail[m] = end;
            work[m] += pt as u64;
            let elig = &pre.job_ops[j][oi];
            let delta = der.op_min[oid] as f64 / (elig.len() as f64).max(1.0);
            for &(mm, _) in elig { load[mm] = (load[mm] - delta).max(0.0); }
            remaining -= 1;
        }
        if remaining == 0 { break; }
        let mut next: Option<u32> = None;
        for &t in &avail { if t > time { next = Some(next.map_or(t, |b| b.min(t))); } }
        for j in 0..nj {
            if job_next[j] < pre.job_nops[j] && job_ready[j] > time {
                let t = job_ready[j];
                next = Some(next.map_or(t, |b| b.min(t)));
            }
        }
        match next { Some(t) => time = t, None => break }
    }
    (op_machine, machine_seq)
}

struct PoolMember {
    mk: u32,
    om: Vec<usize>,
    ms: Vec<Vec<usize>>,
    deep: bool,
}

fn sol_distance(
    pre: &Pre, om_a: &[usize], ms_a: &[Vec<usize>], om_b: &[usize], pb: &[usize], pa: &mut [usize],
) -> usize {
    let n = pre.n_ops;
    let mut d = 0usize;
    for o in 0..n { d += 2 * (om_a[o] != om_b[o]) as usize; }
    for seq in ms_a { for (p, &o) in seq.iter().enumerate() { pa[o] = p; } }
    for o in 0..n { d += (pa[o] != pb[o]) as usize; }
    d
}

fn pool_consider(
    pool: &mut Vec<PoolMember>, pre: &Pre, mk: u32,
    om: &[usize], ms: &[Vec<usize>], cap: usize, min_dist: usize,
) -> bool {
    let mut nearest = usize::MAX;
    let mut nd = usize::MAX;
    let mut pa = vec![0usize; pre.n_ops];
    let mut pb = vec![0usize; pre.n_ops];
    for seq in ms { for (p, &o) in seq.iter().enumerate() { pb[o] = p; } }
    for (i, e) in pool.iter().enumerate() {
        let dd = sol_distance(pre, &e.om, &e.ms, om, &pb, &mut pa);
        if dd < nd { nd = dd; nearest = i; }
    }
    if nearest != usize::MAX && nd < min_dist {
        if mk < pool[nearest].mk {
            pool[nearest].mk = mk;
            pool[nearest].om.copy_from_slice(om);
            for (dst, src) in pool[nearest].ms.iter_mut().zip(ms.iter()) { dst.clear(); dst.extend_from_slice(src); }
            pool[nearest].deep = false;
            return true;
        }
        return false;
    }
    if pool.len() < cap {
        pool.push(PoolMember { mk, om: om.to_vec(), ms: ms.to_vec(), deep: false });
        return true;
    }
    let mut worst = 0usize;
    for i in 1..pool.len() { if pool[i].mk > pool[worst].mk { worst = i; } }
    if mk < pool[worst].mk {
        pool[worst] = PoolMember { mk, om: om.to_vec(), ms: ms.to_vec(), deep: false };
        return true;
    }
    false
}

fn build_consensus(pre: &Pre, pool: &[PoolMember]) -> Vec<Vec<f32>> {
    let nm = pre.num_machines;
    let mut route = vec![vec![0f32; nm]; pre.n_ops];
    if pool.is_empty() { return route; }
    let mut idx: Vec<usize> = (0..pool.len()).collect();
    idx.sort_by_key(|&i| pool[i].mk);
    let mut wsum = 0f32;
    for (rank, &i) in idx.iter().enumerate() {
        let w = 1.0 / (1.0 + rank as f32);
        wsum += w;
        for oid in 0..pre.n_ops { route[oid][pool[i].om[oid]] += w; }
    }
    if wsum > 0.0 { for r in route.iter_mut() { for v in r.iter_mut() { *v /= wsum; } } }
    route
}

fn make_seed(pre: &Pre, der: &Der, idx: usize, rng: &mut SmallRng)
    -> (Vec<usize>, Vec<Vec<usize>>) {
    if der.use_rich {
        if idx == 0 {
            fjsp_construct(pre, der, 0, rng, None)
        } else if idx % 5 == 4 {
            kacem_construct(pre, Some(rng))
        } else {
            let k = 2 + (idx % 4);
            fjsp_construct(pre, der, k, rng, None)
        }
    } else {
        if idx == 0 {
            dispatch_construct(pre, 0, None, 0)
        } else if idx % 4 == 3 {
            kacem_construct(pre, Some(rng))
        } else {
            let rule = (idx % 5) as u8;
            let top_k = 2 + (idx % 5);
            dispatch_construct(pre, rule, Some(rng), top_k)
        }
    }
}

struct Best<'a> {
    mk: u32,
    om: Vec<usize>,
    ms: Vec<Vec<usize>>,
    save: &'a dyn Fn(&Solution) -> Result<()>,
}

impl Best<'_> {
    fn offer(&mut self, challenge: &Challenge, g: &Graph, mk: u32) -> Result<bool> {
        if mk >= self.mk { return Ok(false); }
        let s = g.to_solution();
        if challenge.evaluate_makespan(&s).is_err() { return Ok(false); }
        self.mk = mk;
        (self.save)(&s)?;
        self.om.copy_from_slice(&g.op_machine);
        for (d, sm) in self.ms.iter_mut().zip(g.machine_seq.iter()) { d.clear(); d.extend_from_slice(sm); }
        Ok(true)
    }
}

fn solve_pool(
    challenge: &Challenge, pre: &Pre, der: &Der,
    save_solution: &dyn Fn(&Solution) -> Result<()>, rng: &mut SmallRng,
) -> Result<()> {
    let high = der.chaotic_like;
    let tenure = 8 + pre.num_jobs / 4;
    let cap = 16usize;
    let elites = if high { 6usize } else { 3usize };
    let min_dist = (pre.n_ops / 16 + 2).max(2);
    let polish_iters = 4000usize;
    let deep_iters = if high { 200000usize } else { 400000usize };

    let avail_fuel = fuel_left();
    let work_cap = if high { FJSP_WORK_CAP_HIGH } else { FJSP_WORK_CAP_MEDIUM };
    let total0 = avail_fuel.saturating_sub(FUEL_STOP).min(work_cap);
    let mut floor_fuel = avail_fuel.saturating_sub(total0);
    let scale: u64 = if high { 1475 } else { 1492 };
    let mut cal = Cal { f_ref: [0u64; 16], f_new: [0u64; 16], minus: 0, plus: 0 };

    let (om0, ms0) = if der.use_rich { fjsp_construct_ref(pre, der, 0, rng, None) } else { make_seed(pre, der, 0, rng) };
    let mut g = Graph::new(pre, om0, ms0);
    let hm = HModel::build(challenge);
    let mut pool: Vec<PoolMember> = Vec::new();
    let mut best = Best { mk: INF, om: g.op_machine.clone(), ms: g.machine_seq.clone(), save: save_solution };

    let a0_cap = 24usize;
    if high {
        let a0_fuel = (total0 * 15 / 100).max(15_000_000_000u64.min(total0 * 30 / 100));
        let a0_floor = floor_fuel + total0.saturating_sub(a0_fuel);
        let mut route: Vec<Vec<f32>> = Vec::new();
        let mut c = 0usize;
        while cal.left() > a0_floor && c < 4000 {
            if c % 24 == 0 && pool.len() >= 3 { route = build_consensus(pre, &pool); }
            let k = 2 + (c % 5);
            let use_route = !route.is_empty() && c % 2 == 0;
            let (om, ms) = cal.construct(pre, der, k, rng, if use_route { Some(&route[..]) } else { None });
            g.reset(&om, &ms);
            if let Some(mk) = g.eval() {
                best.offer(challenge, &g, mk)?;
                pool_consider(&mut pool, pre, mk, &g.op_machine, &g.machine_seq, a0_cap, min_dist);
            }
            c += 1;
        }
    } else {
        let a0_floor = floor_fuel + total0 * 85 / 100;
        let mut c = 0usize;
        while cal.left() > a0_floor && c < 4000 {
            let k = 2 + (c % 5);
            let (om, ms) = cal.construct(pre, der, k, rng, None);
            g.reset(&om, &ms);
            if let Some(mk) = g.eval() {
                best.offer(challenge, &g, mk)?;
                pool_consider(&mut pool, pre, mk, &g.op_machine, &g.machine_seq, a0_cap, min_dist);
            }
            c += 1;
        }
    }
    if pool.is_empty() {
        if let Some(mk) = g.eval() {
            pool_consider(&mut pool, pre, mk, &g.op_machine, &g.machine_seq, cap, min_dist);
        }
    }

    let rem_ref = cal.left().saturating_sub(floor_fuel);
    let search = (rem_ref as u128 * scale as u128 / 1000) as u64;
    floor_fuel = fuel_left().saturating_sub(search);
    let total0 = (total0 as u128 * scale as u128 / 1000) as u64;
    let mut refresh_idx = 0usize;
    let mut kk = 2usize;
    let mut stall = 0usize;

    while fuel_left() > floor_fuel && !super::halted() {
        let fuel_round_start = fuel_left();
        pool.sort_by(|a, b| a.mk.cmp(&b.mk)
            .then_with(|| a.om.cmp(&b.om))
            .then_with(|| a.ms.cmp(&b.ms)));
        let e = elites.min(pool.len());
        let mut improved = false;

        for i in 0..e {
            if fuel_left() <= floor_fuel { break; }
            if pool[i].deep { continue; }
            let rem = fuel_left().saturating_sub(floor_fuel);
            let floor = (fuel_left() - rem / 3).max(floor_fuel);
            let abandon_above = if high && i > 0 && best.mk != INF { best.mk + best.mk / 400 } else { INF };
            g.reset(&pool[i].om, &pool[i].ms);
            if let Some(mk) = tabu_run(&mut g, deep_iters, tenure, true, 8, floor, rng, &hm, high, abandon_above) {
                if mk < pool[i].mk {
                    pool[i].mk = mk;
                    pool[i].om.copy_from_slice(&g.op_machine);
                    for (d, sm) in pool[i].ms.iter_mut().zip(g.machine_seq.iter()) { d.clear(); d.extend_from_slice(sm); }
                    pool[i].deep = false;
                } else {
                    pool[i].deep = true;
                }
                if best.offer(challenge, &g, mk)? { improved = true; }
            }
        }

        if fuel_left() > floor_fuel && best.mk != INF {
            let rem = fuel_left().saturating_sub(floor_fuel);
            let slice = if high { (total0 * 6 / 100).min(rem) } else { rem / 3 };
            let floor = (fuel_left() - slice).max(floor_fuel);
            g.reset(&best.om, &best.ms);
            kick_critical(&mut g, kk, rng);
            if let Some(mk) = tabu_run(&mut g, deep_iters, tenure, true, 6, floor, rng, &hm, high, INF) {
                if best.offer(challenge, &g, mk)? { improved = true; }
                pool_consider(&mut pool, pre, mk, &g.op_machine, &g.machine_seq, cap, min_dist);
            }
        }

        if fuel_left() > floor_fuel {
            let (om, ms) = if high && !pool.is_empty() && refresh_idx % 2 == 0 {
                let route = build_consensus(pre, &pool);
                fjsp_construct(pre, der, 3, rng, Some(&route))
            } else {
                make_seed(pre, der, refresh_idx, rng)
            };
            refresh_idx += 1;
            g.reset(&om, &ms);
            if let Some(mk) = tabu_run(&mut g, polish_iters, tenure, false, 0, floor_fuel, rng, &hm, high, INF) {
                if best.offer(challenge, &g, mk)? { improved = true; }
                pool_consider(&mut pool, pre, mk, &g.op_machine, &g.machine_seq, cap, min_dist);
            }
        }

        if improved {
            stall = 0; kk = 2;
        } else {
            stall += 1;
            if stall % 3 == 0 { kk = (kk + 1).min(8); }
        }

        if high && stall >= 3 { break; }
        if fuel_left() >= fuel_round_start { break; }
    }

    Ok(())
}

fn greedy_floor(pre: &Pre, guarded: &dyn Fn(&Solution) -> Result<()>) -> Result<()> {
    let (om0, ms0) = dispatch_construct(pre, 0, None, 0);
    let mut g = Graph::new(pre, om0, ms0);
    for rule in 0..5u8 {
        let (om, ms) = dispatch_construct(pre, rule, None, 0);
        g.reset(&om, &ms);
        if g.eval().is_some() {
            guarded(&g.to_solution())?;
        }
    }
    Ok(())
}

pub(super) fn solve(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    der: &Der,
    common_route: bool,
) -> Result<()> {
    let pre = Pre::build(challenge, common_route);
    let best_mk = std::cell::Cell::new(u32::MAX);
    let guarded = |s: &Solution| -> Result<()> {
        if let Ok(mk) = challenge.evaluate_makespan(s) {
            if mk <= best_mk.get() {
                best_mk.set(mk);
                return save_solution(s);
            }
        }
        Ok(())
    };
    let mut rng = SmallRng::from_seed(challenge.seed);
    solve_pool(challenge, &pre, der, &guarded, &mut rng)?;
    greedy_floor(&pre, &guarded)?;
    Ok(())
}

#[inline(always)]
fn fjsp_construct(pre: &Pre, der: &Der, k: usize, rng: &mut SmallRng, route: Option<&[Vec<f32>]>)
    -> (Vec<usize>, Vec<Vec<usize>>) {
    match (der.chaotic_like, k > 1) {
        (true, true) => fjsp_construct_impl::<true, true>(pre, der, k, rng, route),
        (true, false) => fjsp_construct_impl::<true, false>(pre, der, k, rng, route),
        (false, true) => fjsp_construct_impl::<false, true>(pre, der, k, rng, route),
        (false, false) => fjsp_construct_impl::<false, false>(pre, der, k, rng, route),
    }
}

fn fjsp_construct_impl<const HIGH: bool, const RANDOM: bool>(pre: &Pre, der: &Der, k: usize, rng: &mut SmallRng, route: Option<&[Vec<f32>]>)
    -> (Vec<usize>, Vec<Vec<usize>>) {
    let nj = pre.num_jobs;
    let nm = pre.num_machines;
    let mut job_next = vec![0usize; nj];
    let mut job_ready = vec![0u32; nj];
    let mut avail = vec![0u32; nm];
    let mut load = der.machine_load0.clone();
    let mut work = vec![0u64; nm];
    let mut op_machine = vec![0usize; pre.n_ops];
    let mut machine_seq: Vec<Vec<usize>> = vec![Vec::new(); nm];
    let mut remaining = pre.n_ops;
    let mut time = 0u32;
    let use_rand = RANDOM;
    let js = der.jobshopness;
    let fl = 1.0 - js;
    let mut cands: Vec<(f64, usize, u32, usize)> = Vec::with_capacity(nj);

    let load_w = if der.flex_avg >= 5.0 { -(0.45 * fl + 0.75 * js) * der.flex_factor }
                 else { (0.45 * fl + 0.75 * js) * der.flex_factor };
    let load_scale = der.avg_machine_load.max(1e-9);
    let op_scale = der.avg_op_min.max(1.0);
    let time_scale = der.time_scale.max(1.0);
    let horizon = der.horizon.max(1.0);
    let flex_base = 1.0 / der.flex_avg;
    let proc_w = 0.18 * fl + 0.12 * js;
    while remaining > 0 {
        let sum_work: u64 = work.iter().sum();
        let avg_work = sum_work as f64 / (nm as f64).max(1.0);
        for m in 0..nm {
            if avail[m] > time { continue; }
            cands.clear();
            let progress = 1.0 - remaining as f64 / (pre.n_ops as f64).max(1.0);
            let limit = if HIGH {
                (if progress > 0.80 { 1 } else if progress > 0.60 { (k + 1) / 2 } else { k }).max(1).min(8)
            } else { k.max(1) };
            let load_n = load[m] / load_scale;
            let scar_n = der.machine_scarcity[m] / der.avg_machine_scarcity;
            let end_w = (0.90 * fl + 0.72 * js) + (0.62 + 0.12 * fl) * progress + 0.18 * der.high_flex;
            let reg_w = (0.50 * fl + 0.78 * js) + 0.18 * (1.0 - progress);
            let pop_m = if HIGH {
                (0.07 + 0.15 * (1.0 - progress)).clamp(0.05, 0.24) * der.machine_best_pop[m] * der.flex_factor
            } else { 0.0 };
            let bal_pen = if HIGH {
                let dw = (avg_work + (der.avg_op_min * 3.0).max(1.0)).max(1.0);
                let r = work[m] as f64 / dw;
                -0.07 * (r / (r + 1.0)).clamp(0.0, 1.0)
            } else { 0.0 };
            let start_m = time.max(avail[m]);
            for j in 0..nj {
                let oi = unsafe { *job_next.get_unchecked(j) };
                if unsafe { (oi >= *pre.job_nops.get_unchecked(j)) | (*job_ready.get_unchecked(j) > time) } { continue; }
                let oid = unsafe { *pre.job_off.get_unchecked(j) + oi };
                let pt = pre.dur_first(oid, m);
                if pt == u32::MAX { continue; }
                let elig = pre.eligible(oid);
                let (best_end, second_end, cnt) = best_second_counts(time, &avail, elig);
                if start_m.saturating_add(pt) != best_end { continue; }
                let flex = elig.len() as f64;
                let flex_inv = 1.0 / flex;
                let regret = if second_end >= INF { der.avg_op_min * 2.6 } else { (second_end - best_end) as f64 };
                let reg_n = (regret / op_scale).clamp(0.0, 6.0);
                let scar_urg = 1.0 / (cnt as f64).max(1.0);
                let scarce_match = scar_n * (flex_inv - flex_base);
                let end_n = best_end as f64 / time_scale;
                let proc_n = pt as f64 / op_scale;
                let rem_min_n = unsafe { *der.suf_min.get_unchecked(j).get_unchecked(oi) } as f64 / horizon;
                let pop_pen = if elig.len() >= 2 { pop_m } else { 0.0 };
                let jitter = if use_rand { rng.gen::<f64>() * 1e-9 } else { 0.0 };
                let route_bonus = route.map_or(0.0, |r| 0.90 * r[oid][m] as f64 * der.flex_factor);
                let score = 1.05 * rem_min_n
                    + reg_w * der.flex_factor * reg_n
                    + 0.62 * der.flex_factor * flex_inv
                    + 0.55 * der.flex_factor * scarce_match
                    + load_w * load_n
                    + 0.20 * der.flex_factor * scar_urg
                    - end_w * end_n
                    - proc_w * proc_n
                    - pop_pen
                    + bal_pen
                    + route_bonus
                    + jitter;
                if RANDOM {
                    let c = (score, j, pt, oid);
                    let pos = cands.partition_point(|a| a.0.partial_cmp(&score).unwrap().is_gt()
                        | ((a.0 == score) & (a.1 < j)));
                    if pos < limit {
                        if cands.len() == limit { cands.pop(); }
                        cands.insert(pos, c);
                    }
                } else { cands.push((score, j, pt, oid)); }
            }
            if cands.is_empty() { continue; }
            let (_, j, pt, oid) = if use_rand {
                if HIGH {
                    let progress = 1.0 - remaining as f64 / (pre.n_ops as f64).max(1.0);
                    let k_eff = if progress > 0.80 { 1 } else if progress > 0.60 { (k + 1) / 2 } else { k };
                    let kk = k_eff.max(1).min(cands.len()).min(8);
                    if kk <= 1 {
                        cands[0]
                    } else {
                        let smin = cands[kk - 1].0;
                        let mut wsum = 0.0f64;
                        for i in 0..kk { let d = cands[i].0 - smin; wsum += d * d; }
                        if wsum <= 1e-18 {
                            cands[rng.gen_range(0..kk)]
                        } else {
                            let mut r = rng.gen::<f64>() * wsum;
                            let mut sel = kk - 1;
                            for i in 0..kk { let d = cands[i].0 - smin; let wgt = d * d; if r < wgt { sel = i; break; } r -= wgt; }
                            cands[sel]
                        }
                    }
                } else {
                    let kk = k.min(cands.len());
                    cands[rng.gen_range(0..kk)]
                }
            } else {
                *cands.iter().max_by(|a, b| a.0.partial_cmp(&b.0).unwrap().then(b.1.cmp(&a.1))).unwrap()
            };
            let start = time.max(avail[m]);
            let end = start + pt;
            op_machine[oid] = m;
            machine_seq[m].push(oid);
            job_next[j] += 1;
            job_ready[j] = end;
            avail[m] = end;
            work[m] += pt as u64;
            let elig = pre.eligible(oid);
            let delta = der.op_min[oid] as f64 / (elig.len() as f64).max(1.0);
            for &(mm, _) in elig { load[mm] = (load[mm] - delta).max(0.0); }
            remaining -= 1;
        }
        if remaining == 0 { break; }
        let mut next = u32::MAX;
        let mut found = false;
        for &t in &avail {
            let take = t > time;
            next = next.min(choose_u32(take, t, u32::MAX));
            found |= take;
        }
        for j in 0..nj {
            let t = unsafe { *job_ready.get_unchecked(j) };
            let take = unsafe { *job_next.get_unchecked(j) < *pre.job_nops.get_unchecked(j) } & (t > time);
            next = next.min(choose_u32(take, t, u32::MAX));
            found |= take;
        }
        if !found { break; }
        time = next;
    }
    (op_machine, machine_seq)
}

#[inline(always)]
fn best_second_counts(time: u32, avail: &[u32], elig: &[(usize, u32)]) -> (u32, u32, usize) {
    let mut best = INF;
    let mut second = INF;
    let mut cnt = 0usize;
    for &(m, pt) in elig {
        let end = time.max(unsafe { *avail.get_unchecked(m) }).saturating_add(pt);
        let lt = end < best;
        let eq = end == best;
        second = choose_u32(lt, best, choose_u32(!eq & (end < second), end, second));
        cnt = choose_usize(lt, 1, cnt + eq as usize);
        best = best.min(end);
    }
    if cnt > 1 { second = best; }
    (best, second, cnt.max(1))
}

struct Cal { f_ref: [u64; 16], f_new: [u64; 16], minus: u64, plus: u64 }
impl Cal {
    #[inline]
    fn left(&self) -> u64 { (fuel_left() + self.minus).saturating_sub(self.plus) }
    fn construct(&mut self, pre: &Pre, der: &Der, k: usize, rng: &mut SmallRng, route: Option<&[Vec<f32>]>)
        -> (Vec<usize>, Vec<Vec<usize>>) {
        let key = (k * 2 + route.is_some() as usize) & 15;
        if self.f_new[key] == 0 {
            let mut r2 = rng.clone();
            let f0 = fuel_left();
            let _ = fjsp_construct(pre, der, k, &mut r2, route);
            let f1 = fuel_left();
            let res = fjsp_construct_ref(pre, der, k, rng, route);
            let f2 = fuel_left();
            self.f_new[key] = (f0 - f1).max(1);
            self.f_ref[key] = f1 - f2;
            self.minus += f0 - f1;
            res
        } else {
            let f0 = fuel_left();
            let res = fjsp_construct(pre, der, k, rng, route);
            let fd = f0 - fuel_left();
            self.minus += fd;
            self.plus += ((fd as u128 * self.f_ref[key] as u128) / self.f_new[key] as u128) as u64;
            res
        }
    }
}

struct Snap {
    off: Vec<usize>,
    he: Vec<u32>,
    qe: Vec<u32>,
    gap: Vec<u32>,
}

impl Snap {
    fn new(n_ops: usize, nm: usize) -> Snap {
        Snap { off: vec![0; nm + 1], he: vec![0; n_ops + nm], qe: vec![0; n_ops + nm], gap: vec![0; nm] }
    }

    #[inline(always)]
    fn fill_one(&mut self, g: &Graph, o: usize, off: usize, a: &mut u32, lo: &mut u32) {
        let he = g.he(o);
        let qe = g.qe(o);
        unsafe {
            *self.he.get_unchecked_mut(off + 1) = he;
            *self.qe.get_unchecked_mut(off) = qe;
        }
        *lo = (*lo).min(*a + qe);
        *a = he;
    }

    #[inline(always)]
    fn fill(&mut self, g: &Graph, use_gap: bool) {
        let mut off = 0usize;
        for (k, seq) in g.machine_seq.iter().enumerate() {
            self.off[k] = off;
            self.he[off] = 0;
            let mut a = 0u32;
            let mut lo = u32::MAX;
            let mut p = 0usize;
            let end = seq.len() & !3usize;
            while p < end {
                unsafe {
                    self.fill_one(g, *seq.get_unchecked(p), off, &mut a, &mut lo);
                    self.fill_one(g, *seq.get_unchecked(p + 1), off + 1, &mut a, &mut lo);
                    self.fill_one(g, *seq.get_unchecked(p + 2), off + 2, &mut a, &mut lo);
                    self.fill_one(g, *seq.get_unchecked(p + 3), off + 3, &mut a, &mut lo);
                }
                p += 4;
                off += 4;
            }
            while p < seq.len() {
                self.fill_one(g, unsafe { *seq.get_unchecked(p) }, off, &mut a, &mut lo);
                p += 1;
                off += 1;
            }
            self.gap[k] = lo.min(a) & 0u32.wrapping_sub(use_gap as u32);
            self.qe[off] = 0;
            off += 1;
        }
        self.off[g.machine_seq.len()] = off;
    }

    #[inline(always)]
    fn machine(&self, k: usize) -> (&[u32], &[u32]) {
        unsafe {
            let a = *self.off.get_unchecked(k);
            let b = *self.off.get_unchecked(k + 1);
            (self.he.get_unchecked(a + 1..b), self.qe.get_unchecked(a..b - 1))
        }
    }
    #[inline(always)]
    fn insertion(&self, k: usize) -> (&[u32], &[u32]) {
        unsafe {
            let a = *self.off.get_unchecked(k);
            let b = *self.off.get_unchecked(k + 1);
            (self.he.get_unchecked(a..b), self.qe.get_unchecked(a..b))
        }
    }
}

#[inline(always)]
fn best_machine_move_mg(
    g: &Graph, snap: &Snap, path: &[usize], best_real: u32,
    re_exp: &[usize], it: usize, tabu_hi: &[usize], sweep_cap: usize,
) -> Option<(usize, usize, usize, u32)> {
    let (mut bv, mut bk, mut bp, mut bl) = (0usize, 0usize, 0usize, u32::MAX);
    let mut seen = 0usize;
    for &v in path {
        let j = g.ojob(v);
        let oi = g.oidx(v);
        let elig = g.pre.eligible(v);
        if elig.len() < 2 { continue; }
        seen += 1;
        if seen > sweep_cap { break; }
        let m_cur = unsafe { *g.op_machine.get_unchecked(v) };
        let rpj = g.he(v.saturating_sub(1)) & 0u32.wrapping_sub((oi > 0) as u32);
        let qsj = g.qe((v + 1).min(g.pre.n_ops - 1)) & 0u32.wrapping_sub((oi + 1 < g.jnops(j)) as u32);
        let is_tabu = unsafe { (*tabu_hi.get_unchecked(v) > it) & (*re_exp.get_unchecked(v) > it) };
        for &(k, pk) in elig {
            if k == m_cur { continue; }
            if (rpj + pk + qsj >= bl) | (pk + unsafe { *snap.gap.get_unchecked(k) } >= bl) { continue; }
            let (he_s, qe_s) = snap.machine(k);
            let left = he_s.partition_point(|&h| h <= rpj);
            let right = qe_s.partition_point(|&q| q > qsj);
            if left > right { continue; }
            let (pe_s, qc_s) = snap.insertion(k);
            for pos in left..right + 1 {
                let hv = unsafe { *pe_s.get_unchecked(pos) }.max(rpj);
                let tv = unsafe { *qc_s.get_unchecked(pos) }.max(qsj);
                let l = hv + pk + tv;
                let take = (!is_tabu | (l < best_real)) & (l < bl);
                bv = choose_usize(take, v, bv);
                bk = choose_usize(take, k, bk);
                bp = choose_usize(take, pos, bp);
                bl = choose_u32(take, l, bl);
            }
        }
    }
    if bl == u32::MAX { None } else { Some((bv, bk, bp, bl)) }
}

#[inline(always)]
fn best_machine_swap_mg(
    g: &Graph, snap: &Snap, path: &[usize], best_real: u32,
    re_exp: &[usize], it: usize, tabu_hi: &[usize], sweep_cap: usize,
) -> Option<(usize, usize, u32)> {
    let (mut bv, mut bu, mut bl) = (0usize, 0usize, u32::MAX);
    let mut seen = 0usize;
    for &v in path {
        let jv = g.ojob(v);
        let oiv = g.oidx(v);
        let elig_v = g.pre.eligible(v);
        if elig_v.len() < 2 { continue; }
        seen += 1;
        if seen > sweep_cap { break; }
        let mv = unsafe { *g.op_machine.get_unchecked(v) };
        let pv = unsafe { *g.mpos.get_unchecked(v) };
        let rpv = g.he(v.saturating_sub(1)) & 0u32.wrapping_sub((oiv > 0) as u32);
        let qsv = g.qe((v + 1).min(g.pre.n_ops - 1)) & 0u32.wrapping_sub((oiv + 1 < g.jnops(jv)) as u32);
        let v_tabu = unsafe { (*tabu_hi.get_unchecked(v) > it) & (*re_exp.get_unchecked(v) > it) };
        let (he_mv, qe_mv) = snap.insertion(mv);
        let hu_base = unsafe { *he_mv.get_unchecked(pv) };
        let tu_base = unsafe { *qe_mv.get_unchecked(pv + 1) };
        for &(k, pvk) in elig_v {
            if k == mv { continue; }
            if rpv + pvk + qsv >= bl { continue; }
            let seq = unsafe { g.machine_seq.get_unchecked(k) };
            let len = seq.len();
            if len == 0 { continue; }
            let (he_s, qe_s) = snap.machine(k);
            let left = he_s.partition_point(|&h| h <= rpv);
            let right = qe_s.partition_point(|&q| q > qsv);
            if left > right { continue; }
            let hi = if right < len { right } else { len - 1 };
            let (pe_s, nq_s) = snap.insertion(k);
            // SAFETY: left <= pos <= hi < len; node and machine indices are valid.
            for pos in left..hi + 1 {
                let u = unsafe { *seq.get_unchecked(pos) };
                let hv = unsafe { *pe_s.get_unchecked(pos) }.max(rpv);
                let tv = unsafe { *nq_s.get_unchecked(pos + 1) }.max(qsv);
                let l_v = hv + pvk + tv;
                if l_v >= bl { continue; }
                let pumv = g.pre.dur_on(u, mv);
                if pumv == u32::MAX { continue; }
                let ju = unsafe { *g.pre.op_job.get_unchecked(u) };
                let oiu = unsafe { *g.pre.op_idx.get_unchecked(u) };
                let rpu = g.he(u.saturating_sub(1)) & 0u32.wrapping_sub((oiu > 0) as u32);
                let qsu = g.qe((u + 1).min(g.pre.n_ops - 1)) & 0u32.wrapping_sub((oiu + 1 < g.jnops(ju)) as u32);
                let l_u = hu_base.max(rpu) + pumv + tu_base.max(qsu);
                let l = l_v.max(l_u);
                if l >= bl { continue; }
                let u_tabu = unsafe { (*tabu_hi.get_unchecked(u) > it) & (*re_exp.get_unchecked(u) > it) };
                let take = !(v_tabu | u_tabu) | (l < best_real);
                bv = choose_usize(take, v, bv);
                bu = choose_usize(take, u, bu);
                bl = choose_u32(take, l, bl);
            }
        }
    }
    if bl == u32::MAX { None } else { Some((bv, bu, bl)) }
}

#[inline(always)]
fn n5_emit(m: usize, start: usize, run: usize, emit: bool, dst: *mut (usize, usize), count: &mut usize) {
    unsafe {
        dst.add(*count).write((m, start));
        *count += (emit & (run >= 2)) as usize;
        dst.add(*count).write((m, start.wrapping_add(run).wrapping_sub(2)));
        *count += (emit & (run >= 3)) as usize;
    }
}

#[inline(always)]
fn n5_node(g: &Graph, makespan: u32, m: usize, pos: usize, node: usize,
    run: &mut usize, start: &mut usize, prev_end: &mut u32,
    dst: *mut (usize, usize), count: &mut usize,
) {
    let h = g.hd(node);
    let c = h + g.qe(node) == makespan;
    let link = c & (*run > 0) & (h == *prev_end);
    n5_emit(m, *start, *run, !link, dst, count);
    *start = choose_usize(link, *start, pos);
    *run = choose_usize(link, *run + 1, c as usize);
    *prev_end = g.he(node);
}

#[inline(always)]
fn n5_moves_full(g: &Graph, makespan: u32, moves: &mut Vec<(usize, usize)>) {
    moves.clear();
    moves.reserve(g.pre.n_ops + 2);
    let dst = moves.as_mut_ptr();
    let mut count = 0usize;
    for m in 0..g.pre.num_machines {
        let seq = &g.machine_seq[m];
        let mut run = 0usize;
        let mut run_start = 0usize;
        let mut prev_end = 0u32;
        let mut pos = 0usize;
        let end = seq.len() & !1usize;
        while pos < end {
            unsafe {
                n5_node(g, makespan, m, pos, *seq.get_unchecked(pos),
                    &mut run, &mut run_start, &mut prev_end, dst, &mut count);
                n5_node(g, makespan, m, pos + 1, *seq.get_unchecked(pos + 1),
                    &mut run, &mut run_start, &mut prev_end, dst, &mut count);
            }
            pos += 2;
        }
        if pos < seq.len() {
            n5_node(g, makespan, m, pos, unsafe { *seq.get_unchecked(pos) },
                &mut run, &mut run_start, &mut prev_end, dst, &mut count);
        }
        n5_emit(m, run_start, run, true, dst, &mut count);
    }
    unsafe { moves.set_len(count); }
}
}
mod flow_shop_engine {
use anyhow::{anyhow, Result};
use rand::{rngs::SmallRng, seq::SliceRandom, Rng, SeedableRng};
use std::cmp::Reverse;
use std::collections::hash_map::DefaultHasher;
use std::collections::{BinaryHeap, HashMap};
use std::hash::BuildHasherDefault;
use tig_challenges::job_scheduling::*;

const NONE: usize = usize::MAX;

#[derive(Clone, Copy)]
struct Op {
    machine: usize,
    pt: u32,
}

const CAL_SLOTS: usize = 1024;
const CAL_WORDS: usize = CAL_SLOTS / 64;
const NONE16: u16 = u16::MAX;
const DUMMY_MACHINE: usize = 63;

struct FlowFast {
    r: usize,
    route: Vec<usize>,
    pt: Vec<u32>,
    tail_next: Vec<u32>,
    mload: Vec<u32>,
}

struct Pre {
    num_jobs: usize,
    num_machines: usize,
    job_products: Vec<usize>,
    job_ops_len: Vec<usize>,
    product_ops: Vec<Vec<Op>>,
    product_suf_min: Vec<Vec<u32>>,
    product_suf_bn: Vec<Vec<f64>>,
    machine_load0: Vec<f64>,
    avg_machine_load: f64,
    avg_op_min: f64,
    horizon: f64,
    time_scale: f64,
    max_ops: usize,
    max_job_work: f64,
    max_job_bn: f64,
    bn_focus: f64,
    regret_n: f64,
    job_flow_pref: Vec<f64>,
    total_ops: usize,
    route: Option<Vec<usize>>,
    pt_by_job: Option<Vec<Vec<u32>>>,
    flow_mload: Vec<u32>,
    flow_fast: Option<FlowFast>,
}

fn flow_makespan(seq: &[usize], pt: &[Vec<u32>], comp: &mut [u32]) -> u32 {
    comp.fill(0);
    for &j in seq {
        let row = &pt[j];
        if row.is_empty() {
            continue;
        }
        comp[0] = comp[0].saturating_add(row[0]);
        for k in 1..row.len() {
            comp[k] = comp[k].max(comp[k - 1]).saturating_add(row[k]);
        }
    }
    *comp.last().unwrap_or(&0)
}

fn build_pre(challenge: &Challenge) -> Result<Pre> {
    let num_jobs = challenge.num_jobs;
    let num_machines = challenge.num_machines;

    let mut job_products = Vec::with_capacity(num_jobs);
    for (p, &cnt) in challenge.jobs_per_product.iter().enumerate() {
        for _ in 0..cnt {
            job_products.push(p);
        }
    }
    if job_products.len() != num_jobs {
        return Err(anyhow!("jobs_per_product sum mismatch"));
    }

    let num_products = challenge.product_processing_times.len();
    let mut product_ops: Vec<Vec<Op>> = Vec::with_capacity(num_products);
    let mut machine_load0 = vec![0.0f64; num_machines];
    let mut total_ops: usize = 0;
    let mut total_min_work: f64 = 0.0;
    let mut max_ops: usize = 1;
    let mut max_job_work: f64 = 1.0;

    for (p, ops) in challenge.product_processing_times.iter().enumerate() {
        max_ops = max_ops.max(ops.len());
        let mut ops_info: Vec<Op> = Vec::with_capacity(ops.len());
        let mut sum_pt: u64 = 0;
        for op in ops {
            if op.len() != 1 {
                return Err(anyhow!("one eligible machine per operation expected"));
            }
            let (&machine, &pt) = op.iter().next().unwrap();
            if machine >= num_machines {
                return Err(anyhow!("machine id out of range"));
            }
            sum_pt += pt as u64;
            ops_info.push(Op { machine, pt });
        }
        max_job_work = max_job_work.max(sum_pt as f64);
        let cnt_u = challenge.jobs_per_product[p];
        let cnt_f = cnt_u as f64;
        total_ops += ops_info.len() * cnt_u;
        total_min_work += (sum_pt as f64) * cnt_f;
        for op in &ops_info {
            machine_load0[op.machine] += (op.pt as f64) * cnt_f;
        }
        product_ops.push(ops_info);
    }

    let job_ops_len: Vec<usize> = job_products.iter().map(|&p| product_ops[p].len()).collect();
    let avg_machine_load = (total_min_work / (num_machines as f64).max(1.0)).max(1.0);
    let horizon = avg_machine_load;
    let avg_op_min = (total_min_work / (total_ops as f64).max(1.0)).max(1.0);
    let regret_n = ((avg_op_min * 2.6) / avg_op_min).clamp(0.0, 6.0);

    let load_cv = {
        let mut var = 0.0f64;
        for &x in &machine_load0 {
            let d = (x / avg_machine_load) - 1.0;
            var += d * d;
        }
        (var / (num_machines as f64)).sqrt().clamp(0.0, 2.5)
    };

    let mut machine_weight = vec![1.0f64; num_machines];
    {
        let exp = (1.10 + 0.35 * load_cv).clamp(1.05, 1.70);
        for m in 0..num_machines {
            let r = (machine_load0[m] / avg_machine_load).max(0.05);
            machine_weight[m] = r.powf(exp).clamp(0.55, 3.75);
        }
    }

    let bn_focus = (2.6 * (1.0 + 0.55 * load_cv) * 0.85).clamp(0.6, 3.4);

    let mut product_suf_min: Vec<Vec<u32>> = Vec::with_capacity(product_ops.len());
    let mut product_suf_bn: Vec<Vec<f64>> = Vec::with_capacity(product_ops.len());
    let mut max_job_bn: f64 = 1e-9;
    for ops in product_ops.iter() {
        let n = ops.len();
        let mut suf_m = vec![0u32; n + 1];
        let mut suf_bn = vec![0.0f64; n + 1];
        for i in (0..n).rev() {
            let op = ops[i];
            suf_m[i] = suf_m[i + 1].saturating_add(op.pt);
            suf_bn[i] = suf_bn[i + 1] + (op.pt as f64) * machine_weight[op.machine];
        }
        max_job_bn = max_job_bn.max(suf_bn[0]);
        product_suf_min.push(suf_m);
        product_suf_bn.push(suf_bn);
    }

    let time_scale = (horizon * (2.65 + 0.15 * load_cv)).max(1.0);

    let mut route: Option<Vec<usize>> = None;
    let mut pt_by_job: Option<Vec<Vec<u32>>> = None;
    if let Some(first) = product_ops.first() {
        let common_len = first.len();
        let same_route = common_len > 0
            && product_ops.iter().all(|ops| {
                ops.len() == common_len && ops.iter().zip(first.iter()).all(|(a, b)| a.machine == b.machine)
            });
        if same_route {
            route = Some(first.iter().map(|op| op.machine).collect());
            pt_by_job = Some(
                job_products
                    .iter()
                    .map(|&p| product_ops[p].iter().map(|op| op.pt).collect())
                    .collect(),
            );
        }
    }

    let mut job_flow_pref = vec![0.0f64; num_jobs];
    if let Some(pt) = pt_by_job.as_ref() {
        let m = max_ops.max(1);
        let mut jobs: Vec<usize> = (0..num_jobs).collect();
        jobs.sort_unstable_by(|&a, &b| {
            let sa: u32 = pt[a].iter().copied().sum();
            let sb: u32 = pt[b].iter().copied().sum();
            sb.cmp(&sa).then_with(|| a.cmp(&b))
        });
        let mut perm: Vec<usize> = Vec::with_capacity(num_jobs);
        let mut comp = vec![0u32; m];
        let mut tmp: Vec<usize> = Vec::with_capacity(num_jobs);
        for &j in &jobs {
            if perm.is_empty() {
                perm.push(j);
                continue;
            }
            let mut best_mk = u32::MAX;
            let mut best_pos = 0usize;
            for pos in 0..=perm.len() {
                tmp.clear();
                tmp.extend_from_slice(&perm[..pos]);
                tmp.push(j);
                tmp.extend_from_slice(&perm[pos..]);
                let mk = flow_makespan(&tmp, pt, &mut comp);
                if mk < best_mk {
                    best_mk = mk;
                    best_pos = pos;
                }
            }
            perm.insert(best_pos, j);
        }
        let n1 = num_jobs.saturating_sub(1) as f64;
        for (pos, &j) in perm.iter().enumerate() {
            job_flow_pref[j] = if n1 > 0.0 { 1.0 - (pos as f64) / n1 } else { 1.0 };
        }
    }

    let mut flow_mload: Vec<u32> = vec![0u32; num_machines];
    let mut flow_fast: Option<FlowFast> = None;
    if let (Some(route), Some(pt)) = (route.as_ref(), pt_by_job.as_ref()) {
        let r = route.len();
        for row in pt.iter() {
            for k in 0..r {
                flow_mload[route[k]] = flow_mload[route[k]].saturating_add(row[k]);
            }
        }
        let ok = (1..=63).contains(&r)
            && num_jobs <= 64
            && num_machines <= DUMMY_MACHINE
            && pt
                .iter()
                .all(|row| row.iter().all(|&v| v >= 1 && (v as usize) < CAL_SLOTS));
        if ok {
            let mut flat_pt: Vec<u32> = vec![0u32; 64 * 64];
            let mut flat_tail: Vec<u32> = vec![0u32; 64 * 64];
            for j in 0..num_jobs {
                let mut tail = 0u32;
                for k in (0..r).rev() {
                    flat_pt[(j << 6) | k] = pt[j][k];
                    flat_tail[(j << 6) | k] = tail;
                    tail = tail.saturating_add(pt[j][k]);
                }
            }
            let mut route64 = vec![DUMMY_MACHINE; 64];
            route64[..r].copy_from_slice(route);
            let mut mload = vec![0u32; 64];
            mload[..num_machines].copy_from_slice(&flow_mload);
            flow_fast = Some(FlowFast {
                r,
                route: route64,
                pt: flat_pt,
                tail_next: flat_tail,
                mload,
            });
        }
    }

    Ok(Pre {
        num_jobs,
        num_machines,
        job_products,
        job_ops_len,
        product_ops,
        product_suf_min,
        product_suf_bn,
        machine_load0,
        avg_machine_load,
        avg_op_min,
        horizon,
        time_scale,
        max_ops: max_ops.max(1),
        max_job_work: max_job_work.max(1.0),
        max_job_bn: max_job_bn.max(1e-9),
        bn_focus,
        regret_n,
        job_flow_pref,
        total_ops,
        route,
        pt_by_job,
        flow_mload,
        flow_fast,
    })
}

fn greedy_baseline(pre: &Pre) -> Result<(Solution, u32)> {
    let num_jobs = pre.num_jobs;
    let num_machines = pre.num_machines;
    let mut job_next_op = vec![0usize; num_jobs];
    let mut job_ready = vec![0u32; num_jobs];
    let mut machine_avail = vec![0u32; num_machines];
    let mut job_schedule: Vec<Vec<(usize, u32)>> = pre
        .job_ops_len
        .iter()
        .map(|&len| Vec::with_capacity(len))
        .collect();
    let mut work_left: Vec<u64> = pre
        .job_products
        .iter()
        .map(|&p| pre.product_ops[p].iter().map(|op| op.pt as u64).sum())
        .collect();
    let mut remaining: usize = pre.job_ops_len.iter().sum();
    let mut time = 0u32;
    let mut best_by_m: Vec<usize> = vec![NONE; num_machines];
    let mut best_work_by_m: Vec<u64> = vec![0; num_machines];
    while remaining > 0 {
        best_by_m.fill(NONE);
        for j in 0..num_jobs {
            let k = job_next_op[j];
            if k >= pre.job_ops_len[j] || job_ready[j] > time {
                continue;
            }
            let m = pre.product_ops[pre.job_products[j]][k].machine;
            if machine_avail[m] > time {
                continue;
            }
            if best_by_m[m] == NONE || work_left[j] > best_work_by_m[m] {
                best_work_by_m[m] = work_left[j];
                best_by_m[m] = j;
            }
        }
        let mut did_work = false;
        for m in 0..num_machines {
            let j = best_by_m[m];
            if machine_avail[m] > time || j == NONE {
                continue;
            }
            let op = pre.product_ops[pre.job_products[j]][job_next_op[j]];
            let end = time + op.pt;
            job_schedule[j].push((m, time));
            job_next_op[j] += 1;
            job_ready[j] = end;
            machine_avail[m] = end;
            work_left[j] = work_left[j].saturating_sub(op.pt as u64);
            remaining -= 1;
            did_work = true;
        }
        if remaining == 0 {
            break;
        }
        if !did_work {
            let mut next = u32::MAX;
            for &t in &machine_avail {
                if t > time && t < next {
                    next = t;
                }
            }
            for j in 0..num_jobs {
                if job_next_op[j] < pre.job_ops_len[j] && job_ready[j] > time && job_ready[j] < next {
                    next = job_ready[j];
                }
            }
            if next == u32::MAX {
                return Err(anyhow!("greedy stalled"));
            }
            time = next;
        }
    }
    let mk = job_ready.iter().copied().max().unwrap_or(0);
    Ok((Solution { job_schedule }, mk))
}

#[derive(Clone)]
struct DisjSchedule {
    n: usize,
    num_jobs: usize,
    num_machines: usize,
    job_offsets: Vec<usize>,
    job_succ: Vec<usize>,
    indeg_job: Vec<u16>,
    node_machine: Vec<usize>,
    node_pt: Vec<u32>,
    node_job: Vec<usize>,
    node_op: Vec<usize>,
    machine_seq: Vec<Vec<usize>>,
}

struct EvalBuf {
    indeg: Vec<u16>,
    start: Vec<u32>,
    best_pred: Vec<usize>,
    machine_succ: Vec<usize>,
    tstack: Vec<usize>,
    roots: Vec<usize>,
}

impl EvalBuf {
    fn new(n: usize) -> Self {
        Self {
            indeg: vec![0u16; n + 1],
            start: vec![0u32; n + 1],
            best_pred: vec![NONE; n + 1],
            machine_succ: vec![NONE; n + 1],
            tstack: vec![0usize; n + 1],
            roots: Vec::with_capacity(n.min(256)),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MoveKind {
    Insert,
    AdjacentSwap,
    Swap,
}

#[derive(Clone, Copy)]
struct MoveCand {
    kind: MoveKind,
    machine: usize,
    from: usize,
    to: usize,
    score: u32,
}

fn build_disj_from_solution(pre: &Pre, sol: &Solution) -> Result<DisjSchedule> {
    let num_jobs = pre.num_jobs;
    let num_machines = pre.num_machines;
    let mut job_offsets = vec![0usize; num_jobs + 1];
    for j in 0..num_jobs {
        job_offsets[j + 1] = job_offsets[j] + pre.job_ops_len[j];
    }
    let n = job_offsets[num_jobs];
    if n == 0 {
        return Err(anyhow!("No operations"));
    }
    let mut node_machine = vec![0usize; n];
    let mut node_pt = vec![0u32; n + 1];
    let mut node_job = vec![0usize; n];
    let mut node_op = vec![0usize; n];
    let mut per_machine: Vec<Vec<(u32, usize)>> = vec![Vec::new(); num_machines];
    for job in 0..num_jobs {
        let expected = pre.job_ops_len[job];
        if sol.job_schedule[job].len() != expected {
            return Err(anyhow!("Invalid solution"));
        }
        let product = pre.job_products[job];
        for op_idx in 0..expected {
            let id = job_offsets[job] + op_idx;
            let (m, st) = sol.job_schedule[job][op_idx];
            let op = pre.product_ops[product][op_idx];
            if op.machine != m {
                return Err(anyhow!("pt missing"));
            }
            node_machine[id] = m;
            node_pt[id] = op.pt;
            node_job[id] = job;
            node_op[id] = op_idx;
            per_machine[m].push((st, id));
        }
    }
    let mut machine_seq: Vec<Vec<usize>> = Vec::with_capacity(num_machines);
    for m in 0..num_machines {
        per_machine[m].sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        machine_seq.push(per_machine[m].iter().map(|&(_, id)| id).collect());
    }
    let mut job_succ = vec![NONE; n + 1];
    let mut indeg_job = vec![0u16; n];
    for job in 0..num_jobs {
        let base = job_offsets[job];
        for k in 0..pre.job_ops_len[job] {
            let id = base + k;
            if k + 1 < pre.job_ops_len[job] {
                job_succ[id] = id + 1;
                indeg_job[id + 1] = indeg_job[id + 1].saturating_add(1);
            }
        }
    }
    Ok(DisjSchedule {
        n,
        num_jobs,
        num_machines,
        job_offsets,
        job_succ,
        indeg_job,
        node_machine,
        node_pt,
        node_job,
        node_op,
        machine_seq,
    })
}

fn rebuild_eval_machine_state_into(
    ds: &DisjSchedule,
    machine_succ: &mut [usize],
    indeg: &mut [u16],
    indeg_job: &[u16],
) {
    indeg[..indeg_job.len()].clone_from_slice(indeg_job);
    machine_succ.fill(NONE);
    for seq in &ds.machine_seq {
        if seq.len() <= 1 {
            continue;
        }
        for i in 0..(seq.len() - 1) {
            let u = seq[i];
            let v = seq[i + 1];
            machine_succ[u] = v;
            indeg[v] = indeg[v].saturating_add(1);
        }
    }
}

#[cfg(debug_assertions)]
fn machine_state_consistent(ds: &DisjSchedule, buf: &EvalBuf, indeg_base: &[u16]) -> bool {
    let mut succ = vec![NONE; ds.n];
    let mut deg = ds.indeg_job.clone();
    for m in 0..ds.num_machines {
        let s = &ds.machine_seq[m];
        for i in 0..s.len().saturating_sub(1) {
            succ[s[i]] = s[i + 1];
            deg[s[i + 1]] = deg[s[i + 1]].saturating_add(1);
        }
    }
    succ.as_slice() == &buf.machine_succ[..ds.n] && deg.as_slice() == &indeg_base[..ds.n]
}

#[cfg(not(debug_assertions))]
#[inline(always)]
fn machine_state_consistent(_ds: &DisjSchedule, _buf: &EvalBuf, _indeg_base: &[u16]) -> bool {
    true
}

#[inline]
fn patch_eval_machine_state_window(
    ds: &DisjSchedule,
    buf: &mut EvalBuf,
    indeg_base: &mut [u16],
    machine: usize,
    lo: usize,
    hi: usize,
    old_head: usize,
) {
    if machine >= ds.num_machines {
        return;
    }
    let seq = &ds.machine_seq[machine];
    let len = seq.len();
    if len == 0 {
        return;
    }
    let a = lo.saturating_sub(1);
    let b = hi.min(len - 1);
    for i in a..=b {
        buf.machine_succ[seq[i]] = if i + 1 < len { seq[i + 1] } else { NONE };
    }
    let nh = seq[0];
    if nh != old_head {
        indeg_base[old_head] = indeg_base[old_head].saturating_add(1);
        indeg_base[nh] = indeg_base[nh].saturating_sub(1);
    }
    debug_assert!(
        machine_state_consistent(ds, buf, indeg_base),
        "machine_succ / indeg out of sync with machine_seq after a move"
    );
}

#[inline]
fn eval_disj_prepared(ds: &DisjSchedule, buf: &mut EvalBuf) -> Option<(u32, usize)> {
    let n = ds.n;
    if n == 0 || n >= (1usize << 40) {
        return if n == 0 { Some((0, 0)) } else { None };
    }
    let EvalBuf {
        indeg,
        start,
        best_pred,
        machine_succ,
        tstack,
        roots,
    } = buf;
    let indeg = &mut indeg[..n + 1];
    let start = &mut start[..n + 1];
    let best_pred = &mut best_pred[..n + 1];
    let tstack = &mut tstack[..n + 1];
    let machine_succ = &machine_succ[..n + 1];
    let node_pt = &ds.node_pt[..n + 1];
    let job_succ = &ds.job_succ[..n + 1];
    start.fill(0);
    best_pred.fill(NONE);
    indeg[n] = u16::MAX;
    roots.clear();
    for m in 0..ds.num_machines {
        if let Some(&h) = ds.machine_seq[m].first() {
            if h < n && indeg[h] == 0 {
                roots.push(h);
            }
        }
    }
    roots.sort_unstable();
    let mut sl = roots.len().min(n);
    tstack[..sl].copy_from_slice(&roots[..sl]);
    let mut processed = 0usize;
    let mut mk = 0u32;
    let mut mk_node = 0usize;
    while sl > 0 {
        sl -= 1;
        let u = tstack[sl.min(n)].min(n);
        processed += 1;
        let end_u = start[u].saturating_add(node_pt[u]);
        let up = end_u > mk;
        mk = if up { end_u } else { mk };
        mk_node = if up { u } else { mk_node };
        let js = job_succ[u].min(n);
        let ms = machine_succ[u].min(n);
        let sj = start[js];
        let lj = sj < end_u;
        start[js] = if lj { end_u } else { sj };
        best_pred[js] = if lj { u } else { best_pred[js] };
        let dj = indeg[js].saturating_sub(1);
        indeg[js] = dj;
        tstack[sl.min(n)] = js;
        sl += (dj == 0) as usize;
        let sm = start[ms];
        let lm = sm < end_u;
        start[ms] = if lm { end_u } else { sm };
        best_pred[ms] = if lm { u } else { best_pred[ms] };
        let dm = indeg[ms].saturating_sub(1);
        indeg[ms] = dm;
        tstack[sl.min(n)] = ms;
        sl += (dm == 0) as usize;
    }
    if processed != n {
        return None;
    }
    Some((mk, mk_node))
}

#[inline]
fn eval_disj_stateful(ds: &DisjSchedule, buf: &mut EvalBuf, indeg_base: &[u16]) -> Option<(u32, usize)> {
    buf.indeg[..indeg_base.len()].clone_from_slice(indeg_base);
    eval_disj_prepared(ds, buf)
}

#[inline]
fn eval_disj_trial(ds: &DisjSchedule, buf: &mut EvalBuf, indeg_base: &[u16], bound: u32) -> Option<u32> {
    let n = ds.n;
    if n == 0 || n >= (1usize << 40) || indeg_base.len() < n {
        return if n == 0 { Some(0) } else { None };
    }
    let EvalBuf {
        indeg,
        start,
        machine_succ,
        tstack,
        roots,
        ..
    } = buf;
    let indeg = &mut indeg[..n + 1];
    let start = &mut start[..n + 1];
    let tstack = &mut tstack[..n + 1];
    let machine_succ = &machine_succ[..n + 1];
    let node_pt = &ds.node_pt[..n + 1];
    let job_succ = &ds.job_succ[..n + 1];
    indeg[..n].copy_from_slice(&indeg_base[..n]);
    indeg[n] = u16::MAX;
    start.fill(0);
    roots.clear();
    for m in 0..ds.num_machines {
        if let Some(&h) = ds.machine_seq[m].first() {
            if h < n && indeg[h] == 0 {
                roots.push(h);
            }
        }
    }
    roots.sort_unstable();
    let mut tail = roots.len().min(n);
    tstack[..tail].copy_from_slice(&roots[..tail]);
    let lim = bound.max(1);
    let mut head = 0usize;
    let mut mk = 0u32;
    while head < tail && mk < lim {
        let u = tstack[head.min(n)].min(n);
        head += 1;
        let end_u = start[u].saturating_add(node_pt[u]);
        mk = mk.max(end_u);
        let js = job_succ[u].min(n);
        let ms = machine_succ[u].min(n);
        start[js] = start[js].max(end_u);
        let dj = indeg[js].saturating_sub(1);
        indeg[js] = dj;
        start[ms] = start[ms].max(end_u);
        let dm = indeg[ms].saturating_sub(1);
        indeg[ms] = dm;
        tstack[tail.min(n)] = js;
        tail += (dj == 0) as usize;
        tstack[tail.min(n)] = ms;
        tail += (dm == 0) as usize;
    }
    if mk >= lim || head != n {
        None
    } else {
        Some(mk)
    }
}

fn eval_disj(ds: &DisjSchedule, buf: &mut EvalBuf) -> Option<(u32, usize)> {
    rebuild_eval_machine_state_into(ds, &mut buf.machine_succ, &mut buf.indeg, &ds.indeg_job);
    eval_disj_prepared(ds, buf)
}

fn disj_to_solution(pre: &Pre, ds: &DisjSchedule, start: &[u32]) -> Solution {
    let mut job_schedule: Vec<Vec<(usize, u32)>> = Vec::with_capacity(ds.num_jobs);
    for j in 0..ds.num_jobs {
        let base = ds.job_offsets[j];
        job_schedule.push(
            (0..pre.job_ops_len[j])
                .map(|k| (ds.node_machine[base + k], start[base + k]))
                .collect(),
        );
    }
    Solution { job_schedule }
}

fn mark_critical(buf: &EvalBuf, mk_node: usize, crit: &mut [bool]) {
    crit.fill(false);
    let mut u = mk_node;
    while u != NONE {
        crit[u] = true;
        u = buf.best_pred[u];
    }
}

#[inline]
fn arc_key(machine: usize, left: usize, right: usize) -> u64 {
    ((machine as u64 + 1) << 42) ^ ((left as u64 + 1) << 21) ^ (right as u64 + 1)
}

#[inline]
fn collect_machine_arcs(seq: &[usize], machine: usize, out: &mut Vec<u64>) {
    out.clear();
    if seq.len() <= 1 {
        return;
    }
    for i in 0..(seq.len() - 1) {
        out.push(arc_key(machine, seq[i], seq[i + 1]));
    }
}

fn move_hits_recent_arc(
    ds: &DisjSchedule,
    cand: &MoveCand,
    tabu_keys: &[u64],
    tabu_until: &[usize],
    step: usize,
) -> bool {
    let m = cand.machine;
    if m >= ds.num_machines {
        return false;
    }
    let seq = &ds.machine_seq[m];
    let len = seq.len();
    if len <= 1 {
        return false;
    }
    let hits = |left: usize, right: usize| -> bool {
        let key = arc_key(m, left, right);
        for i in 0..tabu_keys.len() {
            if tabu_keys[i] == key && tabu_until[i] > step {
                return true;
            }
        }
        false
    };
    match cand.kind {
        MoveKind::Insert => {
            let from = cand.from;
            if from >= len {
                return false;
            }
            let t = cand.to.min(len - 1);
            if t == from {
                return false;
            }
            let x = seq[from];
            if t < from {
                (t > 0 && hits(seq[t - 1], seq[t]))
                    || (from > 0 && hits(seq[from - 1], x))
                    || (from + 1 < len && hits(x, seq[from + 1]))
            } else {
                (from > 0 && hits(seq[from - 1], x))
                    || (from + 1 < len && hits(x, seq[from + 1]))
                    || (t + 1 < len && hits(seq[t], seq[t + 1]))
            }
        }
        MoveKind::AdjacentSwap => {
            let from = cand.from;
            if from + 1 >= len {
                return false;
            }
            (from > 0 && hits(seq[from - 1], seq[from]))
                || hits(seq[from], seq[from + 1])
                || (from + 2 < len && hits(seq[from + 1], seq[from + 2]))
        }
        MoveKind::Swap => {
            let from = cand.from;
            let to = cand.to;
            if from >= len || to >= len || from + 1 >= to {
                return false;
            }
            (from > 0 && hits(seq[from - 1], seq[from]))
                || hits(seq[from], seq[from + 1])
                || hits(seq[to - 1], seq[to])
                || (to + 1 < len && hits(seq[to], seq[to + 1]))
        }
    }
}

fn protect_recent_created_arcs(
    before_seq: &[usize],
    after_seq: &[usize],
    machine: usize,
    tenure: usize,
    step: usize,
    tabu_keys: &mut [u64],
    tabu_until: &mut [usize],
    tabu_pos: &mut usize,
    old_arcs: &mut Vec<u64>,
    new_arcs: &mut Vec<u64>,
) {
    if tabu_keys.is_empty() {
        return;
    }
    collect_machine_arcs(before_seq, machine, old_arcs);
    collect_machine_arcs(after_seq, machine, new_arcs);
    for &key in new_arcs.iter() {
        if old_arcs.iter().any(|&k2| k2 == key) {
            continue;
        }
        let idx = *tabu_pos % tabu_keys.len();
        tabu_keys[idx] = key;
        tabu_until[idx] = step.saturating_add(tenure).saturating_add(1);
        *tabu_pos = idx + 1;
    }
}

#[inline]
fn apply_insert(seq: &mut [usize], from: usize, to_after_removal: usize) -> usize {
    let len = seq.len();
    if len == 0 || from >= len {
        return from.min(len.saturating_sub(1));
    }
    let t = to_after_removal.min(len - 1);
    if t < from {
        seq[t..=from].rotate_right(1);
    } else if t > from {
        seq[from..=t].rotate_left(1);
    }
    t
}

fn apply_move(
    ds: &mut DisjSchedule,
    buf: &mut EvalBuf,
    indeg_base: &mut [u16],
    c: &MoveCand,
) -> Option<(usize, usize, usize)> {
    let m = c.machine;
    if m >= ds.num_machines {
        return None;
    }
    let seq = &mut ds.machine_seq[m];
    let len = seq.len();
    let head0 = seq.first().copied().unwrap_or(NONE);
    let (lo, hi, back) = match c.kind {
        MoveKind::Insert => {
            if c.from >= len {
                return None;
            }
            let new_idx = apply_insert(seq, c.from, c.to);
            (new_idx.min(c.from), new_idx.max(c.from), new_idx)
        }
        MoveKind::AdjacentSwap => {
            if c.from + 1 >= len {
                return None;
            }
            seq.swap(c.from, c.from + 1);
            (c.from, c.from + 1, 0)
        }
        MoveKind::Swap => {
            if c.from >= len || c.to >= len || c.from + 1 >= c.to {
                return None;
            }
            seq.swap(c.from, c.to);
            (c.from, c.to, 0)
        }
    };
    patch_eval_machine_state_window(ds, buf, indeg_base, m, lo, hi, head0);
    Some((lo, hi, back))
}

fn undo_move(
    ds: &mut DisjSchedule,
    buf: &mut EvalBuf,
    indeg_base: &mut [u16],
    c: &MoveCand,
    applied: (usize, usize, usize),
) {
    let m = c.machine;
    let (lo, hi, back) = applied;
    let seq = &mut ds.machine_seq[m];
    let head1 = seq.first().copied().unwrap_or(NONE);
    match c.kind {
        MoveKind::Insert => {
            apply_insert(seq, back, c.from);
        }
        MoveKind::AdjacentSwap => seq.swap(c.from, c.from + 1),
        MoveKind::Swap => seq.swap(c.from, c.to),
    }
    patch_eval_machine_state_window(ds, buf, indeg_base, m, lo, hi, head1);
}

#[inline]
fn push_top_k_by<T, K: PartialOrd>(top: &mut Vec<T>, c: T, k: usize, key: impl Fn(&T) -> K) {
    if k == 0 {
        return;
    }
    let kc = key(&c);
    let mut pos = top.len();
    while pos > 0 && key(&top[pos - 1]) < kc {
        pos -= 1;
    }
    if pos >= k {
        return;
    }
    top.insert(pos, c);
    if top.len() > k {
        top.pop();
    }
}

fn descent_phase(
    ds: &mut DisjSchedule,
    buf: &mut EvalBuf,
    crit: &mut [bool],
    cur_eval: &mut (u32, usize),
    max_iters: usize,
    prescreen_k: usize,
) -> bool {
    let mut cur_mk = cur_eval.0;
    let mut best_seen = cur_mk;
    let mut improved = false;
    let mut aspiration: u32 = 0;

    let hlen = max_iters.max(1);
    let mut delta_hist: Vec<u32> = vec![0u32; hlen];
    let mut delta_sorted: Vec<u32> = Vec::with_capacity(hlen);
    let mut dhpos: usize = 0;
    let mut dhfill: usize = 0;

    let mut tenure = 2usize;
    let tabu_cap = 48usize;
    let mut tabu_keys: Vec<u64> = vec![0u64; tabu_cap];
    let mut tabu_until: Vec<usize> = vec![0usize; tabu_cap];
    let mut tabu_pos: usize = 0;
    let mut arc_old: Vec<u64> = Vec::new();
    let mut arc_new: Vec<u64> = Vec::new();
    let n = ds.n;
    let mut chain: Vec<usize> = Vec::with_capacity(n);
    let mut crit_tail = vec![0u32; n];
    let mut crit_rank = vec![NONE; n];
    let mut machine_pos = vec![NONE; n];
    let mut crit_blocks: Vec<(usize, usize, usize)> = Vec::new();
    let mut indeg_base = vec![0u16; n];
    let mut seen_moves: Vec<(MoveKind, usize, usize, usize)> = Vec::with_capacity(64);
    rebuild_eval_machine_state_into(ds, &mut buf.machine_succ, &mut indeg_base, &ds.indeg_job);

    let mut recent_makespans: Vec<u32> = vec![0u32; 50];
    let mut recent_fill: usize = 0;
    let mut recent_idx: usize = 0;
    let mut non_improving_count: usize = 0;

    for iter_ix in 0..max_iters {
        mark_critical(buf, cur_eval.1, crit);

        chain.clear();
        let mut z = cur_eval.1;
        while z != NONE {
            chain.push(z);
            z = buf.best_pred[z];
        }
        chain.reverse();

        crit_tail.fill(0);
        crit_rank.fill(NONE);
        let mut carry = 0u32;
        for idx in (0..chain.len()).rev() {
            let v = chain[idx];
            carry = ds.node_pt[v].saturating_add(carry);
            crit_tail[v] = carry;
            crit_rank[v] = idx;
        }

        machine_pos.fill(NONE);
        crit_blocks.clear();
        for m in 0..ds.num_machines {
            let seq = &ds.machine_seq[m];
            let len = seq.len();
            let mut i = 0usize;
            while i < len {
                let a = seq[i];
                machine_pos[a] = i;
                if !crit[a] {
                    i += 1;
                    continue;
                }
                let bstart = i;
                let mut bend = i;
                while bend + 1 < len {
                    let y = seq[bend + 1];
                    machine_pos[y] = bend + 1;
                    if !crit[y] {
                        break;
                    }
                    let x = seq[bend];
                    if buf.start[y] != buf.start[x].saturating_add(ds.node_pt[x]) {
                        break;
                    }
                    bend += 1;
                }
                if bend > bstart {
                    crit_blocks.push((m, bstart, bend));
                }
                i = bend + 1;
            }
        }

        let cycle_detected = recent_fill > 0 && recent_makespans[..recent_fill].iter().any(|&x| x == cur_mk);
        if cycle_detected {
            tenure = 12;
        }

        let op_surrogate = |u: usize| -> u64 {
            let st = buf.start[u];
            let ptu = ds.node_pt[u];
            let end_u = st.saturating_add(ptu);
            let js = ds.job_succ[u];
            let ms = buf.machine_succ[u];
            let job_prev = if ds.node_op[u] > 0 { u - 1 } else { NONE };
            let m = ds.node_machine[u];
            let pos = machine_pos[u];
            let mach_prev = if pos > 0 && pos != NONE {
                ds.machine_seq[m][pos - 1]
            } else {
                NONE
            };
            let mach_next = if pos != NONE && pos + 1 < ds.machine_seq[m].len() {
                ds.machine_seq[m][pos + 1]
            } else {
                NONE
            };
            let gap_before = |p: usize| -> u32 {
                if p == NONE {
                    0
                } else {
                    st.saturating_sub(buf.start[p].saturating_add(ds.node_pt[p]))
                }
            };
            let gap_after = |v: usize| -> u32 {
                if v == NONE {
                    0
                } else {
                    buf.start[v].saturating_sub(end_u)
                }
            };
            let tight_before = |p: usize| -> u64 {
                if p == NONE {
                    0
                } else {
                    ds.node_pt[p].saturating_sub(gap_before(p).min(ds.node_pt[p])) as u64
                }
            };
            let tight_after = |v: usize| -> u64 {
                if v == NONE {
                    0
                } else {
                    ds.node_pt[v].saturating_sub(gap_after(v).min(ds.node_pt[v])) as u64
                }
            };
            let down_job = if js != NONE {
                ds.node_pt[js].saturating_add(gap_after(js))
            } else {
                0
            };
            let down_mach = if ms != NONE {
                ds.node_pt[ms].saturating_add(gap_after(ms))
            } else {
                0
            };
            let head_tail = if crit_tail[u] > 0 {
                crit_tail[u]
            } else {
                ptu.saturating_add(down_job.max(down_mach))
            };
            let near_chain = (job_prev != NONE && crit[job_prev])
                || (js != NONE && crit[js])
                || (mach_prev != NONE && crit[mach_prev])
                || (mach_next != NONE && crit[mach_next]);
            (end_u as u64) * 7
                + (ptu as u64) * 9
                + (head_tail as u64) * 11
                + tight_before(job_prev) * 3
                + tight_before(mach_prev) * 5
                + tight_after(js) * 4
                + tight_after(ms) * 6
                + if crit[u] {
                    (ptu as u64) * 3 + (head_tail as u64) * 2
                } else {
                    0
                }
                + if near_chain { (ptu as u64) * 2 } else { 0 }
        };

        let pair_surrogate = |u: usize, v: usize| -> u32 {
            let mut s = op_surrogate(u).saturating_add(op_surrogate(v));
            if crit[u] && crit[v] {
                s = s.saturating_add((ds.node_pt[u] as u64 + ds.node_pt[v] as u64) * 6);
            }
            let ru = crit_rank[u];
            let rv = crit_rank[v];
            if ru != NONE && rv != NONE {
                let dist = ru.max(rv) - ru.min(rv);
                s = s.saturating_add((chain.len().saturating_sub(dist) as u64) * 3);
            }
            s.min(u32::MAX as u64) as u32
        };

        let mut cands: Vec<MoveCand> = Vec::with_capacity(prescreen_k.min(64));
        seen_moves.clear();
        for &(m, bstart, bend) in &crit_blocks {
            let seq = &ds.machine_seq[m];
            let max_shift = bend - bstart;
            for &sh in &[1usize, 2, max_shift] {
                if sh == 0 || sh > max_shift {
                    continue;
                }
                let to_after = bstart + sh;
                if bstart < seq.len() && to_after <= seq.len() {
                    let tgt_idx = to_after.min(seq.len() - 1);
                    let score = pair_surrogate(seq[bstart], seq[tgt_idx]);
                    push_top_k_by(
                        &mut cands,
                        MoveCand {
                            kind: MoveKind::Insert,
                            machine: m,
                            from: bstart,
                            to: to_after,
                            score,
                        },
                        prescreen_k,
                        |c| c.score,
                    );
                }
                let to_after2 = bend - sh;
                let tgt_idx2 = to_after2.min(seq.len().saturating_sub(1));
                let score = pair_surrogate(seq[bend], seq[tgt_idx2]);
                push_top_k_by(
                    &mut cands,
                    MoveCand {
                        kind: MoveKind::Insert,
                        machine: m,
                        from: bend,
                        to: to_after2,
                        score,
                    },
                    prescreen_k,
                    |c| c.score,
                );
            }
            if bstart > 0 {
                let score = pair_surrogate(seq[bstart - 1], seq[bstart]);
                push_top_k_by(
                    &mut cands,
                    MoveCand {
                        kind: MoveKind::AdjacentSwap,
                        machine: m,
                        from: bstart - 1,
                        to: 0,
                        score,
                    },
                    prescreen_k,
                    |c| c.score,
                );
            }
            if bend + 1 < seq.len() {
                let score = pair_surrogate(seq[bend], seq[bend + 1]);
                push_top_k_by(
                    &mut cands,
                    MoveCand {
                        kind: MoveKind::AdjacentSwap,
                        machine: m,
                        from: bend,
                        to: 0,
                        score,
                    },
                    prescreen_k,
                    |c| c.score,
                );
            }
            let mid = (bstart + bend) / 2;
            let mut push_swap = |i1: usize, i2: usize| {
                let (lo, hi) = if i1 < i2 { (i1, i2) } else { (i2, i1) };
                if lo + 1 >= hi {
                    return;
                }
                let score = pair_surrogate(seq[lo], seq[hi]);
                push_top_k_by(
                    &mut cands,
                    MoveCand {
                        kind: MoveKind::Swap,
                        machine: m,
                        from: lo,
                        to: hi,
                        score,
                    },
                    prescreen_k,
                    |c| c.score,
                );
            };
            push_swap(bstart, bend);
            push_swap(bstart, mid);
            push_swap(mid, bend);
        }

        if cands.is_empty() {
            break;
        }

        let mut best_cand: Option<MoveCand> = None;
        let mut best_mk = u32::MAX;
        for cand in &cands {
            let key = (cand.kind, cand.machine, cand.from, cand.to);
            if seen_moves.iter().any(|&k| k == key) {
                continue;
            }
            seen_moves.push(key);
            let cand_tabu = move_hits_recent_arc(ds, cand, &tabu_keys, &tabu_until, iter_ix);
            let Some(applied) = apply_move(ds, buf, &mut indeg_base, cand) else {
                continue;
            };
            if let Some(mk2) = eval_disj_trial(ds, buf, &indeg_base, best_mk) {
                if mk2 < best_mk && (!cand_tabu || mk2 < best_seen.saturating_add(aspiration)) {
                    best_mk = mk2;
                    best_cand = Some(*cand);
                }
            }
            undo_move(ds, buf, &mut indeg_base, cand, applied);
        }

        let Some(bc) = best_cand else { break };
        let prev_mk = cur_mk;

        let d = if best_mk > best_seen {
            best_mk - best_seen
        } else {
            best_seen - best_mk
        };
        if dhfill < hlen {
            delta_hist[dhpos] = d;
            let pos = delta_sorted.binary_search(&d).unwrap_or_else(|p| p);
            delta_sorted.insert(pos, d);
            dhfill += 1;
        } else {
            let old = delta_hist[dhpos];
            if let Ok(pos) = delta_sorted.binary_search(&old) {
                delta_sorted.remove(pos);
            }
            delta_hist[dhpos] = d;
            let pos = delta_sorted.binary_search(&d).unwrap_or_else(|p| p);
            delta_sorted.insert(pos, d);
        }
        dhpos += 1;
        if dhpos >= hlen {
            dhpos = 0;
        }
        let band = if dhfill == 0 { 0 } else { delta_sorted[dhfill >> 1] };
        let rrt_limit = best_seen.saturating_add(band);

        let mut accepted = false;
        let mut global_improved = false;
        let m = bc.machine;
        let before_seq = ds.machine_seq[m].clone();
        if let Some(applied) = apply_move(ds, buf, &mut indeg_base, &bc) {
            let mut keep = false;
            if let Some(next_eval) = eval_disj_stateful(ds, buf, &indeg_base) {
                let next_mk = next_eval.0;
                if next_mk < prev_mk || next_mk <= rrt_limit {
                    *cur_eval = next_eval;
                    cur_mk = next_mk;
                    if next_mk < prev_mk {
                        improved = true;
                    }
                    if next_mk < best_seen {
                        best_seen = next_mk;
                        global_improved = true;
                    }
                    protect_recent_created_arcs(
                        &before_seq,
                        &ds.machine_seq[m],
                        m,
                        tenure,
                        iter_ix,
                        &mut tabu_keys,
                        &mut tabu_until,
                        &mut tabu_pos,
                        &mut arc_old,
                        &mut arc_new,
                    );
                    accepted = true;
                    keep = true;
                }
            }
            if !keep {
                undo_move(ds, buf, &mut indeg_base, &bc, applied);
            }
        }

        if !accepted {
            aspiration = (aspiration + 1).min(5);
        } else {
            aspiration = 0;
            if global_improved {
                tenure = 2;
                non_improving_count = 0;
            } else {
                non_improving_count += 1;
                tenure = (2 + non_improving_count).min(12);
            }
            if recent_fill < recent_makespans.len() {
                recent_makespans[recent_fill] = cur_mk;
                recent_fill += 1;
            } else {
                recent_makespans[recent_idx] = cur_mk;
                recent_idx = (recent_idx + 1) % recent_makespans.len();
            }
        }
    }
    improved
}

fn critical_block_local_search(
    pre: &Pre,
    seed: &[u8; 32],
    base_sol: &Solution,
    perturb_cycles: usize,
) -> Result<Option<(Solution, u32)>> {
    const MAX_ITERS: usize = 28;
    const PRESCREEN_K: usize = 48;
    let mut ds = build_disj_from_solution(pre, base_sol)?;
    let mut buf = EvalBuf::new(ds.n);
    let mut crit = vec![false; ds.n];
    let mut cur_eval = match eval_disj(&ds, &mut buf) {
        Some(x) => x,
        None => return Ok(None),
    };
    let initial_mk = cur_eval.0;
    descent_phase(
        &mut ds,
        &mut buf,
        &mut crit,
        &mut cur_eval,
        MAX_ITERS,
        PRESCREEN_K,
    );
    let Some((mk_after, _)) = eval_disj(&ds, &mut buf) else {
        return Ok(None);
    };
    let mut global_best_mk = mk_after;
    let mut global_best_ds = ds.clone();
    let mut pseed: u64 = (seed[0] as u64).wrapping_mul(0x9E3779B97F4A7C15)
        ^ (initial_mk as u64).wrapping_shl(16)
        ^ (ds.n as u64);
    let mut blocks: Vec<(usize, usize, usize)> = Vec::new();
    for _ in 0..perturb_cycles {
        ds = global_best_ds.clone();
        let Some((_, mk_node)) = eval_disj(&ds, &mut buf) else {
            break;
        };
        mark_critical(&buf, mk_node, &mut crit);
        blocks.clear();
        for m in 0..ds.num_machines {
            let seq = &ds.machine_seq[m];
            if seq.len() <= 1 {
                continue;
            }
            let mut i = 0usize;
            while i < seq.len() {
                if !crit[seq[i]] {
                    i += 1;
                    continue;
                }
                let bstart = i;
                let mut bend = i;
                while bend + 1 < seq.len() {
                    let x = seq[bend];
                    let y = seq[bend + 1];
                    if !crit[y] || buf.start[y] != buf.start[x].saturating_add(ds.node_pt[x]) {
                        break;
                    }
                    bend += 1;
                }
                if bend > bstart {
                    blocks.push((m, bstart, bend));
                }
                i = bend + 1;
            }
        }
        if blocks.is_empty() {
            break;
        }
        for _ in 0..2 {
            pseed ^= pseed.wrapping_shl(13);
            pseed ^= pseed.wrapping_shr(7);
            pseed ^= pseed.wrapping_shl(17);
            let (m, bstart, bend) = blocks[(pseed as usize) % blocks.len()];
            let block_len = bend - bstart;
            if block_len == 0 {
                continue;
            }
            pseed ^= pseed.wrapping_shl(13);
            pseed ^= pseed.wrapping_shr(7);
            pseed ^= pseed.wrapping_shl(17);
            let swap_pos = bstart + ((pseed as usize) % block_len);
            if swap_pos + 1 < ds.machine_seq[m].len() {
                ds.machine_seq[m].swap(swap_pos, swap_pos + 1);
            }
        }
        match eval_disj(&ds, &mut buf) {
            Some(x) => cur_eval = x,
            None => continue,
        }
        descent_phase(
            &mut ds,
            &mut buf,
            &mut crit,
            &mut cur_eval,
            MAX_ITERS,
            PRESCREEN_K,
        );
        if let Some((mk_now, _)) = eval_disj(&ds, &mut buf) {
            if mk_now < global_best_mk {
                global_best_mk = mk_now;
                global_best_ds = ds.clone();
            }
        }
    }
    if global_best_mk >= initial_mk {
        return Ok(None);
    }
    ds = global_best_ds;
    let Some((mk_final, _)) = eval_disj(&ds, &mut buf) else {
        return Ok(None);
    };
    Ok(Some((disj_to_solution(pre, &ds, &buf.start), mk_final)))
}

fn reentrant_makespan(seq: &[usize], route: &[usize], pt: &[Vec<u32>], mready: &mut [u32]) -> u32 {
    mready.fill(0);
    let mut mk = 0u32;
    for &j in seq {
        let row = &pt[j];
        let mut prev = 0u32;
        for (op_idx, &m) in route.iter().enumerate() {
            let end = prev.max(mready[m]).saturating_add(row[op_idx]);
            mready[m] = end;
            prev = end;
        }
        mk = mk.max(prev);
    }
    mk
}

fn johnson_order_from_ab(a: &[u32], b: &[u32]) -> Vec<usize> {
    let n = a.len().min(b.len());
    let mut front: Vec<(u32, usize)> = Vec::with_capacity(n);
    let mut back: Vec<(u32, usize)> = Vec::with_capacity(n);
    for j in 0..n {
        if a[j] <= b[j] {
            front.push((a[j], j));
        } else {
            back.push((b[j], j));
        }
    }
    front.sort_unstable_by(|x, y| x.0.cmp(&y.0).then_with(|| x.1.cmp(&y.1)));
    back.sort_unstable_by(|x, y| y.0.cmp(&x.0).then_with(|| x.1.cmp(&y.1)));
    front.iter().chain(back.iter()).map(|&(_, j)| j).collect()
}

fn palmer_order(pt: &[Vec<u32>]) -> Vec<usize> {
    let n = pt.len();
    let m = pt.first().map(|r| r.len()).unwrap_or(0);
    if m == 0 {
        return (0..n).collect();
    }
    let mm = m as i64;
    let mut jobs: Vec<(i64, usize)> = Vec::with_capacity(n);
    for j in 0..n {
        let mut s: i64 = 0;
        for k in 0..m {
            s += (mm - 2 * (k as i64) - 1) * (pt[j][k] as i64);
        }
        jobs.push((s, j));
    }
    jobs.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    jobs.into_iter().map(|x| x.1).collect()
}

fn cds_orders(pt: &[Vec<u32>]) -> Vec<Vec<usize>> {
    let n = pt.len();
    if n == 0 {
        return vec![];
    }
    let m = pt[0].len();
    if m <= 1 {
        return vec![(0..n).collect()];
    }
    let mut totals = vec![0u32; n];
    let mut prefix = vec![vec![0u32; m + 1]; n];
    for j in 0..n {
        let mut s = 0u32;
        for k in 0..m {
            s = s.saturating_add(pt[j][k]);
            prefix[j][k + 1] = s;
        }
        totals[j] = s;
    }
    let mut res: Vec<Vec<usize>> = Vec::with_capacity(m - 1);
    let mut a = vec![0u32; n];
    let mut b = vec![0u32; n];
    for k in 1..m {
        for j in 0..n {
            a[j] = prefix[j][k];
            b[j] = totals[j].saturating_sub(prefix[j][k]);
        }
        res.push(johnson_order_from_ab(&a, &b));
    }
    res
}

fn route_is_unique(route: &[usize], num_machines: usize) -> bool {
    if route.is_empty() {
        return false;
    }
    let mut seen = vec![false; num_machines.max(1)];
    for &m in route {
        if m >= seen.len() || seen[m] {
            return false;
        }
        seen[m] = true;
    }
    true
}

#[derive(Default)]
struct PermInsBuf {
    f: Vec<u32>,
    b: Vec<u32>,
    e: Vec<u32>,
    comp: Vec<u32>,
}

impl PermInsBuf {
    fn ensure(&mut self, len: usize, m: usize) {
        let need = (len + 1) * m;
        if self.f.len() < need {
            self.f.resize(need, 0);
        }
        if self.b.len() < need {
            self.b.resize(need, 0);
        }
        if self.e.len() < m {
            self.e.resize(m, 0);
        }
        if self.comp.len() < m {
            self.comp.resize(m, 0);
        }
    }
}

fn perm_best_insert_pos(
    seq: &[usize],
    job: usize,
    pt: &[Vec<u32>],
    m: usize,
    buf: &mut PermInsBuf,
) -> (usize, u32) {
    let l = seq.len();
    if m == 0 {
        return (0, 0);
    }
    buf.ensure(l, m);
    let f = &mut buf.f;
    let b = &mut buf.b;
    let e = &mut buf.e;
    for k in 0..m {
        f[k] = 0;
    }
    for t in 1..=l {
        let row = &pt[seq[t - 1]];
        let base = t * m;
        let prev = (t - 1) * m;
        f[base] = f[prev].saturating_add(row[0]);
        for k in 1..m {
            f[base + k] = f[base + k - 1].max(f[prev + k]).saturating_add(row[k]);
        }
    }
    let base_l = l * m;
    for k in 0..m {
        b[base_l + k] = 0;
    }
    for t in (0..l).rev() {
        let row = &pt[seq[t]];
        let base = t * m;
        let next = (t + 1) * m;
        b[base + (m - 1)] = b[next + (m - 1)].saturating_add(row[m - 1]);
        for k in (0..m - 1).rev() {
            b[base + k] = b[base + k + 1].max(b[next + k]).saturating_add(row[k]);
        }
    }
    let prow = &pt[job];
    let mut best_pos = 0usize;
    let mut best_mk = u32::MAX;
    for pos in 0..=l {
        let fb = pos * m;
        e[0] = f[fb].saturating_add(prow[0]);
        for k in 1..m {
            e[k] = e[k - 1].max(f[fb + k]).saturating_add(prow[k]);
        }
        let mut mk = 0u32;
        for k in 0..m {
            mk = mk.max(e[k].saturating_add(b[fb + k]));
        }
        if mk < best_mk {
            best_mk = mk;
            best_pos = pos;
        }
    }
    (best_pos, best_mk)
}

fn neh_build_perm(order: &[usize], pt: &[Vec<u32>], m: usize, buf: &mut PermInsBuf) -> Vec<usize> {
    let mut seq: Vec<usize> = Vec::with_capacity(order.len());
    for &j in order {
        if seq.is_empty() {
            seq.push(j);
            continue;
        }
        let (pos, _) = perm_best_insert_pos(&seq, j, pt, m, buf);
        seq.insert(pos, j);
    }
    seq
}

fn improve_perm_seq(seq: &mut Vec<usize>, pt: &[Vec<u32>], rounds: usize, buf: &mut PermInsBuf) {
    let m = pt.first().map(|r| r.len()).unwrap_or(0);
    if seq.len() <= 2 || m == 0 {
        return;
    }
    buf.ensure(seq.len(), m);
    let mut cur_mk = flow_makespan(seq, pt, &mut buf.comp[..m]);
    for _ in 0..rounds {
        let mut improved_any = false;
        for i0 in 0..seq.len() {
            let job = seq.remove(i0);
            let (pos, mk) = perm_best_insert_pos(seq, job, pt, m, buf);
            seq.insert(pos, job);
            if mk < cur_mk {
                cur_mk = mk;
                improved_any = true;
            }
        }
        if !improved_any {
            break;
        }
    }
}

#[derive(Default)]
struct ReentrantInsBuf {
    f: Vec<u32>,
    b: Vec<u32>,
    e: Vec<u32>,
    first_r: Vec<usize>,
    last_r: Vec<usize>,
    arcs: Vec<(usize, usize)>,
    fcol: Vec<usize>,
    bcol: Vec<usize>,
    r_len: usize,
}

impl ReentrantInsBuf {
    fn set_route(&mut self, route: &[usize], num_machines: usize) {
        let r_len = route.len();
        self.r_len = r_len;
        let nm = num_machines.max(route.iter().copied().max().map_or(0, |x| x + 1));
        self.first_r.clear();
        self.first_r.resize(nm, usize::MAX);
        self.last_r.clear();
        self.last_r.resize(nm, usize::MAX);
        for (r, &m) in route.iter().enumerate() {
            if self.first_r[m] == usize::MAX {
                self.first_r[m] = r;
            }
            self.last_r[m] = r;
        }
        self.arcs.clear();
        for (r, &m) in route.iter().enumerate() {
            if self.last_r[m] == r {
                self.arcs.push((r, self.first_r[m]));
            }
        }
        self.fcol.clear();
        self.bcol.clear();
        for (r, &m) in route.iter().enumerate() {
            self.fcol.push(if self.first_r[m] == r {
                self.last_r[m].min(r_len)
            } else {
                r_len
            });
            self.bcol.push(if self.last_r[m] == r {
                self.first_r[m].min(r_len)
            } else {
                r_len
            });
        }
        self.e.clear();
        self.e.resize(r_len, 0);
    }

    fn rebuild(&mut self, seq: &[usize], pt: &[Vec<u32>]) {
        let l = seq.len();
        let r_len = self.r_len.min(1usize << 40);
        let w = r_len + 1;
        let sz = (l + 1) * w;
        self.f.clear();
        self.f.resize(sz, 0);
        self.b.clear();
        self.b.resize(sz, 0);
        let fcol = &self.fcol[..r_len];
        let bcol = &self.bcol[..r_len];
        for t in 0..l {
            let row = &pt[seq[t]][..r_len];
            let (prv, cur) = self.f.split_at_mut((t + 1) * w);
            let prv = &prv[t * w..(t + 1) * w];
            let cur = &mut cur[..w];
            let mut prev_end = 0u32;
            for r in 0..r_len {
                let st = prev_end.max(prv[fcol[r].min(r_len)]);
                prev_end = st.saturating_add(row[r]);
                cur[r] = prev_end;
            }
        }
        for t in (0..l).rev() {
            let row = &pt[seq[t]][..r_len];
            let (cur, nxt) = self.b.split_at_mut((t + 1) * w);
            let cur = &mut cur[t * w..(t + 1) * w];
            let nxt = &nxt[..w];
            let mut next_tail = 0u32;
            for r in (0..r_len).rev() {
                let v = next_tail.max(nxt[bcol[r].min(r_len)]);
                next_tail = v.saturating_add(row[r]);
                cur[r] = next_tail;
            }
        }
    }

    #[inline]
    fn makespan_at(&mut self, job: usize, pos: usize, pt: &[Vec<u32>]) -> u32 {
        let r_len = self.r_len.min(1usize << 40);
        let w = r_len + 1;
        let base = pos * w;
        let row = &pt[job][..r_len];
        let fcol = &self.fcol[..r_len];
        let prv = &self.f[base..base + w];
        let bnx = &self.b[base..base + w];
        let e = &mut self.e[..r_len];
        let mut prev_end = 0u32;
        for r in 0..r_len {
            let st = prev_end.max(prv[fcol[r].min(r_len)]);
            prev_end = st.saturating_add(row[r]);
            e[r] = prev_end;
        }
        let mut mk = 0u32;
        for &(lr, fr) in self.arcs.iter() {
            mk = mk.max(e[lr.min(r_len - 1)].saturating_add(bnx[fr.min(r_len)]));
        }
        mk
    }

    fn best_insert(&mut self, job: usize, seq_len: usize, pt: &[Vec<u32>]) -> (usize, u32) {
        let mut best_mk = u32::MAX;
        let mut best_pos = 0usize;
        for pos in 0..=seq_len {
            let mk = self.makespan_at(job, pos, pt);
            if mk < best_mk {
                best_mk = mk;
                best_pos = pos;
            }
        }
        (best_pos, best_mk)
    }
}

fn neh_build_reentrant(order: &[usize], pt: &[Vec<u32>], buf: &mut ReentrantInsBuf) -> Vec<usize> {
    let mut seq: Vec<usize> = Vec::with_capacity(order.len());
    for &j in order {
        if seq.is_empty() {
            seq.push(j);
            continue;
        }
        buf.rebuild(&seq, pt);
        let (pos, _) = buf.best_insert(j, seq.len(), pt);
        seq.insert(pos, j);
    }
    seq
}

fn improve_reentrant_seq(
    seq: &mut Vec<usize>,
    route: &[usize],
    pt: &[Vec<u32>],
    mready: &mut [u32],
    buf: &mut ReentrantInsBuf,
) {
    if seq.len() <= 2 || route.is_empty() {
        return;
    }
    let mut cur_mk = reentrant_makespan(seq, route, pt, mready);
    for _ in 0..8usize {
        let mut improved_any = false;
        for i0 in 0..seq.len() {
            let j = seq.remove(i0);
            buf.rebuild(seq, pt);
            let (pos, mk) = buf.best_insert(j, seq.len(), pt);
            seq.insert(pos, j);
            if mk < cur_mk {
                cur_mk = mk;
                improved_any = true;
            }
        }
        if !improved_any {
            break;
        }
    }
}

fn build_perm_solution_from_seq(
    seq: &[usize],
    route: &[usize],
    pt: &[Vec<u32>],
    num_jobs: usize,
    num_machines: usize,
) -> Solution {
    let mut job_schedule: Vec<Vec<(usize, u32)>> = vec![Vec::with_capacity(route.len()); num_jobs];
    let mut machine_ready = vec![0u32; num_machines];
    for &j in seq {
        if j >= num_jobs {
            continue;
        }
        let row = &pt[j];
        let mut prev_end = 0u32;
        for (op_idx, &m) in route.iter().enumerate() {
            if op_idx >= row.len() || m >= num_machines {
                break;
            }
            let st = prev_end.max(machine_ready[m]);
            job_schedule[j].push((m, st));
            let end = st.saturating_add(row[op_idx]);
            machine_ready[m] = end;
            prev_end = end;
        }
    }
    Solution { job_schedule }
}

fn order_from_solution_first_op_start(sol: &Solution, num_jobs: usize) -> Vec<usize> {
    let mut v: Vec<(u32, usize)> = Vec::with_capacity(num_jobs);
    for j in 0..num_jobs {
        if let Some(t) = sol.job_schedule.get(j).and_then(|ops| ops.first()).map(|x| x.1) {
            v.push((t, j));
        }
    }
    v.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let mut seen = vec![false; num_jobs];
    let mut ord: Vec<usize> = Vec::with_capacity(num_jobs);
    for &(_, j) in &v {
        if j < num_jobs && !seen[j] {
            seen[j] = true;
            ord.push(j);
        }
    }
    for j in 0..num_jobs {
        if !seen[j] {
            ord.push(j);
        }
    }
    ord
}

fn neh_best_sequence(
    route: &[usize],
    pt: &[Vec<u32>],
    num_jobs: usize,
    num_machines: usize,
) -> Result<Vec<usize>> {
    let ops = route.len();
    if ops == 0 || pt.len() != num_jobs {
        return Err(anyhow!("Invalid flow data"));
    }
    let mut candidates: Vec<Vec<usize>> = Vec::new();
    {
        let mut jobs: Vec<usize> = (0..num_jobs).collect();
        jobs.sort_unstable_by(|&a, &b| {
            let sa: u32 = pt[a].iter().copied().sum();
            let sb: u32 = pt[b].iter().copied().sum();
            sb.cmp(&sa).then_with(|| a.cmp(&b))
        });
        candidates.push(jobs);
    }
    candidates.push(palmer_order(pt));
    for o in cds_orders(pt) {
        if o.len() == num_jobs {
            candidates.push(o);
        }
    }
    let mut best_seq: Vec<usize> = (0..num_jobs).collect();
    let mut best_mk: u32 = u32::MAX;
    if route_is_unique(route, num_machines) {
        let mut buf = PermInsBuf::default();
        for ord in candidates.iter().filter(|o| o.len() == num_jobs) {
            let mut seq = neh_build_perm(ord, pt, ops, &mut buf);
            improve_perm_seq(&mut seq, pt, 8, &mut buf);
            buf.ensure(seq.len(), ops);
            let mk = flow_makespan(&seq, pt, &mut buf.comp[..ops]);
            if mk < best_mk {
                best_mk = mk;
                best_seq = seq;
            }
        }
    } else {
        let mut buf = ReentrantInsBuf::default();
        buf.set_route(route, num_machines);
        let mut mready = vec![0u32; num_machines];
        for ord in candidates.iter().filter(|o| o.len() == num_jobs) {
            let mut seq = neh_build_reentrant(ord, pt, &mut buf);
            improve_reentrant_seq(&mut seq, route, pt, &mut mready, &mut buf);
            let mk = reentrant_makespan(&seq, route, pt, &mut mready);
            if mk < best_mk {
                best_mk = mk;
                best_seq = seq;
            }
        }
    }
    Ok(best_seq)
}

fn perm_adjacent_swap_polish(seq: &mut [usize], pt: &[Vec<u32>], cur_mk: u32, buf: &mut PermInsBuf) -> u32 {
    let n = seq.len();
    let m = pt.first().map(|r| r.len()).unwrap_or(0);
    if n <= 1 || m == 0 {
        return cur_mk;
    }
    buf.ensure(n, m);
    let tail = &mut buf.b;
    let base_n = n * m;
    for k in 0..m {
        tail[base_n + k] = 0;
    }
    for t in (0..n).rev() {
        let row = &pt[seq[t]];
        let base = t * m;
        let next = (t + 1) * m;
        tail[base + (m - 1)] = tail[next + (m - 1)].saturating_add(row[m - 1]);
        for k in (0..m - 1).rev() {
            tail[base + k] = tail[base + k + 1].max(tail[next + k]).saturating_add(row[k]);
        }
    }
    let prefix = &mut buf.comp[..m];
    let first_after = &mut buf.e[..m];
    let swap_after = &mut buf.f[..m];
    prefix.fill(0);
    let mut best = cur_mk;
    for i in 0..(n - 1) {
        let row_a = &pt[seq[i]];
        let row_b = &pt[seq[i + 1]];
        first_after[0] = prefix[0].saturating_add(row_b[0]);
        for k in 1..m {
            first_after[k] = first_after[k - 1].max(prefix[k]).saturating_add(row_b[k]);
        }
        swap_after[0] = first_after[0].saturating_add(row_a[0]);
        for k in 1..m {
            swap_after[k] = swap_after[k - 1].max(first_after[k]).saturating_add(row_a[k]);
        }
        let base = (i + 2) * m;
        let mut mk2 = 0u32;
        for k in 0..m {
            mk2 = mk2.max(swap_after[k].saturating_add(tail[base + k]));
        }
        if mk2 <= best {
            seq.swap(i, i + 1);
            best = mk2;
            prefix.copy_from_slice(first_after);
        } else {
            prefix[0] = prefix[0].saturating_add(row_a[0]);
            for k in 1..m {
                prefix[k] = prefix[k].max(prefix[k - 1]).saturating_add(row_a[k]);
            }
        }
    }
    best
}

fn iterated_greedy_search(
    init: &[usize],
    pt: &[Vec<u32>],
    iters: usize,
    d: usize,
    rng: &mut SmallRng,
) -> Vec<usize> {
    let n = init.len();
    if n <= 2 {
        return init.to_vec();
    }
    let m = pt.first().map(|r| r.len()).unwrap_or(0);
    if m == 0 {
        return init.to_vec();
    }
    let mut buf = PermInsBuf::default();
    buf.ensure(n, m);
    let mut cur = init.to_vec();
    let mut best = cur.clone();
    let mut cur_mk = flow_makespan(&cur, pt, &mut buf.comp[..m]);
    let mut best_mk = cur_mk;
    let mut temp = (cur_mk as f64) * 0.10 + 1.0;
    let dd = d.clamp(2, n.saturating_sub(1));
    let mut idxs: Vec<usize> = Vec::with_capacity(dd);
    let mut removed: Vec<usize> = Vec::with_capacity(dd);
    let mut partial: Vec<usize> = Vec::with_capacity(n);
    let mut remove_mark: Vec<u32> = vec![0u32; n];
    let mut mark_epoch: u32 = 1;
    for _ in 0..iters.max(1) {
        idxs.clear();
        while idxs.len() < dd {
            let x = rng.gen_range(0..n);
            if !idxs.iter().any(|&y| y == x) {
                idxs.push(x);
            }
        }
        idxs.sort_unstable();
        removed.clear();
        partial.clear();
        if mark_epoch == u32::MAX {
            remove_mark.fill(0);
            mark_epoch = 1;
        }
        let epoch = mark_epoch;
        mark_epoch += 1;
        for &ix in &idxs {
            remove_mark[ix] = epoch;
        }
        for &ix in idxs.iter().rev() {
            removed.push(cur[ix]);
        }
        for (pos, &job) in cur.iter().enumerate() {
            if remove_mark[pos] != epoch {
                partial.push(job);
            }
        }
        removed.shuffle(rng);
        for &j in &removed {
            let (pos, _) = perm_best_insert_pos(&partial, j, pt, m, &mut buf);
            partial.insert(pos, j);
        }
        let mut cand_mk = flow_makespan(&partial, pt, &mut buf.comp[..m]);
        if partial.len() >= 2 {
            cand_mk = perm_adjacent_swap_polish(&mut partial, pt, cand_mk, &mut buf);
        }
        if cand_mk < best_mk {
            best_mk = cand_mk;
            best.clear();
            best.extend_from_slice(&partial);
        }
        if cand_mk <= cur_mk {
            cur.clear();
            cur.extend_from_slice(&partial);
            cur_mk = cand_mk;
        } else {
            let delta = (cand_mk - cur_mk) as f64;
            let prob = (-delta / temp).exp();
            if rng.gen::<f64>() < prob {
                cur.clear();
                cur.extend_from_slice(&partial);
                cur_mk = cand_mk;
            }
        }
        temp = (temp * 0.995).max(1.0);
    }
    best
}

#[derive(Clone, Copy)]
struct RankView<'a> {
    rank: &'a [usize],
    stride: usize,
    col_group: &'a [usize],
}

#[cfg(debug_assertions)]
fn schedule_is_valid(pre: &Pre, route: &[usize], js: &[Vec<(usize, u32)>]) -> bool {
    let mut per_machine: Vec<Vec<(u32, u32)>> = vec![Vec::new(); pre.num_machines];
    for job in 0..pre.num_jobs {
        if js[job].len() != pre.job_ops_len[job] {
            return false;
        }
        let product = pre.job_products[job];
        let mut prev_end = 0u32;
        for (op, &(m, st)) in js[job].iter().enumerate() {
            let info = pre.product_ops[product][op];
            if route[op] != m || info.machine != m || st < prev_end {
                return false;
            }
            prev_end = st + info.pt;
            per_machine[m].push((st, prev_end));
        }
    }
    for v in per_machine.iter_mut() {
        v.sort_unstable();
        for i in 1..v.len() {
            if v[i].0 < v[i - 1].1 {
                return false;
            }
        }
    }
    true
}

struct PreparedRanks {
    rk: [u8; 4096],
    cg: [u8; 64],
}

impl PreparedRanks {
    fn new(pre: &Pre, ff: &FlowFast, rank: RankView<'_>) -> Self {
        let n = pre.num_jobs.min(64);
        let stride = rank.stride;
        let mut rk = [0u8; 4096];
        let src = &rank.rank[..n * stride];
        for j in 0..n {
            let row = &src[j * stride..(j + 1) * stride];
            for (g, &v) in row.iter().enumerate() {
                rk[(j << 6) | (g & 63)] = (v & 63) as u8;
            }
        }
        let mut cg = [0u8; 64];
        for (k, &g) in rank.col_group[..ff.r].iter().enumerate() {
            cg[k & 63] = (g & 63) as u8;
        }
        Self { rk, cg }
    }
}

fn rank_fits(pre: &Pre, ff: &FlowFast, rank: RankView<'_>) -> bool {
    let num_jobs = pre.num_jobs;
    let stride = rank.stride;
    (1..=64).contains(&stride)
        && rank.col_group.len() >= ff.r
        && rank.rank.len() >= num_jobs * stride
        && rank.col_group[..ff.r].iter().all(|&g| g < stride)
        && rank.rank[..num_jobs * stride].iter().all(|&v| v < 64)
}

fn strict_run_flat<const BUILD_SOL: bool, const USE_LB: bool>(
    pre: &Pre,
    ff: &FlowFast,
    rank: RankView<'_>,
    bound: u32,
) -> Result<(u32, Vec<Vec<(usize, u32)>>)> {
    let prepared = PreparedRanks::new(pre, ff, rank);
    strict_run_prepared::<BUILD_SOL, USE_LB>(pre, ff, &prepared, bound)
}

fn strict_run_prepared<const BUILD_SOL: bool, const USE_LB: bool>(
    pre: &Pre,
    ff: &FlowFast,
    prepared: &PreparedRanks,
    bound: u32,
) -> Result<(u32, Vec<Vec<(usize, u32)>>)> {
    let n = pre.num_jobs.min(64);
    let r = ff.r;
    let route = &ff.route[..64];
    let pt = &ff.pt[..4096];
    let tail_next = &ff.tail_next[..4096];
    let rk = &prepared.rk;
    let cg = &prepared.cg;
    let mut ready = [0u64; 4096];
    let mut ready_ranks = [0u64; 64];
    let mut mach_avail = [0u32; 64];
    mach_avail[DUMMY_MACHINE] = u32::MAX;
    let mut job_next = [0u32; 64];
    let mut rem_load = [0u32; 64];
    if USE_LB {
        rem_load.copy_from_slice(&ff.mload[..64]);
    }
    let mut cal_head = [NONE16; CAL_SLOTS];
    let mut cal_next = [NONE16; 64];
    let mut cal_occ = [0u64; CAL_WORDS];
    let mut job_schedule: Vec<Vec<(usize, u32)>> = if BUILD_SOL {
        pre.job_ops_len
            .iter()
            .map(|&len| Vec::with_capacity(len))
            .collect()
    } else {
        Vec::new()
    };
    let m0 = route[0] & 63;
    for j in 0..n {
        let k = rk[(j << 6) | (cg[0] as usize)] as usize;
        ready[(m0 << 6) | k] |= 1u64 << j;
        ready_ranks[m0] |= 1u64 << k;
    }
    let mut touched: u64 = 1u64 << m0;
    let mut remaining = n * r;
    let mut t = 0u32;
    let mut makespan = 0u32;
    let mut over = false;
    let mut cal_sum: u32 = 0;
    loop {
        if touched != 0 {
            loop {
                let m = (touched.trailing_zeros() & 63) as usize;
                touched &= touched.wrapping_sub(1);
                let rks = ready_ranks[m];
                debug_assert!(rks != 0);
                let k = (rks.trailing_zeros() & 63) as usize;
                let wi = (m << 6) | k;
                let w = ready[wi];
                let j = (w.trailing_zeros() & 63) as usize;
                let w2 = w & w.wrapping_sub(1);
                ready[wi] = w2;
                ready_ranks[m] = rks & !(((w2 == 0) as u64) << k);
                let op = job_next[j] as usize;
                let ji = (j << 6) | (op & 63);
                let p = pt[ji];
                let end = t.saturating_add(p);
                mach_avail[m] = end;
                if USE_LB {
                    let lb = t
                        .saturating_add(rem_load[m])
                        .max(end.saturating_add(tail_next[ji]));
                    over |= lb >= bound;
                    rem_load[m] = rem_load[m].wrapping_sub(p);
                } else if !BUILD_SOL {
                    over |= end >= bound;
                }
                if BUILD_SOL {
                    job_schedule[j].push((m, t));
                }
                job_next[j] = (op + 1) as u32;
                remaining -= 1;
                makespan = makespan.max(end);
                let slot = (end as usize) & (CAL_SLOTS - 1);
                cal_next[j] = cal_head[slot];
                cal_head[slot] = j as u16;
                cal_occ[slot >> 6] |= 1u64 << (slot & 63);
                cal_sum |= 1u32 << (slot >> 6);
                if touched == 0 {
                    break;
                }
            }
        }
        if over || remaining == 0 {
            break;
        }
        let s0 = ((t as usize) + 1) & (CAL_SLOTS - 1);
        let wi0 = s0 >> 6;
        let w0 = cal_occ[wi0] & (u64::MAX << (s0 & 63));
        let dbl = cal_sum | (cal_sum << 16);
        let wi1 = (wi0 + 1 + ((dbl >> (wi0 + 1)).trailing_zeros() as usize)) & (CAL_WORDS - 1);
        let w1 = cal_occ[wi1];
        let here = w0 != 0;
        let wi = if here { wi0 } else { wi1 };
        let w = if here { w0 } else { w1 };
        debug_assert!(w != 0);
        let slot = (wi << 6) | (w.trailing_zeros() as usize & 63);
        let d = slot.wrapping_sub(t as usize) & (CAL_SLOTS - 1);
        t = t.saturating_add(d as u32);
        let left = w & !(1u64 << (slot & 63));
        cal_occ[wi] = left;
        cal_sum &= !(((left == 0) as u32) << wi);
        let mut j = cal_head[slot];
        cal_head[slot] = NONE16;
        macro_rules! release {
            () => {{
                let jj = (j & 63) as usize;
                let op = job_next[jj] as usize;
                let mf = route[op.wrapping_sub(1) & 63] & 63;
                touched |= ((ready_ranks[mf] != 0) as u64) << mf;
                let m2 = route[op & 63] & 63;
                let k = rk[(jj << 6) | (cg[op & 63] as usize)] as usize;
                ready[(m2 << 6) | k] |= 1u64 << jj;
                ready_ranks[m2] |= 1u64 << k;
                touched |= ((mach_avail[m2] <= t) as u64) << m2;
                j = cal_next[jj];
            }};
        }
        release!();
        while j != NONE16 {
            release!();
        }
    }
    if over {
        return Ok((u32::MAX, Vec::new()));
    }
    if remaining != 0 {
        return Err(anyhow!("stalled"));
    }
    #[cfg(debug_assertions)]
    if BUILD_SOL {
        debug_assert!(
            schedule_is_valid(pre, &ff.route[..r], &job_schedule),
            "strict_run_flat built an invalid schedule"
        );
    }
    Ok((makespan, job_schedule))
}

fn strict_run<const BUILD_SOL: bool>(
    pre: &Pre,
    rank: RankView<'_>,
    bound: u32,
) -> Result<(u32, Vec<Vec<(usize, u32)>>)> {
    let ff = pre.flow_fast.as_ref().ok_or_else(|| anyhow!("no flat tables"))?;
    if !rank_fits(pre, ff, rank) {
        return Err(anyhow!("rank view out of range"));
    }
    if !BUILD_SOL && bound != u32::MAX {
        strict_run_flat::<BUILD_SOL, true>(pre, ff, rank, bound)
    } else {
        strict_run_flat::<BUILD_SOL, false>(pre, ff, rank, bound)
    }
}

const ZERO_GROUPS: [usize; 64] = [0usize; 64];

fn strict_makespan_bounded(pre: &Pre, rank: &[usize], bound: u32) -> Result<u32> {
    strict_run::<false>(
        pre,
        RankView {
            rank,
            stride: 1,
            col_group: &ZERO_GROUPS,
        },
        bound,
    )
    .map(|x| x.0)
}

fn strict_simulate(pre: &Pre, rank: &[usize]) -> Result<(Solution, u32)> {
    strict_run::<true>(
        pre,
        RankView {
            rank,
            stride: 1,
            col_group: &ZERO_GROUPS,
        },
        u32::MAX,
    )
    .map(|(makespan, job_schedule)| (Solution { job_schedule }, makespan))
}

#[inline]
fn order_fingerprint(pre: &Pre, order: &[usize]) -> u64 {
    let mut h = 1469598103934665603u64 ^ (order.len() as u64);
    for &j in order {
        h ^= (pre.job_products[j] as u64).wrapping_add(1);
        h = h.wrapping_mul(1099511628211u64);
    }
    h
}

enum EvalCache {
    Arena {
        index: HashMap<u64, (usize, usize, u32), BuildHasherDefault<DefaultHasher>>,
        products: Vec<usize>,
    },
}

impl EvalCache {
    fn new(initial_capacity: usize, cache_cap: usize, num_jobs: usize) -> Self {
        Self::Arena {
            index: HashMap::with_capacity_and_hasher(initial_capacity, Default::default()),
            products: Vec::with_capacity(cache_cap.saturating_mul(num_jobs)),
        }
    }
}

fn strict_makespan_cached(
    pre: &Pre,
    order: &[usize],
    rank: &mut [usize],
    eval_cache: &mut EvalCache,
    cache_cap: usize,
    bound: u32,
) -> Result<u32> {
    let EvalCache::Arena { index, products } = eval_cache;
    strict_makespan_cached_arena(pre, order, rank, index, products, cache_cap, bound)
}

fn strict_makespan_cached_arena(
    pre: &Pre,
    order: &[usize],
    rank: &mut [usize],
    index: &mut HashMap<u64, (usize, usize, u32), BuildHasherDefault<DefaultHasher>>,
    products: &mut Vec<usize>,
    cache_cap: usize,
    bound: u32,
) -> Result<u32> {
    let key = order_fingerprint(pre, order);
    if let Some(&(offset, len, mk)) = index.get(&key) {
        if len == order.len()
            && products[offset..offset + len]
                .iter()
                .zip(order.iter())
                .all(|(&p, &j)| p == pre.job_products[j])
        {
            return Ok(mk);
        }
    }
    for (pos, &j) in order.iter().enumerate() {
        rank[j] = pos;
    }
    let mk = strict_makespan_bounded(pre, rank, bound).unwrap_or(u32::MAX);
    if cache_cap > 0 {
        if !index.contains_key(&key) && index.len() >= cache_cap {
            index.clear();
            products.clear();
        }
        let offset = match index.get(&key).copied() {
            Some((offset, len, _)) if len == order.len() => {
                for (slot, &j) in products[offset..offset + len].iter_mut().zip(order.iter()) {
                    *slot = pre.job_products[j];
                }
                offset
            }
            _ => {
                let offset = products.len();
                products.extend(order.iter().map(|&j| pre.job_products[j]));
                offset
            }
        };
        index.insert(key, (offset, order.len(), mk));
    }
    Ok(mk)
}

fn segment_move(order: &[usize], start: usize, seg_len: usize, ins: usize, out: &mut [usize]) {
    let rem_len = order.len() - seg_len;
    let mut o = 0usize;
    for r in 0..=rem_len {
        if r == ins {
            for t in 0..seg_len {
                out[o] = order[start + t];
                o += 1;
            }
        }
        if r == rem_len {
            break;
        }
        out[o] = order[if r < start { r } else { r + seg_len }];
        o += 1;
    }
}

const PASS_SWAP_BUDGET: usize = 17_000;

fn route_pass_groups(pre: &Pre, route: &[usize]) -> (Vec<usize>, usize) {
    let num_machines = pre.num_machines;
    let rl = route.len();
    let mut col_group = vec![0usize; rl];
    if pre.flow_mload.len() != num_machines || num_machines == 0 {
        return (col_group, 1);
    }
    let mut bn = 0usize;
    for m in 1..num_machines {
        if pre.flow_mload[m] > pre.flow_mload[bn] {
            bn = m;
        }
    }
    let visits: Vec<usize> = (0..rl).filter(|&k| route[k] == bn).collect();
    if visits.len() < 2 {
        return (col_group, 1);
    }
    let mut g = 0usize;
    let mut next_cut = 1usize;
    for k in 0..rl {
        if next_cut < visits.len() && k == visits[next_cut] {
            g += 1;
            next_cut += 1;
        }
        col_group[k] = g;
    }
    (col_group, g + 1)
}

struct GroupWalk {
    rank: Vec<usize>,
    ngroups: usize,
    col_group: Vec<usize>,
    mk: u32,
    last_gain: Vec<usize>,
}

fn pass_group_search(
    pre: &Pre,
    seed: &[u8; 32],
    route: &[usize],
    base_order: &[usize],
    base_mk: u32,
) -> Option<GroupWalk> {
    let n = pre.num_jobs;
    if n < 3 || base_order.len() != n {
        return None;
    }
    let (col_group, s) = route_pass_groups(pre, route);
    if s < 2 {
        return None;
    }
    let mut orders: Vec<Vec<usize>> = (0..s).map(|_| base_order.to_vec()).collect();
    let mut rank = vec![0usize; n * s];
    for g in 0..s {
        for (pos, &j) in orders[g].iter().enumerate() {
            rank[j * s + g] = pos;
        }
    }
    let initial_view = RankView { rank: &rank, stride: s, col_group: &col_group };
    let mut prepared = pre.flow_fast.as_ref()
        .filter(|ff| rank_fits(pre, ff, initial_view))
        .map(|ff| PreparedRanks::new(pre, ff, initial_view));
    let mut cur_mk = base_mk;
    let mut last_gain = rank.clone();
    let mut seed = *seed;
    seed[0] ^= 0x5D;
    let mut rng = SmallRng::from_seed(seed);
    for _ in 0..PASS_SWAP_BUDGET {
        let g = rng.gen_range(0..s);
        let i = rng.gen_range(0..n);
        let j = rng.gen_range(0..n);
        if i == j {
            continue;
        }
        orders[g].swap(i, j);
        rank[orders[g][i] * s + g] = i;
        rank[orders[g][j] * s + g] = j;
        if let Some(packed) = prepared.as_mut() {
            packed.rk[(orders[g][i] << 6) | g] = i as u8;
            packed.rk[(orders[g][j] << 6) | g] = j as u8;
        }
        let bound = cur_mk.saturating_add(1);
        let view = RankView {
            rank: &rank,
            stride: s,
            col_group: &col_group,
        };
        let result = match (prepared.as_ref(), pre.flow_fast.as_ref()) {
            (Some(packed), Some(ff)) => {
                if bound != u32::MAX {
                    strict_run_prepared::<false, true>(pre, ff, packed, bound)
                } else {
                    strict_run_prepared::<false, false>(pre, ff, packed, bound)
                }
            }
            _ => strict_run::<false>(pre, view, bound),
        };
        let mk = result.map_or(u32::MAX, |x| x.0);
        if mk < bound {
            if mk < cur_mk {
                last_gain.clone_from(&rank);
            }
            cur_mk = mk;
        } else {
            orders[g].swap(i, j);
            rank[orders[g][i] * s + g] = i;
            rank[orders[g][j] * s + g] = j;
            if let Some(packed) = prepared.as_mut() {
                packed.rk[(orders[g][i] << 6) | g] = i as u8;
                packed.rk[(orders[g][j] << 6) | g] = j as u8;
            }
        }
    }
    Some(GroupWalk {
        rank,
        ngroups: s,
        col_group,
        mk: cur_mk,
        last_gain,
    })
}

fn group_schedule(pre: &Pre, walk: &GroupWalk, rank: &[usize]) -> Option<(Solution, u32)> {
    let view = RankView {
        rank,
        stride: walk.ngroups,
        col_group: &walk.col_group,
    };
    strict_run::<true>(pre, view, u32::MAX)
        .ok()
        .map(|(mk, js)| (Solution { job_schedule: js }, mk))
}

fn strict_best_by_order_search(
    pre: &Pre,
    seed: &[u8; 32],
    route: &[usize],
    pt: &[Vec<u32>],
) -> Result<(Solution, u32, Vec<(Solution, u32)>)> {
    const MAX_PASSES: usize = 6;
    let n = pre.num_jobs;
    let mut cand_orders: Vec<Vec<usize>> = Vec::new();
    let total: Vec<u32> = pt.iter().map(|row| row.iter().copied().sum()).collect();
    {
        let mut lpt: Vec<usize> = (0..n).collect();
        lpt.sort_unstable_by(|&a, &b| total[b].cmp(&total[a]).then_with(|| a.cmp(&b)));
        cand_orders.push(lpt);
    }
    {
        let mut spt: Vec<usize> = (0..n).collect();
        spt.sort_unstable_by(|&a, &b| total[a].cmp(&total[b]).then_with(|| a.cmp(&b)));
        cand_orders.push(spt);
    }
    cand_orders.push(palmer_order(pt));
    for o in cds_orders(pt) {
        if o.len() == n {
            cand_orders.push(o);
        }
    }
    {
        let mut seed = *seed;
        seed[0] ^= 0x3C;
        let mut rng = SmallRng::from_seed(seed);
        for _ in 0..100usize {
            let mut r: Vec<usize> = (0..n).collect();
            r.shuffle(&mut rng);
            cand_orders.push(r);
        }
    }
    let cache_cap = n.saturating_mul(cand_orders.len().max(1)).max(1);
    let mut eval_cache = EvalCache::new(cand_orders.len().max(1), cache_cap, n);
    let mut rank = vec![0usize; n];
    let mut best_mk = u32::MAX;
    let mut best_order: Vec<usize> = (0..n).collect();
    for ord in cand_orders.iter() {
        if ord.len() != n {
            continue;
        }
        let mk = strict_makespan_cached(pre, ord, &mut rank, &mut eval_cache, cache_cap, best_mk)?;
        if mk < best_mk {
            best_mk = mk;
            best_order.clone_from(ord);
        }
    }

    if best_mk <= super::stop_at() {
        return strict_early(pre, &best_order);
    }
    let mut cand_order: Vec<usize> = vec![0usize; n];
    for _ in 0..2 {
        let mut improved = false;
        for i in 0..n {
            let job = best_order[i];
            let mut best_pos = i;
            let mut best_local_mk = best_mk;
            for pos in 0..n {
                if pos == i {
                    continue;
                }
                if pos < i {
                    cand_order[..pos].copy_from_slice(&best_order[..pos]);
                    cand_order[pos] = job;
                    cand_order[pos + 1..=i].copy_from_slice(&best_order[pos..i]);
                    cand_order[i + 1..].copy_from_slice(&best_order[i + 1..]);
                } else {
                    cand_order[..i].copy_from_slice(&best_order[..i]);
                    cand_order[i..pos].copy_from_slice(&best_order[i + 1..=pos]);
                    cand_order[pos] = job;
                    cand_order[pos + 1..].copy_from_slice(&best_order[pos + 1..]);
                }
                let mk = strict_makespan_cached(
                    pre,
                    &cand_order,
                    &mut rank,
                    &mut eval_cache,
                    cache_cap,
                    best_local_mk,
                )?;
                if mk < best_local_mk {
                    best_local_mk = mk;
                    best_pos = pos;
                }
            }
            if best_local_mk < best_mk {
                best_mk = best_local_mk;
                if best_pos < i {
                    best_order[best_pos..=i].rotate_right(1);
                } else if best_pos > i {
                    best_order[i..=best_pos].rotate_left(1);
                }
                improved = true;
                if best_mk <= super::stop_at() {
                    return strict_early(pre, &best_order);
                }
            }
        }
        if !improved {
            break;
        }
    }

    let mut order = best_order.clone();
    let seg_lens: [usize; 2] = [2, 3];
    let base_window = (n / MAX_PASSES).max(MAX_PASSES).min(n);
    let mut focus: Option<(usize, usize)> = None;
    for _ in 0..MAX_PASSES {
        let (start_lo, start_hi) = focus.unwrap_or((0usize, base_window));
        let start_hi = start_hi.min(n);
        let mut best_local_mk = best_mk;
        let mut best_move: Option<(usize, usize, usize)> = None;
        for &seg_len in &seg_lens {
            if seg_len > n {
                continue;
            }
            let max_start = n - seg_len;
            let s0 = start_lo.min(max_start + 1);
            let s1 = start_hi.min(max_start + 1);
            if s0 >= s1 {
                continue;
            }
            let rem_len = n - seg_len;
            for start in s0..s1 {
                for ins in 0..=rem_len {
                    if ins == start {
                        continue;
                    }
                    segment_move(&order, start, seg_len, ins, &mut cand_order);
                    let mk = strict_makespan_cached(
                        pre,
                        &cand_order,
                        &mut rank,
                        &mut eval_cache,
                        cache_cap,
                        best_local_mk,
                    )?;
                    if mk < best_local_mk {
                        best_local_mk = mk;
                        best_move = Some((seg_len, start, ins));
                    }
                }
            }
        }
        let Some((seg_len, start, ins)) = best_move else {
            break;
        };
        segment_move(&order, start, seg_len, ins, &mut cand_order);
        order.clone_from(&cand_order);
        best_mk = best_local_mk;
        best_order.clone_from(&order);
        if best_mk <= super::stop_at() {
            return strict_early(pre, &best_order);
        }
        let min_pos = start.min(ins);
        let max_pos = start.max(ins);
        let lo = min_pos.saturating_sub(base_window.min(MAX_PASSES));
        let hi = (max_pos + base_window).min(n);
        focus = Some((lo, hi));
    }

    order.clone_from(&best_order);
    for (pos, &j) in order.iter().enumerate() {
        rank[j] = pos;
    }
    {
        let mut seed = *seed;
        seed[0] ^= 0xA5;
        let mut rng = SmallRng::from_seed(seed);
        let swap_budget = (n * 12).clamp(200, 800);
        for _ in 0..swap_budget {
            let i = rng.gen_range(0..n);
            let j = rng.gen_range(0..n);
            if i == j {
                continue;
            }
            order.swap(i, j);
            rank[order[i]] = i;
            rank[order[j]] = j;
            let mk = strict_makespan_cached(pre, &order, &mut rank, &mut eval_cache, cache_cap, best_mk)?;
            if mk < best_mk {
                best_mk = mk;
                best_order.clone_from(&order);
                if best_mk <= super::stop_at() {
                    return strict_early(pre, &best_order);
                }
            } else {
                order.swap(i, j);
                rank[order[i]] = i;
                rank[order[j]] = j;
            }
        }
    }

    order.clone_from(&best_order);
    for (pos, &j) in order.iter().enumerate() {
        rank[j] = pos;
    }
    if n >= 2 {
        let max_seg = 5usize.min(n);
        for _ in 0..2 {
            let mut improved = false;
            for seg_len in 2..=max_seg {
                for start in 0..=(n - seg_len) {
                    order[start..start + seg_len].reverse();
                    for k in start..start + seg_len {
                        rank[order[k]] = k;
                    }
                    let mk =
                        strict_makespan_cached(pre, &order, &mut rank, &mut eval_cache, cache_cap, best_mk)?;
                    if mk < best_mk {
                        best_mk = mk;
                        best_order.clone_from(&order);
                        improved = true;
                        if best_mk <= super::stop_at() {
                            return strict_early(pre, &best_order);
                        }
                    } else {
                        order[start..start + seg_len].reverse();
                        for k in start..start + seg_len {
                            rank[order[k]] = k;
                        }
                    }
                }
            }
            if !improved {
                break;
            }
        }
    }

    for (pos, &j) in best_order.iter().enumerate() {
        rank[j] = pos;
    }
    if let Some(walk) = pass_group_search(pre, seed, route, &best_order, best_mk) {
        if walk.mk < best_mk {
            if let Some((sol, mk)) = group_schedule(pre, &walk, &walk.rank) {
                let mut seeds: Vec<(Solution, u32)> = Vec::with_capacity(2);
                if walk.last_gain != walk.rank {
                    if let Some(sibling) = group_schedule(pre, &walk, &walk.last_gain) {
                        seeds.push(sibling);
                    }
                }
                return Ok((sol, mk, seeds));
            }
        }
    }
    let (sol, mk) = strict_simulate(pre, &rank)?;
    Ok((sol, mk, Vec::new()))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Rule {
    BnHeavy,
    MostWork,
    EndTight,
    ShortestProc,
    LeastFlex,
    CriticalPath,
    Regret,
    EarliestStart,
    MachineBalance,
    SlackRatio,
    BackwardCritical,
    WeightedCompletion,
}

const GRASP_RULES: [Rule; 12] = [
    Rule::BnHeavy,
    Rule::MostWork,
    Rule::EndTight,
    Rule::ShortestProc,
    Rule::LeastFlex,
    Rule::CriticalPath,
    Rule::Regret,
    Rule::EarliestStart,
    Rule::MachineBalance,
    Rule::SlackRatio,
    Rule::BackwardCritical,
    Rule::WeightedCompletion,
];

const CONFLICT_GAIN: f64 = 0.45 * 1.8;
const FLOW_PREF_WEIGHT: f64 = 0.36;

struct AdaptiveBoost {
    boost_strength: f64,
    ema_delta: f64,
}

impl AdaptiveBoost {
    fn new() -> Self {
        AdaptiveBoost {
            boost_strength: 1.0,
            ema_delta: 0.0,
        }
    }

    fn update_from_test(&mut self, mk_boost: u32, mk_no_boost: u32) {
        let delta = (mk_no_boost as f64 - mk_boost as f64) / mk_boost.max(1) as f64;
        let lr = 0.05;
        self.ema_delta += lr * (delta - self.ema_delta);
        self.boost_strength = (1.0 + 0.1 * self.ema_delta).clamp(0.5, 2.0);
    }
}

#[derive(Clone, Copy)]
struct Cand {
    job: usize,
    machine: usize,
    pt: u32,
    score: f64,
}

#[derive(Clone, Copy)]
struct RawCand {
    job: usize,
    machine: usize,
    pt: u32,
    base_score: f64,
    rigidity: f64,
}

#[derive(Clone, Copy)]
struct ScoreTerms {
    rem_min: f64,
    rem_bn: f64,
    rem_min_n: f64,
    ops_n: f64,
    proc_n: f64,
    density_n: f64,
    next_term_raw: f64,
}

impl ScoreTerms {
    fn new(pre: &Pre, product: usize, op_idx: usize, ops_rem: usize, pt: u32) -> Self {
        let ops = &pre.product_ops[product];
        let rem_min = pre.product_suf_min[product][op_idx] as f64;
        let rem_bn = pre.product_suf_bn[product][op_idx];
        let rem_min_n = rem_min / pre.horizon;
        let ops_n = (ops_rem as f64) / (pre.max_ops as f64).max(1.0);
        let proc_n = (pt as f64) / pre.avg_op_min;
        let density_n = ((rem_min / (ops_rem as f64).max(1.0)) / pre.avg_op_min).clamp(0.0, 4.0);
        let next_term_raw = if op_idx + 1 < ops.len() {
            0.55 * (ops[op_idx + 1].pt as f64 / pre.horizon) + 0.45
        } else {
            0.0
        };
        Self { rem_min, rem_bn, rem_min_n, ops_n, proc_n, density_n, next_term_raw }
    }
}

struct GraspTerms {
    offsets: Vec<usize>,
    terms: Vec<ScoreTerms>,
}

impl GraspTerms {
    fn new(pre: &Pre) -> Self {
        let mut offsets = Vec::with_capacity(pre.product_ops.len());
        let mut terms = Vec::with_capacity(pre.product_ops.iter().map(|ops| ops.len()).sum());
        for (product, ops) in pre.product_ops.iter().enumerate() {
            offsets.push(terms.len());
            for (op_idx, op) in ops.iter().enumerate() {
                terms.push(ScoreTerms::new(pre, product, op_idx, ops.len() - op_idx, op.pt));
            }
        }
        Self { offsets, terms }
    }
}

fn strict_early(pre: &Pre, order: &[usize]) -> Result<(Solution, u32, Vec<(Solution, u32)>)> {
    let mut rank = vec![0usize; order.len()];
    for (pos, &j) in order.iter().enumerate() {
        rank[j] = pos;
    }
    let (sol, mk) = strict_simulate(pre, &rank)?;
    Ok((sol, mk, Vec::new()))
}

fn score_candidate(
    pre: &Pre,
    prepared: &GraspTerms,
    rule: Rule,
    job: usize,
    product: usize,
    op_idx: usize,
    time: u32,
    best_end: u32,
    progress: f64,
    job_bias: f64,
    dynamic_load: f64,
    jitter: f64,
) -> f64 {
    let ScoreTerms { rem_min, rem_bn, rem_min_n, ops_n, proc_n, density_n, next_term_raw } =
        prepared.terms[prepared.offsets[product] + op_idx];
    let end_n = (best_end as f64) / pre.time_scale;
    let reg_n = pre.regret_n;
    let next_w_base = 0.12 + progress * progress * 0.28;
    let flow_term = FLOW_PREF_WEIGHT * pre.job_flow_pref[job] * (0.65 + 0.70 * (1.0 - progress));

    match rule {
        Rule::BnHeavy => {
            let bn_w = 0.90 * pre.bn_focus;
            let end_w = 0.65 + 0.70 * progress;
            let reg_w = (0.60 + 0.25 * (1.0 - progress)) * 0.85;
            let next_term = next_w_base * 0.55 * next_term_raw;
            (0.95 * rem_min_n)
                + (bn_w * rem_bn / pre.max_job_bn)
                + (0.10 * ops_n)
                + (reg_w * 2.2) * reg_n
                + 0.18
                + next_term
                - end_w * end_n
                - 0.18 * proc_n
                + 0.60 * job_bias
                + flow_term
                + jitter
        }
        Rule::MostWork => {
            let next_term = next_w_base * 0.25 * next_term_raw;
            (1.00 * rem_min) / pre.max_job_work + (0.12 * ops_n) + 0.18 + next_term - (0.62 * end_n)
                + (0.45 * job_bias)
                + flow_term
                + jitter
        }
        Rule::EndTight => {
            let end_w = 1.10 + 1.00 * progress;
            let cp_w = 1.15;
            let reg_w = (0.55 + 0.20 * (1.0 - progress)) * 0.85;
            let next_term = next_w_base * 0.45 * next_term_raw;
            (cp_w * rem_min_n) + 0.08 * ops_n + 0.18 + (reg_w * 2.2) * reg_n + next_term
                - end_w * end_n
                - 0.22 * proc_n
                + 0.55 * job_bias
                + flow_term
                + jitter
        }
        Rule::ShortestProc => {
            let next_term = next_w_base * 0.20 * next_term_raw;
            (-1.00 * proc_n) + (0.25 * rem_min_n) + 0.12 + next_term - (0.20 * end_n)
                + (0.25 * job_bias)
                + flow_term
                + jitter
        }
        Rule::LeastFlex => {
            let next_term = next_w_base * 0.20 * next_term_raw;
            1.00 + (0.28 * rem_min_n) + 0.22 + next_term - (0.55 * end_n)
                + (0.35 * job_bias)
                + flow_term
                + jitter
        }
        Rule::CriticalPath => {
            let next_term = next_w_base * 0.30 * next_term_raw;
            (1.03 * rem_min_n) + (0.10 * ops_n) + 0.24 + next_term - (0.70 * end_n)
                + (0.45 * job_bias)
                + flow_term
                + jitter
        }
        Rule::Regret => {
            let next_term = next_w_base * 0.25 * next_term_raw;
            (1.05 * reg_n) + (0.55 * rem_min_n) + 0.22 + next_term - (0.68 * end_n)
                + (0.35 * job_bias)
                + flow_term
                + jitter
        }
        Rule::EarliestStart => {
            let start_n = (time as f64) / pre.time_scale;
            let next_term = next_w_base * 0.20 * next_term_raw;
            -(1.20 * start_n) + (0.40 * rem_min_n) + 0.15 + next_term - (0.30 * proc_n)
                + (0.30 * job_bias)
                + flow_term
                + jitter
        }
        Rule::MachineBalance => {
            let load_n = dynamic_load / pre.avg_machine_load;
            let next_term = next_w_base * 0.20 * next_term_raw;
            -(0.80 * load_n) + (0.50 * rem_min_n) + 0.25 + next_term - (0.45 * end_n)
                + (0.35 * job_bias)
                + flow_term
                + jitter
        }
        Rule::SlackRatio => {
            let time_to_horizon = (pre.horizon - time as f64).max(1.0);
            let cr = (rem_min / time_to_horizon).clamp(0.0, 4.0);
            let next_term = next_w_base * 0.25 * next_term_raw;
            (1.10 * cr) + (0.35 * rem_min_n) + 0.20 + next_term - (0.55 * end_n)
                + (0.40 * job_bias)
                + flow_term
                + jitter
        }
        Rule::BackwardCritical => {
            let bn_suf = rem_bn / pre.max_job_bn;
            let next_term = next_w_base * 0.30 * next_term_raw;
            (1.15 * bn_suf) + (0.45 * density_n) + 0.20 + next_term - (0.60 * end_n)
                + (0.40 * job_bias)
                + flow_term
                + jitter
        }
        Rule::WeightedCompletion => {
            let work_n = rem_min / pre.max_job_work;
            let wspt = if best_end > 0 {
                work_n / (best_end as f64 / pre.time_scale).max(0.01)
            } else {
                work_n
            };
            let next_term = next_w_base * 0.20 * next_term_raw;
            (1.20 * wspt) + (0.30 * rem_min_n) + 0.15 + next_term - (0.40 * end_n)
                + (0.35 * job_bias)
                + flow_term
                + jitter
        }
    }
}

#[inline]
fn choose_from_top_weighted(rng: &mut SmallRng, top: &[Cand]) -> Cand {
    let n = top.len();
    if n <= 1 {
        return top[0];
    }
    if n == 2 {
        return top[rng.gen_range(0..2)];
    }
    let b1 = n / 3;
    let b2 = (2 * n) / 3;
    let mut ranges: [(usize, usize); 3] = [(0, b1), (b1, b2), (b2, n)];
    let mut cnt = 0usize;
    for i in 0..3 {
        if ranges[i].0 < ranges[i].1 {
            ranges[cnt] = ranges[i];
            cnt += 1;
        }
    }
    let (s, e) = ranges[rng.gen_range(0..cnt)];
    top[s + rng.gen_range(0..(e - s))]
}

fn construct_solution_conflict(
    pre: &Pre,
    prepared: &GraspTerms,
    rule: Rule,
    k: usize,
    target_mk: u32,
    rng: &mut SmallRng,
    boost_strength: f64,
    job_bias: Option<&[f64]>,
) -> Result<(Solution, u32)> {
    let num_jobs = pre.num_jobs;
    let num_machines = pre.num_machines;
    if num_jobs > 64 {
        return Err(anyhow!("at most 64 jobs"));
    }
    let mut job_next_op = vec![0usize; num_jobs];
    let mut job_ready_time = vec![0u32; num_jobs];
    let mut machine_avail = vec![0u32; num_machines];
    let mut machine_load = pre.machine_load0.clone();
    let mut job_schedule: Vec<Vec<(usize, u32)>> = pre
        .job_ops_len
        .iter()
        .map(|&len| Vec::with_capacity(len))
        .collect();
    let mut remaining_ops = pre.total_ops;
    let mut time = 0u32;
    let mut demand: Vec<u16> = vec![0u16; num_machines];
    let cap_per_machine = if k == 0 { 12usize } else { (k + 6).min(12) };
    let raw_capacity = cap_per_machine + 1;
    let mut raw_by_machine: Vec<Vec<RawCand>> = (0..num_machines)
        .map(|_| Vec::with_capacity(raw_capacity)).collect();
    let mut reusable_top: Vec<Cand> = if k > 0 {
        Vec::with_capacity(k + 1)
    } else {
        Vec::new()
    };
    let mut idle_machines: Vec<usize> = Vec::with_capacity(num_machines);
    let mut future_jobs: BinaryHeap<Reverse<(u32, usize)>> = BinaryHeap::new();
    let mut ready_on: Vec<u64> = vec![0u64; num_machines];
    let mut cand_list: Vec<usize> = Vec::with_capacity(num_jobs);
    let regc = pre.regret_n.clamp(0.0, 4.5);

    for job in 0..num_jobs {
        if pre.job_ops_len[job] > 0 {
            ready_on[pre.product_ops[pre.job_products[job]][0].machine] |= 1u64 << job;
        }
    }

    while remaining_ops > 0 {
        while let Some(Reverse((release, job))) = future_jobs.peek().copied() {
            if release > time {
                break;
            }
            future_jobs.pop();
            if job_next_op[job] < pre.job_ops_len[job] && job_ready_time[job] == release {
                ready_on[pre.product_ops[pre.job_products[job]][job_next_op[job]].machine] |= 1u64 << job;
            }
        }

        idle_machines.clear();
        for m in 0..num_machines {
            if machine_avail[m] <= time {
                idle_machines.push(m);
            }
        }
        loop {
            if idle_machines.is_empty() {
                break;
            }
            for &m in &idle_machines {
                demand[m] = 0;
                raw_by_machine[m].clear();
            }
            let progress = 1.0 - (remaining_ops as f64) / (pre.total_ops as f64).max(1.0);

            let mut cm = 0u64;
            for &m in &idle_machines {
                cm |= ready_on[m];
            }
            cand_list.clear();
            while cm != 0 {
                cand_list.push(cm.trailing_zeros() as usize);
                cm &= cm.wrapping_sub(1);
            }
            for &job in cand_list.iter() {
                let op_idx = job_next_op[job];
                let product = pre.job_products[job];
                let op = pre.product_ops[product][op_idx];
                let m = op.machine;
                let best_end = time.saturating_add(op.pt);
                let jb = job_bias.map(|v| v[job]).unwrap_or(0.0);
                let rem_min = pre.product_suf_min[product][op_idx] as f64;
                let excess = (best_end as f64 + rem_min - target_mk as f64).max(0.0);
                let cp_pen = (excess / pre.avg_op_min).clamp(0.0, 8.0);
                demand[m] = demand[m].saturating_add(1);
                let jitter = if k > 0 { rng.gen::<f64>() * 1e-9 } else { 0.0 };
                let base = score_candidate(
                    pre,
                    prepared,
                    rule,
                    job,
                    product,
                    op_idx,
                    time,
                    best_end,
                    progress,
                    jb,
                    machine_load[m],
                    jitter,
                );
                push_top_k_by(
                    &mut raw_by_machine[m],
                    RawCand {
                        job,
                        machine: m,
                        pt: op.pt,
                        base_score: base,
                        rigidity: cp_pen,
                    },
                    cap_per_machine,
                    |c| c.base_score,
                );
            }

            let denom = (idle_machines.len() as f64).max(1.0);
            let mut best: Option<Cand> = None;
            let top = &mut reusable_top;
            top.clear();
            for &m in &idle_machines {
                let dem = demand[m] as f64;
                if dem <= 0.0 || raw_by_machine[m].is_empty() {
                    continue;
                }
                let dem_n = ((dem - 1.0) / denom).clamp(0.0, 2.5);
                for rc in &raw_by_machine[m] {
                    let cp = rc.rigidity.clamp(0.0, 8.0);
                    let boost = CONFLICT_GAIN * dem_n * (0.85 * regc + 0.35 * cp) * boost_strength;
                    let c = Cand {
                        job: rc.job,
                        machine: rc.machine,
                        pt: rc.pt,
                        score: rc.base_score + boost,
                    };
                    if k == 0 {
                        if best.map_or(true, |bb| c.score > bb.score) {
                            best = Some(c);
                        }
                    } else {
                        push_top_k_by(top, c, k, |x| x.score);
                    }
                }
            }

            let chosen = if k == 0 {
                match best {
                    Some(c) => c,
                    None => break,
                }
            } else {
                if top.is_empty() {
                    break;
                }
                choose_from_top_weighted(rng, top)
            };

            let job = chosen.job;
            let machine = chosen.machine;
            let pt = chosen.pt;
            let product = pre.job_products[job];
            ready_on[machine] &= !(1u64 << job);
            let end_time = time.saturating_add(pt);
            job_schedule[job].push((machine, time));
            job_next_op[job] += 1;
            job_ready_time[job] = end_time;
            machine_avail[machine] = end_time;
            if end_time > time {
                if let Ok(pos_m) = idle_machines.binary_search(&machine) {
                    idle_machines.remove(pos_m);
                }
            }
            remaining_ops -= 1;
            let delta = pt as f64;
            if delta > 0.0 {
                let v = machine_load[machine] - delta;
                machine_load[machine] = if v > 0.0 { v } else { 0.0 };
            }
            if job_next_op[job] < pre.job_ops_len[job] {
                if end_time <= time {
                    ready_on[pre.product_ops[product][job_next_op[job]].machine] |= 1u64 << job;
                } else {
                    future_jobs.push(Reverse((end_time, job)));
                }
            }
            if remaining_ops == 0 {
                break;
            }
        }
        if remaining_ops == 0 {
            break;
        }
        let mut next_time: Option<u32> = None;
        for &t in &machine_avail {
            if t > time {
                next_time = Some(next_time.map_or(t, |b| b.min(t)));
            }
        }
        if let Some(Reverse((t, _))) = future_jobs.peek().copied() {
            if t > time {
                next_time = Some(next_time.map_or(t, |b| b.min(t)));
            }
        }
        time = next_time.ok_or_else(|| anyhow!("Stalled: no next event"))?;
    }
    let mk = machine_avail.into_iter().max().unwrap_or(0);
    Ok((Solution { job_schedule }, mk))
}

fn job_bias_from_solution(pre: &Pre, sol: &Solution) -> Option<Vec<f64>> {
    let ds = build_disj_from_solution(pre, sol).ok()?;
    let mut buf = EvalBuf::new(ds.n);
    let (_, mk_node) = eval_disj(&ds, &mut buf)?;
    let mut job_bias = vec![0.0f64; pre.num_jobs];
    let mut u = mk_node;
    while u != NONE {
        job_bias[ds.node_job[u]] += ds.node_pt[u] as f64;
        u = buf.best_pred[u];
    }
    let max_bias = job_bias.iter().cloned().fold(0.0f64, f64::max);
    if max_bias > 0.0 {
        let scale = 5.0 / max_bias;
        for b in &mut job_bias {
            *b *= scale;
        }
    }
    Some(job_bias)
}

fn job_bias_from_eval(pre: &Pre, ds: &DisjSchedule, buf: &EvalBuf, mk_node: usize) -> Vec<f64> {
    let mut job_bias = vec![0.0f64; pre.num_jobs];
    let mut u = mk_node;
    while u != NONE {
        job_bias[ds.node_job[u]] += ds.node_pt[u] as f64;
        u = buf.best_pred[u];
    }
    let max_bias = job_bias.iter().cloned().fold(0.0f64, f64::max);
    if max_bias > 0.0 {
        let scale = 5.0 / max_bias;
        for b in &mut job_bias {
            *b *= scale;
        }
    }
    job_bias
}

fn signature(s: &Solution, ksig: usize) -> Vec<usize> {
    let mut best: Vec<(u32, usize)> = Vec::with_capacity(ksig);
    for j in 0..s.job_schedule.len() {
        let t = s.job_schedule[j].first().map(|x| x.1).unwrap_or(u32::MAX);
        let mut pos = best.len();
        while pos > 0 {
            let (bt, bj) = best[pos - 1];
            if bt < t || (bt == t && bj < j) {
                break;
            }
            pos -= 1;
        }
        if pos >= ksig {
            continue;
        }
        best.insert(pos, (t, j));
        if best.len() > ksig {
            best.pop();
        }
    }
    best.into_iter().map(|(_, j)| j).collect()
}

fn similarity(a: &[usize], b: &[usize]) -> usize {
    a.iter().zip(b.iter()).filter(|(x, y)| x == y).count()
}

fn push_top_solutions(top: &mut Vec<(Solution, u32)>, sol: &Solution, mk: u32, cap: usize) {
    if cap == 0 {
        return;
    }
    let ksig = cap.min(sol.job_schedule.len().max(1));
    let sig_new = signature(sol, ksig);
    let sigs: Vec<Vec<usize>> = top.iter().map(|(s2, _)| signature(s2, ksig)).collect();
    let mut best_sim = 0usize;
    let mut best_idx = NONE;
    for (i, sig2) in sigs.iter().enumerate() {
        let sim = similarity(&sig_new, sig2);
        if sim > best_sim {
            best_sim = sim;
            best_idx = i;
        }
    }
    if best_idx != NONE && best_sim >= ksig {
        if mk < top[best_idx].1 {
            top[best_idx] = (sol.clone(), mk);
        }
        return;
    }
    if top.len() < cap {
        top.push((sol.clone(), mk));
        return;
    }
    let mut crowd_max: Vec<usize> = vec![0usize; top.len()];
    for i in 0..top.len() {
        for j in (i + 1)..top.len() {
            let sim = similarity(&sigs[i], &sigs[j]);
            crowd_max[i] = crowd_max[i].max(sim);
            crowd_max[j] = crowd_max[j].max(sim);
        }
    }
    let mut evict_idx = 0usize;
    let mut evict_crowd = crowd_max[0];
    for i in 1..top.len() {
        let crowd = crowd_max[i];
        if crowd > evict_crowd || (crowd == evict_crowd && top[i].1 > top[evict_idx].1) {
            evict_crowd = crowd;
            evict_idx = i;
        }
    }
    let new_crowd = sigs
        .iter()
        .map(|sig| similarity(&sig_new, sig))
        .max()
        .unwrap_or(0);
    if new_crowd < evict_crowd || (new_crowd <= evict_crowd + 1 && mk < top[evict_idx].1) {
        top[evict_idx] = (sol.clone(), mk);
    }
}

fn pick_diverse(top: &[(Solution, u32)], cap: usize, ksig: usize) -> Vec<usize> {
    let sigs: Vec<Vec<usize>> = top.iter().map(|(s, _)| signature(s, ksig)).collect();
    let mut picked: Vec<usize> = Vec::with_capacity(cap);
    let mut first = 0usize;
    for i in 1..top.len() {
        if top[i].1 < top[first].1 {
            first = i;
        }
    }
    picked.push(first);
    while picked.len() < cap {
        let mut best_i = NONE;
        let mut best_max_sim = usize::MAX;
        let mut best_mk = u32::MAX;
        for i in 0..top.len() {
            if picked.iter().any(|&p| p == i) {
                continue;
            }
            let max_sim = picked
                .iter()
                .map(|&p| similarity(&sigs[i], &sigs[p]))
                .max()
                .unwrap_or(0);
            let mk_i = top[i].1;
            if max_sim < best_max_sim || (max_sim == best_max_sim && mk_i < best_mk) {
                best_max_sim = max_sim;
                best_mk = mk_i;
                best_i = i;
            }
        }
        if best_i == NONE {
            break;
        }
        picked.push(best_i);
    }
    picked
}

struct Incumbent<'a> {
    sol: Solution,
    mk: u32,
    save: &'a dyn Fn(&Solution) -> Result<()>,
}

impl Incumbent<'_> {
    fn offer_le(&mut self, sol: &Solution, mk: u32) -> Result<()> {
        if mk <= self.mk {
            self.mk = mk;
            self.sol = sol.clone();
            (self.save)(&self.sol)?;
        }
        Ok(())
    }

    fn offer_lt(&mut self, sol: &Solution, mk: u32) -> Result<()> {
        if mk < self.mk {
            self.mk = mk;
            self.sol = sol.clone();
            (self.save)(&self.sol)?;
        }
        Ok(())
    }
}

fn distinct_orders(starts: Vec<Vec<usize>>, n: usize, cap: usize) -> Vec<Vec<usize>> {
    let mut uniq: Vec<Vec<usize>> = Vec::new();
    for ord in starts {
        if ord.len() == n && !uniq.iter().any(|u| *u == ord) {
            uniq.push(ord);
        }
        if uniq.len() >= cap {
            break;
        }
    }
    uniq
}

fn descent_starts(top: &[(Solution, u32)], seeds: Vec<(Solution, u32)>, cap: usize) -> Vec<(Solution, u32)> {
    let mut by_mk: Vec<usize> = (0..top.len()).collect();
    by_mk.sort_by_key(|&i| (top[i].1, i));
    let mut starts: Vec<(Solution, u32)> = Vec::with_capacity(cap);
    if let Some(&i) = by_mk.first() {
        starts.push(top[i].clone());
    }
    starts.extend(seeds);
    for &i in by_mk.iter().skip(1) {
        if starts.len() >= cap {
            break;
        }
        starts.push(top[i].clone());
    }
    starts.truncate(cap);
    starts
}

fn solve(challenge: &Challenge, save_solution: &dyn Fn(&Solution) -> Result<()>, pre: &Pre) -> Result<()> {
    let n = pre.num_jobs;
    let nm = pre.num_machines;
    let (greedy_sol, greedy_mk) = greedy_baseline(pre)?;
    save_solution(&greedy_sol)?;
    let mut inc = Incumbent {
        sol: greedy_sol,
        mk: greedy_mk,
        save: save_solution,
    };
    let mut top_solutions: Vec<(Solution, u32)> = Vec::new();
    push_top_solutions(&mut top_solutions, &inc.sol, inc.mk, 5);

    let common = pre.route.as_ref().zip(pre.pt_by_job.as_ref());
    let unique = common.map_or(false, |(route, _)| route_is_unique(route, nm));
    let mut strict_sol: Option<(Solution, u32)> = None;
    let mut descent_seeds: Vec<(Solution, u32)> = Vec::new();

    if let Some((route, pt)) = common {
        if let Ok((sol, mk, seeds)) = strict_best_by_order_search(pre, &challenge.seed, route, pt) {
            inc.offer_le(&sol, mk)?;
            if mk <= inc.mk {
                push_top_solutions(&mut top_solutions, &sol, mk, 5);
            }
            strict_sol = Some((sol, mk));
            descent_seeds = seeds;
        }

        if !unique {
        } else if let Ok(neh_seq) = neh_best_sequence(route, pt, n, nm) {
            let perm_sol = build_perm_solution_from_seq(&neh_seq, route, pt, n, nm);
            if let Ok(mk) = challenge.evaluate_makespan(&perm_sol) {
                inc.offer_le(&perm_sol, mk)?;
                push_top_solutions(&mut top_solutions, &perm_sol, mk, 5);
            }
            let mut rank = vec![n; n];
            for (pos, &j) in neh_seq.iter().enumerate() {
                rank[j] = pos;
            }
            if let Ok((ssol, _)) = strict_simulate(pre, &rank) {
                if let Ok(mk) = challenge.evaluate_makespan(&ssol) {
                    inc.offer_le(&ssol, mk)?;
                    push_top_solutions(&mut top_solutions, &ssol, mk, 5);
                    descent_seeds.insert(0, (ssol.clone(), mk));
                }
            }
            if unique {
                let mut starts: Vec<Vec<usize>> = vec![neh_seq.clone()];
                if let Some((s, _)) = &strict_sol {
                    starts.push(order_from_solution_first_op_start(s, n));
                }
                starts.push(order_from_solution_first_op_start(&inc.sol, n));
                let uniq = distinct_orders(starts, n, 3);
                let mut seed = challenge.seed;
                seed[0] ^= 0x6B;
                let mut rng = SmallRng::from_seed(seed);
                let per = (2200 / uniq.len().max(1)).max(600);
                let m = route.len();
                let mut comp = vec![0u32; m];
                let mut best_ig_seq = neh_seq;
                let mut best_ig_mk = flow_makespan(&best_ig_seq, pt, &mut comp);
                for start_seq in uniq.iter() {
                    let cand_seq = iterated_greedy_search(start_seq, pt, per, 4, &mut rng);
                    let mk = flow_makespan(&cand_seq, pt, &mut comp);
                    if mk < best_ig_mk {
                        best_ig_mk = mk;
                        best_ig_seq = cand_seq;
                    }
                }
                let ig_perm_sol = build_perm_solution_from_seq(&best_ig_seq, route, pt, n, nm);
                if let Ok(mk) = challenge.evaluate_makespan(&ig_perm_sol) {
                    inc.offer_le(&ig_perm_sol, mk)?;
                    push_top_solutions(&mut top_solutions, &ig_perm_sol, mk, 5);
                }
            }
        }

        if !unique {
            grasp(pre, challenge, &mut inc, &mut top_solutions)?;
        }
    }

    if !unique {
        let perturb_cycles = (pre.total_ops / 160).clamp(1, 10);
        for (s0, _) in descent_starts(&top_solutions, descent_seeds, 3) {
            if let Ok(Some((sol2, mk2))) = critical_block_local_search(pre, &challenge.seed, &s0, perturb_cycles) {
                inc.offer_lt(&sol2, mk2)?;
                push_top_solutions(&mut top_solutions, &sol2, mk2, 15);
            }
        }
    } else if let Some((route, pt)) = common {
        perm_iterated_greedy(challenge, pre, route, pt, &mut inc, &top_solutions);
    }
    Ok(())
}

fn grasp(
    pre: &Pre,
    challenge: &Challenge,
    inc: &mut Incumbent<'_>,
    top_solutions: &mut Vec<(Solution, u32)>,
) -> Result<()> {
    let mut seed = challenge.seed;
    seed[0] ^= 0xF1;
    let mut rng = SmallRng::from_seed(seed);
    let mut adaptive_boost = AdaptiveBoost::new();
    let nr = GRASP_RULES.len();
    let mut attempts: Vec<u32> = vec![0u32; nr];
    let mut improves: Vec<u32> = vec![0u32; nr];
    let mut delta_sum: Vec<u64> = vec![0u64; nr];
    let mut total_attempts: u32 = 0;
    let mut job_bias: Option<Vec<f64>> = None;
    let prepared = GraspTerms::new(pre);
    let reuse_bias = pre.product_ops.iter().all(|ops| ops.iter().all(|op| op.pt > 0));
    let num_restarts = 40usize;
    for r in 0..num_restarts {
        let do_test = (r % 45 == 0) && r > 0;
        let untried: Vec<usize> = (0..nr).filter(|&i| attempts[i] == 0).collect();
        let ridx = if !untried.is_empty() {
            untried[rng.gen_range(0..untried.len())]
        } else {
            let mut best_i = 0usize;
            let mut best_score = 0u64;
            let mut best_succ = 0u32;
            for i in 0..nr {
                let a = attempts[i].max(1) as u64;
                let score = (delta_sum[i] / a).saturating_add((total_attempts as u64) / a);
                if score > best_score || (score == best_score && improves[i] > best_succ) {
                    best_score = score;
                    best_succ = improves[i];
                    best_i = i;
                } else if score == best_score && improves[i] == best_succ && (rng.gen::<u32>() & 1) == 0 {
                    best_i = i;
                }
            }
            best_i
        };
        let rule = GRASP_RULES[ridx];
        let k = if r < nr { 0 } else { rng.gen_range(2..=5) };
        attempts[ridx] = attempts[ridx].saturating_add(1);
        total_attempts = total_attempts.saturating_add(1);

        let prev_best = inc.mk;
        let target = inc.mk.saturating_add(inc.mk / 20);
        let Ok((mut sol, mut mk)) = construct_solution_conflict(
            pre,
            &prepared,
            rule,
            k,
            target,
            &mut rng,
            adaptive_boost.boost_strength,
            job_bias.as_deref(),
        ) else {
            continue;
        };
        let mut evaluated_bias = None;
        if mk <= target {
            if let Ok(mut ds) = build_disj_from_solution(pre, &sol) {
                let mut buf = EvalBuf::new(ds.n);
                if let Some(initial) = eval_disj(&ds, &mut buf) {
                    if reuse_bias {
                        evaluated_bias = Some(job_bias_from_eval(pre, &ds, &buf, initial.1));
                    }
                    let mut crit = vec![false; ds.n];
                    let mut cur_eval = initial;
                    if descent_phase(&mut ds, &mut buf, &mut crit, &mut cur_eval, 1, 20) {
                        if let Some((new_mk, mk_node)) = eval_disj(&ds, &mut buf) {
                            if new_mk < mk {
                                sol = disj_to_solution(pre, &ds, &buf.start);
                                mk = new_mk;
                                if reuse_bias {
                                    evaluated_bias = Some(job_bias_from_eval(pre, &ds, &buf, mk_node));
                                }
                            }
                        }
                    }
                }
            }
        }
        if mk < prev_best {
            improves[ridx] = improves[ridx].saturating_add(1);
            delta_sum[ridx] = delta_sum[ridx].saturating_add((prev_best - mk) as u64);
        }
        inc.offer_lt(&sol, mk)?;
        push_top_solutions(top_solutions, &sol, mk, 15);
        if mk <= inc.mk.saturating_mul(11) / 10 {
            let bias = evaluated_bias.or_else(|| job_bias_from_solution(pre, &sol));
            if let Some(bias) = bias {
                job_bias = Some(bias);
            }
        }
        if do_test {
            let target = inc.mk.saturating_add(inc.mk / 20);
            if let Ok((_, mk_no_boost)) =
                construct_solution_conflict(
                    pre, &prepared, rule, k, target, &mut rng, 0.0, job_bias.as_deref(),
                )
            {
                adaptive_boost.update_from_test(mk, mk_no_boost);
            }
        }
    }
    Ok(())
}

fn perm_iterated_greedy(
    challenge: &Challenge,
    pre: &Pre,
    route: &[usize],
    pt: &[Vec<u32>],
    inc: &mut Incumbent<'_>,
    top_solutions: &[(Solution, u32)],
) {
    if pt.is_empty() || top_solutions.is_empty() {
        return;
    }
    let n = pre.num_jobs;
    let nm = pre.num_machines;
    let mut seed = challenge.seed;
    seed[0] ^= 0xD4;
    let mut rng = SmallRng::from_seed(seed);
    let m = route.len();
    let mut comp = vec![0u32; m];
    let initial_best_mk = inc.mk;
    let seed_cap = top_solutions.len().min(5);
    let picked = pick_diverse(top_solutions, seed_cap, seed_cap.min(n.max(1)));

    let mut best_ig_seq = order_from_solution_first_op_start(&inc.sol, n);
    let mut best_ig_mk = inc.mk;
    let mut stagnation = 0usize;
    let mut perturbation_attempts = 0usize;
    let perturb_max = 3usize;
    for &i in &picked {
        let perturb_mode = stagnation >= 2 && perturbation_attempts < perturb_max && best_ig_seq.len() == n;
        let start_ord = if perturb_mode {
            let ratio = (initial_best_mk - best_ig_mk) as f64 / initial_best_mk.max(1) as f64;
            let d_perturb = ((n as f64 * (0.08 - 0.05 * ratio)).max(2.0).min(6.0)) as usize;
            let mut seq = best_ig_seq.clone();
            let mut indices: Vec<usize> = (0..seq.len()).collect();
            indices.shuffle(&mut rng);
            let removed: Vec<usize> = indices.iter().take(d_perturb).map(|&idx| seq[idx]).collect();
            let mut to_remove: Vec<usize> = indices.iter().take(d_perturb).cloned().collect();
            to_remove.sort_unstable_by(|a, b| b.cmp(a));
            for idx in to_remove {
                seq.remove(idx);
            }
            for job in removed {
                let pos = rng.gen_range(0..=seq.len());
                seq.insert(pos, job);
            }
            seq
        } else {
            order_from_solution_first_op_start(&top_solutions[i].0, n)
        };
        if start_ord.len() != n {
            continue;
        }
        let cand_seq = iterated_greedy_search(&start_ord, pt, 320, 4, &mut rng);
        let mk = flow_makespan(&cand_seq, pt, &mut comp);
        if mk < best_ig_mk {
            best_ig_mk = mk;
            if mk < inc.mk {
                inc.mk = mk;
                inc.sol = build_perm_solution_from_seq(&cand_seq, route, pt, n, nm);
                let _ = (inc.save)(&inc.sol);
            }
            best_ig_seq = cand_seq;
            stagnation = 0;
        } else {
            stagnation += 1;
            if perturb_mode {
                perturbation_attempts += 1;
                if perturbation_attempts >= perturb_max {
                    stagnation = 0;
                }
            }
        }
    }
}

pub fn solve_challenge(challenge: &Challenge, save_solution: &dyn Fn(&Solution) -> Result<()>) -> Result<()> {
    let pre = build_pre(challenge)?;
    solve(challenge, save_solution, &pre)
}
}
mod gate_floor {
use anyhow::Result;
use rand::seq::SliceRandom;
use rand::{rngs::SmallRng, Rng, SeedableRng};
use tig_challenges::job_scheduling::*;
use super::Pre;

pub(super) fn gate_dispatch(
    pre: &Pre,
    rule: u8,
    random_top_k: usize,
    rng: Option<&mut SmallRng>,
) -> Option<Solution> {
    let nj = pre.num_jobs;
    let nm = pre.num_machines;
    let mut job_next = vec![0usize; nj];
    let mut job_ready = vec![0u32; nj];
    let mut mach_avail = vec![0u32; nm];
    let mut job_schedule: Vec<Vec<(usize, u32)>> =
        pre.job_nops.iter().map(|&k| Vec::with_capacity(k)).collect();

    let op_w = |j: usize, oi: usize| -> f64 { pre.op_w[pre.job_off[j] + oi] };
    let mut rem_work: Vec<f64> = (0..nj)
        .map(|j| (0..pre.job_nops[j]).map(|oi| op_w(j, oi)).sum())
        .collect();

    let mut remaining: usize = pre.job_nops.iter().sum();
    let mut time = 0u32;
    let eps = 1e-9f64;
    let use_random = random_top_k > 1 && rng.is_some();
    let mut rng = rng;
    let mut cands: Vec<(f64, u32, u32, usize, usize)> = Vec::new();
    let flat = pre.max_flex == 1 && pre.dur_pos;
    let mut bucket: Vec<Vec<usize>> = if flat { vec![Vec::new(); nm] } else { Vec::new() };

    while remaining > 0 {
        let mut machines: Vec<usize> = (0..nm).filter(|&m| mach_avail[m] <= time).collect();
        if use_random {
            machines.shuffle(rng.as_mut().unwrap());
        }
        if flat {
            for b in bucket.iter_mut() {
                b.clear();
            }
            for job in 0..nj {
                let oi = job_next[job];
                if oi < pre.job_nops[job] && job_ready[job] <= time {
                    let m = pre.job_ops[job][oi][0].0;
                    if m < nm {
                        bucket[m].push(job);
                    }
                }
            }
        }
        for &machine in machines.iter() {
            cands.clear();
            if flat {
                for &job in bucket[machine].iter() {
                    let oi = job_next[job];
                    let pt = pre.job_ops[job][oi][0].1;
                    let machine_end = time.max(mach_avail[machine]) + pt;
                    let pr = match rule {
                        0 => rem_work[job],
                        1 => (pre.job_nops[job] - oi) as f64,
                        2 => -1.0,
                        3 => -(pt as f64),
                        _ => pt as f64,
                    };
                    cands.push((pr, machine_end, pt, 1, job));
                }
            }
            for job in 0..(if flat { 0 } else { nj }) {
                let oi = job_next[job];
                if oi >= pre.job_nops[job] || job_ready[job] > time {
                    continue;
                }
                let op = &pre.job_ops[job][oi];
                let Some(&(_, pt)) = op.iter().find(|&&(m, _)| m == machine) else {
                    continue;
                };
                let mut earliest_end = u32::MAX;
                for &(m2, p2) in op.iter() {
                    let e = time.max(mach_avail[m2]) + p2;
                    if e < earliest_end {
                        earliest_end = e;
                    }
                }
                let machine_end = time.max(mach_avail[machine]) + pt;
                if machine_end != earliest_end {
                    continue;
                }
                let flex = op.len();
                let pr = match rule {
                    0 => rem_work[job],
                    1 => (pre.job_nops[job] - oi) as f64,
                    2 => -(flex as f64),
                    3 => -(pt as f64),
                    _ => pt as f64,
                };
                cands.push((pr, machine_end, pt, flex, job));
            }
            if cands.is_empty() {
                continue;
            }
            let chosen = if use_random {
                cands.sort_by(|a, b| {
                    b.0.partial_cmp(&a.0)
                        .unwrap()
                        .then(a.1.cmp(&b.1))
                        .then(a.2.cmp(&b.2))
                        .then(a.3.cmp(&b.3))
                        .then(a.4.cmp(&b.4))
                });
                let k = random_top_k.min(cands.len());
                cands[rng.as_mut().unwrap().gen_range(0..k)]
            } else {
                let mut best = cands[0];
                for &c in cands.iter().skip(1) {
                    let better = if c.0 > best.0 + eps {
                        true
                    } else if (c.0 - best.0).abs() <= eps {
                        (c.1, c.2, c.3, c.4) < (best.1, best.2, best.3, best.4)
                    } else {
                        false
                    };
                    if better {
                        best = c;
                    }
                }
                best
            };
            let (_, _, pt, _, job) = chosen;
            let oi = job_next[job];
            let start = time.max(mach_avail[machine]);
            let end = start + pt;
            job_schedule[job].push((machine, start));
            job_next[job] += 1;
            job_ready[job] = end;
            mach_avail[machine] = end;
            rem_work[job] -= op_w(job, oi);
            if rem_work[job] < 0.0 {
                rem_work[job] = 0.0;
            }
            remaining -= 1;
        }
        if remaining == 0 {
            break;
        }
        let mut next: Option<u32> = None;
        for &t in mach_avail.iter() {
            if t > time {
                next = Some(next.map_or(t, |b: u32| b.min(t)));
            }
        }
        for job in 0..nj {
            if job_next[job] < pre.job_nops[job] && job_ready[job] > time {
                let t = job_ready[job];
                next = Some(next.map_or(t, |b: u32| b.min(t)));
            }
        }
        time = next?;
    }
    Some(Solution { job_schedule })
}

pub fn gate_floor(pre: &Pre, seed: &[u8; 32], guarded: &dyn Fn(&Solution) -> Result<()>) -> Result<()> {
    for rule in 0..5u8 {
        if let Some(s) = gate_dispatch(pre, rule, 0, None) {
            guarded(&s)?;
        }
    }
    let mut rng = SmallRng::from_seed(*seed);
    for _ in 0..10 {
        let local_seed = rng.gen::<u64>();
        let rule = rng.gen_range(0..5usize) as u8;
        let top_k = rng.gen_range(2..=5usize);
        let mut local = SmallRng::seed_from_u64(local_seed);
        if let Some(s) = gate_dispatch(pre, rule, top_k, Some(&mut local)) {
            guarded(&s)?;
        }
    }
    Ok(())
}
}
#[path = "job_v3_hfs_construct.rs"]
mod hfs_construct;
mod hybrid_engine {
use anyhow::Result;
use tig_challenges::job_scheduling::*;

use rand::{rngs::SmallRng, SeedableRng};

extern "C" {
    #[allow(non_upper_case_globals)]
    static __fuel_remaining: u64;
}

#[inline(always)]
fn fuel_remaining() -> u64 {
    if super::halted() { 0 } else { unsafe { core::ptr::read_volatile(core::ptr::addr_of!(__fuel_remaining)) } }
}

const FUEL_STOP: u64 = 100_000_000;
const TABU_FUEL: u64 = 180_000_000_000;
const RESTART_AFTER: u32 = 75_000;
const STALL_FUEL: u64 = 40_000_000_000;

pub fn solve_challenge(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
) -> Result<()> {
    let pre = super::hfs_construct::preprocess::build_pre(challenge)?;
    let Some((best, best_mk, other)) = super::hfs_construct::stage::solve(challenge, save_solution, &pre)? else {
        return Ok(());
    };
    let left = fuel_remaining();
    let spend = TABU_FUEL.min(left.saturating_sub(FUEL_STOP));
    let fuel_floor = left.saturating_sub(spend);
    let (sol2, mk2) = run_incremental_tabu(challenge, save_solution, &best, best_mk, &other, fuel_floor)?;
    save_solution(if mk2 < best_mk { &sol2 } else { &best })?;
    let (b, bm) = if mk2 < best_mk { (sol2, mk2) } else { (best, best_mk) };
    let x = super::extend(bm);
    if x > 0.0 {
        let left = fuel_remaining();
        let spend = ((spend as f64 * x) as u64).min(left.saturating_sub(FUEL_STOP));
        let (sol3, mk3) = run_incremental_tabu(challenge, save_solution, &b, bm, &other, left.saturating_sub(spend))?;
        if mk3 < bm {
            save_solution(&sol3)?;
        }
    }
    Ok(())
}

fn run_incremental_tabu(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    seed_sol: &Solution,
    seed_mk: u32,
    other_sol: &Solution,
    fuel_floor: u64,
) -> Result<(Solution, u32)> {
    let md = model::Model::build(challenge);
    let mut g = graph::Graph::new(&md);
    if !g.load_schedule(&md, &seed_sol.job_schedule) {
        return Ok((seed_sol.clone(), seed_mk));
    }
    if g.evaluate().is_none() {
        return Ok((seed_sol.clone(), seed_mk));
    }
    let mut state0 = graph::GraphState::new(&md);
    g.snapshot(&mut state0);

    let mut two = false;
    let mut state1 = graph::GraphState::new(&md);
    let mut best1 = 0u32;
    if super::hfs_construct::stage::exact_solution_sig64(other_sol) != super::hfs_construct::stage::exact_solution_sig64(seed_sol)
        && g.load_schedule(&md, &other_sol.job_schedule)
    {
        if let Some(ms1) = g.evaluate() {
            g.snapshot(&mut state1);
            best1 = ms1;
            two = true;
        }
    }
    g.restore_from(&state0);
    let Some(best0) = g.evaluate() else {
        return Ok((seed_sol.clone(), seed_mk));
    };

    let mut champ_mk = seed_mk;
    let mut champ = seed_sol.clone();
    {
        let sol = Solution {
            job_schedule: g.to_schedule(&md),
        };
        if let Ok(mk) = challenge.evaluate_makespan(&sol) {
            if mk < champ_mk {
                champ_mk = mk;
                champ = sol.clone();
                save_solution(&sol)?;
            }
        }
    }
    if two {
        g.restore_from(&state1);
        if g.evaluate().is_some() {
            let sol = Solution {
                job_schedule: g.to_schedule(&md),
            };
            if let Ok(mk) = challenge.evaluate_makespan(&sol) {
                if mk < champ_mk {
                    champ_mk = mk;
                    champ = sol.clone();
                    save_solution(&sol)?;
                }
            }
        }
        g.restore_from(&state0);
        let _ = g.evaluate();
    }

    let before_cal = fuel_remaining();
    let _ = g.evaluate();
    let per_eval = before_cal.saturating_sub(fuel_remaining()).max(1);

    let mut flex_ops = 0usize;
    let mut flex_opts = 0usize;
    for o in 0..md.n_ops {
        let k = md.n_opts(o);
        if k > 1 {
            flex_ops += 1;
            flex_opts += k;
        }
    }
    let avg_flex = (flex_opts / flex_ops.max(1)).max(1);
    let assign_moves = (32 * 2 / avg_flex).max(4);

    let mut rng = SmallRng::from_seed(challenge.seed);
    let budget = tabu::Budget { floor: fuel_floor, stall: STALL_FUEL, last: std::cell::Cell::new(fuel_remaining()) };
    let mut on_improve = |gr: &graph::Graph, _ms: u32| -> bool {
        let sol = Solution {
            job_schedule: gr.to_schedule(&md),
        };
        match challenge.evaluate_makespan(&sol) {
            Ok(mk) if mk < champ_mk => {
                champ_mk = mk;
                champ = sol;
                budget.last.set(fuel_remaining());
                save_solution(&champ).is_ok()
            }
            _ => true,
        }
    };

    let mut states = [state0, state1];
    let mut bests = [best0, best1];
    if two {
        let cfg = tabu::TabuCfg {
            max_assign_moves: assign_moves,
            sterile_limit: 1,
            any_restart: true,
        };
        let mut cur = 0usize;
        loop {
            if budget.left() == 0 {
                break;
            }
            let (stopped, ms) = tabu::tabu_search(
                &md,
                &mut g,
                &mut states[cur],
                bests[cur],
                &cfg,
                &mut rng,
                &budget,
                per_eval,
                &mut on_improve,
            );
            bests[cur] = ms;
            if !stopped {
                break;
            }
            cur ^= 1;
            g.restore_from(&states[cur]);
            tabu::kick(&mut g, &states[cur], &mut rng);
        }
    } else {
        let cfg = tabu::TabuCfg {
            max_assign_moves: assign_moves,
            sterile_limit: 0,
            any_restart: false,
        };
        let (_stopped, _ms) = tabu::tabu_search(
            &md,
            &mut g,
            &mut states[0],
            bests[0],
            &cfg,
            &mut rng,
            &budget,
            per_eval,
            &mut on_improve,
        );
    }

    Ok((champ, champ_mk))
}

pub mod model {
use tig_challenges::job_scheduling::Challenge;

pub struct Model {
    pub n_jobs: usize,
    pub n_machines: usize,
    pub n_ops: usize,
    pub job_base: Vec<u32>,
    pub job_len: Vec<u32>,
    pub opt_lo: Vec<u32>,
    pub opt_hi: Vec<u32>,
    pub opts: Vec<(u32, u32)>,
}

impl Model {
    pub fn build(challenge: &Challenge) -> Model {
        let n_jobs = challenge.num_jobs;
        let n_machines = challenge.num_machines;

        let mut job_prod = Vec::with_capacity(n_jobs);
        for (product, count) in challenge.jobs_per_product.iter().enumerate() {
            for _ in 0..*count {
                job_prod.push(product);
            }
        }

        let prod_len: Vec<usize> = challenge
            .product_processing_times
            .iter()
            .map(|ops| ops.len())
            .collect();

        let mut prod_opts: Vec<Vec<Vec<(u32, u32)>>> = Vec::with_capacity(prod_len.len());
        for ops in challenge.product_processing_times.iter() {
            let mut per_pos = Vec::with_capacity(ops.len());
            for op in ops.iter() {
                let mut e: Vec<(u32, u32)> = op.iter().map(|(&m, &t)| (m as u32, t)).collect();
                e.sort_unstable();
                per_pos.push(e);
            }
            prod_opts.push(per_pos);
        }

        let mut job_base = Vec::with_capacity(n_jobs);
        let mut job_len = Vec::with_capacity(n_jobs);
        let mut n_ops = 0usize;
        let mut opt_lo = Vec::new();
        let mut opt_hi = Vec::new();
        let mut opts: Vec<(u32, u32)> = Vec::new();

        for j in 0..n_jobs {
            let p = job_prod[j];
            job_base.push(n_ops as u32);
            job_len.push(prod_len[p] as u32);
            for k in 0..prod_len[p] {
                n_ops += 1;
                opt_lo.push(opts.len() as u32);
                opts.extend_from_slice(&prod_opts[p][k]);
                opt_hi.push(opts.len() as u32);
            }
        }

        Model {
            n_jobs,
            n_machines,
            n_ops,
            job_base,
            job_len,
            opt_lo,
            opt_hi,
            opts,
        }
    }

    #[inline]
    pub fn dur_on(&self, o: usize, m: u32) -> Option<u32> {
        let lo = self.opt_lo[o] as usize;
        let hi = self.opt_hi[o] as usize;
        for i in lo..hi {
            if self.opts[i].0 == m {
                return Some(self.opts[i].1);
            }
        }
        None
    }

    #[inline]
    pub fn n_opts(&self, o: usize) -> usize {
        (self.opt_hi[o] - self.opt_lo[o]) as usize
    }
}
}

pub mod graph {
use super::model::Model;

pub const NONE: i32 = -1;

const R_HEAD: usize = 0;
const R_DUR: usize = 1;
const R_QEND: usize = 2;
const R_JN: usize = 3;
const R_JP: usize = 4;
const R_MN: usize = 5;
const R_MP: usize = 6;
const R_ORD: usize = 7;
const R_JN_ORD: usize = 8;
const R_MN_ORD: usize = 9;
const R_JP_ORD: usize = 10;
const R_MP_ORD: usize = 11;
const R_JN_S: usize = 12;
const R_JP_S: usize = 13;
const R_MN_S: usize = 14;
const R_MP_S: usize = 15;
const RNONE: u32 = u32::MAX;

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Rec([u32; 16]);

pub struct Graph {
    pub n_ops: usize,
    pub n_mach: usize,
    pub jnext: Vec<i32>,
    pub jprev: Vec<i32>,
    pub mach: Vec<u32>,
    pub dur: Vec<u32>,
    pub mseq: Vec<Vec<u32>>,
    pub mpos: Vec<u32>,

    indeg: Vec<u8>,
    indeg_full: Vec<u8>,
    topo: Vec<u32>,
    stack: Vec<u32>,
    pub head: Vec<u32>,
    pub qend: Vec<u32>,
    mnx: Vec<i32>,
    mpv: Vec<i32>,
    rec: Vec<Rec>,
    pub makespan: u32,

    ord: Vec<u32>,
    oat: Vec<u32>,
    markf: Vec<u32>,
    markb: Vec<u32>,
    pk_stamp: u32,
    pk_stk: Vec<u32>,
    pk_df: Vec<u32>,
    pk_db: Vec<u32>,
    pk_pool: Vec<u32>,
    seed: Vec<u32>,
    seed_n: usize,
    sdup: Vec<u32>,
    sstamp: u32,
    qseed: Vec<u32>,
    qseed_n: usize,
    qdup: Vec<u32>,
    qstamp: u32,
    dbits: Vec<u64>,
    mbase: Vec<u32>,
    critbits: Vec<u64>,
    cstamp: Vec<u32>,
    cstamp_cur: u32,
    cqueue: Vec<u32>,
    job_last: Vec<u32>,
    full: bool,
    full_q: bool,
    cyc: bool,
    pub chg: Vec<u32>,
    pub chg_n: usize,
    pub chg_full: bool,
}

impl Graph {
    pub fn new(md: &Model) -> Graph {
        let n = md.n_ops;
        let mut jnext = vec![NONE; n];
        let mut jprev = vec![NONE; n];
        for j in 0..md.n_jobs {
            let base = md.job_base[j] as usize;
            let len = md.job_len[j] as usize;
            for k in 0..len {
                let o = base + k;
                if k + 1 < len {
                    jnext[o] = (o + 1) as i32;
                }
                if k > 0 {
                    jprev[o] = (o - 1) as i32;
                }
            }
        }
        let mut job_last: Vec<u32> = Vec::with_capacity(md.n_jobs);
        for o in 0..n {
            if jnext[o] == NONE {
                job_last.push(o as u32);
            }
        }
        let mut indeg_full = vec![1u8; n];
        for o in 0..n {
            if jprev[o] != NONE {
                indeg_full[o] = 2;
            }
        }
        let sent = n as u32;
        let srank = (((n + 63) / 64) * 64) as u32;
        let mut rec: Vec<Rec> = Vec::with_capacity(n + 1);
        for o in 0..n {
            rec.push(Rec([
                0,
                0,
                0,
                jnext[o] as u32,
                jprev[o] as u32,
                RNONE,
                RNONE,
                0,
                0,
                srank,
                0,
                srank,
                if jnext[o] == NONE {
                    sent
                } else {
                    jnext[o] as u32
                },
                if jprev[o] == NONE {
                    sent
                } else {
                    jprev[o] as u32
                },
                sent,
                sent,
            ]));
        }
        rec.push(Rec([
            0, 0, 0, RNONE, RNONE, RNONE, RNONE, srank, srank, srank, srank, srank, sent, sent,
            sent, sent,
        ]));
        Graph {
            n_ops: n,
            n_mach: md.n_machines,
            jnext,
            jprev,
            mach: vec![0; n],
            dur: vec![0; n],
            mseq: vec![Vec::new(); md.n_machines],
            mpos: vec![0; n],
            indeg: vec![0; n],
            indeg_full,
            topo: vec![0; n],
            stack: vec![0; n],
            head: vec![0; n],
            qend: vec![0; n],
            mnx: vec![NONE; n],
            mpv: vec![NONE; n],
            rec,
            makespan: u32::MAX,
            ord: vec![0; n],
            oat: vec![0; n],
            markf: vec![0; n],
            markb: vec![0; n],
            pk_stamp: 1,
            pk_stk: vec![0; n + 1],
            pk_df: vec![0; n + 1],
            pk_db: vec![0; n + 1],
            pk_pool: vec![0; 2 * n + 2],
            seed: vec![0; n + 1],
            seed_n: 0,
            sdup: vec![0; n],
            sstamp: 1,
            qseed: vec![0; n + 1],
            qseed_n: 0,
            qdup: vec![0; n],
            qstamp: 1,
            dbits: vec![0; (n + 63) / 64 + 1],
            mbase: vec![0; md.n_machines + 1],
            critbits: vec![0; (n + 63) / 64],
            cstamp: vec![0; n],
            cstamp_cur: 0,
            cqueue: vec![0; n],
            job_last,
            full: true,
            full_q: true,
            cyc: false,
            chg: vec![0; 4 * n + 4],
            chg_n: 0,
            chg_full: true,
        }
    }

    #[inline(always)]
    fn sent_rank(&self) -> u32 {
        (((self.n_ops + 63) / 64) * 64) as u32
    }

    // SAFETY: accessor arguments come from machine sequences or non-NONE route links, hence o < n_ops.
    #[inline(always)]
    fn rec_rend(&self, o: usize) -> u32 {
        let r = unsafe { self.rec.get_unchecked(o) }.0;
        r[R_HEAD] + r[R_DUR]
    }
    #[inline(always)]
    fn rec_qend(&self, o: usize) -> u32 {
        unsafe { self.rec.get_unchecked(o) }.0[R_QEND]
    }
    #[inline(always)]
    fn rec_rp(&self, x: i32) -> u32 {
        if x == NONE {
            0
        } else {
            self.rec_rend(x as usize)
        }
    }
    #[inline(always)]
    fn rec_qp(&self, x: i32) -> u32 {
        if x == NONE {
            0
        } else {
            self.rec_qend(x as usize)
        }
    }
    #[inline(always)]
    pub fn ins_rend(&self, o: usize) -> u32 {
        self.rec_rend(o)
    }
    #[inline(always)]
    pub fn ins_qend(&self, o: usize) -> u32 {
        self.rec_qend(o)
    }
    #[inline(always)]
    pub fn ins_rp(&self, x: i32) -> u32 {
        self.rec_rp(x)
    }
    #[inline(always)]
    pub fn ins_qp(&self, x: i32) -> u32 {
        self.rec_qp(x)
    }

    #[inline]
    pub fn mnext(&self, o: usize) -> i32 {
        self.mnx[o]
    }

    #[inline]
    pub fn mprev(&self, o: usize) -> i32 {
        self.mpv[o]
    }

    pub fn load_schedule(&mut self, md: &Model, sched: &[Vec<(usize, u32)>]) -> bool {
        self.full = true;
        self.full_q = true;
        self.cyc = false;
        if sched.len() != md.n_jobs {
            return false;
        }
        for s in self.mseq.iter_mut() {
            s.clear();
        }
        let mut tmp: Vec<Vec<(u32, u32)>> = vec![Vec::new(); self.n_mach];
        for j in 0..md.n_jobs {
            let base = md.job_base[j] as usize;
            let len = md.job_len[j] as usize;
            if sched[j].len() != len {
                return false;
            }
            for k in 0..len {
                let o = base + k;
                let (m, st) = sched[j][k];
                if m >= self.n_mach {
                    return false;
                }
                let d = match md.dur_on(o, m as u32) {
                    Some(d) => d,
                    None => return false,
                };
                self.mach[o] = m as u32;
                self.dur[o] = d;
                self.rec[o].0[R_DUR] = d;
                tmp[m].push((st, o as u32));
            }
        }
        for m in 0..self.n_mach {
            tmp[m].sort_unstable();
            for (i, &(_, o)) in tmp[m].iter().enumerate() {
                self.mseq[m].push(o);
                self.mpos[o as usize] = i as u32;
            }
        }
        self.relink_all();
        true
    }

    #[inline]
    fn relink(&mut self, m: usize, lo: usize, hi: usize) {
        let len = self.mseq[m].len();
        if len == 0 {
            return;
        }
        let hi = if hi >= len { len - 1 } else { hi };
        let mut i = lo;
        while i <= hi {
            let o = self.mseq[m][i] as usize;
            let nx = if i + 1 < len {
                self.mseq[m][i + 1] as i32
            } else {
                NONE
            };
            let pv = if i > 0 {
                self.mseq[m][i - 1] as i32
            } else {
                NONE
            };
            self.mnx[o] = nx;
            self.mpv[o] = pv;
            self.rec[o].0[R_MN] = nx as u32;
            self.rec[o].0[R_MP] = pv as u32;
            let srank = self.sent_rank();
            let sent = self.n_ops as u32;
            self.rec[o].0[R_MN_ORD] = if nx == NONE {
                srank
            } else {
                self.ord[nx as usize]
            };
            self.rec[o].0[R_MP_ORD] = if pv == NONE {
                srank
            } else {
                self.ord[pv as usize]
            };
            self.rec[o].0[R_MN_S] = if nx == NONE { sent } else { nx as u32 };
            self.rec[o].0[R_MP_S] = if pv == NONE { sent } else { pv as u32 };
            self.touch(o);
            i += 1;
        }
    }

    fn relink_all(&mut self) {
        for m in 0..self.n_mach {
            let len = self.mseq[m].len();
            if len > 0 {
                self.relink(m, 0, len - 1);
            }
        }
    }

    #[cfg(debug_assertions)]
    fn links_consistent(&self) -> bool {
        let n = self.n_ops;
        let mut mnx = vec![NONE; n];
        let mut mpv = vec![NONE; n];
        let mut seen = vec![false; n];
        for m in 0..self.n_mach {
            let s = &self.mseq[m];
            for i in 0..s.len() {
                let o = s[i] as usize;
                if seen[o] || self.mpos[o] as usize != i || self.mach[o] as usize != m {
                    return false;
                }
                seen[o] = true;
                mnx[o] = if i + 1 < s.len() {
                    s[i + 1] as i32
                } else {
                    NONE
                };
                mpv[o] = if i > 0 { s[i - 1] as i32 } else { NONE };
            }
        }
        seen.iter().all(|&b| b) && mnx == self.mnx && mpv == self.mpv
    }

    #[cfg(not(debug_assertions))]
    #[inline(always)]
    fn links_consistent(&self) -> bool {
        true
    }

    #[cfg(debug_assertions)]
    fn debug_check_rec(&self) -> bool {
        let srank = self.sent_rank();
        let sent = self.n_ops as u32;
        for o in 0..self.n_ops {
            let r = &self.rec[o].0;
            if r[R_HEAD] != self.head[o]
                || r[R_DUR] != self.dur[o]
                || r[R_QEND] != self.qend[o]
                || r[R_JN] != self.jnext[o] as u32
                || r[R_JP] != self.jprev[o] as u32
                || r[R_MN] != self.mnx[o] as u32
                || r[R_MP] != self.mpv[o] as u32
                || r[R_ORD] != self.ord[o]
                || r[R_JN_ORD]
                    != (if self.jnext[o] == NONE {
                        srank
                    } else {
                        self.ord[self.jnext[o] as usize]
                    })
                || r[R_MN_ORD]
                    != (if self.mnx[o] == NONE {
                        srank
                    } else {
                        self.ord[self.mnx[o] as usize]
                    })
                || r[R_JP_ORD]
                    != (if self.jprev[o] == NONE {
                        srank
                    } else {
                        self.ord[self.jprev[o] as usize]
                    })
                || r[R_MP_ORD]
                    != (if self.mpv[o] == NONE {
                        srank
                    } else {
                        self.ord[self.mpv[o] as usize]
                    })
                || r[R_JN_S]
                    != (if self.jnext[o] == NONE {
                        sent
                    } else {
                        self.jnext[o] as u32
                    })
                || r[R_JP_S]
                    != (if self.jprev[o] == NONE {
                        sent
                    } else {
                        self.jprev[o] as u32
                    })
                || r[R_MN_S]
                    != (if self.mnx[o] == NONE {
                        sent
                    } else {
                        self.mnx[o] as u32
                    })
                || r[R_MP_S]
                    != (if self.mpv[o] == NONE {
                        sent
                    } else {
                        self.mpv[o] as u32
                    })
            {
                return false;
            }
        }
        true
    }

    #[cfg(not(debug_assertions))]
    #[inline(always)]
    fn debug_check_rec(&self) -> bool {
        true
    }

    pub fn evaluate(&mut self) -> Option<u32> {
        self.evaluate_impl()
    }

    #[inline]
    fn evaluate_impl(&mut self) -> Option<u32> {
        if self.full {
            return self.evaluate_full();
        }
        if self.cyc {
            self.cyc = false;
            self.makespan = u32::MAX;
            return None;
        }
        self.eval_incr()
    }

    fn evaluate_full(&mut self) -> Option<u32> {
        let n = self.n_ops;
        debug_assert!(self.links_consistent(), "mnx/mpv out of sync with mseq");
        self.head.fill(0);
        for r in self.rec.iter_mut() {
            r.0[R_HEAD] = 0;
        }
        self.indeg.copy_from_slice(&self.indeg_full);
        let mut sl = 0usize;
        for m in 0..self.n_mach {
            if self.mseq[m].is_empty() {
                continue;
            }
            let o = self.mseq[m][0] as usize;
            self.indeg[o] -= 1;
            if self.indeg[o] == 0 {
                self.stack[sl] = o as u32;
                sl += 1;
            }
        }
        let mut tl = 0usize;
        let mut ms = 0u32;
        while sl > 0 {
            sl -= 1;
            let o = self.stack[sl] as usize;
            self.topo[tl] = o as u32;
            tl += 1;
            let f = self.head[o] + self.dur[o];
            if f > ms {
                ms = f;
            }
            let jn = self.jnext[o];
            if jn != NONE {
                let jn = jn as usize;
                if f > self.head[jn] {
                    self.head[jn] = f;
                    self.rec[jn].0[R_HEAD] = f;
                }
                self.indeg[jn] -= 1;
                if self.indeg[jn] == 0 {
                    self.stack[sl] = jn as u32;
                    sl += 1;
                }
            }
            let mn = self.mnx[o];
            if mn != NONE {
                let mn = mn as usize;
                if f > self.head[mn] {
                    self.head[mn] = f;
                    self.rec[mn].0[R_HEAD] = f;
                }
                self.indeg[mn] -= 1;
                if self.indeg[mn] == 0 {
                    self.stack[sl] = mn as u32;
                    sl += 1;
                }
            }
        }
        if tl != n {
            self.makespan = u32::MAX;
            return None;
        }
        for i in 0..tl {
            let o = self.topo[i] as usize;
            self.ord[o] = i as u32;
            self.rec[o].0[R_ORD] = i as u32;
            self.oat[i] = o as u32;
        }
        let srank = self.sent_rank();
        for o in 0..n {
            let r = &mut self.rec[o].0;
            r[R_JN_ORD] = if r[R_JN] == RNONE {
                srank
            } else {
                self.ord[r[R_JN] as usize]
            };
            r[R_MN_ORD] = if r[R_MN] == RNONE {
                srank
            } else {
                self.ord[r[R_MN] as usize]
            };
            r[R_JP_ORD] = if r[R_JP] == RNONE {
                srank
            } else {
                self.ord[r[R_JP] as usize]
            };
            r[R_MP_ORD] = if r[R_MP] == RNONE {
                srank
            } else {
                self.ord[r[R_MP] as usize]
            };
        }
        debug_assert!(
            self.debug_check_rec(),
            "rec out of sync after evaluate_full"
        );
        self.full = false;
        self.full_q = true;
        self.cyc = false;
        self.seed_n = 0;
        self.sstamp = self.sstamp.wrapping_add(1);
        self.makespan = ms;
        Some(ms)
    }


    fn tails_full(&mut self) {
        let n = self.n_ops;
        let mut i = n;
        while i > 0 {
            i -= 1;
            let o = self.oat[i] as usize;
            let mut t = 0u32;
            let jn = self.jnext[o];
            if jn != NONE {
                let v = self.qend[jn as usize];
                if v > t {
                    t = v;
                }
            }
            let mn = self.mnx[o];
            if mn != NONE {
                let v = self.qend[mn as usize];
                if v > t {
                    t = v;
                }
            }
            let v = t + self.dur[o];
            self.qend[o] = v;
            self.rec[o].0[R_QEND] = v;
        }
        self.full_q = false;
        self.qseed_n = 0;
        Self::bump(&mut self.qstamp, &mut self.qdup);
    }

    #[inline]
    pub fn is_critical(&self, o: usize) -> bool {
        self.head[o] + self.qend[o] == self.makespan
    }

    pub fn critical_blocks_flex(
        &mut self,
        md: &Model,
        out: &mut Vec<(u32, u32, u32)>,
        flex: &mut Vec<u32>,
        want_flex: bool,
    ) {
        out.clear();
        flex.clear();
        if self.makespan == u32::MAX {
            self.blocks_by_scan(md, out, flex, want_flex);
            return;
        }
        if !self.mark_critical() {
            out.clear();
            flex.clear();
            self.blocks_by_scan(md, out, flex, want_flex);
            return;
        }
        self.blocks_from_bits(md, out, flex, want_flex);
    }

    #[inline]
    fn crit_cap(&self) -> usize {
        self.n_ops / 8
    }

    fn mark_critical(&mut self) -> bool {
        let mut acc = 0u32;
        for m in 0..self.n_mach {
            self.mbase[m] = acc;
            acc += self.mseq[m].len() as u32;
        }
        self.mbase[self.n_mach] = acc;
        let nw = (self.n_ops + 63) / 64;
        self.critbits[..nw].fill(0);

        self.cstamp_cur = self.cstamp_cur.wrapping_add(1);
        if self.cstamp_cur == 0 {
            self.cstamp.fill(0);
            self.cstamp_cur = 1;
        }
        let st = self.cstamp_cur;
        let ms = self.makespan;
        let cap = self.crit_cap();

        let mut ql = 0usize;
        for m in 0..self.n_mach {
            if self.mseq[m].is_empty() {
                continue;
            }
            let o = self.mseq[m][0] as usize;
            if self.jprev[o] == NONE && self.qend[o] == ms {
                self.cstamp[o] = st;
                self.cqueue[ql] = o as u32;
                ql += 1;
                let slot = self.mbase[m] as usize;
                self.critbits[slot >> 6] |= 1u64 << (slot & 63);
            }
        }

        // SAFETY: For generated instances, makespan > 0 and max(n_mach, n_ops / 8) + 2 <= n_ops; _S <= n_ops, sc < n_ops, slot < n_ops.
        let last = self.n_ops - 1;
        let mut hd = 0usize;
        while hd < ql {
            let o = unsafe { *self.cqueue.get_unchecked(hd) } as usize;
            hd += 1;
            let ro = unsafe { self.rec.get_unchecked(o) }.0;
            for s in [ro[R_JN_S] as usize, ro[R_MN_S] as usize] {
                let rs = unsafe { self.rec.get_unchecked(s) }.0;
                let sc = s.min(last);
                let old = unsafe { *self.cstamp.get_unchecked(sc) };
                let take = (old != st) & (rs[R_HEAD] + rs[R_QEND] == ms);
                unsafe {
                    *self.cstamp.get_unchecked_mut(sc) = if take { st } else { old };
                    *self.cqueue.get_unchecked_mut(ql) = s as u32;
                }
                ql += take as usize;
                let slot = unsafe {
                    *self
                        .mbase
                        .get_unchecked(*self.mach.get_unchecked(sc) as usize)
                } as usize
                    + unsafe { *self.mpos.get_unchecked(sc) } as usize;
                unsafe {
                    *self.critbits.get_unchecked_mut(slot >> 6) |= (take as u64) << (slot & 63);
                }
            }
            if ql > cap {
                return false;
            }
        }
        true
    }

    fn blocks_from_bits(
        &self,
        md: &Model,
        out: &mut Vec<(u32, u32, u32)>,
        flex: &mut Vec<u32>,
        want_flex: bool,
    ) {
        let nw = (self.n_ops + 63) / 64;
        let mut m = 0usize;
        let mut mend = self.mbase[1] as usize;
        let mut act = false;
        let (mut rm, mut ri, mut rj) = (0usize, 0usize, 0usize);
        let mut rend = 0usize;
        for wi in 0..nw {
            let mut w = self.critbits[wi];
            while w != 0 {
                let slot = (wi << 6) + w.trailing_zeros() as usize;
                w &= w - 1;
                while slot >= mend {
                    m += 1;
                    mend = self.mbase[m + 1] as usize;
                }
                // SAFETY: a set slot belongs to machine m and indexes its sequence; the stored operation is below n_ops.
                let pos = slot - unsafe { *self.mbase.get_unchecked(m) } as usize;
                let o = unsafe { *self.mseq.get_unchecked(m).get_unchecked(pos) } as usize;
                let ro = unsafe { self.rec.get_unchecked(o) }.0;
                if act
                    && m == rm
                    && pos == rj + 1
                    && ro[R_HEAD]
                        == unsafe { self.rec.get_unchecked(rend) }.0[R_HEAD]
                            + unsafe { self.rec.get_unchecked(rend) }.0[R_DUR]
                {
                    if want_flex && md.n_opts(o) > 1 {
                        flex.push(o as u32);
                    }
                    rj = pos;
                    rend = o;
                } else {
                    if act && rj > ri {
                        out.push((rm as u32, ri as u32, rj as u32));
                    }
                    if want_flex && md.n_opts(o) > 1 {
                        flex.push(o as u32);
                    }
                    rm = m;
                    ri = pos;
                    rj = pos;
                    rend = o;
                    act = true;
                }
            }
        }
        if act && rj > ri {
            out.push((rm as u32, ri as u32, rj as u32));
        }
    }

    fn blocks_by_scan(
        &self,
        md: &Model,
        out: &mut Vec<(u32, u32, u32)>,
        flex: &mut Vec<u32>,
        want_flex: bool,
    ) {
        for m in 0..self.n_mach {
            let s = &self.mseq[m];
            let len = s.len();
            let mut i = 0usize;
            while i < len {
                let a = s[i] as usize;
                if !self.is_critical(a) {
                    i += 1;
                    continue;
                }
                if want_flex && md.n_opts(a) > 1 {
                    flex.push(a as u32);
                }
                let mut j = i;
                while j + 1 < len {
                    let u = s[j] as usize;
                    let v = s[j + 1] as usize;
                    if self.is_critical(v) && self.head[v] == self.head[u] + self.dur[u] {
                        if want_flex && md.n_opts(v) > 1 {
                            flex.push(v as u32);
                        }
                        j += 1;
                    } else {
                        break;
                    }
                }
                if j > i {
                    out.push((m as u32, i as u32, j as u32));
                }
                i = j + 1;
            }
        }
    }

    pub fn relocate_within(&mut self, o: usize, at: usize) -> usize {
        let m = self.mach[o] as usize;
        let p = self.mpos[o] as usize;
        if p == at {
            return p;
        }
        let v = self.mseq[m].remove(p);
        let at = at.min(self.mseq[m].len());
        self.mseq[m].insert(at, v);
        let lo = p.min(at);
        let hi = p.max(at);
        for i in lo..=hi {
            let x = self.mseq[m][i] as usize;
            self.mpos[x] = i as u32;
        }
        self.relink(m, lo.saturating_sub(1), hi + 1);
        self.pk_after_relocate(m, o, p);
        p
    }

    #[inline]
    pub fn swap_adjacent(&mut self, u: u32, v: u32) {
        let m = self.mach[u as usize] as usize;
        let pu = self.mpos[u as usize] as usize;
        let pv = self.mpos[v as usize] as usize;
        self.mseq[m].swap(pu, pv);
        self.mpos[u as usize] = pv as u32;
        self.mpos[v as usize] = pu as u32;
        let (lo, hi) = if pu < pv { (pu, pv) } else { (pv, pu) };
        self.relink(m, lo.saturating_sub(1), hi + 1);
        self.pk_after_span(m, lo, hi);
    }

    fn detach(&mut self, o: usize) {
        let m = self.mach[o] as usize;
        let p = self.mpos[o] as usize;
        self.mseq[m].remove(p);
        for i in p..self.mseq[m].len() {
            let x = self.mseq[m][i] as usize;
            self.mpos[x] = i as u32;
        }
        self.relink(m, p.saturating_sub(1), p);
        self.mnx[o] = NONE;
        self.mpv[o] = NONE;
        self.rec[o].0[R_MN] = RNONE;
        self.rec[o].0[R_MP] = RNONE;
        let srank = self.sent_rank();
        self.rec[o].0[R_MN_ORD] = srank;
        self.rec[o].0[R_MP_ORD] = srank;
        self.rec[o].0[R_MN_S] = self.n_ops as u32;
        self.rec[o].0[R_MP_S] = self.n_ops as u32;
        self.touch(o);
        let jn = self.jnext[o];
        if jn != NONE {
            self.touch(jn as usize);
        }
    }

    fn attach(&mut self, o: usize, m: u32, at: usize, dur: u32) {
        let mm = m as usize;
        let at = at.min(self.mseq[mm].len());
        self.mseq[mm].insert(at, o as u32);
        self.mach[o] = m;
        let dchg = self.dur[o] != dur;
        self.dur[o] = dur;
        self.rec[o].0[R_DUR] = dur;
        for i in at..self.mseq[mm].len() {
            let x = self.mseq[mm][i] as usize;
            self.mpos[x] = i as u32;
        }
        self.relink(mm, at.saturating_sub(1), at + 1);
        if dchg {
            let jn = self.jnext[o];
            if jn != NONE {
                self.touch(jn as usize);
            }
        }
        self.pk_after_attach(mm, o);
    }

    pub fn reassign_at(&mut self, o: usize, m: u32, at: usize, dur: u32) -> (u32, usize, u32) {
        let old = (self.mach[o], self.mpos[o] as usize, self.dur[o]);
        self.detach(o);
        self.attach(o, m, at, dur);
        old
    }

    pub fn undo_reassign(&mut self, o: usize, old: (u32, usize, u32)) {
        self.detach(o);
        self.attach(o, old.0, old.1, old.2);
    }

    pub fn to_schedule(&self, md: &Model) -> Vec<Vec<(usize, u32)>> {
        let mut out: Vec<Vec<(usize, u32)>> = Vec::with_capacity(md.n_jobs);
        for j in 0..md.n_jobs {
            let base = md.job_base[j] as usize;
            let len = md.job_len[j] as usize;
            let mut v = Vec::with_capacity(len);
            for k in 0..len {
                let o = base + k;
                v.push((self.mach[o] as usize, self.head[o]));
            }
            out.push(v);
        }
        out
    }

    pub fn restore_from(&mut self, src: &GraphState) {
        self.mach.copy_from_slice(&src.mach);
        self.dur.copy_from_slice(&src.dur);
        self.mpos.copy_from_slice(&src.mpos);
        self.mnx.copy_from_slice(&src.mnx);
        self.mpv.copy_from_slice(&src.mpv);
        let sent = self.n_ops as u32;
        for o in 0..self.n_ops {
            let r = &mut self.rec[o].0;
            r[R_DUR] = src.dur[o];
            r[R_MN] = src.mnx[o] as u32;
            r[R_MP] = src.mpv[o] as u32;
            r[R_MN_S] = if src.mnx[o] == NONE {
                sent
            } else {
                src.mnx[o] as u32
            };
            r[R_MP_S] = if src.mpv[o] == NONE {
                sent
            } else {
                src.mpv[o] as u32
            };
        }
        for m in 0..self.n_mach {
            self.mseq[m].clear();
            self.mseq[m].extend_from_slice(&src.mseq[m]);
        }
        self.full = true;
        self.full_q = true;
        self.cyc = false;
    }

    pub fn snapshot(&self, dst: &mut GraphState) {
        dst.mach.copy_from_slice(&self.mach);
        dst.dur.copy_from_slice(&self.dur);
        dst.mpos.copy_from_slice(&self.mpos);
        dst.mnx.copy_from_slice(&self.mnx);
        dst.mpv.copy_from_slice(&self.mpv);
        for m in 0..self.n_mach {
            dst.mseq[m].clear();
            dst.mseq[m].extend_from_slice(&self.mseq[m]);
        }
    }
}

pub struct GraphState {
    pub mach: Vec<u32>,
    pub dur: Vec<u32>,
    pub mpos: Vec<u32>,
    pub mnx: Vec<i32>,
    pub mpv: Vec<i32>,
    pub mseq: Vec<Vec<u32>>,
}

impl GraphState {
    pub fn new(md: &Model) -> GraphState {
        GraphState {
            mach: vec![0; md.n_ops],
            dur: vec![0; md.n_ops],
            mpos: vec![0; md.n_ops],
            mnx: vec![NONE; md.n_ops],
            mpv: vec![NONE; md.n_ops],
            mseq: vec![Vec::new(); md.n_machines],
        }
    }
}

impl Graph {
    #[inline]
    fn bump(stamp: &mut u32, marks: &mut [u32]) {
        let v = stamp.wrapping_add(1);
        if v == 0 {
            for m in marks.iter_mut() {
                *m = 0;
            }
            *stamp = 1;
        } else {
            *stamp = v;
        }
    }

    #[inline]
    fn touch(&mut self, o: usize) {
        if self.full {
            return;
        }
        if self.sdup[o] != self.sstamp {
            self.sdup[o] = self.sstamp;
            if self.seed_n < self.n_ops {
                self.seed[self.seed_n] = o as u32;
                self.seed_n += 1;
            } else {
                self.full = true;
                return;
            }
        }
        if self.qdup[o] != self.qstamp {
            self.qdup[o] = self.qstamp;
            if self.qseed_n < self.n_ops {
                self.qseed[self.qseed_n] = o as u32;
                self.qseed_n += 1;
            } else {
                self.full_q = true;
            }
        }
    }

    fn eval_incr(&mut self) -> Option<u32> {
        let n = self.n_ops;
        if self.seed_n == 0 {
            return Some(self.makespan);
        }
        let nw = (n + 63) / 64;
        self.dbits[..nw].fill(0);
        let mut lo = usize::MAX;
        for k in 0..self.seed_n {
            let o = self.seed[k] as usize;
            let r = self.rec[o].0[R_ORD] as usize;
            self.dbits[r >> 6] |= 1u64 << (r & 63);
            if r < lo {
                lo = r;
            }
        }
        self.seed_n = 0;
        Self::bump(&mut self.sstamp, &mut self.sdup);
        let mut wi = lo >> 6;
        while wi < nw {
            let w = self.dbits[wi];
            if w == 0 {
                wi += 1;
                continue;
            }
            let b = w.trailing_zeros() as usize;
            self.dbits[wi] = w & !(1u64 << b);
            // SAFETY: oat holds operations; _S links index rec including its sentinel, and _ORD ranks index allocated dbits words.
            let o = unsafe { *self.oat.get_unchecked((wi << 6) | b) } as usize;
            let ro = unsafe { self.rec.get_unchecked(o) }.0;
            let rp = unsafe { self.rec.get_unchecked(ro[R_JP_S] as usize) }.0;
            let rq = unsafe { self.rec.get_unchecked(ro[R_MP_S] as usize) }.0;
            let h = (rp[R_HEAD] + rp[R_DUR]).max(rq[R_HEAD] + rq[R_DUR]);
            if h != ro[R_HEAD] {
                self.head[o] = h;
                unsafe { self.rec.get_unchecked_mut(o) }.0[R_HEAD] = h;
                let r = ro[R_JN_ORD] as usize;
                unsafe {
                    *self.dbits.get_unchecked_mut(r >> 6) |= 1u64 << (r & 63);
                }
                let r = ro[R_MN_ORD] as usize;
                unsafe {
                    *self.dbits.get_unchecked_mut(r >> 6) |= 1u64 << (r & 63);
                }
            }
        }
        let mut ms = 0u32;
        for k in 0..self.job_last.len() {
            let o = self.job_last[k] as usize;
            let ro = self.rec[o].0;
            if ro[R_MN] == RNONE {
                let f = ro[R_HEAD] + ro[R_DUR];
                if f > ms {
                    ms = f;
                }
            }
        }
        self.makespan = ms;
        debug_assert!(self.debug_check_rec(), "rec out of sync after eval_incr");
        Some(ms)
    }

    pub fn evaluate_js(&mut self) -> Option<u32> {
        if self.full {
            return self.evaluate_full();
        }
        if self.cyc {
            self.cyc = false;
            self.makespan = u32::MAX;
            return None;
        }
        self.eval_incr_js()
    }

    pub fn compute_tails_js(&mut self) {
        if self.full_q {
            self.tails_full();
            return;
        }
        self.compute_tails_js_incr();
    }

    fn compute_tails_js_incr(&mut self) {
        if self.qseed_n == 0 {
            return;
        }
        let nw = (self.n_ops + 63) / 64;
        self.dbits[..nw].fill(0);
        let mut hi = 0usize;
        for k in 0..self.qseed_n {
            let o = self.qseed[k] as usize;
            let r = self.rec[o].0[R_ORD] as usize;
            self.dbits[r >> 6] |= 1u64 << (r & 63);
            if r > hi {
                hi = r;
            }
        }
        self.qseed_n = 0;
        Self::bump(&mut self.qstamp, &mut self.qdup);
        // SAFETY: as in eval_incr_js.
        unsafe {
            let dbits = self.dbits.as_mut_ptr();
            let oat = self.oat.as_ptr();
            let rec = self.rec.as_mut_ptr();
            let qend = self.qend.as_mut_ptr();
            let mut wi = (hi >> 6) + 1;
            while wi > 0 {
                wi -= 1;
                let mut w = *dbits.add(wi);
                while w != 0 {
                    let b = 63 - w.leading_zeros() as usize;
                    w &= !(1u64 << b);
                    let o = *oat.add((wi << 6) | b) as usize;
                    let p = &(*rec.add(*oat.add((wi << 6) | (63 - (w | 1).leading_zeros() as usize)) as usize)).0;
                    let _ = core::ptr::read_volatile(&(*rec.add(p[R_JN_S] as usize)).0[R_QEND]);
                    let _ = core::ptr::read_volatile(&(*rec.add(p[R_MN_S] as usize)).0[R_QEND]);
                    let ro = (*rec.add(o)).0;
                    let t = (*rec.add(ro[R_JN_S] as usize)).0[R_QEND]
                        .max((*rec.add(ro[R_MN_S] as usize)).0[R_QEND]);
                    let v = t + ro[R_DUR];
                    let c = (v != ro[R_QEND]) as u64;
                    *qend.add(o) = v;
                    (*rec.add(o)).0[R_QEND] = v;
                    let r = ro[R_JP_ORD] as usize;
                    let a = c << (r & 63);
                    let same = ((r >> 6) == wi) as u64;
                    w |= a & same.wrapping_neg();
                    *dbits.add(r >> 6) |= a & same.wrapping_sub(1);
                    let r = ro[R_MP_ORD] as usize;
                    let a = c << (r & 63);
                    let same = ((r >> 6) == wi) as u64;
                    w |= a & same.wrapping_neg();
                    *dbits.add(r >> 6) |= a & same.wrapping_sub(1);
                }
                *dbits.add(wi) = 0;
            }
        }
        debug_assert!(
            self.debug_check_rec(),
            "rec out of sync after compute_tails"
        );
    }

    fn eval_incr_js(&mut self) -> Option<u32> {
        let n = self.n_ops;
        if self.seed_n == 0 {
            return Some(self.makespan);
        }
        let nw = (n + 63) / 64;
        self.dbits[..nw].fill(0);
        let mut lo = usize::MAX;
        for k in 0..self.seed_n {
            let o = self.seed[k] as usize;
            let r = self.rec[o].0[R_ORD] as usize;
            self.dbits[r >> 6] |= 1u64 << (r & 63);
            if r < lo {
                lo = r;
            }
        }
        self.seed_n = 0;
        Self::bump(&mut self.sstamp, &mut self.sdup);
        let mut wi = lo >> 6;
        // SAFETY: oat holds operations; _S links index rec including its sentinel, _ORD ranks index allocated dbits words.
        unsafe {
            let dbits = self.dbits.as_mut_ptr();
            let oat = self.oat.as_ptr();
            let rec = self.rec.as_mut_ptr();
            let head = self.head.as_mut_ptr();
            while wi < nw {
                let mut w = *dbits.add(wi);
                while w != 0 {
                    let b = w.trailing_zeros() as usize;
                    w &= w.wrapping_sub(1);
                    let o = *oat.add((wi << 6) | b) as usize;
                    let p = &(*rec.add(*oat.add((wi << 6) | ((w.trailing_zeros() as usize) & 63)) as usize)).0;
                    let _ = core::ptr::read_volatile(&(*rec.add(p[R_JP_S] as usize)).0[R_HEAD]);
                    let _ = core::ptr::read_volatile(&(*rec.add(p[R_MP_S] as usize)).0[R_HEAD]);
                    let ro = (*rec.add(o)).0;
                    let rp = &(*rec.add(ro[R_JP_S] as usize)).0;
                    let rq = &(*rec.add(ro[R_MP_S] as usize)).0;
                    let h = (rp[R_HEAD] + rp[R_DUR]).max(rq[R_HEAD] + rq[R_DUR]);
                    let c = (h != ro[R_HEAD]) as u64;
                    *head.add(o) = h;
                    (*rec.add(o)).0[R_HEAD] = h;
                    let r = ro[R_JN_ORD] as usize;
                    let a = c << (r & 63);
                    let same = ((r >> 6) == wi) as u64;
                    w |= a & same.wrapping_neg();
                    *dbits.add(r >> 6) |= a & same.wrapping_sub(1);
                    let r = ro[R_MN_ORD] as usize;
                    let a = c << (r & 63);
                    let same = ((r >> 6) == wi) as u64;
                    w |= a & same.wrapping_neg();
                    *dbits.add(r >> 6) |= a & same.wrapping_sub(1);
                }
                *dbits.add(wi) = 0;
                wi += 1;
            }
        }
        let mut ms = 0u32;
        for k in 0..self.job_last.len() {
            let o = unsafe { *self.job_last.get_unchecked(k) } as usize;
            let ro = unsafe { self.rec.get_unchecked(o) }.0;
            let keep = ((ro[R_MN] == RNONE) as u32).wrapping_neg();
            ms = ms.max((ro[R_HEAD] + ro[R_DUR]) & keep);
        }
        self.makespan = ms;
        debug_assert!(self.debug_check_rec(), "rec out of sync after eval_incr");
        Some(ms)
    }

    pub fn evaluate_tracked_js(&mut self) -> Option<u32> {
        if self.full {
            self.chg_full = true;
            return self.evaluate_full();
        }
        if self.cyc {
            self.cyc = false;
            self.makespan = u32::MAX;
            return None;
        }
        self.eval_incr_fast()
    }

    pub fn compute_tails_tracked_js(&mut self) {
        self.compute_tails_fast()
    }

    fn compute_tails_fast(&mut self) {
        if self.full_q {
            self.chg_full = true;
            self.tails_full();
            return;
        }
        if self.qseed_n == 0 {
            return;
        }
        let nw = (self.n_ops + 63) / 64;
        self.dbits[..nw].fill(0);
        let mut hi = 0usize;
        for k in 0..self.qseed_n {
            let o = self.qseed[k] as usize;
            let r = self.rec[o].0[R_ORD] as usize;
            self.dbits[r >> 6] |= 1u64 << (r & 63);
            if r > hi {
                hi = r;
            }
        }
        self.qseed_n = 0;
        Self::bump(&mut self.qstamp, &mut self.qdup);
        // SAFETY: oat holds operations; _S links index rec including its sentinel, and _ORD ranks index allocated dbits words.
        unsafe {
            let dbits = self.dbits.as_mut_ptr();
            let oat = self.oat.as_ptr();
            let rec = self.rec.as_mut_ptr();
            let qend = self.qend.as_mut_ptr();
            let chg = self.chg.as_mut_ptr();
            let mut chg_n = self.chg_n;
            let mut wi = (hi >> 6) + 1;
            while wi > 0 {
                wi -= 1;
                let mut w = *dbits.add(wi);
                while w != 0 {
                    let b = 63 - w.leading_zeros() as usize;
                    w &= !(1u64 << b);
                    let o = *oat.add((wi << 6) | b) as usize;
                    let p = &(*rec.add(*oat.add((wi << 6) | (63 - (w | 1).leading_zeros() as usize)) as usize)).0;
                    let _ = core::ptr::read_volatile(&(*rec.add(p[R_JN_S] as usize)).0[R_QEND]);
                    let _ = core::ptr::read_volatile(&(*rec.add(p[R_MN_S] as usize)).0[R_QEND]);
                    let ro = (*rec.add(o)).0;
                    let t = (*rec.add(ro[R_JN_S] as usize)).0[R_QEND]
                        .max((*rec.add(ro[R_MN_S] as usize)).0[R_QEND]);
                    let v = t + ro[R_DUR];
                    let c = (v != ro[R_QEND]) as u64;
                    *qend.add(o) = v;
                    (*rec.add(o)).0[R_QEND] = v;
                    *chg.add(chg_n) = o as u32;
                    chg_n += c as usize;
                    let r = ro[R_JP_ORD] as usize;
                    let a = c << (r & 63);
                    let same = ((r >> 6) == wi) as u64;
                    w |= a & same.wrapping_neg();
                    *dbits.add(r >> 6) |= a & same.wrapping_sub(1);
                    let r = ro[R_MP_ORD] as usize;
                    let a = c << (r & 63);
                    let same = ((r >> 6) == wi) as u64;
                    w |= a & same.wrapping_neg();
                    *dbits.add(r >> 6) |= a & same.wrapping_sub(1);
                }
                *dbits.add(wi) = 0;
            }
            self.chg_n = chg_n;
        }
        debug_assert!(
            self.debug_check_rec(),
            "rec out of sync after compute_tails"
        );
    }

    fn eval_incr_fast(&mut self) -> Option<u32> {
        let n = self.n_ops;
        if self.seed_n == 0 {
            return Some(self.makespan);
        }
        let nw = (n + 63) / 64;
        self.dbits[..nw].fill(0);
        let mut lo = usize::MAX;
        for k in 0..self.seed_n {
            let o = self.seed[k] as usize;
            let r = self.rec[o].0[R_ORD] as usize;
            self.dbits[r >> 6] |= 1u64 << (r & 63);
            if r < lo {
                lo = r;
            }
        }
        self.seed_n = 0;
        Self::bump(&mut self.sstamp, &mut self.sdup);
        let mut wi = lo >> 6;
        // SAFETY: oat holds operations; _S links index rec including its sentinel, _ORD ranks index allocated dbits words, and chg has room for every tracked write of a sweep.
        unsafe {
            let dbits = self.dbits.as_mut_ptr();
            let oat = self.oat.as_ptr();
            let rec = self.rec.as_mut_ptr();
            let head = self.head.as_mut_ptr();
            let chg = self.chg.as_mut_ptr();
            let mut chg_n = self.chg_n;
            while wi < nw {
                let mut w = *dbits.add(wi);
                while w != 0 {
                    let b = w.trailing_zeros() as usize;
                    w &= w.wrapping_sub(1);
                    let o = *oat.add((wi << 6) | b) as usize;
                    let p = &(*rec.add(*oat.add((wi << 6) | ((w.trailing_zeros() as usize) & 63)) as usize)).0;
                    let _ = core::ptr::read_volatile(&(*rec.add(p[R_JP_S] as usize)).0[R_HEAD]);
                    let _ = core::ptr::read_volatile(&(*rec.add(p[R_MP_S] as usize)).0[R_HEAD]);
                    let ro = (*rec.add(o)).0;
                    let rp = &(*rec.add(ro[R_JP_S] as usize)).0;
                    let rq = &(*rec.add(ro[R_MP_S] as usize)).0;
                    let h = (rp[R_HEAD] + rp[R_DUR]).max(rq[R_HEAD] + rq[R_DUR]);
                    let c = (h != ro[R_HEAD]) as u64;
                    *head.add(o) = h;
                    (*rec.add(o)).0[R_HEAD] = h;
                    *chg.add(chg_n) = o as u32;
                    chg_n += c as usize;
                    let r = ro[R_JN_ORD] as usize;
                    let a = c << (r & 63);
                    let same = ((r >> 6) == wi) as u64;
                    w |= a & same.wrapping_neg();
                    *dbits.add(r >> 6) |= a & same.wrapping_sub(1);
                    let r = ro[R_MN_ORD] as usize;
                    let a = c << (r & 63);
                    let same = ((r >> 6) == wi) as u64;
                    w |= a & same.wrapping_neg();
                    *dbits.add(r >> 6) |= a & same.wrapping_sub(1);
                }
                *dbits.add(wi) = 0;
                wi += 1;
            }
            self.chg_n = chg_n;
        }
        let mut ms = 0u32;
        for k in 0..self.job_last.len() {
            let o = unsafe { *self.job_last.get_unchecked(k) } as usize;
            let ro = unsafe { self.rec.get_unchecked(o) }.0;
            let keep = ((ro[R_MN] == RNONE) as u32).wrapping_neg();
            ms = ms.max((ro[R_HEAD] + ro[R_DUR]) & keep);
        }
        self.makespan = ms;
        debug_assert!(self.debug_check_rec(), "rec out of sync after eval_incr");
        Some(ms)
    }

    #[inline]
    fn pk_arc(&mut self, x: i32, y: i32) {
        if x == NONE || y == NONE {
            return;
        }
        let (x, y) = (x as usize, y as usize);
        if self.pk_stamp == u32::MAX {
            for m in self.markf.iter_mut() {
                *m = 0;
            }
            for m in self.markb.iter_mut() {
                *m = 0;
            }
            self.pk_stamp = 0;
        }
        self.pk_stamp += 1;
        let cycle = pk_insert_arc(
            &mut self.ord,
            &mut self.oat,
            &self.jnext,
            &self.mnx,
            &self.jprev,
            &self.mpv,
            &mut self.markf,
            &mut self.markb,
            self.pk_stamp,
            &mut self.pk_stk,
            &mut self.pk_df,
            &mut self.pk_db,
            &mut self.pk_pool,
            &mut self.rec,
            x,
            y,
        );
        if cycle {
            self.cyc = true;
        }
    }

    fn pk_after_span(&mut self, m: usize, lo: usize, hi: usize) {
        if self.full {
            return;
        }
        let len = self.mseq[m].len();
        let mut prev = if lo > 0 {
            self.mseq[m][lo - 1] as i32
        } else {
            NONE
        };
        let mut i = lo;
        while i <= hi && i < len {
            let cur = self.mseq[m][i] as i32;
            self.pk_arc(prev, cur);
            prev = cur;
            i += 1;
        }
        if hi + 1 < len {
            let nxt = self.mseq[m][hi + 1] as i32;
            self.pk_arc(prev, nxt);
        }
    }

    fn pk_after_relocate(&mut self, m: usize, o: usize, p: usize) {
        if self.full {
            return;
        }
        let ln = self.mseq[m].len();
        let ap = self.mpos[o] as usize;
        let q = if ap > p { p } else { p + 1 };
        if q >= 1 && q < ln {
            let a = self.mseq[m][q - 1] as i32;
            let b = self.mseq[m][q] as i32;
            self.pk_arc(a, b);
        }
        if ap >= 1 {
            let c = self.mseq[m][ap - 1] as i32;
            self.pk_arc(c, o as i32);
        }
        if ap + 1 < ln {
            let d = self.mseq[m][ap + 1] as i32;
            self.pk_arc(o as i32, d);
        }
    }

    fn pk_after_attach(&mut self, m: usize, o: usize) {
        if self.full {
            return;
        }
        let ln = self.mseq[m].len();
        let ap = self.mpos[o] as usize;
        if ap >= 1 {
            let c = self.mseq[m][ap - 1] as i32;
            self.pk_arc(c, o as i32);
        }
        if ap + 1 < ln {
            let d = self.mseq[m][ap + 1] as i32;
            self.pk_arc(o as i32, d);
        }
    }
}

fn pk_insert_arc(
    ord: &mut [u32],
    oat: &mut [u32],
    jn: &[i32],
    mn: &[i32],
    jp: &[i32],
    mp: &[i32],
    markf: &mut [u32],
    markb: &mut [u32],
    stamp: u32,
    stk: &mut [u32],
    df: &mut [u32],
    db: &mut [u32],
    pool: &mut [u32],
    rec: &mut [Rec],
    x: usize,
    y: usize,
) -> bool {
    // SAFETY: nodes are below n_ops; marks admit each once per cone, within the allocated cone and stack buffers.
    let (ox, oy) = unsafe { (*ord.get_unchecked(x), *ord.get_unchecked(y)) };
    if ox < oy {
        return false;
    }
    let lb = oy;
    let ub = ox;

    let mut dfn = 0usize;
    let mut sl = 0usize;
    unsafe {
        *markf.get_unchecked_mut(y) = stamp;
    }
    unsafe {
        *stk.get_unchecked_mut(sl) = y as u32;
    }
    sl += 1;
    while sl > 0 {
        sl -= 1;
        let v = unsafe { *stk.get_unchecked(sl) } as usize;
        unsafe {
            *df.get_unchecked_mut(dfn) = v as u32;
        }
        dfn += 1;
        let a = unsafe { *jn.get_unchecked(v) };
        if a != NONE {
            let w = a as usize;
            if (unsafe { *ord.get_unchecked(w) }) == ub {
                return true;
            }
            if unsafe { *markf.get_unchecked(w) } != stamp
                && (unsafe { *ord.get_unchecked(w) }) < ub
            {
                unsafe {
                    *markf.get_unchecked_mut(w) = stamp;
                }
                unsafe {
                    *stk.get_unchecked_mut(sl) = w as u32;
                }
                sl += 1;
            }
        }
        let b = unsafe { *mn.get_unchecked(v) };
        if b != NONE {
            let w = b as usize;
            if (unsafe { *ord.get_unchecked(w) }) == ub {
                return true;
            }
            if unsafe { *markf.get_unchecked(w) } != stamp
                && (unsafe { *ord.get_unchecked(w) }) < ub
            {
                unsafe {
                    *markf.get_unchecked_mut(w) = stamp;
                }
                unsafe {
                    *stk.get_unchecked_mut(sl) = w as u32;
                }
                sl += 1;
            }
        }
    }

    let mut dbn = 0usize;
    let mut sl = 0usize;
    unsafe {
        *markb.get_unchecked_mut(x) = stamp;
    }
    unsafe {
        *stk.get_unchecked_mut(sl) = x as u32;
    }
    sl += 1;
    while sl > 0 {
        sl -= 1;
        let v = unsafe { *stk.get_unchecked(sl) } as usize;
        unsafe {
            *db.get_unchecked_mut(dbn) = v as u32;
        }
        dbn += 1;
        let a = unsafe { *jp.get_unchecked(v) };
        if a != NONE {
            let w = a as usize;
            if unsafe { *markb.get_unchecked(w) } != stamp
                && (unsafe { *ord.get_unchecked(w) }) > lb
            {
                unsafe {
                    *markb.get_unchecked_mut(w) = stamp;
                }
                unsafe {
                    *stk.get_unchecked_mut(sl) = w as u32;
                }
                sl += 1;
            }
        }
        let b = unsafe { *mp.get_unchecked(v) };
        if b != NONE {
            let w = b as usize;
            if unsafe { *markb.get_unchecked(w) } != stamp
                && (unsafe { *ord.get_unchecked(w) }) > lb
            {
                unsafe {
                    *markb.get_unchecked_mut(w) = stamp;
                }
                unsafe {
                    *stk.get_unchecked_mut(sl) = w as u32;
                }
                sl += 1;
            }
        }
    }

    df[..dfn].sort_unstable_by_key(|&o| ord[o as usize]);
    db[..dbn].sort_unstable_by_key(|&o| ord[o as usize]);
    let mut pn = 0usize;
    let mut i = 0usize;
    let mut j = 0usize;
    while i < dbn || j < dfn {
        let take_b = if j >= dfn {
            true
        } else if i >= dbn {
            false
        } else {
            ord[db[i] as usize] < ord[df[j] as usize]
        };
        if take_b {
            pool[pn] = ord[db[i] as usize];
            i += 1;
        } else {
            pool[pn] = ord[df[j] as usize];
            j += 1;
        }
        pn += 1;
    }
    for k in 0..pn {
        let o = if k < dbn { db[k] } else { df[k - dbn] } as usize;
        let r = pool[k];
        unsafe {
            *ord.get_unchecked_mut(o) = r;
        }
        rec[o].0[R_ORD] = r;
        oat[r as usize] = o as u32;
    }
    for k in 0..pn {
        let o = if k < dbn { db[k] } else { df[k - dbn] } as usize;
        let r = pool[k];
        let a = jp[o];
        if a != NONE {
            rec[a as usize].0[R_JN_ORD] = r;
        }
        let a = mp[o];
        if a != NONE {
            rec[a as usize].0[R_MN_ORD] = r;
        }
        let a = jn[o];
        if a != NONE {
            rec[a as usize].0[R_JP_ORD] = r;
        }
        let a = mn[o];
        if a != NONE {
            rec[a as usize].0[R_MP_ORD] = r;
        }
    }
    false
}
}

pub mod tabu {
use super::graph::{Graph, GraphState, NONE};
use super::model::Model;
use rand::{rngs::SmallRng, Rng};

#[inline(always)]
fn select_usize(take: bool, yes: usize, no: usize) -> usize {
    let mask = 0usize.wrapping_sub(take as usize);
    (yes & mask) | (no & !mask)
}

pub struct Budget {
    pub floor: u64,
    pub stall: u64,
    pub last: std::cell::Cell<u64>,
}

impl Budget {
    #[inline(always)]
    pub fn left(&self) -> u64 {
        let stalled = self.last.get().saturating_sub(self.stall) & 0u64.wrapping_sub((self.stall != 0) as u64);
        super::fuel_remaining().saturating_sub(self.floor.max(stalled))
    }
    #[inline(always)]
    pub fn ok(&self, margin: u64) -> bool {
        self.left() > margin
    }
}

const TENURE_MIN: usize = 8;
const TENURE_SPAN: usize = 8;
const PERTURB_KICKS: usize = 8;
const VERIFY_TRIES: usize = 4;

#[derive(Clone, Copy, PartialEq)]
enum Mv {
    Swap(u32, u32),
    Relocate(u32, u32),
    Assign(u32, u32, u32, u32),
}

#[derive(Clone, Copy)]
pub struct TabuCfg {
    pub max_assign_moves: usize,
    pub sterile_limit: u32,
    pub any_restart: bool,
}

#[inline(always)]
fn estimate_swap(g: &Graph, u: u32, v: u32) -> u32 {
    let (ui, vi) = (u as usize, v as usize);
    let mp_u = g.mprev(ui);
    let ms_v = g.mnext(vi);
    unsafe {
        let du = *g.dur.get_unchecked(ui);
        let dv = *g.dur.get_unchecked(vi);
        let rv = rp0(g, *g.jprev.get_unchecked(vi)).max(rp0(g, mp_u));
        let ru = (rv + dv).max(rp0(g, *g.jprev.get_unchecked(ui)));
        let qu = qp0(g, *g.jnext.get_unchecked(ui)).max(qp0(g, ms_v));
        let qv = (qu + du).max(qp0(g, *g.jnext.get_unchecked(vi)));
        (rv + dv + qv).max(ru + du + qu)
    }
}

#[inline(always)]
fn rp0(g: &Graph, x: i32) -> u32 {
    g.ins_rend(if x == NONE { g.n_ops } else { x as usize })
}
#[inline(always)]
fn qp0(g: &Graph, x: i32) -> u32 {
    g.ins_qend(if x == NONE { g.n_ops } else { x as usize })
}

#[inline(always)]
fn best_insertion(g: &Graph, o: usize, m: u32, d: u32) -> (u32, u32) {
    // SAFETY: search bounds and endpoint guards keep sequence reads below n; sequence entries are operations.
    let seq = unsafe { g.mseq.get_unchecked(m as usize) };
    let rj = g.ins_rp(unsafe { *g.jprev.get_unchecked(o) });
    let qj = g.ins_qp(unsafe { *g.jnext.get_unchecked(o) });
    let n = seq.len();
    let mut start = 0usize;
    if n >= 8 {
        let (mut lo, mut hi) = (0usize, n);
        while lo < hi {
            let mid = (lo + hi) / 2;
            let left = g.ins_rend(unsafe { *seq.get_unchecked(mid) } as usize) >= rj;
            hi = select_usize(left, mid, hi);
            lo = select_usize(left, lo, mid + 1);
        }
        let piv = lo;
        let q = if piv < n {
            g.ins_qend(unsafe { *seq.get_unchecked(piv) } as usize)
                .max(qj)
        } else {
            qj
        };
        let est_piv = rj + d + q;
        let (mut lo, mut hi) = (0usize, piv);
        while lo < hi {
            let mid = (lo + hi) / 2;
            let right = rj + d + g.ins_qend(unsafe { *seq.get_unchecked(mid) } as usize) > est_piv;
            lo = select_usize(right, mid + 1, lo);
            hi = select_usize(right, hi, mid);
        }
        start = lo;
    }
    let mut best_est = u32::MAX;
    let mut best_at = 0u32;
    let mut r = rj;
    if start > 0 {
        let v = g.ins_rend(unsafe { *seq.get_unchecked(start - 1) } as usize);
        r = r.max(v);
    }
    if n == 0 {
        return (r + d + qj, 0);
    }
    // SAFETY: reads are clamped to n - 1 and masked at the end position.
    let mut at = start;
    let mut stop = r + d + qj >= best_est;
    while !stop {
        let sx = unsafe { *seq.get_unchecked(at.min(n - 1)) } as usize;
        let q = (g.ins_qend(sx) & 0u32.wrapping_sub((at < n) as u32)).max(qj);
        let est = r + d + q;
        let better = est < best_est;
        let mask = 0u32.wrapping_sub(better as u32);
        best_at = (at as u32 & mask) | (best_at & !mask);
        best_est = best_est.min(est);
        r = r.max(g.ins_rend(sx));
        at += 1;
        stop = (at > n) | (r + d + qj >= best_est);
    }
    (best_est, best_at)
}

#[inline(always)]
fn push_move(moves: &mut Vec<(u32, Mv)>, value: (u32, Mv)) {
    let len = moves.len();
    unsafe {
        moves.as_mut_ptr().add(len).write(value);
        moves.set_len(len + 1);
    }
}

pub fn tabu_search(
    md: &Model,
    g: &mut Graph,
    best_state: &mut GraphState,
    start_ms: u32,
    cfg: &TabuCfg,
    rng: &mut SmallRng,
    budget: &Budget,
    per_eval_hint: u64,
    on_improve: &mut dyn FnMut(&Graph, u32) -> bool,
) -> (bool, u32) {
    let mut best_ms = start_ms;
    let mut sterile: u32 = 0;
    let mut improved_since_restart = false;
    let mut stopped = false;

    let mut blocks: Vec<(u32, u32, u32)> = Vec::with_capacity(g.n_ops);
    let mut moves: Vec<(u32, Mv)> = Vec::with_capacity(3 * g.n_ops + md.opts.len());
    let mut crit_flex: Vec<u32> = Vec::with_capacity(g.n_ops);
    let tenure_cap = TENURE_MIN + TENURE_SPAN + 2;
    let mut ring: Vec<(u8, u32, u32)> = Vec::with_capacity(tenure_cap);
    let mut ring_pos = 0usize;
    let mut tb_stamp: Vec<u32> = vec![0; g.n_ops];
    let mut tb_kind: Vec<u8> = vec![0; g.n_ops];
    let mut stamp: u32 = 0;

    let mut since_improve = 0u32;
    let mut iter_cost = per_eval_hint.saturating_mul(8).max(1);

    if g.evaluate_js().is_none() {
        return (false, best_ms);
    }

    loop {
        if !budget.ok(iter_cost.saturating_mul(2)) {
            break;
        }
        let before = super::fuel_remaining();

        g.compute_tails_js();

        g.critical_blocks_flex(md, &mut blocks, &mut crit_flex, cfg.max_assign_moves > 0);
        moves.clear();
        for &(m, i, j) in blocks.iter() {
            let m = m as usize;
            let (i, j) = (i as usize, j as usize);
            let seq = unsafe { g.mseq.get_unchecked(m) };
            let (u, v) = unsafe { (*seq.get_unchecked(i), *seq.get_unchecked(i + 1)) };
            if unsafe { *g.jnext.get_unchecked(u as usize) } != v as i32 {
                push_move(&mut moves, (estimate_swap(g, u, v), Mv::Swap(u, v)));
            }
            if j - i >= 2 {
                let (u, v) = unsafe { (*seq.get_unchecked(j - 1), *seq.get_unchecked(j)) };
                if unsafe { *g.jnext.get_unchecked(u as usize) } != v as i32 {
                    push_move(&mut moves, (estimate_swap(g, u, v), Mv::Swap(u, v)));
                }
                // SAFETY: t is in the machine block i..=j; seq[t] is an operation below n_ops.
                let len = seq.len();
                let ri = g.ins_rp(if i > 0 { seq[i - 1] as i32 } else { NONE });
                let qi = g.ins_qp(seq[i] as i32);
                let rj = g.ins_rp(seq[j] as i32);
                let qjb = g.ins_qp(if j + 1 < len { seq[j + 1] as i32 } else { NONE });
                for t in i..=j {
                    let o = unsafe { *seq.get_unchecked(t) };
                    let oi = o as usize;
                    let ro = g.ins_rp(unsafe { *g.jprev.get_unchecked(oi) });
                    let qo = g.ins_qp(unsafe { *g.jnext.get_unchecked(oi) });
                    let d = unsafe { *g.dur.get_unchecked(oi) };
                    if t != i {
                        push_move(&mut moves, (ro.max(ri) + d + qo.max(qi), Mv::Relocate(o, i as u32)));
                    }
                    if t != j {
                        push_move(&mut moves, (ro.max(rj) + d + qo.max(qjb), Mv::Relocate(o, j as u32)));
                    }
                }
            }
        }

        if cfg.max_assign_moves > 0 && !crit_flex.is_empty() {
            let take = cfg.max_assign_moves.min(crit_flex.len());
            for i in 0..take {
                let j = i + rng.gen_range(0..(crit_flex.len() - i));
                crit_flex.swap(i, j);
                let o = unsafe { *crit_flex.get_unchecked(i) } as usize;
                let lo = unsafe { *md.opt_lo.get_unchecked(o) } as usize;
                let hi = unsafe { *md.opt_hi.get_unchecked(o) } as usize;
                let current = unsafe { *g.mach.get_unchecked(o) };
                for t in lo..hi {
                    let (m, d) = unsafe { *md.opts.get_unchecked(t) };
                    if m != current {
                        let (est, at) = best_insertion(g, o, m, d);
                        let mv = Mv::Assign(o as u32, m, d, at);
                        push_move(&mut moves, (est, mv));
                    }
                }
            }
        }

        if moves.is_empty() {
            perturb(g, best_state, rng, PERTURB_KICKS);
            since_improve = since_improve.saturating_add(1);
            continue;
        }

        stamp = stamp.wrapping_add(1);
        if stamp == 0 {
            for s in tb_stamp.iter_mut() {
                *s = 0;
            }
            stamp = 1;
        }
        for &(k, a, _) in ring.iter() {
            let a = a as usize;
            unsafe {
                let s = tb_stamp.get_unchecked_mut(a);
                let kind = tb_kind.get_unchecked_mut(a);
                *kind &= 0u8.wrapping_sub((*s == stamp) as u8);
                *s = stamp;
                *kind |= 1u8 << k;
            }
        }

        let tries = VERIFY_TRIES.min(moves.len());
        let mut applied: Option<u32> = None;
        for t in 0..tries {
            let mut bi = usize::MAX;
            let mut bk = u32::MAX;
            for (dx, &(est, mv)) in moves[t..].iter().enumerate() {
                if est >= bk { continue; }
                let take = est < best_ms || !is_tabu(&ring, &tb_stamp, &tb_kind, stamp, mv);
                bi = select_usize(take, t + dx, bi);
                let mask = 0u32.wrapping_sub(take as u32);
                bk = (est & mask) | (bk & !mask);
            }
            if bi == usize::MAX {
                break;
            }
            moves.swap(t, bi);
            let mv = moves[t].1;
            let (ms, undo) = apply_and_eval(g, mv);
            if ms != u32::MAX {
                push_tabu(
                    &mut ring,
                    &mut ring_pos,
                    mv,
                    TENURE_MIN + rng.gen_range(0..=TENURE_SPAN),
                );
                applied = Some(ms);
                break;
            }
            undo_move(g, mv, undo);
        }

        match applied {
            Some(ms) => {
                if ms < best_ms {
                    best_ms = ms;
                    g.snapshot(best_state);
                    if !on_improve(g, best_ms) {
                        break;
                    }
                    since_improve = 0;
                    improved_since_restart = true;
                    sterile = 0;
                } else {
                    since_improve += 1;
                }
            }
            None => {
                let pms = perturb(g, best_state, rng, PERTURB_KICKS);
                if let Some(ms) = pms {
                    if ms < best_ms {
                        best_ms = ms;
                        g.snapshot(best_state);
                        if !on_improve(g, best_ms) {
                            break;
                        }
                    }
                }
                since_improve = since_improve.saturating_add(1);
            }
        }

        if since_improve >= super::RESTART_AFTER {
            if !improved_since_restart || cfg.any_restart {
                sterile += 1;
                if cfg.sterile_limit > 0 && sterile >= cfg.sterile_limit {
                    stopped = true;
                    break;
                }
            }
            improved_since_restart = false;
            g.restore_from(best_state);
            let pms = perturb(g, best_state, rng, PERTURB_KICKS);
            if let Some(ms) = pms {
                if ms < best_ms {
                    best_ms = ms;
                    g.snapshot(best_state);
                    if !on_improve(g, best_ms) {
                        break;
                    }
                }
            }
            ring.clear();
            ring_pos = 0;
            since_improve = 0;
        }

        let spent = before.saturating_sub(super::fuel_remaining());
        if spent > iter_cost {
            iter_cost = spent;
        }
    }

    g.restore_from(best_state);
    let _ = g.evaluate_js();
    (stopped, best_ms)
}

#[inline(always)]
fn apply_and_eval(g: &mut Graph, mv: Mv) -> (u32, (u32, usize, u32)) {
    match mv {
        Mv::Swap(u, v) => {
            g.swap_adjacent(u, v);
            let ms = g.evaluate_js().unwrap_or(u32::MAX);
            (ms, (0, 0, 0))
        }
        Mv::Relocate(o, at) => {
            let old = g.relocate_within(o as usize, at as usize);
            let ms = g.evaluate_js().unwrap_or(u32::MAX);
            (ms, (0, old, 0))
        }
        Mv::Assign(o, m, d, at) => {
            let old = g.reassign_at(o as usize, m, at as usize, d);
            let ms = g.evaluate_js().unwrap_or(u32::MAX);
            (ms, old)
        }
    }
}

#[inline(always)]
fn undo_move(g: &mut Graph, mv: Mv, undo: (u32, usize, u32)) {
    match mv {
        Mv::Swap(u, v) => g.swap_adjacent(v, u),
        Mv::Relocate(o, _) => {
            g.relocate_within(o as usize, undo.1);
        }
        Mv::Assign(o, _, _, _) => g.undo_reassign(o as usize, undo),
    }
}

#[inline(always)]
fn tabu_key(mv: Mv) -> (u8, u32, u32) {
    match mv {
        Mv::Swap(u, v) => (0u8, u, v),
        Mv::Relocate(o, _) => (1u8, o, u32::MAX),
        Mv::Assign(o, _, _, _) => (2u8, o, u32::MAX),
    }
}

#[inline(always)]
fn is_tabu(
    ring: &[(u8, u32, u32)],
    tb_stamp: &[u32],
    tb_kind: &[u8],
    stamp: u32,
    mv: Mv,
) -> bool {
    let key = tabu_key(mv);
    let a = key.1 as usize;
    if unsafe { (*tb_stamp.get_unchecked(a) != stamp) | (*tb_kind.get_unchecked(a) & (1u8 << key.0) == 0) } {
        return false;
    }
    if key.0 != 0 {
        return true;
    }
    ring.iter().any(|&e| e == key)
}

#[inline(always)]
fn push_tabu(ring: &mut Vec<(u8, u32, u32)>, pos: &mut usize, mv: Mv, tenure: usize) {
    let key = match mv {
        Mv::Swap(u, v) => (0u8, v, u),
        other => tabu_key(other),
    };
    let cap = tenure.max(1);
    if ring.len() < cap {
        ring.push(key);
    } else {
        if *pos >= ring.len() {
            *pos = 0;
        }
        ring[*pos] = key;
        *pos += 1;
    }
}

pub fn kick(g: &mut Graph, state: &GraphState, rng: &mut SmallRng) {
    let _ = perturb(g, state, rng, PERTURB_KICKS);
}

fn perturb(
    g: &mut Graph,
    best_state: &GraphState,
    rng: &mut SmallRng,
    kicks: usize,
) -> Option<u32> {
    for _ in 0..kicks {
        let m = rng.gen_range(0..g.n_mach);
        let len = g.mseq[m].len();
        if len < 2 {
            continue;
        }
        let i = rng.gen_range(0..len - 1);
        let u = g.mseq[m][i];
        let v = g.mseq[m][i + 1];
        if g.jnext[u as usize] == v as i32 {
            continue;
        }
        g.swap_adjacent(u, v);
        if g.evaluate_js().is_none() {
            g.swap_adjacent(v, u);
        }
    }
    match g.evaluate_js() {
        None => {
            g.restore_from(best_state);
            g.evaluate_js()
        }
        some => some,
    }
}
}
}
mod job_shop_engine {
use super::super::bidirectional::reflect_solution;
use tig_challenges::job_scheduling::{Challenge, Solution};

mod block_search {
    use super::super::hybrid_engine::{graph::Graph, model::Model};

    #[derive(Clone, Copy)]
    struct Step {
        operation: usize,
        other: usize,
        target: usize,
        score: u32,
    }

    fn estimate(graph: &Graph, row: &[u32], from: usize, to: usize) -> Option<u32> {
        let first = from.min(to);
        let last = from.max(to);
        let moved = row[from] as usize;
        let other = row[to] as usize;
        // A path through the job successor (or predecessor) would close a cycle.
        if from < to {
            let next = graph.jnext[moved];
            if next >= 0 && graph.qend[next as usize] >= graph.qend[other] {
                return None;
            }
        } else {
            let prev = graph.jprev[moved];
            if prev >= 0 && graph.head[prev as usize] >= graph.head[other] {
                return None;
            }
        }
        let mut time = if first == 0 {
            0
        } else {
            let before = row[first - 1] as usize;
            graph.head[before].saturating_add(graph.dur[before])
        };
        let mut score = 0;
        for position in first..=last {
            let op = if position == to {
                moved
            } else if from < to {
                row[position + 1] as usize
            } else {
                row[position - 1] as usize
            };
            let prev = graph.jprev[op];
            if prev >= 0 {
                let p = prev as usize;
                time = time.max(graph.head[p].saturating_add(graph.dur[p]));
            }
            time = time.saturating_add(graph.dur[op]);
            let next = graph.jnext[op];
            if next >= 0 {
                score = score.max(time.saturating_add(graph.qend[next as usize]));
            }
        }
        let tail = row.get(last + 1).map_or(0, |&op| graph.qend[op as usize]);
        Some(score.max(time.saturating_add(tail)))
    }

    fn select<const EXTEND: bool>(
        graph: &Graph,
        blocks: &[(u32, u32, u32)],
        tabu: &[usize],
        iteration: usize,
        best: u32,
        seed: &mut u64,
        restart: bool,
    ) -> Option<Step> {
        let mut choice = None;
        let mut key = (true, u32::MAX);
        let mut ties = 0;
        for &(machine, left, right) in blocks {
            let row = &graph.mseq[machine as usize];
            let (left, right) = (left as usize, right as usize);
            let mut consider = |from: usize, to: usize| {
                let Some(score) = estimate(graph, row, from, to) else { return };
                let operation = row[from] as usize;
                let other = row[to] as usize;
                let blocked = tabu[operation].max(tabu[other]) > iteration && score >= best;
                let rank = (blocked, score);
                if rank < key {
                    key = rank;
                    ties = 1;
                } else if rank != key || !super::job_shop::tie_break(&mut ties, seed) {
                    return;
                }
                choice = Some(Step { operation, other, target: to, score });
            };
            for distance in 1..=(right - left).min(6) {
                consider(left, left + distance);
                if distance > 1 {
                    consider(left + distance, left);
                }
                if distance < right - left {
                    consider(right, right - distance);
                    if distance > 1 {
                        consider(right - distance, right);
                    }
                }
            }
            if EXTEND {
                let reach = if restart { 5 } else { 2 };
                for offset in 1..=reach {
                    if left >= offset {
                        consider(right, left - offset);
                        if restart {
                            consider(left - offset, right);
                        }
                    }
                    if right + offset < row.len() {
                        consider(left, right + offset);
                        if restart {
                            consider(right + offset, left);
                        }
                    }
                }
            }
        }
        choice
    }

    pub(super) fn within_reach(span: u32, reference: u32) -> bool {
        if reference == 0 {
            return false;
        }
        let scaled = u64::from(span) * 1000;
        let base = u64::from(reference);
        scaled >= 901 * base && scaled <= 915 * base
    }

    pub(super) fn missed_target(span: u32, reference: u32, lower: u64) -> bool {
        if reference == 0 || lower >= u64::from(span) {
            return false;
        }
        [95_879u64, 97_232, 98_165].into_iter().any(|line| {
            let target = (u64::from(reference) * (2_000_001 - 2 * line)) / 2_000_000;
            let distance = u64::from(span).saturating_sub(target);
            lower <= target && distance > 0 && distance * 200 <= u64::from(reference)
        })
    }

    pub(super) fn polish<const EXTEND: bool>(
        model: &Model,
        schedule: &[Vec<(usize, u32)>],
        mut best: u32,
        limit: usize,
        mut seed: u64,
    ) -> Option<(Vec<Vec<(usize, u32)>>, u32)> {
        let mut graph = Graph::new(model);
        if !graph.load_schedule(model, schedule) || graph.dur.contains(&0) {
            return None;
        }
        let mut blocks = Vec::new();
        let mut flex = Vec::new();
        let mut tabu = vec![0; model.n_ops];
        let mut saved = None;
        let mut last_gain = 0;
        let mut restart = None;
        for iteration in 0..=limit {
            let Some(span) = graph.evaluate_js() else { break };
            if span < best {
                best = span;
                saved = Some((graph.to_schedule(model), span));
                last_gain = iteration;
            }
            if iteration == limit || restart.is_some_and(|start| iteration - start >= 1_000) {
                break;
            }
            if iteration % 32 == 0 && super::super::fuel_left() < 1_000_000_000 {
                break;
            }
            if restart.is_none() && iteration - last_gain >= limit / 3 {
                if !EXTEND || limit < 3_000 { break; }
                let incumbent = saved.as_ref().map_or(schedule, |(jobs, _)| jobs.as_slice());
                graph = Graph::new(model);
                if !graph.load_schedule(model, incumbent) || graph.evaluate_js().is_none() {
                    break;
                }
                tabu.fill(0);
                restart = Some(iteration);
            }
            graph.compute_tails_js();
            graph.critical_blocks_flex(model, &mut blocks, &mut flex, false);
            let Some(step) = select::<EXTEND>(&graph, &blocks, &tabu, iteration, best, &mut seed, restart.is_some()) else { break };
            graph.relocate_within(step.operation, step.target);
            let until = iteration + 5 + (step.score as usize % 7);
            tabu[step.operation] = until;
            tabu[step.other] = until;
        }
        saved
    }
}

pub(super) fn improve_reverse(
    challenge: &Challenge,
    incumbent: &Solution,
    best_span: u32,
    stop_at: u32,
    reference: u32,
    save: &dyn Fn(&Solution) -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    let mut reversed = challenge.clone();
    for route in &mut reversed.product_processing_times {
        route.reverse();
    }
    let Some(seed) = reflect_solution(&reversed, incumbent, best_span) else { return Ok(()) };
    let pre = preprocess::build_pre(&reversed)?;
    let bound = BoundState::new(&pre, reversed.num_machines);
    let iterations = if stop_at == 0 || best_span <= stop_at { SEED_ITERS } else { DEEP_ITERS };
    let tenure = (reversed.num_machines / 2).clamp(8, 24);
    let improved = job_shop::tabu_search_phase(
        &bound, &pre, &reversed, &seed, iterations, tenure, SEED_ITERS, &|_| Ok(()), 0,
    )?;
    let mut current = (seed, best_span);
    let mut forward = None;
    if let Some((candidate, span)) = improved {
        if let Some(original) = reflect_solution(challenge, &candidate, span) {
            if span < current.1 && challenge.evaluate_makespan(&original)? == span {
                save(&original)?;
                forward = Some(original);
                current = (candidate, span);
            }
        }
    }
    if current.1 as u64 <= bound.lb || super::fuel_left() < 1_000_000_000 {
        return Ok(());
    }
    let model = super::hybrid_engine::model::Model::build(&reversed);
    let limit = if stop_at != 0 && current.1 > stop_at { 24_000 } else { 6_000 };
    let salt = u64::from(current.1) | 1;
    if let Some((job_schedule, span)) =
        block_search::polish::<false>(&model, &current.0.job_schedule, current.1, limit, salt)
    {
        let mut candidate = Solution::new();
        candidate.job_schedule = job_schedule;
        if let Some(original) = reflect_solution(challenge, &candidate, span) {
            if span < current.1 && challenge.evaluate_makespan(&original)? == span {
                save(&original)?;
                forward = Some(original);
                current.1 = span;
            }
        }
    }
    if current.1 as u64 > bound.lb && block_search::within_reach(current.1, reference)
        && super::fuel_left() > 1_000_000_000
    {
        let model = super::hybrid_engine::model::Model::build(challenge);
        let schedule = &forward.as_ref().unwrap_or(incumbent).job_schedule;
        if let Some((job_schedule, span)) =
            block_search::polish::<true>(&model, schedule, current.1, 18_000, salt ^ 0x59D4)
        {
            let mut candidate = Solution::new();
            candidate.job_schedule = job_schedule;
            if span < current.1 && challenge.evaluate_makespan(&candidate)? == span {
                save(&candidate)?;
                current.1 = span;
                forward = Some(candidate);
            }
        }
    }
    if block_search::missed_target(current.1, reference, bound.lb)
        && super::fuel_left() > 1_000_000_000
    {
        let solution = forward.as_ref().unwrap_or(incumbent);
        let Some(seed) = reflect_solution(&reversed, solution, current.1) else { return Ok(()) };
        if let Some((job_schedule, span)) =
            block_search::polish::<true>(&model, &seed.job_schedule, current.1, 6_000, salt ^ 0xDC35)
        {
            let candidate = Solution { job_schedule };
            if let Some(original) = reflect_solution(challenge, &candidate, span) {
                if span < current.1 && challenge.evaluate_makespan(&original)? == span {
                    save(&original)?;
                }
            }
        }
    }
    Ok(())
}

fn lower_bound(pre: &types::Pre, machines: usize) -> u64 {
    let mut load = vec![0u64; machines];
    let mut longest = 0u64;
    for &product in &pre.job_products {
        let mut total = 0u64;
        for op in &pre.product_ops[product] {
            load[op.machine] += op.pt as u64;
            total += op.pt as u64;
        }
        longest = longest.max(total);
    }
    let mut critical = 0usize;
    for m in 1..machines { if load[m] > load[critical] { critical = m; } }
    if machines == 0 { return longest; }
    let mut lb = longest.max(load[critical]);
    let mut tasks: Vec<(u64, u64, u64, usize)> = Vec::new();
    for &product in &pre.job_products {
        let ops = &pre.product_ops[product];
        let total: u64 = ops.iter().map(|o| o.pt as u64).sum();
        let mut head = 0u64;
        for op in ops {
            let p = op.pt as u64;
            if op.machine == critical { tasks.push((head, p, total - head - p, tasks.len())); }
            head += p;
        }
    }
    tasks.sort_unstable_by_key(|&(r, _, _, id)| (r, id));
    let mut ready = std::collections::BinaryHeap::new();
    let mut i = 0usize;
    let mut t = 0u64;
    while i < tasks.len() || !ready.is_empty() {
        if ready.is_empty() && i < tasks.len() { t = t.max(tasks[i].0); }
        while i < tasks.len() && tasks[i].0 <= t {
            let (_, p, q, id) = tasks[i];
            ready.push((q, std::cmp::Reverse(id), p));
            i += 1;
        }
        let Some((q, id, p)) = ready.pop() else { break };
        if i < tasks.len() && tasks[i].0 < t + p {
            let next = tasks[i].0;
            ready.push((q, id, p - (next - t)));
            t = next;
        } else {
            t += p;
            lb = lb.max(t + q);
        }
    }
    lb
}

struct BoundState {
    lb: u64,
}

impl BoundState {
    fn new(pre: &types::Pre, machines: usize) -> Self {
        Self { lb: lower_bound(pre, machines) }
    }

    fn offer(&self, pre: &types::Pre, sol: &tig_challenges::job_scheduling::Solution) -> bool {
        let mut mk = 0u64;
        for (j, ops) in sol.job_schedule.iter().enumerate() {
            let product = pre.job_products[j];
            for (o, &(_, start)) in ops.iter().enumerate() {
                mk = mk.max(start as u64 + pre.product_ops[product][o].pt as u64);
            }
        }
        mk == self.lb
    }
}

#[derive(Debug)]
struct BoundReached;
impl std::fmt::Display for BoundReached {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str("bound reached") }
}
impl std::error::Error for BoundReached {}
const START_ITERS: usize = 70_000;
const SEED_ITERS: usize = 140_000;
const FINAL_ITERS: usize = 70_000;
const SBP_INC_ITERS: usize = 23_333;
const DEEP_ITERS: usize = 560_000;
const DIVERSE_STARTS: usize = 3;
const SBP_NODE_BUDGET: usize = 1_200;
const NUM_RESTARTS: usize = 150;
const BASELINE_TRIES: usize = 20;
const REFINE_TRIES: usize = 20;
const SBP_SEED_CYCLES: [usize; 2] = [4, 10];
const SBP_INC_ROUNDS: usize = 4;

mod types {
pub const NONE_USIZE: usize = usize::MAX;
pub const NONE_U32: u32 = u32::MAX;

pub const FLEX_FACTOR: f64 = 2.2;

#[derive(Clone, Copy)]
pub struct OpInfo {
    pub machine: usize,
    pub pt: u32,
    pub bn_avg: f64,
}

pub struct Pre {
    pub job_products: Vec<usize>,
    pub job_ops_len: Vec<usize>,
    pub product_ops: Vec<Vec<OpInfo>>,
    pub product_suf_min: Vec<Vec<u32>>,
    pub product_suf_bn: Vec<Vec<f64>>,
    pub product_next_min: Vec<Vec<u32>>,
    pub product_next_flag: Vec<Vec<f64>>,
    pub machine_load: Vec<f64>,
    pub avg_machine_load: f64,
    pub avg_op_min: f64,
    pub time_scale: f64,
    pub max_ops: usize,
    pub max_job_work: f64,
    pub max_job_bn: f64,
    pub reg_n: f64,
    pub flow_w: f64,
    pub job_flow_pref: Vec<f64>,
    pub jobshopness: f64,
    pub bn_focus: f64,
    pub load_cv: f64,
    pub slack_base: f64,
    pub total_ops: usize,
}

#[derive(Clone, Copy)]
pub struct Cand {
    pub job: usize,
    pub machine: usize,
    pub pt: u32,
    pub score: f64,
}

#[derive(Clone, Copy)]
pub enum GreedyRule {
    MostWork,
    MostOps,
    EarliestEnd,
    ShortestProc,
    LongestProc,
}

#[derive(Clone)]
pub struct DisjSchedule {
    pub n: usize,
    pub num_jobs: usize,
    pub num_machines: usize,
    pub job_offsets: Vec<usize>,
    pub job_succ: Vec<usize>,
    pub indeg_job: Vec<u16>,
    pub indeg_job_plus1: Vec<u16>,
    pub node_machine: Vec<usize>,
    pub node_pt: Vec<u32>,
    pub node_job: Vec<usize>,
    pub node_op: Vec<usize>,
    pub machine_seq: Vec<Vec<usize>>,
}

#[derive(Clone, Copy)]
pub struct NodeRec {
    pub pt: u32,
    pub job_succ: u32,
    pub machine_succ: u32,
    pub indeg: u32,
    pub best_pred: u32,
    pub machine_pred: u32,
}

pub struct EvalBuf {
    pub indeg: Vec<u16>,
    pub start: Vec<u32>,
    pub best_pred: Vec<usize>,
    pub machine_succ: Vec<usize>,
    pub stack: Vec<usize>,
    pub nd: Vec<NodeRec>,
}

impl EvalBuf {
    pub fn new(n: usize) -> Self {
        let empty = NodeRec { pt: 0, job_succ: NONE_U32, machine_succ: NONE_U32, indeg: 0, best_pred: NONE_U32, machine_pred: NONE_U32 };
        Self {
            indeg: vec![0u16; n + 1],
            start: vec![0u32; n + 1],
            best_pred: vec![NONE_USIZE; n + 1],
            machine_succ: vec![NONE_USIZE; n],
            stack: vec![0usize; n],
            nd: vec![empty; n + 1],
        }
    }
}

}
mod infra_shared {
use anyhow::{anyhow, Result};
use rand::{rngs::SmallRng, Rng, SeedableRng};
use tig_challenges::job_scheduling::*;
use super::types::*;

pub fn run_simple_greedy_baseline(challenge: &Challenge, pre: &Pre) -> Result<(Solution, u32)> {
    let job_total_work: Vec<f64> = pre.job_products.iter()
        .map(|&p| pre.product_ops[p].iter().map(|op| op.pt as f64).sum())
        .collect();
    let rules = [GreedyRule::MostWork, GreedyRule::MostOps, GreedyRule::EarliestEnd, GreedyRule::ShortestProc, GreedyRule::LongestProc];
    let mut best_mk = u32::MAX;
    let mut best_sol: Option<Solution> = None;
    for rule in rules {
        let (sol, mk) = run_greedy_rule(challenge, pre, &job_total_work, rule, None)?;
        if mk < best_mk { best_mk = mk; best_sol = Some(sol); }
    }
    let mut rng = SmallRng::from_seed(challenge.seed);
    for _ in 0..super::BASELINE_TRIES {
        let seed = rng.gen::<u64>();
        let rule = rules[rng.gen_range(0..rules.len())];
        let random_top_k = rng.gen_range(2..=5);
        let mut local_rng = SmallRng::seed_from_u64(seed);
        let (sol, mk) = run_greedy_rule(challenge, pre, &job_total_work, rule, Some((random_top_k, &mut local_rng)))?;
        if mk < best_mk { best_mk = mk; best_sol = Some(sol); }
    }
    Ok((best_sol.ok_or_else(|| anyhow!("No greedy solution"))?, best_mk))
}

#[derive(Clone, Copy)]
struct GCandidate { job: usize, priority: f64, end: u32, pt: u32 }

#[inline(always)]
fn greedy_priority(rule: GreedyRule, work_left: f64, ops_left: usize, pt: u32) -> f64 {
    match rule {
        GreedyRule::MostWork => work_left,
        GreedyRule::MostOps => ops_left as f64,
        GreedyRule::EarliestEnd => 0.0,
        GreedyRule::ShortestProc => -(pt as f64),
        GreedyRule::LongestProc => pt as f64,
    }
}

pub fn run_greedy_rule(
    challenge: &Challenge, pre: &Pre, job_total_work: &[f64],
    rule: GreedyRule, mut random_top_k: Option<(usize, &mut SmallRng)>,
) -> Result<(Solution, u32)> {
    let num_jobs = challenge.num_jobs;
    let num_machines = challenge.num_machines;
    let mut job_next_op = vec![0usize; num_jobs];
    let mut job_ready = vec![0u32; num_jobs];
    let mut machine_avail = vec![0u32; num_machines];
    let mut job_schedule: Vec<Vec<(usize, u32)>> = pre.job_ops_len.iter().map(|&len| Vec::with_capacity(len)).collect();
    let mut job_work_left = job_total_work.to_vec();
    let mut remaining = pre.total_ops;
    let mut time = 0u32;
    let eps = 1e-9;
    let mut available_machines: Vec<usize> = Vec::with_capacity(num_machines);
    let mut candidates: Vec<GCandidate> = Vec::with_capacity(num_jobs);

    while remaining > 0 {
        available_machines.clear();
        for m in 0..num_machines {
            if machine_avail[m] <= time { available_machines.push(m); }
        }
        if let Some((_, ref mut rng)) = random_top_k { use rand::seq::SliceRandom; available_machines.shuffle(*rng); }

        for &m in &available_machines {
            candidates.clear();
            let mut best: Option<GCandidate> = None;
            for j in 0..num_jobs {
                if job_next_op[j] >= pre.job_ops_len[j] || job_ready[j] > time { continue; }
                let op = pre.product_ops[pre.job_products[j]][job_next_op[j]];
                if op.machine != m { continue; }
                let end = time.max(machine_avail[m]) + op.pt;
                let priority = greedy_priority(rule, job_work_left[j], pre.job_ops_len[j] - job_next_op[j], op.pt);
                let cand = GCandidate { job: j, priority, end, pt: op.pt };
                if random_top_k.is_some() {
                    candidates.push(cand);
                } else {
                    let better = match best {
                        Some(b) => {
                            if (cand.priority - b.priority).abs() > eps { cand.priority > b.priority }
                            else if cand.end != b.end { cand.end < b.end }
                            else if cand.pt != b.pt { cand.pt < b.pt }
                            else { cand.job < b.job }
                        }
                        None => true,
                    };
                    if better { best = Some(cand); }
                }
            }
            let chosen = if let Some((top_k, ref mut rng)) = random_top_k {
                if candidates.is_empty() { continue; }
                candidates.sort_by(|a, b| {
                    if (b.priority - a.priority).abs() > eps { b.priority.partial_cmp(&a.priority).unwrap() }
                    else if a.end != b.end { a.end.cmp(&b.end) }
                    else if a.pt != b.pt { a.pt.cmp(&b.pt) }
                    else { a.job.cmp(&b.job) }
                });
                let top = candidates.len().min(top_k);
                candidates[rng.gen_range(0..top)]
            } else {
                let Some(best) = best else { continue };
                best
            };
            let j = chosen.job;
            let st = time.max(machine_avail[m]);
            let end = st + chosen.pt;
            job_schedule[j].push((m, st));
            job_next_op[j] += 1;
            job_ready[j] = end;
            machine_avail[m] = end;
            job_work_left[j] -= chosen.pt as f64;
            if job_work_left[j] < 0.0 { job_work_left[j] = 0.0; }
            remaining -= 1;
        }

        if remaining == 0 { break; }
        let mut next = u32::MAX;
        for &t in &machine_avail { if t > time && t < next { next = t; } }
        for j in 0..num_jobs { if job_next_op[j] < pre.job_ops_len[j] && job_ready[j] > time && job_ready[j] < next { next = job_ready[j]; } }
        if next == u32::MAX { return Err(anyhow!("Greedy baseline stuck")); }
        time = next;
    }
    let mk = job_ready.iter().copied().max().unwrap_or(0);
    Ok((Solution { job_schedule }, mk))
}

pub fn build_disj_from_solution(pre: &Pre, challenge: &Challenge, sol: &Solution) -> Result<DisjSchedule> {
    let num_jobs = challenge.num_jobs;
    let num_machines = challenge.num_machines;
    let mut job_offsets = vec![0usize; num_jobs + 1];
    for j in 0..num_jobs { job_offsets[j + 1] = job_offsets[j] + pre.job_ops_len[j]; }
    let n = job_offsets[num_jobs];
    if n == 0 { return Err(anyhow!("No operations")); }
    let mut node_machine = vec![0usize; n];
    let mut node_pt = vec![0u32; n];
    let mut node_job = vec![0usize; n];
    let mut node_op = vec![0usize; n];
    let mut per_machine: Vec<Vec<(u32, usize)>> = vec![Vec::new(); num_machines];
    for job in 0..num_jobs {
        let expected = pre.job_ops_len[job];
        if sol.job_schedule[job].len() != expected { return Err(anyhow!("Invalid solution: job {} ops len mismatch", job)); }
        let product = pre.job_products[job];
        for op_idx in 0..expected {
            let id = job_offsets[job] + op_idx;
            let (m, st) = sol.job_schedule[job][op_idx];
            let op = pre.product_ops[product][op_idx];
            if m != op.machine || m >= num_machines { return Err(anyhow!("Invalid solution: machine mismatch")); }
            node_machine[id] = m;
            node_pt[id] = op.pt;
            node_job[id] = job;
            node_op[id] = op_idx;
            per_machine[m].push((st, id));
        }
    }
    let mut machine_seq: Vec<Vec<usize>> = Vec::with_capacity(num_machines);
    for m in 0..num_machines {
        per_machine[m].sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        machine_seq.push(per_machine[m].iter().map(|&(_, id)| id).collect());
    }
    let mut job_succ = vec![NONE_USIZE; n];
    let mut indeg_job = vec![0u16; n];
    for job in 0..num_jobs {
        let len = pre.job_ops_len[job];
        let base = job_offsets[job];
        for k in 0..len { let id = base + k; if k + 1 < len { job_succ[id] = id + 1; indeg_job[id + 1] = indeg_job[id + 1].saturating_add(1); } }
    }
    let mut indeg_job_plus1 = indeg_job.clone();
    for d in indeg_job_plus1.iter_mut() { *d += 1; }
    Ok(DisjSchedule { n, num_jobs, num_machines, job_offsets, job_succ, indeg_job, indeg_job_plus1, node_machine, node_pt, node_job, node_op, machine_seq })
}

fn prepare_eval(ds: &DisjSchedule, buf: &mut EvalBuf) {
    buf.indeg[..ds.n].copy_from_slice(&ds.indeg_job_plus1);
    buf.start.fill(0);
    for seq in &ds.machine_seq {
        if seq.is_empty() { continue; }
        buf.indeg[seq[0]] -= 1;
        let mut prev = seq[0];
        for &v in &seq[1..] {
            buf.machine_succ[prev] = v;
            prev = v;
        }
        buf.machine_succ[prev] = NONE_USIZE;
    }
}

pub fn eval_disj(ds: &DisjSchedule, buf: &mut EvalBuf) -> Option<(u32, usize)> {
    let n = ds.n;
    prepare_eval(ds, buf);
    let mut sl = 0usize;
    for j in 0..ds.num_jobs {
        let h = ds.job_offsets[j];
        if h < ds.job_offsets[j + 1] && buf.indeg[h] == 0 {
            buf.best_pred[h] = NONE_USIZE;
            buf.stack[sl] = h;
            sl += 1;
        }
    }
    let mut processed = 0usize;
    let mut mk = 0u32;
    let mut mk_node = 0usize;
    // SAFETY: start, indeg and best_pred have n + 1 slots; absent links map to sentinel n; operation arrays have n slots.
    unsafe {
        let start = buf.start.as_mut_ptr();
        let indeg = buf.indeg.as_mut_ptr();
        let stack = buf.stack.as_mut_ptr();
        let bp = buf.best_pred.as_mut_ptr();
        let msucc = buf.machine_succ.as_ptr();
        let jsucc = ds.job_succ.as_ptr();
        let pt = ds.node_pt.as_ptr();
        while sl > 0 {
            sl -= 1;
            let u = *stack.add(sl);
            processed += 1;
            let end_u = (*start.add(u)).saturating_add(*pt.add(u));
            let up = end_u > mk;
            mk_node = if up { u } else { mk_node };
            mk = mk.max(end_u);
            for s in [(*jsucc.add(u)).min(n), (*msucc.add(u)).min(n)] {
                let t = *start.add(s) < end_u;
                *start.add(s) = (*start.add(s)).max(end_u);
                *bp.add(s) = if t { u } else { *bp.add(s) };
                let d = (*indeg.add(s)).wrapping_sub(1);
                *indeg.add(s) = d;
                *stack.add(sl) = s;
                sl += (d == 0) as usize;
                *indeg.add(n) = u16::MAX;
            }
        }
    }
    if processed != n { return None; }
    Some((mk, mk_node))
}

pub fn disj_to_solution(pre: &Pre, ds: &DisjSchedule, start: &[u32]) -> Solution {
    let num_jobs = ds.num_jobs;
    let mut job_schedule: Vec<Vec<(usize, u32)>> = Vec::with_capacity(num_jobs);
    for j in 0..num_jobs {
        let len = pre.job_ops_len[j];
        let base = ds.job_offsets[j];
        let mut v = Vec::with_capacity(len);
        for k in 0..len { let id = base + k; v.push((ds.node_machine[id], start[id])); }
        job_schedule.push(v);
    }
    Solution { job_schedule }
}

pub fn job_bias_from_solution(pre: &Pre, sol: &Solution) -> Vec<f64> {
    let num_jobs = pre.job_ops_len.len();
    let mut completion = vec![0u32; num_jobs];
    let mut makespan = 0u32;
    for job in 0..num_jobs {
        let product = pre.job_products[job];
        let mut end_j = 0u32;
        for (op_idx, &(_, st)) in sol.job_schedule[job].iter().enumerate() {
            end_j = end_j.max(st.saturating_add(pre.product_ops[product][op_idx].pt));
        }
        completion[job] = end_j;
        makespan = makespan.max(end_j);
    }
    let denom = (makespan as f64).max(1.0);
    let exp = 3.0 + 0.6 * pre.jobshopness;
    completion.into_iter().map(|c| ((c as f64) / denom).powf(exp).clamp(0.0, 1.0)).collect()
}

pub fn machine_penalty_from_solution(pre: &Pre, sol: &Solution, num_machines: usize) -> Vec<f64> {
    let num_jobs = pre.job_ops_len.len();
    let mut m_end = vec![0u32; num_machines];
    let mut m_sum = vec![0u64; num_machines];
    let mut makespan = 0u32;
    for job in 0..num_jobs {
        let product = pre.job_products[job];
        for (op_idx, &(m, st)) in sol.job_schedule[job].iter().enumerate() {
            let pt = pre.product_ops[product][op_idx].pt;
            let end = st.saturating_add(pt);
            if end > m_end[m] { m_end[m] = end; }
            m_sum[m] = m_sum[m].saturating_add(pt as u64);
            makespan = makespan.max(end);
        }
    }
    let mk = (makespan as f64).max(1.0);
    let total: u64 = m_sum.iter().copied().sum();
    let avg = ((total as f64) / (num_machines as f64).max(1.0)).max(1.0);
    let w_load = if pre.jobshopness > 0.45 { (0.20 + 0.12 * pre.jobshopness).clamp(0.18, 0.58) } else { 0.0 };
    let w_end = 1.0 - w_load;
    let exp = 2.0 + 0.55 * pre.jobshopness;
    let mut mp = vec![0.0f64; num_machines];
    for m in 0..num_machines {
        let endn = (m_end[m] as f64 / mk).clamp(0.0, 1.0);
        let loadr = ((m_sum[m] as f64) / avg).max(0.0);
        let loadn = (loadr / (loadr + 1.0)).clamp(0.0, 1.0);
        let mix = (w_end * endn + w_load * loadn).clamp(0.0, 1.0);
        mp[m] = mix.powf(exp).clamp(0.0, 1.0);
    }
    mp
}

pub fn push_top_solutions(top: &mut Vec<(Solution, u32)>, sol: &Solution, mk: u32, cap: usize) {
    let pos = top.binary_search_by_key(&mk, |(_, m)| *m).unwrap_or_else(|e| e);
    top.insert(pos, (sol.clone(), mk));
    if top.len() > cap { top.truncate(cap); }
}

#[inline]
pub fn push_top_k(top: &mut Vec<Cand>, c: Cand, k: usize) {
    if k == 0 { return; }
    let mut pos = top.len();
    while pos > 0 && top[pos - 1].score < c.score { pos -= 1; }
    if pos >= k { return; }
    top.insert(pos, c);
    if top.len() > k { top.pop(); }
}
}
mod preprocess {
use anyhow::{anyhow, Result};
use tig_challenges::job_scheduling::*;
use super::types::*;

fn flow_makespan(seq: &[usize], pt: &[Vec<u32>], comp: &mut [u32]) -> u32 {
    comp.fill(0);
    for &j in seq {
        let row = &pt[j];
        if row.is_empty() { continue; }
        comp[0] = comp[0].saturating_add(row[0]);
        for k in 1..row.len() {
            comp[k] = comp[k].max(comp[k - 1]).saturating_add(row[k]);
        }
    }
    *comp.last().unwrap_or(&0)
}

pub fn build_pre(challenge: &Challenge) -> Result<Pre> {
    let num_jobs = challenge.num_jobs;
    let num_machines = challenge.num_machines;

    let mut job_products = Vec::with_capacity(num_jobs);
    for (p, &cnt) in challenge.jobs_per_product.iter().enumerate() {
        for _ in 0..cnt { job_products.push(p); }
    }
    if job_products.len() != num_jobs {
        return Err(anyhow!("jobs_per_product sum mismatch"));
    }
    let num_products = challenge.product_processing_times.len();

    let mut product_ops: Vec<Vec<OpInfo>> = Vec::with_capacity(num_products);
    let mut machine_load = vec![0.0f64; num_machines];
    let mut total_ops: usize = 0;
    let mut total_work: f64 = 0.0;
    let mut max_ops: usize = 1;
    let mut max_job_work: f64 = 1.0;

    for (p, ops) in challenge.product_processing_times.iter().enumerate() {
        max_ops = max_ops.max(ops.len());
        let mut ops_info: Vec<OpInfo> = Vec::with_capacity(ops.len());
        let mut sum_pt: u64 = 0;
        let mut sum_pt_f: f64 = 0.0;
        for op in ops {
            if op.len() != 1 {
                return Err(anyhow!("expected exactly one eligible machine per operation"));
            }
            let (&m, &pt) = op.iter().next().unwrap();
            if m >= num_machines {
                return Err(anyhow!("machine id out of range"));
            }
            sum_pt += pt as u64;
            sum_pt_f += pt as f64;
            ops_info.push(OpInfo { machine: m, pt, bn_avg: 0.0 });
        }
        max_job_work = max_job_work.max(sum_pt_f);
        let cnt_f = challenge.jobs_per_product[p] as f64;
        total_ops += ops_info.len() * challenge.jobs_per_product[p];
        total_work += (sum_pt as f64) * cnt_f;
        for oi in &ops_info {
            machine_load[oi.machine] += (oi.pt as f64) * cnt_f;
        }
        product_ops.push(ops_info);
    }

    let job_ops_len: Vec<usize> = job_products.iter().map(|&p| product_ops[p].len()).collect();
    let avg_machine_load = (total_work / (num_machines as f64).max(1.0)).max(1.0);
    let avg_op_min = (total_work / (total_ops as f64).max(1.0)).max(1.0);
    let reg_n = (avg_op_min * 2.6 / avg_op_min.max(1.0)).clamp(0.0, 6.0);

    let load_cv = {
        let mean = avg_machine_load.max(1e-9);
        let mut var = 0.0f64;
        for &x in &machine_load {
            let d = (x / mean) - 1.0;
            var += d * d;
        }
        (var / (num_machines as f64)).sqrt().clamp(0.0, 2.5)
    };

    let mut flow_sum = 0.0f64;
    let mut flow_cnt = 0usize;
    let mut counts = vec![0u32; num_machines];
    for op_idx in 0..max_ops {
        counts.fill(0);
        let mut tot = 0u32;
        for p in 0..num_products {
            if op_idx >= product_ops[p].len() { continue; }
            let w = challenge.jobs_per_product[p] as u32;
            if w == 0 { continue; }
            let bm = product_ops[p][op_idx].machine;
            counts[bm] = counts[bm].saturating_add(w);
            tot = tot.saturating_add(w);
        }
        if tot > 0 {
            let mx = counts.iter().copied().max().unwrap_or(0);
            flow_sum += (mx as f64) / (tot as f64);
            flow_cnt += 1;
        }
    }
    let flow_like = if flow_cnt > 0 { (flow_sum / (flow_cnt as f64)).clamp(0.0, 1.0) } else { 0.5 };
    let jobshopness = (1.0 - flow_like).clamp(0.0, 1.0);

    let mut machine_weight = vec![1.0f64; num_machines];
    {
        let mean = avg_machine_load.max(1e-9);
        let exp = (1.10 + 0.35 * load_cv + 0.20 * jobshopness).clamp(1.05, 1.70);
        for m in 0..num_machines {
            let r = (machine_load[m] / mean).max(0.05);
            machine_weight[m] = r.powf(exp).clamp(0.55, 3.75);
        }
    }

    let bn_focus = (2.6 * (1.0 + 0.55 * load_cv) * (0.85 + 0.55 * jobshopness)).clamp(0.6, 3.4);

    let mut product_suf_min: Vec<Vec<u32>> = Vec::with_capacity(product_ops.len());
    let mut product_suf_bn: Vec<Vec<f64>> = Vec::with_capacity(product_ops.len());
    let mut product_next_min: Vec<Vec<u32>> = Vec::with_capacity(product_ops.len());
    let mut product_next_flag: Vec<Vec<f64>> = Vec::with_capacity(product_ops.len());
    let mut max_job_bn: f64 = 1e-9;
    for ops in product_ops.iter_mut() {
        let n = ops.len();
        let mut suf_m = vec![0u32; n + 1];
        let mut suf_bn = vec![0.0f64; n + 1];
        let mut nxt_m = vec![0u32; n + 1];
        let mut nxt_flag = vec![0.0f64; n + 1];
        for i in (0..n).rev() {
            let oi = &mut ops[i];
            oi.bn_avg = (oi.pt as f64) * machine_weight[oi.machine];
            suf_m[i] = suf_m[i + 1].saturating_add(oi.pt);
            suf_bn[i] = suf_bn[i + 1] + oi.bn_avg;
            if i + 1 < n {
                nxt_m[i] = ops[i + 1].pt;
                nxt_flag[i] = 1.0;
            }
        }
        max_job_bn = max_job_bn.max(suf_bn[0]);
        product_suf_min.push(suf_m);
        product_suf_bn.push(suf_bn);
        product_next_min.push(nxt_m);
        product_next_flag.push(nxt_flag);
    }

    let time_scale = (avg_machine_load * (2.65 + 0.15 * load_cv + 0.10 * jobshopness)).max(1.0);

    let mut job_flow_pref = vec![0.0f64; num_jobs];
    let use_flow_pref = flow_like > 0.82 && jobshopness < 0.38 && max_ops >= 2;
    if use_flow_pref {
        let m = max_ops.max(1);
        let mut job_pt: Vec<Vec<u32>> = Vec::with_capacity(num_jobs);
        for j in 0..num_jobs {
            let ops = &product_ops[job_products[j]];
            let mut v = vec![0u32; m];
            for s in 0..m.min(ops.len()) { v[s] = ops[s].pt; }
            job_pt.push(v);
        }
        let mut jobs2: Vec<usize> = (0..num_jobs).collect();
        jobs2.sort_unstable_by(|&a, &b| {
            let sa: u32 = job_pt[a].iter().copied().sum();
            let sb: u32 = job_pt[b].iter().copied().sum();
            sb.cmp(&sa).then_with(|| a.cmp(&b))
        });
        let mut perm: Vec<usize> = Vec::with_capacity(num_jobs);
        let mut comp = vec![0u32; m];
        let mut tmp: Vec<usize> = Vec::with_capacity(num_jobs);
        for &j in &jobs2 {
            if perm.is_empty() { perm.push(j); continue; }
            let mut best_mk = u32::MAX;
            let mut best_pos = 0usize;
            for pos in 0..=perm.len() {
                tmp.clear();
                tmp.extend_from_slice(&perm[..pos]);
                tmp.push(j);
                tmp.extend_from_slice(&perm[pos..]);
                let mk = flow_makespan(&tmp, &job_pt, &mut comp);
                if mk < best_mk { best_mk = mk; best_pos = pos; }
            }
            perm.insert(best_pos, j);
        }
        let n1 = (num_jobs.saturating_sub(1)) as f64;
        for (pos, &j) in perm.iter().enumerate() {
            job_flow_pref[j] = if n1 > 0.0 { 1.0 - (pos as f64) / n1 } else { 1.0 };
        }
    }
    let flow_w = if use_flow_pref {
        let t = ((flow_like - 0.82) / 0.18).clamp(0.0, 1.0);
        (0.10 + 0.26 * t).clamp(0.10, 0.36)
    } else {
        0.0
    };
    let slack_base = (0.04 + 0.14 * jobshopness).clamp(0.03, 0.22);

    Ok(Pre {
        job_products,
        job_ops_len,
        product_ops,
        product_suf_min,
        product_suf_bn,
        product_next_min,
        product_next_flag,
        machine_load,
        avg_machine_load,
        avg_op_min,
        time_scale,
        max_ops: max_ops.max(1),
        max_job_work: max_job_work.max(1.0),
        max_job_bn: max_job_bn.max(1e-9),
        reg_n,
        flow_w,
        job_flow_pref,
        jobshopness,
        bn_focus,
        load_cv,
        slack_base,
        total_ops,
    })
}
}
mod job_shop {
use anyhow::{anyhow, Result};
use rand::{rngs::SmallRng, Rng, SeedableRng};
use tig_challenges::job_scheduling::*;
use super::types::*;
use super::infra_shared::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Rule {
    Adaptive, BnHeavy, EndTight, CriticalPath, MostWork, EarlyEnd, Regret, ShortestProc,
}

const RULES: [Rule; 8] = [Rule::Adaptive, Rule::BnHeavy, Rule::EndTight, Rule::CriticalPath, Rule::MostWork, Rule::EarlyEnd, Rule::Regret, Rule::ShortestProc];

#[inline]
fn rule_idx(r: Rule) -> usize {
    match r { Rule::Adaptive => 0, Rule::BnHeavy => 1, Rule::EndTight => 2, Rule::CriticalPath => 3, Rule::MostWork => 4, Rule::EarlyEnd => 5, Rule::Regret => 6, Rule::ShortestProc => 7 }
}

struct CandCtx {
    job: usize,
    product: usize,
    op_idx: usize,
    ops_rem: usize,
    pt: u32,
    time: u32,
    target_mk: Option<u32>,
    end: u32,
    progress: f64,
    job_bias: f64,
    machine_penalty: f64,
    dynamic_load: f64,
    jitter: f64,
}

#[inline]
fn slack_urgency(pre: &Pre, target_mk: Option<u32>, time: u32, product: usize, op_idx: usize) -> f64 {
    let Some(tgt) = target_mk else { return 0.0 };
    let lb = (time as u64).saturating_add(pre.product_suf_min[product][op_idx] as u64);
    let slack = (tgt as i64) - (lb as i64);
    let scale = (0.70 * pre.avg_op_min).max(1.0);
    let pos = (slack.max(0) as f64) / scale;
    let neg = ((-slack).max(0) as f64) / scale;
    (1.0 / (1.0 + pos)).clamp(0.0, 1.0) + (0.35 * neg).min(3.0)
}

#[inline(always)]
fn progress_phase(progress: f64) -> u8 {
    if progress < 0.34 { 0 } else if progress < 0.72 { 1 } else { 2 }
}

#[inline(always)]
fn rem_min_n(pre: &Pre, c: &CandCtx) -> f64 {
    (pre.product_suf_min[c.product][c.op_idx] as f64) / pre.avg_machine_load.max(1.0)
}

#[inline(always)]
fn rem_avg_n(pre: &Pre, c: &CandCtx) -> f64 {
    (pre.product_suf_min[c.product][c.op_idx] as f64) / pre.max_job_work.max(1e-9)
}

#[inline(always)]
fn ops_n(pre: &Pre, c: &CandCtx) -> f64 {
    (c.ops_rem as f64) / (pre.max_ops as f64).max(1.0)
}

#[inline(always)]
fn end_n(pre: &Pre, c: &CandCtx) -> f64 {
    (c.end as f64) / pre.time_scale.max(1.0)
}

#[inline(always)]
fn proc_n(pre: &Pre, c: &CandCtx) -> f64 {
    (c.pt as f64) / pre.avg_op_min.max(1.0)
}

#[inline(always)]
fn density_n(pre: &Pre, c: &CandCtx) -> f64 {
    let rem_min = pre.product_suf_min[c.product][c.op_idx] as f64;
    ((rem_min / (c.ops_rem as f64).max(1.0)) / pre.avg_op_min.max(1.0)).clamp(0.0, 4.0)
}

#[inline(always)]
fn next_term_raw(pre: &Pre, c: &CandCtx) -> f64 {
    let next_min_n = (pre.product_next_min[c.product][c.op_idx] as f64) / pre.avg_machine_load.max(1.0);
    0.55 * next_min_n + 0.45 * pre.product_next_flag[c.product][c.op_idx]
}

#[inline(always)]
fn flow_term(pre: &Pre, c: &CandCtx, gain: f64) -> f64 {
    pre.flow_w * pre.job_flow_pref[c.job] * gain
}

#[inline(always)]
fn early_gain(progress: f64) -> f64 {
    0.65 + 0.70 * (1.0 - progress)
}

#[inline(always)]
fn next_w_base(progress: f64) -> f64 {
    0.12 + progress * progress * 0.28
}

#[inline]
fn score_critical_path(pre: &Pre, c: &CandCtx) -> f64 {
    let slack_u = slack_urgency(pre, c.target_mk, c.time, c.product, c.op_idx);
    let slack_w = pre.slack_base * (0.25 + 0.75 * c.progress);
    let slack_reg_boost = 1.0 + 0.40 * pre.reg_n * c.progress;
    let next_term = next_w_base(c.progress) * 0.30 * next_term_raw(pre, c);
    let slack_term = slack_w * slack_u * slack_reg_boost;
    1.03 * rem_min_n(pre, c) + 0.10 * ops_n(pre, c) + 0.24 + 0.20 * FLEX_FACTOR + next_term + 0.10 * slack_term
        - 0.70 * end_n(pre, c) + 0.45 * c.job_bias + flow_term(pre, c, early_gain(c.progress)) + c.jitter
}

#[inline]
fn score_most_work(pre: &Pre, c: &CandCtx) -> f64 {
    let next_term = next_w_base(c.progress) * 0.25 * next_term_raw(pre, c);
    1.00 * rem_avg_n(pre, c) + 0.12 * ops_n(pre, c) + 0.18 + 0.15 * FLEX_FACTOR + next_term
        - 0.62 * end_n(pre, c) + 0.45 * c.job_bias + flow_term(pre, c, early_gain(c.progress)) + c.jitter
}

#[inline]
fn score_early_end(pre: &Pre, c: &CandCtx) -> f64 {
    let next_term = next_w_base(c.progress) * 0.20 * next_term_raw(pre, c);
    1.00 + 0.28 * rem_min_n(pre, c) + 0.22 + next_term
        - 0.55 * end_n(pre, c) + 0.35 * c.job_bias + flow_term(pre, c, early_gain(c.progress)) + c.jitter
}

#[inline]
fn score_shortest_proc(pre: &Pre, c: &CandCtx) -> f64 {
    let next_term = next_w_base(c.progress) * 0.20 * next_term_raw(pre, c);
    -1.00 * proc_n(pre, c) + 0.25 * rem_min_n(pre, c) + 0.12 + next_term
        - 0.20 * end_n(pre, c) + 0.25 * c.job_bias + flow_term(pre, c, early_gain(c.progress)) + c.jitter
}

#[inline]
fn score_regret(pre: &Pre, c: &CandCtx) -> f64 {
    let next_term = next_w_base(c.progress) * 0.25 * next_term_raw(pre, c);
    1.05 * pre.reg_n + 0.55 * rem_min_n(pre, c) + 0.22 + next_term
        - 0.68 * end_n(pre, c) + 0.35 * c.job_bias + flow_term(pre, c, early_gain(c.progress)) + c.jitter
}

#[inline]
fn score_end_tight(pre: &Pre, c: &CandCtx) -> f64 {
    let js = pre.jobshopness;
    let mpen = c.machine_penalty.clamp(0.0, 1.0);
    let phase = progress_phase(c.progress);
    let (cp_w, phase_reg_w, next_w, end_w, flow_gain, slack_w, proc_w, flex_w, scarcity_w, mpen_w) = match phase {
        0 => (1.00 + 0.18 * js, 0.32 + 0.28 * js, 0.17 * (0.80 + 0.40 * js), 0.92, 1.24, 0.0, 0.18, 0.24 * FLEX_FACTOR, 0.14, 0.08 * FLEX_FACTOR),
        1 => (1.15 + 0.30 * js, 0.50 + 0.40 * js, 0.24 * (0.90 + 0.50 * js), 1.18, 0.96, pre.slack_base * (0.40 + 0.30 * js), 0.20, 0.30 * FLEX_FACTOR, 0.18, 0.10 * FLEX_FACTOR),
        _ => (1.30 + 0.32 * js, 0.72 + 0.42 * js, 0.18 * (0.70 + 0.45 * js), 1.58, 0.72, pre.slack_base * (0.92 + 0.34 * js), 0.24, 0.34 * FLEX_FACTOR, 0.20, 0.12 * FLEX_FACTOR),
    };
    let slack_term = if slack_w > 0.0 {
        let slack_u = slack_urgency(pre, c.target_mk, c.time, c.product, c.op_idx);
        let reg_boost = if phase == 2 { 0.50 } else { 0.30 };
        slack_w * slack_u * (1.0 + reg_boost * pre.reg_n)
    } else { 0.0 };
    let next_term = next_w * next_term_raw(pre, c);
    cp_w * rem_min_n(pre, c) + 0.12 * rem_avg_n(pre, c) + 0.08 * ops_n(pre, c) + scarcity_w + flex_w
        + (phase_reg_w * FLEX_FACTOR) * pre.reg_n + next_term + slack_term
        - end_w * end_n(pre, c) - proc_w * proc_n(pre, c) - mpen_w * mpen
        + 0.55 * c.job_bias + flow_term(pre, c, flow_gain) + c.jitter
}

#[inline]
fn score_bn_heavy(pre: &Pre, c: &CandCtx) -> f64 {
    let js = pre.jobshopness;
    let bn_n = pre.product_suf_bn[c.product][c.op_idx] / pre.max_job_bn.max(1e-9);
    let load_n = c.dynamic_load / pre.avg_machine_load.max(1e-9);
    let mpen = c.machine_penalty.clamp(0.0, 1.0);
    let phase = progress_phase(c.progress);
    let (bn_w, end_w, phase_reg_w, load_w, density_w, next_w, flow_gain, slack_w, proc_w, mpen_w, scarcity_w) = match phase {
        0 => ((0.44 + 0.26 * js) * pre.bn_focus, 0.58, 0.28 + 0.18 * js, (0.65 + 0.18 * js) * FLEX_FACTOR, 0.12, 0.16 * (0.70 + 0.50 * js), 1.26, 0.0, 0.16, (0.08 + 0.16 * js) * FLEX_FACTOR * 0.95, 0.16),
        1 => ((0.88 + 0.55 * js) * pre.bn_focus, 0.82, 0.60 + 0.25 * js, (0.55 + 0.24 * js) * FLEX_FACTOR, 0.22, 0.23 * (0.70 + 0.65 * js), 0.98, 0.0, 0.18, (0.12 + 0.30 * js) * FLEX_FACTOR * 0.95, 0.18),
        _ => ((0.60 + 0.30 * js) * pre.bn_focus, 1.10, 0.70 + 0.30 * js, (0.18 + 0.08 * js) * FLEX_FACTOR, 0.16, 0.18 * (0.55 + 0.55 * js), 0.70, pre.slack_base * (0.55 + 0.50 * js), 0.20, (0.14 + 0.34 * js) * FLEX_FACTOR, 0.20),
    };
    let slack_term = if slack_w > 0.0 {
        let slack_u = slack_urgency(pre, c.target_mk, c.time, c.product, c.op_idx);
        slack_w * slack_u * (1.0 + 0.45 * pre.reg_n)
    } else { 0.0 };
    let next_term = next_w * next_term_raw(pre, c);
    0.94 * rem_min_n(pre, c) + 0.30 * rem_avg_n(pre, c) + bn_w * bn_n + density_w * density_n(pre, c) + 0.10 * ops_n(pre, c)
        + 0.64 * FLEX_FACTOR + load_w * load_n + (phase_reg_w * FLEX_FACTOR) * pre.reg_n + scarcity_w + next_term + slack_term
        - end_w * end_n(pre, c) - proc_w * proc_n(pre, c) - mpen_w * mpen
        + 0.60 * c.job_bias + flow_term(pre, c, flow_gain) + c.jitter
}

#[inline]
fn score_adaptive(pre: &Pre, c: &CandCtx) -> f64 {
    let js = pre.jobshopness;
    let fl = 1.0 - js;
    let bn_n = pre.product_suf_bn[c.product][c.op_idx] / pre.max_job_bn.max(1e-9);
    let load_n = c.dynamic_load / pre.avg_machine_load.max(1e-9);
    let mpen = c.machine_penalty.clamp(0.0, 1.0);
    let phase = progress_phase(c.progress);
    let (bn_w, end_w, phase_reg_w, load_w, density_w, next_w, flow_gain, slack_w, proc_w, mpen_w, scarcity_w) = match phase {
        0 => ((0.20 + 0.18 * js) * pre.bn_focus, 0.86 * fl + 0.72 * js, 0.24 * fl + 0.46 * js, (0.60 * fl + 0.92 * js) * FLEX_FACTOR, 0.05 * fl + 0.12 * js, 0.16 * (0.65 * fl + 1.20 * js), 1.28, 0.0, 0.18 * fl + 0.14 * js, (0.05 * fl + 0.16 * js) * FLEX_FACTOR, 0.12 * FLEX_FACTOR),
        1 => ((0.48 + 0.42 * js) * pre.bn_focus, 1.00 * fl + 0.92 * js, 0.48 * fl + 0.78 * js, (0.42 * fl + 0.72 * js) * FLEX_FACTOR, 0.08 * fl + 0.20 * js, 0.23 * (0.55 * fl + 1.50 * js), 0.98, 0.0, 0.16 * fl + 0.12 * js, (0.08 * fl + 0.28 * js) * FLEX_FACTOR, 0.18 * FLEX_FACTOR),
        _ => ((0.34 + 0.30 * js) * pre.bn_focus, 1.22 + 0.28 * js, 0.72 * fl + 0.96 * js, (0.18 * fl + 0.32 * js) * FLEX_FACTOR, 0.04 * fl + 0.16 * js, 0.18 * (0.40 * fl + 1.25 * js), 0.72, pre.slack_base * (0.95 + 0.30 * js), 0.12 * fl + 0.10 * js, (0.10 * fl + 0.34 * js) * FLEX_FACTOR, 0.24 * FLEX_FACTOR),
    };
    let slack_term = if slack_w > 0.0 {
        let slack_u = slack_urgency(pre, c.target_mk, c.time, c.product, c.op_idx);
        slack_w * slack_u * (1.0 + 0.55 * pre.reg_n)
    } else { 0.0 };
    let next_term = next_w * next_term_raw(pre, c);
    1.03 * rem_min_n(pre, c) + 0.48 * rem_avg_n(pre, c) + bn_w * bn_n + density_w * density_n(pre, c) + 0.08 * ops_n(pre, c)
        + 0.60 * FLEX_FACTOR + load_w * load_n + (phase_reg_w * FLEX_FACTOR) * pre.reg_n + scarcity_w + next_term + slack_term
        - end_w * end_n(pre, c) - proc_w * proc_n(pre, c) - mpen_w * mpen
        + (0.60 + 0.06 * js) * c.job_bias + flow_term(pre, c, flow_gain) + c.jitter
}

#[inline]
fn score_candidate<const RULE: u8>(pre: &Pre, c: &CandCtx) -> f64 {
    match RULE {
        0 => score_adaptive(pre, c),
        1 => score_bn_heavy(pre, c),
        2 => score_end_tight(pre, c),
        3 => score_critical_path(pre, c),
        4 => score_most_work(pre, c),
        5 => score_early_end(pre, c),
        6 => score_regret(pre, c),
        _ => score_shortest_proc(pre, c),
    }
}

fn choose_rule_bandit(rng: &mut SmallRng, rule_best: &[u32], rule_tries: &[u32], global_best: u32, margin: u32, stuck: usize, late_phase: bool) -> Rule {
    let mut best_seen = global_best;
    for &mk in rule_best { if mk < best_seen { best_seen = mk; } }
    let scale = (margin as f64).max(1.0);
    let s = ((stuck as f64) / 140.0).clamp(0.0, 1.0);
    let explore_mix = (0.10 + 0.55 * s).clamp(0.10, 0.65);
    let mut w = [0.0f64; 8];
    for (i, &r) in RULES.iter().enumerate() {
        let idx = rule_idx(r);
        let mk = rule_best[idx];
        let t = rule_tries[idx].max(1) as f64;
        let delta = mk.saturating_sub(best_seen) as f64;
        let exploit = (-delta / scale).exp();
        let explore = (1.0 / t).sqrt();
        let mut ww = (1.0 - explore_mix) * exploit + explore_mix * explore;
        ww = ww.max(1e-6);
        if late_phase { ww = ww.powf(1.18); }
        w[i] = ww;
    }
    let mut sum = 0.0;
    for i in 0..RULES.len() { sum += w[i].max(0.0); }
    if !(sum > 0.0) { return RULES[rng.gen_range(0..RULES.len())]; }
    let mut r = rng.gen::<f64>() * sum;
    for i in 0..RULES.len() { r -= w[i].max(0.0); if r <= 0.0 { return RULES[i]; } }
    RULES[RULES.len() - 1]
}

#[inline]
fn choose_from_top_weighted_temp(rng: &mut SmallRng, top: &[Cand], temperature: f64) -> Cand {
    if top.len() <= 1 { return top[0]; }
    let flat = temperature.clamp(0.0, 1.0);
    let sharp = 1.0 - flat;
    let n = top.len();
    let mut sum = 0.0;
    for i in 0..n {
        sum += flat + sharp * ((n - i) as f64);
    }
    let mut r = rng.gen::<f64>() * sum;
    for i in 0..n {
        r -= flat + sharp * ((n - i) as f64);
        if r <= 0.0 { return top[i]; }
    }
    top[n - 1]
}

type Guidance<'a> = Option<(&'a [f64], &'a [f64])>;

fn construct_solution_conflict(
    challenge: &Challenge, pre: &Pre, rule: Rule, k: usize, target_mk: Option<u32>,
    rng: &mut SmallRng, guidance: Guidance,
) -> Result<(Solution, u32)> {
    macro_rules! dispatch {
        ($g:expr) => {
            match rule {
                Rule::Adaptive => construct_impl::<0, $g>(challenge, pre, k, target_mk, rng, guidance),
                Rule::BnHeavy => construct_impl::<1, $g>(challenge, pre, k, target_mk, rng, guidance),
                Rule::EndTight => construct_impl::<2, $g>(challenge, pre, k, target_mk, rng, guidance),
                Rule::CriticalPath => construct_impl::<3, $g>(challenge, pre, k, target_mk, rng, guidance),
                Rule::MostWork => construct_impl::<4, $g>(challenge, pre, k, target_mk, rng, guidance),
                Rule::EarlyEnd => construct_impl::<5, $g>(challenge, pre, k, target_mk, rng, guidance),
                Rule::Regret => construct_impl::<6, $g>(challenge, pre, k, target_mk, rng, guidance),
                Rule::ShortestProc => construct_impl::<7, $g>(challenge, pre, k, target_mk, rng, guidance),
            }
        };
    }
    if guidance.is_some() { dispatch!(true) } else { dispatch!(false) }
}

#[inline]
fn construct_impl<const RULE: u8, const GUIDED: bool>(
    challenge: &Challenge, pre: &Pre, k: usize, target_mk: Option<u32>,
    rng: &mut SmallRng, guidance: Guidance,
) -> Result<(Solution, u32)> {
    let num_jobs = challenge.num_jobs;
    let num_machines = challenge.num_machines;
    let (job_bias, machine_penalty): (&[f64], &[f64]) = guidance.unwrap_or((&[], &[]));
    let mut job_next_op = vec![0usize; num_jobs];
    let mut job_ready_time = vec![0u32; num_jobs];
    let mut machine_avail = vec![0u32; num_machines];
    let mut machine_load = pre.machine_load.clone();
    let mut job_schedule: Vec<Vec<(usize, u32)>> = pre.job_ops_len.iter().map(|&len| Vec::with_capacity(len)).collect();
    let mut remaining_ops = pre.total_ops;
    let mut time = 0u32;
    let mut demand: Vec<u16> = vec![0u16; num_machines];
    let mut raw_by_machine: Vec<Vec<Cand>> = (0..num_machines).map(|_| Vec::with_capacity(13)).collect();
    let mut idle_machines: Vec<usize> = (0..num_machines).collect();
    let mut idle_pos: Vec<usize> = (0..num_machines).collect();
    let mut busy_machine_heap: std::collections::BinaryHeap<std::cmp::Reverse<(u32, usize)>> = std::collections::BinaryHeap::with_capacity(num_machines);
    let mut blocked_job_heap: std::collections::BinaryHeap<std::cmp::Reverse<(u32, usize)>> = std::collections::BinaryHeap::with_capacity(num_jobs);
    let mut touched_machines: Vec<usize> = Vec::with_capacity(num_machines);
    let mut top: Vec<Cand> = if k > 0 { Vec::with_capacity(k + 1) } else { Vec::new() };
    let mut ready_by_machine: Vec<Vec<(usize, u32, u32)>> = (0..num_machines).map(|_| Vec::with_capacity(32)).collect();
    let mut job_gen: Vec<u32> = vec![0u32; num_jobs];
    let rigidity = (0.60 + 0.40_f64).clamp(0.0, 2.5);
    let regc = pre.reg_n.clamp(0.0, 4.5);
    let conflict_scale = (0.90 + 0.40 * FLEX_FACTOR).clamp(0.85, 1.75);
    let cap_per_machine = if k == 0 { 12usize } else { (k + 6).min(12) };
    for job in 0..num_jobs {
        if pre.job_ops_len[job] == 0 { continue; }
        let op = pre.product_ops[pre.job_products[job]][0];
        ready_by_machine[op.machine].push((job, job_gen[job], op.pt));
    }
    while remaining_ops > 0 {
        loop {
            while let Some(entry) = busy_machine_heap.peek() {
                let std::cmp::Reverse((t, m)) = *entry;
                if t > time { break; }
                busy_machine_heap.pop();
                if machine_avail[m] == t && idle_pos[m] == NONE_USIZE {
                    idle_pos[m] = idle_machines.len();
                    idle_machines.push(m);
                }
            }
            while let Some(entry) = blocked_job_heap.peek() {
                let std::cmp::Reverse((t, j)) = *entry;
                if t > time { break; }
                blocked_job_heap.pop();
                if job_next_op[j] >= pre.job_ops_len[j] || job_ready_time[j] != t { continue; }
                let op = pre.product_ops[pre.job_products[j]][job_next_op[j]];
                ready_by_machine[op.machine].push((j, job_gen[j], op.pt));
            }
            if idle_machines.is_empty() { break; }
            touched_machines.clear();
            let progress = 1.0 - (remaining_ops as f64) / (pre.total_ops as f64).max(1.0);
            for &m in &idle_machines {
                demand[m] = 0;
                raw_by_machine[m].clear();
                let list = &mut ready_by_machine[m];
                let mut write = 0usize;
                for read in 0..list.len() {
                    let (job, gen, pt) = list[read];
                    if job_gen[job] != gen { continue; }
                    let op_idx = job_next_op[job];
                    if op_idx >= pre.job_ops_len[job] || job_ready_time[job] > time { continue; }
                    list[write] = (job, gen, pt);
                    write += 1;
                    if demand[m] == 0 { touched_machines.push(m); }
                    demand[m] = demand[m].saturating_add(1);
                    let product = pre.job_products[job];
                    let ctx = CandCtx {
                        job,
                        product,
                        op_idx,
                        ops_rem: pre.job_ops_len[job] - op_idx,
                        pt,
                        time,
                        target_mk,
                        end: time.saturating_add(pt),
                        progress,
                        job_bias: if GUIDED { job_bias[job] } else { 0.0 },
                        machine_penalty: if GUIDED { machine_penalty[m] } else { 0.0 },
                        dynamic_load: machine_load[m],
                        jitter: if k > 0 { rng.gen::<f64>() * 1e-9 } else { 0.0 },
                    };
                    let base = score_candidate::<RULE>(pre, &ctx);
                    if raw_by_machine[m].len() < cap_per_machine || base >= raw_by_machine[m][cap_per_machine - 1].score {
                        push_top_k(&mut raw_by_machine[m], Cand { job, machine: m, pt, score: base }, cap_per_machine);
                    }
                }
                list.truncate(write);
            }
            touched_machines.sort_unstable();
            let denom = (idle_machines.len() as f64).max(1.0);
            let conflict_w = (0.09 + 0.26 * pre.jobshopness + 0.16 * (1.0 - progress)).clamp(0.05, 0.45);
            let mut best: Option<Cand> = None;
            top.clear();
            let mut demand_excess_sum = 0u32;
            let mut max_demand = 1u16;
            for &m in &touched_machines {
                let dem_u = demand[m];
                if dem_u > max_demand { max_demand = dem_u; }
                demand_excess_sum = demand_excess_sum.saturating_add(dem_u.saturating_sub(1) as u32);
                let dem = dem_u as f64;
                if dem <= 0.0 || raw_by_machine[m].is_empty() { continue; }
                let dem_n = ((dem - 1.0) / denom).clamp(0.0, 2.5);
                let boost = conflict_w * conflict_scale * dem_n * (1.15 * rigidity + 0.85 * regc);
                for rc in &raw_by_machine[m] {
                    let c = Cand { job: rc.job, machine: rc.machine, pt: rc.pt, score: rc.score + boost };
                    if k == 0 {
                        if best.map_or(true, |bb| c.score > bb.score) { best = Some(c); }
                    } else if top.len() < k || c.score >= top[k - 1].score {
                        push_top_k(&mut top, c, k);
                    }
                }
            }
            let select_temp = if k == 0 || top.len() <= 1 { 0.0 } else {
                let conflict_avg = ((demand_excess_sum as f64) / denom).clamp(0.0, 3.0) / 3.0;
                let conflict_peak = ((max_demand.saturating_sub(1)) as f64).clamp(0.0, 4.0) / 4.0;
                ((1.0 - progress) * (0.22 + 0.58 * conflict_avg + 0.20 * conflict_peak)).clamp(0.0, 0.92)
            };
            let chosen = if k == 0 {
                match best { Some(c) => c, None => break }
            } else {
                if top.is_empty() { break; }
                choose_from_top_weighted_temp(rng, &top, select_temp)
            };
            let job = chosen.job;
            let machine = chosen.machine;
            let pt = chosen.pt;
            let op = pre.product_ops[pre.job_products[job]][job_next_op[job]];
            debug_assert!(machine_avail[machine] <= time && op.machine == machine);
            let end_time = time.saturating_add(pt);
            job_schedule[job].push((machine, time));
            job_next_op[job] += 1;
            job_ready_time[job] = end_time;
            machine_avail[machine] = end_time;
            remaining_ops -= 1;
            job_gen[job] = job_gen[job].wrapping_add(1);
            let pos = idle_pos[machine];
            if pos != NONE_USIZE {
                let last = idle_machines.pop().unwrap();
                if pos < idle_machines.len() {
                    idle_machines[pos] = last;
                    idle_pos[last] = pos;
                }
                idle_pos[machine] = NONE_USIZE;
            }
            busy_machine_heap.push(std::cmp::Reverse((end_time, machine)));
            if job_next_op[job] < pre.job_ops_len[job] {
                blocked_job_heap.push(std::cmp::Reverse((end_time, job)));
            }
            let v = machine_load[op.machine] - op.pt as f64;
            machine_load[op.machine] = if v > 0.0 { v } else { 0.0 };
            if remaining_ops == 0 { break; }
        }
        if remaining_ops == 0 { break; }
        let next_machine_time = loop {
            match busy_machine_heap.peek() {
                Some(entry) => {
                    let std::cmp::Reverse((t, m)) = *entry;
                    if machine_avail[m] != t || t <= time {
                        busy_machine_heap.pop();
                        continue;
                    }
                    break Some(t);
                }
                None => break None,
            }
        };
        let next_job_time = loop {
            match blocked_job_heap.peek() {
                Some(entry) => {
                    let std::cmp::Reverse((t, j)) = *entry;
                    if job_next_op[j] >= pre.job_ops_len[j] || job_ready_time[j] != t || t <= time {
                        blocked_job_heap.pop();
                        continue;
                    }
                    break Some(t);
                }
                None => break None,
            }
        };
        time = match (next_machine_time, next_job_time) {
            (Some(a), Some(b)) => a.min(b),
            (Some(a), None) => a,
            (None, Some(b)) => b,
            (None, None) => return Err(anyhow!("Stalled")),
        };
    }
    let mk = machine_avail.into_iter().max().unwrap_or(0);
    Ok((Solution { job_schedule }, mk))
}

#[inline]
fn rebuild_machine_pred_nodes(ds: &DisjSchedule, machine_pred_node: &mut [usize]) {
    machine_pred_node.fill(NONE_USIZE);
    for seq in &ds.machine_seq {
        for i in 1..seq.len() {
            machine_pred_node[seq[i]] = seq[i - 1];
        }
    }
}

fn rebuild_machine_succ_indeg(ds: &DisjSchedule, machine_succ: &mut [usize], indeg_full: &mut [u16]) {
    indeg_full.copy_from_slice(&ds.indeg_job_plus1);
    for seq in &ds.machine_seq {
        if seq.is_empty() { continue; }
        indeg_full[seq[0]] -= 1;
        let mut prev = seq[0];
        for &v in &seq[1..] {
            machine_succ[prev] = v;
            prev = v;
        }
        machine_succ[prev] = NONE_USIZE;
    }
}

#[inline]
fn u2n(x: usize) -> u32 { if x == NONE_USIZE { NONE_U32 } else { x as u32 } }

#[inline]
fn n2u(x: u32) -> usize { if x == NONE_U32 { NONE_USIZE } else { x as usize } }

type HGraph = super::super::hybrid_engine::graph::Graph;
type HModel = super::super::hybrid_engine::model::Model;

fn hg_load(hg: &mut HGraph, hm: &HModel, ds: &DisjSchedule) -> bool {
    let mut sched: Vec<Vec<(usize, u32)>> = (0..ds.num_jobs)
        .map(|j| vec![(0usize, 0u32); ds.job_offsets[j + 1] - ds.job_offsets[j]])
        .collect();
    for m in 0..ds.num_machines {
        for (i, &o) in ds.machine_seq[m].iter().enumerate() {
            sched[ds.node_job[o]][ds.node_op[o]] = (m, i as u32);
        }
    }
    hg.load_schedule(hm, &sched)
}

#[inline]
fn hg_eval_nd(hg: &mut HGraph, node_pt: &[u32], sinks: &[usize]) -> Option<(u32, usize, bool)> {
    let mk = hg.evaluate_js()?;
    hg.compute_tails_js();
    let mut mk_node = NONE_USIZE;
    let mut hits = 0usize;
    // SAFETY: sinks are operation ids below head.len() == node_pt.len().
    for &u in sinks {
        let hit = unsafe { *hg.head.get_unchecked(u) }.saturating_add(unsafe { *node_pt.get_unchecked(u) }) == mk;
        mk_node = if hit & (mk_node == NONE_USIZE) { u } else { mk_node };
        hits += hit as usize;
    }
    Some((mk, mk_node, hits <= 1))
}

#[inline]
fn hg_sinks(ds: &DisjSchedule) -> Vec<usize> {
    (0..ds.n).filter(|&u| ds.job_succ[u] == NONE_USIZE).collect()
}

fn nd_sync(ds: &DisjSchedule, buf: &mut EvalBuf, machine_pred_node: &[usize]) {
    for u in 0..ds.n {
        let r = &mut buf.nd[u];
        r.pt = ds.node_pt[u];
        r.job_succ = u2n(ds.job_succ[u]);
        r.machine_succ = u2n(buf.machine_succ[u]);
        r.best_pred = u2n(buf.best_pred[u]);
        r.machine_pred = u2n(machine_pred_node[u]);
    }
}

// SAFETY: non-sentinel links index the operation arrays. Absent links use a masked read.
#[inline(always)]
fn tight_preds(nd: &[NodeRec], job_pred: &[usize], u: usize, head: &[u32]) -> (bool, bool, usize, usize) {
    let last = head.len() - 1;
    let h = unsafe { *head.get_unchecked(u) };
    let jp = unsafe { *job_pred.get_unchecked(u) };
    let jpc = jp.min(last);
    let jt = (jp != NONE_USIZE) & (unsafe { *head.get_unchecked(jpc) }.saturating_add(unsafe { nd.get_unchecked(jpc) }.pt) == h);
    let mp32 = unsafe { nd.get_unchecked(u) }.machine_pred;
    let mp = n2u(mp32);
    let mpc = mp.min(last);
    let mt = (mp32 != NONE_U32) & (unsafe { *head.get_unchecked(mpc) }.saturating_add(unsafe { nd.get_unchecked(mpc) }.pt) == h);
    (jt, mt, jp, mp)
}

// SAFETY: mk_node and every non-sentinel predecessor are operation ids below head.len() == job_pred.len(); nd has one additional sentinel.
#[inline(always)]
fn settle_path(
    ds: &DisjSchedule, buf: &mut EvalBuf, indeg_full: &[u16], job_pred: &[usize],
    mk_node: usize, single: bool, head: &[u32], mk: u32,
) -> Option<usize> {
    // The topological stack is idle after evaluation. Reuse it for the sink-to-source path.
    if single {
        let mut node = mk_node;
        let mut len = 0;
        while node != NONE_USIZE {
            let (job, machine, jp, mp) = tight_preds(&buf.nd, job_pred, node, head);
            if job && machine {
                break;
            }
            buf.stack[len] = node;
            len += 1;
            node = if job { jp } else if machine { mp } else { NONE_USIZE };
        }
        if node == NONE_USIZE {
            return Some(len);
        }
    }
    let mut node = settle_topo_nd(ds, buf, indeg_full, head, mk)?;
    let mut len = 0;
    while node != NONE_USIZE {
        buf.stack[len] = node;
        len += 1;
        node = n2u(buf.nd[node].best_pred);
    }
    Some(len)
}

// SAFETY: nd has n + 1 slots; other arrays have n. Links are ids or sentinels, and sl < n after a pop.
fn settle_topo_nd(ds: &DisjSchedule, buf: &mut EvalBuf, indeg_full: &[u16], head: &[u32], mk: u32) -> Option<usize> {
    let n = ds.n;
    let nd = &mut buf.nd;
    for u in 0..n {
        let r = unsafe { nd.get_unchecked_mut(u) };
        r.indeg = unsafe { *indeg_full.get_unchecked(u) } as u32;
        r.best_pred = NONE_U32;
    }
    nd[n].indeg = u32::MAX;
    let mut sl = 0usize;
    for j in 0..ds.num_jobs {
        let h = ds.job_offsets[j];
        if h < ds.job_offsets[j + 1] && unsafe { nd.get_unchecked(h) }.indeg == 0 {
            unsafe { *buf.stack.get_unchecked_mut(sl) = h; }
            sl += 1;
        }
    }
    let mut popped = 0usize;
    let mut mk_node = NONE_USIZE;
    while sl > 0 {
        sl -= 1;
        let u = unsafe { *buf.stack.get_unchecked(sl) };
        popped += 1;
        let ru = unsafe { *nd.get_unchecked(u) };
        let end_u = unsafe { *head.get_unchecked(u) }.saturating_add(ru.pt);
        mk_node = if (end_u == mk) & (mk_node == NONE_USIZE) { u } else { mk_node };
        settle_relax(nd, head, &mut buf.stack, &mut sl, u, end_u, (ru.job_succ as usize).min(n), n);
        settle_relax(nd, head, &mut buf.stack, &mut sl, u, end_u, (ru.machine_succ as usize).min(n), n);
    }
    if popped != n { return None; }
    Some(mk_node)
}

#[inline(always)]
fn settle_relax(nd: &mut [NodeRec], head: &[u32], stack: &mut [usize], sl: &mut usize, u: usize, end_u: u32, s: usize, n: usize) {
    let r = unsafe { nd.get_unchecked_mut(s) };
    let tight = (end_u == unsafe { *head.get_unchecked(s.min(n - 1)) }) & (r.best_pred == NONE_U32);
    r.best_pred = if tight { u as u32 } else { r.best_pred };
    r.indeg = r.indeg.wrapping_sub(1);
    unsafe { *stack.get_unchecked_mut(*sl) = s; }
    *sl += (r.indeg == 0) as usize;
}

// SAFETY: u, v and their non-sentinel links are operation ids below the lengths of nd, head, qend and job_pred.
#[inline(always)]
fn estimate_swap_nd(u: usize, v: usize, nd: &[NodeRec], job_pred: &[usize], head: &[u32], qend: &[u32]) -> u32 {
    let rend = |i: usize| -> u32 { unsafe { *head.get_unchecked(i) }.saturating_add(unsafe { nd.get_unchecked(i) }.pt) };
    let q_at = |i: usize| -> u32 { unsafe { *qend.get_unchecked(i) } };
    let last = head.len() - 1;
    let ru = unsafe { *nd.get_unchecked(u) };
    let rv = unsafe { *nd.get_unchecked(v) };
    let jp_u = unsafe { *job_pred.get_unchecked(u) };
    let jp_v = unsafe { *job_pred.get_unchecked(v) };
    let r_jp_v = rend(jp_v.min(last)) & 0u32.wrapping_sub((jp_v != NONE_USIZE) as u32);
    let r_mp_u = rend((ru.machine_pred as usize).min(last)) & 0u32.wrapping_sub((ru.machine_pred != NONE_U32) as u32);
    let new_r_v = r_jp_v.max(r_mp_u);
    let r_jp_u = rend(jp_u.min(last)) & 0u32.wrapping_sub((jp_u != NONE_USIZE) as u32);
    let new_r_u = r_jp_u.max(new_r_v.saturating_add(rv.pt));
    let q_js_u = q_at((ru.job_succ as usize).min(last)) & 0u32.wrapping_sub((ru.job_succ != NONE_U32) as u32);
    let q_ms_v = q_at((rv.machine_succ as usize).min(last)) & 0u32.wrapping_sub((rv.machine_succ != NONE_U32) as u32);
    let new_q_u = q_js_u.max(q_ms_v);
    let q_js_v = q_at((rv.job_succ as usize).min(last)) & 0u32.wrapping_sub((rv.job_succ != NONE_U32) as u32);
    let new_q_v = q_js_v.max(ru.pt.saturating_add(new_q_u));
    let path_v = new_r_v.saturating_add(rv.pt).saturating_add(new_q_v);
    let path_u = new_r_u.saturating_add(ru.pt).saturating_add(new_q_u);
    path_v.max(path_u)
}


#[inline]
fn rebuild_machine_pos_map(machine_seq: &[Vec<usize>], node_pos: &mut [usize]) {
    for seq in machine_seq {
        for (pos, &node) in seq.iter().enumerate() {
            node_pos[node] = pos;
        }
    }
}

#[inline]
fn collect_guided_kick_moves(
    ds: &DisjSchedule,
    path: &[usize],
    current_pos: &[usize],
    node_machine: &[usize],
    ref_pos: &[usize],
    used_machine: &mut [u8],
    out: &mut Vec<(u32, usize, usize)>,
) {
    out.clear();
    used_machine.fill(0);
    for &u in path {
        let m = node_machine[u];
        if used_machine[m] == 0 {
            let pos = current_pos[u];
            let target = ref_pos[u];
            let seq = &ds.machine_seq[m];
            if pos > target && pos > 0 {
                let left = seq[pos - 1];
                if ref_pos[u] < ref_pos[left] {
                    out.push(((pos - target) as u32, m, pos - 1));
                    used_machine[m] = 1;
                }
            } else if pos < target && pos + 1 < seq.len() {
                let right = seq[pos + 1];
                if ref_pos[u] > ref_pos[right] {
                    out.push(((target - pos) as u32, m, pos));
                    used_machine[m] = 1;
                }
            }
        }
    }
}

fn ts_seed_key(pre: &Pre, num_machines: usize, sol: &Solution) -> Vec<u32> {
    let num_jobs = sol.job_schedule.len();
    if num_jobs != pre.job_ops_len.len() { return Vec::new(); }
    let mut job_offsets = vec![0usize; num_jobs + 1];
    for j in 0..num_jobs { job_offsets[j + 1] = job_offsets[j] + pre.job_ops_len[j]; }
    let mut per_machine: Vec<Vec<(u32, usize)>> = vec![Vec::new(); num_machines];
    for j in 0..num_jobs {
        if sol.job_schedule[j].len() != pre.job_ops_len[j] { return Vec::new(); }
        for (k, &(m, st)) in sol.job_schedule[j].iter().enumerate() {
            if m >= num_machines { return Vec::new(); }
            per_machine[m].push((st, job_offsets[j] + k));
        }
    }
    let mut key: Vec<u32> = Vec::with_capacity(job_offsets[num_jobs] + num_machines);
    for m in 0..num_machines {
        per_machine[m].sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        for &(_, id) in &per_machine[m] { key.push(id as u32); }
        key.push(u32::MAX);
    }
    key
}

#[inline]
fn ts_seed_key_distance(a: &[u32], b: &[u32]) -> u32 {
    if a.is_empty() || b.is_empty() || a.len() != b.len() { return 0; }
    let mut d = 0u32;
    for (&ai, &bi) in a.iter().zip(b.iter()) {
        d += (ai != bi) as u32;
    }
    d
}

#[inline(always)]
pub(super) fn tie_break(tie_n: &mut u64, tseed: &mut u64) -> bool {
    *tie_n = tie_n.saturating_add(1);
    *tseed ^= tseed.wrapping_shl(13);
    *tseed ^= tseed.wrapping_shr(7);
    *tseed ^= tseed.wrapping_shl(17);
    (*tseed % (*tie_n).max(1)) == 0
}

struct MoveSel {
    best: Option<(usize, usize, u32)>,
    best_key: u32,
    best_tie_n: u64,
    relaxed: Option<(usize, usize, u32)>,
    relaxed_key: u32,
    relaxed_tie_n: u64,
}

impl MoveSel {
    fn new() -> Self {
        Self { best: None, best_key: u32::MAX, best_tie_n: 0, relaxed: None, relaxed_key: u32::MAX, relaxed_tie_n: 0 }
    }

    #[inline(always)]
    fn offer(&mut self, m: usize, pos: usize, est_mk: u32, adj_mk: u32, admissible: bool, tseed: &mut u64) {
        if admissible {
            if adj_mk < self.best_key { self.best_key = adj_mk; self.best = Some((m, pos, est_mk)); self.best_tie_n = 1; }
            else if adj_mk == self.best_key && tie_break(&mut self.best_tie_n, tseed) { self.best = Some((m, pos, est_mk)); }
        }
        if adj_mk < self.relaxed_key { self.relaxed_key = adj_mk; self.relaxed = Some((m, pos, est_mk)); self.relaxed_tie_n = 1; }
        else if adj_mk == self.relaxed_key && tie_break(&mut self.relaxed_tie_n, tseed) { self.relaxed = Some((m, pos, est_mk)); }
    }
}

#[inline(always)]
// SAFETY: positions is non-empty and holds indices into seq; seq holds operation ids below head.len() == node_pt.len().
fn for_each_block(positions: &[usize], seq: &[usize], head: &[u32], node_pt: &[u32], mut f: impl FnMut(usize, usize)) {
    let rend = |node: usize| -> u32 { unsafe { (*head.get_unchecked(node)).saturating_add(*node_pt.get_unchecked(node)) } };
    let mut run_start = positions[0];
    let mut prev_pos = run_start;
    let mut prev_end = rend(unsafe { *seq.get_unchecked(prev_pos) });
    for &pos in &positions[1..] {
        let node = unsafe { *seq.get_unchecked(pos) };
        let extend = (pos == prev_pos + 1) & (unsafe { *head.get_unchecked(node) } == prev_end);
        if !extend {
            if prev_pos > run_start { f(run_start, prev_pos); }
            run_start = pos;
        }
        prev_pos = pos;
        prev_end = rend(node);
    }
    if prev_pos > run_start { f(run_start, prev_pos); }
}

struct TabuMirror {
    current_pos: Vec<usize>,
    node_machine: Vec<usize>,
    machine_pred_node: Vec<usize>,
    indeg_full: Vec<u16>,
}

fn reload_mirror(ds: &DisjSchedule, buf: &mut EvalBuf, tm: &mut TabuMirror, hg: &mut HGraph, hm: &HModel, sinks: &[usize]) -> Option<(u32, usize, bool)> {
    rebuild_machine_pred_nodes(ds, &mut tm.machine_pred_node);
    for m in 0..ds.num_machines {
        for (i, &node) in ds.machine_seq[m].iter().enumerate() {
            tm.current_pos[node] = i;
            tm.node_machine[node] = m;
        }
    }
    rebuild_machine_succ_indeg(ds, &mut buf.machine_succ, &mut tm.indeg_full);
    nd_sync(ds, buf, &tm.machine_pred_node);
    if !hg_load(hg, hm, ds) { return None; }
    hg_eval_nd(hg, &ds.node_pt, sinks)
}

#[inline(always)]
pub(super) fn tabu_search_phase(
    bound: &super::BoundState,
    pre: &Pre, challenge: &Challenge, base_sol: &Solution, max_iterations: usize, tenure: usize,
    stall_stop: usize,
    publish: &dyn Fn(&Solution) -> Result<()>, published_mk: u32,
) -> Result<Option<(Solution, u32)>> {
    tabu_search_phase_impl::<true>(bound, pre, challenge, base_sol, max_iterations, tenure, stall_stop, publish, published_mk)
}

fn tabu_search_phase_impl<const RESTORE: bool>(
    bound: &super::BoundState,
    pre: &Pre, challenge: &Challenge, base_sol: &Solution, max_iterations: usize, tenure: usize,
    stall_stop: usize,
    publish: &dyn Fn(&Solution) -> Result<()>, published_mk: u32,
) -> Result<Option<(Solution, u32)>> {
    let mut ds = build_disj_from_solution(pre, challenge, base_sol)?;
    if ds.node_pt.iter().any(|&p| p == 0) { return Ok(None); }
    let n = ds.n;
    let mut buf = EvalBuf::new(n);
    let Some((initial_mk, _)) = eval_disj(&ds, &mut buf) else { return Ok(None) };
    let mut best_global_mk = initial_mk;
    let mut best_global_machine_seq = ds.machine_seq.clone();
    let tenure_delta = (tenure / 3).max(2);
    let max_no_improve = (max_iterations / 2).max(60);
    let mut pair_offsets = vec![0usize; ds.num_machines + 1];
    for m in 0..ds.num_machines {
        let len = ds.machine_seq[m].len();
        pair_offsets[m + 1] = pair_offsets[m] + len.saturating_mul(len.saturating_sub(1)) / 2;
    }
    let mut tabu_expiry = vec![0usize; pair_offsets[ds.num_machines]];
    let mut no_improve = 0usize;
    let mut pseed: u64 = (challenge.seed[0] as u64).wrapping_mul(0x9E3779B97F4A7C15) ^ (initial_mk as u64).wrapping_shl(16) ^ (n as u64).wrapping_mul(0x517CC1B727220A95);
    let mut tseed: u64 = ((challenge.seed[0] as u64).wrapping_mul(0xD1B54A32D192ED03)
        ^ (initial_mk as u64).wrapping_mul(0xA24BAED4963EE407)
        ^ (n as u64).wrapping_shl(32)) | 1;
    let jx = crate::job_scheduling::lodunek_v6::job_v3::job_salt();
    if jx != 0 {
        pseed ^= jx.wrapping_mul(0x9E3779B97F4A7C15);
        tseed = (tseed ^ jx.wrapping_mul(0xC2B2AE3D27D4EB4F)) | 1;
    }
    let mut job_pred_node = vec![NONE_USIZE; n];
    for j in 0..ds.num_jobs { let base = ds.job_offsets[j]; let end = ds.job_offsets[j + 1]; for k in (base + 1)..end { job_pred_node[k] = k - 1; } }
    let crit_ml = ds.machine_seq.iter().map(|s| s.len()).max().unwrap_or(0).max(1);
    let mut crit_pos_flat = vec![0usize; ds.num_machines * crit_ml];
    let mut crit_cnt = vec![0usize; ds.num_machines];
    let mut machine_last_pick = vec![0usize; ds.num_machines];
    let mut guided_kicks: Vec<(u32, usize, usize)> = Vec::with_capacity(ds.num_machines);
    let mut guided_used_machine = vec![0u8; ds.num_machines];
    let mut tm = TabuMirror {
        current_pos: vec![0usize; n],
        node_machine: vec![0usize; n],
        machine_pred_node: vec![NONE_USIZE; n],
        indeg_full: vec![0u16; n],
    };
    let hm = HModel::build(challenge);
    let mut hg = HGraph::new(&hm);
    let sinks = hg_sinks(&ds);
    let Some((mut cur_mk, mut mk_node, mut mk_single)) = reload_mirror(&ds, &mut buf, &mut tm, &mut hg, &hm, &sinks) else { return Ok(None) };
    let node_local = tm.current_pos.clone();
    let mut best_global_pos = node_local.clone();
    let diversify_threshold = (max_no_improve / 3).max(20);
    let diversify_unit = (pre.avg_op_min * (0.10 + 0.16 * pre.jobshopness)).max(1.0) as u32;
    let kick_step = (max_no_improve / 4).max(1);
    let mut kicks_left = 4usize;
    let mut stall_best = initial_mk;
    let mut stall_last_gain = 0usize;
    for iter in 0..max_iterations {
        if iter & 63 == 0 && super::super::fuel_left() <= super::super::FUEL_STOP { break; }
        if cur_mk as u64 == bound.lb {
            let sol = disj_to_solution(pre, &ds, &hg.head);
            publish(&sol)?;
            return Ok(Some((sol, cur_mk)));
        }
        if stall_stop > 0 {
            if cur_mk < stall_best {
                stall_best = cur_mk;
                stall_last_gain = iter;
            }
            if iter - stall_last_gain >= stall_stop { break; }
        }
        if no_improve >= max_no_improve {
            if kicks_left == 0 { break; }
            ds.machine_seq.clone_from(&best_global_machine_seq);
            no_improve = 0;
            kicks_left -= 1;
            tabu_expiry.fill(0);
            let Some((mk, node, single)) = reload_mirror(&ds, &mut buf, &mut tm, &mut hg, &hm, &sinks) else { break };
            cur_mk = mk; mk_node = node; mk_single = single;
            continue;
        }
        if no_improve > 0 && no_improve % kick_step == 0 && kicks_left > 0 && no_improve / kick_step <= 4 {
            let Some(len) = settle_path(&ds, &mut buf, &tm.indeg_full, &job_pred_node, mk_node, mk_single, &hg.head, cur_mk) else { break };
            let path = &buf.stack[..len];
            let ref_first = &node_local[..];
            let ref_second = &best_global_pos[..];
            collect_guided_kick_moves(&ds, path, &tm.current_pos, &tm.node_machine, ref_first, &mut guided_used_machine, &mut guided_kicks);
            let ref_pos = if guided_kicks.is_empty() {
                collect_guided_kick_moves(&ds, path, &tm.current_pos, &tm.node_machine, ref_second, &mut guided_used_machine, &mut guided_kicks);
                ref_second
            } else {
                ref_first
            };
            if !guided_kicks.is_empty() {
                guided_kicks.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)).then_with(|| a.2.cmp(&b.2)));
                let mut applied = 0usize;
                for &(_, m, pos) in &guided_kicks {
                    if applied >= 3 { break; }
                    if pos + 1 >= ds.machine_seq[m].len() { continue; }
                    let node_a = ds.machine_seq[m][pos];
                    let node_b = ds.machine_seq[m][pos + 1];
                    if ref_pos[node_a] <= ref_pos[node_b] { continue; }
                    ds.machine_seq[m].swap(pos, pos + 1);
                    tm.current_pos[node_a] = pos + 1;
                    tm.current_pos[node_b] = pos;
                    machine_last_pick[m] = iter;
                    applied += 1;
                }
            }
            kicks_left -= 1;
            no_improve += 1;
            let ev = reload_mirror(&ds, &mut buf, &mut tm, &mut hg, &hm, &sinks);
            let Some((mk, node, single)) = ev else {
                if !RESTORE { break; }
                ds.machine_seq.clone_from(&best_global_machine_seq);
                let Some((mk, node, single)) = reload_mirror(&ds, &mut buf, &mut tm, &mut hg, &hm, &sinks) else { break };
                cur_mk = mk; mk_node = node; mk_single = single;
                continue;
            };
            cur_mk = mk; mk_node = node; mk_single = single;
            continue;
        }
        if iter > 0 {
            if cur_mk < best_global_mk {
                if cur_mk < published_mk {
                    publish(&disj_to_solution(pre, &ds, &hg.head))?;
                }
                best_global_mk = cur_mk;
                best_global_machine_seq.clone_from(&ds.machine_seq);
                rebuild_machine_pos_map(&best_global_machine_seq, &mut best_global_pos);
                no_improve = 0;
            } else {
                no_improve += 1;
            }
        }

        crit_cnt.fill(0);
        let Some(len) = settle_path(&ds, &mut buf, &tm.indeg_full, &job_pred_node, mk_node, mk_single, &hg.head, cur_mk) else { break };
        for &u in &buf.stack[..len] {
            let m = tm.node_machine[u];
            let count = crit_cnt[m];
            crit_pos_flat[(m + 1) * crit_ml - 1 - count] = tm.current_pos[u];
            crit_cnt[m] = count + 1;
        }
        let diversify = ((no_improve.saturating_sub(diversify_threshold) as f64) / (max_no_improve.saturating_sub(diversify_threshold).max(1) as f64)).clamp(0.0, 1.0);
        let mut sel = MoveSel::new();
        // SAFETY: m < num_machines, cnt <= crit_ml, pos + 1 < seq.len(); node ids < n and pair indices < pair_offsets[m + 1].
        for m in 0..ds.num_machines {
            let cnt = unsafe { *crit_cnt.get_unchecked(m) };
            if cnt < 2 { continue; }
            let end = (m + 1) * crit_ml;
            let positions = unsafe { crit_pos_flat.get_unchecked(end - cnt..end) };
            let seq = unsafe { ds.machine_seq.get_unchecked(m) };
            let age = iter.saturating_sub(unsafe { *machine_last_pick.get_unchecked(m) }).min(9) as u32;
            let pair_base = unsafe { *pair_offsets.get_unchecked(m) };
            for_each_block(positions, seq, &hg.head, &ds.node_pt, |run_start, run_end| {
                let block_len = run_end - run_start + 1;
                let num_swaps = 1 + (block_len >= 3) as usize;
                let block_bonus = block_len.saturating_sub(2).min(3) as u32;
                let div_bonus = if diversify > 0.0 {
                    ((diversify_unit as f64) * diversify * (0.35 * (age as f64) + 0.75 * (block_bonus as f64)) / 3.0) as u32
                } else { 0 };
                for k in 0..num_swaps {
                    let pos = if k == 0 { run_start } else { run_end - 1 };
                    let node_u = unsafe { *seq.get_unchecked(pos) };
                    let node_v = unsafe { *seq.get_unchecked(pos + 1) };
                    let est_mk = estimate_swap_nd(node_u, node_v, &buf.nd, &job_pred_node, &hg.head, &hg.qend);
                    let lu = unsafe { *node_local.get_unchecked(node_u) };
                    let lv = unsafe { *node_local.get_unchecked(node_v) };
                    let a = lu.min(lv);
                    let b = lu.max(lv);
                    let tabu_idx = pair_base + b * (b - 1) / 2 + a;
                    let is_tabu = unsafe { *tabu_expiry.get_unchecked(tabu_idx) } > iter;
                    let aspiration = est_mk < best_global_mk;
                    let adj_mk = est_mk.saturating_sub(div_bonus);
                    sel.offer(m, pos, est_mk, adj_mk, !is_tabu | aspiration, &mut tseed);
                }
            });
        }
        let Some((m, pos, _)) = sel.best.or(sel.relaxed) else { break };
        let (node_a, node_b) = unsafe {
            let seq = ds.machine_seq.get_unchecked_mut(m);
            let node_a = *seq.get_unchecked(pos);
            let node_b = *seq.get_unchecked(pos + 1);
            *seq.get_unchecked_mut(pos) = node_b;
            *seq.get_unchecked_mut(pos + 1) = node_a;
            *tm.current_pos.get_unchecked_mut(node_a) = pos + 1;
            *tm.current_pos.get_unchecked_mut(node_b) = pos;
            *machine_last_pick.get_unchecked_mut(m) = iter;
            let prev = if pos > 0 { *seq.get_unchecked(pos - 1) } else { NONE_USIZE };
            let next = if pos + 2 < seq.len() { *seq.get_unchecked(pos + 2) } else { NONE_USIZE };
            *tm.machine_pred_node.get_unchecked_mut(node_b) = prev;
            *tm.machine_pred_node.get_unchecked_mut(node_a) = node_b;
            buf.nd.get_unchecked_mut(node_b).machine_pred = u2n(prev);
            buf.nd.get_unchecked_mut(node_a).machine_pred = node_b as u32;
            if next != NONE_USIZE {
                *tm.machine_pred_node.get_unchecked_mut(next) = node_a;
                buf.nd.get_unchecked_mut(next).machine_pred = node_a as u32;
            }
            if prev != NONE_USIZE {
                *buf.machine_succ.get_unchecked_mut(prev) = node_b;
                buf.nd.get_unchecked_mut(prev).machine_succ = node_b as u32;
            }
            *buf.machine_succ.get_unchecked_mut(node_b) = node_a;
            buf.nd.get_unchecked_mut(node_b).machine_succ = node_a as u32;
            *buf.machine_succ.get_unchecked_mut(node_a) = next;
            buf.nd.get_unchecked_mut(node_a).machine_succ = u2n(next);
            let first = (pos == 0) as u16;
            let a = tm.indeg_full.get_unchecked_mut(node_a);
            *a = a.saturating_add(first);
            let b = tm.indeg_full.get_unchecked_mut(node_b);
            *b = b.saturating_sub(first);
            (node_a, node_b)
        };
        pseed ^= pseed.wrapping_shl(13); pseed ^= pseed.wrapping_shr(7); pseed ^= pseed.wrapping_shl(17);
        let offset = (pseed % ((2 * tenure_delta + 1) as u64)) as usize;
        let progress = (iter as f64) / (max_iterations as f64);
        let late_bonus = if progress > 0.6 { ((progress - 0.6) * 10.0) as usize } else { 0 };
        let this_tenure = (tenure + offset + late_bonus).saturating_sub(tenure_delta);
        unsafe {
            let la = *node_local.get_unchecked(node_a);
            let lb = *node_local.get_unchecked(node_b);
            let (a, b) = (la.min(lb), la.max(lb));
            let idx = *pair_offsets.get_unchecked(m) + b * (b - 1) / 2 + a;
            *tabu_expiry.get_unchecked_mut(idx) = iter + this_tenure;
        }
        hg.swap_adjacent(node_a as u32, node_b as u32);
        let ev = hg_eval_nd(&mut hg, &ds.node_pt, &sinks);
        let (mk, node, single) = match ev {
            Some(value) => value,
            None => {
                ds.machine_seq.clone_from(&best_global_machine_seq);
                let Some(value) = reload_mirror(&ds, &mut buf, &mut tm, &mut hg, &hm, &sinks) else { break };
                value
            }
        };
        cur_mk = mk; mk_node = node; mk_single = single;
    }
    if cur_mk < best_global_mk { best_global_mk = cur_mk; best_global_machine_seq.clone_from(&ds.machine_seq); }
    if best_global_mk >= initial_mk { return Ok(None); }
    ds.machine_seq = best_global_machine_seq;
    let Some((mk_final, _)) = eval_disj(&ds, &mut buf) else { return Ok(None) };
    Ok(Some((disj_to_solution(pre, &ds, &buf.start), mk_final)))
}

#[inline]
fn invert_job_bias_guidance(jb: &[f64]) -> Vec<f64> {
    if jb.is_empty() { return Vec::new(); }
    let mean = jb.iter().copied().sum::<f64>() / (jb.len() as f64);
    jb.iter().map(|&v| (mean - v) * 0.75).collect()
}

#[inline]
fn invert_machine_penalty_guidance(mp: &[f64]) -> Vec<f64> {
    if mp.is_empty() { return Vec::new(); }
    let mean = mp.iter().copied().sum::<f64>() / (mp.len() as f64);
    mp.iter().map(|&v| (0.55 * mean + 0.45 * (1.0 - v.clamp(0.0, 1.0))).clamp(0.0, 1.0)).collect()
}

use super::{SBP_NODE_BUDGET, NUM_RESTARTS};

struct SbpBuf {
    msucc: Vec<usize>,
    mpred: Vec<usize>,
    jpred: Vec<usize>,
    deg: Vec<u16>,
    stack: Vec<usize>,
    head: Vec<u32>,
    tail: Vec<u32>,
    nodes: Vec<usize>,
    r: Vec<u32>,
    p: Vec<u32>,
    q: Vec<u32>,
}

impl SbpBuf {
    fn new(n: usize) -> Self {
        Self {
            msucc: vec![NONE_USIZE; n], mpred: vec![NONE_USIZE; n], jpred: vec![NONE_USIZE; n],
            deg: vec![0u16; n + 1], stack: vec![0usize; n + 1],
            head: vec![0u32; n + 1], tail: vec![0u32; n + 1],
            nodes: Vec::new(), r: Vec::new(), p: Vec::new(), q: Vec::new(),
        }
    }

    fn load_machine(&mut self, ds: &DisjSchedule, members: &[usize]) {
        self.nodes.clear();
        self.nodes.extend_from_slice(members);
        self.r.clear();
        self.p.clear();
        self.q.clear();
        for &nd in &self.nodes {
            self.r.push(self.head[nd]);
            self.p.push(ds.node_pt[nd]);
            self.q.push(self.tail[nd]);
        }
    }
}

struct CarlierBuf {
    done: Vec<bool>,
    order: Vec<usize>,
    best_order: Vec<usize>,
    starts: Vec<u32>,
}

impl CarlierBuf {
    fn new() -> Self {
        Self { done: Vec::new(), order: Vec::new(), best_order: Vec::new(), starts: Vec::new() }
    }
}

#[inline(always)]
fn sbp_relax(values: &mut [u32], deg: &mut [u16], stack: &mut [usize], sl: &mut usize, next: usize, value: u32, n: usize) {
    let s = next.min(n);
    unsafe {
        let v = values.get_unchecked_mut(s);
        *v = (*v).max(value);
        let d = deg.get_unchecked_mut(s);
        *d = d.saturating_sub(1);
        *stack.get_unchecked_mut(*sl) = s;
        *sl += (*d == 0) as usize;
        *deg.get_unchecked_mut(n) = u16::MAX;
    }
}

fn sbp_heads_tails_excl(ds: &DisjSchedule, m_excl: usize, b: &mut SbpBuf) -> bool {
    let n = ds.n;
    for u in 0..n { b.msucc[u] = NONE_USIZE; b.mpred[u] = NONE_USIZE; b.jpred[u] = NONE_USIZE; }
    for (m, seq) in ds.machine_seq.iter().enumerate() {
        if m == m_excl || seq.len() < 2 { continue; }
        for w in seq.windows(2) { b.msucc[w[0]] = w[1]; b.mpred[w[1]] = w[0]; }
    }
    for u in 0..n {
        let js = ds.job_succ[u];
        if js != NONE_USIZE { b.jpred[js] = u; }
    }
    let mut sl = 0usize;
    b.deg[n] = u16::MAX;
    for u in 0..n {
        let d = ds.indeg_job[u].saturating_add((b.mpred[u] != NONE_USIZE) as u16);
        b.deg[u] = d;
        b.head[u] = 0;
        unsafe { *b.stack.get_unchecked_mut(sl) = u; }
        sl += (d == 0) as usize;
    }
    let mut processed = 0usize;
    while sl > 0 {
        sl -= 1;
        let u = unsafe { *b.stack.get_unchecked(sl) };
        processed += 1;
        let end_u = b.head[u].saturating_add(ds.node_pt[u]);
        for s in [ds.job_succ[u], b.msucc[u]] {
            sbp_relax(&mut b.head, &mut b.deg, &mut b.stack, &mut sl, s, end_u, n);
        }
    }
    if processed != n { return false; }
    sl = 0;
    b.deg[n] = u16::MAX;
    for u in 0..n {
        let d = (ds.job_succ[u] != NONE_USIZE) as u16 + (b.msucc[u] != NONE_USIZE) as u16;
        b.deg[u] = d;
        b.tail[u] = 0;
        unsafe { *b.stack.get_unchecked_mut(sl) = u; }
        sl += (d == 0) as usize;
    }
    processed = 0;
    while sl > 0 {
        sl -= 1;
        let u = unsafe { *b.stack.get_unchecked(sl) };
        processed += 1;
        let need = b.tail[u].saturating_add(ds.node_pt[u]);
        for p in [b.jpred[u], b.mpred[u]] {
            sbp_relax(&mut b.tail, &mut b.deg, &mut b.stack, &mut sl, p, need, n);
        }
    }
    processed == n
}

#[inline(always)]
fn sbp_eval_order(order: impl Iterator<Item = usize>, r: &[u32], p: &[u32], q: &[u32]) -> u32 {
    let mut t = 0u32;
    let mut value = 0u32;
    for i in order {
        let (ri, pi, qi) = unsafe { (*r.get_unchecked(i), *p.get_unchecked(i), *q.get_unchecked(i)) };
        let s = t.max(ri);
        let e = s.saturating_add(pi);
        let c = e.saturating_add(qi);
        value = value.max(c);
        t = e;
    }
    value
}

#[inline(always)]
fn schrage_pick(r: &[u32], q: &[u32], done: &[bool], t: u32) -> usize {
    let mut pick = usize::MAX;
    let mut best_q = 0u32;
    // SAFETY: callers provide equally sized r, q and done; i is below r.len().
    for i in 0..r.len() {
        let (ri, qi, used) = unsafe { (*r.get_unchecked(i), *q.get_unchecked(i), *done.get_unchecked(i)) };
        let take = (!used) & (ri <= t) & ((pick == usize::MAX) | (qi > best_q));
        let mask = 0usize.wrapping_sub(take as usize);
        pick = (pick & !mask) | (i & mask);
        let mask = 0u32.wrapping_sub(take as u32);
        best_q = (best_q & !mask) | (qi & mask);
    }
    pick
}

fn sbp_schrage(r: &[u32], p: &[u32], q: &[u32], done: &mut Vec<bool>, order: &mut Vec<usize>) -> u32 {
    let k = r.len();
    debug_assert_eq!(q.len(), k);
    debug_assert_eq!(p.len(), k);
    done.clear();
    done.resize(k, false);
    order.clear();
    let mut t = u32::MAX;
    for &ri in r { t = t.min(ri); }
    let mut value = 0u32;
    for _ in 0..k {
        let mut pick = schrage_pick(r, q, done, t);
        if pick == usize::MAX {
            let mut nt = u32::MAX;
            for (&ri, &used) in r.iter().zip(done.iter()) {
                let mask = 0u32.wrapping_sub(used as u32);
                nt = nt.min(ri | mask);
            }
            if nt == u32::MAX { break; }
            t = nt;
            pick = schrage_pick(r, q, done, t);
            if pick == usize::MAX { break; }
        }
        done[pick] = true;
        order.push(pick);
        let e = t.saturating_add(p[pick]);
        let c = e.saturating_add(q[pick]);
        if c > value { value = c; }
        t = e;
    }
    value
}

fn sbp_carlier_with_budget(r0: &[u32], p: &[u32], q0: &[u32], cb: &mut CarlierBuf, node_budget: usize) -> Option<u32> {
    let k = r0.len();
    if k < 2 { return None; }
    cb.best_order.clear();
    let mut ub = u32::MAX;
    let mut nodes = 0usize;
    let starts = &mut cb.starts;
    starts.clear();
    let mut stack: Vec<(Vec<u32>, Vec<u32>)> = Vec::with_capacity(16);
    stack.push((r0.to_vec(), q0.to_vec()));

    while let Some((r, q)) = stack.pop() {
        if nodes >= node_budget { break; }
        nodes += 1;
        let f = sbp_schrage(&r, p, &q, &mut cb.done, &mut cb.order);
        let true_val = sbp_eval_order(cb.order.iter().copied(), r0, p, q0);
        if true_val < ub {
            ub = true_val;
            cb.best_order.clear();
            cb.best_order.extend_from_slice(&cb.order);
        }
        if cb.order.len() != k { continue; }

        starts.clear();
        let mut t = 0u32;
        let mut pos_star = usize::MAX;
        for (pos, &i) in cb.order.iter().enumerate() {
            let (ri, pi, qi) = unsafe { (*r.get_unchecked(i), *p.get_unchecked(i), *q.get_unchecked(i)) };
            let s = t.max(ri);
            starts.push(s);
            t = s.saturating_add(pi);
            let mask = 0usize.wrapping_sub((t.saturating_add(qi) == f) as usize);
            pos_star = (pos_star & !mask) | (pos & mask);
        }
        if pos_star == usize::MAX { continue; }

        let mut a = pos_star;
        while a > 0 {
            let prev = cb.order[a - 1];
            if starts[a] != starts[a - 1].saturating_add(p[prev]) { break; }
            a -= 1;
        }
        let q_star = q[cb.order[pos_star]];
        let mut pos_c = usize::MAX;
        let mut pos = pos_star;
        while pos > a {
            pos -= 1;
            if q[cb.order[pos]] < q_star { pos_c = pos; break; }
        }
        if pos_c == usize::MAX { continue; }

        let c = cb.order[pos_c];
        let mut r_min = u32::MAX;
        let mut q_min = u32::MAX;
        let mut p_sum = 0u32;
        for &i in &cb.order[(pos_c + 1)..=pos_star] {
            let (ri, pi, qi) = unsafe { (*r.get_unchecked(i), *p.get_unchecked(i), *q.get_unchecked(i)) };
            r_min = r_min.min(ri);
            q_min = q_min.min(qi);
            p_sum = p_sum.saturating_add(pi);
        }
        if r_min == u32::MAX || q_min == u32::MAX { continue; }

        let h_j = r_min.saturating_add(p_sum).saturating_add(q_min);
        let r_min2 = if r[c] < r_min { r[c] } else { r_min };
        let q_min2 = if q[c] < q_min { q[c] } else { q_min };
        let h_jc = r_min2.saturating_add(p_sum).saturating_add(p[c]).saturating_add(q_min2);
        let lb = if h_j > h_jc { h_j } else { h_jc };
        if lb >= ub { continue; }
        if stack.len() + 2 > 2 * node_budget { continue; }

        let forced_q = q_min.saturating_add(p_sum);
        if forced_q > q[c] {
            let mut q2 = q.clone();
            q2[c] = forced_q;
            stack.push((r.clone(), q2));
        }
        let forced_r = r_min.saturating_add(p_sum);
        if forced_r > r[c] {
            let mut r2 = r.clone();
            r2[c] = forced_r;
            stack.push((r2, q.clone()));
        }
    }
    if cb.best_order.len() == k { Some(ub) } else { None }
}

fn sbp_reoptimize(pre: &Pre, challenge: &Challenge, sol: &Solution, rounds: usize) -> Option<(Solution, u32)> {
    sbp_reoptimize_mode::<false>(pre, challenge, sol, rounds)
}

fn sbp_reoptimize_mode<const OLD: bool>(pre: &Pre, challenge: &Challenge, sol: &Solution, rounds: usize) -> Option<(Solution, u32)> {
    if rounds == 0 { return None; }
    let mut ds = build_disj_from_solution(pre, challenge, sol).ok()?;
    let mut buf = EvalBuf::new(ds.n);
    let (start_mk, mk_node) = eval_disj(&ds, &mut buf)?;
    let mut cur_mk = start_mk;
    let mut b = SbpBuf::new(ds.n);
    let mut cb = CarlierBuf::new();
    let mut saved_seq: Vec<usize> = Vec::new();
    let num_machines = challenge.num_machines.min(ds.machine_seq.len());
    let mut m_order: Vec<usize> = (0..num_machines).filter(|&m| ds.machine_seq[m].len() >= 3).collect();
    let mut load: Vec<u64> = vec![0u64; num_machines];
    for m in 0..num_machines {
        for &nd in &ds.machine_seq[m] { load[m] = load[m].saturating_add(ds.node_pt[nd] as u64); }
    }
    if OLD {
        m_order.sort_by(|&x, &y| load[y].cmp(&load[x]).then(x.cmp(&y)));
    } else {
        let mut critical_load = vec![0u64; num_machines];
        let mut node = if ds.n == 0 { NONE_USIZE } else { mk_node };
        while node != NONE_USIZE {
            let m = ds.node_machine[node];
            if m < num_machines {
                critical_load[m] = critical_load[m].saturating_add(ds.node_pt[node] as u64);
            }
            node = buf.best_pred[node];
        }
        m_order.sort_by(|&x, &y| critical_load[y].cmp(&critical_load[x])
            .then_with(|| load[y].cmp(&load[x])).then(x.cmp(&y)));
        m_order.truncate(if ds.n <= 3000 { 8 } else if ds.n <= 8000 { 6 } else { 4 });
    }
    if m_order.is_empty() { return None; }

    for _ in 0..rounds {
        let mut improved = false;
        for &m in &m_order {
            let k = ds.machine_seq[m].len();
            if k < 3 { continue; }
            if !sbp_heads_tails_excl(&ds, m, &mut b) { continue; }
            b.load_machine(&ds, &ds.machine_seq[m]);
            let cur_val = sbp_eval_order(0..k, &b.r, &b.p, &b.q);
            let Some(val) = sbp_carlier_with_budget(&b.r, &b.p, &b.q, &mut cb, if OLD { 600 } else { SBP_NODE_BUDGET }) else { continue };
            if val >= cur_val { continue; }
            saved_seq.clear();
            saved_seq.extend_from_slice(&ds.machine_seq[m]);
            for pos in 0..k { ds.machine_seq[m][pos] = b.nodes[cb.best_order[pos]]; }
            match eval_disj(&ds, &mut buf) {
                Some((new_mk, _)) if new_mk < cur_mk => { cur_mk = new_mk; improved = true; }
                _ => {
                    ds.machine_seq[m].clear();
                    ds.machine_seq[m].extend_from_slice(&saved_seq);
                }
            }
        }
        if !improved { break; }
    }
    if cur_mk >= start_mk { return None; }
    let (final_mk, _) = eval_disj(&ds, &mut buf)?;
    if final_mk >= start_mk { return None; }
    Some((disj_to_solution(pre, &ds, &buf.start), final_mk))
}

fn sbp_construct_seed(pre: &Pre, challenge: &Challenge, template: &Solution, reopt_cycles: usize) -> Option<(Solution, u32)> {
    let mut ds = build_disj_from_solution(pre, challenge, template).ok()?;
    let n = ds.n;
    let num_machines = challenge.num_machines.min(ds.machine_seq.len());
    if num_machines == 0 { return None; }

    let mut members: Vec<Vec<usize>> = vec![Vec::new(); num_machines];
    let mut member_pos = vec![NONE_USIZE; n];
    for u in 0..n {
        let m = ds.node_machine[u];
        if m < num_machines { member_pos[u] = members[m].len(); members[m].push(u); }
    }
    for m in 0..num_machines {
        ds.machine_seq[m].clear();
        if members[m].len() < 2 { ds.machine_seq[m].extend_from_slice(&members[m]); }
    }

    let mut b = SbpBuf::new(n);
    let mut cb = CarlierBuf::new();
    let mut buf = EvalBuf::new(n);
    let mut sequenced: Vec<bool> = (0..num_machines).map(|m| members[m].len() < 2).collect();
    let mut fixed_order: Vec<usize> = Vec::with_capacity(num_machines);
    let mut pending = sequenced.iter().filter(|&&s| !s).count();
    let mut best_seq: Vec<usize> = Vec::new();
    let mut cur_seq: Vec<usize> = Vec::new();
    let mut saved_seq: Vec<usize> = Vec::new();

    while pending > 0 {
        let mut best_m = NONE_USIZE;
        let mut best_val = 0u32;
        for m in 0..num_machines {
            if sequenced[m] { continue; }
            if !sbp_heads_tails_excl(&ds, m, &mut b) { continue; }
            b.load_machine(&ds, &members[m]);
            let Some(val) = sbp_carlier_with_budget(&b.r, &b.p, &b.q, &mut cb, SBP_NODE_BUDGET) else { continue };
            if cb.best_order.len() != b.nodes.len() { continue; }
            if best_m == NONE_USIZE || val > best_val {
                best_val = val;
                best_m = m;
                best_seq.clear();
                for &pos in cb.best_order.iter() { best_seq.push(b.nodes[pos]); }
            }
        }
        if best_m == NONE_USIZE { return None; }

        ds.machine_seq[best_m].clear();
        ds.machine_seq[best_m].extend_from_slice(&best_seq);
        if !sbp_heads_tails_excl(&ds, usize::MAX, &mut b) {
            ds.machine_seq[best_m].clear();
            if !sbp_heads_tails_excl(&ds, best_m, &mut b) { return None; }
            let mut order: Vec<usize> = members[best_m].clone();
            order.sort_by(|&x, &y| b.head[x].cmp(&b.head[y]).then(x.cmp(&y)));
            ds.machine_seq[best_m].clear();
            ds.machine_seq[best_m].extend_from_slice(&order);
            if !sbp_heads_tails_excl(&ds, usize::MAX, &mut b) { return None; }
        }
        sequenced[best_m] = true;
        fixed_order.push(best_m);
        pending -= 1;

        let cap = if reopt_cycles == 0 { num_machines } else { reopt_cycles.min(num_machines) };
        for _ in 0..cap {
            let mut changed = false;
            for i in 0..fixed_order.len() {
                let m2 = fixed_order[i];
                if ds.machine_seq[m2].len() < 3 { continue; }
                if !sbp_heads_tails_excl(&ds, m2, &mut b) { continue; }
                b.load_machine(&ds, &members[m2]);
                cur_seq.clear();
                for &nd in &ds.machine_seq[m2] {
                    let pos = member_pos[nd];
                    if b.nodes.get(pos).copied() != Some(nd) { return None; }
                    cur_seq.push(pos);
                }
                let cur_val = sbp_eval_order(cur_seq.iter().copied(), &b.r, &b.p, &b.q);
                let Some(val) = sbp_carlier_with_budget(&b.r, &b.p, &b.q, &mut cb, SBP_NODE_BUDGET) else { continue };
                if val >= cur_val { continue; }
                if cb.best_order.len() != b.nodes.len() { continue; }
                saved_seq.clear();
                saved_seq.extend_from_slice(&ds.machine_seq[m2]);
                ds.machine_seq[m2].clear();
                for &pos in cb.best_order.iter() { ds.machine_seq[m2].push(b.nodes[pos]); }
                if !sbp_heads_tails_excl(&ds, usize::MAX, &mut b) {
                    ds.machine_seq[m2].clear();
                    ds.machine_seq[m2].extend_from_slice(&saved_seq);
                } else {
                    changed = true;
                }
            }
            if !changed { break; }
        }
    }

    let (mk, _) = eval_disj(&ds, &mut buf)?;
    Some((disj_to_solution(pre, &ds, &buf.start), mk))
}

const CONSTRUCT_POOL_CAP: usize = 15;
const K_HI: usize = 6;

fn record(best_mk: &mut u32, best: &mut Solution, sol: &Solution, mk: u32, save: &dyn Fn(&Solution) -> Result<()>) -> Result<bool> {
    if mk < *best_mk {
        *best_mk = mk;
        *best = sol.clone();
        save(sol)?;
        return Ok(true);
    }
    Ok(false)
}

fn pick_competitive_alternative_seed(
    pre: &Pre,
    num_machines: usize,
    top: &[(Solution, u32)],
) -> Option<usize> {
    if top.len() < 2 { return None; }
    let best_mk = top[0].1;
    let quality_band = ((best_mk as f64) * (0.008 + 0.008 * pre.jobshopness))
        .max(pre.avg_op_min * 2.0) as u32;
    let keys: Vec<Vec<u32>> = top.iter().map(|(sol, _)| ts_seed_key(pre, num_machines, sol)).collect();
    let min_distance = ((keys[0].len() / 50).max(4)) as u32;
    let mut chosen: Option<usize> = None;
    let mut chosen_distance = 0u32;
    for i in 1..top.len() {
        if top[i].1 > best_mk.saturating_add(quality_band) { continue; }
        let distance = ts_seed_key_distance(&keys[0], &keys[i]);
        if distance < min_distance { continue; }
        let better = match chosen {
            None => true,
            Some(previous) => {
                distance > chosen_distance
                    || (distance == chosen_distance && top[i].1 < top[previous].1)
            }
        };
        if better {
            chosen = Some(i);
            chosen_distance = distance;
        }
    }
    chosen
}

fn pick_diverse_ts_seeds(
    pre: &Pre,
    num_machines: usize,
    top: &[(Solution, u32)],
    n_best: usize,
    n_diverse: usize,
) -> Vec<usize> {
    let pool_len = top.len();
    if pool_len == 0 { return Vec::new(); }
    let n_best = n_best.min(pool_len);
    let mut picked: Vec<usize> = (0..n_best).collect();
    let want = (n_best + n_diverse).min(pool_len);
    if picked.len() >= want { return picked; }
    let keys: Vec<Vec<u32>> = top.iter().map(|(s, _)| ts_seed_key(pre, num_machines, s)).collect();
    let mut taken = vec![false; pool_len];
    for &i in &picked { taken[i] = true; }
    let mut min_d = vec![u32::MAX; pool_len];
    for i in 0..pool_len {
        if taken[i] { continue; }
        for &p in &picked {
            let d = ts_seed_key_distance(&keys[p], &keys[i]);
            if d < min_d[i] { min_d[i] = d; }
        }
    }
    while picked.len() < want {
        let mut best: Option<usize> = None;
        let mut best_d = 0u32;
        for i in 0..pool_len {
            if taken[i] { continue; }
            if best.is_none() || min_d[i] > best_d {
                best = Some(i);
                best_d = min_d[i];
            }
        }
        let Some(b) = best else { break };
        picked.push(b);
        taken[b] = true;
        for i in 0..pool_len {
            if taken[i] { continue; }
            let d = ts_seed_key_distance(&keys[b], &keys[i]);
            if d < min_d[i] { min_d[i] = d; }
        }
    }
    picked
}

fn apply_sbp_incumbent(
    pre: &Pre,
    challenge: &Challenge,
    best_solution: &mut Solution,
    best_makespan: &mut u32,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
) -> Result<bool> {
    let Some((sol, mk)) = sbp_reoptimize(pre, challenge, best_solution, super::SBP_INC_ROUNDS) else {
        return Ok(false);
    };
    if !record(best_makespan, best_solution, &sol, mk, save_solution)? { return Ok(false); }
    Ok(true)
}

fn run_old_final(
    bound: &super::BoundState, pre: &Pre, challenge: &Challenge,
    best_solution: &mut Solution, best_makespan: &mut u32,
    tenure: usize,
    save: &dyn Fn(&Solution) -> Result<()>,
) -> Result<()> {
    let iters = 550_000;
    if let Some((sol, mk)) = tabu_search_phase_impl::<false>(bound, pre, challenge, best_solution, iters, tenure, 0, save, *best_makespan)? {
        record(best_makespan, best_solution, &sol, mk, save)?;
    }
    if let Some((sol, mk)) = sbp_reoptimize_mode::<true>(pre, challenge, best_solution, 2) {
        record(best_makespan, best_solution, &sol, mk, save)?;
    }
    Ok(())
}

fn solve_opt_tail(
    bound: &super::BoundState,
    pre: &Pre,
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    greedy_sol: &Solution,
    mut best_solution: Solution,
    mut best_makespan: u32,
    top_solutions: Vec<(Solution, u32)>,
) -> Result<()> {
    let ts_tenure = ((pre.total_ops as f64).sqrt() as usize * (100 + (pre.load_cv * 60.0) as usize) / 100).clamp(8, 24);
    let mut picked = pick_diverse_ts_seeds(pre, challenge.num_machines, &top_solutions, 2, super::DIVERSE_STARTS);
    if pre.total_ops <= 5000 {
        if let Some(idx) = pick_competitive_alternative_seed(pre, challenge.num_machines, &top_solutions) {
            if !picked.contains(&idx) { picked.push(idx); }
        }
    }
    for &idx in &picked {
        if let Some((sol, mk)) = tabu_search_phase(bound, pre, challenge, &top_solutions[idx].0, super::START_ITERS, ts_tenure, 0, save_solution, best_makespan)? {
            record(&mut best_makespan, &mut best_solution, &sol, mk, save_solution)?;
        }
    }
    let mut sbp_seeds: Vec<(Solution, u32)> = Vec::new();
    for cycles in super::SBP_SEED_CYCLES {
        if let Some((sol, mk)) = sbp_construct_seed(pre, challenge, greedy_sol, cycles) {
            record(&mut best_makespan, &mut best_solution, &sol, mk, save_solution)?;
            if let Some((_, previous_mk)) = sbp_seeds.last() {
                if mk == *previous_mk {
                    let k0 = ts_seed_key(pre, challenge.num_machines, &sbp_seeds[0].0);
                    let k1 = ts_seed_key(pre, challenge.num_machines, &sol);
                    if ts_seed_key_distance(&k0, &k1) == 0 { continue; }
                }
            }
            sbp_seeds.push((sol, mk));
        }
    }
    for (seed, _) in &sbp_seeds {
        if let Some((sol, mk)) = tabu_search_phase(bound, pre, challenge, seed, super::SEED_ITERS, ts_tenure, 0, save_solution, best_makespan)? {
            record(&mut best_makespan, &mut best_solution, &sol, mk, save_solution)?;
        }
    }
    apply_sbp_incumbent(pre, challenge, &mut best_solution, &mut best_makespan, save_solution)?;
    if let Some((sol, mk)) = tabu_search_phase(bound, pre, challenge, &best_solution, super::FINAL_ITERS, ts_tenure, 0, save_solution, best_makespan)? {
        record(&mut best_makespan, &mut best_solution, &sol, mk, save_solution)?;
    }
    if apply_sbp_incumbent(pre, challenge, &mut best_solution, &mut best_makespan, save_solution)? {
        if let Some((sol, mk)) = tabu_search_phase(bound, pre, challenge, &best_solution, super::SBP_INC_ITERS, ts_tenure, 0, save_solution, best_makespan)? {
            record(&mut best_makespan, &mut best_solution, &sol, mk, save_solution)?;
        }
        apply_sbp_incumbent(pre, challenge, &mut best_solution, &mut best_makespan, save_solution)?;
    }
    if pre.total_ops <= 3000 && challenge.num_machines <= 80 {
        let seed = best_solution.clone();
        if let Some((sol, mk)) = tabu_search_phase(bound, pre, challenge, &seed, super::DEEP_ITERS, ts_tenure, 300_000, save_solution, best_makespan)? {
            record(&mut best_makespan, &mut best_solution, &sol, mk, save_solution)?;
        }
        apply_sbp_incumbent(pre, challenge, &mut best_solution, &mut best_makespan, save_solution)?;
    }
    if (best_makespan as u64) > bound.lb {
        run_old_final(bound, pre, challenge, &mut best_solution, &mut best_makespan, ts_tenure, save_solution)?;
    }
    let x = crate::job_scheduling::lodunek_v6::job_v3::extend(best_makespan);
    if x > 0.0 {
        for r in 0..crate::job_scheduling::lodunek_v6::job_v3::ext_rounds() {
            if r > 0 && !crate::job_scheduling::lodunek_v6::job_v3::ext_again(best_makespan) {
                break;
            }
            crate::job_scheduling::lodunek_v6::job_v3::set_job_salt(r as u64);
            let seed = best_solution.clone();
            if let Some((sol, mk)) = tabu_search_phase(bound, pre, challenge, &seed, (super::DEEP_ITERS as f64 * x) as usize, ts_tenure, 300_000, save_solution, best_makespan)? {
                record(&mut best_makespan, &mut best_solution, &sol, mk, save_solution)?;
            }
            apply_sbp_incumbent(pre, challenge, &mut best_solution, &mut best_makespan, save_solution)?;
            if (best_makespan as u64) > bound.lb {
                run_old_final(bound, pre, challenge, &mut best_solution, &mut best_makespan, ts_tenure, save_solution)?;
            }
            crate::job_scheduling::lodunek_v6::job_v3::set_job_salt(0);
        }
    }
    save_solution(&best_solution)?;
    Ok(())
}


pub fn solve(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    pre: &Pre,
) -> Result<bool> {
    let bound = super::BoundState::new(pre, challenge.num_machines);
    let guarded = |sol: &Solution| -> Result<()> {
        save_solution(sol)?;
        if bound.offer(pre, sol) { return Err(anyhow::Error::new(super::BoundReached)); }
        Ok(())
    };
    let result = solve_inner(&bound, challenge, &guarded, pre);
    match result {
        Err(e) if e.downcast_ref::<super::BoundReached>().is_some() => Ok(true),
        other => other.map(|()| false),
    }
}

fn solve_inner(
    bound: &super::BoundState, challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>, pre: &Pre,
) -> Result<()> {
    let (greedy_sol, greedy_mk) = run_simple_greedy_baseline(challenge, pre)?;
    save_solution(&greedy_sol)?;

    let mut rng = SmallRng::from_seed(challenge.seed);
    let mut best_makespan = greedy_mk;
    let mut best_solution: Solution = greedy_sol.clone();
    let mut top_solutions: Vec<(Solution, u32)> = Vec::new();
    push_top_solutions(&mut top_solutions, &greedy_sol, greedy_mk, CONSTRUCT_POOL_CAP);
    let target_margin: u32 = ((pre.avg_op_min * (0.9 + 0.6 * pre.jobshopness)).max(1.0)) as u32;

    let mut ranked: Vec<(Rule, u32, Solution)> = Vec::with_capacity(RULES.len());
    for &rule in &RULES {
        let (sol, mk) = construct_solution_conflict(challenge, pre, rule, 0, None, &mut rng, None)?;
        record(&mut best_makespan, &mut best_solution, &sol, mk, save_solution)?;
        push_top_solutions(&mut top_solutions, &sol, mk, CONSTRUCT_POOL_CAP);
        ranked.push((rule, mk, sol));
    }
    ranked.sort_by_key(|x| x.1);
    let r0 = ranked[0].0;
    let r1 = ranked.get(1).map(|x| x.0).unwrap_or(r0);
    let r2 = ranked.get(2).map(|x| x.0).unwrap_or(r1);
    let mut rule_best: Vec<u32> = vec![u32::MAX; RULES.len()];
    let mut rule_tries: Vec<u32> = vec![0u32; RULES.len()];
    for (rr, mk, _) in &ranked {
        let idx = rule_idx(*rr);
        rule_best[idx] = rule_best[idx].min(*mk);
        rule_tries[idx] = rule_tries[idx].saturating_add(1);
    }

    let base = &ranked[0].2;
    let mut learned_jb = job_bias_from_solution(pre, base);
    let mut learned_mp = machine_penalty_from_solution(pre, base, challenge.num_machines);
    let mut learn_updates_left = 4usize;
    let mut stuck: usize = 0;
    for r in 0..NUM_RESTARTS {
        let late = r >= (NUM_RESTARTS * 2) / 3;
        let (k_min, k_max) = if stuck > 170 { (4usize, K_HI) } else if stuck > 90 { (3usize, K_HI) } else if stuck > 35 { (2usize, K_HI) } else { (2usize, K_HI.min(4)) };
        let rule = if r < 35 {
            let u: f64 = rng.gen();
            if u < 0.52 { r0 } else if u < 0.80 { r1 } else if u < 0.92 { r2 } else { RULES[rng.gen_range(0..RULES.len())] }
        } else {
            choose_rule_bandit(&mut rng, &rule_best, &rule_tries, best_makespan, target_margin, stuck, late)
        };
        let k = rng.gen_range(k_min..=k_max);
        let learn_base = (0.08 + 0.22 * pre.jobshopness).clamp(0.05, 0.42);
        let learn_boost = (1.0 + 0.35 * ((stuck as f64) / 120.0).clamp(0.0, 1.0)).clamp(1.0, 1.35);
        let learn_p = (learn_base * learn_boost).clamp(0.0, 0.60);
        let use_learn = rng.gen::<f64>() < learn_p;
        let target = if best_makespan >= u32::MAX / 2 {
            None
        } else { Some(best_makespan.saturating_add(target_margin)) };
        let guidance: Guidance = if use_learn { Some((&learned_jb, &learned_mp)) } else { None };
        let (sol, mk) = construct_solution_conflict(challenge, pre, rule, k, target, &mut rng, guidance)?;
        let ridx = rule_idx(rule);
        rule_tries[ridx] = rule_tries[ridx].saturating_add(1);
        rule_best[ridx] = rule_best[ridx].min(mk);
        if record(&mut best_makespan, &mut best_solution, &sol, mk, save_solution)? {
            stuck = 0;
            if learn_updates_left > 0 {
                learned_jb = job_bias_from_solution(pre, &sol);
                learned_mp = machine_penalty_from_solution(pre, &sol, challenge.num_machines);
                learn_updates_left -= 1;
            }
        } else {
            stuck = stuck.saturating_add(1);
        }
        push_top_solutions(&mut top_solutions, &sol, mk, CONSTRUCT_POOL_CAP);
    }

    let mut refine_results: Vec<(Solution, u32)> = Vec::new();
    for (base_sol, _) in top_solutions.iter() {
        let jb = job_bias_from_solution(pre, base_sol);
        let mp = machine_penalty_from_solution(pre, base_sol, challenge.num_machines);
        let anti_jb = invert_job_bias_guidance(&jb);
        let anti_mp = invert_machine_penalty_guidance(&mp);
        let target_ls = if best_makespan >= u32::MAX / 2 {
            None
        } else { Some(best_makespan.saturating_add(target_margin / 2)) };
        for attempt in 0..super::REFINE_TRIES {
            let use_anti = attempt % 2 == 1;
            let rule = match attempt { 0 => r0, 1 => Rule::Adaptive, 2 => Rule::BnHeavy, 3 => Rule::EndTight, 4 => Rule::Regret, 5 => Rule::CriticalPath, 6 => Rule::EarlyEnd, 7 => Rule::MostWork, _ => r1 };
            let k = match attempt % 4 { 0 => 2, 1 => 3, 2 => 4, _ => 2 }.min(K_HI);
            let guidance: Guidance = if use_anti { Some((&anti_jb, &anti_mp)) } else { Some((&jb, &mp)) };
            let (sol, mk) = construct_solution_conflict(challenge, pre, rule, k, target_ls, &mut rng, guidance)?;
            record(&mut best_makespan, &mut best_solution, &sol, mk, save_solution)?;
            refine_results.push((sol, mk));
        }
    }
    for (sol, mk) in refine_results { push_top_solutions(&mut top_solutions, &sol, mk, CONSTRUCT_POOL_CAP); }

    solve_opt_tail(bound, pre, challenge, save_solution, &greedy_sol, best_solution, best_makespan, top_solutions)
}
}

pub mod solver {
use anyhow::Result;
use tig_challenges::job_scheduling::*;

use super::preprocess::build_pre;
use super::job_shop;

pub fn solve_challenge(challenge: &Challenge, save_solution: &dyn Fn(&Solution) -> Result<()>) -> Result<bool> {
    let pre = build_pre(challenge)?;
    job_shop::solve(challenge, save_solution, &pre)
}
}
}
mod khgraph {
use anyhow::Result;

pub(super) fn processing_row(op: &std::collections::HashMap<usize, u32>, num_machines: usize) -> Result<Vec<Option<u32>>> {
    let mut row = vec![None; num_machines];
    for (&m, &pt) in op {
        let slot = row.get_mut(m).ok_or_else(|| anyhow::anyhow!("machine id out of range"))?;
        *slot = Some(pt);
    }
    Ok(row)
}

pub mod model {
    use tig_challenges::job_scheduling::Challenge;

    pub struct Model {
        pub n_jobs: usize,
        pub n_machines: usize,
        pub n_ops: usize,
        pub job_base: Vec<u32>,
        pub job_len: Vec<u32>,
        pub opt_lo: Vec<u32>,
        pub opt_hi: Vec<u32>,
        pub opts: Vec<(u32, u32)>,
    }

    impl Model {
        pub fn build(challenge: &Challenge) -> Model {
            let n_jobs = challenge.num_jobs;
            let n_machines = challenge.num_machines;

            let mut job_prod = Vec::with_capacity(n_jobs);
            for (product, count) in challenge.jobs_per_product.iter().enumerate() {
                for _ in 0..*count {
                    job_prod.push(product);
                }
            }

            let prod_len: Vec<usize> = challenge
                .product_processing_times
                .iter()
                .map(|ops| ops.len())
                .collect();

            let mut prod_opts: Vec<Vec<Vec<(u32, u32)>>> = Vec::with_capacity(prod_len.len());
            for ops in challenge.product_processing_times.iter() {
                let mut per_pos = Vec::with_capacity(ops.len());
                for op in ops.iter() {
                    let e = super::processing_row(op, n_machines)
                        .expect("machine id out of range")
                        .into_iter()
                        .enumerate()
                        .filter_map(|(m, t)| t.map(|t| (m as u32, t)))
                        .collect();
                    per_pos.push(e);
                }
                prod_opts.push(per_pos);
            }

            let mut job_base = Vec::with_capacity(n_jobs);
            let mut job_len = Vec::with_capacity(n_jobs);
            let mut n_ops = 0usize;
            let mut opt_lo = Vec::new();
            let mut opt_hi = Vec::new();
            let mut opts: Vec<(u32, u32)> = Vec::new();

            for j in 0..n_jobs {
                let p = job_prod[j];
                job_base.push(n_ops as u32);
                job_len.push(prod_len[p] as u32);
                for k in 0..prod_len[p] {
                    n_ops += 1;
                    opt_lo.push(opts.len() as u32);
                    opts.extend_from_slice(&prod_opts[p][k]);
                    opt_hi.push(opts.len() as u32);
                }
            }

            Model {
                n_jobs,
                n_machines,
                n_ops,
                job_base,
                job_len,
                opt_lo,
                opt_hi,
                opts,
            }
        }

        #[inline]
        pub fn dur_on(&self, o: usize, m: u32) -> Option<u32> {
            let lo = self.opt_lo[o] as usize;
            let hi = self.opt_hi[o] as usize;
            for i in lo..hi {
                if self.opts[i].0 == m {
                    return Some(self.opts[i].1);
                }
            }
            None
        }

        #[inline]
        pub fn n_opts(&self, o: usize) -> usize {
            (self.opt_hi[o] - self.opt_lo[o]) as usize
        }
    }
}

pub mod graph {
    use super::model::Model;

    pub const NONE: i32 = -1;

    const R_HEAD: usize = 0;
    const R_DUR: usize = 1;
    const R_QEND: usize = 2;
    const R_JN: usize = 3;
    const R_JP: usize = 4;
    const R_MN: usize = 5;
    const R_MP: usize = 6;
    const R_ORD: usize = 7;
    const R_JN_ORD: usize = 8;
    const R_MN_ORD: usize = 9;
    const R_JP_ORD: usize = 10;
    const R_MP_ORD: usize = 11;
    const R_JN_S: usize = 12;
    const R_JP_S: usize = 13;
    const R_MN_S: usize = 14;
    const R_MP_S: usize = 15;
    const RNONE: u32 = u32::MAX;

    #[repr(C, align(64))]
    #[derive(Clone, Copy)]
    struct Rec([u32; 16]);

    pub struct Graph {
        pub n_ops: usize,
        pub n_mach: usize,
        pub jnext: Vec<i32>,
        pub jprev: Vec<i32>,
        pub mach: Vec<u32>,
        pub dur: Vec<u32>,
        pub mseq: Vec<Vec<u32>>,
        pub mpos: Vec<u32>,

        indeg: Vec<u8>,
        indeg_full: Vec<u8>,
        topo: Vec<u32>,
        stack: Vec<u32>,
        pub head: Vec<u32>,
        pub qend: Vec<u32>,
        mnx: Vec<i32>,
        mpv: Vec<i32>,
        rec: Vec<Rec>,
        pub makespan: u32,

        ord: Vec<u32>,
        oat: Vec<u32>,
        markf: Vec<u32>,
        markb: Vec<u32>,
        pk_stamp: u32,
        pk_stk: Vec<u32>,
        pk_df: Vec<u32>,
        pk_db: Vec<u32>,
        pk_pool: Vec<u32>,
        seed: Vec<u32>,
        seed_n: usize,
        sdup: Vec<u32>,
        sstamp: u32,
        qseed: Vec<u32>,
        qseed_n: usize,
        qdup: Vec<u32>,
        qstamp: u32,
        dbits: Vec<u64>,
        mbase: Vec<u32>,
        critbits: Vec<u64>,
        cstamp: Vec<u32>,
        cstamp_cur: u32,
        cqueue: Vec<u32>,
        job_last: Vec<u32>,
        full: bool,
        full_q: bool,
        cyc: bool,
        pub chg: Vec<u32>,
        pub chg_n: usize,
        pub chg_full: bool,
    }

    impl Graph {
        pub fn new(md: &Model) -> Graph {
            let n = md.n_ops;
            let mut jnext = vec![NONE; n];
            let mut jprev = vec![NONE; n];
            for j in 0..md.n_jobs {
                let base = md.job_base[j] as usize;
                let len = md.job_len[j] as usize;
                for k in 0..len {
                    let o = base + k;
                    if k + 1 < len {
                        jnext[o] = (o + 1) as i32;
                    }
                    if k > 0 {
                        jprev[o] = (o - 1) as i32;
                    }
                }
            }
            let mut job_last: Vec<u32> = Vec::with_capacity(md.n_jobs);
            for o in 0..n {
                if jnext[o] == NONE {
                    job_last.push(o as u32);
                }
            }
            let mut indeg_full = vec![1u8; n];
            for o in 0..n {
                if jprev[o] != NONE {
                    indeg_full[o] = 2;
                }
            }
            let sent = n as u32;
            let srank = (((n + 63) / 64) * 64) as u32;
            let mut rec: Vec<Rec> = Vec::with_capacity(n + 1);
            for o in 0..n {
                rec.push(Rec([
                    0,
                    0,
                    0,
                    jnext[o] as u32,
                    jprev[o] as u32,
                    RNONE,
                    RNONE,
                    0,
                    0,
                    srank,
                    0,
                    srank,
                    if jnext[o] == NONE {
                        sent
                    } else {
                        jnext[o] as u32
                    },
                    if jprev[o] == NONE {
                        sent
                    } else {
                        jprev[o] as u32
                    },
                    sent,
                    sent,
                ]));
            }
            rec.push(Rec([
                0, 0, 0, RNONE, RNONE, RNONE, RNONE, srank, srank, srank, srank, srank, sent, sent,
                sent, sent,
            ]));
            Graph {
                n_ops: n,
                n_mach: md.n_machines,
                jnext,
                jprev,
                mach: vec![0; n],
                dur: vec![0; n],
                mseq: vec![Vec::new(); md.n_machines],
                mpos: vec![0; n],
                indeg: vec![0; n],
                indeg_full,
                topo: vec![0; n],
                stack: vec![0; n],
                head: vec![0; n],
                qend: vec![0; n],
                mnx: vec![NONE; n],
                mpv: vec![NONE; n],
                rec,
                makespan: u32::MAX,
                ord: vec![0; n],
                oat: vec![0; n],
                markf: vec![0; n],
                markb: vec![0; n],
                pk_stamp: 1,
                pk_stk: vec![0; n + 1],
                pk_df: vec![0; n + 1],
                pk_db: vec![0; n + 1],
                pk_pool: vec![0; 2 * n + 2],
                seed: vec![0; n + 1],
                seed_n: 0,
                sdup: vec![0; n],
                sstamp: 1,
                qseed: vec![0; n + 1],
                qseed_n: 0,
                qdup: vec![0; n],
                qstamp: 1,
                dbits: vec![0; (n + 63) / 64 + 1],
                mbase: vec![0; md.n_machines + 1],
                critbits: vec![0; (n + 63) / 64],
                cstamp: vec![0; n],
                cstamp_cur: 0,
                cqueue: vec![0; n],
                job_last,
                full: true,
                full_q: true,
                cyc: false,
                chg: vec![0; 4 * n + 4],
                chg_n: 0,
                chg_full: true,
            }
        }

        #[inline(always)]
        fn sent_rank(&self) -> u32 {
            (((self.n_ops + 63) / 64) * 64) as u32
        }

        #[inline(always)]
        fn rec_rend(&self, o: usize) -> u32 {
            let r = unsafe { self.rec.get_unchecked(o) }.0;
            r[R_HEAD] + r[R_DUR]
        }
        #[inline(always)]
        fn rec_qend(&self, o: usize) -> u32 {
            unsafe { self.rec.get_unchecked(o) }.0[R_QEND]
        }
        #[inline(always)]
        fn rec_rp(&self, x: i32) -> u32 {
            self.rec_rend((x as usize).min(self.n_ops))
        }
        #[inline(always)]
        fn rec_qp(&self, x: i32) -> u32 {
            self.rec_qend((x as usize).min(self.n_ops))
        }
        #[inline(always)]
        pub fn ins_rend(&self, o: usize) -> u32 {
            self.rec_rend(o)
        }
        #[inline(always)]
        pub fn ins_qend(&self, o: usize) -> u32 {
            self.rec_qend(o)
        }
        #[inline(always)]
        pub fn ins_rp(&self, x: i32) -> u32 {
            self.rec_rp(x)
        }
        #[inline(always)]
        pub fn ins_qp(&self, x: i32) -> u32 {
            self.rec_qp(x)
        }

        #[inline]
        pub fn mnext(&self, o: usize) -> i32 {
            self.mnx[o]
        }

        #[inline]
        pub fn mprev(&self, o: usize) -> i32 {
            self.mpv[o]
        }

        pub fn load_schedule(&mut self, md: &Model, sched: &[Vec<(usize, u32)>]) -> bool {
            self.full = true;
            self.full_q = true;
            self.cyc = false;
            if sched.len() != md.n_jobs {
                return false;
            }
            for s in self.mseq.iter_mut() {
                s.clear();
            }
            let mut tmp: Vec<Vec<(u32, u32)>> = vec![Vec::new(); self.n_mach];
            for j in 0..md.n_jobs {
                let base = md.job_base[j] as usize;
                let len = md.job_len[j] as usize;
                if sched[j].len() != len {
                    return false;
                }
                for k in 0..len {
                    let o = base + k;
                    let (m, st) = sched[j][k];
                    if m >= self.n_mach {
                        return false;
                    }
                    let d = match md.dur_on(o, m as u32) {
                        Some(d) => d,
                        None => return false,
                    };
                    self.mach[o] = m as u32;
                    self.dur[o] = d;
                    self.rec[o].0[R_DUR] = d;
                    tmp[m].push((st, o as u32));
                }
            }
            for m in 0..self.n_mach {
                tmp[m].sort_unstable();
                for (i, &(_, o)) in tmp[m].iter().enumerate() {
                    self.mseq[m].push(o);
                    self.mpos[o as usize] = i as u32;
                }
            }
            self.relink_all();
            true
        }

        #[inline]
        fn relink(&mut self, m: usize, lo: usize, hi: usize) {
            let len = self.mseq[m].len();
            if len == 0 {
                return;
            }
            let hi = if hi >= len { len - 1 } else { hi };
            let mut i = lo;
            while i <= hi {
                let o = self.mseq[m][i] as usize;
                let nx = if i + 1 < len {
                    self.mseq[m][i + 1] as i32
                } else {
                    NONE
                };
                let pv = if i > 0 {
                    self.mseq[m][i - 1] as i32
                } else {
                    NONE
                };
                self.mnx[o] = nx;
                self.mpv[o] = pv;
                self.rec[o].0[R_MN] = nx as u32;
                self.rec[o].0[R_MP] = pv as u32;
                let srank = self.sent_rank();
                let sent = self.n_ops as u32;
                self.rec[o].0[R_MN_ORD] = if nx == NONE {
                    srank
                } else {
                    self.ord[nx as usize]
                };
                self.rec[o].0[R_MP_ORD] = if pv == NONE {
                    srank
                } else {
                    self.ord[pv as usize]
                };
                self.rec[o].0[R_MN_S] = if nx == NONE { sent } else { nx as u32 };
                self.rec[o].0[R_MP_S] = if pv == NONE { sent } else { pv as u32 };
                self.touch(o);
                i += 1;
            }
        }

        fn relink_all(&mut self) {
            for m in 0..self.n_mach {
                let len = self.mseq[m].len();
                if len > 0 {
                    self.relink(m, 0, len - 1);
                }
            }
        }

        #[cfg(debug_assertions)]
        fn links_consistent(&self) -> bool {
            let n = self.n_ops;
            let mut mnx = vec![NONE; n];
            let mut mpv = vec![NONE; n];
            let mut seen = vec![false; n];
            for m in 0..self.n_mach {
                let s = &self.mseq[m];
                for i in 0..s.len() {
                    let o = s[i] as usize;
                    if seen[o] || self.mpos[o] as usize != i || self.mach[o] as usize != m {
                        return false;
                    }
                    seen[o] = true;
                    mnx[o] = if i + 1 < s.len() {
                        s[i + 1] as i32
                    } else {
                        NONE
                    };
                    mpv[o] = if i > 0 { s[i - 1] as i32 } else { NONE };
                }
            }
            seen.iter().all(|&b| b) && mnx == self.mnx && mpv == self.mpv
        }

        #[cfg(not(debug_assertions))]
        #[inline(always)]
        fn links_consistent(&self) -> bool {
            true
        }

        #[cfg(debug_assertions)]
        fn debug_check_rec(&self) -> bool {
            let srank = self.sent_rank();
            let sent = self.n_ops as u32;
            for o in 0..self.n_ops {
                let r = &self.rec[o].0;
                if r[R_HEAD] != self.head[o]
                    || r[R_DUR] != self.dur[o]
                    || r[R_QEND] != self.qend[o]
                    || r[R_JN] != self.jnext[o] as u32
                    || r[R_JP] != self.jprev[o] as u32
                    || r[R_MN] != self.mnx[o] as u32
                    || r[R_MP] != self.mpv[o] as u32
                    || r[R_ORD] != self.ord[o]
                    || r[R_JN_ORD]
                        != (if self.jnext[o] == NONE {
                            srank
                        } else {
                            self.ord[self.jnext[o] as usize]
                        })
                    || r[R_MN_ORD]
                        != (if self.mnx[o] == NONE {
                            srank
                        } else {
                            self.ord[self.mnx[o] as usize]
                        })
                    || r[R_JP_ORD]
                        != (if self.jprev[o] == NONE {
                            srank
                        } else {
                            self.ord[self.jprev[o] as usize]
                        })
                    || r[R_MP_ORD]
                        != (if self.mpv[o] == NONE {
                            srank
                        } else {
                            self.ord[self.mpv[o] as usize]
                        })
                    || r[R_JN_S]
                        != (if self.jnext[o] == NONE {
                            sent
                        } else {
                            self.jnext[o] as u32
                        })
                    || r[R_JP_S]
                        != (if self.jprev[o] == NONE {
                            sent
                        } else {
                            self.jprev[o] as u32
                        })
                    || r[R_MN_S]
                        != (if self.mnx[o] == NONE {
                            sent
                        } else {
                            self.mnx[o] as u32
                        })
                    || r[R_MP_S]
                        != (if self.mpv[o] == NONE {
                            sent
                        } else {
                            self.mpv[o] as u32
                        })
                {
                    return false;
                }
            }
            true
        }

        #[cfg(not(debug_assertions))]
        #[inline(always)]
        fn debug_check_rec(&self) -> bool {
            true
        }

        pub fn evaluate(&mut self) -> Option<u32> {
            self.evaluate_impl()
        }

        #[inline]
        fn evaluate_impl(&mut self) -> Option<u32> {
            if self.full {
                return self.evaluate_full();
            }
            if self.cyc {
                self.cyc = false;
                self.makespan = u32::MAX;
                return None;
            }
            self.eval_incr()
        }

        fn evaluate_full(&mut self) -> Option<u32> {
            let n = self.n_ops;
            debug_assert!(self.links_consistent(), "mnx/mpv out of sync with mseq");
            self.head.fill(0);
            for r in self.rec.iter_mut() {
                r.0[R_HEAD] = 0;
            }
            self.indeg.copy_from_slice(&self.indeg_full);
            let mut sl = 0usize;
            for m in 0..self.n_mach {
                if self.mseq[m].is_empty() {
                    continue;
                }
                let o = self.mseq[m][0] as usize;
                self.indeg[o] -= 1;
                if self.indeg[o] == 0 {
                    self.stack[sl] = o as u32;
                    sl += 1;
                }
            }
            let mut tl = 0usize;
            let mut ms = 0u32;
            while sl > 0 {
                sl -= 1;
                let o = self.stack[sl] as usize;
                self.topo[tl] = o as u32;
                tl += 1;
                let f = self.head[o] + self.dur[o];
                if f > ms {
                    ms = f;
                }
                let jn = self.jnext[o];
                if jn != NONE {
                    let jn = jn as usize;
                    if f > self.head[jn] {
                        self.head[jn] = f;
                        self.rec[jn].0[R_HEAD] = f;
                    }
                    self.indeg[jn] -= 1;
                    if self.indeg[jn] == 0 {
                        self.stack[sl] = jn as u32;
                        sl += 1;
                    }
                }
                let mn = self.mnx[o];
                if mn != NONE {
                    let mn = mn as usize;
                    if f > self.head[mn] {
                        self.head[mn] = f;
                        self.rec[mn].0[R_HEAD] = f;
                    }
                    self.indeg[mn] -= 1;
                    if self.indeg[mn] == 0 {
                        self.stack[sl] = mn as u32;
                        sl += 1;
                    }
                }
            }
            if tl != n {
                self.makespan = u32::MAX;
                return None;
            }
            for i in 0..tl {
                let o = self.topo[i] as usize;
                self.ord[o] = i as u32;
                self.rec[o].0[R_ORD] = i as u32;
                self.oat[i] = o as u32;
            }
            let srank = self.sent_rank();
            for o in 0..n {
                let r = &mut self.rec[o].0;
                r[R_JN_ORD] = if r[R_JN] == RNONE {
                    srank
                } else {
                    self.ord[r[R_JN] as usize]
                };
                r[R_MN_ORD] = if r[R_MN] == RNONE {
                    srank
                } else {
                    self.ord[r[R_MN] as usize]
                };
                r[R_JP_ORD] = if r[R_JP] == RNONE {
                    srank
                } else {
                    self.ord[r[R_JP] as usize]
                };
                r[R_MP_ORD] = if r[R_MP] == RNONE {
                    srank
                } else {
                    self.ord[r[R_MP] as usize]
                };
            }
            debug_assert!(
                self.debug_check_rec(),
                "rec out of sync after evaluate_full"
            );
            self.full = false;
            self.full_q = true;
            self.cyc = false;
            self.seed_n = 0;
            self.sstamp = self.sstamp.wrapping_add(1);
            self.makespan = ms;
            Some(ms)
        }

        fn tails_full(&mut self) {
            let n = self.n_ops;
            let mut i = n;
            while i > 0 {
                i -= 1;
                let o = self.oat[i] as usize;
                let mut t = 0u32;
                let jn = self.jnext[o];
                if jn != NONE {
                    let v = self.qend[jn as usize];
                    if v > t {
                        t = v;
                    }
                }
                let mn = self.mnx[o];
                if mn != NONE {
                    let v = self.qend[mn as usize];
                    if v > t {
                        t = v;
                    }
                }
                let v = t + self.dur[o];
                self.qend[o] = v;
                self.rec[o].0[R_QEND] = v;
            }
            self.full_q = false;
            self.qseed_n = 0;
            Self::bump(&mut self.qstamp, &mut self.qdup);
        }

        #[inline]
        pub fn is_critical(&self, o: usize) -> bool {
            self.head[o] + self.qend[o] == self.makespan
        }

        pub fn critical_blocks_flex(
            &mut self,
            md: &Model,
            out: &mut Vec<(u32, u32, u32)>,
            flex: &mut Vec<u32>,
            want_flex: bool,
        ) {
            out.clear();
            flex.clear();
            if self.makespan == u32::MAX {
                self.blocks_by_scan(md, out, flex, want_flex);
                return;
            }
            if !self.mark_critical() {
                out.clear();
                flex.clear();
                self.blocks_by_scan(md, out, flex, want_flex);
                return;
            }
            self.blocks_from_bits(md, out, flex, want_flex);
        }

        #[inline]
        fn crit_cap(&self) -> usize {
            self.n_ops / 8
        }

        fn mark_critical(&mut self) -> bool {
            let mut acc = 0u32;
            for m in 0..self.n_mach {
                self.mbase[m] = acc;
                acc += self.mseq[m].len() as u32;
            }
            self.mbase[self.n_mach] = acc;
            let nw = (self.n_ops + 63) / 64;
            self.critbits[..nw].fill(0);

            self.cstamp_cur = self.cstamp_cur.wrapping_add(1);
            if self.cstamp_cur == 0 {
                self.cstamp.fill(0);
                self.cstamp_cur = 1;
            }
            let st = self.cstamp_cur;
            let ms = self.makespan;
            let cap = self.crit_cap();

            let mut ql = 0usize;
            for m in 0..self.n_mach {
                if self.mseq[m].is_empty() {
                    continue;
                }
                let o = self.mseq[m][0] as usize;
                if self.jprev[o] == NONE && self.qend[o] == ms {
                    self.cstamp[o] = st;
                    self.cqueue[ql] = o as u32;
                    ql += 1;
                    let slot = self.mbase[m] as usize;
                    self.critbits[slot >> 6] |= 1u64 << (slot & 63);
                }
            }

            let last = self.n_ops - 1;
            let mut hd = 0usize;
            while hd < ql {
                let o = unsafe { *self.cqueue.get_unchecked(hd) } as usize;
                hd += 1;
                let ro = unsafe { self.rec.get_unchecked(o) }.0;
                for s in [ro[R_JN_S] as usize, ro[R_MN_S] as usize] {
                    let rs = unsafe { self.rec.get_unchecked(s) }.0;
                    let sc = s.min(last);
                    let old = unsafe { *self.cstamp.get_unchecked(sc) };
                    let take = (old != st) & (rs[R_HEAD] + rs[R_QEND] == ms);
                    unsafe {
                        *self.cstamp.get_unchecked_mut(sc) = if take { st } else { old };
                        *self.cqueue.get_unchecked_mut(ql) = s as u32;
                    }
                    ql += take as usize;
                    let slot = unsafe {
                        *self
                            .mbase
                            .get_unchecked(*self.mach.get_unchecked(sc) as usize)
                    } as usize
                        + unsafe { *self.mpos.get_unchecked(sc) } as usize;
                    unsafe {
                        *self.critbits.get_unchecked_mut(slot >> 6) |= (take as u64) << (slot & 63);
                    }
                }
                if ql > cap {
                    return false;
                }
            }
            true
        }

        fn blocks_from_bits(
            &self,
            md: &Model,
            out: &mut Vec<(u32, u32, u32)>,
            flex: &mut Vec<u32>,
            want_flex: bool,
        ) {
            out.reserve(self.n_ops / 2 + 1);
            flex.reserve(self.n_ops);
            let mut out_n = out.len();
            let mut flex_n = flex.len();
            let out_ptr = out.as_mut_ptr();
            let flex_ptr = flex.as_mut_ptr();
            let mut m = 0usize;
            let mut mend = self.mbase[1] as usize;
            let mut act = false;
            let (mut rm, mut ri, mut rj) = (0usize, 0usize, 0usize);
            let mut rend = 0u32;
            for (wi, &bits) in self.critbits.iter().enumerate() {
                let mut w = bits;
                while w != 0 {
                    let slot = (wi << 6) + w.trailing_zeros() as usize;
                    w &= w - 1;
                    while slot >= mend {
                        m += 1;
                        mend = unsafe { *self.mbase.get_unchecked(m + 1) } as usize;
                    }
                    let pos = slot - unsafe { *self.mbase.get_unchecked(m) } as usize;
                    let o = unsafe { *self.mseq.get_unchecked(m).get_unchecked(pos) } as usize;
                    let ro = unsafe { self.rec.get_unchecked(o) }.0;
                    let joins = act & (m == rm) & (pos == rj + 1) & (ro[R_HEAD] == rend);
                    let n_opts =
                        unsafe { *md.opt_hi.get_unchecked(o) - *md.opt_lo.get_unchecked(o) };
                    unsafe {
                        out_ptr.add(out_n).write((rm as u32, ri as u32, rj as u32));
                        flex_ptr.add(flex_n).write(o as u32);
                    }
                    out_n += (act & !joins & (rj > ri)) as usize;
                    flex_n += (want_flex & (n_opts > 1)) as usize;
                    let mask = 0usize.wrapping_sub(joins as usize);
                    ri = (ri & mask) | (pos & !mask);
                    rm = m;
                    rj = pos;
                    rend = ro[R_HEAD] + ro[R_DUR];
                    act = true;
                }
            }
            unsafe {
                out_ptr.add(out_n).write((rm as u32, ri as u32, rj as u32));
                out.set_len(out_n + (act & (rj > ri)) as usize);
                flex.set_len(flex_n);
            }
        }

        fn blocks_by_scan(
            &self,
            md: &Model,
            out: &mut Vec<(u32, u32, u32)>,
            flex: &mut Vec<u32>,
            want_flex: bool,
        ) {
            for m in 0..self.n_mach {
                let s = &self.mseq[m];
                let len = s.len();
                let mut i = 0usize;
                while i < len {
                    let a = s[i] as usize;
                    if !self.is_critical(a) {
                        i += 1;
                        continue;
                    }
                    if want_flex && md.n_opts(a) > 1 {
                        flex.push(a as u32);
                    }
                    let mut j = i;
                    while j + 1 < len {
                        let u = s[j] as usize;
                        let v = s[j + 1] as usize;
                        if self.is_critical(v) && self.head[v] == self.head[u] + self.dur[u] {
                            if want_flex && md.n_opts(v) > 1 {
                                flex.push(v as u32);
                            }
                            j += 1;
                        } else {
                            break;
                        }
                    }
                    if j > i {
                        out.push((m as u32, i as u32, j as u32));
                    }
                    i = j + 1;
                }
            }
        }

        pub fn relocate_within(&mut self, o: usize, at: usize) -> usize {
            let m = self.mach[o] as usize;
            let p = self.mpos[o] as usize;
            if p == at {
                return p;
            }
            let v = self.mseq[m].remove(p);
            let at = at.min(self.mseq[m].len());
            self.mseq[m].insert(at, v);
            let lo = p.min(at);
            let hi = p.max(at);
            for i in lo..=hi {
                let x = self.mseq[m][i] as usize;
                self.mpos[x] = i as u32;
            }
            self.relink(m, lo.saturating_sub(1), hi + 1);
            self.pk_after_relocate(m, o, p);
            p
        }

        #[inline]
        pub fn swap_adjacent(&mut self, u: u32, v: u32) {
            let m = self.mach[u as usize] as usize;
            let pu = self.mpos[u as usize] as usize;
            let pv = self.mpos[v as usize] as usize;
            self.mseq[m].swap(pu, pv);
            self.mpos[u as usize] = pv as u32;
            self.mpos[v as usize] = pu as u32;
            let (lo, hi) = if pu < pv { (pu, pv) } else { (pv, pu) };
            self.relink(m, lo.saturating_sub(1), hi + 1);
            self.pk_after_span(m, lo, hi);
        }

        fn detach(&mut self, o: usize) {
            let m = self.mach[o] as usize;
            let p = self.mpos[o] as usize;
            self.mseq[m].remove(p);
            for i in p..self.mseq[m].len() {
                let x = self.mseq[m][i] as usize;
                self.mpos[x] = i as u32;
            }
            self.relink(m, p.saturating_sub(1), p);
            self.mnx[o] = NONE;
            self.mpv[o] = NONE;
            self.rec[o].0[R_MN] = RNONE;
            self.rec[o].0[R_MP] = RNONE;
            let srank = self.sent_rank();
            self.rec[o].0[R_MN_ORD] = srank;
            self.rec[o].0[R_MP_ORD] = srank;
            self.rec[o].0[R_MN_S] = self.n_ops as u32;
            self.rec[o].0[R_MP_S] = self.n_ops as u32;
            self.touch(o);
            let jn = self.jnext[o];
            if jn != NONE {
                self.touch(jn as usize);
            }
        }

        fn attach(&mut self, o: usize, m: u32, at: usize, dur: u32) {
            let mm = m as usize;
            let at = at.min(self.mseq[mm].len());
            self.mseq[mm].insert(at, o as u32);
            self.mach[o] = m;
            let dchg = self.dur[o] != dur;
            self.dur[o] = dur;
            self.rec[o].0[R_DUR] = dur;
            for i in at..self.mseq[mm].len() {
                let x = self.mseq[mm][i] as usize;
                self.mpos[x] = i as u32;
            }
            self.relink(mm, at.saturating_sub(1), at + 1);
            if dchg {
                let jn = self.jnext[o];
                if jn != NONE {
                    self.touch(jn as usize);
                }
            }
            self.pk_after_attach(mm, o);
        }

        pub fn reassign_at(&mut self, o: usize, m: u32, at: usize, dur: u32) -> (u32, usize, u32) {
            let old = (self.mach[o], self.mpos[o] as usize, self.dur[o]);
            self.detach(o);
            self.attach(o, m, at, dur);
            old
        }

        pub fn undo_reassign(&mut self, o: usize, old: (u32, usize, u32)) {
            self.detach(o);
            self.attach(o, old.0, old.1, old.2);
        }

        pub fn to_schedule(&self, md: &Model) -> Vec<Vec<(usize, u32)>> {
            let mut out: Vec<Vec<(usize, u32)>> = Vec::with_capacity(md.n_jobs);
            for j in 0..md.n_jobs {
                let base = md.job_base[j] as usize;
                let len = md.job_len[j] as usize;
                let mut v = Vec::with_capacity(len);
                for k in 0..len {
                    let o = base + k;
                    v.push((self.mach[o] as usize, self.head[o]));
                }
                out.push(v);
            }
            out
        }

        pub fn restore_from(&mut self, src: &GraphState) {
            self.mach.copy_from_slice(&src.mach);
            self.dur.copy_from_slice(&src.dur);
            self.mpos.copy_from_slice(&src.mpos);
            self.mnx.copy_from_slice(&src.mnx);
            self.mpv.copy_from_slice(&src.mpv);
            let sent = self.n_ops as u32;
            for o in 0..self.n_ops {
                let r = &mut self.rec[o].0;
                r[R_DUR] = src.dur[o];
                r[R_MN] = src.mnx[o] as u32;
                r[R_MP] = src.mpv[o] as u32;
                r[R_MN_S] = if src.mnx[o] == NONE {
                    sent
                } else {
                    src.mnx[o] as u32
                };
                r[R_MP_S] = if src.mpv[o] == NONE {
                    sent
                } else {
                    src.mpv[o] as u32
                };
            }
            for m in 0..self.n_mach {
                self.mseq[m].clear();
                self.mseq[m].extend_from_slice(&src.mseq[m]);
            }
            self.full = true;
            self.full_q = true;
            self.cyc = false;
        }

        pub fn snapshot(&self, dst: &mut GraphState) {
            dst.mach.copy_from_slice(&self.mach);
            dst.dur.copy_from_slice(&self.dur);
            dst.mpos.copy_from_slice(&self.mpos);
            dst.mnx.copy_from_slice(&self.mnx);
            dst.mpv.copy_from_slice(&self.mpv);
            for m in 0..self.n_mach {
                dst.mseq[m].clear();
                dst.mseq[m].extend_from_slice(&self.mseq[m]);
            }
        }
    }

    pub struct GraphState {
        pub mach: Vec<u32>,
        pub dur: Vec<u32>,
        pub mpos: Vec<u32>,
        pub mnx: Vec<i32>,
        pub mpv: Vec<i32>,
        pub mseq: Vec<Vec<u32>>,
    }

    impl GraphState {
        pub fn new(md: &Model) -> GraphState {
            GraphState {
                mach: vec![0; md.n_ops],
                dur: vec![0; md.n_ops],
                mpos: vec![0; md.n_ops],
                mnx: vec![NONE; md.n_ops],
                mpv: vec![NONE; md.n_ops],
                mseq: vec![Vec::new(); md.n_machines],
            }
        }
    }

    impl Graph {
        #[inline]
        fn bump(stamp: &mut u32, marks: &mut [u32]) {
            let v = stamp.wrapping_add(1);
            if v == 0 {
                for m in marks.iter_mut() {
                    *m = 0;
                }
                *stamp = 1;
            } else {
                *stamp = v;
            }
        }

        #[inline]
        fn touch(&mut self, o: usize) {
            if self.full {
                return;
            }
            if self.sdup[o] != self.sstamp {
                self.sdup[o] = self.sstamp;
                if self.seed_n < self.n_ops {
                    self.seed[self.seed_n] = o as u32;
                    self.seed_n += 1;
                } else {
                    self.full = true;
                    return;
                }
            }
            if self.qdup[o] != self.qstamp {
                self.qdup[o] = self.qstamp;
                if self.qseed_n < self.n_ops {
                    self.qseed[self.qseed_n] = o as u32;
                    self.qseed_n += 1;
                } else {
                    self.full_q = true;
                }
            }
        }

        fn eval_incr(&mut self) -> Option<u32> {
            let n = self.n_ops;
            if self.seed_n == 0 {
                return Some(self.makespan);
            }
            let nw = (n + 63) / 64;
            self.dbits[..nw].fill(0);
            let mut lo = usize::MAX;
            for k in 0..self.seed_n {
                let o = self.seed[k] as usize;
                let r = self.rec[o].0[R_ORD] as usize;
                self.dbits[r >> 6] |= 1u64 << (r & 63);
                if r < lo {
                    lo = r;
                }
            }
            self.seed_n = 0;
            Self::bump(&mut self.sstamp, &mut self.sdup);
            let mut wi = lo >> 6;
            while wi < nw {
                let w = self.dbits[wi];
                if w == 0 {
                    wi += 1;
                    continue;
                }
                let b = w.trailing_zeros() as usize;
                self.dbits[wi] = w & !(1u64 << b);
                let o = unsafe { *self.oat.get_unchecked((wi << 6) | b) } as usize;
                let ro = unsafe { self.rec.get_unchecked(o) }.0;
                let rp = unsafe { self.rec.get_unchecked(ro[R_JP_S] as usize) }.0;
                let rq = unsafe { self.rec.get_unchecked(ro[R_MP_S] as usize) }.0;
                let h = (rp[R_HEAD] + rp[R_DUR]).max(rq[R_HEAD] + rq[R_DUR]);
                if h != ro[R_HEAD] {
                    self.head[o] = h;
                    unsafe { self.rec.get_unchecked_mut(o) }.0[R_HEAD] = h;
                    let r = ro[R_JN_ORD] as usize;
                    unsafe {
                        *self.dbits.get_unchecked_mut(r >> 6) |= 1u64 << (r & 63);
                    }
                    let r = ro[R_MN_ORD] as usize;
                    unsafe {
                        *self.dbits.get_unchecked_mut(r >> 6) |= 1u64 << (r & 63);
                    }
                }
            }
            let mut ms = 0u32;
            for k in 0..self.job_last.len() {
                let o = self.job_last[k] as usize;
                let ro = self.rec[o].0;
                if ro[R_MN] == RNONE {
                    let f = ro[R_HEAD] + ro[R_DUR];
                    if f > ms {
                        ms = f;
                    }
                }
            }
            self.makespan = ms;
            debug_assert!(self.debug_check_rec(), "rec out of sync after eval_incr");
            Some(ms)
        }

        pub fn evaluate_js(&mut self) -> Option<u32> {
            if self.full {
                return self.evaluate_full();
            }
            if self.cyc {
                self.cyc = false;
                self.makespan = u32::MAX;
                return None;
            }
            self.eval_incr_js()
        }

        pub fn compute_tails_js(&mut self) {
            if self.full_q {
                self.tails_full();
                return;
            }
            self.compute_tails_js_incr();
        }

        fn compute_tails_js_incr(&mut self) {
            if self.qseed_n == 0 {
                return;
            }
            let nw = (self.n_ops + 63) / 64;
            self.dbits[..nw].fill(0);
            let mut hi = 0usize;
            for k in 0..self.qseed_n {
                let o = self.qseed[k] as usize;
                let r = self.rec[o].0[R_ORD] as usize;
                self.dbits[r >> 6] |= 1u64 << (r & 63);
                if r > hi {
                    hi = r;
                }
            }
            self.qseed_n = 0;
            Self::bump(&mut self.qstamp, &mut self.qdup);
            unsafe {
                let dbits = self.dbits.as_mut_ptr();
                let oat = self.oat.as_ptr();
                let rec = self.rec.as_mut_ptr();
                let qend = self.qend.as_mut_ptr();
                let mut wi = (hi >> 6) + 1;
                while wi > 0 {
                    wi -= 1;
                    let mut w = *dbits.add(wi);
                    while w != 0 {
                        let b = 63 - w.leading_zeros() as usize;
                        w &= !(1u64 << b);
                        let o = *oat.add((wi << 6) | b) as usize;
                        let p = &(*rec.add(
                            *oat.add((wi << 6) | (63 - (w | 1).leading_zeros() as usize)) as usize,
                        ))
                        .0;
                        let _ = core::ptr::read_volatile(&(*rec.add(p[R_JN_S] as usize)).0[R_QEND]);
                        let _ = core::ptr::read_volatile(&(*rec.add(p[R_MN_S] as usize)).0[R_QEND]);
                        let ro = (*rec.add(o)).0;
                        let t = (*rec.add(ro[R_JN_S] as usize)).0[R_QEND]
                            .max((*rec.add(ro[R_MN_S] as usize)).0[R_QEND]);
                        let v = t + ro[R_DUR];
                        let c = (v != ro[R_QEND]) as u64;
                        *qend.add(o) = v;
                        (*rec.add(o)).0[R_QEND] = v;
                        let r = ro[R_JP_ORD] as usize;
                        let a = c << (r & 63);
                        let same = ((r >> 6) == wi) as u64;
                        w |= a & same.wrapping_neg();
                        *dbits.add(r >> 6) |= a & same.wrapping_sub(1);
                        let r = ro[R_MP_ORD] as usize;
                        let a = c << (r & 63);
                        let same = ((r >> 6) == wi) as u64;
                        w |= a & same.wrapping_neg();
                        *dbits.add(r >> 6) |= a & same.wrapping_sub(1);
                    }
                    *dbits.add(wi) = 0;
                }
            }
            debug_assert!(
                self.debug_check_rec(),
                "rec out of sync after compute_tails"
            );
        }

        fn eval_incr_js(&mut self) -> Option<u32> {
            let n = self.n_ops;
            if self.seed_n == 0 {
                return Some(self.makespan);
            }
            let nw = (n + 63) / 64;
            self.dbits[..nw].fill(0);
            let mut lo = usize::MAX;
            for k in 0..self.seed_n {
                let o = self.seed[k] as usize;
                let r = self.rec[o].0[R_ORD] as usize;
                self.dbits[r >> 6] |= 1u64 << (r & 63);
                if r < lo {
                    lo = r;
                }
            }
            self.seed_n = 0;
            Self::bump(&mut self.sstamp, &mut self.sdup);
            let mut wi = lo >> 6;
            unsafe {
                let dbits = self.dbits.as_mut_ptr();
                let oat = self.oat.as_ptr();
                let rec = self.rec.as_mut_ptr();
                let head = self.head.as_mut_ptr();
                while wi < nw {
                    let mut w = *dbits.add(wi);
                    while w != 0 {
                        let b = w.trailing_zeros() as usize;
                        w &= w.wrapping_sub(1);
                        let o = *oat.add((wi << 6) | b) as usize;
                        let p =
                            &(*rec
                                .add(*oat.add((wi << 6) | ((w.trailing_zeros() as usize) & 63))
                                    as usize))
                            .0;
                        let _ = core::ptr::read_volatile(&(*rec.add(p[R_JP_S] as usize)).0[R_HEAD]);
                        let _ = core::ptr::read_volatile(&(*rec.add(p[R_MP_S] as usize)).0[R_HEAD]);
                        let ro = (*rec.add(o)).0;
                        let rp = &(*rec.add(ro[R_JP_S] as usize)).0;
                        let rq = &(*rec.add(ro[R_MP_S] as usize)).0;
                        let h = (rp[R_HEAD] + rp[R_DUR]).max(rq[R_HEAD] + rq[R_DUR]);
                        let c = (h != ro[R_HEAD]) as u64;
                        *head.add(o) = h;
                        (*rec.add(o)).0[R_HEAD] = h;
                        let r = ro[R_JN_ORD] as usize;
                        let a = c << (r & 63);
                        let same = ((r >> 6) == wi) as u64;
                        w |= a & same.wrapping_neg();
                        *dbits.add(r >> 6) |= a & same.wrapping_sub(1);
                        let r = ro[R_MN_ORD] as usize;
                        let a = c << (r & 63);
                        let same = ((r >> 6) == wi) as u64;
                        w |= a & same.wrapping_neg();
                        *dbits.add(r >> 6) |= a & same.wrapping_sub(1);
                    }
                    *dbits.add(wi) = 0;
                    wi += 1;
                }
            }
            let mut ms = 0u32;
            for k in 0..self.job_last.len() {
                let o = unsafe { *self.job_last.get_unchecked(k) } as usize;
                let ro = unsafe { self.rec.get_unchecked(o) }.0;
                let keep = ((ro[R_MN] == RNONE) as u32).wrapping_neg();
                ms = ms.max((ro[R_HEAD] + ro[R_DUR]) & keep);
            }
            self.makespan = ms;
            debug_assert!(self.debug_check_rec(), "rec out of sync after eval_incr");
            Some(ms)
        }

        pub fn evaluate_tracked_js(&mut self) -> Option<u32> {
            if self.full {
                self.chg_full = true;
                return self.evaluate_full();
            }
            if self.cyc {
                self.cyc = false;
                self.makespan = u32::MAX;
                return None;
            }
            self.eval_incr_fast()
        }

        pub fn compute_tails_tracked_js(&mut self) {
            self.compute_tails_fast()
        }

        fn compute_tails_fast(&mut self) {
            if self.full_q {
                self.chg_full = true;
                self.tails_full();
                return;
            }
            if self.qseed_n == 0 {
                return;
            }
            let nw = (self.n_ops + 63) / 64;
            self.dbits[..nw].fill(0);
            let mut hi = 0usize;
            for k in 0..self.qseed_n {
                let o = self.qseed[k] as usize;
                let r = self.rec[o].0[R_ORD] as usize;
                self.dbits[r >> 6] |= 1u64 << (r & 63);
                if r > hi {
                    hi = r;
                }
            }
            self.qseed_n = 0;
            Self::bump(&mut self.qstamp, &mut self.qdup);
            unsafe {
                let dbits = self.dbits.as_mut_ptr();
                let oat = self.oat.as_ptr();
                let rec = self.rec.as_mut_ptr();
                let qend = self.qend.as_mut_ptr();
                let chg = self.chg.as_mut_ptr();
                let mut chg_n = self.chg_n;
                let mut wi = (hi >> 6) + 1;
                while wi > 0 {
                    wi -= 1;
                    let mut w = *dbits.add(wi);
                    while w != 0 {
                        let b = 63 - w.leading_zeros() as usize;
                        w &= !(1u64 << b);
                        let o = *oat.add((wi << 6) | b) as usize;
                        let p = &(*rec.add(
                            *oat.add((wi << 6) | (63 - (w | 1).leading_zeros() as usize)) as usize,
                        ))
                        .0;
                        let _ = core::ptr::read_volatile(&(*rec.add(p[R_JN_S] as usize)).0[R_QEND]);
                        let _ = core::ptr::read_volatile(&(*rec.add(p[R_MN_S] as usize)).0[R_QEND]);
                        let ro = (*rec.add(o)).0;
                        let t = (*rec.add(ro[R_JN_S] as usize)).0[R_QEND]
                            .max((*rec.add(ro[R_MN_S] as usize)).0[R_QEND]);
                        let v = t + ro[R_DUR];
                        let c = (v != ro[R_QEND]) as u64;
                        *qend.add(o) = v;
                        (*rec.add(o)).0[R_QEND] = v;
                        *chg.add(chg_n) = o as u32;
                        chg_n += c as usize;
                        let r = ro[R_JP_ORD] as usize;
                        let a = c << (r & 63);
                        let same = ((r >> 6) == wi) as u64;
                        w |= a & same.wrapping_neg();
                        *dbits.add(r >> 6) |= a & same.wrapping_sub(1);
                        let r = ro[R_MP_ORD] as usize;
                        let a = c << (r & 63);
                        let same = ((r >> 6) == wi) as u64;
                        w |= a & same.wrapping_neg();
                        *dbits.add(r >> 6) |= a & same.wrapping_sub(1);
                    }
                    *dbits.add(wi) = 0;
                }
                self.chg_n = chg_n;
            }
            debug_assert!(
                self.debug_check_rec(),
                "rec out of sync after compute_tails"
            );
        }

        fn eval_incr_fast(&mut self) -> Option<u32> {
            let n = self.n_ops;
            if self.seed_n == 0 {
                return Some(self.makespan);
            }
            let nw = (n + 63) / 64;
            self.dbits[..nw].fill(0);
            let mut lo = usize::MAX;
            for k in 0..self.seed_n {
                let o = self.seed[k] as usize;
                let r = self.rec[o].0[R_ORD] as usize;
                self.dbits[r >> 6] |= 1u64 << (r & 63);
                if r < lo {
                    lo = r;
                }
            }
            self.seed_n = 0;
            Self::bump(&mut self.sstamp, &mut self.sdup);
            let mut wi = lo >> 6;
            unsafe {
                let dbits = self.dbits.as_mut_ptr();
                let oat = self.oat.as_ptr();
                let rec = self.rec.as_mut_ptr();
                let head = self.head.as_mut_ptr();
                let chg = self.chg.as_mut_ptr();
                let mut chg_n = self.chg_n;
                while wi < nw {
                    let mut w = *dbits.add(wi);
                    while w != 0 {
                        let b = w.trailing_zeros() as usize;
                        w &= w.wrapping_sub(1);
                        let o = *oat.add((wi << 6) | b) as usize;
                        let p =
                            &(*rec
                                .add(*oat.add((wi << 6) | ((w.trailing_zeros() as usize) & 63))
                                    as usize))
                            .0;
                        let _ = core::ptr::read_volatile(&(*rec.add(p[R_JP_S] as usize)).0[R_HEAD]);
                        let _ = core::ptr::read_volatile(&(*rec.add(p[R_MP_S] as usize)).0[R_HEAD]);
                        let ro = (*rec.add(o)).0;
                        let rp = &(*rec.add(ro[R_JP_S] as usize)).0;
                        let rq = &(*rec.add(ro[R_MP_S] as usize)).0;
                        let h = (rp[R_HEAD] + rp[R_DUR]).max(rq[R_HEAD] + rq[R_DUR]);
                        let c = (h != ro[R_HEAD]) as u64;
                        *head.add(o) = h;
                        (*rec.add(o)).0[R_HEAD] = h;
                        *chg.add(chg_n) = o as u32;
                        chg_n += c as usize;
                        let r = ro[R_JN_ORD] as usize;
                        let a = c << (r & 63);
                        let same = ((r >> 6) == wi) as u64;
                        w |= a & same.wrapping_neg();
                        *dbits.add(r >> 6) |= a & same.wrapping_sub(1);
                        let r = ro[R_MN_ORD] as usize;
                        let a = c << (r & 63);
                        let same = ((r >> 6) == wi) as u64;
                        w |= a & same.wrapping_neg();
                        *dbits.add(r >> 6) |= a & same.wrapping_sub(1);
                    }
                    *dbits.add(wi) = 0;
                    wi += 1;
                }
                self.chg_n = chg_n;
            }
            let mut ms = 0u32;
            for k in 0..self.job_last.len() {
                let o = unsafe { *self.job_last.get_unchecked(k) } as usize;
                let ro = unsafe { self.rec.get_unchecked(o) }.0;
                let keep = ((ro[R_MN] == RNONE) as u32).wrapping_neg();
                ms = ms.max((ro[R_HEAD] + ro[R_DUR]) & keep);
            }
            self.makespan = ms;
            debug_assert!(self.debug_check_rec(), "rec out of sync after eval_incr");
            Some(ms)
        }

        #[inline]
        fn pk_arc(&mut self, x: i32, y: i32) {
            if x == NONE || y == NONE {
                return;
            }
            let (x, y) = (x as usize, y as usize);
            if self.pk_stamp == u32::MAX {
                for m in self.markf.iter_mut() {
                    *m = 0;
                }
                for m in self.markb.iter_mut() {
                    *m = 0;
                }
                self.pk_stamp = 0;
            }
            self.pk_stamp += 1;
            let cycle = pk_insert_arc(
                &mut self.ord,
                &mut self.oat,
                &self.jnext,
                &self.mnx,
                &self.jprev,
                &self.mpv,
                &mut self.markf,
                &mut self.markb,
                self.pk_stamp,
                &mut self.pk_stk,
                &mut self.pk_df,
                &mut self.pk_db,
                &mut self.pk_pool,
                &mut self.rec,
                x,
                y,
            );
            if cycle {
                self.cyc = true;
            }
        }

        fn pk_after_span(&mut self, m: usize, lo: usize, hi: usize) {
            if self.full {
                return;
            }
            let len = self.mseq[m].len();
            let mut prev = if lo > 0 {
                self.mseq[m][lo - 1] as i32
            } else {
                NONE
            };
            let mut i = lo;
            while i <= hi && i < len {
                let cur = self.mseq[m][i] as i32;
                self.pk_arc(prev, cur);
                prev = cur;
                i += 1;
            }
            if hi + 1 < len {
                let nxt = self.mseq[m][hi + 1] as i32;
                self.pk_arc(prev, nxt);
            }
        }

        fn pk_after_relocate(&mut self, m: usize, o: usize, p: usize) {
            if self.full {
                return;
            }
            let ln = self.mseq[m].len();
            let ap = self.mpos[o] as usize;
            let q = if ap > p { p } else { p + 1 };
            if q >= 1 && q < ln {
                let a = self.mseq[m][q - 1] as i32;
                let b = self.mseq[m][q] as i32;
                self.pk_arc(a, b);
            }
            if ap >= 1 {
                let c = self.mseq[m][ap - 1] as i32;
                self.pk_arc(c, o as i32);
            }
            if ap + 1 < ln {
                let d = self.mseq[m][ap + 1] as i32;
                self.pk_arc(o as i32, d);
            }
        }

        fn pk_after_attach(&mut self, m: usize, o: usize) {
            if self.full {
                return;
            }
            let ln = self.mseq[m].len();
            let ap = self.mpos[o] as usize;
            if ap >= 1 {
                let c = self.mseq[m][ap - 1] as i32;
                self.pk_arc(c, o as i32);
            }
            if ap + 1 < ln {
                let d = self.mseq[m][ap + 1] as i32;
                self.pk_arc(o as i32, d);
            }
        }
    }

    fn pk_insert_arc(
        ord: &mut [u32],
        oat: &mut [u32],
        jn: &[i32],
        mn: &[i32],
        jp: &[i32],
        mp: &[i32],
        markf: &mut [u32],
        markb: &mut [u32],
        stamp: u32,
        stk: &mut [u32],
        df: &mut [u32],
        db: &mut [u32],
        pool: &mut [u32],
        rec: &mut [Rec],
        x: usize,
        y: usize,
    ) -> bool {
        let (ox, oy) = unsafe { (*ord.get_unchecked(x), *ord.get_unchecked(y)) };
        if ox < oy {
            return false;
        }
        let lb = oy;
        let ub = ox;

        let mut dfn = 0usize;
        let mut sl = 0usize;
        unsafe {
            *markf.get_unchecked_mut(y) = stamp;
        }
        unsafe {
            *stk.get_unchecked_mut(sl) = y as u32;
        }
        sl += 1;
        while sl > 0 {
            sl -= 1;
            let v = unsafe { *stk.get_unchecked(sl) } as usize;
            unsafe {
                *df.get_unchecked_mut(dfn) = v as u32;
            }
            dfn += 1;
            let a = unsafe { *jn.get_unchecked(v) };
            if a != NONE {
                let w = a as usize;
                if (unsafe { *ord.get_unchecked(w) }) == ub {
                    return true;
                }
                if unsafe { *markf.get_unchecked(w) } != stamp
                    && (unsafe { *ord.get_unchecked(w) }) < ub
                {
                    unsafe {
                        *markf.get_unchecked_mut(w) = stamp;
                    }
                    unsafe {
                        *stk.get_unchecked_mut(sl) = w as u32;
                    }
                    sl += 1;
                }
            }
            let b = unsafe { *mn.get_unchecked(v) };
            if b != NONE {
                let w = b as usize;
                if (unsafe { *ord.get_unchecked(w) }) == ub {
                    return true;
                }
                if unsafe { *markf.get_unchecked(w) } != stamp
                    && (unsafe { *ord.get_unchecked(w) }) < ub
                {
                    unsafe {
                        *markf.get_unchecked_mut(w) = stamp;
                    }
                    unsafe {
                        *stk.get_unchecked_mut(sl) = w as u32;
                    }
                    sl += 1;
                }
            }
        }

        let mut dbn = 0usize;
        let mut sl = 0usize;
        unsafe {
            *markb.get_unchecked_mut(x) = stamp;
        }
        unsafe {
            *stk.get_unchecked_mut(sl) = x as u32;
        }
        sl += 1;
        while sl > 0 {
            sl -= 1;
            let v = unsafe { *stk.get_unchecked(sl) } as usize;
            unsafe {
                *db.get_unchecked_mut(dbn) = v as u32;
            }
            dbn += 1;
            let a = unsafe { *jp.get_unchecked(v) };
            if a != NONE {
                let w = a as usize;
                if unsafe { *markb.get_unchecked(w) } != stamp
                    && (unsafe { *ord.get_unchecked(w) }) > lb
                {
                    unsafe {
                        *markb.get_unchecked_mut(w) = stamp;
                    }
                    unsafe {
                        *stk.get_unchecked_mut(sl) = w as u32;
                    }
                    sl += 1;
                }
            }
            let b = unsafe { *mp.get_unchecked(v) };
            if b != NONE {
                let w = b as usize;
                if unsafe { *markb.get_unchecked(w) } != stamp
                    && (unsafe { *ord.get_unchecked(w) }) > lb
                {
                    unsafe {
                        *markb.get_unchecked_mut(w) = stamp;
                    }
                    unsafe {
                        *stk.get_unchecked_mut(sl) = w as u32;
                    }
                    sl += 1;
                }
            }
        }

        df[..dfn].sort_unstable_by_key(|&o| ord[o as usize]);
        db[..dbn].sort_unstable_by_key(|&o| ord[o as usize]);
        let mut pn = 0usize;
        let mut i = 0usize;
        let mut j = 0usize;
        while i < dbn || j < dfn {
            let take_b = if j >= dfn {
                true
            } else if i >= dbn {
                false
            } else {
                ord[db[i] as usize] < ord[df[j] as usize]
            };
            if take_b {
                pool[pn] = ord[db[i] as usize];
                i += 1;
            } else {
                pool[pn] = ord[df[j] as usize];
                j += 1;
            }
            pn += 1;
        }
        for k in 0..pn {
            let o = if k < dbn { db[k] } else { df[k - dbn] } as usize;
            let r = pool[k];
            unsafe {
                *ord.get_unchecked_mut(o) = r;
            }
            rec[o].0[R_ORD] = r;
            oat[r as usize] = o as u32;
        }
        for k in 0..pn {
            let o = if k < dbn { db[k] } else { df[k - dbn] } as usize;
            let r = pool[k];
            let a = jp[o];
            if a != NONE {
                rec[a as usize].0[R_JN_ORD] = r;
            }
            let a = mp[o];
            if a != NONE {
                rec[a as usize].0[R_MN_ORD] = r;
            }
            let a = jn[o];
            if a != NONE {
                rec[a as usize].0[R_JP_ORD] = r;
            }
            let a = mn[o];
            if a != NONE {
                rec[a as usize].0[R_MP_ORD] = r;
            }
        }
        false
    }
}
}

const FUEL_STOP: u64 = 100_000_000;

extern "C" {
    static __fuel_remaining: u64;
}
#[inline]
fn fuel_raw() -> u64 {
    unsafe { core::ptr::read_volatile(&__fuel_remaining) }
}
#[inline]
fn fuel_left() -> u64 {
    if halted() { 0 } else { fuel_raw() }
}

static HALT: AtomicBool = AtomicBool::new(false);
static ARMED: AtomicBool = AtomicBool::new(false);
static BEST: AtomicU32 = AtomicU32::new(u32::MAX);
static SOTA: AtomicU32 = AtomicU32::new(0);
static GREEDY: AtomicU32 = AtomicU32::new(0);
static TRACK: AtomicU32 = AtomicU32::new(0);
static FUEL0: AtomicU64 = AtomicU64::new(0);
static BIN: AtomicU64 = AtomicU64::new(u64::MAX);
static LINE: AtomicU64 = AtomicU64::new(0);
static GAP: AtomicU64 = AtomicU64::new(0);
static XK: AtomicU32 = AtomicU32::new(0);
static XS: AtomicU32 = AtomicU32::new(0);
static XL: AtomicU64 = AtomicU64::new(0);
static XDONE: AtomicBool = AtomicBool::new(false);
static JX: AtomicU64 = AtomicU64::new(0);
static XSENT: AtomicBool = AtomicBool::new(false);

pub(crate) fn job_salt() -> u64 {
    JX.load(Relaxed)
}

pub(crate) fn set_job_salt(v: u64) {
    JX.store(v, Relaxed);
}

pub(crate) fn ext_rounds() -> u32 {
    aim::EXT_R[XK.load(Relaxed) as usize]
}

pub(crate) fn ext_again(best_mk: u32) -> bool {
    let k = XK.load(Relaxed) as usize;
    let s = XS.load(Relaxed);
    if HALT.load(Relaxed) || s == 0 || best_mk == u32::MAX {
        return false;
    }
    let q = 1.0 - best_mk as f64 / s as f64;
    let t = f64::from_bits(XL.load(Relaxed));
    q < t && q >= t - aim::EXT_W[k]
}

pub(crate) fn extend(best_mk: u32) -> f64 {
    let k = XK.load(Relaxed) as usize;
    let f = aim::EXT_F[k];
    let s = XS.load(Relaxed);
    if f <= 0.0 || s == 0 || best_mk == u32::MAX || XDONE.load(Relaxed) || HALT.load(Relaxed) {
        return 0.0;
    }
    if aim::EXT_SENT_ONLY[k] && !XSENT.load(Relaxed) {
        return 0.0;
    }
    let q = 1.0 - best_mk as f64 / s as f64;
    let t = f64::from_bits(XL.load(Relaxed));
    if q >= t || q < t - aim::EXT_W[k] {
        return 0.0;
    }
    XDONE.store(true, Relaxed);
    ARMED.store(false, Relaxed);
    f
}
static STOP: AtomicU32 = AtomicU32::new(0);

pub(crate) fn stop_at() -> u32 {
    STOP.load(Relaxed)
}

pub(crate) fn halted() -> bool {
    if HALT.load(Relaxed) {
        return true;
    }
    if !ARMED.load(Relaxed) {
        return false;
    }
    if BEST.load(Relaxed) > GREEDY.load(Relaxed) {
        return false;
    }
    let k = TRACK.load(Relaxed) as usize;
    let used = FUEL0.load(Relaxed).saturating_sub(fuel_raw());
    if used < aim::ENV_F0[k] {
        return false;
    }
    let bin = used / aim::ENV_BIN[k];
    if bin == BIN.load(Relaxed) {
        return false;
    }
    BIN.store(bin, Relaxed);
    let q = 1.0 - BEST.load(Relaxed) as f64 / SOTA.load(Relaxed) as f64;
    let lin = aim::ENV_LIN[k];
    let g = if lin.is_empty() {
        let table = aim::ENV_GAIN[k];
        table[(bin as usize).min(table.len() - 1)]
    } else {
        let c = lin[(bin as usize).min(lin.len() - 1)];
        c[0] + c[1] * f64::from_bits(GAP.load(Relaxed)) + c[2] * q + c[3]
    };
    if q + g < f64::from_bits(LINE.load(Relaxed)) {
        HALT.store(true, Relaxed);
        return true;
    }
    false
}

fn common_route(job_ops: &[Vec<Vec<(usize, u32)>>]) -> bool {
    let Some(first) = job_ops.first() else { return true; };
    job_ops.iter().skip(1).all(|route| {
        route.len() == first.len() && route.iter().zip(first).all(|(op, reference)| {
            op.len() == reference.len() && op.iter().zip(reference).all(|(a, b)| a.0 == b.0)
        })
    })
}

struct Pre {
    num_jobs: usize,
    num_machines: usize,
    job_ops: Vec<Vec<Vec<(usize, u32)>>>,
    job_nops: Vec<usize>,
    n_ops: usize,
    job_off: Vec<usize>,
    op_job: Vec<usize>,
    op_idx: Vec<usize>,
    common_route: bool,
    max_flex: usize,
    op_w: Vec<f64>,
    dur_pos: bool,
}

impl Pre {
    fn build(challenge: &Challenge) -> Self {
        let num_jobs = challenge.num_jobs;
        let mut job_ops: Vec<Vec<Vec<(usize, u32)>>> = Vec::with_capacity(num_jobs);
        for (product, &count) in challenge.jobs_per_product.iter().enumerate() {
            let ops = &challenge.product_processing_times[product];
            for _ in 0..count {
                let mut this_job = Vec::with_capacity(ops.len());
                for op in ops.iter() {
                    let mut cands: Vec<(usize, u32)> = op.iter().map(|(&m, &t)| (m, t)).collect();
                    cands.sort_unstable_by_key(|&(m, _)| m);
                    this_job.push(cands);
                }
                job_ops.push(this_job);
            }
        }
        let job_nops: Vec<usize> = job_ops.iter().map(|j| j.len()).collect();
        let mut job_off = Vec::with_capacity(num_jobs);
        let mut op_job = Vec::new();
        let mut op_idx = Vec::new();
        let mut off = 0;
        for (j, &k) in job_nops.iter().enumerate() {
            job_off.push(off);
            for o in 0..k {
                op_job.push(j);
                op_idx.push(o);
            }
            off += k;
        }
        let max_flex = job_ops.iter().flat_map(|j| j.iter()).map(|o| o.len()).max().unwrap_or(1);
        let dur_pos = job_ops.iter().flat_map(|j| j.iter()).flat_map(|o| o.iter()).all(|&(_, t)| t >= 1);
        let mut op_w = Vec::with_capacity(off);
        for ops in job_ops.iter() {
            for op in ops.iter() {
                let s: u32 = op.iter().map(|&(_, t)| t).sum();
                let avg = s as f64 / op.len() as f64;
                let mn = op.iter().map(|&(_, t)| t).min().unwrap_or(0) as f64;
                op_w.push(avg * 0.7 + mn * 0.3);
            }
        }
        let common_route = common_route(&job_ops);
        Pre {
            num_jobs, num_machines: challenge.num_machines, job_ops, job_nops,
            n_ops: off, job_off, op_job, op_idx, common_route, max_flex,
            op_w, dur_pos,
        }
    }
    #[inline]
    fn op_id(&self, job: usize, oi: usize) -> usize { self.job_off[job] + oi }

}

#[inline]
fn earliest_end(time: u32, mach_avail: &[u32], op_times: &[(usize, u32)]) -> u32 {
    let mut e = u32::MAX;
    for &(m, pt) in op_times {
        let end = time.max(mach_avail[m]) + pt;
        if end < e { e = end; }
    }
    e
}

fn dispatch_construct(pre: &Pre, rule: u8, rng: Option<&mut SmallRng>, top_k: usize)
    -> (Vec<usize>, Vec<Vec<usize>>) {
    use rand::seq::SliceRandom;
    let n = pre.num_jobs;
    let nm = pre.num_machines;
    let mut job_next = vec![0usize; n];
    let mut job_ready = vec![0u32; n];
    let mut mach_avail = vec![0u32; nm];
    let mut op_machine = vec![0usize; pre.n_ops];
    let mut machine_seq: Vec<Vec<usize>> = vec![Vec::new(); nm];
    let mut rem_work = vec![0f64; n];
    for j in 0..n {
        for oi in 0..pre.job_nops[j] {
            rem_work[j] += pre.op_w[pre.op_id(j, oi)];
        }
    }
    let mut remaining: usize = pre.job_nops.iter().sum();
    let mut time = 0u32;
    let use_random = top_k > 1 && rng.is_some();
    let mut rng = rng;
    let flat = pre.max_flex == 1 && pre.dur_pos;
    let mut bucket: Vec<Vec<usize>> = if flat { vec![Vec::new(); nm] } else { Vec::new() };

    while remaining > 0 {
        let mut avail: Vec<usize> = (0..nm).filter(|&m| mach_avail[m] <= time).collect();
        if use_random { avail.shuffle(rng.as_mut().unwrap()); }
        if flat {
            for b in bucket.iter_mut() { b.clear(); }
            for j in 0..n {
                let oi = job_next[j];
                if oi < pre.job_nops[j] && job_ready[j] <= time {
                    let m = pre.job_ops[j][oi][0].0;
                    if m < nm { bucket[m].push(j); }
                }
            }
        }
        for &machine in &avail {
            let mut cands: Vec<(f64, usize, u32)> = Vec::new();
            if flat {
                for &j in bucket[machine].iter() {
                    let oi = job_next[j];
                    let pt = pre.job_ops[j][oi][0].1;
                    let rem_ops = pre.job_nops[j] - oi;
                    let pr = match rule {
                        0 => rem_work[j],
                        1 => rem_ops as f64,
                        2 => -1.0,
                        3 => -(pt as f64),
                        _ => pt as f64,
                    };
                    cands.push((pr, j, pt));
                }
            }
            for j in 0..(if flat { 0 } else { n }) {
                let oi = job_next[j];
                if oi >= pre.job_nops[j] { continue; }
                if job_ready[j] > time { continue; }
                let op = &pre.job_ops[j][oi];
                let Some(&(_, pt)) = op.iter().find(|&&(m, _)| m == machine) else { continue };
                let machine_end = time.max(mach_avail[machine]) + pt;
                if machine_end != earliest_end(time, &mach_avail, op) { continue; }
                let flex = op.len();
                let rem_ops = pre.job_nops[j] - oi;
                let pr = match rule {
                    0 => rem_work[j],
                    1 => rem_ops as f64,
                    2 => -(flex as f64),
                    3 => -(pt as f64),
                    _ => pt as f64,
                };
                cands.push((pr, j, pt));
            }
            if cands.is_empty() { continue; }
            let spt = pre.max_flex == 1;
            let (_, j, pt) = if use_random {
                if spt {
                    cands.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap()
                        .then(a.2.cmp(&b.2)).then(a.1.cmp(&b.1)));
                } else {
                    cands.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
                }
                let k = top_k.min(cands.len());
                cands[rng.as_mut().unwrap().gen_range(0..k)]
            } else if spt {
                *cands.iter().max_by(|a, b| a.0.partial_cmp(&b.0).unwrap()
                    .then(b.2.cmp(&a.2)).then(b.1.cmp(&a.1))).unwrap()
            } else {
                *cands.iter().max_by(|a, b| a.0.partial_cmp(&b.0).unwrap()
                    .then(b.1.cmp(&a.1))).unwrap()
            };
            let oi = job_next[j];
            let start = time.max(mach_avail[machine]);
            let end = start + pt;
            let oid = pre.op_id(j, oi);
            op_machine[oid] = machine;
            machine_seq[machine].push(oid);
            job_next[j] += 1;
            job_ready[j] = end;
            mach_avail[machine] = end;
            rem_work[j] -= pre.op_w[oid];
            if rem_work[j] < 0.0 { rem_work[j] = 0.0; }
            remaining -= 1;
        }
        if remaining == 0 { break; }
        let mut next: Option<u32> = None;
        for &t in mach_avail.iter() { if t > time { next = Some(next.map_or(t, |b| b.min(t))); } }
        for j in 0..n {
            if job_next[j] < pre.job_nops[j] && job_ready[j] > time {
                let t = job_ready[j]; next = Some(next.map_or(t, |b| b.min(t)));
            }
        }
        match next { Some(t) => time = t, None => break }
    }
    (op_machine, machine_seq)
}

struct Graph<'a> {
    pre: &'a Pre,
    op_machine: Vec<usize>,
    op_dur: Vec<u32>,
    machine_seq: Vec<Vec<usize>>,
    heads: Vec<u32>,
    topo: Vec<usize>,
    mp: Vec<usize>,
    ms: Vec<usize>,
    indeg0: Vec<u8>,
    js: Vec<u32>,
    nd: Vec<[u32; 8]>,
}

impl<'a> Graph<'a> {
    fn new(pre: &'a Pre, op_machine: Vec<usize>, machine_seq: Vec<Vec<usize>>) -> Self {
        let n = pre.n_ops;
        let mut op_dur = vec![0u32; n];
        for oid in 0..n {
            let j = pre.op_job[oid];
            let o = pre.op_idx[oid];
            let m = op_machine[oid];
            op_dur[oid] = pre.job_ops[j][o].iter().find(|&&(mm, _)| mm == m).map(|&(_, t)| t).unwrap_or(0);
        }
        let mut g = Graph {
            pre, op_machine, op_dur, machine_seq,
            heads: vec![0; n],
            topo: vec![0; n],
            mp: vec![usize::MAX; n], ms: vec![usize::MAX; n],
            indeg0: vec![0; n],
            js: (0..n).map(|oid| {
                let j = pre.op_job[oid];
                if pre.op_idx[oid] + 1 < pre.job_nops[j] { (oid + 1) as u32 } else { u32::MAX }
            }).collect(),
            nd: vec![[0u32; 8]; n],
        };
        g.sync_arcs();
        g
    }

    fn reset(&mut self, op_machine: &[usize], machine_seq: &[Vec<usize>]) {
        self.op_machine.copy_from_slice(op_machine);
        for oid in 0..self.op_machine.len() {
            let j = self.pre.op_job[oid];
            let o = self.pre.op_idx[oid];
            let m = self.op_machine[oid];
            let d = self.pre.job_ops[j][o].iter().find(|&&(mm, _)| mm == m)
                .map(|&(_, t)| t).unwrap_or(0);
            self.op_dur[oid] = d;
        }
        for (dst, src) in self.machine_seq.iter_mut().zip(machine_seq.iter()) {
            dst.clear();
            dst.extend_from_slice(src);
        }
        self.sync_arcs();
    }

    fn sync_arcs(&mut self) {
        let n = self.pre.n_ops;
        self.mp.fill(usize::MAX);
        self.ms.fill(usize::MAX);
        let nm = self.machine_seq.len();
        for m in 0..nm {
            let len = self.machine_seq[m].len();
            for i in 0..len {
                let a = self.machine_seq[m][i];
                if i + 1 < len {
                    let b = self.machine_seq[m][i + 1];
                    self.ms[a] = b;
                    self.mp[b] = a;
                }
            }
        }
        for oid in 0..n {
            let mut d = 0u8;
            if self.pre.op_idx[oid] > 0 { d += 1; }
            if self.mp[oid] != usize::MAX { d += 1; }
            self.indeg0[oid] = d;
        }
    }

    fn eval(&mut self) -> Option<u32> {
        let n = self.pre.n_ops;
        const NONE: u32 = u32::MAX;
        {
            let nd = &mut self.nd;
            for o in 0..n {
                let ms = self.ms[o];
                nd[o] = [0, self.op_dur[o], self.js[o], if ms == usize::MAX { NONE } else { ms as u32 }, self.indeg0[o] as u32, 0, 0, 0];
            }
        }
        let mut tl = 0usize;
        for &oid in self.pre.job_off.iter() {
            if self.nd[oid][4] == 0 { self.topo[tl] = oid; tl += 1; }
        }
        let mut qi = 0;
        let mut makespan = 0u32;
        while qi < tl {
            let u = self.topo[qi]; qi += 1;
            let ru = self.nd[u];
            let end_u = ru[0] + ru[1];
            if end_u > makespan { makespan = end_u; }
            let js = ru[2];
            if js != NONE {
                let js = js as usize;
                let r = &mut self.nd[js];
                if end_u > r[0] { r[0] = end_u; }
                r[4] -= 1;
                if r[4] == 0 { self.topo[tl] = js; tl += 1; }
            }
            let mu = ru[3];
            if mu != NONE {
                let mu = mu as usize;
                let r = &mut self.nd[mu];
                if end_u > r[0] { r[0] = end_u; }
                r[4] -= 1;
                if r[4] == 0 { self.topo[tl] = mu; tl += 1; }
            }
        }
        if tl != n { return None; }
        for o in 0..n {
            let r = self.nd[o];
            self.heads[o] = r[0];
        }
        Some(makespan)
    }

    fn to_solution(&self) -> Solution {
        let mut job_schedule: Vec<Vec<(usize, u32)>> =
            self.pre.job_nops.iter().map(|&k| Vec::with_capacity(k)).collect();
        for oid in 0..self.pre.n_ops {
            let j = self.pre.op_job[oid];
            job_schedule[j].push((self.op_machine[oid], self.heads[oid]));
        }
        Solution { job_schedule }
    }
}

struct Der {
    op_min: Vec<u32>,
    suf_min: Vec<Vec<u32>>,
    machine_load0: Vec<f64>,
    machine_scarcity: Vec<f64>,
    machine_best_pop: Vec<f64>,
    avg_machine_load: f64,
    avg_machine_scarcity: f64,
    avg_op_min: f64,
    horizon: f64,
    time_scale: f64,
    flex_avg: f64,
    flex_factor: f64,
    high_flex: f64,
    jobshopness: f64,
    chaotic_like: bool,
    use_rich: bool,
}

impl Der {
    fn build(pre: &Pre) -> Der {
        let nm = pre.num_machines;
        let mut op_min = vec![0u32; pre.n_ops];
        let mut machine_load0 = vec![0.0f64; nm];
        let mut machine_scarcity = vec![0.0f64; nm];
        let mut machine_best_cnt = vec![0.0f64; nm];
        let mut total_min_work = 0.0f64;
        let mut total_flex = 0.0f64;
        for j in 0..pre.num_jobs {
            for oi in 0..pre.job_nops[j] {
                let oid = pre.op_id(j, oi);
                let elig = &pre.job_ops[j][oi];
                let flex = elig.len();
                let mut mn = u32::MAX;
                let mut best_m = elig[0].0;
                for &(m, pt) in elig { if pt < mn { mn = pt; best_m = m; } }
                op_min[oid] = mn;
                total_min_work += mn as f64;
                total_flex += flex as f64;
                machine_best_cnt[best_m] += 1.0;
                let ff = flex as f64;
                let delta = mn as f64 / ff;
                let delta_s = mn as f64 / (ff * ff);
                for &(m, _) in elig { machine_load0[m] += delta; machine_scarcity[m] += delta_s; }
            }
        }
        let mut suf_min = Vec::with_capacity(pre.num_jobs);
        for j in 0..pre.num_jobs {
            let n = pre.job_nops[j];
            let mut s = vec![0u32; n + 1];
            for oi in (0..n).rev() { s[oi] = s[oi + 1].saturating_add(op_min[pre.op_id(j, oi)]); }
            suf_min.push(s);
        }
        let n_ops = (pre.n_ops as f64).max(1.0);
        let avg_machine_load = (total_min_work / (nm as f64).max(1.0)).max(1.0);
        let horizon = avg_machine_load;
        let avg_op_min = (total_min_work / n_ops).max(1.0);
        let flex_avg = (total_flex / n_ops).max(1.0);
        let flex_factor = (3.0 / flex_avg).clamp(0.6, 2.2);
        let high_flex = ((flex_avg - 3.0) / 7.0).clamp(0.0, 1.0);
        let avg_machine_scarcity =
            (machine_scarcity.iter().sum::<f64>() / (nm as f64).max(1.0)).max(1e-9);
        let tot: f64 = machine_best_cnt.iter().sum();
        let mean = (tot / (nm as f64).max(1.0)).max(1e-9);
        let machine_best_pop = machine_best_cnt.iter()
            .map(|&c| { let r = (c / mean).clamp(0.0, 10.0); (r / (1.0 + r)).clamp(0.0, 1.0) })
            .collect();
        let chaotic_like = high_flex > 0.85;
        let use_rich = chaotic_like || (flex_avg >= 2.5 && flex_avg <= 6.0);
        let jobshopness = if chaotic_like { 0.85 } else { 0.55 };
        let time_scale = (horizon * (2.65 + 0.10 * jobshopness + 0.10 * high_flex)).max(1.0);
        Der {
            op_min, suf_min, machine_load0, machine_scarcity, machine_best_pop,
            avg_machine_load, avg_machine_scarcity, avg_op_min, horizon, time_scale,
            flex_avg, flex_factor, high_flex, jobshopness, chaotic_like, use_rich,
        }
    }
}

fn greedy_floor(pre: &Pre, guarded: &dyn Fn(&Solution) -> Result<()>) -> Result<()> {
    let (om0, ms0) = dispatch_construct(pre, 0, None, 0);
    let mut g = Graph::new(pre, om0, ms0);
    for rule in 0..5u8 {
        let (om, ms) = dispatch_construct(pre, rule, None, 0);
        g.reset(&om, &ms);
        if g.eval().is_some() {
            guarded(&g.to_solution())?;
        }
    }
    Ok(())
}

pub fn help() {
    println!("Send {{\"aim_target\": T}} on every track, T = the track's qualifying quality (101437 on chain = 0.101437).");
    println!("Update T when the line moves by more than the stop margin: flow_shop and fjsp_medium 0.010, hybrid_flow_shop 0.006, job_shop and fjsp_high 0.004.");
    println!("Missing = default: flow_shop 0.0440, job_shop 0.1011, hybrid_flow_shop 0.1020, fjsp_medium 0.1585, fjsp_high 0.0803.");
}

fn run_bounded(
    work_cap: u64,
    guarded: &dyn Fn(&Solution) -> Result<()>,
    engine: impl FnOnce(&dyn Fn(&Solution) -> Result<()>) -> Result<()>,
) {
    let fuel_start = fuel_left();
    let floor_fuel = fuel_start.saturating_sub(work_cap.min(fuel_start.saturating_sub(FUEL_STOP)));
    let bound = |s: &Solution| -> Result<()> {
        guarded(s)?;
        if fuel_left() <= floor_fuel {
            return Err(anyhow::anyhow!("stop"));
        }
        Ok(())
    };
    let _ = engine(&bound);
}

fn routes_to_hybrid(pre: &Pre, der: Option<&Der>) -> bool {
    match der {
        Some(d) => !d.chaotic_like && pre.max_flex > 1 && pre.common_route,
        None => false,
    }
}

pub fn solve_challenge(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    hyperparameters: &Option<Map<String, Value>>,
) -> Result<()> {
    let _ = solve_aimed(challenge, save_solution, hyperparameters);
    Ok(())
}

fn solve_aimed(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    hyperparameters: &Option<Map<String, Value>>,
) -> Result<()> {
    let pre = Pre::build(challenge);
    let kind = aim::kind(&pre);
    let mut goal = aim::Aim::read(kind, hyperparameters);
    let plan = aim::plan(&pre, &challenge.seed, &mut goal);
    let stop_at = match plan {
        aim::Plan::StopAt(m) => m,
        _ => 0,
    };
    HALT.store(false, Relaxed);
    ARMED.store(false, Relaxed);
    BEST.store(u32::MAX, Relaxed);
    BIN.store(u64::MAX, Relaxed);
    STOP.store(stop_at, Relaxed);
    XK.store(goal.idx as u32, Relaxed);
    XS.store(goal.sota, Relaxed);
    XL.store(goal.target.to_bits(), Relaxed);
    XDONE.store(false, Relaxed);
    XSENT.store(goal.sent, Relaxed);
    if let aim::Plan::StopAt(_) = plan {
        if !aim::ENV_GAIN[goal.idx].is_empty() {
            SOTA.store(goal.sota, Relaxed);
            GREEDY.store(goal.greedy, Relaxed);
            TRACK.store(goal.idx as u32, Relaxed);
            LINE.store((goal.target - goal.env_margin).to_bits(), Relaxed);
            GAP.store(goal.gap.to_bits(), Relaxed);
            FUEL0.store(fuel_raw(), Relaxed);
            ARMED.store(true, Relaxed);
        }
    }

    let best_mk = std::cell::Cell::new(u32::MAX);
    let incumbent = std::cell::RefCell::new(Solution::new());
    let stopped = std::cell::Cell::new(false);
    let guarded = |s: &Solution| -> Result<()> {
        if stopped.get() {
            return Err(anyhow::anyhow!("stop"));
        }
        if let Ok(mk) = challenge.evaluate_makespan(s) {
            if mk <= best_mk.get() {
                best_mk.set(mk);
                BEST.store(mk, Relaxed);
                save_solution(s)?;
                incumbent.borrow_mut().job_schedule.clone_from(&s.job_schedule);
                if mk <= stop_at || halted() {
                    stopped.set(true);
                    return Err(anyhow::anyhow!("stop"));
                }
            }
        }
        Ok(())
    };
    let r = if let aim::Plan::GiveUp = plan {
        gate_floor::gate_floor(&pre, &challenge.seed, &guarded)
    } else {
        solve_tracks(challenge, &pre, &guarded)
    };
    ARMED.store(false, Relaxed);
    STOP.store(0, Relaxed);
    HALT.store(false, Relaxed);
    let span = best_mk.get();
    if kind == aim::Kind::Job && span > goal.lower_bound && span < u32::MAX && fuel_raw() > FUEL_STOP {
        job_shop_engine::improve_reverse(challenge, &incumbent.into_inner(), span, stop_at, goal.sota, save_solution)?;
    }
    r
}

fn solve_tracks(
    challenge: &Challenge,
    pre: &Pre,
    guarded: &dyn Fn(&Solution) -> Result<()>,
) -> Result<()> {
    let der = if pre.max_flex > 1 { Some(Der::build(&pre)) } else { None };
    if !routes_to_hybrid(&pre, der.as_ref()) {
        let lean = pre.max_flex == 1 && !pre.common_route && fuel_left() < 20_000_000_000u64;
        let flow = pre.max_flex == 1 && pre.common_route;
        if !lean && !flow {
            gate_floor::gate_floor(&pre, &challenge.seed, &guarded)?;
        }
    }

    if pre.max_flex == 1 && pre.common_route {
        const FLOW_CAP: u64 = 10_000_000_000u64;
        run_bounded(FLOW_CAP, &guarded, |bound| flow_shop_engine::solve_challenge(challenge, bound));
        gate_floor::gate_floor(&pre, &challenge.seed, &guarded)?;
        return greedy_floor(&pre, &guarded);
    }

    if pre.max_flex == 1 && !pre.common_route {
        let reached = std::cell::Cell::new(false);
        run_bounded(u64::MAX, &guarded, |bound| {
            reached.set(job_shop_engine::solver::solve_challenge(challenge, bound)?);
            Ok(())
        });
        if reached.get() { return Ok(()); }
        return greedy_floor(&pre, &guarded);
    }

    let der = der.expect("der");

    if routes_to_hybrid(&pre, Some(&der)) {
        run_bounded(u64::MAX, &guarded, |bound| hybrid_engine::solve_challenge(challenge, bound));
        return Ok(());
    }

    if der.chaotic_like {
        return fjsp_high::high::solve(
            challenge,
            &guarded,
            &der,
            pre.common_route,
            fjsp_high::high::FS_HI,
            fjsp_high::high::FH_CLAMP != 0,
            fjsp_high::high::FH_RESERVE,
        );
    }
    fjsp_pool::solve(challenge, &guarded, &der, pre.common_route)
}
