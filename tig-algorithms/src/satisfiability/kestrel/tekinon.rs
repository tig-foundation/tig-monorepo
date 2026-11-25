use anyhow::Result;
use rand::{Rng, RngCore, SeedableRng};
use serde_json::{Map, Value};
use tig_challenges::satisfiability::*;

// Copyright 2018 Developers of the Rand project (MIT OR Apache-2.0).
// Xoshiro256++ transition and byte filling follow rand 0.8.5 / rand_core
// 0.6.4 (Rand project, MIT OR Apache-2.0). Keep SeedableRng's DEFAULT PCG32
// seed_from_u64: SmallRng does not forward the inner SplitMix64 override.
#[derive(Clone,Debug)]
pub struct PortableRng64 { s:[u64;4] }
// Retain the established native64 hot path; standardize other targets on its
// exact stream. Tests compare PortableRng64 itself, never the alias to itself.
#[cfg(target_pointer_width="64")]
pub type Rng64=rand::rngs::SmallRng;
#[cfg(not(target_pointer_width="64"))]
pub type Rng64=PortableRng64;
impl SeedableRng for PortableRng64 {
    type Seed=[u8;32];
    fn from_seed(seed:Self::Seed)->Self {
        let mut s=[u64::from_le_bytes(seed[0..8].try_into().unwrap()),u64::from_le_bytes(seed[8..16].try_into().unwrap()),u64::from_le_bytes(seed[16..24].try_into().unwrap()),u64::from_le_bytes(seed[24..32].try_into().unwrap())];
        if s==[0;4] {
            let mut state=0u64;
            for v in &mut s {
                state=state.wrapping_add(0x9e3779b97f4a7c15);let mut z=state;
                z=(z^(z>>30)).wrapping_mul(0xbf58476d1ce4e5b9);
                z=(z^(z>>27)).wrapping_mul(0x94d049bb133111eb);*v=z^(z>>31);
            }
        }
        Self{s}
    }
}
impl RngCore for PortableRng64 {
    #[inline(always)]fn next_u32(&mut self)->u32{(self.next_u64()>>32)as u32}
    #[inline(always)]fn next_u64(&mut self)->u64{
        let out=self.s[0].wrapping_add(self.s[3]).rotate_left(23).wrapping_add(self.s[0]);
        let t=self.s[1]<<17;self.s[2]^=self.s[0];self.s[3]^=self.s[1];
        self.s[1]^=self.s[2];self.s[0]^=self.s[3];self.s[2]^=t;self.s[3]=self.s[3].rotate_left(45);out
    }
    fn fill_bytes(&mut self,dest:&mut[u8]){
        let mut left=dest;
        while left.len()>=8{let(a,b)=left.split_at_mut(8);a.copy_from_slice(&self.next_u64().to_le_bytes());left=b;}
        let n=left.len();if n>4{left.copy_from_slice(&self.next_u64().to_le_bytes()[..n]);}
        else if n>0{left.copy_from_slice(&self.next_u32().to_le_bytes()[..n]);}
    }
    fn try_fill_bytes(&mut self,dest:&mut[u8])->Result<(),rand::Error>{self.fill_bytes(dest);Ok(())}
}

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
    pub giveup: Vec<(u64, usize, u64, usize)>,
    pub stall: usize,
}

impl P {
    pub fn for_instance(nv: usize, m: usize) -> P {
        let base = P { sp: true, g0: 0.06, rate: 0.001, gmax: 0.5, lam: 0.1, damp: 0.0, maxit: 1000, check: 10,
                       stop_u: 550, refresh: 10, cb: 3.0, max_flips: 30_000_000, attempts: 4, giveup: Vec::new(), stall: 150 };
        let ratio = m as f64 / nv.max(1) as f64;
        if nv >= 50_000 && ratio < 4.175 {
            P { g0: 0.12, rate: 0.002, lam: 0.3, stop_u: 250, refresh: 1000, ..base }
        } else if nv >= 50_000 {
            P { g0: 0.07, rate: 0.0008, stop_u: 250, stall: 40, refresh: 1000, ..base }
        } else {
            let (giveup, max_flips) = if nv <= 6000 {
                (vec![(1 << 25, 9, 0, 0), (1 << 26, 4, 0, 0), (1 << 29, 1, 0, 0)], 4_000_000_000)
            } else if nv <= 8500 {
                (vec![(1 << 21, usize::MAX, 0, 0), (1 << 23, 27, 1 << 21, 47), (1 << 25, 8, 0, 0), (1 << 26, 6, 0, 0),
                      (1 << 28, 2, 0, 0)], 3_000_000_000)
            } else {
                (vec![(1 << 22, 75, 0, 0), (1 << 23, 51, 0, 0), (1 << 26, 14, 0, 0), (1 << 28, 6, 0, 0), (1 << 29, 2, 0, 0),
                      (1 << 30, 1, 0, 0)], 4_000_000_000)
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

fn fmax(a: f32, b: f32) -> f32 { if a > b { a } else { b } }

#[inline(always)]
fn range(r: u32, n: usize) -> usize { ((r as u64 * n as u64) >> 32) as usize }

const SENT: u32 = 0x40 << 24;

pub trait Count: Copy {
    fn of(v: u32) -> Self;
    fn get(self) -> usize;
    fn weight(self, wt: &[u32;256]) -> u32;
    fn inc(&mut self, v: u32);
    fn dec(&mut self, v: u32);
}

impl Count for u32 {
    #[inline(always)]
    fn weight(self, wt: &[u32;256]) -> u32 { unsafe{*wt.get_unchecked((self as usize).min(63))} }
    #[inline(always)]
    fn of(v: u32) -> u32 { v }
    #[inline(always)]
    fn get(self) -> usize { self as usize }
    #[inline(always)]
    fn inc(&mut self, v: u32) { *self += v; }
    #[inline(always)]
    fn dec(&mut self, v: u32) { *self -= v; }
}

impl Count for u8 {
    #[inline(always)]
    fn weight(self, wt: &[u32;256]) -> u32 { unsafe{*wt.get_unchecked(self as usize)} }
    #[inline(always)]
    fn of(v: u32) -> u8 { v as u8 }
    #[inline(always)]
    fn get(self) -> usize { self as usize }
    #[inline(always)]
    fn inc(&mut self, v: u32) { *self += v as u8; }
    #[inline(always)]
    fn dec(&mut self, v: u32) { *self -= v as u8; }
}

macro_rules! c21_vop {($name:ident,$intr:ident,$expr:expr)=>{
 #[inline(always)]fn $name(a:[f32;4],b:[f32;4])->[f32;4]{
  #[cfg(target_arch="x86_64")]unsafe{use core::arch::x86_64::*;let mut out=[0.;4];_mm_storeu_ps(out.as_mut_ptr(),$intr(_mm_loadu_ps(a.as_ptr()),_mm_loadu_ps(b.as_ptr())));out}
  #[cfg(not(target_arch="x86_64"))]{[($expr)(a[0],b[0]),($expr)(a[1],b[1]),($expr)(a[2],b[2]),($expr)(a[3],b[3])]}
 }
}}
c21_vop!(c21_add,_mm_add_ps,|a,b|a+b);
c21_vop!(c21_sub,_mm_sub_ps,|a,b|a-b);
c21_vop!(c21_mul,_mm_mul_ps,|a,b|a*b);
c21_vop!(c21_div,_mm_div_ps,|a,b|a/b);
c21_vop!(c21_max,_mm_max_ps,|a,b|fmax(a,b));


fn c25_make_ls(inst:&Inst,uninit_ls:bool)->Vec<u32>{let nvx=inst.nvx;let nc=inst.nc;let nc4=(nc+3)&!3;
    let mut ls = if uninit_ls { Vec::with_capacity(3*nc4) } else {vec![(nvx as u32)<<1;3*nc4]};
    unsafe {
        let lsm = ls.as_mut_ptr();
        let ilp = inst.lits.as_ptr();
        let mut c = 0;
        while c + 4 <= nc {
            for k in 0..4 { for q in 0..3 { *lsm.add(q * nc4 + c + k) = *ilp.add(3 * (c + k) + q); } }
            c += 4;
        }
        while c < nc {
            for q in 0..3 { *lsm.add(q * nc4 + c) = *ilp.add(3 * c + q); }
            c += 1;
        }
    }
    if uninit_ls {unsafe{let dst=ls.as_mut_ptr(); for q in 0..3{for c in nc..nc4{dst.add(q*nc4+c).write((nvx as u32)<<1);}}ls.set_len(3*nc4);}}
    ls
}

fn c25_rand_om(ne:usize,rng:&mut Rng64)->Vec<f32>{assert_eq!(ne%4,0);let mut om=Vec::<f32>::with_capacity(ne);unsafe{let p=om.as_mut_ptr();for i in (0..ne).step_by(4){for h in 0..2{let r=rng.gen::<u64>();p.add(i+2*h).write(1.0-((r>>40)as f32)*(1.0/16777216.0)*0.999);p.add(i+2*h+1).write(1.0-(((r>>8)&0xffffff)as f32)*(1.0/16777216.0)*0.999);}}om.set_len(ne);}om}
fn c25_build_clauses(ch: &Challenge) -> Inst {
    let nv = ch.num_variables;
    let m = ch.clauses.len();
    let mut lits:Vec<u32> = Vec::with_capacity(3 * m + 3);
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
    unsafe { lits.set_len(3 * nc); }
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
    Inst {nv,nvx,nc,lits,deg:Vec::new(),off:Vec::new(),occ:Vec::new()}
}
fn c25_finish_occ(inst:&mut Inst){if !inst.off.is_empty(){return;} let nvx=inst.nvx;let nc=inst.nc;let lits=&inst.lits;
    let ne = 3 * nc;
    let mut deg = vec![0u32; 2 * nvx];
    let mut off = vec![0u32; 2 * nvx + 1];
    unsafe {
        let lp = lits.as_ptr();
        let dp = deg.as_mut_ptr();
        for e in 0..ne { *dp.add(*lp.add(e) as usize) += 1; }
        for l in 0..2 * nvx { off[l + 1] = off[l] + ((*dp.add(l) + 3) & !3); }
    }
    let total=off[2*nvx]as usize; let mut occ:Vec<u32> = Vec::with_capacity(total);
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
        for l in 0..2*nvx {for k in pos[l]as usize..off[l+1]as usize{oc.add(k).write(nc as u32);}}
        occ.set_len(total);
    }
    inst.deg=deg;inst.off=off;inst.occ=occ;
}
struct C25SpWork{om:Vec<f32>,pr:Vec<f32>,hp:Vec<f32>,hm:Vec<f32>,x:Vec<u8>}
impl C25SpWork{fn new(inst:&Inst)->Self{let n=inst.nvx;Self{om:Vec::new(),pr:vec![1.0;2*n+2],hp:vec![0.0;n+1],hm:vec![0.0;n+1],x:vec![0;n]}}}

fn c27_unsat_ls(ls:&[u32],nc:usize,nc4:usize,x:&[u8])->usize{
 #[inline(always)]unsafe fn one(lp:*const u32,xp:*const u8,nc4:usize,c:usize)->usize{let a=*lp.add(c);let b=*lp.add(nc4+c);let d=*lp.add(2*nc4+c);((*xp.add((a>>1)as usize)^((a&1)as u8))&(*xp.add((b>>1)as usize)^((b&1)as u8))&(*xp.add((d>>1)as usize)^((d&1)as u8)))as usize}
 #[inline(always)]unsafe fn four(lp:*const u32,xp:*const u8,nc4:usize,c:usize)->usize{one(lp,xp,nc4,c)+one(lp,xp,nc4,c+1)+one(lp,xp,nc4,c+2)+one(lp,xp,nc4,c+3)}
 let(mut u,mut c)=(0,0);unsafe{let(lp,xp)=(ls.as_ptr(),x.as_ptr());while c+16<=nc{u+=four(lp,xp,nc4,c)+four(lp,xp,nc4,c+4)+four(lp,xp,nc4,c+8)+four(lp,xp,nc4,c+12);c+=16;}while c<nc{u+=one(lp,xp,nc4,c);c+=1;}}u
}
#[derive(Debug,Clone,Copy,PartialEq,Eq)]pub enum C27Status{Malformed,NeedsFallback,Unsolved,Solved}
fn c27_input_status(ch:&Challenge)->Option<C27Status>{let mut long=false;for c in &ch.clauses{if c.is_empty()||c.iter().any(|l|{let v=l.unsigned_abs()as usize;v==0||v>ch.num_variables}){return Some(C27Status::Malformed);}long|=c.len()>3;}if long{Some(C27Status::NeedsFallback)}else{None}}
fn c27_build<const ARM:usize>(ch:&Challenge)->Result<Inst,C27Status>{
 if let Some(s)=c27_input_status(ch){return Err(s);}let mut inst=if ch.clauses.iter().all(|c|c.len()==3){c25_build_clauses(ch)}else{let mut padded=ch.clone();for c in &mut padded.clauses{while c.len()<3{c.push(*c.last().unwrap());}}c25_build_clauses(&padded)};if ARM==1{return Ok(inst);}
 for c in inst.lits.chunks_exact_mut(3){c.sort_unstable();}
 let count=if ARM==2{(inst.nvx>>9)+2}else{((inst.nvx>>7)+2)*64};let mut hist=vec![0usize;count];
 let key=|a:u32,b:u32|if ARM==2{(a>>10)as usize}else{((a>>8)as usize)*64+(((b>>12)as usize)&63)};
 for c in inst.lits.chunks_exact(3){hist[key(c[0],c[1])]+=1;}
 let mut pos=vec![0usize;count];let mut sum=0;for i in 0..count{pos[i]=sum;sum+=hist[i];}let mut sorted=vec![0u32;inst.lits.len()];
 for c in inst.lits.chunks_exact(3){let k=key(c[0],c[1]);let j=pos[k];sorted[3*j..3*j+3].copy_from_slice(c);pos[k]+=1;}inst.lits=sorted;Ok(inst)
}
pub fn sls<B: Count>(inst: &Inst, p: &P, x: &mut [u8], rng: &mut Rng64, st: &mut Stats) -> bool {
    let (nvx, nc) = (inst.nvx, inst.nc);
    let mask = nvx.next_power_of_two() - 1;
    let poff = &inst.off[..];
    let mut cs = vec![0u32; nc + 1];
    cs[nc] = SENT;
    let mut brk = vec![B::of(0); mask + 1];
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
            gm(&mut brk, (s & 0xffffff) as usize).inc((s >> 24 == 1) as u32);
            *gm(&mut ul, len) = c as u32;
            *gm(&mut pos, c) = len as u32;
            len += (s == 0) as usize;
        }
        for dv in inst.nv..nvx { *gm(&mut brk, dv) = B::of(63); }
        let csp = cs.as_mut_ptr();
        let bp = brk.as_mut_ptr();
        let ulp = ul.as_mut_ptr();
        let psp = pos.as_mut_ptr();
        let op = inst.occ.as_ptr();
        let ncu = nc as u32;
        let mut rl = rng.clone();
        let mut minlen = usize::MAX;
        let mut best = [usize::MAX; 64];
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
                let w0 = g(&wt, (*bp.add((l0 >> 1) as usize)).get().min(63));
                let w1 = g(&wt, (*bp.add((l1 >> 1) as usize)).get().min(63));
                let w2 = g(&wt, (*bp.add((l2 >> 1) as usize)).get().min(63));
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
                        (*bp.add((s & 0xffffff) as usize)).dec((n == 1) as u32);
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
                        (*bp.add((s & 0xffffff) as usize)).inc((s >> 24 == 1) as u32);
                        let add = (s == 0) as u32;
                        *ulp.add(len) = cc;
                        *psp.add((ncu ^ ((cc ^ ncu) & add.wrapping_neg())) as usize) = len as u32;
                        len += add as usize;
                    }
                    k += 4;
                }
                *bp.add(v) = B::of(bn);
                flips += 1;
                minlen = minlen.min(len);
            }
            if (len == 0) | (flips >= p.max_flips) { break; }
            if p.giveup.get(gi).map_or(false, |g| g.0 == flips) {
                let (_, lim, f1, lim1) = p.giveup[gi];
                best[flips.trailing_zeros() as usize] = minlen;
                if minlen > lim && (f1 == 0 || best[f1.trailing_zeros() as usize] > lim1) { break; }
                gi += 1;
            }
        }
        *rng = rl;
    }
    st.flips += flips;
    len == 0
}

pub fn sls_with_minlen<B: Count>(inst: &Inst, p: &P, x: &mut [u8], rng: &mut Rng64, st: &mut Stats) -> (bool, usize) {
    let (nvx, nc) = (inst.nvx, inst.nc);
    let mask = nvx.next_power_of_two() - 1;
    let poff = &inst.off[..];
    let mut cs = vec![0u32; nc + 1];
    cs[nc] = SENT;
    let mut brk = vec![B::of(0); mask + 1];
    let mut ul = vec![0u32; nc + 1];
    let mut pos = vec![0u32; nc + 1];
    let mut len = 0usize;
    let lits = &inst.lits[..];
    let mut wt = [0u32; 64];
    for b in 0..63 { wt[b] = ((1u64 << 22) as f64 * (1.0 + b as f64).powf(-p.cb)).max(1.0) as u32; }
    let mut flips = 0u64;
    let mut minlen = usize::MAX;
    unsafe {
        for c in 0..nc {
            let mut s = 0u32;
            for q in 0..3 {
                let l = g(lits, 3 * c + q);
                let t = g(x, (l >> 1) as usize) as u32 ^ (l & 1) ^ 1;
                s = (s + (t << 24)) ^ (t.wrapping_neg() & (l >> 1));
            }
            *gm(&mut cs, c) = s;
            gm(&mut brk, (s & 0xffffff) as usize).inc((s >> 24 == 1) as u32);
            *gm(&mut ul, len) = c as u32;
            *gm(&mut pos, c) = len as u32;
            len += (s == 0) as usize;
        }
        minlen = len;
        for dv in inst.nv..nvx { *gm(&mut brk, dv) = B::of(63); }
        let csp = cs.as_mut_ptr();
        let bp = brk.as_mut_ptr();
        let ulp = ul.as_mut_ptr();
        let psp = pos.as_mut_ptr();
        let op = inst.occ.as_ptr();
        let ncu = nc as u32;
        let mut rl = rng.clone();
        let mut best = [usize::MAX; 64];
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
                let w0 = g(&wt, (*bp.add((l0 >> 1) as usize)).get().min(63));
                let w1 = g(&wt, (*bp.add((l1 >> 1) as usize)).get().min(63));
                let w2 = g(&wt, (*bp.add((l2 >> 1) as usize)).get().min(63));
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
                        (*bp.add((s & 0xffffff) as usize)).dec((n == 1) as u32);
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
                        (*bp.add((s & 0xffffff) as usize)).inc((s >> 24 == 1) as u32);
                        let add = (s == 0) as u32;
                        *ulp.add(len) = cc;
                        *psp.add((ncu ^ ((cc ^ ncu) & add.wrapping_neg())) as usize) = len as u32;
                        len += add as usize;
                    }
                    k += 4;
                }
                *bp.add(v) = B::of(bn);
                flips += 1;
                minlen = minlen.min(len);
            }
            if (len == 0) | (flips >= p.max_flips) { break; }
            if p.giveup.get(gi).map_or(false, |g| g.0 == flips) {
                let (_, lim, f1, lim1) = p.giveup[gi];
                best[flips.trailing_zeros() as usize] = minlen;
                if minlen > lim && (f1 == 0 || best[f1.trailing_zeros() as usize] > lim1) { break; }
                gi += 1;
            }
        }
        *rng = rl;
    }
    st.flips += flips;
    (len == 0, minlen)
}

pub fn run_sls_lean(ch: &Challenge, p: &P, seed: u64) -> (Vec<bool>, bool, Stats) {
    let mut st = Stats::default();
    let inst = build(ch);
    let mut rng = Rng64::seed_from_u64(seed);
    let mut x = vec![0u8; inst.nvx];
    let mut ok = false;
    for a in 0..p.attempts {
        st.attempts = a + 1;
        for v in 0..inst.nv {
            let pc = inst.deg[2 * v + 1];
            let nc = inst.deg[2 * v];
            x[v] = (if pc == nc { rng.gen() } else { pc > nc }) as u8;
        }
        for d in inst.nv..inst.nvx { x[d] = 0; }
        if sls::<u8>(&inst, p, &mut x, &mut rng, &mut st) {
            ok = true;
            break;
        }
    }
    (x[..inst.nv].iter().map(|&b| b == 1).collect(), ok, st)
}

fn init_majority(inst: &Inst, x: &mut [u8], rng: &mut Rng64) {
    for v in 0..inst.nv {
        let pc = inst.deg[2 * v + 1];
        let nc = inst.deg[2 * v];
        x[v] = (if pc == nc { rng.gen() } else { pc > nc }) as u8;
    }
    for d in inst.nv..inst.nvx { x[d] = 0; }
}

pub fn run_t12_arm(ch: &Challenge, base_p: &P, seed: u64, screen_thresh: f64, arm: &str) -> (Vec<bool>, bool, Stats) {
    if arm == "ctrl_v3" {
        return run_sls_screened(ch, base_p, seed, screen_thresh);
    }
    let mut st = Stats::default();
    let inst = build(ch);
    let mut r2 = Rng64::seed_from_u64(seed ^ 0x5eed);
    let scr = match super::screen::analyze(&inst, &mut r2) {
        Some(s) if s.complexity >= screen_thresh => s,
        _ => return (vec![false; inst.nv], false, st),
    };
    let mut rng = Rng64::seed_from_u64(seed);
    let mut x = vec![0u8; inst.nvx];
    let mut ok = false;
    let mut p0 = base_p.clone();
    p0.max_flips = 256_000_000;
    let mut p_res = base_p.clone();
    p_res.max_flips = 128_000_000;
    p_res.giveup.clear();

    if arm == "inv_a_tailcap" {
        init_majority(&inst, &mut x, &mut rng);
        let (solved, minlen) = sls_with_minlen::<u8>(&inst, &p0, &mut x, &mut rng, &mut st);
        if solved { ok = true; }
        else if minlen <= 4 {
            for _ in 0..2 {
                init_majority(&inst, &mut x, &mut rng);
                for v in 0..inst.nv {
                    if rng.gen::<u32>() % 20 < 3 { x[v] ^= 1; }
                }
                let (s2, _) = sls_with_minlen::<u8>(&inst, &p_res, &mut x, &mut rng, &mut st);
                if s2 { ok = true; break; }
            }
        }
        return (x[..inst.nv].iter().map(|&b| b == 1).collect(), ok, st);
    }

    if arm == "inv_a_restarts" {
        init_majority(&inst, &mut x, &mut rng);
        for v in 0..inst.nv {
            if scr.pol[v] < 2 { x[v] = scr.pol[v]; }
        }
        let (solved, minlen) = sls_with_minlen::<u8>(&inst, &p0, &mut x, &mut rng, &mut st);
        if solved { ok = true; }
        else if minlen <= 4 {
            for v in 0..inst.nv {
                if scr.bias[v] >= 0.35 && scr.pol[v] < 2 {
                    x[v] = scr.pol[v];
                } else {
                    x[v] = rng.gen::<bool>() as u8;
                }
            }
            for d in inst.nv..inst.nvx { x[d] = 0; }
            let (s1, _) = sls_with_minlen::<u8>(&inst, &p_res, &mut x, &mut rng, &mut st);
            if s1 { ok = true; }
            else {
                init_majority(&inst, &mut x, &mut rng);
                let (s2, _) = sls_with_minlen::<u8>(&inst, &p_res, &mut x, &mut rng, &mut st);
                if s2 { ok = true; }
            }
        }
        return (x[..inst.nv].iter().map(|&b| b == 1).collect(), ok, st);
    }

    if arm == "inv_b_spr_seed" {
        let ls = c25_make_ls(&inst, true);
        let mut work = C25SpWork::new(&inst);
        let sp0 = P {
            sp: true, g0: 0.05, rate: 0.001, gmax: 0.5, lam: 0.1, damp: 0.0,
            maxit: 350, check: 10, stop_u: 25, refresh: 1000, cb: 2.2,
            max_flips: 256_000_000, attempts: 1, giveup: base_p.giveup.clone(), stall: 60,
        };
        x = m128_spr_clean::<3>(&inst, &sp0, &mut rng, &mut st, &ls, &mut work);
        for d in inst.nv..inst.nvx { x[d] = 0; }
        let (solved, minlen) = if st.sp_u == 0 {
            (true, 0)
        } else {
            sls_with_minlen::<u8>(&inst, &p0, &mut x, &mut rng, &mut st)
        };
        if solved { ok = true; }
        else if minlen <= 4 {
            let sp1 = P { g0: 0.03, rate: 0.0007, max_flips: 128_000_000, giveup: Vec::new(), ..sp0 };
            x = m128_spr_clean::<3>(&inst, &sp1, &mut rng, &mut st, &ls, &mut work);
            for d in inst.nv..inst.nvx { x[d] = 0; }
            let (s1, _) = if st.sp_u == 0 { (true, 0) } else { sls_with_minlen::<u8>(&inst, &p_res, &mut x, &mut rng, &mut st) };
            if s1 { ok = true; }
            else {
                init_majority(&inst, &mut x, &mut rng);
                for v in 0..inst.nv {
                    if scr.pol[v] < 2 { x[v] = scr.pol[v]; }
                }
                let (s2, _) = sls_with_minlen::<u8>(&inst, &p_res, &mut x, &mut rng, &mut st);
                if s2 { ok = true; }
            }
        }
        return (x[..inst.nv].iter().map(|&b| b == 1).collect(), ok, st);
    }

    if arm == "inv_ab_hybrid" {
        let ls = c25_make_ls(&inst, true);
        let mut work = C25SpWork::new(&inst);
        let sp0 = P {
            sp: true, g0: 0.05, rate: 0.001, gmax: 0.5, lam: 0.1, damp: 0.0,
            maxit: 350, check: 10, stop_u: 25, refresh: 1000, cb: 2.2,
            max_flips: 192_000_000, attempts: 1, giveup: base_p.giveup.clone(), stall: 60,
        };
        let mut p0_h = base_p.clone();
        p0_h.max_flips = 192_000_000;
        let mut p_res_h = base_p.clone();
        p_res_h.max_flips = 160_000_000;
        p_res_h.giveup = vec![(1 << 24, 10, 0, 0), (1 << 25, 4, 0, 0)];

        x = m128_spr_clean::<3>(&inst, &sp0, &mut rng, &mut st, &ls, &mut work);
        for d in inst.nv..inst.nvx { x[d] = 0; }
        let (solved, minlen) = if st.sp_u == 0 {
            (true, 0)
        } else {
            sls_with_minlen::<u8>(&inst, &p0_h, &mut x, &mut rng, &mut st)
        };
        if solved { ok = true; }
        else if minlen <= 4 {
            init_majority(&inst, &mut x, &mut rng);
            for v in 0..inst.nv {
                if scr.pol[v] < 2 { x[v] = scr.pol[v]; }
            }
            let (s1, _) = sls_with_minlen::<u8>(&inst, &p_res_h, &mut x, &mut rng, &mut st);
            if s1 { ok = true; }
            else {
                for v in 0..inst.nv {
                    if scr.bias[v] >= 0.35 && scr.pol[v] < 2 {
                        x[v] = scr.pol[v];
                    } else {
                        x[v] = rng.gen::<bool>() as u8;
                    }
                }
                for d in inst.nv..inst.nvx { x[d] = 0; }
                let (s2, _) = sls_with_minlen::<u8>(&inst, &p_res_h, &mut x, &mut rng, &mut st);
                if s2 { ok = true; }
            }
        }
        return (x[..inst.nv].iter().map(|&b| b == 1).collect(), ok, st);
    }

    run_sls_screened(ch, base_p, seed, screen_thresh)
}

pub fn run_sls_screened(ch: &Challenge, p: &P, seed: u64, screen_thresh: f64) -> (Vec<bool>, bool, Stats) {
    let mut st = Stats::default();
    let inst = build(ch);
    let mut r2 = Rng64::seed_from_u64(seed ^ 0x5eed);
    if super::screen::complexity(&inst, &mut r2).map_or(true, |s| s < screen_thresh) {
        return (vec![false; inst.nv], false, st);
    }
    let mut rng = Rng64::seed_from_u64(seed);
    let mut x = vec![0u8; inst.nvx];
    let mut ok = false;
    for a in 0..p.attempts {
        st.attempts = a + 1;
        for v in 0..inst.nv {
            let pc = inst.deg[2 * v + 1];
            let nc = inst.deg[2 * v];
            x[v] = (if pc == nc { rng.gen() } else { pc > nc }) as u8;
        }
        for d in inst.nv..inst.nvx { x[d] = 0; }
        if sls::<u8>(&inst, p, &mut x, &mut rng, &mut st) {
            ok = true;
            break;
        }
    }
    (x[..inst.nv].iter().map(|&b| b == 1).collect(), ok, st)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn m128_blk_clean<const DAMP_ZERO: bool>(
    lsp: *const u32, prp: *mut f32, omp: *mut f32, nc4: usize, c: usize, d: f32, d1: f32
) {
    use core::arch::x86_64::*;
    let one = _mm_set1_ps(1.0);
    let eps = _mm_set1_ps(1e-30);
    let floor_o = _mm_set1_ps(1e-6);
    let vd = _mm_set1_ps(d);
    let vd1 = _mm_set1_ps(d1);

    let mut l = [[0usize; 4]; 3];
    let mut pp = [_mm_setzero_ps(); 3];
    let mut bv = [_mm_setzero_ps(); 3];
    let mut o = [_mm_setzero_ps(); 3];
    for q in 0..3 {
        let mut pa = [0f32; 4];
        let mut ba = [0f32; 4];
        for k in 0..4 {
            let li = *lsp.add(q * nc4 + c + k) as usize;
            l[q][k] = li;
            pa[k] = *prp.add(li);
            ba[k] = *prp.add(li ^ 1);
        }
        pp[q] = _mm_loadu_ps(pa.as_ptr());
        bv[q] = _mm_loadu_ps(ba.as_ptr());
        o[q] = _mm_loadu_ps(omp.add(q * nc4 + c));
    }
    let mut r = [_mm_setzero_ps(); 3];
    for q in 0..3 {
        let n = _mm_mul_ps(_mm_sub_ps(one, bv[q]), pp[q]);
        r[q] = _mm_div_ps(n, _mm_max_ps(_mm_add_ps(n, _mm_mul_ps(bv[q], o[q])), eps));
    }
    let pe = [
        _mm_mul_ps(r[1], r[2]),
        _mm_mul_ps(r[0], r[2]),
        _mm_mul_ps(r[0], r[1]),
    ];
    for q in 0..3 {
        let n = _mm_sub_ps(one, pe[q]);
        let raw = if DAMP_ZERO { n } else { _mm_add_ps(_mm_mul_ps(vd, o[q]), _mm_mul_ps(vd1, n)) };
        let on = _mm_max_ps(raw, floor_o);
        let ratio = _mm_div_ps(on, o[q]);
        _mm_storeu_ps(omp.add(q * nc4 + c), on);
        let mut ra = [0f32; 4];
        _mm_storeu_ps(ra.as_mut_ptr(), ratio);
        for k in 0..4 { *prp.add(l[q][k]) *= ra[k]; }
    }
}

#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
unsafe fn m128_blk_reg<const DAMP_ZERO: bool, const PREFETCH: bool, const ARM: usize>(
    lsp: *const u32, prp: *mut f32, omp: *mut f32, nc4: usize, c: usize, d: f32, d1: f32
) {
    m128_blk_clean::<DAMP_ZERO>(lsp, prp, omp, nc4, c, d, d1);
}

#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
unsafe fn m128_blk_clean<const DAMP_ZERO: bool>(
    lsp: *const u32, prp: *mut f32, omp: *mut f32, nc4: usize, c: usize, d: f32, d1: f32
) {
    let mut l = [[0usize; 4]; 3];
    let mut r = [[0f32; 4]; 3];
    let mut o = [[0f32; 4]; 3];
    for q in 0..3 {
        for k in 0..4 {
            let li = *lsp.add(q * nc4 + c + k) as usize;
            l[q][k] = li;
            let pp = *prp.add(li);
            let bv = *prp.add(li ^ 1);
            let ok = *omp.add(q * nc4 + c + k);
            o[q][k] = ok;
            let n = (1.0 - bv) * pp;
            r[q][k] = n / fmax(n + bv * ok, 1e-30);
        }
    }
    for k in 0..4 {
        let pe = [r[1][k] * r[2][k], r[0][k] * r[2][k], r[0][k] * r[1][k]];
        for q in 0..3 {
            let n = 1.0 - pe[q];
            let raw = if DAMP_ZERO { n } else { d * o[q][k] + d1 * n };
            let on = fmax(raw, 1e-6);
            *omp.add(q * nc4 + c + k) = on;
            *prp.add(l[q][k]) *= on / o[q][k];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn m128_var4_clean<const RESET_PR: bool, const WRITE_X: bool>(
    prp: *mut f32, hpp: *mut f32, hmp: *mut f32, xp: *mut u8, v: usize, lam1: f32, lg: f32
) {
    use core::arch::x86_64::*;
    let lo = _mm_loadu_ps(prp.add(2 * v));
    let hi = _mm_loadu_ps(prp.add(2 * v + 4));
    let pm = _mm_shuffle_ps::<0x88>(lo, hi);
    let pp = _mm_shuffle_ps::<0xdd>(lo, hi);
    let o1 = _mm_loadu_ps(hpp.add(v));
    let o0 = _mm_loadu_ps(hmp.add(v));
    let one = _mm_set1_ps(1.0);
    let eps = _mm_set1_ps(1e-30);
    let vl = _mm_set1_ps(lam1);
    let vg = _mm_set1_ps(lg);

    let pip = _mm_mul_ps(_mm_sub_ps(one, pp), pm);
    let pim = _mm_mul_ps(_mm_sub_ps(one, pm), pp);
    let inv = _mm_div_ps(one, _mm_max_ps(_mm_add_ps(_mm_add_ps(pip, pim), _mm_mul_ps(pp, pm)), eps));
    let wp = _mm_mul_ps(pip, inv);
    let wm = _mm_mul_ps(pim, inv);
    let h1 = _mm_add_ps(_mm_mul_ps(vl, o1), _mm_mul_ps(vg, wp));
    let h0 = _mm_add_ps(_mm_mul_ps(vl, o0), _mm_mul_ps(vg, wm));
    let (nm, np) = if RESET_PR {
        (_mm_sub_ps(one, h0), _mm_sub_ps(one, h1))
    } else {
        (
            _mm_mul_ps(pm, _mm_div_ps(_mm_sub_ps(one, h0), _mm_sub_ps(one, o0))),
            _mm_mul_ps(pp, _mm_div_ps(_mm_sub_ps(one, h1), _mm_sub_ps(one, o1))),
        )
    };
    _mm_storeu_ps(hpp.add(v), h1);
    _mm_storeu_ps(hmp.add(v), h0);
    if WRITE_X {
        let mask = _mm_movemask_ps(_mm_cmpgt_ps(wp, wm)) as u32;
        for k in 0..4 { *xp.add(v + k) = ((mask >> k) & 1) as u8; }
    }
    _mm_storeu_ps(prp.add(2 * v), _mm_unpacklo_ps(nm, np));
    _mm_storeu_ps(prp.add(2 * v + 4), _mm_unpackhi_ps(nm, np));
}

#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
unsafe fn m128_var4_clean<const RESET_PR: bool, const WRITE_X: bool>(
    prp: *mut f32, hpp: *mut f32, hmp: *mut f32, xp: *mut u8, v: usize, lam1: f32, lg: f32
) {
    for k in 0..4 {
        let vk = v + k;
        let pm = *prp.add(2 * vk);
        let pp = *prp.add(2 * vk + 1);
        let pip = (1.0 - pp) * pm;
        let pim = (1.0 - pm) * pp;
        let inv = 1.0 / fmax(pip + pim + pp * pm, 1e-30);
        let wp = pip * inv;
        let wm = pim * inv;
        let o1 = *hpp.add(vk);
        let o0 = *hmp.add(vk);
        let h1 = lam1 * o1 + lg * wp;
        let h0 = lam1 * o0 + lg * wm;
        *hpp.add(vk) = h1;
        *hmp.add(vk) = h0;
        if WRITE_X { *xp.add(vk) = (wp > wm) as u8; }
        if RESET_PR {
            *prp.add(2 * vk) = 1.0 - h0;
            *prp.add(2 * vk + 1) = 1.0 - h1;
        } else {
            *prp.add(2 * vk) = pm * ((1.0 - h0) / (1.0 - o0));
            *prp.add(2 * vk + 1) = pp * ((1.0 - h1) / (1.0 - o1));
        }
    }
}

#[inline(always)]
unsafe fn vars_clean<const RESET_PR: bool, const WRITE_X: bool>(
    prp: *mut f32, hpp: *mut f32, hmp: *mut f32, xp: *mut u8, nv: usize, lam1: f32, lg: f32
) {
    let mut v = 0;
    while v + 16 <= nv {
        m128_var4_clean::<RESET_PR, WRITE_X>(prp, hpp, hmp, xp, v, lam1, lg);
        m128_var4_clean::<RESET_PR, WRITE_X>(prp, hpp, hmp, xp, v + 4, lam1, lg);
        m128_var4_clean::<RESET_PR, WRITE_X>(prp, hpp, hmp, xp, v + 8, lam1, lg);
        m128_var4_clean::<RESET_PR, WRITE_X>(prp, hpp, hmp, xp, v + 12, lam1, lg);
        v += 16;
    }
    while v + 4 <= nv { m128_var4_clean::<RESET_PR, WRITE_X>(prp, hpp, hmp, xp, v, lam1, lg); v += 4; }
    while v < nv {
        let pm = *prp.add(2 * v); let pp = *prp.add(2 * v + 1);
        let pip = (1.0 - pp) * pm; let pim = (1.0 - pm) * pp;
        let inv = 1.0 / fmax(pip + pim + pp * pm, 1e-30);
        let wp = pip * inv; let wm = pim * inv;
        let o1 = *hpp.add(v); let o0 = *hmp.add(v);
        let h1 = lam1 * o1 + lg * wp; let h0 = lam1 * o0 + lg * wm;
        *hpp.add(v) = h1; *hmp.add(v) = h0;
        if WRITE_X { *xp.add(v) = (wp > wm) as u8; }
        if RESET_PR {
            *prp.add(2 * v) = 1.0 - h0;
            *prp.add(2 * v + 1) = 1.0 - h1;
        } else {
            *prp.add(2 * v) = pm * ((1.0 - h0) / (1.0 - o0));
            *prp.add(2 * v + 1) = pp * ((1.0 - h1) / (1.0 - o1));
        }
        v += 1;
    }
}

fn m128_spr_clean<const ARM: usize>(
    inst: &Inst, p: &P, rng: &mut Rng64, st: &mut Stats, ls: &[u32], work: &mut C25SpWork
) -> Vec<u8> {
    let (nv, nvx, nc) = (inst.nv, inst.nvx, inst.nc);
    let nc4 = (nc + 3) & !3;
    let om = &mut work.om;
    if om.len() != 3 * nc4 { *om = c25_rand_om(3 * nc4, rng); }
    else {
        for ch in om.chunks_exact_mut(4) {
            for h in 0..2 {
                let r = rng.gen::<u64>();
                ch[2 * h] = 1.0 - ((r >> 40) as f32) * (1.0 / 16777216.0) * 0.999;
                ch[2 * h + 1] = 1.0 - (((r >> 8) & 0xffffff) as f32) * (1.0 / 16777216.0) * 0.999;
            }
        }
    }
    let pr = &mut work.pr; let hp = &mut work.hp; let hm = &mut work.hm; let x = &mut work.x;
    hp.fill(0.0); hm.fill(0.0); x.fill(0); for dv in nv..nvx { hm[dv] = 1.0; }
    let mut best = vec![0u8; nvx];
    let mut best_u = usize::MAX; let mut best_it = 0;
    let (mut prev_u, mut prev_it, mut next_check) = (usize::MAX, 0, p.check);
    let mut it = 0;
    let d = p.damp; let d1 = 1.0 - d; let lam1 = 1.0 - p.lam;
    let prp = pr.as_mut_ptr(); let omp = om.as_mut_ptr(); let lsp = ls.as_ptr();
    let hpp = hp.as_mut_ptr(); let hmp = hm.as_mut_ptr(); let xp = x.as_mut_ptr();
    let ne = 3 * nc4;
    unsafe fn refresh(prp: *mut f32, hpp: *const f32, hmp: *const f32, omp: *const f32, lsp: *const u32, first_v: usize, nvx: usize, ne: usize) {
        let mut v = first_v;
        while v + 4 <= nvx + 1 {
            #[cfg(target_arch = "x86_64")]
            {
                use core::arch::x86_64::*;
                let one = _mm_set1_ps(1.0);
                let m = _mm_sub_ps(one, _mm_loadu_ps(hmp.add(v)));
                let p = _mm_sub_ps(one, _mm_loadu_ps(hpp.add(v)));
                _mm_storeu_ps(prp.add(2 * v), _mm_unpacklo_ps(m, p));
                _mm_storeu_ps(prp.add(2 * v + 4), _mm_unpackhi_ps(m, p));
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                for k in 0..4 {
                    *prp.add(2 * (v + k)) = 1.0 - *hmp.add(v + k);
                    *prp.add(2 * (v + k) + 1) = 1.0 - *hpp.add(v + k);
                }
            }
            v += 4;
        }
        while v <= nvx { *prp.add(2 * v) = 1.0 - *hmp.add(v); *prp.add(2 * v + 1) = 1.0 - *hpp.add(v); v += 1; }
        let mut e = 0;
        while e + 16 <= ne {
            for off_e in [0, 4, 8, 12] { for k in 0..4 { *prp.add(*lsp.add(e + off_e + k) as usize) *= *omp.add(e + off_e + k); } }
            e += 16;
        }
        while e < ne { for k in 0..4 { *prp.add(*lsp.add(e + k) as usize) *= *omp.add(e + k); } e += 4; }
    }
    unsafe {
        refresh(prp, hpp, hmp, omp, lsp, 0, nvx, ne);
        while it < p.maxit {
            it += 1;
            let gamma = (p.g0 + p.rate * it as f32).min(p.gmax);
            let mut c = 0;
            if d == 0.0 {
                while c + 16 <= nc4 {
                    m128_blk_clean::<true>(lsp, prp, omp, nc4, c, d, d1);
                    m128_blk_clean::<true>(lsp, prp, omp, nc4, c + 4, d, d1);
                    m128_blk_clean::<true>(lsp, prp, omp, nc4, c + 8, d, d1);
                    m128_blk_clean::<true>(lsp, prp, omp, nc4, c + 12, d, d1);
                    c += 16;
                }
                while c < nc4 { m128_blk_clean::<true>(lsp, prp, omp, nc4, c, d, d1); c += 4; }
            } else {
                while c + 16 <= nc4 {
                    m128_blk_clean::<false>(lsp, prp, omp, nc4, c, d, d1);
                    m128_blk_clean::<false>(lsp, prp, omp, nc4, c + 4, d, d1);
                    m128_blk_clean::<false>(lsp, prp, omp, nc4, c + 8, d, d1);
                    m128_blk_clean::<false>(lsp, prp, omp, nc4, c + 12, d, d1);
                    c += 16;
                }
                while c < nc4 { m128_blk_clean::<false>(lsp, prp, omp, nc4, c, d, d1); c += 4; }
            }
            let lg = p.lam * gamma;
            if it % p.refresh == 0 {
                if it == next_check {
                    vars_clean::<true, true>(prp, hpp, hmp, xp, nv, lam1, lg);
                } else {
                    vars_clean::<true, false>(prp, hpp, hmp, xp, nv, lam1, lg);
                }
                refresh(prp, hpp, hmp, omp, lsp, nv, nvx, ne);
            } else if it == next_check {
                vars_clean::<false, true>(prp, hpp, hmp, xp, nv, lam1, lg);
            } else {
                vars_clean::<false, false>(prp, hpp, hmp, xp, nv, lam1, lg);
            }
            if it == next_check {
                let u = c27_unsat_ls(ls, nc, nc4, &x);
                let mut iv = p.check;
                if prev_it > 0 && u > p.stop_u && u < prev_u { iv = ((u - p.stop_u) * (it - prev_it) / (prev_u - u)).clamp(1, p.check); }
                prev_u = u; prev_it = it; next_check = it + iv;
                if u < best_u { best_u = u; best_it = it; best.copy_from_slice(x); if u == 0 { break; } }
                else if it - best_it >= p.stall { break; }
                if best_u <= p.stop_u { break; }
            }
        }
    }
    st.sp_it += it; st.sp_u = best_u; best
}

#[cfg(target_arch = "x86_64")]
unsafe fn m128_blk_reg<const DAMP_ZERO: bool, const PREFETCH: bool, const ARM: usize>(
    lsp: *const u32, prp: *mut f32, omp: *mut f32, nc4: usize, c: usize, d: f32, d1: f32
) {
    use core::arch::x86_64::*;
    if PREFETCH && c + 12 <= nc4 {
        let from = if ARM == 1 { 0 } else { 1 };
        for q in from..3 {
            for k in 0..4 {
                let li = *lsp.add(q * nc4 + c + 8 + k) as usize;
                _mm_prefetch(prp.add(li) as *const i8, _MM_HINT_T0);
            }
        }
    }
    let one = _mm_set1_ps(1.0);
    let eps = _mm_set1_ps(1e-30);
    let floor_o = _mm_set1_ps(1e-6);
    let vd = _mm_set1_ps(d);
    let vd1 = _mm_set1_ps(d1);

    let mut l = [[0usize; 4]; 3];
    let mut pp = [_mm_setzero_ps(); 3];
    let mut bv = [_mm_setzero_ps(); 3];
    let mut o = [_mm_setzero_ps(); 3];
    for q in 0..3 {
        let l0 = *lsp.add(q * nc4 + c) as usize;
        let l1 = *lsp.add(q * nc4 + c + 1) as usize;
        let l2 = *lsp.add(q * nc4 + c + 2) as usize;
        let l3 = *lsp.add(q * nc4 + c + 3) as usize;
        l[q] = [l0, l1, l2, l3];
        pp[q] = _mm_set_ps(*prp.add(l3), *prp.add(l2), *prp.add(l1), *prp.add(l0));
        bv[q] = _mm_set_ps(*prp.add(l3 ^ 1), *prp.add(l2 ^ 1), *prp.add(l1 ^ 1), *prp.add(l0 ^ 1));
        o[q] = _mm_loadu_ps(omp.add(q * nc4 + c));
    }
    let mut r = [_mm_setzero_ps(); 3];
    for q in 0..3 {
        let n = _mm_mul_ps(_mm_sub_ps(one, bv[q]), pp[q]);
        r[q] = _mm_div_ps(n, _mm_max_ps(_mm_add_ps(n, _mm_mul_ps(bv[q], o[q])), eps));
    }
    let pe = [
        _mm_mul_ps(r[1], r[2]),
        _mm_mul_ps(r[0], r[2]),
        _mm_mul_ps(r[0], r[1]),
    ];
    for q in 0..3 {
        let n = _mm_sub_ps(one, pe[q]);
        let raw = if DAMP_ZERO { n } else { _mm_add_ps(_mm_mul_ps(vd, o[q]), _mm_mul_ps(vd1, n)) };
        let on = _mm_max_ps(raw, floor_o);
        let ratio = _mm_div_ps(on, o[q]);
        _mm_storeu_ps(omp.add(q * nc4 + c), on);
        let mut ra = [0f32; 4];
        _mm_storeu_ps(ra.as_mut_ptr(), ratio);
        for k in 0..4 { *prp.add(l[q][k]) *= ra[k]; }
    }
}

#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
unsafe fn m128_blk_reg<const DAMP_ZERO: bool, const PREFETCH: bool, const ARM: usize>(
    lsp: *const u32, prp: *mut f32, omp: *mut f32, nc4: usize, c: usize, d: f32, d1: f32
) {
    m128_blk_clean::<DAMP_ZERO>(lsp, prp, omp, nc4, c, d, d1);
}

#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
unsafe fn m128_blk_clean<const DAMP_ZERO: bool>(
    lsp: *const u32, prp: *mut f32, omp: *mut f32, nc4: usize, c: usize, d: f32, d1: f32
) {
    let mut l = [[0usize; 4]; 3];
    let mut r = [[0f32; 4]; 3];
    let mut o = [[0f32; 4]; 3];
    for q in 0..3 {
        for k in 0..4 {
            let li = *lsp.add(q * nc4 + c + k) as usize;
            l[q][k] = li;
            let pp = *prp.add(li);
            let bv = *prp.add(li ^ 1);
            let ok = *omp.add(q * nc4 + c + k);
            o[q][k] = ok;
            let n = (1.0 - bv) * pp;
            r[q][k] = n / fmax(n + bv * ok, 1e-30);
        }
    }
    for k in 0..4 {
        let pe = [r[1][k] * r[2][k], r[0][k] * r[2][k], r[0][k] * r[1][k]];
        for q in 0..3 {
            let n = 1.0 - pe[q];
            let raw = if DAMP_ZERO { n } else { d * o[q][k] + d1 * n };
            let on = fmax(raw, 1e-6);
            *omp.add(q * nc4 + c + k) = on;
            *prp.add(l[q][k]) *= on / o[q][k];
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn m128_var4_reg<const RESET_PR: bool, const WRITE_X: bool>(
    prp: *mut f32, hpp: *mut f32, hmp: *mut f32, xp: *mut u8, v: usize, lam1: f32, lg: f32
) {
    use core::arch::x86_64::*;
    let lo = _mm_loadu_ps(prp.add(2 * v));
    let hi = _mm_loadu_ps(prp.add(2 * v + 4));
    let pm = _mm_shuffle_ps::<0x88>(lo, hi);
    let pp = _mm_shuffle_ps::<0xdd>(lo, hi);
    let o1 = _mm_loadu_ps(hpp.add(v));
    let o0 = _mm_loadu_ps(hmp.add(v));
    let one = _mm_set1_ps(1.0);
    let eps = _mm_set1_ps(1e-30);
    let vl = _mm_set1_ps(lam1);
    let vg = _mm_set1_ps(lg);

    let pip = _mm_mul_ps(_mm_sub_ps(one, pp), pm);
    let pim = _mm_mul_ps(_mm_sub_ps(one, pm), pp);
    let inv = _mm_div_ps(one, _mm_max_ps(_mm_add_ps(_mm_add_ps(pip, pim), _mm_mul_ps(pp, pm)), eps));
    let wp = _mm_mul_ps(pip, inv);
    let wm = _mm_mul_ps(pim, inv);
    let h1 = _mm_add_ps(_mm_mul_ps(vl, o1), _mm_mul_ps(vg, wp));
    let h0 = _mm_add_ps(_mm_mul_ps(vl, o0), _mm_mul_ps(vg, wm));
    let (nm, np) = if RESET_PR {
        (_mm_sub_ps(one, h0), _mm_sub_ps(one, h1))
    } else {
        (
            _mm_mul_ps(pm, _mm_div_ps(_mm_sub_ps(one, h0), _mm_sub_ps(one, o0))),
            _mm_mul_ps(pp, _mm_div_ps(_mm_sub_ps(one, h1), _mm_sub_ps(one, o1))),
        )
    };
    _mm_storeu_ps(hpp.add(v), h1);
    _mm_storeu_ps(hmp.add(v), h0);
    if WRITE_X {
        let mask = _mm_movemask_ps(_mm_cmpgt_ps(wp, wm)) as u32;
        for k in 0..4 { *xp.add(v + k) = ((mask >> k) & 1) as u8; }
    }
    _mm_storeu_ps(prp.add(2 * v), _mm_unpacklo_ps(nm, np));
    _mm_storeu_ps(prp.add(2 * v + 4), _mm_unpackhi_ps(nm, np));
}

#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
unsafe fn m128_var4_reg<const RESET_PR: bool, const WRITE_X: bool>(
    prp: *mut f32, hpp: *mut f32, hmp: *mut f32, xp: *mut u8, v: usize, lam1: f32, lg: f32
) {
    m128_var4_clean::<RESET_PR, WRITE_X>(prp, hpp, hmp, xp, v, lam1, lg);
}

#[inline(always)]
unsafe fn vars_reg<const RESET_PR: bool, const WRITE_X: bool>(
    prp: *mut f32, hpp: *mut f32, hmp: *mut f32, xp: *mut u8, nv: usize, lam1: f32, lg: f32
) {
    let mut v = 0;
    while v + 16 <= nv {
        m128_var4_reg::<RESET_PR, WRITE_X>(prp, hpp, hmp, xp, v, lam1, lg);
        m128_var4_reg::<RESET_PR, WRITE_X>(prp, hpp, hmp, xp, v + 4, lam1, lg);
        m128_var4_reg::<RESET_PR, WRITE_X>(prp, hpp, hmp, xp, v + 8, lam1, lg);
        m128_var4_reg::<RESET_PR, WRITE_X>(prp, hpp, hmp, xp, v + 12, lam1, lg);
        v += 16;
    }
    while v + 4 <= nv { m128_var4_reg::<RESET_PR, WRITE_X>(prp, hpp, hmp, xp, v, lam1, lg); v += 4; }
    while v < nv {
        let pm = *prp.add(2 * v); let pp = *prp.add(2 * v + 1);
        let pip = (1.0 - pp) * pm; let pim = (1.0 - pm) * pp;
        let inv = 1.0 / fmax(pip + pim + pp * pm, 1e-30);
        let wp = pip * inv; let wm = pim * inv;
        let o1 = *hpp.add(v); let o0 = *hmp.add(v);
        let h1 = lam1 * o1 + lg * wp; let h0 = lam1 * o0 + lg * wm;
        *hpp.add(v) = h1; *hmp.add(v) = h0;
        if WRITE_X { *xp.add(v) = (wp > wm) as u8; }
        if RESET_PR {
            *prp.add(2 * v) = 1.0 - h0;
            *prp.add(2 * v + 1) = 1.0 - h1;
        } else {
            *prp.add(2 * v) = pm * ((1.0 - h0) / (1.0 - o0));
            *prp.add(2 * v + 1) = pp * ((1.0 - h1) / (1.0 - o1));
        }
        v += 1;
    }
}

fn m128_spr_reg<const ARM: usize, const PREFETCH: bool>(
    inst: &Inst, p: &P, rng: &mut Rng64, st: &mut Stats, ls: &[u32], work: &mut C25SpWork
) -> Vec<u8> {
    let (nv, nvx, nc) = (inst.nv, inst.nvx, inst.nc);
    let nc4 = (nc + 3) & !3;
    let om = &mut work.om;
    if om.len() != 3 * nc4 { *om = c25_rand_om(3 * nc4, rng); }
    else {
        for ch in om.chunks_exact_mut(4) {
            for h in 0..2 {
                let r = rng.gen::<u64>();
                ch[2 * h] = 1.0 - ((r >> 40) as f32) * (1.0 / 16777216.0) * 0.999;
                ch[2 * h + 1] = 1.0 - (((r >> 8) & 0xffffff) as f32) * (1.0 / 16777216.0) * 0.999;
            }
        }
    }
    let pr = &mut work.pr; let hp = &mut work.hp; let hm = &mut work.hm; let x = &mut work.x;
    hp.fill(0.0); hm.fill(0.0); x.fill(0); for dv in nv..nvx { hm[dv] = 1.0; }
    let mut best = vec![0u8; nvx];
    let mut best_u = usize::MAX; let mut best_it = 0;
    let (mut prev_u, mut prev_it, mut next_check) = (usize::MAX, 0, p.check);
    let mut it = 0;
    let d = p.damp; let d1 = 1.0 - d; let lam1 = 1.0 - p.lam;
    let prp = pr.as_mut_ptr(); let omp = om.as_mut_ptr(); let lsp = ls.as_ptr();
    let hpp = hp.as_mut_ptr(); let hmp = hm.as_mut_ptr(); let xp = x.as_mut_ptr();
    let ne = 3 * nc4;
    unsafe fn refresh(prp: *mut f32, hpp: *const f32, hmp: *const f32, omp: *const f32, lsp: *const u32, first_v: usize, nvx: usize, ne: usize) {
        let mut v = first_v;
        while v + 4 <= nvx + 1 {
            #[cfg(target_arch = "x86_64")]
            {
                use core::arch::x86_64::*;
                let one = _mm_set1_ps(1.0);
                let m = _mm_sub_ps(one, _mm_loadu_ps(hmp.add(v)));
                let p = _mm_sub_ps(one, _mm_loadu_ps(hpp.add(v)));
                _mm_storeu_ps(prp.add(2 * v), _mm_unpacklo_ps(m, p));
                _mm_storeu_ps(prp.add(2 * v + 4), _mm_unpackhi_ps(m, p));
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                for k in 0..4 {
                    *prp.add(2 * (v + k)) = 1.0 - *hmp.add(v + k);
                    *prp.add(2 * (v + k) + 1) = 1.0 - *hpp.add(v + k);
                }
            }
            v += 4;
        }
        while v <= nvx { *prp.add(2 * v) = 1.0 - *hmp.add(v); *prp.add(2 * v + 1) = 1.0 - *hpp.add(v); v += 1; }
        let mut e = 0;
        while e + 16 <= ne {
            for off_e in [0, 4, 8, 12] { for k in 0..4 { *prp.add(*lsp.add(e + off_e + k) as usize) *= *omp.add(e + off_e + k); } }
            e += 16;
        }
        while e < ne { for k in 0..4 { *prp.add(*lsp.add(e + k) as usize) *= *omp.add(e + k); } e += 4; }
    }
    unsafe {
        refresh(prp, hpp, hmp, omp, lsp, 0, nvx, ne);
        while it < p.maxit {
            it += 1;
            let gamma = (p.g0 + p.rate * it as f32).min(p.gmax);
            let mut c = 0;
            if d == 0.0 {
                while c + 16 <= nc4 {
                    m128_blk_reg::<true, PREFETCH, ARM>(lsp, prp, omp, nc4, c, d, d1);
                    m128_blk_reg::<true, PREFETCH, ARM>(lsp, prp, omp, nc4, c + 4, d, d1);
                    m128_blk_reg::<true, PREFETCH, ARM>(lsp, prp, omp, nc4, c + 8, d, d1);
                    m128_blk_reg::<true, PREFETCH, ARM>(lsp, prp, omp, nc4, c + 12, d, d1);
                    c += 16;
                }
                while c < nc4 { m128_blk_reg::<true, PREFETCH, ARM>(lsp, prp, omp, nc4, c, d, d1); c += 4; }
            } else {
                while c + 16 <= nc4 {
                    m128_blk_reg::<false, PREFETCH, ARM>(lsp, prp, omp, nc4, c, d, d1);
                    m128_blk_reg::<false, PREFETCH, ARM>(lsp, prp, omp, nc4, c + 4, d, d1);
                    m128_blk_reg::<false, PREFETCH, ARM>(lsp, prp, omp, nc4, c + 8, d, d1);
                    m128_blk_reg::<false, PREFETCH, ARM>(lsp, prp, omp, nc4, c + 12, d, d1);
                    c += 16;
                }
                while c < nc4 { m128_blk_reg::<false, PREFETCH, ARM>(lsp, prp, omp, nc4, c, d, d1); c += 4; }
            }
            let lg = p.lam * gamma;
            if it % p.refresh == 0 {
                if it == next_check {
                    vars_reg::<true, true>(prp, hpp, hmp, xp, nv, lam1, lg);
                } else {
                    vars_reg::<true, false>(prp, hpp, hmp, xp, nv, lam1, lg);
                }
                refresh(prp, hpp, hmp, omp, lsp, nv, nvx, ne);
            } else if it == next_check {
                vars_reg::<false, true>(prp, hpp, hmp, xp, nv, lam1, lg);
            } else {
                vars_reg::<false, false>(prp, hpp, hmp, xp, nv, lam1, lg);
            }
            if it == next_check {
                let u = c27_unsat_ls(ls, nc, nc4, &x);
                let mut iv = p.check;
                if prev_it > 0 && u > p.stop_u && u < prev_u { iv = ((u - p.stop_u) * (it - prev_it) / (prev_u - u)).clamp(1, p.check); }
                prev_u = u; prev_it = it; next_check = it + iv;
                if u < best_u { best_u = u; best_it = it; best.copy_from_slice(x); if u == 0 { break; } }
                else if it - best_it >= p.stall { break; }
                if best_u <= p.stop_u { break; }
            }
        }
    }
    st.sp_it += it; st.sp_u = best_u; best
}

pub fn solve_large_t4(ch: &Challenge, save: &dyn Fn(&Solution) -> Result<()>) -> Result<C27Status> {
    let mut inst = match c27_build::<3>(ch) { Ok(i) => i, Err(s) => return Ok(s) };
    let p = P::for_instance(ch.num_variables, ch.clauses.len());
    let seed = u64::from_le_bytes(ch.seed[..8].try_into().unwrap());
    let mut rng = Rng64::seed_from_u64(seed);
    let mut st = Stats::default();
    let ls = c25_make_ls(&inst, true);
    let mut work = C25SpWork::new(&inst);
    for a in 0..p.attempts {
        st.attempts = a + 1;
        let mut x = m128_spr_clean::<3>(&inst, &p, &mut rng, &mut st, &ls, &mut work);
        for v in inst.nv..inst.nvx { x[v] = 0; }
        if st.sp_u != 0 { c25_finish_occ(&mut inst); }
        let ok = if st.sp_u == 0 { true } else { sls::<u32>(&inst, &p, &mut x, &mut rng, &mut st) };
        if ok && unsat_count(&inst, &x) == 0 {
            let sol = Solution { variables: x[..inst.nv].iter().map(|&v| v == 1).collect() };
            save(&sol)?;
            return Ok(C27Status::Solved);
        }
    }
    Ok(C27Status::Unsolved)
}

pub fn solve_large_t5(ch: &Challenge, save: &dyn Fn(&Solution) -> Result<()>) -> Result<C27Status> {
    let mut inst = match c27_build::<2>(ch) { Ok(i) => i, Err(s) => return Ok(s) };
    let mut base_p = P::for_instance(ch.num_variables, ch.clauses.len());
    base_p.stall = 15;
    let mut fast_p = base_p.clone();
    fast_p.check = 4;
    fast_p.refresh = 1000;
    fast_p.g0 = 0.08;
    fast_p.rate = 0.0011;
    fast_p.stop_u = 120;
    let seed = u64::from_le_bytes(ch.seed[..8].try_into().unwrap());
    let mut rng = Rng64::seed_from_u64(seed);
    let mut st = Stats::default();
    let ls = c25_make_ls(&inst, true);
    let mut work = C25SpWork::new(&inst);
    for a in 0..base_p.attempts {
        st.attempts = a + 1;
        let p = if a == 0 { &fast_p } else { &base_p };
        let mut x = m128_spr_reg::<2, false>(&inst, p, &mut rng, &mut st, &ls, &mut work);
        for v in inst.nv..inst.nvx { x[v] = 0; }
        if st.sp_u != 0 { c25_finish_occ(&mut inst); }
        let ok = if st.sp_u == 0 { true } else { sls::<u32>(&inst, p, &mut x, &mut rng, &mut st) };
        if ok && unsat_count(&inst, &x) == 0 {
            let sol = Solution { variables: x[..inst.nv].iter().map(|&v| v == 1).collect() };
            save(&sol)?;
            return Ok(C27Status::Solved);
        }
    }
    Ok(C27Status::Unsolved)
}
