// Deterministic failure-only SP-BCP probe. Parameters are pre-registered.
mod cdcl {
// Self-contained watched-literal SAT engine. Literals encode (variable<<1)|truth.
// Every UNSAT conclusion is checked again by the separate RUP/pure-step replay.
#[derive(Clone,Debug)]pub struct Step {pub pure:bool,pub clause:Vec<u32>}
#[derive(Clone,Debug)]pub enum Answer {Sat(Vec<bool>),Unsat,Unknown}
#[derive(Clone)]pub struct Sat {
 pub n:usize,pub cs:Vec<Vec<u32>>,w:Vec<Vec<usize>>,pub x:Vec<i8>,lev:Vec<usize>,why:Vec<Option<usize>>,pub trail:Vec<u32>,pub(super) limits:Vec<usize>,q:usize,
 activity:Vec<f64>,inc:f64,phase:Vec<bool>,pub conflicts:u64,pub decisions:u64,pub ops:u64,pub max_ops:u64,pub exhausted:bool,pub root_conflict:bool,pub trace:Vec<Step>,pub probing:u64,pub forced:u64,pub common:u64,
}
pub fn normalize(raw:&[Vec<i32>])->Vec<Vec<u32>> {
 let mut out=Vec::new();for c in raw {let mut a:Vec<u32>=c.iter().map(|&l|((l.unsigned_abs()-1)<<1)|(l>0)as u32).collect();a.sort_unstable();a.dedup();if a.windows(2).any(|p|p[0]^p[1]==1){continue;}out.push(a);}out
}
impl Sat {
 pub fn new(n:usize,cs:Vec<Vec<u32>>)->Self {
  let mut s=Self{n,cs:Vec::new(),w:vec![Vec::new();2*n],x:vec![-1;n],lev:vec![0;n],why:vec![None;n],trail:Vec::new(),limits:Vec::new(),q:0,activity:vec![0.;n],inc:1.,phase:vec![false;n],conflicts:0,decisions:0,ops:0,max_ops:u64::MAX,exhausted:false,root_conflict:false,trace:Vec::new(),probing:0,forced:0,common:0};
  for c in cs {for &l in &c{s.activity[(l>>1)as usize]+=1.;}s.add(c);}s
 }
 #[inline]pub fn val(&self,l:u32)->i8{let a=self.x[(l>>1)as usize];if a<0{-1}else{(a==(l&1)as i8)as i8}}
 pub fn enqueue(&mut self,l:u32,reason:Option<usize>)->bool {
  let v=(l>>1)as usize;if self.x[v]>=0{return self.val(l)==1;}self.x[v]=(l&1)as i8;self.lev[v]=self.limits.len();self.why[v]=reason;self.phase[v]=l&1!=0;self.trail.push(l);true
 }
 pub fn add(&mut self,c:Vec<u32>)->usize {
  let id=self.cs.len();match c.len(){0=>self.root_conflict=true,1=>{if !self.enqueue(c[0],Some(id)){self.root_conflict=true;}},_=>{self.w[c[0]as usize].push(id);self.w[c[1]as usize].push(id);}}self.cs.push(c);id
 }
 pub fn propagate(&mut self)->Option<usize> {
  while self.q<self.trail.len(){let f=(self.trail[self.q]^1)as usize;self.q+=1;let mut ws=self.w[f].split_off(0);let mut i=0;
   while i<ws.len(){self.ops+=1;if self.ops>self.max_ops{self.exhausted=true;self.w[f]=ws;return None;}let id=ws[i];
    if self.cs[id][0]==f as u32{self.cs[id].swap(0,1);}debug_assert_eq!(self.cs[id][1],f as u32);let other=self.cs[id][0];
    if self.val(other)==1{i+=1;continue;}
    let mut found=None;for j in 2..self.cs[id].len(){self.ops+=1;if self.val(self.cs[id][j])!=0{found=Some(j);break;}}
    if let Some(j)=found {self.cs[id].swap(1,j);self.w[self.cs[id][1]as usize].push(id);ws.swap_remove(i);}
    else {if self.val(other)==0{self.w[f]=ws;return Some(id);}if !self.enqueue(other,Some(id)){self.w[f]=ws;return Some(id);}i+=1;}
   }self.w[f]=ws;
  }None
 }
 pub fn backtrack(&mut self,level:usize){if self.limits.len()<=level{return;}let cut=self.limits[level];for &l in &self.trail[cut..]{let v=(l>>1)as usize;self.x[v]=-1;self.lev[v]=0;self.why[v]=None;}self.trail.truncate(cut);self.limits.truncate(level);self.q=self.q.min(cut);}
 pub fn assume(&mut self,l:u32)->bool{self.limits.push(self.trail.len());self.enqueue(l,None)}
 pub fn set_phases(&mut self,p:&[bool]){assert_eq!(p.len(),self.n);self.phase.copy_from_slice(p);}
 pub fn root_propagate(&mut self)->bool{if self.root_conflict{return false;}if self.propagate().is_some(){self.root_conflict=true;false}else{!self.exhausted}}
 fn proved_add(&mut self,c:Vec<u32>,pure:bool){self.trace.push(Step{pure,clause:c.clone()});self.add(c);}
 pub fn simplify(&mut self,failed:bool)->bool {
  if !self.root_propagate(){return false;}
  loop {let mut signs=vec![0u8;self.n];for c in &self.cs{if c.iter().any(|&l|self.val(l)==1){continue;}for &l in c{if self.val(l)<0{signs[(l>>1)as usize]|=1<<(l&1);}}}
   let mut changed=false;for(v,&mask)in signs.iter().enumerate(){if self.x[v]<0&&(mask==1||mask==2){self.proved_add(vec![2*v as u32+(mask==2)as u32],true);changed=true;}}
   if !self.root_propagate(){return false;}if !changed{break;}
  }
  if !failed{return true;}
  let mut mark=vec![false;2*self.n];
  for v in 0..self.n {if self.x[v]>=0{continue;}self.probing+=1;let root=self.trail.len();let p=2*v as u32+1;
   self.assume(p);let a=self.propagate().is_some();let aa=self.trail[root..].to_vec();self.backtrack(0);if self.exhausted{return false;}
   self.assume(p^1);let b=self.propagate().is_some();let bb=self.trail[root..].to_vec();self.backtrack(0);if self.exhausted{return false;}
   if a&&b{self.proved_add(vec![p^1],false);self.proved_add(vec![p],false);self.root_conflict=true;return false;}
   if a||b{self.proved_add(vec![if a{p^1}else{p}],false);self.forced+=1;}
   else {for &l in &aa{if (l>>1)as usize!=v{mark[l as usize]=true;}}
    for &l in &bb{if (l>>1)as usize!=v&&mark[l as usize]{self.proved_add(vec![p^1,l],false);self.proved_add(vec![p,l],false);self.proved_add(vec![l],false);self.common+=1;}}
    for l in aa{mark[l as usize]=false;}
   }
   if !self.root_propagate(){return false;}
  }true
 }
 fn analyze(&mut self,conflict:usize)->(Vec<u32>,usize){
  let mut out=vec![0];let mut seen=vec![false;self.n];let mut paths=0usize;let mut id=conflict;let mut index=self.trail.len();let mut previous=None;
  loop {let lits=self.cs[id].clone();for l in lits{let v=(l>>1)as usize;if previous==Some(v)||seen[v]||self.lev[v]==0{continue;}seen[v]=true;self.activity[v]+=self.inc;if self.lev[v]==self.limits.len(){paths+=1;}else{out.push(l);}}
   let p=loop{index-=1;let p=self.trail[index];if seen[(p>>1)as usize]{break p;}};let v=(p>>1)as usize;seen[v]=false;paths-=1;
   if paths==0{out[0]=p^1;break;}id=self.why[v].expect("non-UIP node has an implication reason");previous=Some(v);
  }
  let mut level=0;let mut best=1;for j in 1..out.len(){let l=self.lev[(out[j]>>1)as usize];if l>level{level=l;best=j;}}if out.len()>1{out.swap(1,best);}self.inc/=0.95;
  if self.inc>1e100{for v in &mut self.activity{*v*=1e-100;}self.inc*=1e-100;}(out,level)
 }
 pub fn solve(&mut self,max_conflicts:u64,max_ops:u64)->Answer {
  self.max_ops=self.ops.saturating_add(max_ops);self.exhausted=false;if !self.root_propagate(){return if self.root_conflict{Answer::Unsat}else{Answer::Unknown};}
  let start=self.conflicts;let mut restart_idx=1;let mut next_restart=64*luby(restart_idx);let mut since=0;
  loop {if let Some(c)=self.propagate(){self.conflicts+=1;since+=1;if self.limits.is_empty(){self.root_conflict=true;return Answer::Unsat;}
    let(learned,to)=self.analyze(c);self.backtrack(to);let l=learned[0];self.trace.push(Step{pure:false,clause:learned.clone()});let id=self.add(learned);if !self.enqueue(l,Some(id)){self.root_conflict=true;return Answer::Unsat;}
    if self.conflicts-start>=max_conflicts{return Answer::Unknown;}
    if since>=next_restart{self.backtrack(0);restart_idx+=1;next_restart=64*luby(restart_idx);since=0;}
   }else{
    if self.exhausted{return Answer::Unknown;}let mut chosen=None;let mut score=f64::NEG_INFINITY;for v in 0..self.n{if self.x[v]<0&&self.activity[v]>score{score=self.activity[v];chosen=Some(v);}}
    let Some(v)=chosen else{return Answer::Sat(self.x.iter().map(|&x|x==1).collect());};self.decisions+=1;if self.decisions>2_000_000{return Answer::Unknown;}self.assume(2*v as u32+self.phase[v]as u32);
   }
  }
 }
}
fn luby(mut i:u64)->u64{let mut k=1;while (1u64<<k)-1<i{k+=1;}if i==(1u64<<k)-1{return 1u64<<(k-1);}i=i-(1u64<<(k-1))+1;luby(i)}
pub fn verify_raw(raw:&[Vec<i32>],x:&[bool])->bool{raw.iter().all(|c|c.iter().any(|&l|x.get(l.unsigned_abs()as usize-1).copied()==Some(l>0)))}
// Independent proof replay: root pure choices must be genuinely pure; every
// other learned clause is checked by negation + watched BCP, without CDCL.
pub fn replay(n:usize,raw:&[Vec<i32>],steps:&[Step])->bool{
 let mut s=Sat::new(n,normalize(raw));if !s.root_propagate(){return s.root_conflict;}
 for step in steps{
  if step.pure{if step.clause.len()!=1{return false;}let l=step.clause[0];let v=(l>>1)as usize;
   if s.x[v]>=0{return false;}if s.cs.iter().any(|c|!c.iter().any(|&q|s.val(q)==1)&&c.contains(&(l^1))){return false;}
  }else{let mut conflict=false;s.limits.push(s.trail.len());for &l in &step.clause{if !s.enqueue(l^1,None){conflict=true;break;}}if !conflict{conflict=s.propagate().is_some();}s.backtrack(0);if !conflict{return false;}}
  s.add(step.clause.clone());if !s.root_propagate(){return s.root_conflict;}
 }false
}

}
use super::tekinon;
use rand::{RngCore,SeedableRng};
use tig_challenges::satisfiability::Challenge;
#[derive(Clone,Debug)]pub struct Params{
 pub trajectories:usize,pub init_iters:usize,pub step_iters:usize,pub batch:usize,pub fine_batch:usize,pub residual:usize,pub mid_probe_vars:usize,pub harvest_max_vars:usize,pub mid_sls:u64,pub mixed:bool,pub damp:f32,pub eps:f32,pub rounds:usize,
 pub max_total_updates:u64,pub cdcl_per_core:u64,pub cdcl_ops:u64,pub sls_per_core:u64,pub max_total_cdcl:u64,pub max_total_sls:u64,
}
impl Params{
 pub fn arm(track:usize,alternate:bool)->Self{
  let mut p=Self{trajectories:6,init_iters:72,step_iters:22,batch:125,fine_batch:75,residual:1650,mid_probe_vars:3000,harvest_max_vars:3600,mid_sls:4_500_000,mixed:true,damp:0.05,eps:1e-5,rounds:160,max_total_updates:52_000_000,cdcl_per_core:2500,cdcl_ops:8_000_000,sls_per_core:5_500_000,max_total_cdcl:10000,max_total_sls:32_000_000};
  match(track,alternate){
   (2,false)=>{},(2,true)=>{p.trajectories=8;p.max_total_updates=68_000_000;p.max_total_cdcl=12500;p.max_total_sls=42_000_000;},
   (3,false)|(3,true)=>{p.trajectories=if alternate{6}else{8};p.init_iters=76;p.step_iters=24;p.batch=185;p.fine_batch=100;p.residual=2200;p.mid_probe_vars=4000;p.harvest_max_vars=4800;p.mid_sls=5_000_000;p.cdcl_per_core=3000;p.cdcl_ops=10_000_000;p.sls_per_core=6_500_000;p.max_total_updates=if alternate{75_000_000}else{96_000_000};p.max_total_cdcl=if alternate{12000}else{16000};p.max_total_sls=if alternate{40_000_000}else{52_000_000};},_=>panic!("unsupported track")
  }p
 }
}
#[derive(Default,Clone,Debug)]pub struct Trajectory{
 pub seed:u64,pub rounds:usize,pub iterations:usize,pub updates:u64,pub assigned:usize,pub free_vars:usize,pub min_free:usize,pub closer_calls:usize,pub mid_probes:usize,pub rollbacks:usize,pub cdcl_conflicts:u64,pub sls_flips:u64,pub outcome:&'static str,pub g0:f32,pub full_scans:usize,
}
#[derive(Default,Clone,Debug)]pub struct DeepAttempt{pub seed:u64,pub flips:u64,pub end_unsat:usize}
#[derive(Default,Clone,Debug)]pub struct Stats{
 pub trajectories:Vec<Trajectory>,pub sp_trajectories:usize,pub rounds:usize,pub iterations:usize,pub updates:u64,pub full_scans:usize,pub bcp_conflicts:usize,pub closer_calls:usize,pub mid_probes:usize,pub rollbacks:usize,pub max_closer_vars:usize,pub cdcl_conflicts:u64,pub sls_flips:u64,pub min_unsat:usize,pub deep:Vec<DeepAttempt>,pub deep_flips:u64,pub winning_method:Option<&'static str>,
}
pub fn mix(mut z:u64)->u64{z=z.wrapping_add(0x9e3779b97f4a7c15);z=(z^(z>>30)).wrapping_mul(0xbf58476d1ce4e5b9);z=(z^(z>>27)).wrapping_mul(0x94d049bb133111eb);z^(z>>31)}
pub fn seed(ch:&Challenge)->u64{mix(u64::from_le_bytes(ch.seed[..8].try_into().unwrap())^0x5350424350524f42)}
fn trajectory_seed(base:u64,index:usize)->u64{if index==0{base}else{mix(base^(index as u64).wrapping_mul(0x9e3779b97f4a7c15))}}
#[inline]pub fn cavity(same:f32,opposite:f32,own_om:f32)->f32{let a=(1.-opposite)*same;a/(a+opposite*own_om).max(1e-30)}
pub fn raw_unsat(ch:&Challenge,x:&[bool])->usize{ch.clauses.iter().filter(|c|!c.iter().any(|&l|x[l.unsigned_abs()as usize-1]==(l>0))).count()}
pub struct Field{pub om:Vec<f32>,hp:Vec<f32>,hm:Vec<f32>,pub bias:Vec<(f32,f32)>,pub active:Vec<bool>,pub max_delta:f32,pub max_warning:f32,pub converged:bool}
impl Field{
 pub fn new(n:usize,m:usize,r:&mut tekinon::PortableRng64)->Self{Self{om:(0..3*m).map(|_|0.2+0.7*((r.next_u64()>>40)as f32)*(1./16777216.)).collect(),hp:vec![0.;n],hm:vec![0.;n],bias:vec![(0.,0.);n],active:vec![false;n],max_delta:1.,max_warning:0.,converged:false}}
 pub fn iterate(&mut self,ch:&Challenge,s:&cdcl::Sat,p:&Params,left:&mut u64,iters:usize,g0:f32,rate:f32,tolerance:f32,reserve_rounds:usize)->usize{
  let mut active:Vec<([u32;3],[usize;3],usize)>=Vec::new();self.active.fill(false);
  for(ci,c)in ch.clauses.iter().enumerate(){let mut ls=[0;3];let mut es=[0;3];let mut len=0;let mut sat=false;
   for(q,&l)in c.iter().enumerate(){let e=((l.unsigned_abs()-1)<<1)|(l>0)as u32;if s.val(e)==1{sat=true;break;}if s.val(e)<0&&!ls[..len].contains(&e){if ls[..len].contains(&(e^1)){sat=true;break;}ls[len]=e;es[len]=3*ci+q;len+=1;}}
   if !sat&&len>=2{for &l in &ls[..len]{self.active[(l>>1)as usize]=true;}active.push((ls,es,len));}
  }
  // A warm round may use up to step_iters. Pace that maximum so one round
  // cannot consume the work reserved for the remaining decimation depth.
  let iters=if reserve_rounds>0&&!active.is_empty(){iters.min(((*left/reserve_rounds as u64)/active.len()as u64).max(1)as usize)}else{iters};
  let mut pr=vec![1f32;2*s.n];let mut done=0;self.converged=false;
  for it in 0..iters{if *left<active.len()as u64{break;}*left-=active.len()as u64;done+=1;
   for v in 0..s.n{pr[2*v]=1.-self.hm[v];pr[2*v+1]=1.-self.hp[v];}
   for(ls,es,len)in &active{for q in 0..*len{pr[ls[q]as usize]*=self.om[es[q]];}}
   let mut delta=0f32;let mut warning=0f32;
   for(ls,es,len)in &active{let mut r=[1f32;3];for q in 0..*len{let l=ls[q]as usize;r[q]=cavity(pr[l],pr[l^1],self.om[es[q]]);}
    for q in 0..*len{let eta=if *len==2{r[1-q]}else{match q{0=>r[1]*r[2],1=>r[0]*r[2],_=>r[0]*r[1]}};let old=self.om[es[q]];let next=(p.damp*old+(1.-p.damp)*(1.-eta)).clamp(1e-6,1.);self.om[es[q]]=next;pr[ls[q]as usize]*=next/old;delta=delta.max((next-old).abs());warning=warning.max(1.-next);}
   }
   let gamma=(g0+rate*(it+1)as f32).min(0.45);
   for v in 0..s.n{if s.x[v]>=0{continue;}let(pm,pp)=(pr[2*v],pr[2*v+1]);let a=(1.-pp)*pm;let b=(1.-pm)*pp;let inv=1./(a+b+pp*pm).max(1e-30);let(wp,wm)=(a*inv,b*inv);self.bias[v]=(wp,wm);self.hp[v]=0.9*self.hp[v]+0.1*gamma*wp;self.hm[v]=0.9*self.hm[v]+0.1*gamma*wm;}
   self.max_delta=delta;self.max_warning=warning;self.converged=delta<tolerance;if self.converged{break;}
  }done
 }
 pub fn assignment(&self,s:&cdcl::Sat)->Vec<bool>{(0..s.n).map(|v|if s.x[v]>=0{s.x[v]==1}else{self.bias[v].0>self.bias[v].1}).collect()}
 pub fn ranked(&self,s:&cdcl::Sat)->Vec<usize>{let mut vars:Vec<_>=(0..s.n).filter(|&v|s.x[v]<0&&self.active[v]).collect();vars.sort_unstable_by(|&a,&b|{let aa=(self.bias[a].0-self.bias[a].1).abs();let bb=(self.bias[b].0-self.bias[b].1).abs();bb.total_cmp(&aa).then(a.cmp(&b))});vars}
}
#[derive(Default)]struct CoreStats{cdcl:u64,sls:u64,vars:usize,method:Option<&'static str>}
fn closer(ch:&Challenge,s:&cdcl::Sat,field:&Field,p:&Params,rng:&mut tekinon::PortableRng64,cdcl_cap:u64,sls_cap:u64)->(Option<Vec<bool>>,CoreStats){
 let mut st=CoreStats::default();let mut used=vec![false;s.n];let mut raw=Vec::new();for c in &s.cs{if c.iter().any(|&l|s.val(l)==1){continue;}let c:Vec<_>=c.iter().copied().filter(|&l|s.val(l)<0).collect();if c.is_empty(){return(None,st);}for &l in &c{used[(l>>1)as usize]=true;}raw.push(c);}
 let vars:Vec<_>=(0..s.n).filter(|&v|used[v]).collect();st.vars=vars.len();assert!(vars.len()<=p.harvest_max_vars,"unreduced closer forbidden");let mut map=vec![usize::MAX;s.n];for(i,&v)in vars.iter().enumerate(){map[v]=i;}
 let clauses:Vec<Vec<u32>>=raw.iter().map(|c|c.iter().map(|&l|(2*map[(l>>1)as usize])as u32+(l&1)).collect()).collect();
 let reconstruct=|y:&[bool]|{let mut x=field.assignment(s);for(i,&v)in vars.iter().enumerate(){x[v]=y[i];}x};
 if vars.is_empty(){let x=reconstruct(&[]);return(cdcl::verify_raw(&ch.clauses,&x).then_some(x),st);}
 if cdcl_cap>0{let mut solver=cdcl::Sat::new(vars.len(),clauses.clone());solver.set_phases(&vars.iter().map(|&v|field.bias[v].0>field.bias[v].1).collect::<Vec<_>>());let answer=solver.solve(cdcl_cap,p.cdcl_ops);st.cdcl=solver.conflicts;
  match answer{cdcl::Answer::Sat(y)=>{let x=reconstruct(&y);if cdcl::verify_raw(&ch.clauses,&x){st.method=Some("residual_cdcl");return(Some(x),st);}},cdcl::Answer::Unsat=>return(None,st),cdcl::Answer::Unknown=>{}}
 }
 if sls_cap==0{return(None,st);}let mut cs=Vec::new();for c in &clauses{let mut a:Vec<i32>=c.iter().map(|&l|{let v=(l>>1)as i32+1;if l&1!=0{v}else{-v}}).collect();while a.len()<3{a.push(a[0]);}cs.push(a);}
 let reduced=Challenge{seed:ch.seed,num_variables:vars.len(),clauses:cs};let inst=tekinon::build(&reduced);let mut pp=tekinon::P::for_instance(vars.len(),reduced.clauses.len());pp.sp=false;pp.max_flips=sls_cap;pp.giveup.clear();let mut rr=tekinon::Rng64::seed_from_u64(rng.next_u64());let mut xx=vec![0;inst.nvx];for(i,&v)in vars.iter().enumerate(){xx[i]=(field.bias[v].0>field.bias[v].1)as u8;}let mut stats=tekinon::Stats::default();let ok=tekinon::sls::<u8>(&inst,&pp,&mut xx,&mut rr,&mut stats);st.sls=stats.flips;
 let x=reconstruct(&xx[..vars.len()].iter().map(|&v|v==1).collect::<Vec<_>>());if ok&&cdcl::verify_raw(&ch.clauses,&x){st.method=Some("residual_sls");(Some(x),st)}else{(None,st)}
}
// A speculative batch never latches root_conflict. Watch permutations may
// survive rollback, but all assignments/reasons from the batch are undone.
fn batch_or_rollback(s:&mut cdcl::Sat,ranked:&[usize],field:&Field,batch:usize)->bool{
 let level=s.limits.len();s.limits.push(s.trail.len());
 let mut conflict=false;
 for &v in ranked.iter().take(batch){if s.x[v]<0&&!s.enqueue(2*v as u32+(field.bias[v].0>field.bias[v].1)as u32,None){conflict=true;break;}}
 conflict|=s.propagate().is_some();
 if conflict||s.exhausted{s.backtrack(level);s.exhausted=false;assert!(!s.root_conflict);return false;}true
}
fn harvest(ch:&Challenge,s:&cdcl::Sat,f:&Field,p:&Params,rng:&mut tekinon::PortableRng64,st:&mut Stats,tr:&mut Trajectory,mid:bool,local_cdcl:u64,local_sls:u64)->Option<Vec<bool>>{
 let cc=if mid{0}else{p.cdcl_per_core.min(local_cdcl.saturating_sub(tr.cdcl_conflicts)).min(p.max_total_cdcl-st.cdcl_conflicts)};
 let sc=(if mid{p.mid_sls}else{p.sls_per_core}).min(local_sls.saturating_sub(tr.sls_flips)).min(p.max_total_sls-st.sls_flips);
 if cc==0&&sc==0{return None;}
 let(x,core)=closer(ch,s,f,p,rng,cc,sc);tr.closer_calls+=1;tr.cdcl_conflicts+=core.cdcl;tr.sls_flips+=core.sls;tr.mid_probes+=mid as usize;
 st.closer_calls+=1;st.cdcl_conflicts+=core.cdcl;st.sls_flips+=core.sls;st.mid_probes+=mid as usize;st.max_closer_vars=st.max_closer_vars.max(core.vars);
 if x.is_some(){tr.outcome=core.method.unwrap_or("reduced_assignment");st.winning_method=Some(tr.outcome);}x
}
pub fn probe(ch:&Challenge,p:&Params,base:u64)->(Option<Vec<bool>>,Stats){
 let mut st=Stats{min_unsat:usize::MAX,..Stats::default()};
 for t in 0..p.trajectories{
  let remaining=(p.trajectories-t)as u64;let mut left=(p.max_total_updates-st.updates)/remaining;
  let local_cdcl=(p.max_total_cdcl-st.cdcl_conflicts)/remaining;let local_sls=(p.max_total_sls-st.sls_flips)/remaining;
  let mut tr=Trajectory{seed:trajectory_seed(base,t),free_vars:ch.num_variables,min_free:ch.num_variables,outcome:"round_limit",g0:if p.mixed&&t%2==1{0.03}else{0.},..Trajectory::default()};
  let mut rng=tekinon::PortableRng64::seed_from_u64(tr.seed);let mut s=cdcl::Sat::new(ch.num_variables,cdcl::normalize(&ch.clauses));if !s.simplify(false){tr.outcome="root_conflict";st.trajectories.push(tr);break;}
  let mut f=Field::new(s.n,ch.clauses.len(),&mut rng);let mut found=None;let mut mid_done=false;
  for round in 0..p.rounds{
   let batch=if tr.free_vars<=2*p.residual{p.fine_batch}else{p.batch};let reserve=if round==0{0}else{tr.free_vars.saturating_sub(p.residual).div_ceil(batch.max(1))+1};
   let before=left;let it=f.iterate(ch,&s,p,&mut left,if round==0{p.init_iters}else{p.step_iters},tr.g0,if tr.g0==0.{0.}else{0.001},if round==0{1e-3}else{1.5e-3},reserve);
   if it==0{tr.outcome="sp_budget";break;}tr.rounds+=1;tr.iterations+=it;tr.updates+=before-left;
   let x=f.assignment(&s);let unsat=raw_unsat(ch,&x);tr.full_scans+=1;st.min_unsat=st.min_unsat.min(unsat);
   let ranked=f.ranked(&s);tr.free_vars=ranked.len();tr.min_free=tr.min_free.min(ranked.len());tr.assigned=s.trail.len();
   if unsat==0{tr.outcome="sp_assignment";st.winning_method=Some(tr.outcome);found=Some(x);break;}
   if ranked.len()<=p.residual{found=harvest(ch,&s,&f,p,&mut rng,&mut st,&mut tr,false,local_cdcl,local_sls);if found.is_none(){tr.outcome="deep_core_unsolved";}break;}
   if !mid_done&&ranked.len()<=p.mid_probe_vars{mid_done=true;found=harvest(ch,&s,&f,p,&mut rng,&mut st,&mut tr,true,local_cdcl,local_sls);if found.is_some(){break;}}
   if ranked.first().map_or(true,|&v|(f.bias[v].0-f.bias[v].1).abs()<p.eps){tr.outcome="paramagnetic_unreduced";break;}
   let batch=if ranked.len()<=2*p.residual{p.fine_batch}else{p.batch};
   if !batch_or_rollback(&mut s,&ranked,&f,batch){
    st.bcp_conflicts+=1;tr.outcome="bcp_conflict_unharvested";
    if ranked.len()<=p.harvest_max_vars{tr.rollbacks+=1;st.rollbacks+=1;found=harvest(ch,&s,&f,p,&mut rng,&mut st,&mut tr,false,local_cdcl,local_sls);if found.is_none(){tr.outcome="preconflict_core_unsolved";}}
    break;
   }
  }
  st.sp_trajectories+=(tr.iterations>0)as usize;st.rounds+=tr.rounds;st.iterations+=tr.iterations;st.updates+=tr.updates;st.full_scans+=tr.full_scans;st.trajectories.push(tr);
  if let Some(x)=found{assert!(cdcl::verify_raw(&ch.clauses,&x));return(Some(x),st);}
 }(None,st)
}
