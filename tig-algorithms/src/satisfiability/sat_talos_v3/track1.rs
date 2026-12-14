// sat_tailwalk_v8 derivative/composite source; constituent origins and retained copyrights are listed in README.md.
mod donor_kernel {
// Adapted from c001_a125 / sat_exact by ChervovNikita; upstream helper attribution is retained in README.md.
// Exact union of R21, R22 and R23 shared helpers.
pub(crate) mod clause_order {
// Search reads only variable IDs after exact break caching. Literal signs stay
// in the immutable preprocessing arrays used for initialization/reinitialization.
// The mutable permutation of each clause is represented by three 17-bit IDs and
// a two-bit length. Every baseline swap is mirrored, including across restarts.
pub(crate) struct ClauseOrder { words:Vec<u64> }
impl ClauseOrder {
    pub(crate) fn new(cl:&[i32],co:&[u32])->Self {
        let mut words=Vec::with_capacity(co.len()-1);
        for c in 0..co.len()-1 {
            let lits=&cl[co[c] as usize..co[c+1] as usize];
            assert!(!lits.is_empty() && lits.len()<=3);
            let mut w=(lits.len() as u64)<<51;
            for (j,&l) in lits.iter().enumerate() {
                let v=(l.abs()-1) as u64;
                assert!(v<(1<<17));
                w |= v<<(17*j);
            }
            words.push(w);
        }
        Self{words}
    }
    #[inline(always)] pub(crate) unsafe fn variables(&self,c:usize)->[usize;3] {
        let w=*self.words.get_unchecked(c);
        [(w&131071)as usize,((w>>17)&131071)as usize,((w>>34)&131071)as usize]
    }
    // A two-member zero set needs only the original random parity. A
    // singleton is fixed. For all three zero candidates, the ordinal is exactly
    // the random%3 value ALREADY computed for this clause's first-literal swap.
    #[inline(always)] pub(crate) fn choose_zero_rank(v:[usize;3],mask:usize,random:usize,rank:usize)->usize{
        let shift=(mask<<2)|((random&1)<<1);
        let table=((160056576u32>>shift)&3)as usize;
        let k=if mask==7{rank}else{table};
        if k==0{v[0]}else if k==1{v[1]}else{v[2]}
    }
    #[inline(always)] pub(crate) unsafe fn choose_zero(v:[usize;3],mask:usize,random:usize)->usize {
        const COUNTS:[usize;8]=[0,1,1,2,1,2,2,3];
        const ORDER:[[usize;3];8]=[[0,0,0],[0,0,0],[1,0,0],[0,1,0],[2,0,0],[0,2,0],[1,2,0],[0,1,2]];
        let count=*COUNTS.get_unchecked(mask);
        let k=super::exact_div::clause_rem(random,count);
        *v.get_unchecked(*ORDER.get_unchecked(mask).get_unchecked(k))
    }
    #[inline(always)] pub(crate) unsafe fn len_bounded(&self,c:usize)->usize {
        ((*self.words.get_unchecked(c)>>51)&3) as usize
    }
    #[inline(always)] pub(crate) unsafe fn len(&self,c:usize)->usize {
        (*self.words.get_unchecked(c)>>51) as usize
    }
    // Synthetic positive literal: only abs(lit)-1 is observed in the hot search.
    #[inline(always)] pub(crate) unsafe fn lit(&self,c:usize,j:usize)->i32 {
        (((*self.words.get_unchecked(c)>>(17*j))&((1<<17)-1)) as i32)+1
    }
    #[inline(always)] pub(crate) unsafe fn swap(&mut self,c:usize,a:usize,b:usize) {
        let w=self.words.get_unchecked_mut(c);
        let d=((*w>>(17*a))^(*w>>(17*b)))&((1<<17)-1);
        *w ^= (d<<(17*a))|(d<<(17*b));
    }
}











}
pub(crate) mod compact_ranges {
// One word holds the start and both signed counts when each fits u16.
// COMPACT is selected only under the existing <=255 degree guard. The general
// representation retains two full u32 start/length words for every other case.
pub(crate) struct CompactRanges<const COMPACT:bool>{data:Vec<u64>}
impl<const COMPACT:bool> CompactRanges<COMPACT>{
 pub(crate) fn new(off:&[u32],mid:&[u32])->Self{
  let mut data=Vec::with_capacity(mid.len()*if COMPACT{1}else{2});
  for v in 0..mid.len(){
   let p=mid[v]-off[v];let n=off[v+1]-mid[v];
   if COMPACT{assert!(p<=65535&&n<=65535);data.push((off[v]as u64)|((p as u64)<<32)|((n as u64)<<48));}
   else{data.push((off[v]as u64)|((p as u64)<<32));data.push((mid[v]as u64)|((n as u64)<<32));}
  }Self{data}
 }
 #[inline(always)]pub(crate) unsafe fn of(&self,code:usize)->(usize,usize,usize,usize){
  if COMPACT{
   let w=*self.data.get_unchecked(code>>1);let start=w as u32 as usize;let mid=start+(((w>>32)&65535)as usize);let end=mid+((w>>48)as usize);
   if code&1==0{(start,mid,mid,end)}else{(mid,end,start,mid)}
  }else{
   let a=*self.data.get_unchecked(code);let b=*self.data.get_unchecked(code^1);let i=a as u32 as usize;let j=b as u32 as usize;
   (i,i+(a>>32)as usize,j,j+(b>>32)as usize)
  }
 }
}











}
pub(crate) mod exact_coin {
use rand::Rng;
// Standard<f64> consumes one u64 and returns its upper 53 bits times 2^-53.
// sample<p iff raw_word <= (ceil(p*2^53)<<11)-1. Handle empty/full intervals
// explicitly, and consume the same word even when the event is impossible.
pub(crate) struct ExactCoin {last:u64,enabled:bool}
impl ExactCoin {
 pub(crate) fn new(p:f64)->Self {
  if !(p>0.0){return Self{last:0,enabled:false};}
  if p>=1.0{return Self{last:u64::MAX,enabled:true};}
  let k=(p*9007199254740992.0).ceil()as u64;
  Self{last:(((k as u128)<<11)-1)as u64,enabled:true}
 }
 #[inline(always)]pub(crate) fn draw<R:Rng+?Sized>(&self,rng:&mut R)->bool{
  let word=rng.gen::<u64>();self.enabled & (word<=self.last)
 }
 
}















}
pub(crate) mod exact_div {
// Let M=floor((2^64-1)/d), for ANY positive d, including d=1.
// 0 <= 2^64/d - M <= 1. Since x<2^64, floor(x*M/2^64) is at
// most ONE below floor(x/d). One correction of r=x-q*d therefore returns
// exactly x%d. Unlike floor(2^64/d), M is representable for d=1 too.
const N:usize=65536;
const fn reciprocals()->[u64;N]{
 let mut out=[0u64;N];let mut d=1;
 while d<N{out[d]=u64::MAX/(d as u64);d+=1;}out
}
static RECIPROCALS:[u64;N]=reciprocals();
#[inline(always)]pub(crate) fn rem(x:usize,d:usize)->usize{
 // One interval check admits precisely 1<=d<N, retaining divisor-zero panic.
 if d.wrapping_sub(1)<N-1{
  let m=unsafe{*RECIPROCALS.get_unchecked(d)};
  let q=(((x as u128)*(m as u128))>>64)as usize;
  let r=x-q*d;
  if r>=d{r-d}else{r}
 }else{x%d}
}
#[inline(always)]pub(crate) fn clause_rem(x:usize,d:usize)->usize{
 match d{3=>x%3,2=>x&1,1=>0,_=>x%d}
}











const fn domain32_reciprocals()->[u32;65536]{let mut a=[0u32;65536];let mut d=1;while d<65536{a[d]=u32::MAX/(d as u32);d+=1;}a}
static DOMAIN32_RECIPROCALS:[u32;65536]=domain32_reciprocals();
// Callers prove 1<=d<=retained_nc<=21335. Numerator is the ORIGINAL low32 bits.
#[inline(always)]pub(crate) unsafe fn rem32_nonzero_small(x:u32,d:usize)->usize{
 let m=*DOMAIN32_RECIPROCALS.get_unchecked(d);let q=(((x as u64)*(m as u64))>>32)as u32;
 let r=x-q*(d as u32);if r>=d as u32{(r-d as u32)as usize}else{r as usize}
}




}
pub(crate) mod large_buffer {
// Plain Vec buffers, no standard-library module paths. Every element is written at construction,
// as the original explicit zeroing did. Contents equal an explicitly
// zeroed/copied buffer, so the solver path is unchanged.
pub(crate) type LargeBuf<T>=Vec<T>;
pub(crate) fn zeros<T:Copy+Default>(len:usize)->Vec<T>{let mut buf=Vec::with_capacity(len);buf.resize(len,T::default());buf}
pub(crate) fn from_slice<T:Copy>(values:&[T])->Vec<T>{let mut buf=Vec::with_capacity(values.len());buf.extend_from_slice(values);buf}




}
pub(crate) mod paged_cache {
use super::large_buffer::LargeBuf;
// REPRESENTATION PROOF: for a set of <=3 distinct variables, two subsets
// with equal cardinality parity can differ only in 0 or 2 variables. XOR of
// two distinct IDs is nonzero, so (parity,XOR) uniquely identifies the subset.
// Let TAG=1<<BITS. Store XOR(true variable IDs) | TAG if count is EVEN,
// and XOR(true variable IDs) otherwise. Empty is exactly TAG; two true IDs
// have nonzero XOR. A flip is therefore ONE XOR by (TAG|variable), no add/sub.
// On gain OLD count is <=2; on loss NEW count is <=2. An odd state then means
// exactly one true variable, whose ID indexes live score bank0. Even states
// index a disjoint unobserved bank1. No score-address XOR or count shift needed.
// Dummy counters wrap by definition; live counts are degree-bounded and exact.
pub(crate) trait CacheOps:Sized{
 fn new(nv:usize,cl:&[i32],co:&[u32],vars:&[bool])->Self;
 fn restore_variables(&self,cl:&[i32],co:&[u32],vars:&mut[bool]);
 unsafe fn good(&self,c:usize)->u8; // SAT predicate, not the literal count
 unsafe fn breaks_of(&self,v:usize)->usize;
 unsafe fn set_break(&mut self,v:usize,n:u32);
 unsafe fn inc(&mut self,c:usize,v:usize)->u8;
 unsafe fn dec(&mut self,c:usize,v:usize)->u8;
 unsafe fn inc4(&mut self,c:[usize;4],v:usize)->[u8;4];
 unsafe fn dec4(&mut self,c:[usize;4],v:usize)->[u8;4];
 unsafe fn gain_many(&mut self,data:&[u32],v:usize)->u32;
 unsafe fn gain_collect(&mut self,data:&[u32],v:usize,out:*mut u32)->usize;
 unsafe fn lose_many(&mut self,data:&[u32],v:usize,out:*mut u32)->usize;
}
macro_rules! define_cache{($name:ident,$state:ty,$count:ty,$bits:expr)=>{
pub(crate) struct $name{states:LargeBuf<$state>,breaks:LargeBuf<$count>}
impl $name{
 pub(crate) fn new(nv:usize,cl:&[i32],co:&[u32],vars:&[bool])->Self{
  let nc=co.len()-1;assert!(nv<=1<<$bits);
  if <$count>::BITS==8{let mut degree=vec![0u32;nv];for &l in cl{degree[(l.abs()-1)as usize]+=1;}assert!(degree.iter().all(|&d|d<=255));}
  else{assert!(nc<=<$count>::MAX as usize);}
  let mut states=super::large_buffer::zeros::<$state>(nc);let mut breaks=super::large_buffer::zeros::<$count>(2<<$bits);
  for c in 0..nc{
   let mut owner=0usize;let mut n=0usize;
   for &l in &cl[co[c]as usize..co[c+1]as usize]{let v=(l.abs()-1)as usize;if vars[v]==(l>0){owner^=v;n+=1;}}
   states[c]=(owner|(((n&1)^1)<<$bits))as $state;
   if n==1{breaks[owner]+=1;}
  }
  Self{states,breaks}
 }
 pub(crate) fn restore_variables(&self,cl:&[i32],co:&[u32],vars:&mut[bool]){
  for c in 0..co.len()-1{
   let state=self.states[c]as usize;let owner=state&((1<<$bits)-1);
   let lits=&cl[co[c]as usize..co[c+1]as usize];let mut full_xor=0usize;
   for &l in lits{full_xor^=(l.abs()-1)as usize;}
   let n=if state==(1<<$bits){0}else if state&(1<<$bits)!=0{2}else if lits.len()==3 && owner==full_xor{3}else{1};
   for &l in lits{let v=(l.abs()-1)as usize;let truth=if n==0{false}else if n==lits.len(){true}else if n==1{v==owner}else{v!=(full_xor^owner)};vars[v]=truth==(l>0);}
  }
 }
 #[inline(always)]pub(crate) unsafe fn good(&self,c:usize)->u8{(*self.states.get_unchecked(c)!=(1<<$bits))as u8}
 #[inline(always)]pub(crate) unsafe fn breaks_of(&self,v:usize)->usize{*self.breaks.get_unchecked(v)as usize}
 #[inline(always)]pub(crate) unsafe fn set_break(&mut self,v:usize,n:u32){*self.breaks.get_unchecked_mut(v)=n as $count;}
 #[inline(always)]pub(crate) unsafe fn inc(&mut self,c:usize,v:usize)->u8{
  let old=*self.states.get_unchecked(c);*self.states.get_unchecked_mut(c)=old^((v as $state)|(1<<$bits));
  let p=self.breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  if old==(1<<$bits){0}else if old&(1<<$bits)==0{1}else{2}
 }
 #[inline(always)]pub(crate) unsafe fn dec(&mut self,c:usize,v:usize)->u8{
  let next=*self.states.get_unchecked(c)^((v as $state)|(1<<$bits));*self.states.get_unchecked_mut(c)=next;
  let p=self.breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  if next==(1<<$bits){1}else if next&(1<<$bits)==0{2}else{3}
 }
 #[inline(always)]pub(crate) unsafe fn inc4(&mut self,c:[usize;4],v:usize)->[u8;4]{[self.inc(c[0],v),self.inc(c[1],v),self.inc(c[2],v),self.inc(c[3],v)]}
 #[inline(always)]pub(crate) unsafe fn dec4(&mut self,c:[usize;4],v:usize)->[u8;4]{[self.dec(c[0],v),self.dec(c[1],v),self.dec(c[2],v),self.dec(c[3],v)]}
 #[inline(always)]pub(crate) unsafe fn gain_many(&mut self,data:&[u32],v:usize)->u32{
  match data.len(){
   0=>Self::gain_0(&mut self.states,&mut self.breaks,data,v),
   1=>Self::gain_1(&mut self.states,&mut self.breaks,data,v),
   2=>Self::gain_2(&mut self.states,&mut self.breaks,data,v),
   3=>Self::gain_3(&mut self.states,&mut self.breaks,data,v),
   4=>Self::gain_4(&mut self.states,&mut self.breaks,data,v),
   5=>Self::gain_5(&mut self.states,&mut self.breaks,data,v),
   6=>Self::gain_6(&mut self.states,&mut self.breaks,data,v),
   7=>Self::gain_7(&mut self.states,&mut self.breaks,data,v),
   8=>Self::gain_8(&mut self.states,&mut self.breaks,data,v),
   9=>Self::gain_9(&mut self.states,&mut self.breaks,data,v),
   10=>Self::gain_10(&mut self.states,&mut self.breaks,data,v),
   11=>Self::gain_11(&mut self.states,&mut self.breaks,data,v),
   12=>Self::gain_12(&mut self.states,&mut self.breaks,data,v),
   13=>Self::gain_13(&mut self.states,&mut self.breaks,data,v),
   14=>Self::gain_14(&mut self.states,&mut self.breaks,data,v),
   15=>Self::gain_15(&mut self.states,&mut self.breaks,data,v),
   16=>Self::gain_16(&mut self.states,&mut self.breaks,data,v),
   _=>{let code=(v as $state)|(1<<$bits);let mut n=0;for &c in data{
    let old=*self.states.get_unchecked(c as usize);let next=old^code;*self.states.get_unchecked_mut(c as usize)=next;
    let p=self.breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
    n+=(old==(1<<$bits))as u32;
   }n}
  }
 }
 #[inline(always)]unsafe fn gain_0(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize)->u32{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  n
 }
 #[inline(always)]unsafe fn gain_1(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize)->u32{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  n
 }
 #[inline(always)]unsafe fn gain_2(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize)->u32{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  n
 }
 #[inline(always)]unsafe fn gain_3(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize)->u32{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  n
 }
 #[inline(always)]unsafe fn gain_4(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize)->u32{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  n
 }
 #[inline(always)]unsafe fn gain_5(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize)->u32{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  n
 }
 #[inline(always)]unsafe fn gain_6(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize)->u32{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  n
 }
 #[inline(always)]unsafe fn gain_7(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize)->u32{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  n
 }
 #[inline(always)]unsafe fn gain_8(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize)->u32{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  n
 }
 #[inline(always)]unsafe fn gain_9(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize)->u32{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(8);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  n
 }
 #[inline(always)]unsafe fn gain_10(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize)->u32{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(8);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(9);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  n
 }
 #[inline(always)]unsafe fn gain_11(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize)->u32{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(8);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(9);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(10);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  n
 }
 #[inline(always)]unsafe fn gain_12(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize)->u32{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(8);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(9);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(10);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(11);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  n
 }
 #[inline(always)]unsafe fn gain_13(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize)->u32{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(8);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(9);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(10);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(11);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(12);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  n
 }
 #[inline(always)]unsafe fn gain_14(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize)->u32{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(8);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(9);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(10);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(11);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(12);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(13);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  n
 }
 #[inline(always)]unsafe fn gain_15(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize)->u32{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(8);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(9);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(10);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(11);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(12);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(13);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(14);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  n
 }
 #[inline(always)]unsafe fn gain_16(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize)->u32{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(8);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(9);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(10);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(11);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(12);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(13);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(14);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(15);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  n
 }
 #[inline(always)]pub(crate) unsafe fn gain_collect(&mut self,data:&[u32],v:usize,out:*mut u32)->usize{
  match data.len(){
   0=>Self::collect_0(&mut self.states,&mut self.breaks,data,v,out),
   1=>Self::collect_1(&mut self.states,&mut self.breaks,data,v,out),
   2=>Self::collect_2(&mut self.states,&mut self.breaks,data,v,out),
   3=>Self::collect_3(&mut self.states,&mut self.breaks,data,v,out),
   4=>Self::collect_4(&mut self.states,&mut self.breaks,data,v,out),
   5=>Self::collect_5(&mut self.states,&mut self.breaks,data,v,out),
   6=>Self::collect_6(&mut self.states,&mut self.breaks,data,v,out),
   7=>Self::collect_7(&mut self.states,&mut self.breaks,data,v,out),
   8=>Self::collect_8(&mut self.states,&mut self.breaks,data,v,out),
   9=>Self::collect_9(&mut self.states,&mut self.breaks,data,v,out),
   10=>Self::collect_10(&mut self.states,&mut self.breaks,data,v,out),
   11=>Self::collect_11(&mut self.states,&mut self.breaks,data,v,out),
   12=>Self::collect_12(&mut self.states,&mut self.breaks,data,v,out),
   13=>Self::collect_13(&mut self.states,&mut self.breaks,data,v,out),
   14=>Self::collect_14(&mut self.states,&mut self.breaks,data,v,out),
   15=>Self::collect_15(&mut self.states,&mut self.breaks,data,v,out),
   16=>Self::collect_16(&mut self.states,&mut self.breaks,data,v,out),
   _=>{let code=(v as $state)|(1<<$bits);let mut n=0;for &c in data{
    let old=*self.states.get_unchecked(c as usize);let next=old^code;*self.states.get_unchecked_mut(c as usize)=next;
    let p=self.breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
    out.add(n).write(c);
    n+=(old==(1<<$bits))as usize;
   }n}
  }
 }
 #[inline(always)]unsafe fn collect_0(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  n
 }
 #[inline(always)]unsafe fn collect_1(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn collect_2(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn collect_3(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn collect_4(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn collect_5(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn collect_6(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn collect_7(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn collect_8(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn collect_9(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(8);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn collect_10(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(8);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(9);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn collect_11(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(8);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(9);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(10);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn collect_12(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(8);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(9);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(10);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(11);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn collect_13(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(8);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(9);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(10);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(11);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(12);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn collect_14(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(8);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(9);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(10);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(11);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(12);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(13);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn collect_15(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(8);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(9);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(10);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(11);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(12);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(13);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(14);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn collect_16(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(8);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(9);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(10);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(11);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(12);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(13);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(14);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(15);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  n
 }
 #[inline(always)]pub(crate) unsafe fn lose_many(&mut self,data:&[u32],v:usize,out:*mut u32)->usize{
  match data.len(){
   0=>Self::lose_0(&mut self.states,&mut self.breaks,data,v,out),
   1=>Self::lose_1(&mut self.states,&mut self.breaks,data,v,out),
   2=>Self::lose_2(&mut self.states,&mut self.breaks,data,v,out),
   3=>Self::lose_3(&mut self.states,&mut self.breaks,data,v,out),
   4=>Self::lose_4(&mut self.states,&mut self.breaks,data,v,out),
   5=>Self::lose_5(&mut self.states,&mut self.breaks,data,v,out),
   6=>Self::lose_6(&mut self.states,&mut self.breaks,data,v,out),
   7=>Self::lose_7(&mut self.states,&mut self.breaks,data,v,out),
   8=>Self::lose_8(&mut self.states,&mut self.breaks,data,v,out),
   9=>Self::lose_9(&mut self.states,&mut self.breaks,data,v,out),
   10=>Self::lose_10(&mut self.states,&mut self.breaks,data,v,out),
   11=>Self::lose_11(&mut self.states,&mut self.breaks,data,v,out),
   12=>Self::lose_12(&mut self.states,&mut self.breaks,data,v,out),
   13=>Self::lose_13(&mut self.states,&mut self.breaks,data,v,out),
   14=>Self::lose_14(&mut self.states,&mut self.breaks,data,v,out),
   15=>Self::lose_15(&mut self.states,&mut self.breaks,data,v,out),
   16=>Self::lose_16(&mut self.states,&mut self.breaks,data,v,out),
   _=>{let code=(v as $state)|(1<<$bits);let mut n=0;for &c in data{
    let old=*self.states.get_unchecked(c as usize);let next=old^code;*self.states.get_unchecked_mut(c as usize)=next;
    let p=self.breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
    out.add(n).write(c);
    n+=(next==(1<<$bits))as usize;
   }n}
  }
 }
 #[inline(always)]unsafe fn lose_0(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  n
 }
 #[inline(always)]unsafe fn lose_1(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn lose_2(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn lose_3(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn lose_4(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn lose_5(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn lose_6(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn lose_7(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn lose_8(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn lose_9(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(8);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn lose_10(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(8);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(9);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn lose_11(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(8);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(9);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(10);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn lose_12(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(8);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(9);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(10);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(11);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn lose_13(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(8);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(9);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(10);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(11);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(12);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn lose_14(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(8);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(9);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(10);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(11);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(12);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(13);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn lose_15(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(8);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(9);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(10);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(11);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(12);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(13);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(14);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn lose_16(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(8);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(9);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(10);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(11);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(12);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(13);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(14);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(15);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  n
 }
}
impl CacheOps for $name{
 fn new(nv:usize,cl:&[i32],co:&[u32],vars:&[bool])->Self{$name::new(nv,cl,co,vars)}
 fn restore_variables(&self,cl:&[i32],co:&[u32],vars:&mut[bool]){$name::restore_variables(self,cl,co,vars)}
 #[inline(always)]unsafe fn good(&self,c:usize)->u8{$name::good(self,c)}
 #[inline(always)]unsafe fn breaks_of(&self,v:usize)->usize{$name::breaks_of(self,v)}
 #[inline(always)]unsafe fn set_break(&mut self,v:usize,n:u32){$name::set_break(self,v,n)}
 #[inline(always)]unsafe fn inc(&mut self,c:usize,v:usize)->u8{$name::inc(self,c,v)}
 #[inline(always)]unsafe fn dec(&mut self,c:usize,v:usize)->u8{$name::dec(self,c,v)}
 #[inline(always)]unsafe fn inc4(&mut self,c:[usize;4],v:usize)->[u8;4]{$name::inc4(self,c,v)}
 #[inline(always)]unsafe fn dec4(&mut self,c:[usize;4],v:usize)->[u8;4]{$name::dec4(self,c,v)}
 #[inline(always)]unsafe fn gain_many(&mut self,d:&[u32],v:usize)->u32{$name::gain_many(self,d,v)}
 #[inline(always)]unsafe fn gain_collect(&mut self,d:&[u32],v:usize,o:*mut u32)->usize{$name::gain_collect(self,d,v,o)}
 #[inline(always)]unsafe fn lose_many(&mut self,d:&[u32],v:usize,o:*mut u32)->usize{$name::lose_many(self,d,v,o)}
}
};}
define_cache!(ExactBreakCache,u32,u32,17);
define_cache!(SmallBreakCache,u16,u16,14);
define_cache!(NarrowLargeBreakCache,u32,u8,17);
define_cache!(Byte13BreakCache,u16,u8,13);
define_cache!(Byte14BreakCache,u16,u8,14);











































}
pub(crate) mod paged_flip_ranges {
use super::large_buffer::LargeBuf;
// Pre-oriented gaining/losing occurrence slices. A logical flip exchanges
// the two packed descriptors. Counts and iteration order within a slice do not
// change, eliminating repeated polarity-dependent CSR offset selection.
pub(crate) struct FlipRanges {data:LargeBuf<[u64;2]>}
impl FlipRanges {
    pub(crate) fn restore_variables(&self,off:&[u32],mid:&[u32],vars:&mut[bool]){
        assert_eq!(vars.len(),self.data.len());
        for v in 0..vars.len(){
            if off[v+1]!=off[v]{
                // Nonempty positive/negative descriptors are distinct, even
                // when either polarity is empty. Zero-degree variables never
                // flip and keep their initialization value.
                let negative=(mid[v]as u64)|(((off[v+1]-mid[v])as u64)<<32);
                vars[v]=self.data[v][0]==negative;
            }
        }
    }

    pub(crate) fn new(off:&[u32],mid:&[u32],vars:&[bool])->Self {
        let mut data=Vec::with_capacity(vars.len());
        for v in 0..vars.len() {
            let p=(off[v]as u64)|(((mid[v]-off[v])as u64)<<32);
            let n=(mid[v]as u64)|(((off[v+1]-mid[v])as u64)<<32);
            data.push(if vars[v]{[n,p]}else{[p,n]});
        }
        Self{data:super::large_buffer::from_slice(&data)}
    }
    #[inline(always)] pub(crate) unsafe fn flip(&mut self,v:usize)->(usize,usize,usize,usize) {
        let pair=self.data.get_unchecked_mut(v);
        let gain=pair[0];let lose=pair[1];*pair=[lose,gain];
        let is=gain as u32 as usize;let ds=lose as u32 as usize;
        (is,is+(gain>>32)as usize,ds,ds+(lose>>32)as usize)
    }
}





}
pub(crate) mod paged_order {
use super::large_buffer::LargeBuf;
// A chosen clause is unsatisfied. Thus every selected literal is false and
// its sign gives the current assignment exactly: a negative literal implies
// variable=true; a positive one implies variable=false. No truth-array read or
// mutable range orientation is necessary to choose gain/loss occurrence lists.
pub(crate) struct SignedOrder{words:LargeBuf<u64>}
pub(crate) struct LiteralRanges{ranges:Vec<u64>}
impl LiteralRanges{
 pub(crate) fn new(off:&[u32],mid:&[u32])->Self{
  let mut ranges=Vec::with_capacity(2*mid.len());
  for v in 0..mid.len(){
   ranges.push((off[v]as u64)|(((mid[v]-off[v])as u64)<<32));
   ranges.push((mid[v]as u64)|(((off[v+1]-mid[v])as u64)<<32));
  }
  Self{ranges}
 }
 #[inline(always)]pub(crate) unsafe fn of(&self,code:usize)->(usize,usize,usize,usize){
  let gain=*self.ranges.get_unchecked(code);let loss=*self.ranges.get_unchecked(code^1);
  let a=gain as u32 as usize;let b=loss as u32 as usize;
  (a,a+(gain>>32)as usize,b,b+(loss>>32)as usize)
 }
}
impl SignedOrder{
 pub(crate) fn new(cl:&[i32],co:&[u32])->Self{
  let mut words=Vec::with_capacity(co.len()-1);
  for c in 0..co.len()-1{
   let lits=&cl[co[c]as usize..co[c+1]as usize];assert!(!lits.is_empty()&&lits.len()<=3);
   let mut word=(lits.len()as u64)<<54;
   for(j,&l)in lits.iter().enumerate(){let v=(l.abs()-1)as u64;assert!(v<(1<<17));word|=((v<<1)|((l<0)as u64))<<(18*j);}
   words.push(word);
  }
  Self{words:super::large_buffer::from_slice(&words)}
 }
 #[inline(always)]pub(crate) unsafe fn len(&self,c:usize)->usize{(*self.words.get_unchecked(c)>>54)as usize}
 #[inline(always)]pub(crate) unsafe fn len_bounded(&self,c:usize)->usize{((*self.words.get_unchecked(c)>>54)&3)as usize}
 #[inline(always)]pub(crate) unsafe fn codes(&self,c:usize)->[usize;3]{
  let w=*self.words.get_unchecked(c);[(w&262143)as usize,((w>>18)&262143)as usize,((w>>36)&262143)as usize]
 }
 #[inline(always)]pub(crate) unsafe fn lit(&self,c:usize,j:usize)->i32{
  let code=((*self.words.get_unchecked(c)>>(18*j))&262143)as i32;
  let v=(code>>1)+1;if code&1!=0{-v}else{v}
 }
 #[inline(always)]pub(crate) unsafe fn swap(&mut self,c:usize,a:usize,b:usize){
  let w=self.words.get_unchecked_mut(c);let d=((*w>>(18*a))^(*w>>(18*b)))&262143;
  *w^=(d<<(18*a))|(d<<(18*b));
 }
 #[inline(always)]pub(crate) unsafe fn choose_zero(v:[usize;3],mask:usize,r:usize)->usize{
  super::clause_order::ClauseOrder::choose_zero(v,mask,r)
 }
}














}
pub(crate) mod paged_small_order {
// Small-track-only helper; variable IDs fit exactly in u16.
use super::large_buffer::LargeBuf;
// Search reads only variable IDs after exact break caching. Literal signs stay
// in the immutable preprocessing arrays used for initialization/reinitialization.
// The mutable permutation of each clause is represented by three 17-bit IDs and
// a two-bit length. Every baseline swap is mirrored, including across restarts.
#[derive(Clone)]
pub(crate) struct ClauseOrder { words:LargeBuf<u64> }
impl ClauseOrder {
    pub(crate) fn new(cl:&[i32],co:&[u32])->Self {
        let mut words=Vec::with_capacity(co.len()-1);
        for c in 0..co.len()-1 {
            let lits=&cl[co[c] as usize..co[c+1] as usize];
            assert!(!lits.is_empty() && lits.len()<=3);
            let mut w=(lits.len() as u64)<<48;
            for (j,&l) in lits.iter().enumerate() {
                let v=(l.abs()-1) as u64;
                assert!(v<(1<<16));
                w |= v<<(16*j);
            }
            words.push(w);
        }
        Self{words:super::large_buffer::from_slice(&words)}
    }
    #[inline(always)] pub(crate) unsafe fn variables(&self,c:usize)->[usize;3] {
        let w=*self.words.get_unchecked(c);
        [(w&65535)as usize,((w>>16)&65535)as usize,((w>>32)&65535)as usize]
    }
    // A two-member zero set needs only the original random parity. A
    // singleton is fixed. For all three zero candidates, the ordinal is exactly
    // the random%3 value ALREADY computed for this clause's first-literal swap.
    #[inline(always)] pub(crate) fn choose_zero_rank(v:[usize;3],mask:usize,random:usize,rank:usize)->usize{
        let shift=(mask<<2)|((random&1)<<1);
        let table=((160056576u32>>shift)&3)as usize;
        let k=if mask==7{rank}else{table};
        if k==0{v[0]}else if k==1{v[1]}else{v[2]}
    }
    #[inline(always)] pub(crate) unsafe fn choose_zero(v:[usize;3],mask:usize,random:usize)->usize {
        const COUNTS:[usize;8]=[0,1,1,2,1,2,2,3];
        const ORDER:[[usize;3];8]=[[0,0,0],[0,0,0],[1,0,0],[0,1,0],[2,0,0],[0,2,0],[1,2,0],[0,1,2]];
        let count=*COUNTS.get_unchecked(mask);
        let k=super::exact_div::clause_rem(random,count);
        *v.get_unchecked(*ORDER.get_unchecked(mask).get_unchecked(k))
    }
    #[inline(always)] pub(crate) unsafe fn len_bounded(&self,c:usize)->usize {
        ((*self.words.get_unchecked(c)>>48)&3) as usize
    }
    #[inline(always)] pub(crate) unsafe fn len(&self,c:usize)->usize {
        (*self.words.get_unchecked(c)>>48) as usize
    }
    // Synthetic positive literal: only abs(lit)-1 is observed in the hot search.
    #[inline(always)] pub(crate) unsafe fn lit(&self,c:usize,j:usize)->i32 {
        (((*self.words.get_unchecked(c)>>(16*j))&((1<<16)-1)) as i32)+1
    }
    #[inline(always)] pub(crate) unsafe fn swap(&mut self,c:usize,a:usize,b:usize) {
        let w=self.words.get_unchecked_mut(c);
        let d=((*w>>(16*a))^(*w>>(16*b)))&((1<<16)-1);
        *w ^= (d<<(16*a))|(d<<(16*b));
    }
}











}
pub(crate) mod paged_small_signed {
// T3-only helper; signed codes (v<<1)|sign fit exactly in u16.
use super::large_buffer::LargeBuf;
// A chosen clause is unsatisfied. Thus every selected literal is false and
// its sign gives the current assignment exactly: a negative literal implies
// variable=true; a positive one implies variable=false. No truth-array read or
// mutable range orientation is necessary to choose gain/loss occurrence lists.
pub(crate) struct SignedOrder{words:LargeBuf<u64>}
pub(crate) struct LiteralRanges{ranges:LargeBuf<u64>}
impl LiteralRanges{
 pub(crate) fn new(off:&[u32],mid:&[u32])->Self{
  let mut ranges=Vec::with_capacity(2*mid.len());
  for v in 0..mid.len(){
   ranges.push((off[v]as u64)|(((mid[v]-off[v])as u64)<<32));
   ranges.push((mid[v]as u64)|(((off[v+1]-mid[v])as u64)<<32));
  }
  Self{ranges:super::large_buffer::from_slice(&ranges)}
 }
 #[inline(always)]pub(crate) unsafe fn of(&self,code:usize)->(usize,usize,usize,usize){
  let gain=*self.ranges.get_unchecked(code);let loss=*self.ranges.get_unchecked(code^1);
  let a=gain as u32 as usize;let b=loss as u32 as usize;
  (a,a+(gain>>32)as usize,b,b+(loss>>32)as usize)
 }
}
impl SignedOrder{
 pub(crate) fn new(cl:&[i32],co:&[u32])->Self{
  let mut words=Vec::with_capacity(co.len()-1);
  for c in 0..co.len()-1{
   let lits=&cl[co[c]as usize..co[c+1]as usize];assert!(!lits.is_empty()&&lits.len()<=3);
   let mut word=(lits.len()as u64)<<48;
   for(j,&l)in lits.iter().enumerate(){let v=(l.abs()-1)as u64;assert!(v<(1<<15));word|=((v<<1)|((l<0)as u64))<<(16*j);}
   words.push(word);
  }
  Self{words:super::large_buffer::from_slice(&words)}
 }
 #[inline(always)]pub(crate) unsafe fn len(&self,c:usize)->usize{(*self.words.get_unchecked(c)>>48)as usize}
 #[inline(always)]pub(crate) unsafe fn len_bounded(&self,c:usize)->usize{((*self.words.get_unchecked(c)>>48)&3)as usize}
 #[inline(always)]pub(crate) unsafe fn codes(&self,c:usize)->[usize;3]{
  let w=*self.words.get_unchecked(c);[(w&65535)as usize,((w>>16)&65535)as usize,((w>>32)&65535)as usize]
 }
 #[inline(always)]pub(crate) unsafe fn lit(&self,c:usize,j:usize)->i32{
  let code=((*self.words.get_unchecked(c)>>(16*j))&65535)as i32;
  let v=(code>>1)+1;if code&1!=0{-v}else{v}
 }
 #[inline(always)]pub(crate) unsafe fn swap(&mut self,c:usize,a:usize,b:usize){
  let w=self.words.get_unchecked_mut(c);let d=((*w>>(16*a))^(*w>>(16*b)))&65535;
  *w^=(d<<(16*a))|(d<<(16*b));
 }
 #[inline(always)]pub(crate) unsafe fn choose_zero(v:[usize;3],mask:usize,r:usize)->usize{
  super::clause_order::ClauseOrder::choose_zero(v,mask,r)
 }
}














}
pub(crate) mod phase_div {
// For every positive d, M=floor((2^64-1)/d) fits u64, including d=1.
// q=floor(x*M/2^64) underestimates floor(x/d) by at most one; hence a single
// correction returns x%d exactly. The caller proves 1<=d<LIMIT for the entire
// phase: residual length never exceeds its initial value plus reserved appends.
pub(crate) const LIMIT:usize=65536;
const fn build()->[u64;LIMIT]{let mut out=[0u64;LIMIT];let mut d=1;while d<LIMIT{out[d]=u64::MAX/(d as u64);d+=1;}out}
static M:[u64;LIMIT]=build();
#[inline(always)]pub(crate) unsafe fn rem_nonzero_small(x:usize,d:usize)->usize{
 debug_assert!(d>0 && d<LIMIT);
 let m=*M.get_unchecked(d);
 let q=(((x as u128)*(m as u128))>>64)as usize;
 let r=x-q*d;
 if r>=d{r-d}else{r}
}










}
pub(crate) mod raw_roulette {
// rand 0.8 Standard<f64> uses the upper 53 bits of one next_u64 word.
// Prefix-hit predicates are monotone over that exact grid. Store the inclusive
// last accepted RAW WORD, including all 11 ignored low bits. GRID maps safely
// to u64::MAX through u128 arithmetic; even zero weights accept grid point zero.
const D:usize=8;
const GRID:u64=1u64<<53;
const BUCKET_BITS:usize=5;
const BUCKETS:usize=1<<BUCKET_BITS;
pub(crate) struct RawRoulette {cuts:Vec<[u64;3]>,fast:Vec<u64>}
impl RawRoulette {
    pub(crate) fn new(weights:&[f64])->Self {
        assert!(!weights.is_empty());
        let mut cuts=vec![[0;3];D*D*D];let mut fast=vec![0u64;D*D*D];
        for a in 0..D {for b in 0..D {for c in 0..D {
            let w=[weights[a.min(weights.len()-1)],weights[b.min(weights.len()-1)],weights[c.min(weights.len()-1)]];
            let mut sum=0.0;for &v in &w {sum+=v;}
            let idx=(a*D+b)*D+c;
            for stage in 0..3 {
                let hit=|k:u64|{let mut r=(k as f64)*(1.0/(GRID as f64))*sum;for j in 0..=stage {r-=w[j];}r<=0.0};
                let(mut lo,mut hi)=(0u64,GRID);
                while lo<hi {let mid=lo+(hi-lo)/2;if hit(mid){lo=mid+1;}else{hi=mid;}}
                assert!(lo>0); // r at grid point zero is non-positive
                cuts[idx][stage]=(((lo as u128)<<11)-1)as u64;
            }
            let cut=cuts[idx];
            let mut codes=0u64;
            for bucket in 0..BUCKETS {
                let low=(bucket as u64)<<(64-BUCKET_BITS);
                let high=low|((1u64<<(64-BUCKET_BITS))-1);
                // Certify the whole interval, not just equal endpoint outputs:
                // no prefix boundary may lie inside this bucket.
                let crosses=cut.iter().any(|&last|last>=low&&last<high);
                let choice=if crosses{3}else{Self::raw_choice(cut,low)};
                codes|=(choice as u64)<<(2*bucket);
            }
            fast[idx]=codes;
        }}}
        Self{cuts,fast}
    }
    #[inline(always)]pub(crate) fn sample(word:u64)->f64 {((word>>11)as f64)*(1.0/(GRID as f64))}
    #[inline(always)]fn raw_choice(c:[u64;3],word:u64)->usize {
        if word<=c[0]{0}else if word<=c[1]{1}else if word<=c[2]{2}else{0}
    }
    #[inline(always)]pub(crate) fn choose(&self,a:usize,b:usize,c:usize,word:u64)->usize {
        unsafe {
            let idx=(a*D+b)*D+c;
            let packed=*self.fast.get_unchecked(idx);
            let choice=((packed>>(2*(word>>(64-BUCKET_BITS))))&3)as usize;
            if choice!=3{return choice;}
            Self::raw_choice(*self.cuts.get_unchecked(idx),word)
        }
    }
}



































}
pub(crate) mod short_mask {
// Retained short clauses have <=64 distinct participating variables.
// Map those variables to dense mask codes; code zero toggles nothing. On the
// guarded path only a real short-variable flip updates the cached predicate.
// For >32 short clauses the baseline fallback stays selected permanently.
pub(crate) struct ShortMask{codes:Vec<u8>,masks:Vec<u64>,truth:u64,lanes:u64,enabled:bool,satisfied:bool}
impl ShortMask{
 pub(crate) fn new(nv:usize,cl:&[i32],co:&[u32],vars:&[bool])->Self{
  let short:Vec<_>=(0..co.len()-1).filter(|&c|co[c+1]-co[c]<3).collect();let enabled=short.len()<=32;
  let mut toggle=vec![0u64;nv];let mut truth=0u64;let mut lanes=0u64;
  if enabled{for(i,&c)in short.iter().enumerate(){lanes|=1u64<<(2*i);for(j,&l)in cl[co[c]as usize..co[c+1]as usize].iter().enumerate(){let v=(l.abs()-1)as usize;let bit=1u64<<(2*i+j);toggle[v]|=bit;if vars[v]==(l>0){truth|=bit;}}}}
  let mut codes=vec![0u8;nv];let mut masks=vec![0u64];for(v,&mask)in toggle.iter().enumerate(){if mask!=0{assert!(masks.len()<=64);codes[v]=masks.len()as u8;masks.push(mask);}}
  let satisfied=enabled && ((truth|(truth>>1))&lanes)==lanes;
  Self{codes,masks,truth,lanes,enabled,satisfied}
 }
 #[inline(always)]pub(crate) fn all_satisfied(&self)->bool{self.satisfied}
 #[inline(always)]pub(crate) unsafe fn flip(&mut self,v:usize){
  let code=*self.codes.get_unchecked(v)as usize;
  if code!=0{self.truth^=*self.masks.get_unchecked(code);self.satisfied=self.enabled && ((self.truth|(self.truth>>1))&self.lanes)==self.lanes;}
 }
}












}

pub(crate) mod subset_cache {
// REPRESENTATION PROOF: for a set of <=3 distinct variables, two subsets
// with equal cardinality parity can differ only in 0 or 2 variables. XOR of
// two distinct IDs is nonzero, so (parity,XOR) uniquely identifies the subset.
// Let TAG=1<<BITS. Store XOR(true variable IDs) | TAG if count is EVEN,
// and XOR(true variable IDs) otherwise. Empty is exactly TAG; two true IDs
// have nonzero XOR. A flip is therefore ONE XOR by (TAG|variable), no add/sub.
// On gain OLD count is <=2; on loss NEW count is <=2. An odd state then means
// exactly one true variable, whose ID indexes live score bank0. Even states
// index a disjoint unobserved bank1. No score-address XOR or count shift needed.
// Dummy counters wrap by definition; live counts are degree-bounded and exact.
pub(crate) trait CacheOps:Sized{
 fn new(nv:usize,cl:&[i32],co:&[u32],vars:&[bool])->Self;
 fn restore_variables(&self,cl:&[i32],co:&[u32],vars:&mut[bool]);
 unsafe fn good(&self,c:usize)->u8; // SAT predicate, not the literal count
 unsafe fn breaks_of(&self,v:usize)->usize;
 unsafe fn set_break(&mut self,v:usize,n:u32);
 unsafe fn inc(&mut self,c:usize,v:usize)->u8;
 unsafe fn dec(&mut self,c:usize,v:usize)->u8;
 unsafe fn inc4(&mut self,c:[usize;4],v:usize)->[u8;4];
 unsafe fn dec4(&mut self,c:[usize;4],v:usize)->[u8;4];
 unsafe fn gain_many(&mut self,data:&[u32],v:usize)->u32;
 unsafe fn gain_collect(&mut self,data:&[u32],v:usize,out:*mut u32)->usize;
 unsafe fn lose_many(&mut self,data:&[u32],v:usize,out:*mut u32)->usize;
}
macro_rules! define_cache{($name:ident,$state:ty,$count:ty,$bits:expr)=>{
pub(crate) struct $name{states:Vec<$state>,breaks:Vec<$count>}
impl $name{
 pub(crate) fn new(nv:usize,cl:&[i32],co:&[u32],vars:&[bool])->Self{
  let nc=co.len()-1;assert!(nv<=1<<$bits);
  if <$count>::BITS==8{let mut degree=vec![0u32;nv];for &l in cl{degree[(l.abs()-1)as usize]+=1;}assert!(degree.iter().all(|&d|d<=255));}
  else{assert!(nc<=<$count>::MAX as usize);}
  let mut states=vec![0 as $state;nc];let mut breaks=vec![0 as $count;2<<$bits];
  for c in 0..nc{
   let mut owner=0usize;let mut n=0usize;
   for &l in &cl[co[c]as usize..co[c+1]as usize]{let v=(l.abs()-1)as usize;if vars[v]==(l>0){owner^=v;n+=1;}}
   states[c]=(owner|(((n&1)^1)<<$bits))as $state;
   if n==1{breaks[owner]+=1;}
  }
  Self{states,breaks}
 }
 pub(crate) fn restore_variables(&self,cl:&[i32],co:&[u32],vars:&mut[bool]){
  for c in 0..co.len()-1{
   let state=self.states[c]as usize;let owner=state&((1<<$bits)-1);
   let lits=&cl[co[c]as usize..co[c+1]as usize];let mut full_xor=0usize;
   for &l in lits{full_xor^=(l.abs()-1)as usize;}
   let n=if state==(1<<$bits){0}else if state&(1<<$bits)!=0{2}else if lits.len()==3 && owner==full_xor{3}else{1};
   for &l in lits{let v=(l.abs()-1)as usize;let truth=if n==0{false}else if n==lits.len(){true}else if n==1{v==owner}else{v!=(full_xor^owner)};vars[v]=truth==(l>0);}
  }
 }
 #[inline(always)]pub(crate) unsafe fn good(&self,c:usize)->u8{(*self.states.get_unchecked(c)!=(1<<$bits))as u8}
 #[inline(always)]pub(crate) unsafe fn breaks_of(&self,v:usize)->usize{*self.breaks.get_unchecked(v)as usize}
 #[inline(always)]pub(crate) unsafe fn set_break(&mut self,v:usize,n:u32){*self.breaks.get_unchecked_mut(v)=n as $count;}
 #[inline(always)]pub(crate) unsafe fn inc(&mut self,c:usize,v:usize)->u8{
  let old=*self.states.get_unchecked(c);*self.states.get_unchecked_mut(c)=old^((v as $state)|(1<<$bits));
  let p=self.breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  if old==(1<<$bits){0}else if old&(1<<$bits)==0{1}else{2}
 }
 #[inline(always)]pub(crate) unsafe fn dec(&mut self,c:usize,v:usize)->u8{
  let next=*self.states.get_unchecked(c)^((v as $state)|(1<<$bits));*self.states.get_unchecked_mut(c)=next;
  let p=self.breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  if next==(1<<$bits){1}else if next&(1<<$bits)==0{2}else{3}
 }
 #[inline(always)]pub(crate) unsafe fn inc4(&mut self,c:[usize;4],v:usize)->[u8;4]{[self.inc(c[0],v),self.inc(c[1],v),self.inc(c[2],v),self.inc(c[3],v)]}
 #[inline(always)]pub(crate) unsafe fn dec4(&mut self,c:[usize;4],v:usize)->[u8;4]{[self.dec(c[0],v),self.dec(c[1],v),self.dec(c[2],v),self.dec(c[3],v)]}
 #[inline(always)]pub(crate) unsafe fn gain_many(&mut self,data:&[u32],v:usize)->u32{
  match data.len(){
   0=>Self::gain_0(&mut self.states,&mut self.breaks,data,v),
   1=>Self::gain_1(&mut self.states,&mut self.breaks,data,v),
   2=>Self::gain_2(&mut self.states,&mut self.breaks,data,v),
   3=>Self::gain_3(&mut self.states,&mut self.breaks,data,v),
   4=>Self::gain_4(&mut self.states,&mut self.breaks,data,v),
   5=>Self::gain_5(&mut self.states,&mut self.breaks,data,v),
   6=>Self::gain_6(&mut self.states,&mut self.breaks,data,v),
   7=>Self::gain_7(&mut self.states,&mut self.breaks,data,v),
   8=>Self::gain_8(&mut self.states,&mut self.breaks,data,v),
   9=>Self::gain_9(&mut self.states,&mut self.breaks,data,v),
   10=>Self::gain_10(&mut self.states,&mut self.breaks,data,v),
   11=>Self::gain_11(&mut self.states,&mut self.breaks,data,v),
   12=>Self::gain_12(&mut self.states,&mut self.breaks,data,v),
   13=>Self::gain_13(&mut self.states,&mut self.breaks,data,v),
   14=>Self::gain_14(&mut self.states,&mut self.breaks,data,v),
   15=>Self::gain_15(&mut self.states,&mut self.breaks,data,v),
   16=>Self::gain_16(&mut self.states,&mut self.breaks,data,v),
   _=>{let code=(v as $state)|(1<<$bits);let mut n=0;for &c in data{
    let old=*self.states.get_unchecked(c as usize);let next=old^code;*self.states.get_unchecked_mut(c as usize)=next;
    let p=self.breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
    n+=(old==(1<<$bits))as u32;
   }n}
  }
 }
 #[inline(always)]unsafe fn gain_0(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize)->u32{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  n
 }
 #[inline(always)]unsafe fn gain_1(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize)->u32{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  n
 }
 #[inline(always)]unsafe fn gain_2(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize)->u32{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  n
 }
 #[inline(always)]unsafe fn gain_3(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize)->u32{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  n
 }
 #[inline(always)]unsafe fn gain_4(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize)->u32{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  n
 }
 #[inline(always)]unsafe fn gain_5(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize)->u32{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  n
 }
 #[inline(always)]unsafe fn gain_6(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize)->u32{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  n
 }
 #[inline(always)]unsafe fn gain_7(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize)->u32{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  n
 }
 #[inline(always)]unsafe fn gain_8(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize)->u32{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  n
 }
 #[inline(always)]unsafe fn gain_9(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize)->u32{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(8);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  n
 }
 #[inline(always)]unsafe fn gain_10(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize)->u32{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(8);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(9);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  n
 }
 #[inline(always)]unsafe fn gain_11(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize)->u32{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(8);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(9);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(10);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  n
 }
 #[inline(always)]unsafe fn gain_12(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize)->u32{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(8);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(9);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(10);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(11);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  n
 }
 #[inline(always)]unsafe fn gain_13(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize)->u32{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(8);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(9);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(10);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(11);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(12);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  n
 }
 #[inline(always)]unsafe fn gain_14(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize)->u32{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(8);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(9);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(10);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(11);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(12);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(13);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  n
 }
 #[inline(always)]unsafe fn gain_15(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize)->u32{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(8);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(9);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(10);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(11);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(12);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(13);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(14);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  n
 }
 #[inline(always)]unsafe fn gain_16(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize)->u32{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(8);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(9);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(10);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(11);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(12);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(13);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(14);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  let c=*data.get_unchecked(15);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  n+=(old==(1<<$bits))as u32;
  n
 }
 #[inline(always)]pub(crate) unsafe fn gain_collect(&mut self,data:&[u32],v:usize,out:*mut u32)->usize{
  match data.len(){
   0=>Self::collect_0(&mut self.states,&mut self.breaks,data,v,out),
   1=>Self::collect_1(&mut self.states,&mut self.breaks,data,v,out),
   2=>Self::collect_2(&mut self.states,&mut self.breaks,data,v,out),
   3=>Self::collect_3(&mut self.states,&mut self.breaks,data,v,out),
   4=>Self::collect_4(&mut self.states,&mut self.breaks,data,v,out),
   5=>Self::collect_5(&mut self.states,&mut self.breaks,data,v,out),
   6=>Self::collect_6(&mut self.states,&mut self.breaks,data,v,out),
   7=>Self::collect_7(&mut self.states,&mut self.breaks,data,v,out),
   8=>Self::collect_8(&mut self.states,&mut self.breaks,data,v,out),
   9=>Self::collect_9(&mut self.states,&mut self.breaks,data,v,out),
   10=>Self::collect_10(&mut self.states,&mut self.breaks,data,v,out),
   11=>Self::collect_11(&mut self.states,&mut self.breaks,data,v,out),
   12=>Self::collect_12(&mut self.states,&mut self.breaks,data,v,out),
   13=>Self::collect_13(&mut self.states,&mut self.breaks,data,v,out),
   14=>Self::collect_14(&mut self.states,&mut self.breaks,data,v,out),
   15=>Self::collect_15(&mut self.states,&mut self.breaks,data,v,out),
   16=>Self::collect_16(&mut self.states,&mut self.breaks,data,v,out),
   _=>{let code=(v as $state)|(1<<$bits);let mut n=0;for &c in data{
    let old=*self.states.get_unchecked(c as usize);let next=old^code;*self.states.get_unchecked_mut(c as usize)=next;
    let p=self.breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
    out.add(n).write(c);
    n+=(old==(1<<$bits))as usize;
   }n}
  }
 }
 #[inline(always)]unsafe fn collect_0(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  n
 }
 #[inline(always)]unsafe fn collect_1(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn collect_2(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn collect_3(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn collect_4(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn collect_5(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn collect_6(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn collect_7(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn collect_8(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn collect_9(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(8);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn collect_10(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(8);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(9);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn collect_11(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(8);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(9);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(10);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn collect_12(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(8);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(9);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(10);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(11);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn collect_13(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(8);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(9);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(10);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(11);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(12);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn collect_14(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(8);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(9);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(10);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(11);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(12);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(13);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn collect_15(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(8);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(9);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(10);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(11);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(12);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(13);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(14);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn collect_16(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(8);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(9);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(10);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(11);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(12);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(13);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(14);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  let c=*data.get_unchecked(15);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(old as usize);*p=p.wrapping_sub(1);
  out.add(n).write(c);
  n+=(old==(1<<$bits))as usize;
  n
 }
 #[inline(always)]pub(crate) unsafe fn lose_many(&mut self,data:&[u32],v:usize,out:*mut u32)->usize{
  match data.len(){
   0=>Self::lose_0(&mut self.states,&mut self.breaks,data,v,out),
   1=>Self::lose_1(&mut self.states,&mut self.breaks,data,v,out),
   2=>Self::lose_2(&mut self.states,&mut self.breaks,data,v,out),
   3=>Self::lose_3(&mut self.states,&mut self.breaks,data,v,out),
   4=>Self::lose_4(&mut self.states,&mut self.breaks,data,v,out),
   5=>Self::lose_5(&mut self.states,&mut self.breaks,data,v,out),
   6=>Self::lose_6(&mut self.states,&mut self.breaks,data,v,out),
   7=>Self::lose_7(&mut self.states,&mut self.breaks,data,v,out),
   8=>Self::lose_8(&mut self.states,&mut self.breaks,data,v,out),
   9=>Self::lose_9(&mut self.states,&mut self.breaks,data,v,out),
   10=>Self::lose_10(&mut self.states,&mut self.breaks,data,v,out),
   11=>Self::lose_11(&mut self.states,&mut self.breaks,data,v,out),
   12=>Self::lose_12(&mut self.states,&mut self.breaks,data,v,out),
   13=>Self::lose_13(&mut self.states,&mut self.breaks,data,v,out),
   14=>Self::lose_14(&mut self.states,&mut self.breaks,data,v,out),
   15=>Self::lose_15(&mut self.states,&mut self.breaks,data,v,out),
   16=>Self::lose_16(&mut self.states,&mut self.breaks,data,v,out),
   _=>{let code=(v as $state)|(1<<$bits);let mut n=0;for &c in data{
    let old=*self.states.get_unchecked(c as usize);let next=old^code;*self.states.get_unchecked_mut(c as usize)=next;
    let p=self.breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
    out.add(n).write(c);
    n+=(next==(1<<$bits))as usize;
   }n}
  }
 }
 #[inline(always)]unsafe fn lose_0(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  n
 }
 #[inline(always)]unsafe fn lose_1(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn lose_2(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn lose_3(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn lose_4(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn lose_5(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn lose_6(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn lose_7(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn lose_8(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn lose_9(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(8);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn lose_10(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(8);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(9);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn lose_11(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(8);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(9);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(10);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn lose_12(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(8);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(9);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(10);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(11);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn lose_13(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(8);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(9);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(10);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(11);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(12);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn lose_14(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(8);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(9);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(10);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(11);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(12);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(13);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn lose_15(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(8);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(9);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(10);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(11);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(12);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(13);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(14);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  n
 }
 #[inline(always)]unsafe fn lose_16(states:&mut[$state],breaks:&mut[$count],data:&[u32],v:usize,out:*mut u32)->usize{
  let code=(v as $state)|(1<<$bits);let mut n=0;
  let c=*data.get_unchecked(0);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(1);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(2);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(3);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(4);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(5);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(6);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(7);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(8);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(9);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(10);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(11);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(12);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(13);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(14);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  let c=*data.get_unchecked(15);
    let old=*states.get_unchecked(c as usize);let next=old^code;*states.get_unchecked_mut(c as usize)=next;
    let p=breaks.get_unchecked_mut(next as usize);*p=p.wrapping_add(1);
  out.add(n).write(c);
  n+=(next==(1<<$bits))as usize;
  n
 }
}
impl CacheOps for $name{
 fn new(nv:usize,cl:&[i32],co:&[u32],vars:&[bool])->Self{$name::new(nv,cl,co,vars)}
 fn restore_variables(&self,cl:&[i32],co:&[u32],vars:&mut[bool]){$name::restore_variables(self,cl,co,vars)}
 #[inline(always)]unsafe fn good(&self,c:usize)->u8{$name::good(self,c)}
 #[inline(always)]unsafe fn breaks_of(&self,v:usize)->usize{$name::breaks_of(self,v)}
 #[inline(always)]unsafe fn set_break(&mut self,v:usize,n:u32){$name::set_break(self,v,n)}
 #[inline(always)]unsafe fn inc(&mut self,c:usize,v:usize)->u8{$name::inc(self,c,v)}
 #[inline(always)]unsafe fn dec(&mut self,c:usize,v:usize)->u8{$name::dec(self,c,v)}
 #[inline(always)]unsafe fn inc4(&mut self,c:[usize;4],v:usize)->[u8;4]{$name::inc4(self,c,v)}
 #[inline(always)]unsafe fn dec4(&mut self,c:[usize;4],v:usize)->[u8;4]{$name::dec4(self,c,v)}
 #[inline(always)]unsafe fn gain_many(&mut self,d:&[u32],v:usize)->u32{$name::gain_many(self,d,v)}
 #[inline(always)]unsafe fn gain_collect(&mut self,d:&[u32],v:usize,o:*mut u32)->usize{$name::gain_collect(self,d,v,o)}
 #[inline(always)]unsafe fn lose_many(&mut self,d:&[u32],v:usize,o:*mut u32)->usize{$name::lose_many(self,d,v,o)}
}
};}
define_cache!(ExactBreakCache,u32,u32,17);
define_cache!(SmallBreakCache,u16,u16,14);
define_cache!(NarrowLargeBreakCache,u32,u8,17);
define_cache!(Byte13BreakCache,u16,u8,13);
define_cache!(Byte14BreakCache,u16,u8,14);











































}

}
mod a115 {
// Vendored compatibility wrapper for c001_a115 / sat_hybrid_v3 by NVX.
pub use engine_ag::solve as solve_challenge;
pub(super) use engine_e::{Prepared,preprocess};

mod engine_e {
// Derived from c001_a115 / sat_hybrid_v3 by NVX; upstream ancestry and notices are retained.
// engine_e — moteur DÉDIÉ au track T4 (nv=5000, nc=21335, α≈4.267).
//
// Origine : copie verbatim du chemin `track_t4` de engine_e's ancestor `engine_b`
// (= sat_vanguard_v9 t4/i1, plancher Q=218750 7/32), avec UN SEUL changement
// structurel, la BRIQUE `core_loop` :
//
//   P_fusion_single_pass  (pattern GAGNANT, sat_vanguard_v9 t38/i7 −20.5 %,
//                          + t1/i8 scan-fusion et t1/i9 branchless sad, tous KEPT
//                          à α=4.267 — le α EXACT de t4)
//
// Le double-scan des listes d'occurrences (scan#1 `'outer_h` early-exit freebie,
// puis scan#2 sad-exact quand aucun freebie) est fusionné en UN SEUL passage qui
// calcule `sad` exact par littéral ; `freebie ⇔ sad == 0`.
//
// ⚠️ La SÉLECTION est byte-identique : mêmes `zero_buf` dans le même ordre, mêmes
// poids `probs_break[sad.min(15)]` dans le même ordre, même `rand_val` consommé
// aux mêmes endroits. Aucune modification du CHEMIN DE DÉCISION (lesson t4
// `acafa858` : tout changement du chemin de décision sur t4 régresse de −42 % à
// −57 %). ⇒ trajectoire bit-identique ⇒ Q invariant à 218750, le gain est
// EXCLUSIVEMENT du temps mur.
//
// engine_b reste INTACT (il sert encore T3 et T38) — isolation de track.

use anyhow::Result;
use rand::{rngs::SmallRng, SeedableRng};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use tig_challenges::satisfiability::*;

#[derive(Default, Clone, Debug, Serialize, Deserialize)]
pub struct Hparams {
    pub base_prob: Option<f64>,
    pub max_prob: Option<f64>,
    pub check_interval: Option<usize>,
    pub stagnation_limit: Option<usize>,
    pub perturbation_flips: Option<usize>,
    pub max_fuel_high: Option<f64>,
    pub max_fuel_low: Option<f64>,
    pub max_reinits: Option<usize>,
}

impl Hparams {
    pub fn for_t4() -> Self {
        let mut h = Self::default();
        h.max_reinits = Some(15);
        h
    }

    fn merge_user(mut self, user: Option<&Map<String, Value>>) -> Self {
        if let Some(m) = user {
            if let Ok(u) = serde_json::from_value::<Hparams>(Value::Object(m.clone())) {
                if u.base_prob.is_some() { self.base_prob = u.base_prob; }
                if u.max_prob.is_some() { self.max_prob = u.max_prob; }
                if u.check_interval.is_some() { self.check_interval = u.check_interval; }
                if u.stagnation_limit.is_some() { self.stagnation_limit = u.stagnation_limit; }
                if u.perturbation_flips.is_some() { self.perturbation_flips = u.perturbation_flips; }
                if u.max_fuel_high.is_some() { self.max_fuel_high = u.max_fuel_high; }
                if u.max_fuel_low.is_some() { self.max_fuel_low = u.max_fuel_low; }
                if u.max_reinits.is_some() { self.max_reinits = u.max_reinits; }
            }
        }
        self
    }
}

pub(crate) struct Prepared {
    pub rng: SmallRng,
    pub nv: usize,
    pub nc: usize,
    pub density: f64,
    pub p_cnt: Vec<u32>,
    pub n_cnt: Vec<u32>,
    pub all_off: Vec<u32>,
    pub p_bound: Vec<u32>,
    pub all_data: Vec<u32>,
    pub cl: Vec<i32>,
    pub co: Vec<u32>,
}

#[inline(always)]
pub(crate) fn preprocess(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
) -> Prepared {
    let nv = challenge.num_variables;
    let _ = save_solution(&Solution { variables: vec![false; nv] });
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

use rand::Rng;

/// Point d'entrée du moteur T4 : mêmes defaults que `Hparams::for_t4()`
/// (max_reinits=15) que l'ancêtre engine_b, surchargeables par hp_json.
pub fn solve(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    hyperparameters: &Option<Map<String, Value>>,
) -> Result<()> {
    let hp = Hparams::for_t4().merge_user(hyperparameters.as_ref());
    solve_t4(challenge, save_solution, &hp)
}

fn solve_t4(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    hp: &Hparams,
) -> Result<()> {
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
    } = preprocess(challenge, save_solution);

    let max_fuel = hp.max_fuel_high.unwrap_or(160_000_000_000.0);

    let avg_clause_size = cl.len() as f64 / nc as f64;
    let difficulty_factor = density * avg_clause_size.sqrt();
    let scale_factor = if nv > 25000 { 1.5 } else { 1.0 };
    let base_fuel = (2000.0 + 100.0 * difficulty_factor) * (nv as f64).sqrt() * scale_factor;
    let flip_fuel = (200.0 + difficulty_factor) / scale_factor;
    let remaining = (max_fuel - base_fuel).max(0.0);
    let max_flips = if flip_fuel > 0.0 { (remaining / flip_fuel) as usize } else { 0 };

    let nad = 1.0;
    let random_threshold = if nv >= 30000 { 0.01 } else { 0.003 };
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

    let mut num_good = vec![0u8; nc];
    let mut unsat_list: Vec<u32> = Vec::with_capacity(nc);
    let mut unsat_pos = vec![u32::MAX; nc];

    for c in 0..nc {
        let s = co[c] as usize;
        let e = co[c + 1] as usize;
        let mut g = 0u8;
        for j in s..e {
            let l = cl[j];
            let v = (l.abs() - 1) as usize;
            if (l > 0 && vars[v]) || (l < 0 && !vars[v]) { g += 1; }
        }
        num_good[c] = g;
        if g == 0 {
            unsat_pos[c] = unsat_list.len() as u32;
            unsat_list.push(c as u32);
        }
    }

    if unsat_list.is_empty() {
        let _ = save_solution(&Solution { variables: vars });
        return Ok(());
    }

    let w = vec![1u8; nc];

    let large_problem_scale = ((nv as f64 - 25000.0) / 35000.0).max(0.0).min(1.0);
    let base_interval = 60.0 - 30.0 * large_problem_scale;
    let min_interval = if large_problem_scale > 0.0 { 15.0 } else { 25.0 };
    let density_factor_ci = if density > 4.0 { 1.2 } else { 1.0 };
    let check_interval = hp.check_interval
        .unwrap_or((base_interval * density_factor_ci * (1.0 + (density / 3.0).ln().max(0.0))).max(min_interval) as usize);

    let mut last_check_residual = unsat_list.len();
    let mut rounds = 0usize;
    let mut stagnation = 0usize;
    let stagnation_limit_t4 = hp.stagnation_limit.unwrap_or(3);

    let probs_break: [u32; 16] = [2535, 551, 233, 127, 80, 55, 41, 30, 24, 19, 16, 13, 11, 9, 8, 7];

    const REINIT_STAGNATION: usize = 2_000_000;
    const REINIT_MIN_UNSAT: usize = 10;
    let max_reinits = hp.max_reinits.unwrap_or(5);

    let mut best_unsat = unsat_list.len();
    let mut best_vars = vars.clone();
    let mut stagnation_count: usize = 0;
    let mut reinit_count: usize = 0;

    const N_BON_RESTARTS: usize = 5;
    let mut bon_candidate = vec![false; nv];
    let mut bon_num_good = vec![0u8; nc];

    unsafe {
        loop {
            if rounds >= max_flips { break; }
            if unsat_list.is_empty() { break; }

            if stagnation_count >= REINIT_STAGNATION && best_unsat >= REINIT_MIN_UNSAT && reinit_count < max_reinits {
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

                num_good.fill(0);
                for c in 0..nc {
                    let s = co[c] as usize;
                    let e = co[c + 1] as usize;
                    let mut g = 0u8;
                    for j in s..e {
                        let l = cl[j];
                        let v = (l.abs() - 1) as usize;
                        if (l > 0 && vars[v]) || (l < 0 && !vars[v]) { g += 1; }
                    }
                    num_good[c] = g;
                }

                unsat_list.clear();
                unsat_pos.fill(u32::MAX);
                for c in 0..nc {
                    if num_good[c] == 0 {
                        unsat_pos[c] = unsat_list.len() as u32;
                        unsat_list.push(c as u32);
                    }
                }

                best_unsat = unsat_list.len();
                best_vars.copy_from_slice(&vars);
                stagnation_count = 0;
            }

            if rounds % check_interval == 0 && rounds > 0 {
                let progress = last_check_residual as i64 - unsat_list.len() as i64;

                if progress <= 0 {
                    stagnation += 1;

                    if stagnation >= stagnation_limit_t4 {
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

                            let was_true = *vars.get_unchecked(v);
                            let (is, ie) = if was_true {
                                (*p_bound.get_unchecked(v) as usize, *all_off.get_unchecked(v + 1) as usize)
                            } else {
                                (*all_off.get_unchecked(v) as usize, *p_bound.get_unchecked(v) as usize)
                            };
                            let (ds, de) = if was_true {
                                (*all_off.get_unchecked(v) as usize, *p_bound.get_unchecked(v) as usize)
                            } else {
                                (*p_bound.get_unchecked(v) as usize, *all_off.get_unchecked(v + 1) as usize)
                            };

                            for k in is..ie {
                                let c = *all_data.get_unchecked(k) as usize;
                                let ng = *num_good.get_unchecked(c);
                                if ng == 0 {
                                    let pos = *unsat_pos.get_unchecked(c) as usize;
                                    let last_idx = unsat_list.len() - 1;
                                    let last_c = *unsat_list.get_unchecked(last_idx) as usize;
                                    *unsat_list.get_unchecked_mut(pos) = last_c as u32;
                                    *unsat_pos.get_unchecked_mut(last_c) = pos as u32;
                                    *unsat_pos.get_unchecked_mut(c) = u32::MAX;
                                    unsat_list.pop();
                                }
                                *num_good.get_unchecked_mut(c) = ng + 1;
                            }

                            for k in ds..de {
                                let c = *all_data.get_unchecked(k) as usize;
                                let ng = *num_good.get_unchecked(c);
                                *num_good.get_unchecked_mut(c) = ng - 1;
                                if ng == 1 {
                                    *unsat_pos.get_unchecked_mut(c) = unsat_list.len() as u32;
                                    unsat_list.push(c as u32);
                                }
                            }
                            *vars.get_unchecked_mut(v) = !was_true;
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
                let i2 = (rand_val >> 32) % uc;
                let c1 = *unsat_list.get_unchecked(i1) as usize;
                let c2 = *unsat_list.get_unchecked(i2) as usize;
                if *w.get_unchecked(c1) >= *w.get_unchecked(c2) { c1 } else { c2 }
            };

            let cs = *co.get_unchecked(cid) as usize;
            let ce = *co.get_unchecked(cid + 1) as usize;
            let clen = ce - cs;

            if clen > 1 {
                let ri = rand_val % clen;
                cl.swap(cs, cs + ri);
            }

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
                    sad += (*num_good.get_unchecked(c) == 1) as usize;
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

            let v_idx = if zero_cnt > 0 {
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
            };

            let was_true = *vars.get_unchecked(v_idx);
            let (is, ie) = if was_true {
                (*p_bound.get_unchecked(v_idx) as usize, *all_off.get_unchecked(v_idx + 1) as usize)
            } else {
                (*all_off.get_unchecked(v_idx) as usize, *p_bound.get_unchecked(v_idx) as usize)
            };
            let (ds, de) = if was_true {
                (*all_off.get_unchecked(v_idx) as usize, *p_bound.get_unchecked(v_idx) as usize)
            } else {
                (*p_bound.get_unchecked(v_idx) as usize, *all_off.get_unchecked(v_idx + 1) as usize)
            };

            for k in is..ie {
                let c = *all_data.get_unchecked(k) as usize;
                let ng = *num_good.get_unchecked(c);
                if ng == 0 {
                    let pos = *unsat_pos.get_unchecked(c) as usize;
                    let last_idx = unsat_list.len() - 1;
                    let last_c = *unsat_list.get_unchecked(last_idx) as usize;
                    *unsat_list.get_unchecked_mut(pos) = last_c as u32;
                    *unsat_pos.get_unchecked_mut(last_c) = pos as u32;
                    *unsat_pos.get_unchecked_mut(c) = u32::MAX;
                    unsat_list.pop();
                }
                *num_good.get_unchecked_mut(c) = ng + 1;
            }

            for k in ds..de {
                let c = *all_data.get_unchecked(k) as usize;
                let ng = *num_good.get_unchecked(c);
                *num_good.get_unchecked_mut(c) = ng - 1;
                if ng == 1 {
                    *unsat_pos.get_unchecked_mut(c) = unsat_list.len() as u32;
                    unsat_list.push(c as u32);
                }
            }

            *vars.get_unchecked_mut(v_idx) = !was_true;
            rounds += 1;

            let cur = unsat_list.len();
            if cur < best_unsat {
                best_unsat = cur;
                best_vars.copy_from_slice(&vars);
                stagnation_count = 0;
            } else {
                stagnation_count += 1;
            }
        }
    }

    let final_vars = if unsat_list.is_empty() { vars } else { best_vars };
    let _ = save_solution(&Solution { variables: final_vars });

    Ok(())
}

}

mod engine_ag {
// Derived from c001_a115 / sat_hybrid_v3 by NVX; upstream ancestry and notices are retained.
// ══════════════════════════════════════════════════════════════════════════════════════
// engine_ag — t4 / i28 · brick=codegen:empty_list_degenerate_guard · strategy=replace (BAKE)
// ══════════════════════════════════════════════════════════════════════════════════════
// Copie LITTÉRALE d'`engine_af` (t4/i27, ver 4445, sha `0460511e11`) avec `DEFAULT_VARIANT`
// 0 → 2 : **UNE SEULE CONSTANTE CHANGE**. Bake du survivant de la cascade ZL/LM MESURÉE
// (jobs 25656-25659, travail fixe 400 M, M13 ; byte-identité 4/4 `md5(sonde)=90fd5db6…`,
// `bundle_quality` sonde 156 250, 32/32, 0 invalide) :
//   arm 0 `A_ctrl`   = champion i26 VERBATIM ......... 78,51 s   (ancre intra-binaire)
//   arm 1 `V_zlfree` = gardes RMW, classe 2×/flip .... 78,01 s   −0,50 s = 1 pas de grille
//                                                                 ⇒ **NON RÉSOLU**
//   arm 2 `V_lmfree` = garde `sad3 lmin>0`, 1×/flip .. 75,51 s   **−3,00 s = −3,82 %**
//   arm 3 `V_both`   = composition .................... 75,51 s   = arm 2 (Δ **0,00 s**)
// ⇒ le bundle n'est PAS *mesuré* strictement meilleur que le meilleur arm simple ⇒ on bake
// l'arm SIMPLE (arm 2). `ZL` reste `false` en production : deux mesures indépendantes le
// donnent nul (seul : 1 pas de grille, sous le gate de 1,0 s ; en composition sur `LM` :
// Δ = 0,00 s EXACT).
// ⚠️ Le pronostic pré-enregistré d'i27 (arm 1 PORTEUR / arm 2 FAIBLE-À-NUL, fondé sur la
// pondération par la FRÉQUENCE — RMW 2×/flip vs scan 1×/flip) est **RÉFUTÉ PAR LA MESURE,
// exactement à l'envers**. Ni le compte de blocs STATIQUE (déjà réfuté par i25) ni la
// FRÉQUENCE d'exécution seule ne prédisent le gain. Les arms 0/1/3 restent atteignables
// par `sel_variant`.
//
// ── en-tête d'origine (i27 / `engine_af`), conservé ───────────────────────────────────
// COPIE d'`engine_ae` (t4/i26, ver 4443, sha `1c23749875`, CHAMPION PROD 144 020 ms).
// Delta = DEUX const-génériques neufs (`ZL`, `LM`) qui retirent les TROIS gardes de
// dégénérescence « liste d'occurrences vide » du chemin dominant. Corps LITTÉRALEMENT
// partagés par macro (`ru_body!`, `su_body!`, `fused_body!`) ⇒ byte-identité PAR
// CONSTRUCTION entre l'ancre et les variantes.
//
// ══════════════════════════════════════════════════════════════════════════════════════
// CENSUS PONDÉRÉ PAR LA FRÉQUENCE — re-tiré sur le binaire CHAMPION ver 4443
// ══════════════════════════════════════════════════════════════════════════════════════
// Monomorphisation championne identifiée PAR LE BINAIRE (arm `TCS=true, TCR=true` ⇒ ni
// `shr $0x2` ni `shr $0x3` dans sa fenêtre ; les 6 occurrences résiduelles du binaire
// tombent toutes dans les 3 autres arms) = fenêtre `0x152c8b`–`0x154dd0`, back-edge du
// hot flip `0x154dc8 → 0x152c8b`.
//
// **AMAS ⑦ = LES GARDES DE DÉGÉNÉRESCENCE `liste vide`.** Trois sites, tous franchis
// sur le chemin DOMINANT, jamais touchés en 26 iters, hors dead-list :
//   · `0x1545cf` `cmp %rsi,%r9 ; jne 1545f0` puis `mov ; jmp 1548d0` = `if len != 0`
//     de `rmw_inc` — TERMINE le bloc instrumenté `0x154550` et crée le stub de saut ;
//   · `0x154909` `cmp %r14d,0x60(%rsp) ; je 154bc9` = `if len != 0` de `rmw_dec` — le
//     bloc instrumenté `0x1548d3` (fuel **2**) n'existe QUE pour héberger cette garde ;
//   · `0x1531e6` `test %rax,%rax ; je 1535a1` = `if lmin > 0` de `sad3` (précédé de
//     DEUX `cmovb` qui calculent `lmin` et ne servent QU'À ça) — il force le calcul du
//     max `n` à vivre dans un bloc instrumenté SÉPARÉ, `0x153207` (fuel 5, deux `cmova`).
//
// 🔑 FRÉQUENCE (le prédicteur corrigé par i25 — cf `bricks.md`, « le compte de blocs
//    STATIQUE n'est PAS le prédicteur ») : les deux gardes RMW sont franchies **2×/flip**,
//    soit EXACTEMENT la classe de site qui a payé **−4,85 %** à i25 ; la garde `sad3` est
//    à **1×/flip**, la classe qui a rendu **0,00 %**. La cascade sépare donc les deux et
//    l'arm 3 mesure la composition (clause (4) : un arm nul n'est PAS neutre en
//    composition, et son signe n'est pas prédictible — i21 −→ +1,18 %, i24 −→ −1,77 %).
//
// ══════════════════════════════════════════════════════════════════════════════════════
// MÉCANISME — LA SENTINELLE (ce qui rend le retrait LICITE)
// ══════════════════════════════════════════════════════════════════════════════════════
// Les trois gardes existent pour une seule et même raison : quand une liste d'occurrences
// est VIDE, son offset `o_j` (resp. `start`) peut valoir `all_data.len()`, et les voies
// MORTES du déroulage masqué rabattent leur indice de lecture PRÉCISÉMENT sur cet offset
// (`kr = (kk & msz) | (start & !msz)` ⇒ `start` ; `o_j + (t & m_j)` ⇒ `o_j`). L'indice
// maximal atteignable est donc EXACTEMENT `all_data.len()` — jamais au-delà.
// ⇒ **UNE seule case sentinelle** appendue à `all_data` (hors boucle chaude, 1× par nonce)
//   rend ces lectures IN-BOUNDS, et les gardes deviennent RETIRABLES.
// ⭐ La VALEUR lue n'a aucune importance : elle est immédiatement ET-masquée à zéro
//   (`c = (c_raw & msz) | (ncg & !msz)` ⇒ `ncg = nc` = la poubelle `num_good[nc]` déjà
//   établie par `P_rmw_branchless_garbage_slot` ; `sad_hit(..) & m_j` ⇒ 0).
//
// ÉQUIVALENCE D'ÉTAT, cas par cas (⇒ trajectoire BYTE-IDENTIQUE) :
//   · `rmw_*`, `len == 0` : l'ancre ne fait RIEN. La variante exécute UN tour dont les 8
//     voies sont TOUTES mortes (`kk >= stop` pour tout `kk >= start = stop`) ⇒ `c = nc`
//     (poubelle, `wrapping_add`/`wrapping_sub`), `cond = 0` ⇒ `*ulen` INCHANGÉ,
//     `pos = wpos = 0` ⇒ `ubuf[0]` et `cpos[nc32]` (poubelles existantes). `num_good[0..nc]`,
//     `ubuf[1..=ulen]`, `cpos[0..nc]` et `ulen` sont donc byte-identiques. Le latch
//     `base += RU ; base >= stop` sort après CE tour (`start + 8 >= start`).
//   · `sad3`, `lmin == 0` : l'ancre retombe sur la queue « arm 1 » (préfixe entrelacé +
//     3 boucles scalaires) qui calcule les sad EXACTS. La variante reste dans la boucle
//     fusionnée : pour la voie vide `m_j = 0` à tout `t` ⇒ lecture en `o_j` (sentinelle)
//     et contribution 0 ⇒ `s_j = 0` = le sad exact d'une liste vide. Pour les voies non
//     vides le masque est celui déjà prouvé par i9/i10. Si `n == 0` (les TROIS vides) le
//     do-while fait un tour entièrement masqué et rend `(0,0,0)`, comme l'ancre.
//   · Aucun `rng.gen` n'est ajouté, retiré ni déplacé, dans AUCUN des trois cas.
//
// FRÉQUENCE du cas dégénéré (donc du coût des tours morts ajoutés) : `nc*3/nv/2 ≈ 6,4`
// occurrences par (variable, polarité) ⇒ P(liste vide) ≈ e^(−6,4) ≈ **0,17 %**, soit
// ~8 variables sur 5 000 — conforme au commentaire d'i25. Négligeable devant le retrait.
//
// ⛔ ORTHOGONALITÉ AUX 7 ROWS DE LA DEAD-LIST t4 :
//   · `compute_alu_idiv_strength_reduction` (167) : ici on ne remplace AUCUNE arithmétique,
//     on RETIRE des blocs instrumentés (famille `P_basic_block_reduction`, 6 bakes PROD).
//   · `codegen:rmw_constant_block_count` (237) : le nombre de tours reste `ceil(len/RU)`,
//     DONNÉE-DÉPENDANT — sauf dans le cas `len == 0` où il passe de 0 à 1, à 0,17 % de
//     fréquence. Ce n'est PAS un `NB` constant, et le PAS reste `RU = 8` (dead 235 :
//     la loi de l'over-read est monotone en ratio pas/`len`, ici INCHANGÉ sur 99,83 %).
//   · `codegen:branchless_selection_tree` (i19) / `zero_break_path_flatten` (i21) : autre
//     site (l'arbre de sélection de `v_idx`), non touché.
//   · `brick:kick_handler_optim` (230) : le kick est épinglé `RU = 0, TC = false, ZL = false`
//     dans TOUS les arms ⇒ corps VERBATIM, l'iter reste MONO-AXE.
//   · `hp:flip_budget_truncation` (233) : aucun HP touché.
//
// ⭐ LES 3 CLAUSES DE LA LOI DE COÛT DU TRACK :
//   (1) CATÉGORIE ENTIÈRE — l'arm 3 vide les TROIS sites, il ne reste AUCUNE garde de
//       dégénérescence de liste sur le chemin dominant.
//   (2) COMPLÉTUDE, par catégorie ET PAR SITE CHAUD — les arms 1 et 2 sont des retraits
//       PARTIELS (par site chaud : l'arm 1 vide la classe RMW EN ENTIER, l'arm 2 la classe
//       scan EN ENTIER) ⇒ chacun est complet à son échelle, l'arm 3 l'est globalement.
//   (3) GRATUIT EN INSTRUCTIONS — on n'ENLÈVE que : un bloc instrumenté COMPLET
//       (`0x1548d3`), un second (`0x153207`) par fusion dans son prédécesseur, deux
//       `cmovb` (calcul de `lmin`, qui ne sert QU'À la garde), trois `cmp`/`jcc` et un
//       stub `mov`/`jmp`. Rien n'est ajouté dans la boucle : la sentinelle est UN `push`
//       par nonce, hors boucle chaude.
//
// ══════════════════════════════════════════════════════════════════════════════════════
// CASCADE (travail fixe, `probe_max_flips`) — `sel_variant`
// ══════════════════════════════════════════════════════════════════════════════════════
//   0 `A_ctrl`   `ZL=false, LM=false` = `engine_ae` arm 3 VERBATIM = **CHAMPION PROD
//                144 020 ms** ⇒ l'ancre intra-binaire EST le champion, pas une recopie.
//   1 `V_zlfree` `ZL=true , LM=false` = gardes `len != 0` des DEUX RMW retirées (2×/flip).
//   2 `V_lmfree` `ZL=false, LM=true ` = garde `lmin > 0` de `sad3` retirée (1×/flip).
//   3 `V_both`   `ZL=true , LM=true ` = composition — SEUL arm qui vide la catégorie.
//
// PRONOSTIC PRÉ-ENREGISTRÉ (à confronter à la mesure, jamais à lui substituer) : arm 1
// PORTEUR (classe RMW, 2×/flip, 1 bloc entier + 1 stub), arm 2 FAIBLE-à-NUL (classe scan,
// 1×/flip — la classe qui a rendu 0,00 % à i25), arm 3 ≥ arm 1. Règle de bake INCHANGÉE :
// baker le bundle SSI il est MESURÉ strictement meilleur que le meilleur arm simple.
//
// ══════════════════════════════════════════════════════════════════════════════════════

// ══════════════════════════════════════════════════════════════════════════════════════

use anyhow::Result;
use rand::Rng;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use tig_challenges::satisfiability::*;

use super::engine_e::{preprocess, Prepared};

#[derive(Default, Clone, Debug, Serialize, Deserialize)]
pub struct Hparams {
    pub check_interval: Option<usize>,
    pub stagnation_limit: Option<usize>,
    pub max_fuel_high: Option<f64>,
    pub max_reinits: Option<usize>,
    /// 0 = A_ctrl (`engine_r` V_notie VERBATIM) · 1 = V_c3 (chemin `clen == 3` déroulé).
    pub sel_variant: Option<u64>,
    /// Renseigné ⇒ MODE SONDE (remplace `max_flips`). Absent ⇒ PRODUCTION.
    pub probe_max_flips: Option<u64>,
}

/// Arm retenu en PRODUCTION. **BAKÉ À 2 = V_fuse_max** (iter t4/i10).
///
/// Lignage des bakes : i6 `engine_q` `DEFAULT_VARIANT=4` (V_both) → i7 `engine_r`
/// `DEFAULT_VARIANT=1` (V_notie, 290 030 ms) → i8 `engine_t` `DEFAULT_VARIANT=1` (V_c3,
/// 259 530 ms) → **i10 `engine_u` `DEFAULT_VARIANT=2` (V_fuse_max)**.
///
/// VERDICT DU SCREENING i9 (ver 4412, travail fixe 400 M flips, M13, sérialisé sur la même
/// machine, résolution ±0,31 %) — `md5(PER_NONCE_QUALITIES)` =
/// `90fd5db67420a1368380506875d8990d` IDENTIQUE sur les 3 arms, 32/32, 0 invalide :
///   arm 0 `A_ctrl`      140,02 s              (ancre intra-binaire = `engine_t` V_c3 verbatim)
///   arm 1 `V_fuse_min`  131,52 s  (−6,07 %)   fusion du préfixe commun, 0 accès ajouté
///   arm 2 `V_fuse_max`  123,02 s  (−12,14 %)  boucle unique jusqu'au max, over-read masqué
/// ⭐ **arm 2 gagne MALGRÉ ~+35 % de gathers redondants** ⇒ le coût est dominé par le NOMBRE
/// DE BLOCS EXÉCUTÉS, strictement au-dessus du nombre d'accès mémoire. 2ᵉ expérience
/// discriminante du track après i8 ; elle tranche dans le sens de `P_basic_block_reduction`.
///
/// Conséquence : un bench `hp={}` mesure DIRECTEMENT le candidat et valide le bake en
/// même temps ; l'ancre A_ctrl reste atteignable par `sel_variant=0`.
/// **BAKÉ À 2 = `V_rmw8`** (iter t4/i12), survivant de la cascade de screening i11.
///
/// VERDICT DU SCREENING i11 (ver 4415, travail fixe 400 M flips, M13, sérialisé,
/// résolution ±0,31 %) — `md5(PER_NONCE_QUALITIES)` = `90fd5db67420a1368380506875d8990d`
/// IDENTIQUE sur les 3 arms (= la signature de sonde PRÉ-ENREGISTRÉE), 32/32, 0 invalide :
///   arm 0 `A_ctrl`  121,52 s              (ancre intra-binaire = `engine_u` FUSE=2 verbatim)
///   arm 1 `V_rmw4`  109,52 s  (−9,87 %)   pas de 4 ⇒ 2 blocs / RMW, 8 voies
///   arm 2 `V_rmw8`  109,02 s  (−10,29 %)  pas de 8 ⇒ 1 bloc  / RMW, 8 voies
///
/// ⭐ **BORNE DU MODÈLE DE COÛT** — arm1 et arm2 exécutent le MÊME nombre d'accès (8 voies)
/// et ne diffèrent QUE par le compte de blocs (2 vs 1) : l'écart n'est que de **−0,46 %**,
/// alors que la suppression du remainder (arm0 → arm1) vaut **−9,87 %**. ⇒ le gain vient de
/// la **SUPPRESSION DU REMAINDER À COMPTE VARIABLE**, PAS d'une minimisation monotone du
/// nombre de blocs. La chaîne de dépendance SÉRIELLE sur `*ulen` (SACRÉE) borne le
/// déroulage : au-delà de la disparition du remainder, les blocs cessent d'être le mur.
/// `P_basic_block_reduction` est donc **VRAI mais SATURANT**.
///
/// ⭐ VERDICT DU SCREENING i13 (id 4136, ver 4422, travail fixe 400 M, M13, sérialisé,
/// jobs 25559-25562, 32/32 0-invalide, `md5(PER_NONCE)=90fd5db6…` IDENTIQUE 4/4) — il fonde
/// l'acquis `SU=4` baké par i16 et épinglé ici sur les trois arms :
///   arm 0 `A_ctrl` 110,52 s             `engine_v` RU=8 verbatim, remainder LLVM intact
///   arm 1 `V_su4`   98,51 s  (−10,86 %) ⭐ SURVIVANT — ≈ 3 blocs, over-read ≈ +14 %
///   arm 2 `V_su8`   99,01 s  (−10,41 %)  ≈ 2 blocs, over-read ≈ +52 %
///   arm 3 `V_su16` 130,01 s  (+17,63 %)  1 bloc — RÉGRESSION ⇒ dead-list 235
/// ⭐⭐ BORNE : le corollaire i9 « minimiser les accès est SUBORDONNÉ à minimiser les blocs »
/// n'est VRAI QUE TANT QUE L'OVER-READ RESTE PETIT. Le gain en blocs SATURE (i11 : 2→1 bloc
/// à accès égaux = −0,46 %) tandis que le coût en ACCÈS croît LINÉAIREMENT. RÈGLE : prendre
/// le PLUS PETIT pas qui supprime le remainder, JAMAIS surenchérir ; ne pas proposer un pas
/// ≥ 2× le compte de tours moyen du site.
///
/// ⭐ BAKE i16 (id 4142) — le screening i13 s'est TRANSMIS À LA PROD : `SU=4` a donné
/// **180 020 ms** (n=2 : 180 020 / 180 520) contre 199 530 ms pour i12, soit **−9,78 %**
/// pour −10,86 % à travail fixe ⇒ **taux de transmission ≈ 90 %**, 6ᵉ bake consécutif
/// réussi de ce lignage. Q=218 750 EXACT, 32/32, `md5(PER_NONCE)=6817a1ae…` = **7ᵉ moteur
/// consécutif à trajectoire byte-identique** ⇒ gain 100 % TEMPS PUR.
///
/// ⭐ BAKE i20 — le screening i19 a désigné **l'arm 1 `V_nobc`** : cascade 4 arms à travail
/// fixe 400 M (jobs 25607-25610, M13 sérialisés, ver 4433), `md5(PER_NONCE)=90fd5db6…`
/// **IDENTIQUE 4/4**, 32/32, 0 invalide ⇒ gate de byte-identité PASSÉ sur les deux
/// transformations. Mesures : arm 0 `A_ctrl` 91,52 s · **arm 1 `V_nobc` 89,51 s = −2,20 %**
/// · arm 2 `V_selfree` 95,01 s = **+3,81 % REGRESSION** · arm 3 `V_both` 93,01 s = +1,63 %.
/// ⇒ `DEFAULT_VARIANT = 1` : `hp={}` route sur `V_nobc`. **UNE SEULE CONSTANTE CHANGE**
/// entre i19 et i20 (`diff` = 1 ligne de code + commentaires).
// BAKE i22 : routage de `hp={}` sur l'arm 1 (`V_wtfree`), SURVIVANT de la cascade i21
// (85,01 s vs ancre 89,52 s = **−5,04 %** à travail fixe 400 M, `md5(sonde)` identique 4/4).
// ⚠️ On bake l'arm 1 SEUL, PAS l'arm 3 (`V_both` = 86,01 s, soit **+1,18 % PIRE** que l'arm 1 :
// composer le `ZF` null par-dessus le `WT` gagnant COÛTE, cf i21 §9.b).
//
// ⭐ BAKE i24 (id 4154) — DÉPOUILLEMENT DE LA CASCADE i23 (ver 4439, jobs 25630-25633, M13,
// travail fixe 400 M, `md5(PER_NONCE)=90fd5db6…` **IDENTIQUE 4/4**, 32/32, 0 invalide) :
//   arm 0 `A_ctrl`   85,51 s            (= champion i22 `engine_ab` V_wtfree VERBATIM)
//   arm 1 `V_c3div`  84,51 s  (−1,17 %)  diamant de bypass `div r64` + division supprimés
//   arm 2 `V_sgfree` 85,51 s  ( 0,00 %)  **NULL À L'UNITÉ D'HORLOGE** — pronostic pré-enregistré CONFIRMÉ
//   arm 3 `V_both`   83,01 s  (−2,92 %) ⭐ **SURVIVANT** — baké ici
// ⭐⭐ FAIT NEUF : la composition est **SUPER-ADDITIVE**. arm3 (−2,92 %) est **−1,77 % MEILLEUR**
// que arm1 seul (−1,17 %) alors que arm2 seul est NUL à l'unité d'horloge. La clause (4) d'i21
// (« un arm nul n'est pas neutre en composition ») est donc CONFIRMÉE DANS SON ÉNONCÉ mais
// **INVERSÉE DANS SON SIGNE** : en i21 le nul COÛTAIT (+1,18 %), ici il RAPPORTE (−1,77 %).
// ⇒ un arm nul n'est ni neutre ni systématiquement nuisible : **il faut le MESURER en
// composition, jamais extrapoler le signe d'un précédent.** Le bake du BUNDLE est licite ici
// précisément parce que la règle d'i21 est SATISFAITE : le bundle est mesuré STRICTEMENT
// meilleur (1,5 s = 3 pas de grille d'horloge) que le meilleur arm simple.
// ⇒ `DEFAULT_VARIANT = 3` : `hp={}` route sur `V_both`. **UNE SEULE CONSTANTE CHANGE**
// entre i23 et i24 (`diff` = 1 ligne de code + commentaires).
// ═══ i25 (`engine_ad`) — CASCADE `TC`, ancre = CHAMPION i24 ═══════════════════════════
// `DEFAULT_VARIANT = 0` ⇒ `hp={}` route sur `A_ctrl` = `engine_ac` `V_both` VERBATIM
// (`CD=true, SG=true, TCS=false, TCR=false`) = le CHAMPION PROD 152 020 ms (i24, id 4154,
// ver 4440). L'ancre intra-binaire EST le champion, pas une recopie.
// ═══ i26 (`engine_ae`) — BAKE DU SURVIVANT ════════════════════════════════════════════
// `DEFAULT_VARIANT = 3` ⇒ `hp={}` route sur `V_tc_both` (`TCS=true, TCR=true`), mesuré
// **78,01 s vs 82,51 s** pour l'ancre au screening travail-fixe 400 M (−5,45 %, md5 sonde
// identique). L'ancre i24 reste atteignable par `sel_variant=0`.
// ⛔ C'EST LA SEULE LIGNE QUI DIFFÈRE D'`engine_ad` (hors commentaires).
// ═══ i27 (`engine_af`) — CASCADE `ZL`/`LM`, ancre = CHAMPION i26 ══════════════════════
// `DEFAULT_VARIANT = 0` ⇒ `hp={}` routait sur `A_ctrl` = `engine_ae` arm 3 VERBATIM = le
// CHAMPION PROD 144 020 ms (i26, id 4158, ver 4443). Screening 25656-25659 : cf en-tête.
// ═══ i28 (`engine_ag`) — BAKE DU SURVIVANT ════════════════════════════════════════════
// `DEFAULT_VARIANT = 2` ⇒ `hp={}` route sur `V_lmfree` (`ZL=false, LM=true`), mesuré
// **75,51 s vs 78,51 s** pour l'ancre au screening travail-fixe 400 M (**−3,82 %**, md5
// sonde identique 4/4). Arm SIMPLE et non bundle : `V_both` a mesuré 75,51 s = Δ 0,00 s
// vs `V_lmfree` ⇒ la règle « baker le bundle SSI MESURÉ strictement meilleur » l'exclut.
// L'ancre i26 reste atteignable par `sel_variant=0`.
// ⛔ C'EST LA SEULE LIGNE QUI DIFFÈRE D'`engine_af` (hors commentaires).
const DEFAULT_VARIANT: u64 = 2;

pub fn solve(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    hyperparameters: &Option<Map<String, Value>>,
) -> Result<()> {
    let hp: Hparams = hyperparameters
        .as_ref()
        .and_then(|m| serde_json::from_value::<Hparams>(Value::Object(m.clone())).ok())
        .unwrap_or_default();

    match hp.sel_variant.unwrap_or(DEFAULT_VARIANT) {
        // 0 = A_ctrl : `engine_ae` arm 3 (`TCS=true, TCR=true`) VERBATIM = **CHAMPION
        //     PROD 144 020 ms** (i26, id 4158, ver 4443). `ZL=false, LM=false` ⇒ tokens
        //     IDENTIQUES à l'original : l'ancre intra-binaire EST le champion.
        0 => run_buf::<true, true, true, true, 2, 8, 1, 4, true, false, true, false, true, true, true, true, false, false>(challenge, save_solution, &hp),
        // 1 = V_zlfree : les DEUX gardes `len != 0` des boucles déroulées masquées de
        //     `rmw_inc` (`0x1545cf`) et `rmw_dec` (`0x154909`) disparaissent. Le bloc
        //     instrumenté `0x1548d3` — qui n'existe QUE pour héberger la seconde —
        //     s'évapore, et le stub `mov`/`jmp 1548d0` de la première aussi.
        //     ⭐ CLASSE À 2×/FLIP = celle qui a payé −4,85 % à i25.
        1 => run_buf::<true, true, true, true, 2, 8, 1, 4, true, false, true, false, true, true, true, true, true, false>(challenge, save_solution, &hp),
        // 2 = V_lmfree : la garde `lmin > 0` de `sad3` (`0x1531e6`) disparaît AVEC les
        //     deux `cmovb` qui calculaient `lmin` (ils ne servaient QU'À elle), et le
        //     calcul du max `n` fusionne dans son prédécesseur ⇒ le bloc instrumenté
        //     `0x153207` (fuel 5) s'évapore. La queue « arm 1 » de `sad3` devient du
        //     code mort pour cette monomorphisation.
        //     ⚠️ CLASSE À 1×/FLIP = celle qui a rendu 0,00 % à i25 ⇒ NULL plausible.
        2 => run_buf::<true, true, true, true, 2, 8, 1, 4, true, false, true, false, true, true, true, true, false, true>(challenge, save_solution, &hp),
        // 3 = V_both : composition — SEUL arm qui VIDE LA CATÉGORIE EN ENTIER (les trois
        //     gardes de dégénérescence du chemin dominant).
        //     ⛔ L'additivité n'est PAS présumée, elle est MESURÉE : clause (4) de la loi
        //     de coût — un arm nul n'est ni neutre ni de signe prédictible (i21 : le nul
        //     COÛTAIT +1,18 % ; i24 : le nul RAPPORTAIT −1,77 %). Sans cet arm, i24
        //     aurait baké la moitié du gain.
        _ => run_buf::<true, true, true, true, 2, 8, 1, 4, true, false, true, false, true, true, true, true, true, true>(challenge, save_solution, &hp),
    }
}

/// Décodage d'un littéral, const-générique sur l'arm.
///
/// ÉQUIVALENCE : `lp[i] = ((cl[i].abs()-1) as u32) << 1 | ((cl[i] > 0) as u32)` est une
/// BIJECTION sur `(v, pol)` (v < nv = 5000 < 2^31 ⇒ aucun débordement). `lp` est construit
/// dans le MÊME ordre que `cl` et subit EXACTEMENT les mêmes `swap` ⇒ à tout instant
/// `dv(lp,i) == cl[i].abs()-1` et `dpol(lp,i) == (cl[i] > 0)`.
#[inline(always)]
unsafe fn dv<const LP: bool>(cl: &[i32], lp: &[u32], i: usize) -> usize {
    if LP {
        (*lp.get_unchecked(i) >> 1) as usize
    } else {
        ((*cl.get_unchecked(i)).abs() - 1) as usize
    }
}

#[inline(always)]
unsafe fn dpol<const LP: bool>(cl: &[i32], lp: &[u32], i: usize) -> bool {
    if LP {
        (*lp.get_unchecked(i) & 1) == 1
    } else {
        *cl.get_unchecked(i) > 0
    }
}

/// Budget de flips — VERBATIM `engine_e`, sauf `probe_max_flips` qui le remplace.
#[inline(always)]
fn flips_budget(hp: &Hparams, nv: usize, density: f64, cl_len: usize, nc: usize) -> usize {
    if let Some(n) = hp.probe_max_flips {
        return n as usize;
    }
    let max_fuel = hp.max_fuel_high.unwrap_or(160_000_000_000.0);
    let avg_clause_size = cl_len as f64 / nc as f64;
    let difficulty_factor = density * avg_clause_size.sqrt();
    let scale_factor = if nv > 25000 { 1.5 } else { 1.0 };
    let base_fuel = (2000.0 + 100.0 * difficulty_factor) * (nv as f64).sqrt() * scale_factor;
    let flip_fuel = (200.0 + difficulty_factor) / scale_factor;
    let remaining = (max_fuel - base_fuel).max(0.0);
    if flip_fuel > 0.0 { (remaining / flip_fuel) as usize } else { 0 }
}

/// `check_interval` — VERBATIM `engine_e`.
#[inline(always)]
fn check_interval_of(hp: &Hparams, nv: usize, density: f64) -> usize {
    let large_problem_scale = ((nv as f64 - 25000.0) / 35000.0).max(0.0).min(1.0);
    let base_interval = 60.0 - 30.0 * large_problem_scale;
    let min_interval = if large_problem_scale > 0.0 { 15.0 } else { 25.0 };
    let density_factor_ci = if density > 4.0 { 1.2 } else { 1.0 };
    hp.check_interval.unwrap_or(
        (base_interval * density_factor_ci * (1.0 + (density / 3.0).ln().max(0.0)))
            .max(min_interval) as usize,
    )
}

const PROBS_BREAK: [u32; 16] = [2535, 551, 233, 127, 80, 55, 41, 30, 24, 19, 16, 13, 11, 9, 8, 7];
const REINIT_STAGNATION: usize = 2_000_000;
const REINIT_MIN_UNSAT: usize = 10;
const N_BON_RESTARTS: usize = 5;
const NAD: f64 = 1.0;
/// Majorant de `clen` (3-SAT ⇒ clen ≤ 3) — borne les 3 tampons du scan fusionné.
const BUF: usize = 8;

// ══════════════════════════════════════════════════════════════════════════════════════
// ARMS 0 et 3 — CONTENEUR `Vec` D'ORIGINE (`engine_e` verbatim ; LP = littéraux prédécodés)
// ══════════════════════════════════════════════════════════════════════════════════════
#[allow(dead_code)]
fn run_vec<const LP: bool>(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    hp: &Hparams,
) -> Result<()> {
    let Prepared {
        mut rng, nv, nc, density, p_cnt, n_cnt, all_off, p_bound, all_data, mut cl, co,
    } = preprocess(challenge, save_solution);

    // Construit une fois par nonce, HORS boucle chaude. Même longueur, même largeur que
    // `cl` ⇒ empreinte inchangée (la famille layout n'est pas convoquée).
    let mut lp: Vec<u32> = if LP {
        cl.iter().map(|&l| (((l.abs() - 1) as u32) << 1) | ((l > 0) as u32)).collect()
    } else {
        Vec::new()
    };

    let max_flips = flips_budget(hp, nv, density, cl.len(), nc);
    let random_threshold = if nv >= 30000 { 0.01 } else { 0.003 };
    let mut vars = vec![false; nv];
    for v in 0..nv {
        let np = p_cnt[v] as usize;
        let nn = n_cnt[v] as usize;
        if nn == 0 && np > 0 { vars[v] = true; continue; }
        if np == 0 && nn > 0 { continue; }
        let vad = if nn > 0 { np as f64 / nn as f64 } else { NAD + 1.0 };
        if vad <= NAD {
            vars[v] = rng.gen_bool(random_threshold);
        } else {
            let prob = (np as f64 + 0.25) / ((np + nn) as f64 + 1.2);
            vars[v] = rng.gen_bool(prob);
        }
    }

    let mut num_good = vec![0u8; nc];
    let mut unsat_list: Vec<u32> = Vec::with_capacity(nc);
    let mut unsat_pos = vec![u32::MAX; nc];

    unsafe {
        for c in 0..nc {
            let s = co[c] as usize;
            let e = co[c + 1] as usize;
            let mut g = 0u8;
            for j in s..e {
                let v = dv::<LP>(&cl, &lp, j);
                if dpol::<LP>(&cl, &lp, j) == *vars.get_unchecked(v) { g += 1; }
            }
            num_good[c] = g;
            if g == 0 {
                unsat_pos[c] = unsat_list.len() as u32;
                unsat_list.push(c as u32);
            }
        }
    }

    if unsat_list.is_empty() {
        let _ = save_solution(&Solution { variables: vars });
        return Ok(());
    }

    let w = vec![1u8; nc];
    let check_interval = check_interval_of(hp, nv, density);
    let mut last_check_residual = unsat_list.len();
    let mut rounds = 0usize;
    let mut stagnation = 0usize;
    let stagnation_limit_t4 = hp.stagnation_limit.unwrap_or(3);
    let max_reinits = hp.max_reinits.unwrap_or(15);

    let mut best_unsat = unsat_list.len();
    let mut best_vars = vars.clone();
    let mut stagnation_count: usize = 0;
    let mut reinit_count: usize = 0;
    let mut bon_candidate = vec![false; nv];
    let mut bon_num_good = vec![0u8; nc];

    unsafe {
        loop {
            if rounds >= max_flips { break; }
            if unsat_list.is_empty() { break; }

            if stagnation_count >= REINIT_STAGNATION && best_unsat >= REINIT_MIN_UNSAT && reinit_count < max_reinits {
                reinit_count += 1;
                let mut best_cand_unsat = usize::MAX;
                for _ in 0..N_BON_RESTARTS {
                    for v in 0..nv { bon_candidate[v] = false; }
                    for v in 0..nv {
                        let np = p_cnt[v] as usize;
                        let nn = n_cnt[v] as usize;
                        if nn == 0 && np > 0 { bon_candidate[v] = true; continue; }
                        if np == 0 && nn > 0 { continue; }
                        let vad = if nn > 0 { np as f64 / nn as f64 } else { NAD + 1.0 };
                        if vad <= NAD {
                            bon_candidate[v] = rng.gen_bool(random_threshold);
                        } else {
                            let prob = (np as f64 + 0.25) / ((np + nn) as f64 + 1.2);
                            bon_candidate[v] = rng.gen_bool(prob);
                        }
                    }
                    bon_num_good.fill(0);
                    for c in 0..nc {
                        let s = *co.get_unchecked(c) as usize;
                        let e = *co.get_unchecked(c + 1) as usize;
                        let mut g = 0u8;
                        for j in s..e {
                            let v = dv::<LP>(&cl, &lp, j);
                            if dpol::<LP>(&cl, &lp, j) == *bon_candidate.get_unchecked(v) { g += 1; }
                        }
                        bon_num_good[c] = g;
                    }
                    let cand_unsat = bon_num_good.iter().filter(|&&x| x == 0).count();
                    if cand_unsat < best_cand_unsat {
                        best_cand_unsat = cand_unsat;
                        vars.copy_from_slice(&bon_candidate);
                    }
                }

                num_good.fill(0);
                for c in 0..nc {
                    let s = *co.get_unchecked(c) as usize;
                    let e = *co.get_unchecked(c + 1) as usize;
                    let mut g = 0u8;
                    for j in s..e {
                        let v = dv::<LP>(&cl, &lp, j);
                        if dpol::<LP>(&cl, &lp, j) == *vars.get_unchecked(v) { g += 1; }
                    }
                    num_good[c] = g;
                }

                unsat_list.clear();
                unsat_pos.fill(u32::MAX);
                for c in 0..nc {
                    if num_good[c] == 0 {
                        unsat_pos[c] = unsat_list.len() as u32;
                        unsat_list.push(c as u32);
                    }
                }

                best_unsat = unsat_list.len();
                best_vars.copy_from_slice(&vars);
                stagnation_count = 0;
            }

            if rounds % check_interval == 0 && rounds > 0 {
                let progress = last_check_residual as i64 - unsat_list.len() as i64;
                if progress <= 0 {
                    stagnation += 1;
                    if stagnation >= stagnation_limit_t4 {
                        let kicks = if stagnation >= 8 { 6 } else { 3 };
                        for _ in 0..kicks {
                            if unsat_list.is_empty() { break; }
                            let rid = rng.gen::<usize>() % unsat_list.len();
                            let pcid = *unsat_list.get_unchecked(rid) as usize;
                            let pcs = *co.get_unchecked(pcid) as usize;
                            let pce = *co.get_unchecked(pcid + 1) as usize;
                            if pcs == pce { continue; }
                            let v = dv::<LP>(&cl, &lp, pcs + rng.gen::<usize>() % (pce - pcs));

                            let was_true = *vars.get_unchecked(v);
                            let (is, ie) = if was_true {
                                (*p_bound.get_unchecked(v) as usize, *all_off.get_unchecked(v + 1) as usize)
                            } else {
                                (*all_off.get_unchecked(v) as usize, *p_bound.get_unchecked(v) as usize)
                            };
                            let (ds, de) = if was_true {
                                (*all_off.get_unchecked(v) as usize, *p_bound.get_unchecked(v) as usize)
                            } else {
                                (*p_bound.get_unchecked(v) as usize, *all_off.get_unchecked(v + 1) as usize)
                            };

                            for k in is..ie {
                                let c = *all_data.get_unchecked(k) as usize;
                                let ng = *num_good.get_unchecked(c);
                                if ng == 0 {
                                    let pos = *unsat_pos.get_unchecked(c) as usize;
                                    let last_idx = unsat_list.len() - 1;
                                    let last_c = *unsat_list.get_unchecked(last_idx) as usize;
                                    *unsat_list.get_unchecked_mut(pos) = last_c as u32;
                                    *unsat_pos.get_unchecked_mut(last_c) = pos as u32;
                                    *unsat_pos.get_unchecked_mut(c) = u32::MAX;
                                    unsat_list.pop();
                                }
                                *num_good.get_unchecked_mut(c) = ng + 1;
                            }
                            for k in ds..de {
                                let c = *all_data.get_unchecked(k) as usize;
                                let ng = *num_good.get_unchecked(c);
                                *num_good.get_unchecked_mut(c) = ng - 1;
                                if ng == 1 {
                                    *unsat_pos.get_unchecked_mut(c) = unsat_list.len() as u32;
                                    unsat_list.push(c as u32);
                                }
                            }
                            *vars.get_unchecked_mut(v) = !was_true;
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
                let i2 = (rand_val >> 32) % uc;
                let c1 = *unsat_list.get_unchecked(i1) as usize;
                let c2 = *unsat_list.get_unchecked(i2) as usize;
                if *w.get_unchecked(c1) >= *w.get_unchecked(c2) { c1 } else { c2 }
            };

            let cs = *co.get_unchecked(cid) as usize;
            let ce = *co.get_unchecked(cid + 1) as usize;
            let clen = ce - cs;

            if clen > 1 {
                let ri = rand_val % clen;
                // La permutation est appliquée au tableau RÉELLEMENT LU par l'arm ; `lp`
                // étant une bijection de `cl` construite dans le même ordre, l'ordre
                // résultant est identique ⇒ trajectoire inchangée.
                if LP { lp.swap(cs, cs + ri); } else { cl.swap(cs, cs + ri); }
            }

            // ── SCAN-FUSION (P_fusion_single_pass, i2 KEPT) — INCHANGÉ ────────────────
            let mut zero_buf: [usize; BUF] = [0; BUF];
            let mut zero_cnt: usize = 0;
            let mut pw_weights: [u32; BUF] = [0; BUF];
            let mut pw_vars: [usize; BUF] = [0; BUF];
            let mut pw_cnt: usize = 0;
            let mut total_pw: u32 = 0;

            for j in cs..ce.min(cs + BUF) {
                let abs_l = dv::<LP>(&cl, &lp, j);
                let (os, oe) = if *vars.get_unchecked(abs_l) {
                    (*all_off.get_unchecked(abs_l) as usize, *p_bound.get_unchecked(abs_l) as usize)
                } else {
                    (*p_bound.get_unchecked(abs_l) as usize, *all_off.get_unchecked(abs_l + 1) as usize)
                };

                let mut sad = 0usize;
                for k in os..oe {
                    let c = *all_data.get_unchecked(k) as usize;
                    sad += (*num_good.get_unchecked(c) == 1) as usize;
                }

                if sad == 0 {
                    *zero_buf.get_unchecked_mut(zero_cnt) = abs_l;
                    zero_cnt += 1;
                }

                let pw = *PROBS_BREAK.get_unchecked(sad.min(15));
                *pw_weights.get_unchecked_mut(pw_cnt) = pw;
                *pw_vars.get_unchecked_mut(pw_cnt) = abs_l;
                total_pw += pw;
                pw_cnt += 1;
            }

            let v_idx = if zero_cnt > 0 {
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
                    if r < pw { chosen = *pw_vars.get_unchecked(i); break; }
                    r -= pw;
                }
                chosen
            };

            let was_true = *vars.get_unchecked(v_idx);
            let (is, ie) = if was_true {
                (*p_bound.get_unchecked(v_idx) as usize, *all_off.get_unchecked(v_idx + 1) as usize)
            } else {
                (*all_off.get_unchecked(v_idx) as usize, *p_bound.get_unchecked(v_idx) as usize)
            };
            let (ds, de) = if was_true {
                (*all_off.get_unchecked(v_idx) as usize, *p_bound.get_unchecked(v_idx) as usize)
            } else {
                (*p_bound.get_unchecked(v_idx) as usize, *all_off.get_unchecked(v_idx + 1) as usize)
            };

            for k in is..ie {
                let c = *all_data.get_unchecked(k) as usize;
                let ng = *num_good.get_unchecked(c);
                if ng == 0 {
                    let pos = *unsat_pos.get_unchecked(c) as usize;
                    let last_idx = unsat_list.len() - 1;
                    let last_c = *unsat_list.get_unchecked(last_idx) as usize;
                    *unsat_list.get_unchecked_mut(pos) = last_c as u32;
                    *unsat_pos.get_unchecked_mut(last_c) = pos as u32;
                    *unsat_pos.get_unchecked_mut(c) = u32::MAX;
                    unsat_list.pop();
                }
                *num_good.get_unchecked_mut(c) = ng + 1;
            }

            for k in ds..de {
                let c = *all_data.get_unchecked(k) as usize;
                let ng = *num_good.get_unchecked(c);
                *num_good.get_unchecked_mut(c) = ng - 1;
                if ng == 1 {
                    *unsat_pos.get_unchecked_mut(c) = unsat_list.len() as u32;
                    unsat_list.push(c as u32);
                }
            }

            *vars.get_unchecked_mut(v_idx) = !was_true;
            rounds += 1;

            let cur = unsat_list.len();
            if cur < best_unsat {
                best_unsat = cur;
                best_vars.copy_from_slice(&vars);
                stagnation_count = 0;
            } else {
                stagnation_count += 1;
            }
        }
    }

    // RÈGLE DURE : on retourne le MEILLEUR état suivi, jamais le courant.
    let final_vars = if unsat_list.is_empty() { vars } else { best_vars };
    let _ = save_solution(&Solution { variables: final_vars });
    Ok(())
}

// ══════════════════════════════════════════════════════════════════════════════════════
// ARMS 1, 2 et 4 — TAMPON PLAT 1-BASED (`ubuf[0]` = POUBELLE, `cpos[nc]` = POUBELLE)
//   BL=false ⇒ branches conservées (famille CONTENEUR seule)
//   BL=true  ⇒ masque plein + écritures inconditionnelles (famille BRANCHLESS)
// ══════════════════════════════════════════════════════════════════════════════════════
/// `sad(v)` = nombre de clauses CRITIQUES (`num_good == 1`) parmi les occurrences de `v`
/// dans sa polarité SATISFAISANTE. Extrait **VERBATIM** du chemin générique de `run_buf`
/// (mêmes bornes, même ordre de parcours, mêmes accès) et `#[inline(always)]` pour que la
/// spécialisation `clen == 3` reste straight-line.
#[inline(always)]
unsafe fn sad_of(
    all_off: &[u32],
    p_bound: &[u32],
    all_data: &[u32],
    num_good: &[u8],
    vars: &[bool],
    abs_l: usize,
) -> usize {
    let (os, oe) = if *vars.get_unchecked(abs_l) {
        (*all_off.get_unchecked(abs_l) as usize, *p_bound.get_unchecked(abs_l) as usize)
    } else {
        (*p_bound.get_unchecked(abs_l) as usize, *all_off.get_unchecked(abs_l + 1) as usize)
    };
    let mut sad = 0usize;
    for k in os..oe {
        let c = *all_data.get_unchecked(k) as usize;
        sad += (*num_good.get_unchecked(c) == 1) as usize;
    }
    sad
}

/// Bornes de la liste d'occurrences SATISFAISANTES de `abs_l` — extrait VERBATIM de la
/// tête de `sad_of` (même test, mêmes tableaux, même ordre) ⇒ aucune sémantique nouvelle.
#[inline(always)]
unsafe fn occ(all_off: &[u32], p_bound: &[u32], vars: &[bool], abs_l: usize) -> (usize, usize) {
    if *vars.get_unchecked(abs_l) {
        (*all_off.get_unchecked(abs_l) as usize, *p_bound.get_unchecked(abs_l) as usize)
    } else {
        (*p_bound.get_unchecked(abs_l) as usize, *all_off.get_unchecked(abs_l + 1) as usize)
    }
}

/// Contribution d'une occurrence au compte `sad` — le corps EXACT de `sad_of`.
#[inline(always)]
unsafe fn sad_hit(all_data: &[u32], num_good: &[u8], k: usize) -> usize {
    let c = *all_data.get_unchecked(k) as usize;
    (*num_good.get_unchecked(c) == 1) as usize
}

/// Les 3 scans `sad` du chemin `clen == 3`, const-génériques sur l'arm de fusion.
///
/// ÉQUIVALENCE (les 3 arms) : chaque somme parcourt EXACTEMENT le même multi-ensemble
/// d'occurrences `os..oe` que `sad_of`, et l'addition sur `usize` est
/// associative-commutative EXACTE ⇒ `s0`/`s1`/`s2` sont identiques À L'UNITÉ quel que
/// soit l'ordre. Tout est en LECTURE SEULE : aucune écriture d'état, **aucun `rng.gen`**
/// ⇒ trajectoire byte-identique par construction.
#[inline(always)]
unsafe fn sad3<const FUSE: u8, const SU: usize, const TC: bool, const LM: bool>(
    all_off: &[u32],
    p_bound: &[u32],
    all_data: &[u32],
    num_good: &[u8],
    vars: &[bool],
    a0: usize,
    a1: usize,
    a2: usize,
) -> (usize, usize, usize) {
    // ── arm 0 : A_ctrl — `engine_t` VERBATIM, 3 appels sérialisés ────────────────────
    if FUSE == 0 {
        return (
            sad_of(all_off, p_bound, all_data, num_good, vars, a0),
            sad_of(all_off, p_bound, all_data, num_good, vars, a1),
            sad_of(all_off, p_bound, all_data, num_good, vars, a2),
        );
    }

    let (o0, e0) = occ(all_off, p_bound, vars, a0);
    let (o1, e1) = occ(all_off, p_bound, vars, a1);
    let (o2, e2) = occ(all_off, p_bound, vars, a2);
    let (l0, l1, l2) = (e0 - o0, e1 - o1, e2 - o2);

    let (mut s0, mut s1, mut s2) = (0usize, 0usize, 0usize);

    // ── arm 2 : V_fuse_max — boucle UNIQUE, voies épuisées masquées ──────────────────
    // Une voie `j` épuisée (`t >= lj`) rabat son index sur `oj + 0` — donc TOUJOURS
    // à l'intérieur de sa propre liste d'occurrences, jamais hors de `all_data` — et
    // ET-masque sa contribution à 0. La garde `lmin > 0` exclut le cas dégénéré d'une
    // liste vide (où `oj` pourrait valoir `all_data.len()`), qui retombe sur l'arm 1.
    if FUSE == 2 {
        // ── CORPS FUSIONNÉ, DÉFINI UNE SEULE FOIS ────────────────────────────────────
        // `su_body!` puis `fused_body!` sont des macros : la voie GARDÉE (`LM = false`)
        // et la voie NON GARDÉE (`LM = true`) expansent LITTÉRALEMENT les mêmes tokens.
        // Le SEUL delta entre les deux arms est donc la PRÉSENCE de la garde `lmin > 0`
        // — aucune dérive de corps n'est possible, la byte-identité est structurelle.
        macro_rules! su_body { ($base:expr) => {{
            // `SU` est une constante ⇒ boucle intégralement déroulée, zéro latch.
            for u in 0..SU {
                let t = $base + u;
                let m0 = ((t < l0) as usize).wrapping_neg();
                let m1 = ((t < l1) as usize).wrapping_neg();
                let m2 = ((t < l2) as usize).wrapping_neg();
                s0 += sad_hit(all_data, num_good, o0 + (t & m0)) & m0;
                s1 += sad_hit(all_data, num_good, o1 + (t & m1)) & m1;
                s2 += sad_hit(all_data, num_good, o2 + (t & m2)) & m2;
            }
        }}; }

        macro_rules! fused_body { () => {{
            let n = l0.max(l1).max(l2);
            if SU > 0 {
                // ═══ ACQUIS i25-a (`TC`) — do-while, préambule de compte de tours ABSENT ═══
                if TC {
                    let mut base = 0usize;
                    loop {
                        su_body!(base);
                        base += SU;
                        if base >= n { break; }
                    }
                    return (s0, s1, s2);
                }
                let nb = (n + SU - 1) / SU;
                let mut base = 0usize;
                for _b in 0..nb {
                    su_body!(base);
                    base += SU;
                }
                return (s0, s1, s2);
            }
            for t in 0..n {
                let m0 = ((t < l0) as usize).wrapping_neg();
                let m1 = ((t < l1) as usize).wrapping_neg();
                let m2 = ((t < l2) as usize).wrapping_neg();
                s0 += sad_hit(all_data, num_good, o0 + (t & m0)) & m0;
                s1 += sad_hit(all_data, num_good, o1 + (t & m1)) & m1;
                s2 += sad_hit(all_data, num_good, o2 + (t & m2)) & m2;
            }
            return (s0, s1, s2);
        }}; }

        // ═══ AXE i27-b — `LM` : SUPPRESSION DE LA GARDE DE DÉGÉNÉRESCENCE `lmin > 0` ═══
        // Census ver 4443 (monomorphisation championne) : la garde vit en `0x1531e6`
        // (`test %rax,%rax ; je 1535a1`) et elle est PRÉCÉDÉE de deux `cmovb` (`0x1531d3`,
        // `0x1531e2`) qui calculent `lmin` et NE SERVENT QU'À ELLE. En scindant le CFG
        // elle force en outre le calcul du max `n` à vivre dans un bloc instrumenté
        // SÉPARÉ — `0x153207`, fuel 5, deux `cmova` — qui fusionne dans son prédécesseur
        // dès que la garde tombe.
        // ⭐ CE QUI REND LE RETRAIT LICITE : la sentinelle appendue à `all_data` (cf
        //    en-tête). L'indice maximal atteignable par une voie MORTE est EXACTEMENT
        //    `o_j` (car `m_j = 0` ⇒ `o_j + (t & m_j) = o_j`), donc au pire
        //    `all_data.len()` — une seule case suffit.
        // ⭐ ÉQUIVALENCE : cf en-tête, cas `sad3, lmin == 0`. Les `s_j` produits sont les
        //    sad EXACTS dans les deux formes ; la queue « arm 1 » ci-dessous les calculait
        //    par un autre chemin, avec les MÊMES valeurs en sortie. Purement LECTEUR,
        //    aucun `rng.gen` ⇒ trajectoire BYTE-IDENTIQUE.
        // ⛔ ORTHOGONAL à dead 235 (`masked_overread_large_stride`) : le PAS reste `SU = 4`
        //    et le nombre de tours reste `ceil(n / SU)` — seul le cas `n == 0` passe de
        //    0 à 1 tour, entièrement masqué, à ~0,17 % de fréquence.
        if LM {
            fused_body!();
        }

        let lmin = l0.min(l1).min(l2);
        if lmin > 0 {
            fused_body!();
        }
    }

    // ── arm 1 : V_fuse_min — préfixe commun entrelacé + 3 queues scalaires ───────────
    // ZÉRO accès mémoire ajouté ni retiré par rapport à l'arm 0 : seul leur
    // ORDONNANCEMENT change (3 chaînes de dépendance en vol au lieu d'une).
    let n = l0.min(l1).min(l2);
    for t in 0..n {
        s0 += sad_hit(all_data, num_good, o0 + t);
        s1 += sad_hit(all_data, num_good, o1 + t);
        s2 += sad_hit(all_data, num_good, o2 + t);
    }
    for k in o0 + n..e0 {
        s0 += sad_hit(all_data, num_good, k);
    }
    for k in o1 + n..e1 {
        s1 += sad_hit(all_data, num_good, k);
    }
    for k in o2 + n..e2 {
        s2 += sad_hit(all_data, num_good, k);
    }
    (s0, s1, s2)
}

fn run_buf<
    const BL: bool,
    const LP: bool,
    const NOTIE: bool,
    const C3: bool,
    const FUSE: u8,
    const RU: usize,
    // AXE DE L'ITER i17 — hoisting des gardes superviseures hors du hot flip.
    // `0` = A_ctrl (boucle plate VERBATIM) · `1` = V_hoist_all (A+C+D hoistées
    // et `ulen == 0` dé-dupliquée) · `2` = V_hoist_ci (D seule hoistée, −1 bloc EXACT).
    const HOIST: u8,
    // ACQUIS i13/i16, ÉPINGLÉ À 4 SUR TOUS LES ARMS (hors périmètre, comme `RU = 8`) :
    // pas de déroulage masqué de la boucle FUSIONNÉE de `sad3` (0 = verbatim `engine_v`).
    const SU: usize,
    // AXE i19-a — `true` = les deux `panic_bounds_check` du `cl.swap`/`lp.swap` du hot
    // flip sont supprimés (indices prouvés dans les bornes, cf en-tête). `false` = tokens
    // VERBATIM `engine_z`.
    const NOBC: bool,
    // AXE i19-b — `true` = la sélection de `v_idx` sur le chemin `clen == 3` est calculée
    // SANS BRANCHE (mêmes valeurs, même décision, CFG plat). `false` = VERBATIM.
    // ⛔ DEAD (`codegen:branchless_selection_tree`, +3,81 %) : conservé pour garder les
    // tokens du corps IDENTIQUES à `engine_aa`, mais JAMAIS instancié à `true` par i21.
    const SEL: bool,
    // AXE i21-a — `true` = le dispatch `was_true` des bornes `inc`/`dec` est aplati par
    // HISSAGE des 3 chargements (`all_off[v]`, `p_bound[v]`, `all_off[v+1]`, que les DEUX
    // branches lisent déjà toutes les trois) + 4 `cmov`. GRATUIT en accès et en
    // instructions. `false` = tokens VERBATIM `engine_aa`.
    const WT: bool,
    // AXE i21-b — `true` = la voie zéro-break SEULE est aplatie ; la marche pondérée reste
    // dans son `else` (⛔ NE PAS confondre avec `SEL`, qui la rendait inconditionnelle).
    // ⛔ DEAD (`codegen:zero_break_path_flatten`, i21 arm 2 = NULL) : conservé pour garder
    // les tokens du corps IDENTIQUES à `engine_ab`, mais JAMAIS instancié à `true` par i23.
    const ZF: bool,
    // AXE i23-a — `true` = le test `clen == 3` est HISSÉ AU-DESSUS du swap, de sorte que
    // le chemin dominant calcule `rand_val % 3` (DIVISEUR CONSTANT ⇒ `mulhi`+`shr`, aucune
    // division, aucun diamant de bypass). `false` = tokens VERBATIM `engine_ab`.
    const CD: bool,
    // AXE i23-b — `true` = `stagnation_count` est mis à jour SANS BRANCHE (`cmov`) ⇒ le
    // bras `else` du diamant `best_unsat` disparaît. `false` = tokens VERBATIM `engine_ab`.
    const SG: bool,
    // AXE i25-a — `true` = le préambule de compte de tours de la boucle FUSIONNÉE de
    // `sad3` (blocs 0x153230 + 0x1533c5 du census ver 4440) est supprimé par conversion
    // en do-while. `false` = tokens VERBATIM `engine_ac`.
    const TCS: bool,
    // AXE i25-b — `true` = idem pour les DEUX boucles `rmw_inc`/`rmw_dec` (blocs 0x154665
    // et 0x1549de). `false` = tokens VERBATIM `engine_ac`.
    const TCR: bool,
    // AXE i27-a — `true` = les DEUX gardes de dégénérescence `len != 0` des boucles
    // déroulées masquées de `rmw_inc` (`0x1545cf`) et `rmw_dec` (`0x154909`) sont
    // retirées, la lecture des voies mortes étant rendue in-bounds par la sentinelle.
    // Le bloc instrumenté `0x1548d3` (fuel 2), qui n'existe QUE pour héberger la
    // seconde, disparaît. `false` = tokens VERBATIM `engine_ae`. **2×/flip.**
    const ZL: bool,
    // AXE i27-b — `true` = la garde de dégénérescence `lmin > 0` de `sad3` est retirée
    // (avec les deux `cmovb` qui calculaient `lmin`), et le bloc `0x153207` fusionne
    // dans son prédécesseur. `false` = tokens VERBATIM `engine_ae`. **1×/flip.**
    const LM: bool,
>(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    hp: &Hparams,
) -> Result<()> {
    let Prepared {
        mut rng, nv, nc, density, p_cnt, n_cnt, all_off, p_bound, mut all_data, mut cl, co,
    } = preprocess(challenge, save_solution);

    // ═══ AXE i27 — SENTINELLE : UNE case, HORS boucle chaude, 1× par nonce ═══════════
    // C'est CE `push` qui rend licite le retrait des trois gardes de dégénérescence.
    // Les voies MORTES du déroulage masqué rabattent leur indice de lecture sur `start`
    // (RMW) ou `o_j` (scan) — bornes qui valent AU PLUS `all_data.len()` quand la liste
    // d'occurrences correspondante est vide. Une seule case supplémentaire suffit donc à
    // rendre TOUTES ces lectures in-bounds. La VALEUR n'a aucune importance : elle est
    // immédiatement ET-masquée à zéro (`c = ncg = nc` = la poubelle `num_good[nc]`).
    // ⚠️ Gardé sous const-générique ⇒ dans l'arm 0 (`ZL=false, LM=false`) ce `push`
    //    n'existe PAS dans le code émis : l'ancre reste `engine_ae` arm 3 VERBATIM.
    if ZL || LM {
        all_data.push(0);
    }

    let mut lp: Vec<u32> = if LP {
        cl.iter().map(|&l| (((l.abs() - 1) as u32) << 1) | ((l > 0) as u32)).collect()
    } else {
        Vec::new()
    };

    let max_flips = flips_budget(hp, nv, density, cl.len(), nc);
    let random_threshold = if nv >= 30000 { 0.01 } else { 0.003 };
    let mut vars = vec![false; nv];
    for v in 0..nv {
        let np = p_cnt[v] as usize;
        let nn = n_cnt[v] as usize;
        if nn == 0 && np > 0 { vars[v] = true; continue; }
        if np == 0 && nn > 0 { continue; }
        let vad = if nn > 0 { np as f64 / nn as f64 } else { NAD + 1.0 };
        if vad <= NAD {
            vars[v] = rng.gen_bool(random_threshold);
        } else {
            let prob = (np as f64 + 0.25) / ((np + nn) as f64 + 1.2);
            vars[v] = rng.gen_bool(prob);
        }
    }

    let nc32 = nc as u32;
    // +1 : l'entrée `nc` est la POUBELLE des voies MORTES du déroulage masqué (`RU > 0`).
    // Elle n'est JAMAIS lue : les scans `sad` n'indexent `num_good` que par
    // `all_data[k] < nc`, et la reconstruction post-reinit n'écrit que `0..nc`.
    // Allouée pour TOUS les arms (y compris l'ancre `RU = 0`) ⇒ layout mémoire et
    // empreinte cache IDENTIQUES entre arms : la cascade ne mesure QUE les blocs.
    let mut num_good = vec![0u8; nc + 1];
    // +2 : indice 0 = POUBELLE, éléments en 1..=ulen. Tout est INITIALISÉ ⇒ la lecture
    // spéculative `ubuf[ulen]` (y compris ulen==0) est définie, jamais de l'UB.
    let mut ubuf: Vec<u32> = vec![0u32; nc + 2];
    let mut ulen: usize = 0;
    // +1 : l'entrée `nc` est le PUITS des écritures annulées par le masque.
    let mut cpos = vec![u32::MAX; nc + 1];

    unsafe {
        for c in 0..nc {
            let s = co[c] as usize;
            let e = co[c + 1] as usize;
            let mut g = 0u8;
            for j in s..e {
                let v = dv::<LP>(&cl, &lp, j);
                if dpol::<LP>(&cl, &lp, j) == *vars.get_unchecked(v) { g += 1; }
            }
            num_good[c] = g;
            if g == 0 {
                ulen += 1;
                ubuf[ulen] = c as u32;
                cpos[c] = ulen as u32;
            }
        }
    }

    if ulen == 0 {
        let _ = save_solution(&Solution { variables: vars });
        return Ok(());
    }

    let w = vec![1u8; nc];
    let check_interval = check_interval_of(hp, nv, density);
    let mut last_check_residual = ulen;
    let mut rounds = 0usize;
    let mut stagnation = 0usize;
    let stagnation_limit_t4 = hp.stagnation_limit.unwrap_or(3);
    let max_reinits = hp.max_reinits.unwrap_or(15);

    let mut best_unsat = ulen;
    let mut best_vars = vars.clone();
    let mut stagnation_count: usize = 0;
    let mut reinit_count: usize = 0;
    let mut bon_candidate = vec![false; nv];
    let mut bon_num_good = vec![0u8; nc];

    // ══════════════════════════════════════════════════════════════════════════════════
    // `hot_flip!` — LE CORPS DU FLIP, SOURCE UNIQUE PARTAGÉE PAR LES DEUX SQUELETTES
    // ══════════════════════════════════════════════════════════════════════════════════
    // Une macro (et non deux copies) : l'arm 0 et les arms 1/2 exécutent LITTÉRALEMENT
    // les mêmes tokens ⇒ aucune dérive possible entre l'ancre et les variantes. Le corps
    // est repris VERBATIM d'`engine_v` (champion i12) : ni `rng.gen`, ni écriture d'état,
    // ni ordre d'accès n'y sont touchés par l'iter i15 — seul son CONTEXTE DE CONTRÔLE
    // change. Il ne contient AUCUN `break`/`continue` ⇒ il est neutre vis-à-vis de la
    // boucle qui l'héberge (propriété vérifiée : le dernier `break` du corps d'origine
    // est la garde (E), qui reste HORS macro).
    macro_rules! hot_flip { () => {{
                let rand_val = rng.gen::<usize>();
                let cid = {
                    let uc = ulen;
                    let i1 = (rand_val as u32 as usize) % uc;
                    let c1 = *ubuf.get_unchecked(i1 + 1) as usize;
                    if NOTIE {
                        // `w` est constant à 1 ⇒ `w[c1] >= w[c2]` est une TAUTOLOGIE ⇒ cid ≡ c1.
                        // On supprime donc `i2` (1 idiv), `c2` (1 gather ubuf) et les 2 gathers
                        // `w[]` : aucun n'influence la valeur produite. Byte-identique.
                        c1
                    } else {
                        let i2 = (rand_val >> 32) % uc;
                        let c2 = *ubuf.get_unchecked(i2 + 1) as usize;
                        if *w.get_unchecked(c1) >= *w.get_unchecked(c2) { c1 } else { c2 }
                    }
                };

                let cs = *co.get_unchecked(cid) as usize;
                let ce = *co.get_unchecked(cid + 1) as usize;
                let clen = ce - cs;

                // ═══ AXE i23-a — `CD` : HISSAGE du test `clen == 3` AU-DESSUS du swap ═══
                // Le champion teste `clen > 1` (swap), PUIS `clen == 3` (chemin C3). Sur le
                // chemin dominant les DEUX tests s'exécutent, et `rand_val % clen` a un
                // diviseur VARIABLE ⇒ LLVM y greffe sa passe *BypassSlowDivision* : un bloc
                // instrumenté entier (0x161f03) hébergeant un test `(rand_val|clen) >> 32
                // == 0` qui est FAUX à chaque flip (`rand_val` est un hash 64 bits plein),
                // suivi d'un `div r64` et d'un `div r32` MORT à l'exécution.
                //
                // ⭐ ÉQUIVALENCE EXACTE : sur la branche `clen == 3` on a `rand_val % clen
                //    ≡ rand_val % 3` — MÊME valeur, MÊME `rand_val` consommé, MÊME swap,
                //    MÊME ordre. La branche générique conserve les tokens VERBATIM.
                //    ⇒ trajectoire BYTE-IDENTIQUE PAR CONSTRUCTION.
                // ⭐ GRATUITÉ (la clause qui a tué `V_selfree`) : le test `clen == 3` n'est
                //    pas AJOUTÉ, il est DÉPLACÉ — celui qui suivait le swap devient une
                //    tautologie sur cette branche et une contradiction sur l'autre ⇒ LLVM
                //    le replie (GVN / jump-threading). Le chemin dominant passe même de
                //    DEUX tests (`clen > 1` puis `clen == 3`) à UN SEUL. Aucune instruction
                //    ni aucun accès mémoire ajouté.
                // ⛔ ORTHOGONAL à la dead row 167 (`compute_alu_idiv_strength_reduction`) :
                //    i4 remplaçait l'ARITHMÉTIQUE de la division « à CFG constant, zéro
                //    bloc retiré » (evidence : « i4 ne touche QUE de l'ALU pur ») et rendait
                //    NOISE_BOUND sur un dispositif à ±2 %. Ici le mécanisme est le RETRAIT
                //    D'UN BLOC INSTRUMENTÉ par spécialisation straight-line — la famille
                //    `P_basic_block_reduction` (i8/i17/i19/i20/i22, 5 bakes PROD), qui
                //    n'existait pas encore quand i4 a été tirée. Cf strategy.md §3.
                if CD && clen == 3 {
                    let ri = rand_val % 3;
                    if NOBC {
                        if LP {
                            let p = lp.as_mut_ptr();
                            let (pa, pb) = (p.add(cs), p.add(cs + ri));
                            let (va, vb) = (*pa, *pb);
                            *pa = vb;
                            *pb = va;
                        } else {
                            let p = cl.as_mut_ptr();
                            let (pa, pb) = (p.add(cs), p.add(cs + ri));
                            let (va, vb) = (*pa, *pb);
                            *pa = vb;
                            *pb = va;
                        }
                    } else if LP {
                        lp.swap(cs, cs + ri);
                    } else {
                        cl.swap(cs, cs + ri);
                    }
                } else if clen > 1 {
                    let ri = rand_val % clen;
                    // ═══ AXE i19-a — `NOBC` : suppression des DEUX bounds-checks ═══════
                    // `slice::swap(a, b)` = deux `panic_bounds_check` PUIS `ptr::swap`.
                    // Le census objdump de ver 4430 montre que ces deux tests sont les
                    // SEULES arêtes de panique de tout le hot flip (0x14c670 → 0x15dfb8
                    // et 0x14c6ad → 0x15dfb3) et qu'ils scindent le CFG en 3 blocs dont
                    // un instrumenté (0x14c676).
                    // DOMAINE : `ri < clen` et `cs + clen = ce = co[cid+1] <= cl.len()`
                    // ⇒ `cs` et `cs + ri` sont TOUJOURS < len ⇒ les tests sont des
                    // TAUTOLOGIES. On lit/écrit donc directement (⛔ PAS `ptr::swap`, qui
                    // exige des régions disjointes : `ri == 0` arrive 1 fois sur 3).
                    // Pour un `Copy` de 4 octets, read×2 puis write×2 est EXACT même
                    // quand les deux indices coïncident. Valeurs INCHANGÉES ⇒ trajectoire
                    // byte-identique.
                    if NOBC {
                        if LP {
                            let p = lp.as_mut_ptr();
                            let (pa, pb) = (p.add(cs), p.add(cs + ri));
                            let (va, vb) = (*pa, *pb);
                            *pa = vb;
                            *pb = va;
                        } else {
                            let p = cl.as_mut_ptr();
                            let (pa, pb) = (p.add(cs), p.add(cs + ri));
                            let (va, vb) = (*pa, *pb);
                            *pa = vb;
                            *pb = va;
                        }
                    } else if LP {
                        lp.swap(cs, cs + ri);
                    } else {
                        cl.swap(cs, cs + ri);
                    }
                }

                // ═══ V_c3 — chemin STRAIGHT-LINE pour `clen == 3` (100 % des flips en 3-SAT) ═══
                // Équivalent EXACT du chemin générique (conservé en `else`), déroulé à la main
                // pour supprimer des BASIC BLOCKS — chacun coûte 2 appels PLT `__tls_get_addr`
                // + 1 `add` fuel + 1 `xor` signature (cf en-tête du fichier) :
                //   · en-tête + latch de la boucle externe sur les 3 littéraux → supprimés ;
                //   · `zero_buf`/`pw_weights`/`pw_vars` (3 tableaux de pile, 160 o de
                //     zéro-init PAR FLIP, indexation dynamique) → scalaires ;
                //   · `pw_vars` était redondant avec `dv(cs+i)` → n'existe plus ;
                //   · boucle de sélection pondérée → chaîne de 3 comparaisons.
                // ⚠️ `cs + 2 < cs + BUF` (BUF = 8) ⇒ `ce.min(cs + BUF) == ce` : le chemin
                // générique scanne EXACTEMENT ces 3 littéraux, dans cet ordre. Aucun `rng.gen`
                // ajouté, retiré ni déplacé ⇒ trajectoire byte-identique.
                let v_idx = if C3 && clen == 3 {
                    let a0 = dv::<LP>(&cl, &lp, cs);
                    let a1 = dv::<LP>(&cl, &lp, cs + 1);
                    let a2 = dv::<LP>(&cl, &lp, cs + 2);
                    let (s0, s1, s2) =
                        sad3::<FUSE, SU, TCS, LM>(&all_off, &p_bound, &all_data, &num_good, &vars, a0, a1, a2);

                    let z0 = s0 == 0;
                    let z1 = s1 == 0;
                    let z2 = s2 == 0;
                    let zero_cnt = z0 as usize + z1 as usize + z2 as usize;

                    // ═══ AXE i19-b — `SEL` : sélection SANS BRANCHE ════════════════════
                    // MÊME fonction, MÊME décision, MÊME `rand_val` — seule la forme du
                    // CFG change. Les 4 blocs instrumentés de l'arbre (0x14e260 /
                    // 0x14e2d2 / 0x14e497 / 0x14e4d9 dans ver 4430) fondent en un seul.
                    // Démonstration d'équivalence : cf en-tête du fichier, §ARM 2.
                    if SEL {
                        // ── (a) voie « au moins un break-0 » : le k-ième zéro DANS
                        //    L'ORDRE DU SCAN, k = rand_val % zero_cnt. Les trois valeurs
                        //    de k sont calculées à DIVISEUR CONSTANT (0 / &1 / %3) puis
                        //    sélectionnées : aucun `div r64` ni diamant de bypass n'est
                        //    introduit (la famille div, dead 167, reste fermée).
                        let k = if zero_cnt == 3 {
                            rand_val % 3
                        } else if zero_cnt == 2 {
                            rand_val % 2
                        } else {
                            0
                        };
                        // 1er zéro (ordre du scan) ; 2e zéro = `a1` ssi `z0 && z1`, sinon
                        // `a2` (si `!z0` alors `z1 && z2` ⇒ le 2e est bien `a2`) ; 3e = a2.
                        let f0 = if z0 { a0 } else if z1 { a1 } else { a2 };
                        let f1 = if z0 && z1 { a1 } else { a2 };
                        let v_zero = if k == 0 { f0 } else if k == 1 { f1 } else { a2 };

                        // ── (b) marche pondérée, évaluée INCONDITIONNELLEMENT (pure :
                        //    3 lectures d'une table constante de 64 o + un `div r32` dont
                        //    le diviseur est >= 21 ⇒ jamais de division par zéro).
                        //    Seuils CUMULÉS : `r < p0` / `r < p0+p1` / `r < p0+p1+p2` est
                        //    l'exact équivalent de `r < p0` / `r-p0 < p1` / `r-p0-p1 < p2`
                        //    (u32, somme <= 3*2535 = 7605 ⇒ aucun débordement). Le `else`
                        //    terminal `a0` (inatteignable) est CONSERVÉ à l'identique.
                        let p0 = *PROBS_BREAK.get_unchecked(s0.min(15));
                        let p1 = *PROBS_BREAK.get_unchecked(s1.min(15));
                        let p2 = *PROBS_BREAK.get_unchecked(s2.min(15));
                        let tot = (p0 + p1 + p2).max(1);
                        let r = (rand_val as u32) % tot;
                        let t1 = p0 + p1;
                        let t2 = t1 + p2;
                        let v_walk = if r < p0 {
                            a0
                        } else if r < t1 {
                            a1
                        } else if r < t2 {
                            a2
                        } else {
                            a0
                        };

                        if zero_cnt > 0 { v_zero } else { v_walk }
                    } else if zero_cnt > 0 {
                        // ═══ AXE i21-b — `ZF` : voie zéro-break SEULE aplatie ══════════
                        // ⚠️ La marche pondérée reste dans son `else` ci-dessous : on ne
                        // l'évalue PAS spéculativement (c'est ce qui a coûté +3,81 % à
                        // `V_selfree`). Équivalence : « le k-ième `sad == 0` DANS L'ORDRE
                        // DU SCAN, k = rand_val % zero_cnt » — reprise LITTÉRALE de la
                        // partie (a) d'`engine_aa` arm 2, déjà validée byte-identique
                        // 4/4 par le gate `md5` d'i19.
                        if ZF {
                            // Les trois `k` sont à diviseur CONSTANT (0 / %2 / %3) : aucun
                            // `div r64` ni diamant de bypass ⇒ DEAD 167 non rouverte.
                            let k = if zero_cnt == 3 {
                                rand_val % 3
                            } else if zero_cnt == 2 {
                                rand_val % 2
                            } else {
                                0
                            };
                            // 1er zéro (ordre du scan) ; 2e zéro = `a1` ssi `z0 && z1`,
                            // sinon `a2` (si `!z0` alors `z1 && z2` ⇒ le 2e est `a2`) ;
                            // 3e zéro = `a2`.
                            let f0 = if z0 { a0 } else if z1 { a1 } else { a2 };
                            let f1 = if z0 && z1 { a1 } else { a2 };
                            if k == 0 { f0 } else if k == 1 { f1 } else { a2 }
                        } else if zero_cnt == 1 {
                            // `zero_buf[0]` = l'unique littéral à `sad == 0`.
                            if z0 { a0 } else if z1 { a1 } else { a2 }
                        } else if zero_cnt == 3 {
                            // `zero_buf == [a0, a1, a2]` (compacté dans l'ordre du scan).
                            let idx = rand_val % 3;
                            if idx == 0 { a0 } else if idx == 1 { a1 } else { a2 }
                        } else {
                            // `zero_cnt == 2` : exactement un des trois est non-nul ⇒
                            // `zero_buf == [b0, b1]` dans l'ordre du scan.
                            let (b0, b1) = if !z2 { (a0, a1) } else if !z1 { (a0, a2) } else { (a1, a2) };
                            if rand_val % 2 == 0 { b0 } else { b1 }
                        }
                    } else {
                        let p0 = *PROBS_BREAK.get_unchecked(s0.min(15));
                        let p1 = *PROBS_BREAK.get_unchecked(s1.min(15));
                        let p2 = *PROBS_BREAK.get_unchecked(s2.min(15));
                        // `PROBS_BREAK` ≥ 7 partout ⇒ la somme est ≥ 21 ; le `.max(1)` est
                        // conservé pour rester LITTÉRALEMENT le même calcul que le générique.
                        let mut r = (rand_val as u32) % (p0 + p1 + p2).max(1);
                        // Marche pondérée identique ; le défaut hors-boucle du chemin
                        // générique était `pw_vars[0]`, c.-à-d. `a0`.
                        if r < p0 {
                            a0
                        } else {
                            r -= p0;
                            if r < p1 {
                                a1
                            } else {
                                r -= p1;
                                if r < p2 { a2 } else { a0 }
                            }
                        }
                    }
                } else {
                    // ═══ chemin GÉNÉRIQUE — VERBATIM `engine_r` arm 1 (= A_ctrl) ═══
                    // Conservé intact : il traite tout `clen != 3`, y compris le cas
                    // `clen == 0` où `pw_vars[0]` lit sa zéro-initialisation — SEUL point du
                    // moteur où cette valeur initiale est observable (garde exigée par
                    // `iters/t4/i7/screening.md`).
                    let mut zero_buf: [usize; BUF] = [0; BUF];
                    let mut zero_cnt: usize = 0;
                    let mut pw_weights: [u32; BUF] = [0; BUF];
                    let mut pw_vars: [usize; BUF] = [0; BUF];
                    let mut pw_cnt: usize = 0;
                    let mut total_pw: u32 = 0;

                    for j in cs..ce.min(cs + BUF) {
                        let abs_l = dv::<LP>(&cl, &lp, j);
                        let (os, oe) = if *vars.get_unchecked(abs_l) {
                            (*all_off.get_unchecked(abs_l) as usize, *p_bound.get_unchecked(abs_l) as usize)
                        } else {
                            (*p_bound.get_unchecked(abs_l) as usize, *all_off.get_unchecked(abs_l + 1) as usize)
                        };

                        let mut sad = 0usize;
                        for k in os..oe {
                            let c = *all_data.get_unchecked(k) as usize;
                            sad += (*num_good.get_unchecked(c) == 1) as usize;
                        }

                        if sad == 0 {
                            *zero_buf.get_unchecked_mut(zero_cnt) = abs_l;
                            zero_cnt += 1;
                        }

                        let pw = *PROBS_BREAK.get_unchecked(sad.min(15));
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
                            if r < pw { chosen = *pw_vars.get_unchecked(i); break; }
                            r -= pw;
                        }
                        chosen
                    }
                };

                let was_true = *vars.get_unchecked(v_idx);
                // ═══ AXE i21-a — `WT` : dispatch `was_true` SANS BRANCHE ═══════════════
                // Les DEUX branches d'origine lisent le MÊME ensemble {a, p, b} (cf la
                // démonstration de gratuité en en-tête) : hisser les 3 chargements
                // n'ajoute AUCUN accès mémoire ni AUCUNE instruction — il ne fait que
                // rendre les `load` inconditionnels, ce qui autorise LLVM à replier les
                // deux tests en `cmov`. Ce qui reste est littéralement deux swaps
                // conditionnels : (is,ds) = swap(p,a) et (ie,de) = swap(b,p).
                // Valeurs, ordre `inc` PUIS `dec`, et `rng` INCHANGÉS ⇒ byte-identique.
                let (is, ie, ds, de) = if WT {
                    let a = *all_off.get_unchecked(v_idx) as usize;
                    let p = *p_bound.get_unchecked(v_idx) as usize;
                    let b = *all_off.get_unchecked(v_idx + 1) as usize;
                    let is = if was_true { p } else { a };
                    let ds = if was_true { a } else { p };
                    let ie = if was_true { b } else { p };
                    let de = if was_true { p } else { b };
                    (is, ie, ds, de)
                } else {
                    let (is, ie) = if was_true {
                        (*p_bound.get_unchecked(v_idx) as usize, *all_off.get_unchecked(v_idx + 1) as usize)
                    } else {
                        (*all_off.get_unchecked(v_idx) as usize, *p_bound.get_unchecked(v_idx) as usize)
                    };
                    let (ds, de) = if was_true {
                        (*all_off.get_unchecked(v_idx) as usize, *p_bound.get_unchecked(v_idx) as usize)
                    } else {
                        (*p_bound.get_unchecked(v_idx) as usize, *all_off.get_unchecked(v_idx + 1) as usize)
                    };
                    (is, ie, ds, de)
                };

                // ⚠️ L'ORDRE inc-PUIS-dec est SACRÉ : il pilote l'ordre des push/pop, donc la
                // PERMUTATION de la liste, donc la clause tirée au flip suivant ⇒ la trajectoire.
                // HOT FLIP — SEUL site portant l'axe de l'iter i11 (`RU`).
                rmw_inc::<BL, RU, TCR, ZL>(&all_data, &mut num_good, &mut ubuf, &mut ulen, &mut cpos, nc32, nc, is, ie);
                rmw_dec::<BL, RU, TCR, ZL>(&all_data, &mut num_good, &mut ubuf, &mut ulen, &mut cpos, nc32, nc, ds, de);

                *vars.get_unchecked_mut(v_idx) = !was_true;
                rounds += 1;

                let cur = ulen;
                // ═══ AXE i23-b — `SG` : maj de `stagnation_count` SANS BRANCHE ══════════
                // Le bras `else` du diamant est un bloc instrumenté COMPLET (0x163320,
                // 2 appels PLT + fuel + signature) pour UNE SEULE instruction utile
                // (`incq`), exécuté sur ~100 % des flips. On le calcule inconditionnellement
                // (1 `add` + 1 `cmov`) ⇒ le bras disparaît. Le `memcpy` de `best_vars`
                // (5 000 o) RESTE conditionnel — le rendre inconditionnel serait
                // catastrophique. MÊMES valeurs ⇒ trajectoire byte-identique.
                // ⚠️ PRONOSTIC PRÉ-ENREGISTRÉ : retrait PARTIEL (le test de tête et le bras
                //    `memcpy` subsistent) ⇒ NULL attendu par la clause (1) de la loi i17.
                if SG {
                    let improved = cur < best_unsat;
                    stagnation_count = if improved { 0 } else { stagnation_count + 1 };
                    if improved {
                        best_unsat = cur;
                        best_vars.copy_from_slice(&vars);
                    }
                } else if cur < best_unsat {
                    best_unsat = cur;
                    best_vars.copy_from_slice(&vars);
                    stagnation_count = 0;
                } else {
                    stagnation_count += 1;
                }
    }}; }

    unsafe {
        loop {
            if rounds >= max_flips { break; }
            if ulen == 0 { break; }

            if stagnation_count >= REINIT_STAGNATION && best_unsat >= REINIT_MIN_UNSAT && reinit_count < max_reinits {
                reinit_count += 1;
                let mut best_cand_unsat = usize::MAX;
                for _ in 0..N_BON_RESTARTS {
                    for v in 0..nv { bon_candidate[v] = false; }
                    for v in 0..nv {
                        let np = p_cnt[v] as usize;
                        let nn = n_cnt[v] as usize;
                        if nn == 0 && np > 0 { bon_candidate[v] = true; continue; }
                        if np == 0 && nn > 0 { continue; }
                        let vad = if nn > 0 { np as f64 / nn as f64 } else { NAD + 1.0 };
                        if vad <= NAD {
                            bon_candidate[v] = rng.gen_bool(random_threshold);
                        } else {
                            let prob = (np as f64 + 0.25) / ((np + nn) as f64 + 1.2);
                            bon_candidate[v] = rng.gen_bool(prob);
                        }
                    }
                    bon_num_good.fill(0);
                    for c in 0..nc {
                        let s = *co.get_unchecked(c) as usize;
                        let e = *co.get_unchecked(c + 1) as usize;
                        let mut g = 0u8;
                        for j in s..e {
                            let v = dv::<LP>(&cl, &lp, j);
                            if dpol::<LP>(&cl, &lp, j) == *bon_candidate.get_unchecked(v) { g += 1; }
                        }
                        bon_num_good[c] = g;
                    }
                    let cand_unsat = bon_num_good.iter().filter(|&&x| x == 0).count();
                    if cand_unsat < best_cand_unsat {
                        best_cand_unsat = cand_unsat;
                        vars.copy_from_slice(&bon_candidate);
                    }
                }

                num_good.fill(0);
                for c in 0..nc {
                    let s = *co.get_unchecked(c) as usize;
                    let e = *co.get_unchecked(c + 1) as usize;
                    let mut g = 0u8;
                    for j in s..e {
                        let v = dv::<LP>(&cl, &lp, j);
                        if dpol::<LP>(&cl, &lp, j) == *vars.get_unchecked(v) { g += 1; }
                    }
                    num_good[c] = g;
                }

                ulen = 0;
                cpos.fill(u32::MAX);
                for c in 0..nc {
                    if num_good[c] == 0 {
                        ulen += 1;
                        *ubuf.get_unchecked_mut(ulen) = c as u32;
                        *cpos.get_unchecked_mut(c) = ulen as u32;
                    }
                }

                best_unsat = ulen;
                best_vars.copy_from_slice(&vars);
                stagnation_count = 0;
            }

            if rounds % check_interval == 0 && rounds > 0 {
                let progress = last_check_residual as i64 - ulen as i64;
                if progress <= 0 {
                    stagnation += 1;
                    if stagnation >= stagnation_limit_t4 {
                        let kicks = if stagnation >= 8 { 6 } else { 3 };
                        for _ in 0..kicks {
                            if ulen == 0 { break; }
                            let rid = rng.gen::<usize>() % ulen;
                            let pcid = *ubuf.get_unchecked(rid + 1) as usize;
                            let pcs = *co.get_unchecked(pcid) as usize;
                            let pce = *co.get_unchecked(pcid + 1) as usize;
                            if pcs == pce { continue; }
                            let v = dv::<LP>(&cl, &lp, pcs + rng.gen::<usize>() % (pce - pcs));

                            let was_true = *vars.get_unchecked(v);
                            let (is, ie) = if was_true {
                                (*p_bound.get_unchecked(v) as usize, *all_off.get_unchecked(v + 1) as usize)
                            } else {
                                (*all_off.get_unchecked(v) as usize, *p_bound.get_unchecked(v) as usize)
                            };
                            let (ds, de) = if was_true {
                                (*all_off.get_unchecked(v) as usize, *p_bound.get_unchecked(v) as usize)
                            } else {
                                (*p_bound.get_unchecked(v) as usize, *all_off.get_unchecked(v + 1) as usize)
                            };

                            // ⚠️ KICK — épinglé à `RU = 0` (corps VERBATIM) DANS TOUS LES ARMS.
                            // Le kick pèse < 0,5 % du temps total (mesuré : la fusion de son
                            // double-scan avait donné +0,18 %, sous le bruit ⇒ révoquée). Le
                            // laisser intact garde l'iter MONO-AXE : le seul delta entre arms
                            // est le RMW du HOT FLIP.
                            rmw_inc::<BL, 0, false, false>(&all_data, &mut num_good, &mut ubuf, &mut ulen, &mut cpos, nc32, nc, is, ie);
                            rmw_dec::<BL, 0, false, false>(&all_data, &mut num_good, &mut ubuf, &mut ulen, &mut cpos, nc32, nc, ds, de);
                            *vars.get_unchecked_mut(v) = !was_true;
                        }
                        stagnation = 0;
                    }
                } else {
                    stagnation = 0;
                }
                last_check_residual = ulen;
            }

            if ulen == 0 { break; }

            // ══════════════════════════════════════════════════════════════════════════
            // AXE i15 — HOISTING DES GARDES SUPERVISEURES (`HOIST`)
            // ══════════════════════════════════════════════════════════════════════════
            // `HOIST` est une CONSTANTE GÉNÉRIQUE ⇒ une seule des deux branches survit à
            // la monomorphisation. Pour `HOIST == 0` le code émis est EXACTEMENT la
            // boucle plate d'`engine_v` (aucune boucle interne, aucun bloc ajouté) :
            // l'ancre est verbatim PAR CONSTRUCTION, pas par recopie.
            if HOIST == 0 {
                hot_flip!();
            } else {
                // ── Longueur du bloc de flips pendant lequel AUCUNE garde hoistée ne
                //    peut tirer. Bornes démontrées dans l'en-tête du fichier.
                //
                // (D) — prochain multiple de `check_interval` STRICTEMENT après `rounds`.
                //       `rounds % ci == 0` ⇒ rend `ci` (le test vient d'être évalué
                //       ci-dessus, le suivant est `ci` flips plus loin). EXACTE.
                let n_chk = check_interval - rounds % check_interval;
                let nblk = if HOIST == 1 {
                    // (A) — `rounds` croît de EXACTEMENT 1 par flip. EXACTE.
                    let n_max = max_flips - rounds;
                    // (C) — `stagnation_count` croît de AU PLUS 1 par flip. Si le seuil
                    //       est déjà franchi sans que (C) ait tiré, c'est qu'une des deux
                    //       autres conjonctions est fausse ; or `best_unsat` ne fait que
                    //       DÉCROÎTRE et `reinit_count` que CROÎTRE ⇒ elles ne peuvent
                    //       pas redevenir vraies ⇒ (C) est morte pour de bon.
                    let n_rei = if stagnation_count < REINIT_STAGNATION {
                        REINIT_STAGNATION - stagnation_count
                    } else {
                        usize::MAX
                    };
                    n_chk.min(n_max).min(n_rei)
                } else {
                    // `HOIST == 2` : SEULE (D) est hoistée ⇒ seule sa borne s'applique.
                    n_chk
                };
                // `nblk >= 1` : `n_chk ∈ [1, ci]`, `n_max >= 1` (on vient de tester
                // `rounds >= max_flips`), `n_rei >= 1` (sinon (C) aurait tiré ou est
                // morte ⇒ `usize::MAX`).
                for _ in 0..nblk {
                    if HOIST == 2 {
                        // Arm 2 = contrôle APPARIÉ d'i4 : (A)(B)(C)(E) restent DANS le
                        // corps, à l'identique et dans le MÊME ORDRE que la boucle plate.
                        // Seule (D) manque ⇒ le delta arm0→arm2 est **UN BLOC**, point.
                        // Sur (A) ou (C) on ressort vers la boucle externe, qui ré-évalue
                        // les cinq gardes dans l'ordre d'origine et traite le cas.
                        if rounds >= max_flips { break; }
                        if ulen == 0 { break; }
                        if stagnation_count >= REINIT_STAGNATION && best_unsat >= REINIT_MIN_UNSAT && reinit_count < max_reinits { break; }
                    }
                    // (B)/(E) fusionnées : `ulen == 0` est la SEULE garde non bornable
                    // (le flip peut satisfaire la formule à tout moment) ⇒ elle reste
                    // par-flip. Dans la boucle plate elle était évaluée DEUX fois par
                    // flip ((B) puis (E)) avec, entre les deux, uniquement (C) et (D) —
                    // toutes deux garanties non prises ici ⇒ dé-dupliquer est EXACT.
                    if ulen == 0 { break; }
                    hot_flip!();
                }
            }

        }
    }

    let final_vars = if ulen == 0 { vars } else { best_vars };
    let _ = save_solution(&Solution { variables: final_vars });
    Ok(())
}

/// Occurrences dont le littéral DEVIENT vrai : `num_good += 1` ; si `num_good` valait 0 la
/// clause SORT de la liste (swap-pop). `BL=false` = branche d'origine ; `BL=true` = masque.
///
/// `RU` = PAS DE DÉROULAGE MASQUÉ (`P_masked_overread_fusion` appliqué à une boucle
/// ÉCRIVAINE). `RU == 0` ⇒ corps VERBATIM `engine_u` (ancre A_ctrl). `RU > 0` ⇒ la boucle
/// tourne sur `ceil(len / RU)` blocs de `RU` voies STRAIGHT-LINE : le remainder LLVM (dont
/// l'instrumentation dépasse 50 %, cf en-tête) DISPARAÎT, au prix de `RU*nb − len` voies
/// mortes qui sur-lisent.
///
/// ÉQUIVALENCE D'ÉTAT (voie MORTE, `live == 0`) — les 4 écritures sont neutralisées :
///   · `kr = start` (masque `msz`) ⇒ l'indice de LECTURE reste DANS `all_data`, jamais d'UB ;
///   · `c = ncg` (= `nc`) ⇒ `num_good[nc]` est une POUBELLE neuve, jamais lue (les scans
///     `sad` n'indexent `num_good` que par `all_data[k] < nc`) ; `wrapping_add` la laisse
///     déborder sans effet ;
///   · `cond = (ng == 0) & live == 0` ⇒ `*ulen` INCHANGÉ, `pos = 0` ⇒ `ubuf[0]` (poubelle
///     déjà établie par `P_rmw_branchless_garbage_slot`, i6) et `cpos[nc32]` (poubelle
///     existante).
/// ⇒ `num_good[0..nc]`, `ubuf[1..=ulen]`, `cpos[0..nc]` et `ulen` sont BYTE-IDENTIQUES à
/// l'arm 0, donc la PERMUTATION de `ubuf` — donc la trajectoire — est intouchée. Aucun
/// `rng.gen` n'est ajouté, retiré ni déplacé.
/// ⛔ Ce n'est PAS `brick:rmw_loop_fusion` (t5/i6, dead) : les deux plages `inc` et `dec`
/// restent DEUX BOUCLES SÉPARÉES dans l'ordre inc-PUIS-dec (SACRÉ), et aucun test
/// `(k < p_end)` par occurrence n'est introduit. C'est du DÉROULAGE — seul autorisé.
#[inline(always)]
unsafe fn rmw_inc<const BL: bool, const RU: usize, const TC: bool, const ZL: bool>(
    all_data: &[u32],
    num_good: &mut [u8],
    ubuf: &mut [u32],
    ulen: &mut usize,
    cpos: &mut [u32],
    nc32: u32,
    ncg: usize,
    start: usize,
    stop: usize,
) {
    if RU > 0 && BL {
        let len = stop - start;
        macro_rules! ru_body { ($base:expr) => {{
            // `RU` est une constante ⇒ boucle intégralement déroulée, zéro latch.
            for j in 0..RU {
                let kk = $base + j;
                let live = (kk < stop) as usize;
                let msz = live.wrapping_neg();
                let kr = (kk & msz) | (start & !msz);
                let c_raw = *all_data.get_unchecked(kr) as usize;
                let c = (c_raw & msz) | (ncg & !msz);
                let ng = *num_good.get_unchecked(c);
                *num_good.get_unchecked_mut(c) = ng.wrapping_add(1);
                let cond = ((ng == 0) as usize) & live;
                let m = 0u32.wrapping_sub(cond as u32);
                let last = *ubuf.get_unchecked(*ulen);
                let pos = (*cpos.get_unchecked(c) & m) as usize; // 0 = poubelle si !cond
                *ulen -= cond;
                *ubuf.get_unchecked_mut(pos) = last;
                *cpos.get_unchecked_mut(((last & m) | (nc32 & !m)) as usize) = pos as u32;
            }
        }}; }
        // ═══ AXE i25-b — `TC` : même transformation que `sad3`, cf sa démonstration ═══
        // Census ver 4440 : le préambule de `nb` coûte ici UN bloc instrumenté par RMW
        // (0x154665 pour `inc`, 0x1549de pour `dec`) — `shr $0x3` + `cmp $0x1 ; adc $0x0` —
        // en plus de la garde `cmp $0x8 ; jae` en queue du bloc producteur.
        // ⚠️ DIFFÉRENCE AVEC `sad3` : ici `len == 0` est POSSIBLE (littéral pur, ~8 var/5000)
        //    ⇒ la garde zéro-tour n'est PAS une tautologie, on la CONSERVE sous la forme
        //    `len != 0`. Elle ne coûte plus le calcul de `nb`, seulement un test déjà
        //    disponible. ⛔ On ne force donc AUCUN tour supplémentaire : c'est pourquoi
        //    ceci n'est PAS `codegen:rmw_constant_block_count` (dead 237, `NB` constant =
        //    over-read forcé) — le nombre de tours reste `ceil(len/RU)`, DONNÉE-DÉPENDANT.
        // ⭐ ÉQUIVALENCE : `nb = ceil(len/RU)`, l'ancre visite `base = start, …,
        //    start+RU*(nb-1)`. Le do-while visite `base = start, start+RU, …` tant que
        //    `base < stop` ⇒ exactement `ceil(len/RU) = nb` tours, MÊME suite de `base`.
        //    Corps LITTÉRALEMENT partagé par macro ⇒ trajectoire BYTE-IDENTIQUE.
        // ═══ AXE i27-a — `ZL` : SUPPRESSION DE LA GARDE DE DÉGÉNÉRESCENCE `len != 0` ═══
        // Census ver 4443 (monomorphisation championne) : cette garde vit en `0x1545cf`
        // (`cmp %rsi,%r9 ; jne 1545f0` + le stub `mov`/`jmp 1548d0`) pour `rmw_inc`, et en
        // `0x154909` (`cmp %r14d,0x60(%rsp) ; je 154bc9`) pour `rmw_dec` — cette dernière
        // étant le SEUL contenu utile du bloc instrumenté `0x1548d3` (fuel 2), qui
        // s'évapore donc en entier. **Franchies 2× par flip** = la classe de site qui a
        // payé −4,85 % à i25 (cf `bricks.md`, correctif du prédicteur : c'est la FRÉQUENCE
        // D'EXÉCUTION du bloc retiré, pas son cardinal statique).
        // ⭐ CE QUI REND LE RETRAIT LICITE : la sentinelle appendue à `all_data` par
        //    `run_buf`. Quand `len == 0` on a `start == stop`, les 8 voies sont TOUTES
        //    mortes (`kk >= stop`), donc `kr = start ≤ all_data.len()` — au pire la
        //    sentinelle, jamais au-delà.
        // ⭐ ÉQUIVALENCE D'ÉTAT (cas `len == 0`) : les 4 écritures du corps sont
        //    neutralisées EXACTEMENT comme une voie morte ordinaire — `c = ncg = nc`
        //    (poubelle `num_good[nc]`, `wrapping_add`/`wrapping_sub`), `cond = 0` ⇒
        //    `*ulen` INCHANGÉ, `pos = wpos = 0` ⇒ `ubuf[0]` et `cpos[nc32]` (poubelles
        //    déjà établies par `P_rmw_branchless_garbage_slot`). `num_good[0..nc]`,
        //    `ubuf[1..=ulen]`, `cpos[0..nc]` et `ulen` sont donc BYTE-IDENTIQUES, la
        //    permutation de `ubuf` est intouchée, aucun `rng.gen` n'est consommé.
        //    Le latch sort après CE tour : `base = start + RU >= stop = start`.
        // ⚠️ COÛT : un tour entièrement mort quand `len == 0`, fréquence ≈ e^(−6,4)
        //    ≈ 0,17 % (~8 variables sur 5 000) ⇒ négligeable devant le retrait.
        // ⛔ CE N'EST PAS dead 237 (`rmw_constant_block_count`) : le nombre de tours reste
        //    `ceil(len/RU)`, DONNÉE-DÉPENDANT, sur 99,83 % des appels ; le PAS reste
        //    `RU = 8` ⇒ le ratio pas/`len` de la loi de l'over-read (dead 235) est
        //    INCHANGÉ. Corps `ru_body!` partagé LITTÉRALEMENT par macro avec l'ancre.
        if TC {
            if ZL {
                let mut base = start;
                loop {
                    ru_body!(base);
                    base += RU;
                    if base >= stop { break; }
                }
                return;
            }
            if len != 0 {
                let mut base = start;
                loop {
                    ru_body!(base);
                    base += RU;
                    if base >= stop { break; }
                }
            }
            return;
        }
        let nb = (len + RU - 1) / RU;
        let mut base = start;
        for _b in 0..nb {
            ru_body!(base);
            base += RU;
        }
        return;
    }
    for k in start..stop {
        let c = *all_data.get_unchecked(k) as usize;
        let ng = *num_good.get_unchecked(c);
        *num_good.get_unchecked_mut(c) = ng + 1;
        if BL {
            let cond = (ng == 0) as usize;
            let m = 0u32.wrapping_sub(cond as u32);
            let last = *ubuf.get_unchecked(*ulen);
            let pos = (*cpos.get_unchecked(c) & m) as usize; // 0 = poubelle si !cond
            *ulen -= cond;
            *ubuf.get_unchecked_mut(pos) = last;
            *cpos.get_unchecked_mut(((last & m) | (nc32 & !m)) as usize) = pos as u32; // nc = poubelle
        } else if ng == 0 {
            let pos = *cpos.get_unchecked(c) as usize;
            let last = *ubuf.get_unchecked(*ulen);
            *ubuf.get_unchecked_mut(pos) = last;
            *cpos.get_unchecked_mut(last as usize) = pos as u32;
            *cpos.get_unchecked_mut(c) = u32::MAX;
            *ulen -= 1;
        }
    }
}

/// Occurrences dont le littéral DEVIENT faux : `num_good -= 1` ; si `num_good` valait 1 la
/// clause ENTRE dans la liste (push). `BL=false` = branche d'origine ; `BL=true` = masque.
///
/// `RU` : même déroulage masqué que `rmw_inc` — cf sa preuve d'équivalence. Voie MORTE :
/// `c = ncg` ⇒ `num_good[nc]` (poubelle, `wrapping_sub`), `cond = (ng == 1) & live == 0`
/// ⇒ `*ulen` INCHANGÉ, `wpos = 0` ⇒ `ubuf[0]` et `cpos[nc32]` (poubelles existantes).
#[inline(always)]
unsafe fn rmw_dec<const BL: bool, const RU: usize, const TC: bool, const ZL: bool>(
    all_data: &[u32],
    num_good: &mut [u8],
    ubuf: &mut [u32],
    ulen: &mut usize,
    cpos: &mut [u32],
    nc32: u32,
    ncg: usize,
    start: usize,
    stop: usize,
) {
    if RU > 0 && BL {
        let len = stop - start;
        macro_rules! ru_body { ($base:expr) => {{
            for j in 0..RU {
                let kk = $base + j;
                let live = (kk < stop) as usize;
                let msz = live.wrapping_neg();
                let kr = (kk & msz) | (start & !msz);
                let c_raw = *all_data.get_unchecked(kr) as usize;
                let c = (c_raw & msz) | (ncg & !msz);
                let ng = *num_good.get_unchecked(c);
                *num_good.get_unchecked_mut(c) = ng.wrapping_sub(1);
                let cond = ((ng == 1) as usize) & live;
                let m = 0u32.wrapping_sub(cond as u32);
                *ulen += cond;
                let wpos = (*ulen as u32 & m) as usize; // 0 = poubelle si !cond
                *ubuf.get_unchecked_mut(wpos) = c as u32;
                *cpos.get_unchecked_mut((((c as u32) & m) | (nc32 & !m)) as usize) = wpos as u32;
            }
        }}; }
        // ═══ AXE i25-b — `TC` : cf `rmw_inc` (même transformation, même preuve) ═══
        // ═══ AXE i27-a — `ZL` : SUPPRESSION DE LA GARDE DE DÉGÉNÉRESCENCE `len != 0` ═══
        // Census ver 4443 (monomorphisation championne) : cette garde vit en `0x1545cf`
        // (`cmp %rsi,%r9 ; jne 1545f0` + le stub `mov`/`jmp 1548d0`) pour `rmw_inc`, et en
        // `0x154909` (`cmp %r14d,0x60(%rsp) ; je 154bc9`) pour `rmw_dec` — cette dernière
        // étant le SEUL contenu utile du bloc instrumenté `0x1548d3` (fuel 2), qui
        // s'évapore donc en entier. **Franchies 2× par flip** = la classe de site qui a
        // payé −4,85 % à i25 (cf `bricks.md`, correctif du prédicteur : c'est la FRÉQUENCE
        // D'EXÉCUTION du bloc retiré, pas son cardinal statique).
        // ⭐ CE QUI REND LE RETRAIT LICITE : la sentinelle appendue à `all_data` par
        //    `run_buf`. Quand `len == 0` on a `start == stop`, les 8 voies sont TOUTES
        //    mortes (`kk >= stop`), donc `kr = start ≤ all_data.len()` — au pire la
        //    sentinelle, jamais au-delà.
        // ⭐ ÉQUIVALENCE D'ÉTAT (cas `len == 0`) : les 4 écritures du corps sont
        //    neutralisées EXACTEMENT comme une voie morte ordinaire — `c = ncg = nc`
        //    (poubelle `num_good[nc]`, `wrapping_add`/`wrapping_sub`), `cond = 0` ⇒
        //    `*ulen` INCHANGÉ, `pos = wpos = 0` ⇒ `ubuf[0]` et `cpos[nc32]` (poubelles
        //    déjà établies par `P_rmw_branchless_garbage_slot`). `num_good[0..nc]`,
        //    `ubuf[1..=ulen]`, `cpos[0..nc]` et `ulen` sont donc BYTE-IDENTIQUES, la
        //    permutation de `ubuf` est intouchée, aucun `rng.gen` n'est consommé.
        //    Le latch sort après CE tour : `base = start + RU >= stop = start`.
        // ⚠️ COÛT : un tour entièrement mort quand `len == 0`, fréquence ≈ e^(−6,4)
        //    ≈ 0,17 % (~8 variables sur 5 000) ⇒ négligeable devant le retrait.
        // ⛔ CE N'EST PAS dead 237 (`rmw_constant_block_count`) : le nombre de tours reste
        //    `ceil(len/RU)`, DONNÉE-DÉPENDANT, sur 99,83 % des appels ; le PAS reste
        //    `RU = 8` ⇒ le ratio pas/`len` de la loi de l'over-read (dead 235) est
        //    INCHANGÉ. Corps `ru_body!` partagé LITTÉRALEMENT par macro avec l'ancre.
        if TC {
            if ZL {
                let mut base = start;
                loop {
                    ru_body!(base);
                    base += RU;
                    if base >= stop { break; }
                }
                return;
            }
            if len != 0 {
                let mut base = start;
                loop {
                    ru_body!(base);
                    base += RU;
                    if base >= stop { break; }
                }
            }
            return;
        }
        let nb = (len + RU - 1) / RU;
        let mut base = start;
        for _b in 0..nb {
            ru_body!(base);
            base += RU;
        }
        return;
    }
    for k in start..stop {
        let c = *all_data.get_unchecked(k) as usize;
        let ng = *num_good.get_unchecked(c);
        *num_good.get_unchecked_mut(c) = ng - 1;
        if BL {
            let cond = (ng == 1) as usize;
            let m = 0u32.wrapping_sub(cond as u32);
            *ulen += cond;
            let wpos = (*ulen as u32 & m) as usize; // 0 = poubelle si !cond
            *ubuf.get_unchecked_mut(wpos) = c as u32;
            *cpos.get_unchecked_mut((((c as u32) & m) | (nc32 & !m)) as usize) = wpos as u32;
        } else if ng == 1 {
            *ulen += 1;
            *ubuf.get_unchecked_mut(*ulen) = c as u32;
            *cpos.get_unchecked_mut(c) = *ulen as u32;
        }
    }
}

}

}
use self::engine_iv::{sat as engine_iv_sat, rescue as engine_iv_rescue, rescue_sat as engine_iv_rescue_sat};
use self::track1::{cached as track1_cached, as_tail as track1_as_tail};
mod engine_iv {
use super::{donor_kernel, track1_cached};
// Adapted from a118 engine_iv by NVX, itself derived from sat_imp_v4. This v7 file is modified; historical verbatim/benchmark notes below describe the upstream origin.
// R38: preserve engine_iv search trajectory; use exact selection and packed literal order.
// engine_iv — PORT VERBATIM de sat_imp_v4 (algo 60, qualifier mainnet c001_a098),
// reduit au chemin t4 (nv<=5000, density>=4.25 => track1). PREUVE : bench 34816
// (v5496, t4 seed=local, hp={"max_fuel_high":400e9}) = {3,7,12,17,27,28} — le nonce 28
// est HORS de l'union de nos 585 benchs a map. Ce moteur est le run B du portfolio t4.
// Preprocessing + dispatch = mod.rs d'imp_v4 VERBATIM (memes lignes, seules les branches
// non-t4 sont retirees) ; track1 = module inline BYTE-IDENTIQUE a track1.rs.
use anyhow::Result;
use rand::{rngs::SmallRng, Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use tig_challenges::satisfiability::*;

#[derive(Serialize, Deserialize)]
pub struct Hyperparameters {
    pub base_prob: Option<f64>,
    pub max_prob: Option<f64>,
    pub check_interval: Option<usize>,
    pub stagnation_limit: Option<usize>,
    pub perturbation_flips: Option<usize>,
    pub max_fuel_high: Option<f64>,
    pub max_fuel_low: Option<f64>,
}


pub fn solve(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    hyperparameters: &Option<Map<String, Value>>,
) -> Result<()> {
    let hp: Option<Hyperparameters> = hyperparameters.as_ref().and_then(|m| {
        serde_json::from_value(Value::Object(m.clone())).ok()
    });

    let nv = challenge.num_variables;
    let _ = save_solution(&Solution { variables: vec![false; nv] });
    let mut rng = SmallRng::seed_from_u64(u64::from_le_bytes(challenge.seed[..8].try_into().unwrap()));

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

    track1::solve(&hp, &mut rng, nv, nc, density, p_cnt, n_cnt, &all_off, &p_bound, &all_data, &mut cl, &co, save_solution)
}

mod track1 {
    use super::super::donor_kernel::exact_div;
    use super::super::track1_cached::explicit_roulette;
    use super::super::track1_cached::signed_order::{SignedOrder as ClauseOrder,LiteralRanges};
    use super::super::donor_kernel::subset_cache::{SmallBreakCache,Byte13BreakCache,CacheOps};
    use anyhow::Result;
    use rand::{rngs::SmallRng, Rng};
    use tig_challenges::satisfiability::*;
    use super::Hyperparameters;

    pub fn solve(
        hp: &Option<Hyperparameters>,
        rng: &mut SmallRng,
        nv: usize, nc: usize, density: f64,
        p_cnt: Vec<u32>, n_cnt: Vec<u32>,
        all_off: &[u32], p_bound: &[u32],
        all_data: &[u32],
        cl: &mut Vec<i32>, co: &[u32],
        save_solution: &dyn Fn(&Solution) -> Result<()>,
    ) -> Result<()> {
        let narrow = nv <= 8192 && p_cnt.iter().zip(&n_cnt).all(|(&p,&n)| p+n <= 255);
        if narrow {
            solve_impl::<Byte13BreakCache>(hp,rng,nv,nc,density,p_cnt,n_cnt,all_off,p_bound,all_data,cl,co,save_solution)
        } else {
            solve_impl::<SmallBreakCache>(hp,rng,nv,nc,density,p_cnt,n_cnt,all_off,p_bound,all_data,cl,co,save_solution)
        }
    }
    fn solve_impl<C:CacheOps>(
        hp: &Option<Hyperparameters>,
        rng: &mut SmallRng,
        nv: usize, nc: usize, density: f64,
        p_cnt: Vec<u32>, n_cnt: Vec<u32>,
        all_off: &[u32], p_bound: &[u32],
        all_data: &[u32],
        cl: &mut Vec<i32>, co: &[u32],
        save_solution: &dyn Fn(&Solution) -> Result<()>,
    ) -> Result<()> {
        let max_fuel = hp.as_ref().and_then(|h| h.max_fuel_high).unwrap_or(160_000_000_000.0);

        let avg_clause_size = cl.len() as f64 / nc as f64;
        let difficulty_factor = density * avg_clause_size.sqrt();
        let scale_factor = if nv > 25000 { 1.5 } else { 1.0 };
        let base_fuel = (2000.0 + 100.0 * difficulty_factor) * (nv as f64).sqrt() * scale_factor;
        let flip_fuel = (200.0 + difficulty_factor) / scale_factor;
        let remaining = (max_fuel - base_fuel).max(0.0);
        let max_flips = if flip_fuel > 0.0 { (remaining / flip_fuel) as usize } else { 0 };

        let nad = 1.0;
        let random_threshold = if nv >= 30000 { 0.01 } else { 0.003 };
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

        let mut unsat_list: Vec<u32> = Vec::with_capacity(nc);
        let mut unsat_pos = vec![u32::MAX; nc];

        for c in 0..nc {
            let s = co[c] as usize;
            let e = co[c + 1] as usize;
            let mut g = 0u8;
            for j in s..e {
                let l = cl[j];
                let v = (l.abs() - 1) as usize;
                if (l > 0 && vars[v]) || (l < 0 && !vars[v]) { g += 1; }
            }
            if g == 0 {
                unsat_pos[c] = unsat_list.len() as u32;
                unsat_list.push(c as u32);
            }
        }

        if unsat_list.is_empty() {
            let _ = save_solution(&Solution { variables: vars });
            return Ok(());
        }

        let large_problem_scale = ((nv as f64 - 25000.0) / 35000.0).max(0.0).min(1.0);
        let base_interval = 60.0 - 30.0 * large_problem_scale;
        let min_interval = if large_problem_scale > 0.0 { 15.0 } else { 25.0 };
        let density_factor_ci = if density > 4.0 { 1.2 } else { 1.0 };
        let check_interval = hp.as_ref().and_then(|h| h.check_interval)
            .unwrap_or((base_interval * density_factor_ci * (1.0 + (density / 3.0).ln().max(0.0))).max(min_interval) as usize);

        let mut last_check_residual = unsat_list.len();
        let mut rounds = 0usize;
        let mut stagnation = 0usize;
        let stagnation_limit_t4 = hp.as_ref().and_then(|h| h.stagnation_limit).unwrap_or(3);

        let probs_break: [u32; 16] = [2535, 551, 233, 127, 80, 55, 41, 30, 24, 19, 16, 13, 11, 9, 8, 7];

        let mut current_reinit_stagnation: usize = ((nv * nc / 1000) as usize).clamp(1000, 500000);
        const REINIT_MIN_UNSAT: usize = 10;
        const MAX_REINITS: usize = 50;

        let mut best_unsat = unsat_list.len();
        let mut best_vars = vars.clone();
        let mut stagnation_count: usize = 0;
        let mut reinit_count: usize = 0;

        // Scratch space covers every incidence of any flipped variable. The
        // cache reports changed clauses in the original occurrence-list order.
        let max_degree = all_off.windows(2).map(|w| (w[1]-w[0]) as usize).max().unwrap_or(0).max(1);
        let mut changed = Vec::<u32>::with_capacity(max_degree);
        let scratch = changed.as_mut_ptr();
        let mut order = ClauseOrder::new(cl,co);
        let ranges = LiteralRanges::new(all_off,p_bound);
        let mut next_check_interval = check_interval;
        let mut cache = C::new(nv, &cl, co, &vars);
        unsafe {
            // A best residual below ten is monotone from here: neither
            // restart nor max-restart termination can become active again.
            if best_unsat >= REINIT_MIN_UNSAT {
            loop {
            if super::super::budget_stop() { break; }
                if rounds >= max_flips { break; }
                if unsat_list.is_empty() { break; }

                if reinit_count >= MAX_REINITS && stagnation_count >= current_reinit_stagnation && best_unsat >= REINIT_MIN_UNSAT {
                    break;
                }

                if stagnation_count >= current_reinit_stagnation && best_unsat >= REINIT_MIN_UNSAT && reinit_count < MAX_REINITS {
                    reinit_count += 1;
                    let reinit_factor = if density > 4.0 { 1.5 } else { 1.3 };
                    current_reinit_stagnation = ((current_reinit_stagnation as f64 * reinit_factor) as usize).clamp(1000, 500000);

                    for v in 0..nv { vars[v] = false; }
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

                    unsat_list.clear();
                    unsat_pos.fill(u32::MAX);
                    for c in 0..nc {
                        let s = co[c] as usize;
                        let e = co[c + 1] as usize;
                        let mut g = 0u8;
                        for j in s..e {
                            let l = cl[j];
                            let v = (l.abs() - 1) as usize;
                            if (l > 0 && vars[v]) || (l < 0 && !vars[v]) { g += 1; }
                        }
                        if g == 0 {
                            unsat_pos[c] = unsat_list.len() as u32;
                            unsat_list.push(c as u32);
                        }
                    }

                    cache = C::new(nv, &cl, co, &vars);
                    best_unsat = unsat_list.len();
                    best_vars.copy_from_slice(&vars);
                    stagnation_count = 0;
                }

                if (rounds == next_check_interval || check_interval == 0) && rounds % check_interval == 0 && rounds > 0 {
                    next_check_interval = next_check_interval.wrapping_add(check_interval);
                    let progress = last_check_residual as i64 - unsat_list.len() as i64;

                    if progress <= 0 {
                        stagnation += 1;

                        if stagnation >= stagnation_limit_t4 {
                            let kicks = if stagnation >= 8 { 6 } else { 3 };
                            for _ in 0..kicks {
                                if unsat_list.is_empty() { break; }

                                let rid = exact_div::rem(rng.gen::<usize>(),unsat_list.len());
                                let pcid = *unsat_list.get_unchecked(rid) as usize;
                                let len = order.len(pcid);
                                if len == 0 { continue; }
                                let lit = order.lit(pcid,exact_div::clause_rem(rng.gen::<usize>(),len));
                                let v = (lit.abs()-1) as usize;
                                let was_true = lit < 0;
                                let (is,ie,ds,de) = ranges.of((v<<1)|(was_true as usize));

                                flip_cached(&mut cache,all_data,is,ie,ds,de,v,&mut unsat_list,&mut unsat_pos,scratch);
                                *vars.get_unchecked_mut(v) = !was_true;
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

                let cid = *unsat_list.get_unchecked(exact_div::rem32_nonzero_small(rand_val as u32,unsat_list.len())) as usize;
                let clen = order.len(cid);
                let chosen_code=if clen==3 {
                    super::super::track1_cached::shaped_choice::choose_three(&mut order,cid,&cache,rand_val)
                } else {
                if clen > 1 { order.swap(cid,0,exact_div::clause_rem(rand_val,clen)); }

                let ll=order.codes(cid);
                let vv=[ll[0]>>1,ll[1]>>1,ll[2]>>1];
                let b0=cache.breaks_of(vv[0]);
                let b1=if clen>1{cache.breaks_of(vv[1])}else{1};
                let b2=if clen>2{cache.breaks_of(vv[2])}else{1};
                let zero_mask=((b0==0)as usize)|(((b1==0)as usize)<<1)|(((b2==0)as usize)<<2);
                let chosen_code=if zero_mask!=0{ClauseOrder::choose_zero(ll,zero_mask,rand_val)}
                    else if clen==3{ll[explicit_roulette::integer_three(b0,b1,b2,rand_val as u32)]}
                    else{
                        let w0=*probs_break.get_unchecked(b0.min(15));
                        let w1=if clen>1{*probs_break.get_unchecked(b1.min(15))}else{0};
                        let total=w0+w1;
                        let r=(rand_val as u32)%total.max(1);
                        if r<w0{ll[0]}else if clen>1 && r-w0<w1{ll[1]}else{ll[0]}
                    };
                    chosen_code
                };
                let v_idx=chosen_code>>1;
                let was_true=chosen_code&1!=0;
                let (is,ie,ds,de)=ranges.of(chosen_code);

                flip_cached(&mut cache,all_data,is,ie,ds,de,v_idx,&mut unsat_list,&mut unsat_pos,scratch);
                *vars.get_unchecked_mut(v_idx) = !was_true;
                rounds += 1;

                let cur = unsat_list.len();
                if cur < best_unsat {
                    best_unsat = cur;
                    best_vars.copy_from_slice(&vars);
                    stagnation_count = 0;
                } else {
                    stagnation_count += 1;
                }
                if best_unsat < REINIT_MIN_UNSAT { break; }
            }
            }
            if best_unsat < REINIT_MIN_UNSAT {
            loop {
            if super::super::budget_stop() { break; }
                if rounds >= max_flips || unsat_list.is_empty() { break; }
                if (rounds == next_check_interval || check_interval == 0) && rounds % check_interval == 0 && rounds > 0 {
                    next_check_interval = next_check_interval.wrapping_add(check_interval);
                    let progress = last_check_residual as i64 - unsat_list.len() as i64;

                    if progress <= 0 {
                        stagnation += 1;

                        if stagnation >= stagnation_limit_t4 {
                            let kicks = if stagnation >= 8 { 6 } else { 3 };
                            for _ in 0..kicks {
                                if unsat_list.is_empty() { break; }

                                let rid = exact_div::rem(rng.gen::<usize>(),unsat_list.len());
                                let pcid = *unsat_list.get_unchecked(rid) as usize;
                                let len = order.len(pcid);
                                if len == 0 { continue; }
                                let lit = order.lit(pcid,exact_div::clause_rem(rng.gen::<usize>(),len));
                                let v = (lit.abs()-1) as usize;
                                let was_true = lit < 0;
                                let (is,ie,ds,de) = ranges.of((v<<1)|(was_true as usize));

                                flip_cached(&mut cache,all_data,is,ie,ds,de,v,&mut unsat_list,&mut unsat_pos,scratch);
                                // Cache states retain the complete live assignment.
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

                let cid = *unsat_list.get_unchecked(exact_div::rem32_nonzero_small(rand_val as u32,unsat_list.len())) as usize;
                let clen = order.len(cid);
                let chosen_code=if clen==3 {
                    super::super::track1_cached::shaped_choice::choose_three(&mut order,cid,&cache,rand_val)
                } else {
                if clen > 1 { order.swap(cid,0,exact_div::clause_rem(rand_val,clen)); }

                let ll=order.codes(cid);
                let vv=[ll[0]>>1,ll[1]>>1,ll[2]>>1];
                let b0=cache.breaks_of(vv[0]);
                let b1=if clen>1{cache.breaks_of(vv[1])}else{1};
                let b2=if clen>2{cache.breaks_of(vv[2])}else{1};
                let zero_mask=((b0==0)as usize)|(((b1==0)as usize)<<1)|(((b2==0)as usize)<<2);
                let chosen_code=if zero_mask!=0{ClauseOrder::choose_zero(ll,zero_mask,rand_val)}
                    else if clen==3{ll[explicit_roulette::integer_three(b0,b1,b2,rand_val as u32)]}
                    else{
                        let w0=*probs_break.get_unchecked(b0.min(15));
                        let w1=if clen>1{*probs_break.get_unchecked(b1.min(15))}else{0};
                        let total=w0+w1;
                        let r=(rand_val as u32)%total.max(1);
                        if r<w0{ll[0]}else if clen>1 && r-w0<w1{ll[1]}else{ll[0]}
                    };
                    chosen_code
                };
                let v_idx=chosen_code>>1;
                let was_true=chosen_code&1!=0;
                let (is,ie,ds,de)=ranges.of(chosen_code);

                flip_cached(&mut cache,all_data,is,ie,ds,de,v_idx,&mut unsat_list,&mut unsat_pos,scratch);

                rounds += 1;

                let cur = unsat_list.len();
                if cur < best_unsat {
                    best_unsat = cur;
                    cache.restore_variables(cl,co,&mut vars);
                    best_vars.copy_from_slice(&vars);
                }
            }
            }

        }

        if unsat_list.is_empty() {cache.restore_variables(cl,co,&mut vars);}
        let final_vars = if unsat_list.is_empty() { vars } else { best_vars };
        let _ = save_solution(&Solution { variables: final_vars });

        Ok(())
    }

    #[inline(always)]
    unsafe fn flip_cached<C:CacheOps>(
        cache:&mut C, all_data:&[u32], is:usize,ie:usize,ds:usize,de:usize,
        variable:usize, unsat_list:&mut Vec<u32>,unsat_pos:&mut [u32],scratch:*mut u32,
    ) {
        let gains=cache.gain_collect(all_data.get_unchecked(is..ie),variable,scratch);
        for i in 0..gains {
            let c=*scratch.add(i) as usize;
            let pos=*unsat_pos.get_unchecked(c) as usize;
            let last_index=unsat_list.len()-1;
            let last_clause=*unsat_list.get_unchecked(last_index) as usize;
            *unsat_list.get_unchecked_mut(pos)=last_clause as u32;
            *unsat_pos.get_unchecked_mut(last_clause)=pos as u32;
            // Removed clauses have no readable position until the next insertion.
            unsat_list.set_len(last_index);
        }
        let losses=cache.lose_many(all_data.get_unchecked(ds..de),variable,scratch);
        let len=unsat_list.len();
        // At most one live entry per clause: len+losses <= nc <= capacity.
        for i in 0..losses {
            let c=*scratch.add(i);
            *unsat_pos.get_unchecked_mut(c as usize)=(len+i) as u32;
            unsat_list.as_mut_ptr().add(len+i).write(c);
        }
        unsat_list.set_len(len+losses);
        cache.set_break(variable,gains as u32);
    }
}

pub(super) mod sat {
// SAT-only complementary stage: partial final snapshots are intentionally omitted.
// Adapted from a118 engine_iv by NVX, itself derived from sat_imp_v4. This v7 file is modified; historical verbatim/benchmark notes below describe the upstream origin.
// R38: preserve engine_iv search trajectory; use exact selection and packed literal order.
// engine_iv — PORT VERBATIM de sat_imp_v4 (algo 60, qualifier mainnet c001_a098),
// reduit au chemin t4 (nv<=5000, density>=4.25 => track1). PREUVE : bench 34816
// (v5496, t4 seed=local, hp={"max_fuel_high":400e9}) = {3,7,12,17,27,28} — le nonce 28
// est HORS de l'union de nos 585 benchs a map. Ce moteur est le run B du portfolio t4.
// Preprocessing + dispatch = mod.rs d'imp_v4 VERBATIM (memes lignes, seules les branches
// non-t4 sont retirees) ; track1 = module inline BYTE-IDENTIQUE a track1.rs.
use anyhow::Result;
use rand::{rngs::SmallRng, Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use tig_challenges::satisfiability::*;

#[derive(Serialize, Deserialize)]
pub struct Hyperparameters {
    pub base_prob: Option<f64>,
    pub max_prob: Option<f64>,
    pub check_interval: Option<usize>,
    pub stagnation_limit: Option<usize>,
    pub perturbation_flips: Option<usize>,
    pub max_fuel_high: Option<f64>,
    pub max_fuel_low: Option<f64>,
}


// Keep the original IV restart result separate from the new weak-route
// decision. A transient close assignment must protect the independent tail.
#[derive(Default)]
pub struct Progress {
    pub stayed_high: bool,
    pub screen_tail: bool,
    // Nonzero only when an ordinary IV suffix was actually omitted.
    pub as_reduction: u64,
}

pub fn solve(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    hyperparameters: &Option<Map<String, Value>>,
    screen: bool,
    shorten_for_as: bool,
) -> Result<Progress> {
    let hp: Option<Hyperparameters> = hyperparameters.as_ref().and_then(|m| {
        serde_json::from_value(Value::Object(m.clone())).ok()
    });

    let nv = challenge.num_variables;
    let _ = save_solution(&Solution { variables: vec![false; nv] });
    let mut rng = SmallRng::seed_from_u64(u64::from_le_bytes(challenge.seed[..8].try_into().unwrap()));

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

    track1::solve(&hp, &mut rng, nv, nc, density, p_cnt, n_cnt, &all_off, &p_bound, &all_data, &mut cl, &co, save_solution, screen, shorten_for_as)
}

mod track1 {
    use super::super::donor_kernel::exact_div;
    use super::super::track1_cached::explicit_roulette;
    use super::super::track1_cached::signed_order::{SignedOrder as ClauseOrder,LiteralRanges};
    use super::super::donor_kernel::subset_cache::{SmallBreakCache,Byte13BreakCache,CacheOps};
    use anyhow::Result;
    use rand::{rngs::SmallRng, Rng};
    use tig_challenges::satisfiability::*;
    use super::{Hyperparameters, Progress};

    // The full nominal IV budget still determines the original sampling
    // boundaries and whether to capture a one-clause warm start. Only check
    // for an earlier AS handoff at those same boundaries, after the snapshot.
    struct Handoff {
        next: usize,
        grace: usize,
        first_round: usize,
        first_left: u64,
        max_reduction: u64,
    }

    impl Handoff {
        #[inline(never)]
        fn new(
            enabled: bool, short_iv: bool, rounds: usize, full: usize,
            base_fuel: f64, flip_fuel: f64,
        ) -> Self {
            if !enabled || flip_fuel <= 0.0 {
                return Self {
                    next: full, grace: full, first_round: rounds,
                    first_left: 0, max_reduction: 0,
                };
            }
            let at = |fuel: f64| (((fuel - base_fuel).max(0.0) / flip_fuel) as usize).min(full);
            let next = if short_iv { at(36_000_000_000.0) } else { at(108_000_000_000.0) };
            Self {
                next,
                grace: if short_iv { at(38_000_000_000.0) } else { next },
                first_round: rounds,
                // Exclude initialization and the high-residual restart phase.
                first_left: super::super::super::fuel_remaining(),
                max_reduction: if short_iv { 15_000_000_000 } else { 22_000_000_000 },
            }
        }

        #[inline(never)]
        fn reduction(&mut self, rounds: usize, full: usize, captured_single: bool) -> Option<u64> {
            // Give IV50 another short window if it has no rescue seed yet.
            if !captured_single && rounds < self.grace {
                self.next = self.grace;
                return None;
            }
            let observed = rounds.saturating_sub(self.first_round);
            let used = self.first_left.saturating_sub(super::super::super::fuel_remaining());
            if observed < (1 << 22) || used == 0 {
                // Insufficient steady-state work to price the omitted suffix.
                self.next = full;
                return None;
            }
            // Price only the skipped flips at the measured rate. Retain a
            // six-percent margin for variation in cost over the rest of IV.
            let skipped = full.saturating_sub(rounds);
            let estimate = (used as u128 * skipped as u128 * 94) / (observed as u128 * 100);
            Some(estimate.min(self.max_reduction as u128) as u64)
        }
    }

    // The IV gate runs at existing control points. It never creates an extra
    // kick or a new one-conflict snapshot in a surviving walk.
    #[inline(always)]
    fn give_up(rounds: usize, best: usize, next: &mut usize) -> bool {
        if rounds < *next { return false; }
        if *next == 1 << 26 {
            *next = 1 << 27;
            best >= 5
        } else {
            *next = usize::MAX;
            best >= 4
        }
    }

    pub fn solve(
        hp: &Option<Hyperparameters>,
        rng: &mut SmallRng,
        nv: usize, nc: usize, density: f64,
        p_cnt: Vec<u32>, n_cnt: Vec<u32>,
        all_off: &[u32], p_bound: &[u32],
        all_data: &[u32],
        cl: &mut Vec<i32>, co: &[u32],
        save_solution: &dyn Fn(&Solution) -> Result<()>,
        screen: bool,
        shorten_for_as: bool,
    ) -> Result<Progress> {
        let narrow = nv <= 8192 && p_cnt.iter().zip(&n_cnt).all(|(&p,&n)| p+n <= 255);
        // Compile progress tracking out of IV130 and the ordinary IV50.
        macro_rules! run {
            ($cache:ty, $screen:literal) => {
                solve_impl::<$cache, $screen>(
                    hp, rng, nv, nc, density, p_cnt, n_cnt, all_off, p_bound,
                    all_data, cl, co, save_solution, shorten_for_as,
                )
            };
        }
        match (narrow, screen) {
            (true, false) => run!(Byte13BreakCache, false),
            (false, false) => run!(SmallBreakCache, false),
            (true, true) => run!(Byte13BreakCache, true),
            (false, true) => run!(SmallBreakCache, true),
        }
    }
    fn solve_impl<C:CacheOps, const SCREEN: bool>(
        hp: &Option<Hyperparameters>,
        rng: &mut SmallRng,
        nv: usize, nc: usize, density: f64,
        p_cnt: Vec<u32>, n_cnt: Vec<u32>,
        all_off: &[u32], p_bound: &[u32],
        all_data: &[u32],
        cl: &mut Vec<i32>, co: &[u32],
        save_solution: &dyn Fn(&Solution) -> Result<()>,
        shorten_for_as: bool,
    ) -> Result<Progress> {
        let max_fuel = hp.as_ref().and_then(|h| h.max_fuel_high).unwrap_or(160_000_000_000.0);

        let avg_clause_size = cl.len() as f64 / nc as f64;
        let difficulty_factor = density * avg_clause_size.sqrt();
        let scale_factor = if nv > 25000 { 1.5 } else { 1.0 };
        let base_fuel = (2000.0 + 100.0 * difficulty_factor) * (nv as f64).sqrt() * scale_factor;
        let flip_fuel = (200.0 + difficulty_factor) / scale_factor;
        let remaining = (max_fuel - base_fuel).max(0.0);
        let max_flips = if flip_fuel > 0.0 { (remaining / flip_fuel) as usize } else { 0 };

        let nad = 1.0;
        let random_threshold = if nv >= 30000 { 0.01 } else { 0.003 };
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

        let mut unsat_list: Vec<u32> = Vec::with_capacity(nc);
        let mut unsat_pos = vec![u32::MAX; nc];

        for c in 0..nc {
            let s = co[c] as usize;
            let e = co[c + 1] as usize;
            let mut g = 0u8;
            for j in s..e {
                let l = cl[j];
                let v = (l.abs() - 1) as usize;
                if (l > 0 && vars[v]) || (l < 0 && !vars[v]) { g += 1; }
            }
            if g == 0 {
                unsat_pos[c] = unsat_list.len() as u32;
                unsat_list.push(c as u32);
            }
        }

        if unsat_list.is_empty() {
            let _ = save_solution(&Solution { variables: vars });
            return Ok(Progress::default());
        }

        let large_problem_scale = ((nv as f64 - 25000.0) / 35000.0).max(0.0).min(1.0);
        let base_interval = 60.0 - 30.0 * large_problem_scale;
        let min_interval = if large_problem_scale > 0.0 { 15.0 } else { 25.0 };
        let density_factor_ci = if density > 4.0 { 1.2 } else { 1.0 };
        let check_interval = hp.as_ref().and_then(|h| h.check_interval)
            .unwrap_or((base_interval * density_factor_ci * (1.0 + (density / 3.0).ln().max(0.0))).max(min_interval) as usize);

        let mut last_check_residual = unsat_list.len();
        let mut rounds = 0usize;
        let mut stagnation = 0usize;
        let stagnation_limit_t4 = hp.as_ref().and_then(|h| h.stagnation_limit).unwrap_or(3);

        let probs_break: [u32; 16] = [2535, 551, 233, 127, 80, 55, 41, 30, 24, 19, 16, 13, 11, 9, 8, 7];

        let mut current_reinit_stagnation: usize = ((nv * nc / 1000) as usize).clamp(1000, 500000);
        const REINIT_MIN_UNSAT: usize = 10;
        const MAX_REINITS: usize = 50;

        let mut best_unsat = unsat_list.len();
        // Unlike best_unsat, this minimum spans all IV restarts and includes
        // intermediate kick states. Never feed it into the IV restart policy.
        let mut iv_min = best_unsat;
        let mut next_screen = 1usize << 26;
        let mut stagnation_count: usize = 0;
        let mut reinit_count: usize = 0;

        // Scratch space covers every incidence of any flipped variable. The
        // cache reports changed clauses in the original occurrence-list order.
        let max_degree = all_off.windows(2).map(|w| (w[1]-w[0]) as usize).max().unwrap_or(0).max(1);
        let mut changed = Vec::<u32>::with_capacity(max_degree);
        let scratch = changed.as_mut_ptr();
        let mut order = ClauseOrder::new(cl,co);
        let ranges = LiteralRanges::new(all_off,p_bound);
        let mut next_check_interval = check_interval;
        let mut cache = C::new(nv, &cl, co, &vars);
        unsafe {
            // A best residual below ten is monotone from here: neither
            // restart nor max-restart termination can become active again.
            if best_unsat >= REINIT_MIN_UNSAT {
            loop {
            if super::super::super::budget_stop() { break; }
                if rounds >= max_flips { break; }
                if unsat_list.is_empty() { break; }
                if SCREEN && give_up(rounds, iv_min, &mut next_screen) {
                    return Ok(Progress { stayed_high: true, screen_tail: true, as_reduction: 0 });
                }

                if reinit_count >= MAX_REINITS && stagnation_count >= current_reinit_stagnation && best_unsat >= REINIT_MIN_UNSAT {
                    break;
                }

                if stagnation_count >= current_reinit_stagnation && best_unsat >= REINIT_MIN_UNSAT && reinit_count < MAX_REINITS {
                    reinit_count += 1;
                    let reinit_factor = if density > 4.0 { 1.5 } else { 1.3 };
                    current_reinit_stagnation = ((current_reinit_stagnation as f64 * reinit_factor) as usize).clamp(1000, 500000);

                    for v in 0..nv { vars[v] = false; }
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

                    unsat_list.clear();
                    unsat_pos.fill(u32::MAX);
                    for c in 0..nc {
                        let s = co[c] as usize;
                        let e = co[c + 1] as usize;
                        let mut g = 0u8;
                        for j in s..e {
                            let l = cl[j];
                            let v = (l.abs() - 1) as usize;
                            if (l > 0 && vars[v]) || (l < 0 && !vars[v]) { g += 1; }
                        }
                        if g == 0 {
                            unsat_pos[c] = unsat_list.len() as u32;
                            unsat_list.push(c as u32);
                        }
                    }

                    cache = C::new(nv, &cl, co, &vars);
                    best_unsat = unsat_list.len();
                    if SCREEN { iv_min = iv_min.min(best_unsat); }
                    stagnation_count = 0;
                }

                if (rounds == next_check_interval || check_interval == 0) && rounds % check_interval == 0 && rounds > 0 {
                    next_check_interval = next_check_interval.wrapping_add(check_interval);
                    let progress = last_check_residual as i64 - unsat_list.len() as i64;

                    if progress <= 0 {
                        stagnation += 1;

                        if stagnation >= stagnation_limit_t4 {
                            let kicks = if stagnation >= 8 { 6 } else { 3 };
                            for _ in 0..kicks {
                                if unsat_list.is_empty() { break; }

                                let rid = exact_div::rem(rng.gen::<usize>(),unsat_list.len());
                                let pcid = *unsat_list.get_unchecked(rid) as usize;
                                let len = order.len(pcid);
                                if len == 0 { continue; }
                                let lit = order.lit(pcid,exact_div::clause_rem(rng.gen::<usize>(),len));
                                let v = (lit.abs()-1) as usize;
                                let was_true = lit < 0;
                                let (is,ie,ds,de) = ranges.of((v<<1)|(was_true as usize));

                                flip_cached(&mut cache,all_data,is,ie,ds,de,v,&mut unsat_list,&mut unsat_pos,scratch);
                                if SCREEN { iv_min = iv_min.min(unsat_list.len()); }
                                *vars.get_unchecked_mut(v) = !was_true;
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

                let cid = *unsat_list.get_unchecked(exact_div::rem32_nonzero_small(rand_val as u32,unsat_list.len())) as usize;
                let clen = order.len(cid);
                let chosen_code=if clen==3 {
                    super::super::track1_cached::shaped_choice::choose_three(&mut order,cid,&cache,rand_val)
                } else {
                if clen > 1 { order.swap(cid,0,exact_div::clause_rem(rand_val,clen)); }

                let ll=order.codes(cid);
                let vv=[ll[0]>>1,ll[1]>>1,ll[2]>>1];
                let b0=cache.breaks_of(vv[0]);
                let b1=if clen>1{cache.breaks_of(vv[1])}else{1};
                let b2=if clen>2{cache.breaks_of(vv[2])}else{1};
                let zero_mask=((b0==0)as usize)|(((b1==0)as usize)<<1)|(((b2==0)as usize)<<2);
                let chosen_code=if zero_mask!=0{ClauseOrder::choose_zero(ll,zero_mask,rand_val)}
                    else if clen==3{ll[explicit_roulette::integer_three(b0,b1,b2,rand_val as u32)]}
                    else{
                        let w0=*probs_break.get_unchecked(b0.min(15));
                        let w1=if clen>1{*probs_break.get_unchecked(b1.min(15))}else{0};
                        let total=w0+w1;
                        let r=(rand_val as u32)%total.max(1);
                        if r<w0{ll[0]}else if clen>1 && r-w0<w1{ll[1]}else{ll[0]}
                    };
                    chosen_code
                };
                let v_idx=chosen_code>>1;
                let was_true=chosen_code&1!=0;
                let (is,ie,ds,de)=ranges.of(chosen_code);

                flip_cached(&mut cache,all_data,is,ie,ds,de,v_idx,&mut unsat_list,&mut unsat_pos,scratch);
                if SCREEN { iv_min = iv_min.min(unsat_list.len()); }
                *vars.get_unchecked_mut(v_idx) = !was_true;
                rounds += 1;

                let cur = unsat_list.len();
                if cur < best_unsat {
                    best_unsat = cur;
                    stagnation_count = 0;
                } else {
                    stagnation_count += 1;
                }
                if best_unsat < REINIT_MIN_UNSAT { break; }
            }
            }
            if best_unsat < REINIT_MIN_UNSAT {
            let mut captured_single = false;
            let short_iv = max_fuel == 50_000_000_000.0;
            let mut handoff = Handoff::new(
                shorten_for_as && !SCREEN, short_iv, rounds, max_flips, base_fuel, flip_fuel,
            );
            loop {
                if super::super::super::budget_stop() { break; }
                if unsat_list.is_empty() { break; }
                if short_iv && !captured_single && unsat_list.len() == 1 {
                    cache.restore_variables(cl,co,&mut vars);
                    save_solution(&Solution { variables: vars.clone() })?;
                    captured_single = true;
                }
                if rounds >= handoff.next {
                    if rounds >= max_flips { break; }
                    if let Some(as_reduction) = handoff.reduction(rounds, max_flips, captured_single) {
                        return Ok(Progress { as_reduction, ..Progress::default() });
                    }
                }
                if SCREEN && give_up(rounds, iv_min, &mut next_screen) {
                    return Ok(Progress { stayed_high: false, screen_tail: true, as_reduction: 0 });
                }
                if (rounds == next_check_interval || check_interval == 0) && rounds % check_interval == 0 && rounds > 0 {
                    next_check_interval = next_check_interval.wrapping_add(check_interval);
                    let progress = last_check_residual as i64 - unsat_list.len() as i64;

                    if progress <= 0 {
                        stagnation += 1;

                        if stagnation >= stagnation_limit_t4 {
                            let kicks = if stagnation >= 8 { 6 } else { 3 };
                            for _ in 0..kicks {
                                if unsat_list.is_empty() { break; }

                                let rid = exact_div::rem(rng.gen::<usize>(),unsat_list.len());
                                let pcid = *unsat_list.get_unchecked(rid) as usize;
                                let len = order.len(pcid);
                                if len == 0 { continue; }
                                let lit = order.lit(pcid,exact_div::clause_rem(rng.gen::<usize>(),len));
                                let v = (lit.abs()-1) as usize;
                                let was_true = lit < 0;
                                let (is,ie,ds,de) = ranges.of((v<<1)|(was_true as usize));

                                flip_cached(&mut cache,all_data,is,ie,ds,de,v,&mut unsat_list,&mut unsat_pos,scratch);
                                if SCREEN { iv_min = iv_min.min(unsat_list.len()); }
                                // Cache states retain the complete live assignment.
                            }
                            stagnation = 0;
                        }
                    } else {
                        stagnation = 0;
                    }

                    last_check_residual = unsat_list.len();
                }

                if unsat_list.is_empty() { break; }

                // Restart decisions are permanently inactive here. Preserve
                // the exact kick rounds, RNG draws and absolute flip budget.
                let phase_end=if next_check_interval>rounds {
                    next_check_interval.min(max_flips)
                } else { rounds.saturating_add(1).min(max_flips) };
                // The enclosing loop polls remaining fuel at every segment.
                let phase_end = phase_end.min(rounds.saturating_add(128));
                while rounds<phase_end && !unsat_list.is_empty() {
                let rand_val = rng.gen::<usize>();

                let cid = *unsat_list.get_unchecked(exact_div::rem32_nonzero_small(rand_val as u32,unsat_list.len())) as usize;
                let clen = order.len(cid);
                let chosen_code=if clen==3 {
                    super::super::track1_cached::shaped_choice::choose_three(&mut order,cid,&cache,rand_val)
                } else {
                if clen > 1 { order.swap(cid,0,exact_div::clause_rem(rand_val,clen)); }

                let ll=order.codes(cid);
                let vv=[ll[0]>>1,ll[1]>>1,ll[2]>>1];
                let b0=cache.breaks_of(vv[0]);
                let b1=if clen>1{cache.breaks_of(vv[1])}else{1};
                let b2=if clen>2{cache.breaks_of(vv[2])}else{1};
                let zero_mask=((b0==0)as usize)|(((b1==0)as usize)<<1)|(((b2==0)as usize)<<2);
                let chosen_code=if zero_mask!=0{ClauseOrder::choose_zero(ll,zero_mask,rand_val)}
                    else if clen==3{ll[explicit_roulette::integer_three(b0,b1,b2,rand_val as u32)]}
                    else{
                        let w0=*probs_break.get_unchecked(b0.min(15));
                        let w1=if clen>1{*probs_break.get_unchecked(b1.min(15))}else{0};
                        let total=w0+w1;
                        let r=(rand_val as u32)%total.max(1);
                        if r<w0{ll[0]}else if clen>1 && r-w0<w1{ll[1]}else{ll[0]}
                    };
                    chosen_code
                };
                let v_idx=chosen_code>>1;
                let was_true=chosen_code&1!=0;
                let (is,ie,ds,de)=ranges.of(chosen_code);

                flip_cached(&mut cache,all_data,is,ie,ds,de,v_idx,&mut unsat_list,&mut unsat_pos,scratch);
                if SCREEN { iv_min = iv_min.min(unsat_list.len()); }

                rounds += 1;

                } // main flips before the next original check
            }
            }

        }

        if unsat_list.is_empty() {
            cache.restore_variables(cl,co,&mut vars);
            let _ = save_solution(&Solution { variables: vars });
            return Ok(Progress::default());
        }

        // Once the tracked best falls below the threshold, this search
        // leaves the restart loop permanently.
        let stayed_high = best_unsat >= REINIT_MIN_UNSAT;
        // The original high-residual loop can exhaust all its restarts
        // before the first new check. Still give that case an R5 prefix.
        Ok(Progress { stayed_high, screen_tail: SCREEN && stayed_high && iv_min >= 4, as_reduction: 0 })
    }

    #[inline(always)]
    unsafe fn flip_cached<C:CacheOps>(
        cache:&mut C, all_data:&[u32], is:usize,ie:usize,ds:usize,de:usize,
        variable:usize, unsat_list:&mut Vec<u32>,unsat_pos:&mut [u32],scratch:*mut u32,
    ) {
        let gains=cache.gain_collect(all_data.get_unchecked(is..ie),variable,scratch);
        use super::super::super::track1::list_updates;
        list_updates::remove(unsat_list,unsat_pos,scratch,gains);
        let losses=cache.lose_many(all_data.get_unchecked(ds..de),variable,scratch);
        list_updates::append(unsat_list,unsat_pos,scratch,losses);
        cache.set_break(variable,gains as u32);
    }
}

}

pub(super) mod rescue {
// Independent near-solution rescue; original engine_iv.rs remains unchanged.
// Adapted from a118 engine_iv by NVX, itself derived from sat_imp_v4. This v7 file is modified; historical verbatim/benchmark notes below describe the upstream origin.
// R38: preserve engine_iv search trajectory; use exact selection and packed literal order.
// engine_iv — PORT VERBATIM de sat_imp_v4 (algo 60, qualifier mainnet c001_a098),
// reduit au chemin t4 (nv<=5000, density>=4.25 => track1). PREUVE : bench 34816
// (v5496, t4 seed=local, hp={"max_fuel_high":400e9}) = {3,7,12,17,27,28} — le nonce 28
// est HORS de l'union de nos 585 benchs a map. Ce moteur est le run B du portfolio t4.
// Preprocessing + dispatch = mod.rs d'imp_v4 VERBATIM (memes lignes, seules les branches
// non-t4 sont retirees) ; track1 = module inline BYTE-IDENTIQUE a track1.rs.
use anyhow::Result;
use rand::{rngs::SmallRng, Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use tig_challenges::satisfiability::*;

#[derive(Serialize, Deserialize)]
pub struct Hyperparameters {
    pub base_prob: Option<f64>,
    pub max_prob: Option<f64>,
    pub check_interval: Option<usize>,
    pub stagnation_limit: Option<usize>,
    pub perturbation_flips: Option<usize>,
    pub max_fuel_high: Option<f64>,
    pub max_fuel_low: Option<f64>,
}


pub fn solve(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    hyperparameters: &Option<Map<String, Value>>,
    initial_variables: &[bool],
) -> Result<()> {
    let hp: Option<Hyperparameters> = hyperparameters.as_ref().and_then(|m| {
        serde_json::from_value(Value::Object(m.clone())).ok()
    });

    let nv = challenge.num_variables;
    let _ = save_solution(&Solution { variables: vec![false; nv] });
    let mut rng = SmallRng::seed_from_u64(u64::from_le_bytes(challenge.seed[..8].try_into().unwrap()));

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

    track1::solve(&hp, &mut rng, nv, nc, density, p_cnt, n_cnt, &all_off, &p_bound, &all_data, &mut cl, &co, save_solution, initial_variables)
}

mod track1 {
    use super::super::donor_kernel::exact_div;
    use super::super::track1_cached::explicit_roulette;
    use super::super::track1_cached::signed_order::{SignedOrder as ClauseOrder,LiteralRanges};
    use super::super::donor_kernel::subset_cache::{SmallBreakCache,Byte13BreakCache,CacheOps};
    use anyhow::Result;
    use rand::{rngs::SmallRng, Rng};
    use tig_challenges::satisfiability::*;
    use super::Hyperparameters;

    pub fn solve(
        hp: &Option<Hyperparameters>,
        rng: &mut SmallRng,
        nv: usize, nc: usize, density: f64,
        p_cnt: Vec<u32>, n_cnt: Vec<u32>,
        all_off: &[u32], p_bound: &[u32],
        all_data: &[u32],
        cl: &mut Vec<i32>, co: &[u32],
        save_solution: &dyn Fn(&Solution) -> Result<()>,
        initial_variables: &[bool],
    ) -> Result<()> {
        let narrow = nv <= 8192 && p_cnt.iter().zip(&n_cnt).all(|(&p,&n)| p+n <= 255);
        if narrow {
            solve_impl::<Byte13BreakCache>(hp,rng,nv,nc,density,p_cnt,n_cnt,all_off,p_bound,all_data,cl,co,save_solution,initial_variables)
        } else {
            solve_impl::<SmallBreakCache>(hp,rng,nv,nc,density,p_cnt,n_cnt,all_off,p_bound,all_data,cl,co,save_solution,initial_variables)
        }
    }
    fn solve_impl<C:CacheOps>(
        hp: &Option<Hyperparameters>,
        rng: &mut SmallRng,
        nv: usize, nc: usize, density: f64,
        p_cnt: Vec<u32>, n_cnt: Vec<u32>,
        all_off: &[u32], p_bound: &[u32],
        all_data: &[u32],
        cl: &mut Vec<i32>, co: &[u32],
        save_solution: &dyn Fn(&Solution) -> Result<()>,
        initial_variables: &[bool],
    ) -> Result<()> {
        let max_fuel = hp.as_ref().and_then(|h| h.max_fuel_high).unwrap_or(160_000_000_000.0);

        let avg_clause_size = cl.len() as f64 / nc as f64;
        let difficulty_factor = density * avg_clause_size.sqrt();
        let scale_factor = if nv > 25000 { 1.5 } else { 1.0 };
        let base_fuel = (2000.0 + 100.0 * difficulty_factor) * (nv as f64).sqrt() * scale_factor;
        let flip_fuel = (200.0 + difficulty_factor) / scale_factor;
        let remaining = (max_fuel - base_fuel).max(0.0);
        let max_flips = if flip_fuel > 0.0 { (remaining / flip_fuel) as usize } else { 0 };

        let nad = 1.0;
        let random_threshold = if nv >= 30000 { 0.01 } else { 0.003 };
        assert_eq!(initial_variables.len(), nv);
        let mut vars = initial_variables.to_vec();

        let mut unsat_list: Vec<u32> = Vec::with_capacity(nc);
        let mut unsat_pos = vec![u32::MAX; nc];

        for c in 0..nc {
            let s = co[c] as usize;
            let e = co[c + 1] as usize;
            let mut g = 0u8;
            for j in s..e {
                let l = cl[j];
                let v = (l.abs() - 1) as usize;
                if (l > 0 && vars[v]) || (l < 0 && !vars[v]) { g += 1; }
            }
            if g == 0 {
                unsat_pos[c] = unsat_list.len() as u32;
                unsat_list.push(c as u32);
            }
        }

        if unsat_list.is_empty() {
            let _ = save_solution(&Solution { variables: vars });
            return Ok(());
        }

        let large_problem_scale = ((nv as f64 - 25000.0) / 35000.0).max(0.0).min(1.0);
        let base_interval = 60.0 - 30.0 * large_problem_scale;
        let min_interval = if large_problem_scale > 0.0 { 15.0 } else { 25.0 };
        let density_factor_ci = if density > 4.0 { 1.2 } else { 1.0 };
        let check_interval = hp.as_ref().and_then(|h| h.check_interval)
            .unwrap_or((base_interval * density_factor_ci * (1.0 + (density / 3.0).ln().max(0.0))).max(min_interval) as usize);

        let mut last_check_residual = unsat_list.len();
        let mut rounds = 0usize;
        let mut stagnation = 0usize;
        let stagnation_limit_t4 = hp.as_ref().and_then(|h| h.stagnation_limit).unwrap_or(3);

        let probs_break: [u32; 16] = [2535, 551, 233, 127, 80, 55, 41, 30, 24, 19, 16, 13, 11, 9, 8, 7];

        let mut current_reinit_stagnation: usize = ((nv * nc / 1000) as usize).clamp(1000, 500000);
        const REINIT_MIN_UNSAT: usize = 10;
        const MAX_REINITS: usize = 50;

        let mut best_unsat = unsat_list.len();
        let mut best_vars = vars.clone();
        let mut stagnation_count: usize = 0;
        let mut reinit_count: usize = 0;

        // Scratch space covers every incidence of any flipped variable. The
        // cache reports changed clauses in the original occurrence-list order.
        let max_degree = all_off.windows(2).map(|w| (w[1]-w[0]) as usize).max().unwrap_or(0).max(1);
        let mut changed = Vec::<u32>::with_capacity(max_degree);
        let scratch = changed.as_mut_ptr();
        let mut order = ClauseOrder::new(cl,co);
        let ranges = LiteralRanges::new(all_off,p_bound);
        let mut next_check_interval = check_interval;
        let mut cache = C::new(nv, &cl, co, &vars);
        unsafe {
            // A best residual below ten is monotone from here: neither
            // restart nor max-restart termination can become active again.
            if best_unsat >= REINIT_MIN_UNSAT {
            loop {
            if super::super::super::budget_stop() { break; }
                if rounds >= max_flips { break; }
                if unsat_list.is_empty() { break; }

                if reinit_count >= MAX_REINITS && stagnation_count >= current_reinit_stagnation && best_unsat >= REINIT_MIN_UNSAT {
                    break;
                }

                if stagnation_count >= current_reinit_stagnation && best_unsat >= REINIT_MIN_UNSAT && reinit_count < MAX_REINITS {
                    reinit_count += 1;
                    let reinit_factor = if density > 4.0 { 1.5 } else { 1.3 };
                    current_reinit_stagnation = ((current_reinit_stagnation as f64 * reinit_factor) as usize).clamp(1000, 500000);

                    for v in 0..nv { vars[v] = false; }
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

                    unsat_list.clear();
                    unsat_pos.fill(u32::MAX);
                    for c in 0..nc {
                        let s = co[c] as usize;
                        let e = co[c + 1] as usize;
                        let mut g = 0u8;
                        for j in s..e {
                            let l = cl[j];
                            let v = (l.abs() - 1) as usize;
                            if (l > 0 && vars[v]) || (l < 0 && !vars[v]) { g += 1; }
                        }
                        if g == 0 {
                            unsat_pos[c] = unsat_list.len() as u32;
                            unsat_list.push(c as u32);
                        }
                    }

                    cache = C::new(nv, &cl, co, &vars);
                    best_unsat = unsat_list.len();
                    best_vars.copy_from_slice(&vars);
                    stagnation_count = 0;
                }

                if (rounds == next_check_interval || check_interval == 0) && rounds % check_interval == 0 && rounds > 0 {
                    next_check_interval = next_check_interval.wrapping_add(check_interval);
                    let progress = last_check_residual as i64 - unsat_list.len() as i64;

                    if progress <= 0 {
                        stagnation += 1;

                        if stagnation >= stagnation_limit_t4 {
                            let kicks = if stagnation >= 8 { 6 } else { 3 };
                            for _ in 0..kicks {
                                if unsat_list.is_empty() { break; }

                                let rid = exact_div::rem(rng.gen::<usize>(),unsat_list.len());
                                let pcid = *unsat_list.get_unchecked(rid) as usize;
                                let len = order.len(pcid);
                                if len == 0 { continue; }
                                let lit = order.lit(pcid,exact_div::clause_rem(rng.gen::<usize>(),len));
                                let v = (lit.abs()-1) as usize;
                                let was_true = lit < 0;
                                let (is,ie,ds,de) = ranges.of((v<<1)|(was_true as usize));

                                flip_cached(&mut cache,all_data,is,ie,ds,de,v,&mut unsat_list,&mut unsat_pos,scratch);
                                *vars.get_unchecked_mut(v) = !was_true;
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

                let cid = *unsat_list.get_unchecked(exact_div::rem32_nonzero_small(rand_val as u32,unsat_list.len())) as usize;
                let clen = order.len(cid);
                let chosen_code=if clen==3 {
                    choose_fixed(&order,cid,&cache,rand_val)
                } else {
                if clen > 1 { order.swap(cid,0,exact_div::clause_rem(rand_val,clen)); }

                let ll=order.codes(cid);
                let vv=[ll[0]>>1,ll[1]>>1,ll[2]>>1];
                let b0=cache.breaks_of(vv[0]);
                let b1=if clen>1{cache.breaks_of(vv[1])}else{1};
                let b2=if clen>2{cache.breaks_of(vv[2])}else{1};
                let zero_mask=((b0==0)as usize)|(((b1==0)as usize)<<1)|(((b2==0)as usize)<<2);
                let chosen_code=if zero_mask!=0{ClauseOrder::choose_zero(ll,zero_mask,rand_val)}
                    else if clen==3{ll[explicit_roulette::integer_three(b0,b1,b2,rand_val as u32)]}
                    else{
                        let w0=*probs_break.get_unchecked(b0.min(15));
                        let w1=if clen>1{*probs_break.get_unchecked(b1.min(15))}else{0};
                        let total=w0+w1;
                        let r=(rand_val as u32)%total.max(1);
                        if r<w0{ll[0]}else if clen>1 && r-w0<w1{ll[1]}else{ll[0]}
                    };
                    chosen_code
                };
                let v_idx=chosen_code>>1;
                let was_true=chosen_code&1!=0;
                let (is,ie,ds,de)=ranges.of(chosen_code);

                flip_cached(&mut cache,all_data,is,ie,ds,de,v_idx,&mut unsat_list,&mut unsat_pos,scratch);
                *vars.get_unchecked_mut(v_idx) = !was_true;
                rounds += 1;

                let cur = unsat_list.len();
                if cur < best_unsat {
                    best_unsat = cur;
                    best_vars.copy_from_slice(&vars);
                    stagnation_count = 0;
                } else {
                    stagnation_count += 1;
                }
                if best_unsat < REINIT_MIN_UNSAT { break; }
            }
            }
            if best_unsat < REINIT_MIN_UNSAT {
            loop {
            if super::super::super::budget_stop() { break; }
                if rounds >= max_flips || unsat_list.is_empty() { break; }
                if (rounds == next_check_interval || check_interval == 0) && rounds % check_interval == 0 && rounds > 0 {
                    next_check_interval = next_check_interval.wrapping_add(check_interval);
                    let progress = last_check_residual as i64 - unsat_list.len() as i64;

                    if progress <= 0 {
                        stagnation += 1;

                        if stagnation >= stagnation_limit_t4 {
                            let kicks = if stagnation >= 8 { 6 } else { 3 };
                            for _ in 0..kicks {
                                if unsat_list.is_empty() { break; }

                                let rid = exact_div::rem(rng.gen::<usize>(),unsat_list.len());
                                let pcid = *unsat_list.get_unchecked(rid) as usize;
                                let len = order.len(pcid);
                                if len == 0 { continue; }
                                let lit = order.lit(pcid,exact_div::clause_rem(rng.gen::<usize>(),len));
                                let v = (lit.abs()-1) as usize;
                                let was_true = lit < 0;
                                let (is,ie,ds,de) = ranges.of((v<<1)|(was_true as usize));

                                flip_cached(&mut cache,all_data,is,ie,ds,de,v,&mut unsat_list,&mut unsat_pos,scratch);
                                // Cache states retain the complete live assignment.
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

                let cid = *unsat_list.get_unchecked(exact_div::rem32_nonzero_small(rand_val as u32,unsat_list.len())) as usize;
                let clen = order.len(cid);
                let chosen_code=if clen==3 {
                    choose_fixed(&order,cid,&cache,rand_val)
                } else {
                if clen > 1 { order.swap(cid,0,exact_div::clause_rem(rand_val,clen)); }

                let ll=order.codes(cid);
                let vv=[ll[0]>>1,ll[1]>>1,ll[2]>>1];
                let b0=cache.breaks_of(vv[0]);
                let b1=if clen>1{cache.breaks_of(vv[1])}else{1};
                let b2=if clen>2{cache.breaks_of(vv[2])}else{1};
                let zero_mask=((b0==0)as usize)|(((b1==0)as usize)<<1)|(((b2==0)as usize)<<2);
                let chosen_code=if zero_mask!=0{ClauseOrder::choose_zero(ll,zero_mask,rand_val)}
                    else if clen==3{ll[explicit_roulette::integer_three(b0,b1,b2,rand_val as u32)]}
                    else{
                        let w0=*probs_break.get_unchecked(b0.min(15));
                        let w1=if clen>1{*probs_break.get_unchecked(b1.min(15))}else{0};
                        let total=w0+w1;
                        let r=(rand_val as u32)%total.max(1);
                        if r<w0{ll[0]}else if clen>1 && r-w0<w1{ll[1]}else{ll[0]}
                    };
                    chosen_code
                };
                let v_idx=chosen_code>>1;
                let was_true=chosen_code&1!=0;
                let (is,ie,ds,de)=ranges.of(chosen_code);

                flip_cached(&mut cache,all_data,is,ie,ds,de,v_idx,&mut unsat_list,&mut unsat_pos,scratch);

                rounds += 1;

                let cur = unsat_list.len();
                if cur < best_unsat {
                    best_unsat = cur;
                    cache.restore_variables(cl,co,&mut vars);
                    best_vars.copy_from_slice(&vars);
                }
            }
            }

        }

        if unsat_list.is_empty() {cache.restore_variables(cl,co,&mut vars);}
        let final_vars = if unsat_list.is_empty() { vars } else { best_vars };
        let _ = save_solution(&Solution { variables: final_vars });

        Ok(())
    }

    #[inline(always)]
    unsafe fn choose_fixed<C:CacheOps>(order:&ClauseOrder,cid:usize,cache:&C,word:usize)->usize {
        let ll=order.codes(cid);
        let b0=cache.breaks_of(ll[0]>>1);
        let b1=cache.breaks_of(ll[1]>>1);
        let b2=cache.breaks_of(ll[2]>>1);
        let mask=((b0==0)as usize)|(((b1==0)as usize)<<1)|(((b2==0)as usize)<<2);
        if mask!=0 {ClauseOrder::choose_zero(ll,mask,word)}
        else {ll[explicit_roulette::integer_three(b0,b1,b2,word as u32)]}
    }

    #[inline(always)]
    unsafe fn flip_cached<C:CacheOps>(
        cache:&mut C, all_data:&[u32], is:usize,ie:usize,ds:usize,de:usize,
        variable:usize, unsat_list:&mut Vec<u32>,unsat_pos:&mut [u32],scratch:*mut u32,
    ) {
        let gains=cache.gain_collect(all_data.get_unchecked(is..ie),variable,scratch);
        for i in 0..gains {
            let c=*scratch.add(i) as usize;
            let pos=*unsat_pos.get_unchecked(c) as usize;
            let last_index=unsat_list.len()-1;
            let last_clause=*unsat_list.get_unchecked(last_index) as usize;
            *unsat_list.get_unchecked_mut(pos)=last_clause as u32;
            *unsat_pos.get_unchecked_mut(last_clause)=pos as u32;
            // Removed clauses have no readable position until the next insertion.
            unsat_list.set_len(last_index);
        }
        let losses=cache.lose_many(all_data.get_unchecked(ds..de),variable,scratch);
        let len=unsat_list.len();
        // At most one live entry per clause: len+losses <= nc <= capacity.
        for i in 0..losses {
            let c=*scratch.add(i);
            *unsat_pos.get_unchecked_mut(c as usize)=(len+i) as u32;
            unsat_list.as_mut_ptr().add(len+i).write(c);
        }
        unsat_list.set_len(len+losses);
        cache.set_break(variable,gains as u32);
    }
}

}

pub(super) mod rescue_sat {
// SAT-only complementary stage: partial final snapshots are intentionally omitted.
// Independent near-solution rescue; original engine_iv.rs remains unchanged.
// Adapted from a118 engine_iv by NVX, itself derived from sat_imp_v4. This v7 file is modified; historical verbatim/benchmark notes below describe the upstream origin.
// R38: preserve engine_iv search trajectory; use exact selection and packed literal order.
// engine_iv — PORT VERBATIM de sat_imp_v4 (algo 60, qualifier mainnet c001_a098),
// reduit au chemin t4 (nv<=5000, density>=4.25 => track1). PREUVE : bench 34816
// (v5496, t4 seed=local, hp={"max_fuel_high":400e9}) = {3,7,12,17,27,28} — le nonce 28
// est HORS de l'union de nos 585 benchs a map. Ce moteur est le run B du portfolio t4.
// Preprocessing + dispatch = mod.rs d'imp_v4 VERBATIM (memes lignes, seules les branches
// non-t4 sont retirees) ; track1 = module inline BYTE-IDENTIQUE a track1.rs.
use anyhow::Result;
use rand::{rngs::SmallRng, Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use tig_challenges::satisfiability::*;

#[derive(Serialize, Deserialize)]
pub struct Hyperparameters {
    pub base_prob: Option<f64>,
    pub max_prob: Option<f64>,
    pub check_interval: Option<usize>,
    pub stagnation_limit: Option<usize>,
    pub perturbation_flips: Option<usize>,
    pub max_fuel_high: Option<f64>,
    pub max_fuel_low: Option<f64>,
}


pub fn solve(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    hyperparameters: &Option<Map<String, Value>>,
    initial_variables: &[bool],
) -> Result<()> {
    let hp: Option<Hyperparameters> = hyperparameters.as_ref().and_then(|m| {
        serde_json::from_value(Value::Object(m.clone())).ok()
    });

    let nv = challenge.num_variables;
    let _ = save_solution(&Solution { variables: vec![false; nv] });
    let mut rng = SmallRng::seed_from_u64(u64::from_le_bytes(challenge.seed[..8].try_into().unwrap()));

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

    track1::solve(&hp, &mut rng, nv, nc, density, p_cnt, n_cnt, &all_off, &p_bound, &all_data, &mut cl, &co, save_solution, initial_variables)
}

mod track1 {
    use super::super::donor_kernel::exact_div;
    use super::super::track1_cached::explicit_roulette;
    use super::super::track1_cached::signed_order::{SignedOrder as ClauseOrder,LiteralRanges};
    use super::super::donor_kernel::subset_cache::{SmallBreakCache,Byte13BreakCache,CacheOps};
    use anyhow::Result;
    use rand::{rngs::SmallRng, Rng};
    use tig_challenges::satisfiability::*;
    use super::Hyperparameters;

    pub fn solve(
        hp: &Option<Hyperparameters>,
        rng: &mut SmallRng,
        nv: usize, nc: usize, density: f64,
        p_cnt: Vec<u32>, n_cnt: Vec<u32>,
        all_off: &[u32], p_bound: &[u32],
        all_data: &[u32],
        cl: &mut Vec<i32>, co: &[u32],
        save_solution: &dyn Fn(&Solution) -> Result<()>,
        initial_variables: &[bool],
    ) -> Result<()> {
        let narrow = nv <= 8192 && p_cnt.iter().zip(&n_cnt).all(|(&p,&n)| p+n <= 255);
        if narrow {
            solve_impl::<Byte13BreakCache>(hp,rng,nv,nc,density,p_cnt,n_cnt,all_off,p_bound,all_data,cl,co,save_solution,initial_variables)
        } else {
            solve_impl::<SmallBreakCache>(hp,rng,nv,nc,density,p_cnt,n_cnt,all_off,p_bound,all_data,cl,co,save_solution,initial_variables)
        }
    }
    fn solve_impl<C:CacheOps>(
        hp: &Option<Hyperparameters>,
        rng: &mut SmallRng,
        nv: usize, nc: usize, density: f64,
        p_cnt: Vec<u32>, n_cnt: Vec<u32>,
        all_off: &[u32], p_bound: &[u32],
        all_data: &[u32],
        cl: &mut Vec<i32>, co: &[u32],
        save_solution: &dyn Fn(&Solution) -> Result<()>,
        initial_variables: &[bool],
    ) -> Result<()> {
        let max_fuel = hp.as_ref().and_then(|h| h.max_fuel_high).unwrap_or(160_000_000_000.0);

        let avg_clause_size = cl.len() as f64 / nc as f64;
        let difficulty_factor = density * avg_clause_size.sqrt();
        let scale_factor = if nv > 25000 { 1.5 } else { 1.0 };
        let base_fuel = (2000.0 + 100.0 * difficulty_factor) * (nv as f64).sqrt() * scale_factor;
        let flip_fuel = (200.0 + difficulty_factor) / scale_factor;
        let remaining = (max_fuel - base_fuel).max(0.0);
        let max_flips = if flip_fuel > 0.0 { (remaining / flip_fuel) as usize } else { 0 };

        let nad = 1.0;
        let random_threshold = if nv >= 30000 { 0.01 } else { 0.003 };
        assert_eq!(initial_variables.len(), nv);
        let mut vars = initial_variables.to_vec();

        let mut unsat_list: Vec<u32> = Vec::with_capacity(nc);
        let mut unsat_pos = vec![u32::MAX; nc];

        for c in 0..nc {
            let s = co[c] as usize;
            let e = co[c + 1] as usize;
            let mut g = 0u8;
            for j in s..e {
                let l = cl[j];
                let v = (l.abs() - 1) as usize;
                if (l > 0 && vars[v]) || (l < 0 && !vars[v]) { g += 1; }
            }
            if g == 0 {
                unsat_pos[c] = unsat_list.len() as u32;
                unsat_list.push(c as u32);
            }
        }

        if unsat_list.is_empty() {
            let _ = save_solution(&Solution { variables: vars });
            return Ok(());
        }

        let large_problem_scale = ((nv as f64 - 25000.0) / 35000.0).max(0.0).min(1.0);
        let base_interval = 60.0 - 30.0 * large_problem_scale;
        let min_interval = if large_problem_scale > 0.0 { 15.0 } else { 25.0 };
        let density_factor_ci = if density > 4.0 { 1.2 } else { 1.0 };
        let check_interval = hp.as_ref().and_then(|h| h.check_interval)
            .unwrap_or((base_interval * density_factor_ci * (1.0 + (density / 3.0).ln().max(0.0))).max(min_interval) as usize);

        let mut last_check_residual = unsat_list.len();
        let mut rounds = 0usize;
        let mut stagnation = 0usize;
        let stagnation_limit_t4 = hp.as_ref().and_then(|h| h.stagnation_limit).unwrap_or(3);

        let probs_break: [u32; 16] = [2535, 551, 233, 127, 80, 55, 41, 30, 24, 19, 16, 13, 11, 9, 8, 7];

        let mut current_reinit_stagnation: usize = ((nv * nc / 1000) as usize).clamp(1000, 500000);
        const REINIT_MIN_UNSAT: usize = 10;
        const MAX_REINITS: usize = 50;

        let mut best_unsat = unsat_list.len();
        let mut stagnation_count: usize = 0;
        let mut reinit_count: usize = 0;

        // Scratch space covers every incidence of any flipped variable. The
        // cache reports changed clauses in the original occurrence-list order.
        let max_degree = all_off.windows(2).map(|w| (w[1]-w[0]) as usize).max().unwrap_or(0).max(1);
        let mut changed = Vec::<u32>::with_capacity(max_degree);
        let scratch = changed.as_mut_ptr();
        let mut order = ClauseOrder::new(cl,co);
        let ranges = LiteralRanges::new(all_off,p_bound);
        let mut next_check_interval = check_interval;
        let mut cache = C::new(nv, &cl, co, &vars);
        unsafe {
            // A best residual below ten is monotone from here: neither
            // restart nor max-restart termination can become active again.
            if best_unsat >= REINIT_MIN_UNSAT {
            loop {
            if super::super::super::budget_stop() { break; }
                if rounds >= max_flips { break; }
                if unsat_list.is_empty() { break; }

                if reinit_count >= MAX_REINITS && stagnation_count >= current_reinit_stagnation && best_unsat >= REINIT_MIN_UNSAT {
                    break;
                }

                if stagnation_count >= current_reinit_stagnation && best_unsat >= REINIT_MIN_UNSAT && reinit_count < MAX_REINITS {
                    reinit_count += 1;
                    let reinit_factor = if density > 4.0 { 1.5 } else { 1.3 };
                    current_reinit_stagnation = ((current_reinit_stagnation as f64 * reinit_factor) as usize).clamp(1000, 500000);

                    for v in 0..nv { vars[v] = false; }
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

                    unsat_list.clear();
                    unsat_pos.fill(u32::MAX);
                    for c in 0..nc {
                        let s = co[c] as usize;
                        let e = co[c + 1] as usize;
                        let mut g = 0u8;
                        for j in s..e {
                            let l = cl[j];
                            let v = (l.abs() - 1) as usize;
                            if (l > 0 && vars[v]) || (l < 0 && !vars[v]) { g += 1; }
                        }
                        if g == 0 {
                            unsat_pos[c] = unsat_list.len() as u32;
                            unsat_list.push(c as u32);
                        }
                    }

                    cache = C::new(nv, &cl, co, &vars);
                    best_unsat = unsat_list.len();
                    stagnation_count = 0;
                }

                if (rounds == next_check_interval || check_interval == 0) && rounds % check_interval == 0 && rounds > 0 {
                    next_check_interval = next_check_interval.wrapping_add(check_interval);
                    let progress = last_check_residual as i64 - unsat_list.len() as i64;

                    if progress <= 0 {
                        stagnation += 1;

                        if stagnation >= stagnation_limit_t4 {
                            let kicks = if stagnation >= 8 { 6 } else { 3 };
                            for _ in 0..kicks {
                                if unsat_list.is_empty() { break; }

                                let rid = exact_div::rem(rng.gen::<usize>(),unsat_list.len());
                                let pcid = *unsat_list.get_unchecked(rid) as usize;
                                let len = order.len(pcid);
                                if len == 0 { continue; }
                                let lit = order.lit(pcid,exact_div::clause_rem(rng.gen::<usize>(),len));
                                let v = (lit.abs()-1) as usize;
                                let was_true = lit < 0;
                                let (is,ie,ds,de) = ranges.of((v<<1)|(was_true as usize));

                                flip_cached(&mut cache,all_data,is,ie,ds,de,v,&mut unsat_list,&mut unsat_pos,scratch);
                                *vars.get_unchecked_mut(v) = !was_true;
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

                let cid = *unsat_list.get_unchecked(exact_div::rem32_nonzero_small(rand_val as u32,unsat_list.len())) as usize;
                let clen = order.len(cid);
                let chosen_code=if clen==3 {
                    choose_fixed(&order,cid,&cache,rand_val)
                } else {
                if clen > 1 { order.swap(cid,0,exact_div::clause_rem(rand_val,clen)); }

                let ll=order.codes(cid);
                let vv=[ll[0]>>1,ll[1]>>1,ll[2]>>1];
                let b0=cache.breaks_of(vv[0]);
                let b1=if clen>1{cache.breaks_of(vv[1])}else{1};
                let b2=if clen>2{cache.breaks_of(vv[2])}else{1};
                let zero_mask=((b0==0)as usize)|(((b1==0)as usize)<<1)|(((b2==0)as usize)<<2);
                let chosen_code=if zero_mask!=0{ClauseOrder::choose_zero(ll,zero_mask,rand_val)}
                    else if clen==3{ll[explicit_roulette::integer_three(b0,b1,b2,rand_val as u32)]}
                    else{
                        let w0=*probs_break.get_unchecked(b0.min(15));
                        let w1=if clen>1{*probs_break.get_unchecked(b1.min(15))}else{0};
                        let total=w0+w1;
                        let r=(rand_val as u32)%total.max(1);
                        if r<w0{ll[0]}else if clen>1 && r-w0<w1{ll[1]}else{ll[0]}
                    };
                    chosen_code
                };
                let v_idx=chosen_code>>1;
                let was_true=chosen_code&1!=0;
                let (is,ie,ds,de)=ranges.of(chosen_code);

                flip_cached(&mut cache,all_data,is,ie,ds,de,v_idx,&mut unsat_list,&mut unsat_pos,scratch);
                *vars.get_unchecked_mut(v_idx) = !was_true;
                rounds += 1;

                let cur = unsat_list.len();
                if cur < best_unsat {
                    best_unsat = cur;
                    stagnation_count = 0;
                } else {
                    stagnation_count += 1;
                }
                if best_unsat < REINIT_MIN_UNSAT { break; }
            }
            }
            if best_unsat < REINIT_MIN_UNSAT {
            loop {
            if super::super::super::budget_stop() { break; }
                if rounds >= max_flips || unsat_list.is_empty() { break; }
                if (rounds == next_check_interval || check_interval == 0) && rounds % check_interval == 0 && rounds > 0 {
                    next_check_interval = next_check_interval.wrapping_add(check_interval);
                    let progress = last_check_residual as i64 - unsat_list.len() as i64;

                    if progress <= 0 {
                        stagnation += 1;

                        if stagnation >= stagnation_limit_t4 {
                            let kicks = if stagnation >= 8 { 6 } else { 3 };
                            for _ in 0..kicks {
                                if unsat_list.is_empty() { break; }

                                let rid = exact_div::rem(rng.gen::<usize>(),unsat_list.len());
                                let pcid = *unsat_list.get_unchecked(rid) as usize;
                                let len = order.len(pcid);
                                if len == 0 { continue; }
                                let lit = order.lit(pcid,exact_div::clause_rem(rng.gen::<usize>(),len));
                                let v = (lit.abs()-1) as usize;
                                let was_true = lit < 0;
                                let (is,ie,ds,de) = ranges.of((v<<1)|(was_true as usize));

                                flip_cached(&mut cache,all_data,is,ie,ds,de,v,&mut unsat_list,&mut unsat_pos,scratch);
                                // Cache states retain the complete live assignment.
                            }
                            stagnation = 0;
                        }
                    } else {
                        stagnation = 0;
                    }

                    last_check_residual = unsat_list.len();
                }

                if unsat_list.is_empty() { break; }

                // Restart decisions are permanently inactive here. Preserve
                // the exact kick rounds, RNG draws and absolute flip budget.
                let phase_end=if next_check_interval>rounds {
                    next_check_interval.min(max_flips)
                } else { rounds.saturating_add(1).min(max_flips) };
                // The enclosing loop polls remaining fuel at every segment.
                let phase_end = phase_end.min(rounds.saturating_add(128));
                while rounds<phase_end && !unsat_list.is_empty() {
                let rand_val = rng.gen::<usize>();

                let cid = *unsat_list.get_unchecked(exact_div::rem32_nonzero_small(rand_val as u32,unsat_list.len())) as usize;
                let clen = order.len(cid);
                let chosen_code=if clen==3 {
                    choose_fixed(&order,cid,&cache,rand_val)
                } else {
                if clen > 1 { order.swap(cid,0,exact_div::clause_rem(rand_val,clen)); }

                let ll=order.codes(cid);
                let vv=[ll[0]>>1,ll[1]>>1,ll[2]>>1];
                let b0=cache.breaks_of(vv[0]);
                let b1=if clen>1{cache.breaks_of(vv[1])}else{1};
                let b2=if clen>2{cache.breaks_of(vv[2])}else{1};
                let zero_mask=((b0==0)as usize)|(((b1==0)as usize)<<1)|(((b2==0)as usize)<<2);
                let chosen_code=if zero_mask!=0{ClauseOrder::choose_zero(ll,zero_mask,rand_val)}
                    else if clen==3{ll[explicit_roulette::integer_three(b0,b1,b2,rand_val as u32)]}
                    else{
                        let w0=*probs_break.get_unchecked(b0.min(15));
                        let w1=if clen>1{*probs_break.get_unchecked(b1.min(15))}else{0};
                        let total=w0+w1;
                        let r=(rand_val as u32)%total.max(1);
                        if r<w0{ll[0]}else if clen>1 && r-w0<w1{ll[1]}else{ll[0]}
                    };
                    chosen_code
                };
                let v_idx=chosen_code>>1;
                let was_true=chosen_code&1!=0;
                let (is,ie,ds,de)=ranges.of(chosen_code);

                flip_cached(&mut cache,all_data,is,ie,ds,de,v_idx,&mut unsat_list,&mut unsat_pos,scratch);

                rounds += 1;

                } // main flips before the next original check
            }
            }

        }

        if unsat_list.is_empty() {
            cache.restore_variables(cl,co,&mut vars);
            let _ = save_solution(&Solution { variables: vars });
        }

        Ok(())
    }

    #[inline(always)]
    unsafe fn choose_fixed<C:CacheOps>(order:&ClauseOrder,cid:usize,cache:&C,word:usize)->usize {
        let ll=order.codes(cid);
        let b0=cache.breaks_of(ll[0]>>1);
        let b1=cache.breaks_of(ll[1]>>1);
        let b2=cache.breaks_of(ll[2]>>1);
        let mask=((b0==0)as usize)|(((b1==0)as usize)<<1)|(((b2==0)as usize)<<2);
        if mask!=0 {ClauseOrder::choose_zero(ll,mask,word)}
        else {ll[explicit_roulette::integer_three(b0,b1,b2,word as u32)]}
    }

    #[inline(always)]
    unsafe fn flip_cached<C:CacheOps>(
        cache:&mut C, all_data:&[u32], is:usize,ie:usize,ds:usize,de:usize,
        variable:usize, unsat_list:&mut Vec<u32>,unsat_pos:&mut [u32],scratch:*mut u32,
    ) {
        let gains=cache.gain_collect(all_data.get_unchecked(is..ie),variable,scratch);
        for i in 0..gains {
            let c=*scratch.add(i) as usize;
            let pos=*unsat_pos.get_unchecked(c) as usize;
            let last_index=unsat_list.len()-1;
            let last_clause=*unsat_list.get_unchecked(last_index) as usize;
            *unsat_list.get_unchecked_mut(pos)=last_clause as u32;
            *unsat_pos.get_unchecked_mut(last_clause)=pos as u32;
            // Removed clauses have no readable position until the next insertion.
            unsat_list.set_len(last_index);
        }
        let losses=cache.lose_many(all_data.get_unchecked(ds..de),variable,scratch);
        let len=unsat_list.len();
        // At most one live entry per clause: len+losses <= nc <= capacity.
        for i in 0..losses {
            let c=*scratch.add(i);
            *unsat_pos.get_unchecked_mut(c as usize)=(len+i) as u32;
            unsat_list.as_mut_ptr().add(len+i).write(c);
        }
        unsat_list.set_len(len+losses);
        cache.set_break(variable,gains as u32);
    }
}

}

}
mod track1 {
use super::{donor_kernel, reference_a115};
// sat_tailwalk_v8 derivative/composite source; constituent origins and retained copyrights are listed in README.md.
use anyhow::Result;
use rand::{rngs::SmallRng, Rng};
use tig_challenges::satisfiability::*;
use super::Hyperparameters;

pub fn solve(
    hp: &Option<Hyperparameters>,
    rng: &mut SmallRng,
    nv: usize, nc: usize, density: f64,
    p_cnt: Vec<u32>, n_cnt: Vec<u32>,
    all_off: &[u32], p_bound: &[u32],
    all_data: &[u32],
    cl: &mut Vec<i32>, co: &[u32],
    save_solution: &dyn Fn(&Solution) -> Result<()>,
) -> Result<()> {
    let max_fuel = hp.as_ref().and_then(|h| h.max_fuel_high).unwrap_or(160_000_000_000.0);

    let avg_clause_size = cl.len() as f64 / nc as f64;
    let difficulty_factor = density * avg_clause_size.sqrt();
    let scale_factor = if nv > 25000 { 1.5 } else { 1.0 };
    let base_fuel = (2000.0 + 100.0 * difficulty_factor) * (nv as f64).sqrt() * scale_factor;
    let flip_fuel = (200.0 + difficulty_factor) / scale_factor;
    let remaining = (max_fuel - base_fuel).max(0.0);
    let max_flips = if flip_fuel > 0.0 { (remaining / flip_fuel) as usize } else { 0 };

    let nad = 1.0;
    let random_threshold = if nv >= 30000 { 0.01 } else { 0.003 };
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

    let mut num_good = vec![0u8; nc];
    let mut unsat_list: Vec<u32> = Vec::with_capacity(nc);
    let mut unsat_pos = vec![u32::MAX; nc];

    for c in 0..nc {
        let s = co[c] as usize;
        let e = co[c + 1] as usize;
        let mut g = 0u8;
        for j in s..e {
            let l = cl[j];
            let v = (l.abs() - 1) as usize;
            if (l > 0 && vars[v]) || (l < 0 && !vars[v]) { g += 1; }
        }
        num_good[c] = g;
        if g == 0 {
            unsat_pos[c] = unsat_list.len() as u32;
            unsat_list.push(c as u32);
        }
    }

    if unsat_list.is_empty() {
        let _ = save_solution(&Solution { variables: vars });
        return Ok(());
    }

    let large_problem_scale = ((nv as f64 - 25000.0) / 35000.0).max(0.0).min(1.0);
    let base_interval = 60.0 - 30.0 * large_problem_scale;
    let min_interval = if large_problem_scale > 0.0 { 15.0 } else { 25.0 };
    let density_factor_ci = if density > 4.0 { 1.2 } else { 1.0 };
    let check_interval = hp.as_ref().and_then(|h| h.check_interval)
        .unwrap_or((base_interval * density_factor_ci * (1.0 + (density / 3.0).ln().max(0.0))).max(min_interval) as usize);

    let mut last_check_residual = unsat_list.len();
    let mut rounds = 0usize;
    let mut stagnation = 0usize;
    let stagnation_limit_t4 = hp.as_ref().and_then(|h| h.stagnation_limit).unwrap_or(3);

    let probs_break: [u32; 16] = [2535, 551, 233, 127, 80, 55, 41, 30, 24, 19, 16, 13, 11, 9, 8, 7];

    let mut current_reinit_stagnation: usize = ((nv * nc / 1000) as usize).clamp(1000, 500000);
    const REINIT_MIN_UNSAT: usize = 10;
    const MAX_REINITS: usize = 50;

    let mut best_unsat = unsat_list.len();
    let mut best_vars = vars.clone();
    let mut stagnation_count: usize = 0;
    let mut reinit_count: usize = 0;

    unsafe {
        loop {
            if super::budget_stop() { break; }
            if rounds >= max_flips { break; }
            if unsat_list.is_empty() { break; }

            if reinit_count >= MAX_REINITS && stagnation_count >= current_reinit_stagnation && best_unsat >= REINIT_MIN_UNSAT {
                break;
            }

            if stagnation_count >= current_reinit_stagnation && best_unsat >= REINIT_MIN_UNSAT && reinit_count < MAX_REINITS {
                reinit_count += 1;
                let reinit_factor = if density > 4.0 { 1.5 } else { 1.3 };
                current_reinit_stagnation = ((current_reinit_stagnation as f64 * reinit_factor) as usize).clamp(1000, 500000);

                let mut chosen_vars = vars.clone();
                let mut chosen_unsat = usize::MAX;
                for _ in 0..5 {
                for v in 0..nv { vars[v] = false; }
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

                    let unsat = (0..nc).filter(|&c| {
                        !(co[c] as usize..co[c + 1] as usize).any(|j| {
                            let lit = cl[j];
                            vars[(lit.abs() - 1) as usize] == (lit > 0)
                        })
                    }).count();
                    if unsat < chosen_unsat {
                        chosen_unsat = unsat;
                        chosen_vars.copy_from_slice(&vars);
                    }
                }
                vars.copy_from_slice(&chosen_vars);

                unsat_list.clear();
                unsat_pos.fill(u32::MAX);
                for c in 0..nc {
                    let s = co[c] as usize;
                    let e = co[c + 1] as usize;
                    let mut g = 0u8;
                    for j in s..e {
                        let l = cl[j];
                        let v = (l.abs() - 1) as usize;
                        if (l > 0 && vars[v]) || (l < 0 && !vars[v]) { g += 1; }
                    }
                    num_good[c] = g;
                    if g == 0 {
                        unsat_pos[c] = unsat_list.len() as u32;
                        unsat_list.push(c as u32);
                    }
                }

                best_unsat = unsat_list.len();
                best_vars.copy_from_slice(&vars);
                stagnation_count = 0;
            }

            if rounds % check_interval == 0 && rounds > 0 {
                let progress = last_check_residual as i64 - unsat_list.len() as i64;

                if progress <= 0 {
                    stagnation += 1;

                    if stagnation >= stagnation_limit_t4 {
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

                            let was_true = *vars.get_unchecked(v);
                            let (is, ie) = if was_true {
                                (*p_bound.get_unchecked(v) as usize, *all_off.get_unchecked(v + 1) as usize)
                            } else {
                                (*all_off.get_unchecked(v) as usize, *p_bound.get_unchecked(v) as usize)
                            };
                            let (ds, de) = if was_true {
                                (*all_off.get_unchecked(v) as usize, *p_bound.get_unchecked(v) as usize)
                            } else {
                                (*p_bound.get_unchecked(v) as usize, *all_off.get_unchecked(v + 1) as usize)
                            };

                            for k in is..ie {
                                let c = *all_data.get_unchecked(k) as usize;
                                let ng = *num_good.get_unchecked(c);
                                if ng == 0 {
                                    let pos = *unsat_pos.get_unchecked(c) as usize;
                                    let last_idx = unsat_list.len() - 1;
                                    let last_c = *unsat_list.get_unchecked(last_idx) as usize;
                                    *unsat_list.get_unchecked_mut(pos) = last_c as u32;
                                    *unsat_pos.get_unchecked_mut(last_c) = pos as u32;
                                    *unsat_pos.get_unchecked_mut(c) = u32::MAX;
                                    unsat_list.pop();
                                }
                                *num_good.get_unchecked_mut(c) = ng + 1;
                            }

                            for k in ds..de {
                                let c = *all_data.get_unchecked(k) as usize;
                                let ng = *num_good.get_unchecked(c);
                                *num_good.get_unchecked_mut(c) = ng - 1;
                                if ng == 1 {
                                    *unsat_pos.get_unchecked_mut(c) = unsat_list.len() as u32;
                                    unsat_list.push(c as u32);
                                }
                            }
                            *vars.get_unchecked_mut(v) = !was_true;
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
                *unsat_list.get_unchecked(i1) as usize
            };

            let cs = *co.get_unchecked(cid) as usize;
            let ce = *co.get_unchecked(cid + 1) as usize;
            let clen = ce - cs;

            if clen > 1 {
                let ri = rand_val % clen;
                cl.swap(cs, cs + ri);
            }

            let mut zero_buf: [usize; 3] = [0; 3];
            let mut zero_cnt: usize = 0;
            let mut pw_weights: [u32; 3] = [0; 3];
            let mut pw_vars: [usize; 3] = [0; 3];
            let mut pw_cnt: usize = 0;
            let mut total_pw: u32 = 0;

            for j in cs..ce {
                let l = *cl.get_unchecked(j);
                let abs_l = (l.abs() - 1) as usize;
                let (os, oe) = if l < 0 {
                    (*all_off.get_unchecked(abs_l) as usize, *p_bound.get_unchecked(abs_l) as usize)
                } else {
                    (*p_bound.get_unchecked(abs_l) as usize, *all_off.get_unchecked(abs_l + 1) as usize)
                };

                let mut sad = 0usize;
                for k in os..oe {
                    let c = *all_data.get_unchecked(k) as usize;
                    if *num_good.get_unchecked(c) == 1 {
                        sad += 1;
                    }
                }

                if sad == 0 {
                    *zero_buf.get_unchecked_mut(zero_cnt) = abs_l;
                    zero_cnt += 1;
                }

                let pw = *probs_break.get_unchecked(sad.min(15));
                *pw_weights.get_unchecked_mut(pw_cnt) = pw;
                *pw_vars.get_unchecked_mut(pw_cnt) = abs_l;
                total_pw += pw;
                pw_cnt += 1;
            }

            let v_idx = if zero_cnt > 0 {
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
            };

            let was_true = *vars.get_unchecked(v_idx);
            let (is, ie) = if was_true {
                (*p_bound.get_unchecked(v_idx) as usize, *all_off.get_unchecked(v_idx + 1) as usize)
            } else {
                (*all_off.get_unchecked(v_idx) as usize, *p_bound.get_unchecked(v_idx) as usize)
            };
            let (ds, de) = if was_true {
                (*all_off.get_unchecked(v_idx) as usize, *p_bound.get_unchecked(v_idx) as usize)
            } else {
                (*p_bound.get_unchecked(v_idx) as usize, *all_off.get_unchecked(v_idx + 1) as usize)
            };

            for k in is..ie {
                let c = *all_data.get_unchecked(k) as usize;
                let ng = *num_good.get_unchecked(c);
                if ng == 0 {
                    let pos = *unsat_pos.get_unchecked(c) as usize;
                    let last_idx = unsat_list.len() - 1;
                    let last_c = *unsat_list.get_unchecked(last_idx) as usize;
                    *unsat_list.get_unchecked_mut(pos) = last_c as u32;
                    *unsat_pos.get_unchecked_mut(last_c) = pos as u32;
                    *unsat_pos.get_unchecked_mut(c) = u32::MAX;
                    unsat_list.pop();
                }
                *num_good.get_unchecked_mut(c) = ng + 1;
            }

            for k in ds..de {
                let c = *all_data.get_unchecked(k) as usize;
                let ng = *num_good.get_unchecked(c);
                *num_good.get_unchecked_mut(c) = ng - 1;
                if ng == 1 {
                    *unsat_pos.get_unchecked_mut(c) = unsat_list.len() as u32;
                    unsat_list.push(c as u32);
                }
            }

            *vars.get_unchecked_mut(v_idx) = !was_true;
            rounds += 1;

            let cur = unsat_list.len();
            if cur < best_unsat {
                best_unsat = cur;
                best_vars.copy_from_slice(&vars);
                stagnation_count = 0;
            } else {
                stagnation_count += 1;
            }
        }
    }

    let final_vars = if unsat_list.is_empty() { vars } else { best_vars };
    let _ = save_solution(&Solution { variables: final_vars });

    Ok(())
}

mod as_init {
// AS2021 first-primary initializer. HIGH selects raw density >= 4.267.
// Occurrence counts are normalized; exact strict rational comparisons; middle is random.
#[inline(always)]
pub fn forced_value<const HIGH: bool>(positive: u32, negative: u32) -> Option<bool> {
    let p = u64::from(positive);
    let n = u64::from(negative);
    if n == 0 || if HIGH { 5 * p > 9 * n } else { p > 2 * n } {
        Some(true)
    } else if if HIGH { 25 * p < 14 * n } else { 2 * p < n } {
        Some(false)
    } else {
        None
    }
}

#[inline(never)]
pub fn initialize<const HIGH: bool>(
    variables: &mut [bool],
    positive: &[u32],
    negative: &[u32],
    mut random_bit: impl FnMut() -> bool,
) {
    assert_eq!(variables.len(), positive.len());
    assert_eq!(variables.len(), negative.len());
    for ((value, &p), &n) in variables.iter_mut().zip(positive).zip(negative) {
        *value = forced_value::<HIGH>(p, n).unwrap_or_else(&mut random_bit);
    }
}

















































































}

pub(super) mod cached {
// Track1 cached fallback adapted from a125 with a115 preprocessing; v7 changes are described in README.md.
// Track1 default fallback derived from c001_a125 hybrid_engine_b::track_t4.
// Upstream commit b3c056ad909a65243314cbae24347cc4d0e9bdd6.
// Keep the a115 preprocessor and 15-reinitialization wrapper default exactly.
// This module is entered only for default fallback parameters; arbitrary user
// parameters continue to use reference_a115 with its original serde semantics.
use anyhow::Result;
use tig_challenges::satisfiability::*;
use super::reference_a115::{Prepared,preprocess};

struct Hparams {
    check_interval: Option<usize>,
    stagnation_limit: Option<usize>,
    max_fuel_high: Option<f64>,
    max_reinits: Option<usize>,
    progress_gate: bool,
    quarter_limit: usize,
    screen_eighth: bool,
}
pub(in super::super) fn solve(challenge:&Challenge,save_solution:&dyn Fn(&Solution)->Result<()>)->Result<()> {
    solve_with_fuel(challenge, save_solution, None, false).map(|_| ())
}
pub(in super::super) fn solve_with_fuel(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    max_fuel_high: Option<f64>,
    progress_gate: bool,
) -> Result<bool> {
    debug_assert_eq!((challenge.num_variables,challenge.clauses.len()),(5000,21335));
    let hp = Hparams {
        check_interval: None,
        stagnation_limit: None,
        max_fuel_high,
        max_reinits: Some(15),
        progress_gate,
        quarter_limit: usize::MAX,
        screen_eighth: false,
    };
    track_t4::solve(challenge,save_solution,&hp)
}
// Independent cold tail from the earlier Track 1 R5 restart experiment.
pub(in super::super) fn solve_independent_tail(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    quarter_limit: usize,
    screen_eighth: bool,
) -> Result<()> {
    use rand::{rngs::SmallRng, SeedableRng};

    const SEED_DOMAIN: u64 = u64::from_le_bytes(*b"R5-tail!");
    let original_seed = u64::from_le_bytes(challenge.seed[..8].try_into().unwrap());
    let mut prepared = preprocess(challenge, &|_| Ok(()));
    prepared.rng = SmallRng::seed_from_u64(original_seed ^ SEED_DOMAIN);
    let hp = Hparams {
        check_interval: None,
        stagnation_limit: None,
        max_fuel_high: Some(120_000_000_000.0),
        max_reinits: Some(15),
        progress_gate: false,
        quarter_limit,
        screen_eighth,
    };
    track_t4::solve_prepared::<true>(prepared, save_solution, &hp).map(|_| ())
}

pub(in super::super) mod explicit_roulette {
// Positive integer scores use the exact baseline weights. Pack a 32-bit
// reciprocal plus three cumulative-weight fields in one u64. The numerator
// remains the original low 32 bits; no RNG draw or distribution is changed.
const W:[u32;16]=[2535,551,233,127,80,55,41,30,24,19,16,13,11,9,8,7];
const fn make_integer()->[u64;4096]{
 let mut tab=[0u64;4096];let mut a=0;
 while a<16{let mut b=0;while b<16{let mut c=0;while c<16{
  let zero=a==0||b==0||c==0;
  let w0=if zero{(a==0)as u32}else{W[a]};
  let w01=w0+if zero{(b==0)as u32}else{W[b]};
  let total=w01+if zero{(c==0)as u32}else{W[c]};
  let m=u32::MAX/total;
  tab[(a<<8)|(b<<4)|c]=(m as u64)|((w0 as u64)<<32)|((w01 as u64)<<42)|((total as u64)<<53);
  c+=1;}b+=1;}a+=1;}tab
}
static INTEGER:[u64;4096]=make_integer();
#[inline(always)]pub(crate) fn integer_three(a:usize,b:usize,c:usize,r:u32)->usize{
 debug_assert!(a>0&&b>0&&c>0);
 let entry=unsafe{*INTEGER.get_unchecked((a.min(15)<<8)|(b.min(15)<<4)|c.min(15))};
 let m=entry as u32;let total=(entry>>53)as u32;
 let q=(((r as u64)*(m as u64))>>32)as u32;
 let raw=r-q*total;let rem=if raw>=total{raw-total}else{raw};
 let w0=((entry>>32)&1023)as u32;let w01=((entry>>42)&2047)as u32;
 (rem>=w0)as usize+(rem>=w01)as usize
}
#[inline(always)]pub(crate) fn any_three(a:usize,b:usize,c:usize,word:usize,rank:usize)->usize{
 let entry=unsafe{*INTEGER.get_unchecked((a.min(15)<<8)|(b.min(15)<<4)|c.min(15))};
 let m=entry as u32;let total=(entry>>53)as u32;
 // Only three zero breaks have total 3; rank preserves the full-word remainder.
 let r=if total==3{rank as u32}else{word as u32};
 let q=(((r as u64)*(m as u64))>>32)as u32;
 let raw=r-q*total;let rem=if raw>=total{raw-total}else{raw};
 let w0=((entry>>32)&1023)as u32;let w01=((entry>>42)&2047)as u32;
 (rem>=w0)as usize+(rem>=w01)as usize
}
}
pub(in super::super) mod signed_order {
pub(super) fn into_tail(order:SignedOrder)->Vec<(u64,usize)>{
    order.words.into_iter().map(|word|(word,0usize)).collect()
}
// A chosen clause is unsatisfied. Thus every selected literal is false and
// its sign gives the current assignment exactly: a negative literal implies
// variable=true; a positive one implies variable=false. No truth-array read or
// mutable range orientation is necessary to choose gain/loss occurrence lists.
pub(crate) struct SignedOrder{words:Vec<u64>}
pub(crate) struct LiteralRanges{ranges:Vec<u64>}
impl LiteralRanges{
 pub(crate) fn new(off:&[u32],mid:&[u32])->Self{
  let mut ranges=Vec::with_capacity(2*mid.len());
  for v in 0..mid.len(){
   ranges.push((off[v]as u64)|(((mid[v]-off[v])as u64)<<32));
   ranges.push((mid[v]as u64)|(((off[v+1]-mid[v])as u64)<<32));
  }
  Self{ranges}
 }
 #[inline(always)]pub(crate) unsafe fn of(&self,code:usize)->(usize,usize,usize,usize){
  let gain=*self.ranges.get_unchecked(code);let loss=*self.ranges.get_unchecked(code^1);
  let a=gain as u32 as usize;let b=loss as u32 as usize;
  (a,a+(gain>>32)as usize,b,b+(loss>>32)as usize)
 }
}
impl SignedOrder{
 pub(crate) fn new(cl:&[i32],co:&[u32])->Self{
  let mut words=Vec::with_capacity(co.len()-1);
  for c in 0..co.len()-1{
   let lits=&cl[co[c]as usize..co[c+1]as usize];assert!(!lits.is_empty()&&lits.len()<=3);
   let mut word=(lits.len()as u64)<<54;
   for(j,&l)in lits.iter().enumerate(){let v=(l.abs()-1)as u64;assert!(v<(1<<17));word|=((v<<1)|((l<0)as u64))<<(18*j);}
   words.push(word);
  }
  Self{words}
 }
 #[inline(always)]pub(crate) unsafe fn len(&self,c:usize)->usize{(*self.words.get_unchecked(c)>>54)as usize}
 #[inline(always)]pub(crate) unsafe fn len_bounded(&self,c:usize)->usize{((*self.words.get_unchecked(c)>>54)&3)as usize}
 #[inline(always)]pub(crate) unsafe fn codes(&self,c:usize)->[usize;3]{
  let w=*self.words.get_unchecked(c);[(w&262143)as usize,((w>>18)&262143)as usize,((w>>36)&262143)as usize]
 }
 #[inline(always)]pub(crate) unsafe fn lit(&self,c:usize,j:usize)->i32{
  let code=((*self.words.get_unchecked(c)>>(18*j))&262143)as i32;
  let v=(code>>1)+1;if code&1!=0{-v}else{v}
 }
 #[inline(always)]pub(crate) unsafe fn swap(&mut self,c:usize,a:usize,b:usize){
  let w=self.words.get_unchecked_mut(c);let d=((*w>>(18*a))^(*w>>(18*b)))&262143;
  *w^=(d<<(18*a))|(d<<(18*b));
 }
 #[inline(always)]pub(crate) unsafe fn choose_zero(v:[usize;3],mask:usize,r:usize)->usize{
  super::super::donor_kernel::clause_order::ClauseOrder::choose_zero(v,mask,r)
 }
}














}
// Exact three-literal specialization shared by the two Track1 engines.
// The short-clause path retains the original implementation and RNG word.
pub(crate) mod shaped_choice {
    use super::signed_order::SignedOrder;
    use super::super::donor_kernel::{exact_div,subset_cache::CacheOps};
    #[inline(always)]
    pub(crate) unsafe fn choose_three<C:CacheOps>(order:&mut SignedOrder,cid:usize,cache:&C,word:usize)->usize {
        let rank=exact_div::clause_rem(word,3);
        order.swap(cid,0,rank);
        let ll=order.codes(cid);
        let b0=cache.breaks_of(ll[0]>>1);
        let b1=cache.breaks_of(ll[1]>>1);
        let b2=cache.breaks_of(ll[2]>>1);
        ll[super::explicit_roulette::any_three(b0,b1,b2,word,rank)]
    }
}
mod track_t4 {
use super::explicit_roulette;
use super::signed_order::{SignedOrder as ClauseOrder,LiteralRanges};

use super::super::donor_kernel::exact_div;

use super::super::donor_kernel::subset_cache::{SmallBreakCache,Byte13BreakCache,CacheOps};

use anyhow::Result;
use rand::Rng;
use tig_challenges::satisfiability::*;

use super::Hparams;

pub fn solve(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    hp: &Hparams,
) -> Result<bool> {
    solve_prepared::<false>(super::preprocess(challenge, save_solution), save_solution, hp)
}

pub(super) fn solve_prepared<const INDEPENDENT_TAIL: bool>(
    prepared: super::Prepared,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    hp: &Hparams,
) -> Result<bool> {
    let narrow=prepared.nv<=8192 && prepared.p_cnt.iter().zip(&prepared.n_cnt).all(|(&p,&n)|p+n<=255);
    if narrow {solve_impl::<Byte13BreakCache, INDEPENDENT_TAIL>(prepared,save_solution,hp)}
    else {solve_impl::<SmallBreakCache, INDEPENDENT_TAIL>(prepared,save_solution,hp)}
}
struct IndependentTailGate {
    eighth: usize,
    checkpoints: [usize; 3],
    next: usize,
    best_unsat: usize,
    previous_best: usize,
    quarter_limit: usize,
}

impl IndependentTailGate {
    fn new(max_flips: usize, initial_unsat: usize, quarter_limit: usize, screen_eighth: bool) -> Self {
        Self {
            eighth: if screen_eighth { max_flips / 8 } else { usize::MAX },
            checkpoints: [max_flips / 4, max_flips / 2, max_flips - max_flips.div_ceil(4)],
            next: 0,
            best_unsat: initial_unsat,
            previous_best: initial_unsat,
            quarter_limit,
        }
    }

    #[inline(always)]
    fn next_checkpoint(&self) -> usize {
        self.checkpoints.get(self.next).copied().unwrap_or(usize::MAX).min(self.eighth)
    }

    #[inline(always)]
    fn observe(&mut self, unsat: usize) {
        self.best_unsat = self.best_unsat.min(unsat);
    }

    #[inline(always)]
    fn should_stop(&mut self, rounds: usize, best_unsat: usize, current_unsat: usize) -> bool {
        // Observe the independent prefix only once. Do not advance next or
        // previous_best: the old quarter, half and three-quarter checks must
        // compare exactly the same intervals on all surviving walks.
        if rounds >= self.eighth {
            self.eighth = usize::MAX;
            self.observe(best_unsat.min(current_unsat));
            if self.best_unsat >= 4 { return true; }
        }
        while self.next < self.checkpoints.len() && rounds >= self.next_checkpoint() {
            self.observe(best_unsat.min(current_unsat));
            let min_unsat = [usize::MAX, 3, 2][self.next];
            let weak_quarter = self.next == 0 && self.best_unsat >= self.quarter_limit;
            let stalled = self.best_unsat == self.previous_best;
            self.previous_best = self.best_unsat;
            self.next += 1;
            if weak_quarter || (self.best_unsat >= min_unsat && stalled) {
                return true;
            }
        }
        false
    }
}

fn solve_impl<C:CacheOps, const INDEPENDENT_TAIL: bool>(prepared:super::Prepared,save_solution:&dyn Fn(&Solution)->Result<()>,hp:&Hparams)->Result<bool> {
    let super::Prepared {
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
    } = prepared;

    let max_fuel = hp.max_fuel_high.unwrap_or(160_000_000_000.0);

    let avg_clause_size = cl.len() as f64 / nc as f64;
    let difficulty_factor = density * avg_clause_size.sqrt();
    let scale_factor = if nv > 25000 { 1.5 } else { 1.0 };
    let base_fuel = (2000.0 + 100.0 * difficulty_factor) * (nv as f64).sqrt() * scale_factor;
    let flip_fuel = (200.0 + difficulty_factor) / scale_factor;
    let remaining = (max_fuel - base_fuel).max(0.0);
    let max_flips = if flip_fuel > 0.0 { (remaining / flip_fuel) as usize } else { 0 };

    let nad = 1.0;
    let random_threshold = if nv >= 30000 { 0.01 } else { 0.003 };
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

    let mut num_good = vec![0u8; nc];
    let mut unsat_list: Vec<u32> = Vec::with_capacity(nc + 1);
    let mut unsat_pos: Vec<u16> = vec![u16::MAX; nc];

    for c in 0..nc {
        let s = co[c] as usize;
        let e = co[c + 1] as usize;
        let mut g = 0u8;
        for j in s..e {
            let l = cl[j];
            let v = (l.abs() - 1) as usize;
            if (l > 0 && vars[v]) || (l < 0 && !vars[v]) { g += 1; }
        }
        num_good[c] = g;
        if g == 0 {
            unsat_pos[c] = unsat_list.len() as u16;
            unsat_list.push(c as u32);
        }
    }

    if unsat_list.is_empty() {
        let _ = save_solution(&Solution { variables: vars });
        return Ok(false);
    }


    let large_problem_scale = ((nv as f64 - 25000.0) / 35000.0).max(0.0).min(1.0);
    let base_interval = 60.0 - 30.0 * large_problem_scale;
    let min_interval = if large_problem_scale > 0.0 { 15.0 } else { 25.0 };
    let density_factor_ci = if density > 4.0 { 1.2 } else { 1.0 };
    let check_interval = hp.check_interval
        .unwrap_or((base_interval * density_factor_ci * (1.0 + (density / 3.0).ln().max(0.0))).max(min_interval) as usize);

    let mut last_check_residual = unsat_list.len();
    let mut rounds = 0usize;
    let mut stagnation = 0usize;
    let stagnation_limit_t4 = hp.stagnation_limit.unwrap_or(3);

    let probs_break: [u32; 16] = [2535, 551, 233, 127, 80, 55, 41, 30, 24, 19, 16, 13, 11, 9, 8, 7];

    const REINIT_STAGNATION: usize = 2_000_000;
    const REINIT_MIN_UNSAT: usize = 10;
    let max_reinits = hp.max_reinits.unwrap_or(5);

    let mut best_unsat = unsat_list.len();
    let mut tail_gate = IndependentTailGate::new(max_flips, best_unsat, hp.quarter_limit, hp.screen_eighth);
    let mut best_vars = vars.clone();
    let mut progress_checkpoint = if hp.progress_gate { max_flips / 4 } else { usize::MAX };
    let mut progress_gated = false;
    let mut pre_restart_best: Option<(usize, Vec<bool>)> = None;
    let mut stagnation_count: usize = 0;
    let mut reinit_count: usize = 0;

    const N_BON_RESTARTS: usize = 5;
    let mut bon_candidate = vec![false; nv];
    let mut bon_num_good = vec![0u8; nc];

    let mut order = ClauseOrder::new(&cl, &co);
    let ranges=LiteralRanges::new(&all_off,&p_bound);
    // The scratch capacity covers every occurrence of any variable. The
    // initialized prefix is exactly the clauses whose membership changes.
    let max_degree=all_off.windows(2).map(|w|(w[1]-w[0])as usize).max().unwrap_or(0);
    let mut changed=Vec::<u32>::with_capacity(max_degree);
    let changed_ptr=changed.as_mut_ptr();
    let mut cache = C::new(nv, &cl, &co, &vars);
    let mut pairs=super::super::super::pairs::Pairs::new();
    let mut next_check_interval = check_interval;
    unsafe {
        macro_rules! check_progress_gate {
            ($exit:lifetime) => {
                if rounds >= progress_checkpoint {
                    progress_checkpoint = usize::MAX;
                    if best_unsat >= 3 {
                        progress_gated = true;
                        break $exit;
                    }
                }
            }
        }
        'search: {
        // Best count is monotone after the last allowed reinitialization.
        // Inactive restart bookkeeping cannot become observable again.
        if best_unsat>=REINIT_MIN_UNSAT && reinit_count<max_reinits{
        loop {
            if super::super::super::budget_stop() { break; }
            if rounds >= max_flips { break; }
            if unsat_list.is_empty() { break; }
            check_progress_gate!('search);
            if INDEPENDENT_TAIL && tail_gate.should_stop(rounds, best_unsat, unsat_list.len()) {
                break 'search;
            }

            if stagnation_count >= REINIT_STAGNATION && best_unsat >= REINIT_MIN_UNSAT && reinit_count < max_reinits {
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

                num_good.fill(0);
                for c in 0..nc {
                    let s = co[c] as usize;
                    let e = co[c + 1] as usize;
                    let mut g = 0u8;
                    for j in s..e {
                        let l = cl[j];
                        let v = (l.abs() - 1) as usize;
                        if (l > 0 && vars[v]) || (l < 0 && !vars[v]) { g += 1; }
                    }
                    num_good[c] = g;
                }

                unsat_list.clear();
                unsat_pos.fill(u16::MAX);
                for c in 0..nc {
                    if num_good[c] == 0 {
                        unsat_pos[c] = unsat_list.len() as u16;
                        unsat_list.push(c as u32);
                    }
                }

                cache = C::new(nv, &cl, &co, &vars);
                if progress_checkpoint != usize::MAX
                    && pre_restart_best.as_ref().is_none_or(|(unsat, _)| best_unsat < *unsat)
                {
                    pre_restart_best = Some((best_unsat, best_vars.clone()));
                }
                if INDEPENDENT_TAIL {
                    tail_gate.observe(best_unsat);
                }
                best_unsat = unsat_list.len();
                best_vars.copy_from_slice(&vars);
                stagnation_count = 0;
            }

            if (rounds == next_check_interval || check_interval == 0) && rounds % check_interval == 0 && rounds > 0 {
                    next_check_interval = next_check_interval.wrapping_add(check_interval);
                let progress = last_check_residual as i64 - unsat_list.len() as i64;

                if progress <= 0 {
                    stagnation += 1;

                    if stagnation >= stagnation_limit_t4 {
                        let kicks = if stagnation >= 8 { 6 } else { 3 };
                        for _ in 0..kicks {
                            if unsat_list.is_empty() { break; }

                            let rid = exact_div::rem(rng.gen::<usize>(), unsat_list.len());
                            let pcid = *unsat_list.get_unchecked(rid) as usize;
                            let pcs = 0usize;
                            let pce = order.len(pcid);
                            if pcs == pce { continue; }
                            let lit = order.lit(pcid, pcs + exact_div::clause_rem(rng.gen::<usize>(), pce - pcs));
                            let v = (lit.abs() - 1) as usize;

                            let was_true=lit<0;
    let (is,ie,ds,de)=ranges.of((v<<1)|((lit<0)as usize));
    let gains=cache.gain_collect(all_data.get_unchecked(is..ie),v,changed_ptr);
    remove(&mut unsat_list,&mut unsat_pos,changed_ptr,gains);
    let losses=cache.lose_many(all_data.get_unchecked(ds..de),v,changed_ptr);
    append(&mut unsat_list,&mut unsat_pos,changed_ptr,losses);
    cache.set_break(v,gains as u32);
                            if INDEPENDENT_TAIL {
                                // A later kick can overwrite this residual at the same round.
                                tail_gate.observe(unsat_list.len());
                            }

    *vars.get_unchecked_mut(v) = !was_true;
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

            // Unit clause weights are immutable, so the original tournament
            // always selected c1. Preserve the same low-32-bit index and RNG draw.
            let cid = *unsat_list.get_unchecked(exact_div::rem32_nonzero_small(rand_val as u32, unsat_list.len())) as usize;

            let cs = 0usize;
            let ce = order.len(cid);
            let clen = ce - cs;

            let chosen_code=if clen==3 {
                super::shaped_choice::choose_three(&mut order,cid,&cache,rand_val)
            } else {
            if clen > 1 {
                let ri = exact_div::clause_rem(rand_val, clen);
                order.swap(cid, 0, ri);
            }


            let ll=order.codes(cid);
            let vv=[ll[0]>>1,ll[1]>>1,ll[2]>>1];
            let b0=cache.breaks_of(vv[0]);
            let b1=if clen>1{cache.breaks_of(vv[1])}else{1};
            let b2=if clen>2{cache.breaks_of(vv[2])}else{1};
            let zero_mask=((b0==0)as usize)|(((b1==0)as usize)<<1)|(((b2==0)as usize)<<2);
            let chosen_code=if zero_mask!=0{ClauseOrder::choose_zero(ll,zero_mask,rand_val)}else if clen==3{ll[explicit_roulette::integer_three(b0,b1,b2,rand_val as u32)]}else{
                let w0=*probs_break.get_unchecked(b0.min(15));
                let w1=if clen>1{*probs_break.get_unchecked(b1.min(15))}else{0};
                let w2=if clen>2{*probs_break.get_unchecked(b2.min(15))}else{0};
                let total=w0+w1+w2;
                let r=(rand_val as u32)%total.max(1);
                if r<w0{ll[0]}else if clen>1 && r-w0<w1{ll[1]}else if clen>2 && r-w0-w1<w2{ll[2]}else{ll[0]}
            };

                chosen_code
            };
            let mut pair_expected=None;
            let chosen_code=if rounds>0 && rounds&65535==0 && rounds.saturating_add(1)<max_flips && rounds.saturating_add(1)<next_check_interval && unsat_list.len()<=7 && super::super::super::fuel_remaining()>200_000_000 {
                cache.restore_variables(&cl,&co,&mut vars);
                let stats_before=(pairs.stats.local_min_events,pairs.stats.candidate_pairs,pairs.stats.literal_work);
                let proposal=pairs.select(&cl,&co,&all_off,&all_data,&vars,&unsat_list,best_unsat,|v|cache.breaks_of(v),||super::super::super::budget_stop());
                if let Some(m)=proposal {
                    let before=unsat_list.len();let v=m.first;
                    let code=(v<<1)|usize::from(vars[v]);
                    let (is,ie,ds,de)=ranges.of(code);
                    let gains=cache.gain_collect(all_data.get_unchecked(is..ie),v,changed_ptr);
                    remove(&mut unsat_list,&mut unsat_pos,changed_ptr,gains);
                    let losses=cache.lose_many(all_data.get_unchecked(ds..de),v,changed_ptr);
                    append(&mut unsat_list,&mut unsat_pos,changed_ptr,losses);
                    cache.set_break(v,gains as u32);vars[v]=!vars[v];
                    assert_eq!(unsat_list.len(),before);
                    // Check actual updated cache before committing the second flip.
                    assert!(cache.breaks_of(m.second)<m.second_make);
                    let _:usize=rng.gen();rounds+=1;
                    pair_expected=Some((before,m.expected_delta));
                    (m.second<<1)|usize::from(vars[m.second])
                }else{
                    if unsat_list.len()==1 && pairs.stats.local_min_events>stats_before.0
                        && finish_single_residual(
                            &cl,&co,&all_off,&all_data,&mut vars,&mut cache,&ranges,
                            &mut unsat_list,&mut unsat_pos,changed_ptr,&mut rng,&mut rounds,
                            max_flips.min(next_check_interval),&mut pairs,(stats_before.1,stats_before.2),
                        ) {break;}
                    chosen_code
                }
            }else{chosen_code};
            let v_idx=chosen_code>>1;
            let was_true=chosen_code&1!=0;
    let (is,ie,ds,de)=ranges.of(chosen_code);
    let gains=cache.gain_collect(all_data.get_unchecked(is..ie),v_idx,changed_ptr);
    remove(&mut unsat_list,&mut unsat_pos,changed_ptr,gains);
    let losses=cache.lose_many(all_data.get_unchecked(ds..de),v_idx,changed_ptr);
    append(&mut unsat_list,&mut unsat_pos,changed_ptr,losses);
    cache.set_break(v_idx,gains as u32);

    *vars.get_unchecked_mut(v_idx) = !was_true;
            rounds += 1;
            if let Some((before,expected))=pair_expected{pairs.applied(unsat_list.len()as i32-before as i32,expected);}

            let cur = unsat_list.len();
            if cur < best_unsat {
                best_unsat = cur;
                best_vars.copy_from_slice(&vars);
                stagnation_count = 0;
            } else {
                stagnation_count += 1;
            }
            if best_unsat<REINIT_MIN_UNSAT || reinit_count>=max_reinits{break;}
        }
        }
        // Preserve all prior swaps; zero marks clauses without an ordinary tail flip.
        struct TailOrder { records:Vec<(u64,usize)> }
        impl TailOrder {
            #[inline(always)]
            unsafe fn len(&self,c:usize)->usize{(self.records.get_unchecked(c).0>>54)as usize}
            #[inline(always)]
            unsafe fn codes(&self,c:usize)->[usize;3]{
                let w=self.records.get_unchecked(c).0;
                [(w&262143)as usize,((w>>18)&262143)as usize,((w>>36)&262143)as usize]
            }
            #[inline(always)]
            unsafe fn lit(&self,c:usize,j:usize)->i32{
                let code=((self.records.get_unchecked(c).0>>(18*j))&262143)as i32;
                let v=(code>>1)+1;if code&1!=0{-v}else{v}
            }
            #[inline(always)]
            unsafe fn swap(&mut self,c:usize,a:usize,b:usize){
                let w=&mut self.records.get_unchecked_mut(c).0;
                let d=((*w>>(18*a))^(*w>>(18*b)))&262143;
                *w^=(d<<(18*a))|(d<<(18*b));
            }
        }
        let mut order=TailOrder{records:super::signed_order::into_tail(order)};
        loop {
            if super::super::super::budget_stop() { break; }
            if rounds >= max_flips { break; }
            if unsat_list.is_empty() { break; }
            check_progress_gate!('search);
            if INDEPENDENT_TAIL && tail_gate.should_stop(rounds, best_unsat, unsat_list.len()) {
                break 'search;
            }



            if (rounds == next_check_interval || check_interval == 0) && rounds % check_interval == 0 && rounds > 0 {
                    next_check_interval = next_check_interval.wrapping_add(check_interval);
                let progress = last_check_residual as i64 - unsat_list.len() as i64;

                if progress <= 0 {
                    stagnation += 1;

                    if stagnation >= stagnation_limit_t4 {
                        let kicks = if stagnation >= 8 { 6 } else { 3 };
                        for _ in 0..kicks {
                            if unsat_list.is_empty() { break; }

                            let rid = exact_div::rem(rng.gen::<usize>(), unsat_list.len());
                            let pcid = *unsat_list.get_unchecked(rid) as usize;
                            let pcs = 0usize;
                            let pce = order.len(pcid);
                            if pcs == pce { continue; }
                            let lit = order.lit(pcid, pcs + exact_div::clause_rem(rng.gen::<usize>(), pce - pcs));
                            let v = (lit.abs() - 1) as usize;

                            let was_true=lit<0;
    let (is,ie,ds,de)=ranges.of((v<<1)|((lit<0)as usize));
    let gains=cache.gain_collect(all_data.get_unchecked(is..ie),v,changed_ptr);
    remove(&mut unsat_list,&mut unsat_pos,changed_ptr,gains);
    let losses=cache.lose_many(all_data.get_unchecked(ds..de),v,changed_ptr);
    append(&mut unsat_list,&mut unsat_pos,changed_ptr,losses);
    cache.set_break(v,gains as u32);
                            if INDEPENDENT_TAIL {
                                // A later kick can overwrite this residual at the same round.
                                tail_gate.observe(unsat_list.len());
                            }

                            // Keep the Boolean view live for pair lookahead.
                            *vars.get_unchecked_mut(v) = !was_true;
                        }
                        stagnation = 0;
                    }
                } else {
                    stagnation = 0;
                }

                last_check_residual = unsat_list.len();
            }

            if unsat_list.is_empty() { break; }

            // Ordinary segments compile out repair qualification checks.
            // Unmeasured: compare training solved and complete 256-case batch
            // time with the official runtime/verifier; report any slowdown.
            macro_rules! tail_flip {
                ($repair:literal) => {{
                    const REPAIR: bool = $repair;
                    // Keep finish_single_residual's early exit local to this move.
                    loop {
            let rand_val = rng.gen::<usize>();

            // Preserve the original candidate and RNG draw. Prefer an older
            // second candidate from the rotated word; ties keep the original.
            let cid = *unsat_list.get_unchecked(exact_div::rem32_nonzero_small(rand_val as u32, unsat_list.len())) as usize;
            let cid = if unsat_list.len() > 1 {
                let second_word = rand_val.rotate_left(usize::BITS / 2) as u32;
                let second = *unsat_list.get_unchecked(
                    exact_div::rem32_nonzero_small(second_word, unsat_list.len())
                ) as usize;
                if order.records.get_unchecked(second).1 < order.records.get_unchecked(cid).1 {
                    second
                } else {
                    cid
                }
            } else {
                cid
            };

            let cs = 0usize;
            let ce = order.len(cid);
            let clen = ce - cs;

            let chosen_code=if clen==3 {
                let rank=exact_div::clause_rem(rand_val,3);
                order.swap(cid,0,rank);
                let ll=order.codes(cid);
                let b0=cache.breaks_of(ll[0]>>1);
                let b1=cache.breaks_of(ll[1]>>1);
                let b2=cache.breaks_of(ll[2]>>1);
                ll[explicit_roulette::any_three(b0,b1,b2,rand_val,rank)]
            } else {
            if clen > 1 {
                let ri = exact_div::clause_rem(rand_val, clen);
                order.swap(cid, 0, ri);
            }


            let ll=order.codes(cid);
            let vv=[ll[0]>>1,ll[1]>>1,ll[2]>>1];
            let b0=cache.breaks_of(vv[0]);
            let b1=if clen>1{cache.breaks_of(vv[1])}else{1};
            let b2=if clen>2{cache.breaks_of(vv[2])}else{1};
            let zero_mask=((b0==0)as usize)|(((b1==0)as usize)<<1)|(((b2==0)as usize)<<2);
            let chosen_code=if zero_mask!=0{ClauseOrder::choose_zero(ll,zero_mask,rand_val)}else if clen==3{ll[explicit_roulette::integer_three(b0,b1,b2,rand_val as u32)]}else{
                let w0=*probs_break.get_unchecked(b0.min(15));
                let w1=if clen>1{*probs_break.get_unchecked(b1.min(15))}else{0};
                let w2=if clen>2{*probs_break.get_unchecked(b2.min(15))}else{0};
                let total=w0+w1+w2;
                let r=(rand_val as u32)%total.max(1);
                if r<w0{ll[0]}else if clen>1 && r-w0<w1{ll[1]}else if clen>2 && r-w0-w1<w2{ll[2]}else{ll[0]}
            };

                chosen_code
            };
            let mut pair_expected=None;
            let chosen_code=if REPAIR && rounds>0 && rounds&65535==0 && rounds.saturating_add(1)<max_flips && rounds.saturating_add(1)<next_check_interval && unsat_list.len()<=7 && super::super::super::fuel_remaining()>200_000_000 {
                let stats_before=(pairs.stats.local_min_events,pairs.stats.candidate_pairs,pairs.stats.literal_work);
                let proposal=pairs.select(&cl,&co,&all_off,&all_data,&vars,&unsat_list,best_unsat,|v|cache.breaks_of(v),||super::super::super::budget_stop());
                if let Some(m)=proposal {
                    let before=unsat_list.len();let v=m.first;
                    let code=(v<<1)|usize::from(vars[v]);
                    let (is,ie,ds,de)=ranges.of(code);
                    let gains=cache.gain_collect(all_data.get_unchecked(is..ie),v,changed_ptr);
                    remove(&mut unsat_list,&mut unsat_pos,changed_ptr,gains);
                    let losses=cache.lose_many(all_data.get_unchecked(ds..de),v,changed_ptr);
                    append(&mut unsat_list,&mut unsat_pos,changed_ptr,losses);
                    cache.set_break(v,gains as u32);vars[v]=!vars[v];
                    assert_eq!(unsat_list.len(),before);
                    // Check actual updated cache before committing the second flip.
                    assert!(cache.breaks_of(m.second)<m.second_make);
                    let _:usize=rng.gen();rounds+=1;
                    pair_expected=Some((before,m.expected_delta));
                    (m.second<<1)|usize::from(vars[m.second])
                }else{
                    if unsat_list.len()==1 && pairs.stats.local_min_events>stats_before.0
                        && finish_single_residual(
                            &cl,&co,&all_off,&all_data,&mut vars,&mut cache,&ranges,
                            &mut unsat_list,&mut unsat_pos,changed_ptr,&mut rng,&mut rounds,
                            max_flips.min(next_check_interval),&mut pairs,(stats_before.1,stats_before.2),
                        ) {break;}
                    if (2..=7).contains(&unsat_list.len()) && pairs.stats.local_min_events>stats_before.0
                        && repair_multi_residual(
                            &cl,&co,&all_off,&all_data,&mut vars,&mut cache,&ranges,
                            &mut unsat_list,&mut unsat_pos,changed_ptr,&mut rng,&mut rounds,
                            max_flips.min(next_check_interval),&mut pairs,(stats_before.1,stats_before.2),
                        ) {
                        let cur=unsat_list.len();
                        if cur<best_unsat {
                            best_unsat=cur;
                            // The repair updated every flip in the live assignment.
                            best_vars.copy_from_slice(&vars);
                        }
                        break;
                    }
                    chosen_code
                }
            }else{chosen_code};
            let v_idx=chosen_code>>1;
            let was_true=chosen_code&1!=0;
    let (is,ie,ds,de)=ranges.of(chosen_code);
    let gains=cache.gain_collect(all_data.get_unchecked(is..ie),v_idx,changed_ptr);
    remove(&mut unsat_list,&mut unsat_pos,changed_ptr,gains);
    lose_append(&mut cache,all_data.get_unchecked(ds..de),v_idx,&mut unsat_list,&mut unsat_pos);
    cache.set_break(v_idx,gains as u32);
    *vars.get_unchecked_mut(v_idx) = !was_true;


            rounds += 1;
            if let Some((before,expected))=pair_expected {
                pairs.applied(unsat_list.len()as i32-before as i32,expected);
            } else {
                // Successful finishing repairs exit before this ordinary commit.
                order.records.get_unchecked_mut(cid).1 = rounds;
            }

            let cur = unsat_list.len();
            if cur < best_unsat {
                best_unsat = cur;
                best_vars.copy_from_slice(&vars);

            } else {

            }
                    break;
                    }
                }};
            }

            // Same-round periodic kicks have already run above. The shared
            // body draws RNG, selects/swaps the clause, then considers repair.
            if rounds>0 && rounds&65535==0 {
                if !super::super::super::budget_stop() {
                    tail_flip!(true);
                }
                // Recompute boundaries after the move's one, two or three flips.
            } else {
                let next_repair=rounds.saturating_add(65_536usize-(rounds&65_535usize));
                let phase_end=if next_check_interval>rounds {
                    next_check_interval.min(max_flips).min(next_repair)
                }else{rounds.saturating_add(1).min(max_flips).min(next_repair)};
                let phase_end = phase_end.min(progress_checkpoint);
                let phase_end = if INDEPENDENT_TAIL {
                    phase_end.min(tail_gate.next_checkpoint())
                } else {
                    phase_end
                };
                // The enclosing loop polls remaining fuel at every segment.
                let phase_end = phase_end.min(rounds.saturating_add(128));
                while rounds<phase_end && !unsat_list.is_empty() {
                    tail_flip!(false);
                }
            }
        }
        }
    }

    if unsat_list.is_empty() {cache.restore_variables(&cl,&co,&mut vars);}
    let (final_unsat, mut final_vars) = if unsat_list.is_empty() {
        (0, vars)
    } else if progress_gated {
        pre_restart_best.filter(|(unsat, _)| *unsat < best_unsat).unwrap_or((best_unsat, best_vars))
    } else {
        (best_unsat, best_vars)
    };
    use super::super::super::super::{fuel, repair};
    if (1..=repair::MAX_RESIDUAL).contains(&final_unsat)
        && fuel::remaining() > 1_000_000_000
        && repair::solve(&mut final_vars, &cl, &co, &all_off, &p_bound, &all_data)
    {
        save_solution(&Solution { variables: final_vars })?;
        return Ok(false);
    }
    let _ = save_solution(&Solution { variables: final_vars });

    Ok(progress_gated)
}

// Fuse loss output and inverse positions, preserving occurrence order.
// Non-hits remain satisfied: their stale positions are unread until overwritten.
// Capacity nc + 1 covers every write; base + n <= nc <= 21335 fits u16.
// Unmeasured: compare training solved and full 256-case batch time with
// the official runtime/verifier, and report any slowdown.
#[inline(always)]
unsafe fn lose_append<C:CacheOps>(
    cache: &mut C, data: &[u32], v: usize,
    list: &mut Vec<u32>, pos: &mut [u16],
) {
    let base = list.len();
    let out = list.as_mut_ptr().add(base);
    let mut n = 0usize;
    macro_rules! one { ($($i:expr),+) => {{
        $(
            let c = *data.get_unchecked($i);
            let hit = cache.dec(c as usize, v) == 1;
            out.add(n).write(c);
            *pos.get_unchecked_mut(c as usize) = (base + n) as u16;
            n += hit as usize;
        )+
    }}; }
    match data.len() {
        0 => {},
        1 => { one!(0); },
        2 => { one!(0, 1); },
        3 => { one!(0, 1, 2); },
        4 => { one!(0, 1, 2, 3); },
        5 => { one!(0, 1, 2, 3, 4); },
        6 => { one!(0, 1, 2, 3, 4, 5); },
        7 => { one!(0, 1, 2, 3, 4, 5, 6); },
        8 => { one!(0, 1, 2, 3, 4, 5, 6, 7); },
        9 => { one!(0, 1, 2, 3, 4, 5, 6, 7, 8); },
        10 => { one!(0, 1, 2, 3, 4, 5, 6, 7, 8, 9); },
        11 => { one!(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10); },
        12 => { one!(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11); },
        13 => { one!(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12); },
        14 => { one!(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13); },
        15 => { one!(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14); },
        16 => { one!(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15); },
        _ => { for i in 0..data.len() { one!(i); } },
    }
    list.set_len(base + n);
}

// This module serves raw T1 (5000, 21335), so retained nc <= 21335.
// Live positions are below nc; the extra output slot is outside logical length.
#[inline(always)]
unsafe fn remove(list: &mut Vec<u32>, pos: &mut [u16], changed: *const u32, n: usize) {
    let mut len = list.len();
    let data = list.as_mut_ptr();
    macro_rules! one { ($i:expr) => {{
        let c = *changed.add($i) as usize;
        let at = *pos.get_unchecked(c) as usize;
        len -= 1;
        let last = *data.add(len);
        data.add(at).write(last);
        *pos.get_unchecked_mut(last as usize) = at as u16;
    }}; }
    match n {
        0 => {},
        1 => { one!(0); },
        2 => { one!(0); one!(1); },
        3 => { one!(0); one!(1); one!(2); },
        4 => { one!(0); one!(1); one!(2); one!(3); },
        _ => { for i in 0..n { one!(i); } },
    }
    // Preserve swap-pop order and unobserved stale positions after removal.
    list.set_len(len);
}

#[inline(always)]
unsafe fn append(list: &mut Vec<u32>, pos: &mut [u16], changed: *const u32, n: usize) {
    let len = list.len();
    let data = list.as_mut_ptr();
    macro_rules! one { ($i:expr) => {{
        let c = *changed.add($i);
        *pos.get_unchecked_mut(c as usize) = (len + $i) as u16;
        data.add(len + $i).write(c);
    }}; }
    match n {
        0 => {},
        1 => { one!(0); },
        2 => { one!(0); one!(1); },
        3 => { one!(0); one!(1); one!(2); },
        4 => { one!(0); one!(1); one!(2); one!(3); },
        _ => { for i in 0..n { one!(i); } },
    }
    // One live entry per clause keeps every stored position below nc.
    list.set_len(len + n);
}

// Experimental multi-residual extension; quality and complete batch time are unmeasured.
// Share the candidate/work allowance measured before the checkpoint's pairs.select.
#[cold]
#[inline(never)]
unsafe fn repair_multi_residual<C:CacheOps>(
    cl:&[i32],co:&[u32],off:&[u32],occ:&[u32],
    x:&mut [bool],cache:&mut C,ranges:&LiteralRanges,
    bad:&mut Vec<u32>,pos:&mut [u16],scratch:*mut u32,
    rng:&mut rand::rngs::SmallRng,rounds:&mut usize,end:usize,
    pairs:&mut super::super::super::pairs::Pairs,
    stats_before:(u64,u64),
)->bool {
    if !(2..=7).contains(&bad.len()) || end.saturating_sub(*rounds)<3 {return false;}
    let mut candidates_left=64u64.saturating_sub(
        pairs.stats.candidate_pairs.saturating_sub(stats_before.0));
    let mut work_left=100_000u64.saturating_sub(
        pairs.stats.literal_work.saturating_sub(stats_before.1));
    if candidates_left==0 || work_left==0
        || super::super::super::budget_stop() {
        pairs.stats.budget_exits+=1;
        return false;
    }
    let mut charge=|literals:usize,stats:&mut super::super::super::pairs::Stats| {
        if super::super::super::budget_stop()
            || work_left<literals as u64 {
            stats.budget_exits+=1;
            false
        }else{
            work_left-=literals as u64;
            stats.literal_work+=literals as u64;
            true
        }
    };
    let before=bad.len();
    let proposal=(|| {
        // Keep residual-list and literal order, and count coverage per clause.
        let mut residual_vars=[[usize::MAX;3];7];
        for (i,&c) in bad.iter().enumerate() {
            let c=c as usize;
            let clause=&cl[co[c] as usize..co[c+1] as usize];
            if clause.len()>3 || !charge(clause.len(),&mut pairs.stats) {return None;}
            for (j,&l) in clause.iter().enumerate() {
                residual_vars[i][j]=l.unsigned_abs() as usize-1;
            }
        }
        let residuals=&residual_vars[..before];
        for active in residuals {
            for &w in active {
                if w==usize::MAX || cache.breaks_of(w)!=2 {continue;}
                let covered=residuals.iter().filter(|clause|clause.contains(&w)).count();
                let occurrences=&occ[off[w] as usize..off[w+1] as usize];
                let mut critical=[usize::MAX;2];
                let mut found=0usize;
                for &c in occurrences {
                    let c=c as usize;
                    let clause=&cl[co[c] as usize..co[c+1] as usize];
                    if !charge(clause.len(),&mut pairs.stats) {return None;}
                    let mut true_count=0i64;
                    let mut sole=usize::MAX;
                    for &l in clause {
                        let v=l.unsigned_abs() as usize-1;
                        if x[v]==(l>0) {true_count+=1;sole=v;}
                    }
                    if true_count==1 && sole==w {
                        if found==critical.len() {return None;}
                        critical[found]=c;
                        found+=1;
                    }
                }
                if found!=2 {continue;}
                let mut supports=[[usize::MAX;3];2];
                let mut support_len=[0usize;2];
                for (side,&c) in critical.iter().enumerate() {
                    let clause=&cl[co[c] as usize..co[c+1] as usize];
                    if clause.len()>3 || !charge(clause.len(),&mut pairs.stats) {return None;}
                    for &l in clause {
                        let v=l.unsigned_abs() as usize-1;
                        if x[v]!=(l>0)
                            && !residuals.iter().any(|active|active.contains(&v))
                            && cache.breaks_of(v)==0 {
                            supports[side][support_len[side]]=v;
                            support_len[side]+=1;
                        }
                    }
                }
                for &v in &supports[0][..support_len[0]] {
                    'candidate: for &u in &supports[1][..support_len[1]] {
                        if v==u || v==w || u==w {continue;}
                        if candidates_left==0 {
                            pairs.stats.budget_exits+=1;
                            return None;
                        }
                        candidates_left-=1;
                        pairs.stats.candidate_pairs+=1;
                        // v has zero break and touches no residual. Adding u
                        // can only newly falsify a clause containing u.
                        for &c in &occ[off[u] as usize..off[u+1] as usize] {
                            let c=c as usize;
                            let clause=&cl[co[c] as usize..co[c+1] as usize];
                            if !charge(clause.len(),&mut pairs.stats) {return None;}
                            if !clause.iter().any(|&l| {
                                let t=l.unsigned_abs() as usize-1;
                                (x[t]==(l>0))^(t==v || t==u)
                            }) {continue 'candidate;}
                        }
                        // Only w's clauses change on the final flip. Prove
                        // all are satisfied, including every covered residual.
                        for &c in occurrences {
                            let c=c as usize;
                            let clause=&cl[co[c] as usize..co[c+1] as usize];
                            if !charge(clause.len(),&mut pairs.stats) {return None;}
                            if !clause.iter().any(|&l| {
                                let t=l.unsigned_abs() as usize-1;
                                (x[t]==(l>0))^(t==v || t==u || t==w)
                            }) {continue 'candidate;}
                        }
                        return Some(([v,u,w],covered));
                    }
                }
            }
        }
        None
    })();
    let (sequence,covered)=match proposal {
        Some(proposal)=>proposal,
        None=>return false,
    };
    if end.saturating_sub(*rounds)<3
        || super::super::super::budget_stop() {
        pairs.stats.budget_exits+=1;
        return false;
    }
    pairs.stats.opportunities+=1;
    for (step,v) in sequence.iter().copied().enumerate() {
        // Reuse the checkpoint word, then consume one word per extra flip.
        if step>0 {let _:usize=rng.gen();}
        let code=(v<<1)|usize::from(x[v]);
        let (is,ie,ds,de)=ranges.of(code);
        let gains=cache.gain_collect(occ.get_unchecked(is..ie),v,scratch);
        remove(bad,pos,scratch,gains);
        let losses=cache.lose_many(occ.get_unchecked(ds..de),v,scratch);
        append(bad,pos,scratch,losses);
        cache.set_break(v,gains as u32);
        x[v]=!x[v];
        *rounds+=1;
        assert_eq!(bad.len(),if step<2 {before}else{before-covered});
    }
    pairs.applied(bad.len() as i32-before as i32,-(covered as i32));
    true
}

// Experimental: training solved and full 256-case batch timing remain unmeasured.
#[cold]
#[inline(never)]
unsafe fn finish_single_residual<C:CacheOps>(
    cl:&[i32],co:&[u32],off:&[u32],occ:&[u32],
    x:&mut [bool],cache:&mut C,ranges:&LiteralRanges,
    bad:&mut Vec<u32>,pos:&mut [u16],scratch:*mut u32,
    rng:&mut rand::rngs::SmallRng,rounds:&mut usize,end:usize,
    pairs:&mut super::super::super::pairs::Pairs,
    stats_before:(u64,u64),
)->bool {
    if bad.len()!=1 || end.saturating_sub(*rounds)<3 {return false;}
    let mut candidates_left=64u64.saturating_sub(
        pairs.stats.candidate_pairs.saturating_sub(stats_before.0));
    let mut work_left=100_000u64.saturating_sub(
        pairs.stats.literal_work.saturating_sub(stats_before.1));
    if candidates_left==0 || work_left==0
        || super::super::super::budget_stop() {
        pairs.stats.budget_exits+=1;
        return false;
    }
    // Reserve each complete clause scan before reading its literals.
    let mut charge=|literals:usize,stats:&mut super::super::super::pairs::Stats| {
        if super::super::super::budget_stop()
            || work_left<literals as u64 {
            stats.budget_exits+=1;
            false
        }else{
            work_left-=literals as u64;
            stats.literal_work+=literals as u64;
            true
        }
    };
    let proposal=(|| {
        let cid=bad[0] as usize;
        let active=&cl[co[cid] as usize..co[cid+1] as usize];
        if active.len()>3 || !charge(active.len(),&mut pairs.stats) {return None;}
        let mut active_vars=[usize::MAX;3];
        for (i,&l) in active.iter().enumerate() {
            active_vars[i]=l.unsigned_abs() as usize-1;
        }
        for &w in &active_vars[..active.len()] {
            if cache.breaks_of(w)!=2 {continue;}
            let occurrences=&occ[off[w] as usize..off[w+1] as usize];
            let mut critical=[usize::MAX;2];
            let mut found=0usize;
            for &c in occurrences {
                let c=c as usize;
                let clause=&cl[co[c] as usize..co[c+1] as usize];
                if !charge(clause.len(),&mut pairs.stats) {return None;}
                let mut true_count=0i64;
                let mut sole=usize::MAX;
                for &l in clause {
                    let v=l.unsigned_abs() as usize-1;
                    if x[v]==(l>0) {true_count+=1;sole=v;}
                }
                if true_count==1 && sole==w {
                    if found==critical.len() {return None;}
                    critical[found]=c;
                    found+=1;
                }
            }
            if found!=2 {continue;}
            let mut supports=[[usize::MAX;3];2];
            let mut support_len=[0usize;2];
            for (side,&c) in critical.iter().enumerate() {
                let clause=&cl[co[c] as usize..co[c+1] as usize];
                if !charge(clause.len(),&mut pairs.stats) {return None;}
                for &l in clause {
                    let v=l.unsigned_abs() as usize-1;
                    if x[v]!=(l>0) && !active_vars[..active.len()].contains(&v)
                        && cache.breaks_of(v)==0 {
                        supports[side][support_len[side]]=v;
                        support_len[side]+=1;
                    }
                }
            }
            for &v in &supports[0][..support_len[0]] {
                'candidate: for &u in &supports[1][..support_len[1]] {
                    if v==u || v==w || u==w {continue;}
                    if candidates_left==0 {
                        pairs.stats.budget_exits+=1;
                        return None;
                    }
                    candidates_left-=1;
                    pairs.stats.candidate_pairs+=1;
                    // v alone preserves the sole residual. Only u's clauses
                    // can newly fail when adding u to that assignment.
                    for &c in &occ[off[u] as usize..off[u+1] as usize] {
                        let c=c as usize;
                        let clause=&cl[co[c] as usize..co[c+1] as usize];
                        if !charge(clause.len(),&mut pairs.stats) {return None;}
                        if !clause.iter().any(|&l| {
                            let t=l.unsigned_abs() as usize-1;
                            (x[t]==(l>0))^(t==v || t==u)
                        }) {continue 'candidate;}
                    }
                    // After both supports, only w's clauses can change.
                    // This scan also proves the original residual is solved.
                    for &c in occurrences {
                        let c=c as usize;
                        let clause=&cl[co[c] as usize..co[c+1] as usize];
                        if !charge(clause.len(),&mut pairs.stats) {return None;}
                        if !clause.iter().any(|&l| {
                            let t=l.unsigned_abs() as usize-1;
                            (x[t]==(l>0))^(t==v || t==u || t==w)
                        }) {continue 'candidate;}
                    }
                    return Some([v,u,w]);
                }
            }
        }
        None
    })();
    let sequence=match proposal {Some(sequence)=>sequence,None=>return false};
    if end.saturating_sub(*rounds)<3
        || super::super::super::budget_stop() {
        pairs.stats.budget_exits+=1;
        return false;
    }
    pairs.stats.opportunities+=1;
    for (step,v) in sequence.iter().copied().enumerate() {
        // The checkpoint's original word pays for the first flip.
        if step>0 {let _:usize=rng.gen();}
        let code=(v<<1)|usize::from(x[v]);
        let (is,ie,ds,de)=ranges.of(code);
        let gains=cache.gain_collect(occ.get_unchecked(is..ie),v,scratch);
        remove(bad,pos,scratch,gains);
        let losses=cache.lose_many(occ.get_unchecked(ds..de),v,scratch);
        append(bad,pos,scratch,losses);
        cache.set_break(v,gains as u32);
        x[v]=!x[v];
        *rounds+=1;
        assert_eq!(bad.len(),if step<2 {1usize}else{0usize});
    }
    pairs.applied(bad.len() as i32-1,-1);
    true
}

}

}

pub(super) mod as_tail {
// SAT-only complementary stage: partial final snapshots are intentionally omitted.
// Track1 cached fallback adapted from a125 with a115 preprocessing; v7 changes are described in README.md.
// Track1 default fallback derived from c001_a125 hybrid_engine_b::track_t4.
// Upstream commit b3c056ad909a65243314cbae24347cc4d0e9bdd6.
// Keep the a115 preprocessor and 15-reinitialization wrapper default exactly.
// This module is entered only for default fallback parameters; arbitrary user
// parameters continue to use reference_a115 with its original serde semantics.
use anyhow::Result;
use tig_challenges::satisfiability::*;
use super::reference_a115::{Prepared,preprocess};

struct Hparams {
    check_interval: Option<usize>,
    stagnation_limit: Option<usize>,
    max_fuel_high: Option<f64>,
    max_reinits: Option<usize>,
    limits: Limits,
}

// Express the whole-portfolio targets as remaining Fuel. Reaching a closer
// AS assignment can only extend this walk, never shrink its active budget.
struct Limits {
    ordinary: u64,
    close: u64,
    near: u64,
}

impl Limits {
    fn new(started: Option<u64>, iv_reduction: u64) -> Self {
        const RESERVE: u64 = 100_000_000;
        let Some(started) = started else {
            return Self { ordinary: RESERVE, close: RESERVE, near: RESERVE };
        };
        let left = super::super::fuel_remaining();
        let spent = started.saturating_sub(left);
        // Reduce all three whole-portfolio targets by the same amount so a
        // shorter IV does not automatically lengthen AS. Keep the original
        // initial 20B attempt within the 400B ceiling, even after hot rescue.
        let reduction = iv_reduction.min(380_000_000_000u64.saturating_sub(spent));
        let target = |fuel: u64| started.saturating_sub(fuel.saturating_sub(reduction));
        let near = target(400_000_000_000).max(RESERVE);
        let first = left.saturating_sub(20_000_000_000);
        let ordinary = target(360_000_000_000).min(first).max(near);
        let close = target(375_000_000_000).min(ordinary).max(near);
        Self { ordinary, close, near }
    }

    #[inline(always)]
    fn exhausted(&self, best: usize) -> bool {
        let left = super::super::fuel_remaining();
        if left > self.ordinary { return false; }
        left <= match best {
            0..=2 => self.near,
            3..=4 => self.close,
            _ => self.ordinary,
        }
    }
}

pub(in super::super) fn solve(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    max_fuel_high: f64,
    started: Option<u64>,
    iv_reduction: u64,
) -> Result<()> {
    debug_assert_eq!((challenge.num_variables,challenge.clauses.len()),(5000,21335));
    let limits = Limits::new(started, iv_reduction);
    if limits.exhausted(usize::MAX) { return Ok(()); }
    let hp = Hparams {
        check_interval: None, stagnation_limit: None, max_fuel_high: Some(max_fuel_high),
        max_reinits: Some(15), limits,
    };
    track_t4::solve(challenge,save_solution,&hp)
}
pub(in super::super) mod explicit_roulette {
// Positive integer scores use the exact baseline weights. Pack a 32-bit
// reciprocal plus three cumulative-weight fields in one u64. The numerator
// remains the original low 32 bits; no RNG draw or distribution is changed.
const W:[u32;16]=[2535,551,233,127,80,55,41,30,24,19,16,13,11,9,8,7];
const fn make_integer()->[u64;4096]{
 let mut tab=[0u64;4096];let mut a=0;
 while a<16{let mut b=0;while b<16{let mut c=0;while c<16{
  let zero=a==0||b==0||c==0;
  let w0=if zero{(a==0)as u32}else{W[a]};
  let w01=w0+if zero{(b==0)as u32}else{W[b]};
  let total=w01+if zero{(c==0)as u32}else{W[c]};
  let m=u32::MAX/total;
  tab[(a<<8)|(b<<4)|c]=(m as u64)|((w0 as u64)<<32)|((w01 as u64)<<42)|((total as u64)<<53);
  c+=1;}b+=1;}a+=1;}tab
}
static INTEGER:[u64;4096]=make_integer();
#[inline(always)]pub(crate) fn integer_three(a:usize,b:usize,c:usize,r:u32)->usize{
 debug_assert!(a>0&&b>0&&c>0);
 let entry=unsafe{*INTEGER.get_unchecked((a.min(15)<<8)|(b.min(15)<<4)|c.min(15))};
 let m=entry as u32;let total=(entry>>53)as u32;
 let q=(((r as u64)*(m as u64))>>32)as u32;
 let raw=r-q*total;let rem=if raw>=total{raw-total}else{raw};
 let w0=((entry>>32)&1023)as u32;let w01=((entry>>42)&2047)as u32;
 (rem>=w0)as usize+(rem>=w01)as usize
}
#[inline(always)]pub(crate) fn any_three(a:usize,b:usize,c:usize,word:usize,rank:usize)->usize{
 let entry=unsafe{*INTEGER.get_unchecked((a.min(15)<<8)|(b.min(15)<<4)|c.min(15))};
 let m=entry as u32;let total=(entry>>53)as u32;
 // Only three zero breaks have total 3; rank preserves the full-word remainder.
 let r=if total==3{rank as u32}else{word as u32};
 let q=(((r as u64)*(m as u64))>>32)as u32;
 let raw=r-q*total;let rem=if raw>=total{raw-total}else{raw};
 let w0=((entry>>32)&1023)as u32;let w01=((entry>>42)&2047)as u32;
 (rem>=w0)as usize+(rem>=w01)as usize
}
}
pub(in super::super) mod signed_order {
// A chosen clause is unsatisfied. Thus every selected literal is false and
// its sign gives the current assignment exactly: a negative literal implies
// variable=true; a positive one implies variable=false. No truth-array read or
// mutable range orientation is necessary to choose gain/loss occurrence lists.
pub(crate) struct SignedOrder{words:Vec<u64>}
pub(crate) struct LiteralRanges{ranges:Vec<u64>}
impl LiteralRanges{
 pub(crate) fn new(off:&[u32],mid:&[u32])->Self{
  let mut ranges=Vec::with_capacity(2*mid.len());
  for v in 0..mid.len(){
   ranges.push((off[v]as u64)|(((mid[v]-off[v])as u64)<<32));
   ranges.push((mid[v]as u64)|(((off[v+1]-mid[v])as u64)<<32));
  }
  Self{ranges}
 }
 #[inline(always)]pub(crate) unsafe fn of(&self,code:usize)->(usize,usize,usize,usize){
  let gain=*self.ranges.get_unchecked(code);let loss=*self.ranges.get_unchecked(code^1);
  let a=gain as u32 as usize;let b=loss as u32 as usize;
  (a,a+(gain>>32)as usize,b,b+(loss>>32)as usize)
 }
}
impl SignedOrder{
 pub(crate) fn new(cl:&[i32],co:&[u32])->Self{
  let mut words=Vec::with_capacity(co.len()-1);
  for c in 0..co.len()-1{
   let lits=&cl[co[c]as usize..co[c+1]as usize];assert!(!lits.is_empty()&&lits.len()<=3);
   let mut word=(lits.len()as u64)<<54;
   for(j,&l)in lits.iter().enumerate(){let v=(l.abs()-1)as u64;assert!(v<(1<<17));word|=((v<<1)|((l<0)as u64))<<(18*j);}
   words.push(word);
  }
  Self{words}
 }
 #[inline(always)]pub(crate) unsafe fn len(&self,c:usize)->usize{(*self.words.get_unchecked(c)>>54)as usize}
 #[inline(always)]pub(crate) unsafe fn len_bounded(&self,c:usize)->usize{((*self.words.get_unchecked(c)>>54)&3)as usize}
 #[inline(always)]pub(crate) unsafe fn codes(&self,c:usize)->[usize;3]{
  let w=*self.words.get_unchecked(c);[(w&262143)as usize,((w>>18)&262143)as usize,((w>>36)&262143)as usize]
 }
 #[inline(always)]pub(crate) unsafe fn lit(&self,c:usize,j:usize)->i32{
  let code=((*self.words.get_unchecked(c)>>(18*j))&262143)as i32;
  let v=(code>>1)+1;if code&1!=0{-v}else{v}
 }
 #[inline(always)]pub(crate) unsafe fn swap(&mut self,c:usize,a:usize,b:usize){
  let w=self.words.get_unchecked_mut(c);let d=((*w>>(18*a))^(*w>>(18*b)))&262143;
  *w^=(d<<(18*a))|(d<<(18*b));
 }
 #[inline(always)]pub(crate) unsafe fn choose_zero(v:[usize;3],mask:usize,r:usize)->usize{
  super::super::donor_kernel::clause_order::ClauseOrder::choose_zero(v,mask,r)
 }
}














}
// Exact three-literal specialization shared by the two Track1 engines.
// The short-clause path retains the original implementation and RNG word.
pub(crate) mod shaped_choice {
    use super::signed_order::SignedOrder;
    use super::super::donor_kernel::{exact_div,subset_cache::CacheOps};
    #[inline(always)]
    pub(crate) unsafe fn choose_three<C:CacheOps>(order:&mut SignedOrder,cid:usize,cache:&C,word:usize)->usize {
        let rank=exact_div::clause_rem(word,3);
        order.swap(cid,0,rank);
        let ll=order.codes(cid);
        let b0=cache.breaks_of(ll[0]>>1);
        let b1=cache.breaks_of(ll[1]>>1);
        let b2=cache.breaks_of(ll[2]>>1);
        ll[super::explicit_roulette::any_three(b0,b1,b2,word,rank)]
    }
}
mod track_t4 {
use super::explicit_roulette;
use super::signed_order::{SignedOrder as ClauseOrder,LiteralRanges};

use super::super::donor_kernel::exact_div;

use super::super::donor_kernel::subset_cache::{SmallBreakCache,Byte13BreakCache,CacheOps};

use anyhow::Result;
use rand::Rng;
use tig_challenges::satisfiability::*;

use super::Hparams;

pub fn solve(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    hp: &Hparams,
) -> Result<()> {
    let prepared=super::preprocess(challenge,save_solution);
    let narrow=prepared.nv<=8192 && prepared.p_cnt.iter().zip(&prepared.n_cnt).all(|(&p,&n)|p+n<=255);
    if narrow {solve_impl::<Byte13BreakCache>(prepared,save_solution,hp)}
    else {solve_impl::<SmallBreakCache>(prepared,save_solution,hp)}
}
fn solve_impl<C:CacheOps>(prepared:super::Prepared,save_solution:&dyn Fn(&Solution)->Result<()>,hp:&Hparams)->Result<()> {
    let super::Prepared {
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
    } = prepared;

    let max_fuel = hp.max_fuel_high.unwrap_or(160_000_000_000.0);

    let avg_clause_size = cl.len() as f64 / nc as f64;
    let difficulty_factor = density * avg_clause_size.sqrt();
    let scale_factor = if nv > 25000 { 1.5 } else { 1.0 };
    let base_fuel = (2000.0 + 100.0 * difficulty_factor) * (nv as f64).sqrt() * scale_factor;
    let flip_fuel = (200.0 + difficulty_factor) / scale_factor;
    let remaining = (max_fuel - base_fuel).max(0.0);
    let max_flips = if flip_fuel > 0.0 { (remaining / flip_fuel) as usize } else { 0 };

    let nad = 1.0;
    let random_threshold = if nv >= 30000 { 0.01 } else { 0.003 };
    let mut vars = vec![false; nv];
    // First primary initialization only; all later reinitialization rules remain unchanged.
    super::super::as_init::initialize::<true>(&mut vars, &p_cnt, &n_cnt, || rng.gen_bool(0.5));

    let mut num_good = vec![0u8; nc];
    let mut unsat_list: Vec<u32> = Vec::with_capacity(nc);
    let mut unsat_pos = vec![u32::MAX; nc];

    for c in 0..nc {
        let s = co[c] as usize;
        let e = co[c + 1] as usize;
        let mut g = 0u8;
        for j in s..e {
            let l = cl[j];
            let v = (l.abs() - 1) as usize;
            if (l > 0 && vars[v]) || (l < 0 && !vars[v]) { g += 1; }
        }
        num_good[c] = g;
        if g == 0 {
            unsat_pos[c] = unsat_list.len() as u32;
            unsat_list.push(c as u32);
        }
    }

    if unsat_list.is_empty() {
        save_solution(&Solution { variables: vars })?;
        return Ok(());
    }


    let large_problem_scale = ((nv as f64 - 25000.0) / 35000.0).max(0.0).min(1.0);
    let base_interval = 60.0 - 30.0 * large_problem_scale;
    let min_interval = if large_problem_scale > 0.0 { 15.0 } else { 25.0 };
    let density_factor_ci = if density > 4.0 { 1.2 } else { 1.0 };
    let check_interval = hp.check_interval
        .unwrap_or((base_interval * density_factor_ci * (1.0 + (density / 3.0).ln().max(0.0))).max(min_interval) as usize);

    let mut last_check_residual = unsat_list.len();
    let mut rounds = 0usize;
    let mut stagnation = 0usize;
    let stagnation_limit_t4 = hp.stagnation_limit.unwrap_or(3);

    let probs_break: [u32; 16] = [2535, 551, 233, 127, 80, 55, 41, 30, 24, 19, 16, 13, 11, 9, 8, 7];

    const REINIT_STAGNATION: usize = 2_000_000;
    const REINIT_MIN_UNSAT: usize = 10;
    let max_reinits = hp.max_reinits.unwrap_or(5);

    let mut best_unsat = unsat_list.len();
    // A separate low-water mark includes kicks and survives reinitialization.
    // Leave the old restart statistic and the random stream untouched.
    let mut as_best = best_unsat;
    let mut stagnation_count: usize = 0;
    let mut reinit_count: usize = 0;

    const N_BON_RESTARTS: usize = 5;
    let mut bon_candidate = vec![false; nv];
    let mut bon_num_good = vec![0u8; nc];

    let mut order = ClauseOrder::new(&cl, &co);
    let ranges=LiteralRanges::new(&all_off,&p_bound);
    // The scratch capacity covers every occurrence of any variable. The
    // initialized prefix is exactly the clauses whose membership changes.
    let max_degree=all_off.windows(2).map(|w|(w[1]-w[0])as usize).max().unwrap_or(0);
    let mut changed=Vec::<u32>::with_capacity(max_degree);
    let changed_ptr=changed.as_mut_ptr();
    let mut cache = C::new(nv, &cl, &co, &vars);
    let mut next_check_interval = check_interval;
    unsafe {
        // Best count is monotone after the last allowed reinitialization.
        // Inactive restart bookkeeping cannot become observable again.
        if best_unsat>=REINIT_MIN_UNSAT && reinit_count<max_reinits{
        loop {
            if unsat_list.is_empty() { break; }
            if rounds >= max_flips || hp.limits.exhausted(as_best) { break; }

            if stagnation_count >= REINIT_STAGNATION && best_unsat >= REINIT_MIN_UNSAT && reinit_count < max_reinits {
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

                num_good.fill(0);
                for c in 0..nc {
                    let s = co[c] as usize;
                    let e = co[c + 1] as usize;
                    let mut g = 0u8;
                    for j in s..e {
                        let l = cl[j];
                        let v = (l.abs() - 1) as usize;
                        if (l > 0 && vars[v]) || (l < 0 && !vars[v]) { g += 1; }
                    }
                    num_good[c] = g;
                }

                unsat_list.clear();
                unsat_pos.fill(u32::MAX);
                for c in 0..nc {
                    if num_good[c] == 0 {
                        unsat_pos[c] = unsat_list.len() as u32;
                        unsat_list.push(c as u32);
                    }
                }

                cache = C::new(nv, &cl, &co, &vars);
                best_unsat = unsat_list.len();
                as_best = as_best.min(best_unsat);
                stagnation_count = 0;
            }

            if (rounds == next_check_interval || check_interval == 0) && rounds % check_interval == 0 && rounds > 0 {
                    next_check_interval = next_check_interval.wrapping_add(check_interval);
                let progress = last_check_residual as i64 - unsat_list.len() as i64;

                if progress <= 0 {
                    stagnation += 1;

                    if stagnation >= stagnation_limit_t4 {
                        let kicks = if stagnation >= 8 { 6 } else { 3 };
                        for _ in 0..kicks {
                            if unsat_list.is_empty() { break; }

                            let rid = exact_div::rem(rng.gen::<usize>(), unsat_list.len());
                            let pcid = *unsat_list.get_unchecked(rid) as usize;
                            let pcs = 0usize;
                            let pce = order.len(pcid);
                            if pcs == pce { continue; }
                            let lit = order.lit(pcid, pcs + exact_div::clause_rem(rng.gen::<usize>(), pce - pcs));
                            let v = (lit.abs() - 1) as usize;

                            let was_true=lit<0;
    let (is,ie,ds,de)=ranges.of((v<<1)|((lit<0)as usize));
    let gains=cache.gain_collect(all_data.get_unchecked(is..ie),v,changed_ptr);
    super::super::list_updates::remove(&mut unsat_list,&mut unsat_pos,changed_ptr,gains);
    let losses=cache.lose_many(all_data.get_unchecked(ds..de),v,changed_ptr);
    super::super::list_updates::append(&mut unsat_list,&mut unsat_pos,changed_ptr,losses);
    cache.set_break(v,gains as u32);
    as_best = as_best.min(unsat_list.len());

    *vars.get_unchecked_mut(v) = !was_true;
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

            // Unit clause weights are immutable, so the original tournament
            // always selected c1. Preserve the same low-32-bit index and RNG draw.
            let cid = *unsat_list.get_unchecked(exact_div::rem32_nonzero_small(rand_val as u32, unsat_list.len())) as usize;

            let cs = 0usize;
            let ce = order.len(cid);
            let clen = ce - cs;

            let chosen_code=if clen==3 {
                super::shaped_choice::choose_three(&mut order,cid,&cache,rand_val)
            } else {
            if clen > 1 {
                let ri = exact_div::clause_rem(rand_val, clen);
                order.swap(cid, 0, ri);
            }


            let ll=order.codes(cid);
            let vv=[ll[0]>>1,ll[1]>>1,ll[2]>>1];
            let b0=cache.breaks_of(vv[0]);
            let b1=if clen>1{cache.breaks_of(vv[1])}else{1};
            let b2=if clen>2{cache.breaks_of(vv[2])}else{1};
            let zero_mask=((b0==0)as usize)|(((b1==0)as usize)<<1)|(((b2==0)as usize)<<2);
            let chosen_code=if zero_mask!=0{ClauseOrder::choose_zero(ll,zero_mask,rand_val)}else if clen==3{ll[explicit_roulette::integer_three(b0,b1,b2,rand_val as u32)]}else{
                let w0=*probs_break.get_unchecked(b0.min(15));
                let w1=if clen>1{*probs_break.get_unchecked(b1.min(15))}else{0};
                let w2=if clen>2{*probs_break.get_unchecked(b2.min(15))}else{0};
                let total=w0+w1+w2;
                let r=(rand_val as u32)%total.max(1);
                if r<w0{ll[0]}else if clen>1 && r-w0<w1{ll[1]}else if clen>2 && r-w0-w1<w2{ll[2]}else{ll[0]}
            };

                chosen_code
            };
            let v_idx=chosen_code>>1;
            let was_true=chosen_code&1!=0;
    let (is,ie,ds,de)=ranges.of(chosen_code);
    let gains=cache.gain_collect(all_data.get_unchecked(is..ie),v_idx,changed_ptr);
    super::super::list_updates::remove(&mut unsat_list,&mut unsat_pos,changed_ptr,gains);
    let losses=cache.lose_many(all_data.get_unchecked(ds..de),v_idx,changed_ptr);
    super::super::list_updates::append(&mut unsat_list,&mut unsat_pos,changed_ptr,losses);
    cache.set_break(v_idx,gains as u32);

    *vars.get_unchecked_mut(v_idx) = !was_true;
            rounds += 1;

            let cur = unsat_list.len();
            if cur < best_unsat {
                best_unsat = cur;
                as_best = as_best.min(cur);
                stagnation_count = 0;
            } else {
                stagnation_count += 1;
            }
            if best_unsat<REINIT_MIN_UNSAT || reinit_count>=max_reinits{break;}
        }
        }
        let mut next_joint = 4_000_000usize;
        loop {
            if unsat_list.is_empty() { break; }
            if rounds >= max_flips || hp.limits.exhausted(as_best) { break; }



            if (rounds == next_check_interval || check_interval == 0) && rounds % check_interval == 0 && rounds > 0 {
                    next_check_interval = next_check_interval.wrapping_add(check_interval);
                let progress = last_check_residual as i64 - unsat_list.len() as i64;

                if progress <= 0 {
                    stagnation += 1;

                    if stagnation >= stagnation_limit_t4 {
                        let kicks = if stagnation >= 8 { 6 } else { 3 };
                        let mut pending = None::<usize>;
                        for slot in 0..kicks {
                            if unsat_list.is_empty() { break; }

                            let code = if let Some(code) = pending.take() {
                                code
                            } else {
                                let rid = exact_div::rem(rng.gen::<usize>(), unsat_list.len());
                                let pcid = *unsat_list.get_unchecked(rid) as usize;
                                let pcs = 0usize;
                                let pce = order.len(pcid);
                                if pcs == pce { continue; }
                                let word = rng.gen::<usize>();
                                let lit = order.lit(pcid, pcs + exact_div::clause_rem(word, pce - pcs));
                                let v = (lit.abs() - 1) as usize;
                                let mut code = (v << 1) | ((lit < 0) as usize);
                                if slot == 0 && rounds >= next_joint && as_best <= 4 {
                                    next_joint = rounds.saturating_add(6_000_000);
                                    let mut scratch = vars.clone();
                                    cache.restore_variables(&cl, &co, &mut scratch);
                                    if let Some((root, helper)) = super::super::super::super::joint_move::joint_pick(
                                        pcid, v, word, unsat_list.len(), &scratch, &cl, &co, &all_off, &all_data,
                                    ) {
                                        code = (root << 1) | (scratch[root] as usize);
                                        // The distinct helper retains its sign after the root flip.
                                        pending = helper.map(|h| (h << 1) | (scratch[h] as usize));
                                    }
                                }
                                code
                            };
                            let v = code >> 1;
    let (is,ie,ds,de)=ranges.of(code);
    let gains=cache.gain_collect(all_data.get_unchecked(is..ie),v,changed_ptr);
    super::super::list_updates::remove(&mut unsat_list,&mut unsat_pos,changed_ptr,gains);
    let losses=cache.lose_many(all_data.get_unchecked(ds..de),v,changed_ptr);
    super::super::list_updates::append(&mut unsat_list,&mut unsat_pos,changed_ptr,losses);
    cache.set_break(v,gains as u32);
    as_best = as_best.min(unsat_list.len());

    // Assignment is reconstructed only at snapshot and final-output events.
                        }
                        stagnation = 0;
                    }
                } else {
                    stagnation = 0;
                }

                last_check_residual = unsat_list.len();
            }

            if unsat_list.is_empty() { break; }

            // The restart bookkeeping is permanently inactive in this tail.
            // Periodic kicks still execute at their original round; batch only
            // the main flips before the next such event or the absolute budget.
            let phase_end=if next_check_interval>rounds {
                next_check_interval.min(max_flips)
            }else{rounds.saturating_add(1).min(max_flips)};
            // The enclosing loop polls remaining fuel at every segment.
            let phase_end = phase_end.min(rounds.saturating_add(128));
            while rounds<phase_end && !unsat_list.is_empty() {
            let rand_val = rng.gen::<usize>();

            // Unit clause weights are immutable, so the original tournament
            // always selected c1. Preserve the same low-32-bit index and RNG draw.
            let cid = *unsat_list.get_unchecked(exact_div::rem32_nonzero_small(rand_val as u32, unsat_list.len())) as usize;

            let cs = 0usize;
            let ce = order.len(cid);
            let clen = ce - cs;

            let chosen_code=if clen==3 {
                super::shaped_choice::choose_three(&mut order,cid,&cache,rand_val)
            } else {
            if clen > 1 {
                let ri = exact_div::clause_rem(rand_val, clen);
                order.swap(cid, 0, ri);
            }


            let ll=order.codes(cid);
            let vv=[ll[0]>>1,ll[1]>>1,ll[2]>>1];
            let b0=cache.breaks_of(vv[0]);
            let b1=if clen>1{cache.breaks_of(vv[1])}else{1};
            let b2=if clen>2{cache.breaks_of(vv[2])}else{1};
            let zero_mask=((b0==0)as usize)|(((b1==0)as usize)<<1)|(((b2==0)as usize)<<2);
            let chosen_code=if zero_mask!=0{ClauseOrder::choose_zero(ll,zero_mask,rand_val)}else if clen==3{ll[explicit_roulette::integer_three(b0,b1,b2,rand_val as u32)]}else{
                let w0=*probs_break.get_unchecked(b0.min(15));
                let w1=if clen>1{*probs_break.get_unchecked(b1.min(15))}else{0};
                let w2=if clen>2{*probs_break.get_unchecked(b2.min(15))}else{0};
                let total=w0+w1+w2;
                let r=(rand_val as u32)%total.max(1);
                if r<w0{ll[0]}else if clen>1 && r-w0<w1{ll[1]}else if clen>2 && r-w0-w1<w2{ll[2]}else{ll[0]}
            };

                chosen_code
            };
            let v_idx=chosen_code>>1;
            let was_true=chosen_code&1!=0;
    let (is,ie,ds,de)=ranges.of(chosen_code);
    let gains=cache.gain_collect(all_data.get_unchecked(is..ie),v_idx,changed_ptr);
    super::super::list_updates::remove(&mut unsat_list,&mut unsat_pos,changed_ptr,gains);
    let losses=cache.lose_many(all_data.get_unchecked(ds..de),v_idx,changed_ptr);
    super::super::list_updates::append(&mut unsat_list,&mut unsat_pos,changed_ptr,losses);
    cache.set_break(v_idx,gains as u32);


            rounds += 1;

            as_best = as_best.min(unsat_list.len());
            }
        }
    }

    if unsat_list.is_empty() {
        cache.restore_variables(&cl,&co,&mut vars);
        save_solution(&Solution { variables: vars })?;
    }

    Ok(())
}

}

}

// Short transition lists avoid the dynamic loop's metered setup and tail.
// Cache occurrence updates still use their original 0..16 expansion.
pub(crate) mod list_updates {
    #[inline(always)]
    pub(crate) unsafe fn remove(list: &mut Vec<u32>, pos: &mut [u32], changed: *const u32, n: usize) {
        let mut len = list.len();
        let data = list.as_mut_ptr();
        macro_rules! one { ($i:expr) => {{
            let c = *changed.add($i) as usize;
            let at = *pos.get_unchecked(c) as usize;
            len -= 1;
            let last = *data.add(len);
            data.add(at).write(last);
            *pos.get_unchecked_mut(last as usize) = at as u32;
        }}; }
        match n {
            0 => {},
            1 => { one!(0); },
            2 => { one!(0); one!(1); },
            3 => { one!(0); one!(1); one!(2); },
            4 => { one!(0); one!(1); one!(2); one!(3); },
            _ => { for i in 0..n { one!(i); } },
        }
        // No reads of list.len() or callbacks occur between the removals.
        // As before, removed clauses keep an unobserved stale position.
        list.set_len(len);
    }

    #[inline(always)]
    pub(crate) unsafe fn append(list: &mut Vec<u32>, pos: &mut [u32], changed: *const u32, n: usize) {
        let len = list.len();
        let data = list.as_mut_ptr();
        macro_rules! one { ($i:expr) => {{
            let c = *changed.add($i);
            *pos.get_unchecked_mut(c as usize) = (len + $i) as u32;
            data.add(len + $i).write(c);
        }}; }
        match n {
            0 => {},
            1 => { one!(0); },
            2 => { one!(0); one!(1); },
            3 => { one!(0); one!(1); one!(2); },
            4 => { one!(0); one!(1); one!(2); one!(3); },
            _ => { for i in 0..n { one!(i); } },
        }
        // One live entry per clause and capacity(nc) guarantee this fits.
        list.set_len(len + n);
    }
}

}
mod track4 {
// Derived from the local v6-based policy (including a119 scoring) and a125 cached implementation; see README.md.
use super::donor_kernel::phase_div;
// A normal flip never shrinks the lazy residual list: it updates clause
// state and appends newly false clauses, leaving old entries in place. Checking
// non-emptiness once after each control phase therefore replaces the per-round
// check. During cleanup, removing the final stale entry exits on the same RNG
// word and assignment, with no heuristic/control update moved across that exit.
// Initial vars are retained only for absent-variable values and callbacks.
// During search, exact clause counts/XOR owners represent all incident values;
// selected false literal signs determine the same gain/loss orientation.
use super::donor_kernel::paged_order::SignedOrder;
use super::donor_kernel::compact_ranges::CompactRanges;
use super::donor_kernel::exact_coin::ExactCoin;
use super::donor_kernel::clause_order::ClauseOrder;
use super::donor_kernel::exact_div;
use super::donor_kernel::paged_cache::{ExactBreakCache, NarrowLargeBreakCache, CacheOps};
use anyhow::Result;
use rand::{rngs::SmallRng, Rng};
use tig_challenges::satisfiability::*;
use super::Hyperparameters;

pub fn solve(
    hp: &Option<Hyperparameters>,
    rng: &mut SmallRng,
    nv: usize, nc: usize, density: f64,
    p_cnt: Vec<u32>, n_cnt: Vec<u32>,
    all_off: &[u32], p_bound: &[u32],
    all_data: &[u32],
    cl: &mut Vec<i32>, co: &[u32],
    save_solution: &dyn Fn(&Solution) -> Result<()>,
) -> Result<()> {
    let narrow = p_cnt.iter().zip(&n_cnt).all(|(&p,&n)| p+n <= 255);
    if narrow { solve_impl::<NarrowLargeBreakCache,true>(hp, rng, nv, nc, density, p_cnt, n_cnt, all_off, p_bound, all_data, cl, co, save_solution) }
    else { solve_impl::<ExactBreakCache,false>(hp, rng, nv, nc, density, p_cnt, n_cnt, all_off, p_bound, all_data, cl, co, save_solution) }
}

fn solve_impl<C:CacheOps,const PACKED:bool>(
    hp: &Option<Hyperparameters>,
    rng: &mut SmallRng,
    nv: usize, nc: usize, density: f64,
    p_cnt: Vec<u32>, n_cnt: Vec<u32>,
    all_off: &[u32], p_bound: &[u32],
    all_data: &[u32],
    cl: &mut Vec<i32>, co: &[u32],
    save_solution: &dyn Fn(&Solution) -> Result<()>,
) -> Result<()> {
    let page_data=super::donor_kernel::large_buffer::from_slice(all_data);
    let all_data:&[u32]=&page_data;

    let max_loss_per_flip=p_cnt.iter().chain(n_cnt.iter()).copied().max().unwrap_or(0)as usize;
    let capacity_batch_limit=64usize.min((4096/max_loss_per_flip.max(1)).max(1));
    let nvf = nv as f64;
    let max_fuel = hp.as_ref().and_then(|h| h.max_fuel_low).unwrap_or(150_000_000_000.0);
    let avg_clause_size = cl.len() as f64 / nc as f64;
    let difficulty_factor = density * avg_clause_size.sqrt();
    let scale_factor = if nv > 25000 { 1.5 } else { 1.0 };
    let base_fuel = (2000.0 + 100.0 * difficulty_factor) * (nv as f64).sqrt() * scale_factor;
    let flip_fuel = (200.0 + difficulty_factor) / scale_factor;
    let remaining = (max_fuel - base_fuel).max(0.0);
    let max_flips = if flip_fuel > 0.0 { (remaining / flip_fuel) as usize } else { 0 };

    let mut vars = vec![false; nv];
    let nad = 1.0;
    let random_threshold = 0.003 + 0.007 / (1.0 + (-(nvf - 30000.0) / 8000.0).exp());
    let steep = 0.35 / (1.0 + (density - 4.18).max(0.0) * 12.0);
    for v in 0..nv {
        let np = p_cnt[v] as f64;
        let nn = n_cnt[v] as f64;
        if nn == 0.0 && np > 0.0 { vars[v] = true; continue; }
        if np == 0.0 { continue; }
        let vad = np / nn;
        let bias_prob = (np + 0.25) / (np + nn + 1.2);
        let s = 1.0 / (1.0 + (-(vad - nad) / steep).exp());
        let prob = (random_threshold * (1.0 - s) + bias_prob * s).max(0.0).min(1.0);
        vars[v] = rng.gen_bool(prob);
    }

    drop(p_cnt);
    drop(n_cnt);

    let ng_len = nc; // one byte per clause; count is in 0..=3
    let mut num_good = vec![0u8; ng_len];

    for i in 0..nc {
        let s = co[i] as usize;
        let e = co[i + 1] as usize;
        let byte_idx = i;
        for j in s..e {
            let l = cl[j];
            let v = (l.abs() - 1) as usize;
            if (l > 0 && vars[v]) || (l < 0 && !vars[v]) {
                num_good[byte_idx] += 1u8;
            }
        }
    }

    let mut residual: Vec<u32> = Vec::with_capacity(nc);
    for i in 0..nc {
        if num_good[i] == 0 {
            residual.push(i as u32);
        }
    }

    if residual.is_empty() {
        let _ = save_solution(&Solution { variables: vars });
        return Ok(());
    }

    let base_prob = hp.as_ref().and_then(|h| h.base_prob)
        .unwrap_or(0.45 + 0.1 * (density / 5.0).min(1.0));
    let mut current_prob = base_prob;
    let mut coin = ExactCoin::new(current_prob);
    let weighted = hp.as_ref().map_or(true, |h| h.base_prob.is_none() && h.max_prob.is_none());

    let large_problem_scale = ((nvf - 25000.0) / 35000.0).max(0.0).min(1.0);
    let base_interval = 60.0 - 30.0 * large_problem_scale;
    let min_interval = 25.0 - 10.0 * large_problem_scale;
    let density_s = 1.0 / (1.0 + (-(density - 4.0) / 0.5).exp());
    let density_factor = 1.0 + 0.2 * density_s;
    let check_interval = hp.as_ref().and_then(|h| h.check_interval)
        .unwrap_or((base_interval * density_factor * (1.0 + (density / 3.0).ln().max(0.0))).max(min_interval) as usize);
    let max_random_prob = hp.as_ref().and_then(|h| h.max_prob).unwrap_or(0.9);
    let prob_adjustment_factor = 0.03;
    let smoothing_factor = 0.8;
    let progress_threshold = 0.15 + 0.05 * (density / 3.0).min(1.0);

    let size_scale = 1.0 / (1.0 + (-(nvf - 30000.0) / 7000.0).exp());
    let perturbation_flips = hp.as_ref().and_then(|h| h.perturbation_flips)
        .unwrap_or(1 + (2.0 * size_scale) as usize);
    let stagnation_limit = hp.as_ref().and_then(|h| h.stagnation_limit)
        .unwrap_or(2 + (2.0 * (1.0 - (density / 5.0).min(1.0))) as usize);

    let mut last_check_residual = residual.len();
    let mut stagnation = 0usize;
    let mut countdown = check_interval;
    let mut rounds = 0usize;

    let _probs_break: [u32; 16] = [2535, 551, 233, 127, 80, 55, 41, 30, 24, 19, 16, 13, 11, 9, 8, 7];

    let mut order=SignedOrder::new(&cl,&co);
    let ranges=CompactRanges::<PACKED>::new(all_off,p_bound);
    let mut cache = C::new(nv, &cl, &co, &vars);
    unsafe {
        let mut end=if check_interval==0{max_flips}else{(check_interval-1).min(max_flips)};
        'search: loop{
            if residual.is_empty() {break 'search;}
            let capacity_steps=(end-rounds).min(capacity_batch_limit);
            residual.reserve(capacity_steps*max_loss_per_flip);
            let capacity_end=rounds+capacity_steps;
            // This is an exact range guard, not a budget or heuristic
            // change. Phase capacity bounds every intermediate residual length.
            let small=residual.len().checked_add(capacity_steps*max_loss_per_flip).map_or(false,|n|n<phase_div::LIMIT);
            let done=if weighted { if small {run_hot_phase::<C,PACKED,true,true>(&mut cache,&mut order,&ranges,&mut residual,rng,&coin,all_data,&mut rounds,capacity_end)} else {run_hot_phase::<C,PACKED,false,true>(&mut cache,&mut order,&ranges,&mut residual,rng,&coin,all_data,&mut rounds,capacity_end)} } else { if small {run_hot_phase::<C,PACKED,true,false>(&mut cache,&mut order,&ranges,&mut residual,rng,&coin,all_data,&mut rounds,capacity_end)} else {run_hot_phase::<C,PACKED,false,false>(&mut cache,&mut order,&ranges,&mut residual,rng,&coin,all_data,&mut rounds,capacity_end)} };
            if done{break 'search;}

            if rounds<end{continue;}

            if residual.is_empty()||rounds>=max_flips{break;}

                let progress = last_check_residual as i64 - residual.len() as i64;
                let progress_ratio = progress as f64 / last_check_residual.max(1) as f64;

                if progress <= 0 {
                    stagnation += 1;
                    let prob_adjustment = prob_adjustment_factor
                        * (-progress as f64 / last_check_residual.max(1) as f64).min(1.0);
                    current_prob = (current_prob + prob_adjustment).min(max_random_prob);

                    if stagnation >= stagnation_limit {
                        let kicks = if stagnation >= 5 {
                            (perturbation_flips * 12).min(100)
                        } else if stagnation >= 4 {
                            (perturbation_flips * 6).min(50)
                        } else if stagnation >= 3 {
                            (perturbation_flips * 3).min(20)
                        } else {
                            (perturbation_flips + 2).min(10)
                        };

                        for _ in 0..kicks {
                            if residual.is_empty() { break; }
                            let rid = exact_div::rem(rng.gen::<usize>(), residual.len());
                            let pcid = *residual.get_unchecked(rid) as usize;
                            let ng_val = cache.good(pcid);
                            if ng_val > 0 {
                                residual.swap_remove(rid);
                                continue;
                            }
                            let pcs = 0usize;
                            let pce = order.len_bounded(pcid);
                            if pcs == pce { continue; }
                            let lit = order.lit(pcid, pcs + exact_div::clause_rem(rng.gen::<usize>(), pce - pcs));
                            let v = (lit.abs() - 1) as usize;

                            
    let (is,ie,ds,de)=ranges.of((v<<1)|((lit<0)as usize));
    let gains=cache.gain_many(all_data.get_unchecked(is..ie),v);
    residual.reserve(de-ds);
    let old_len=residual.len();
    let appended=cache.lose_many(all_data.get_unchecked(ds..de),v,residual.as_mut_ptr().add(old_len));
    residual.set_len(old_len+appended);
    cache.set_break(v,gains);

    // Assignment of v is represented exactly in the clause cache.
                        }
                        stagnation = 0;
                    }
                } else if progress_ratio > progress_threshold {
                    stagnation = 0;
                    current_prob = base_prob;
                } else {
                    stagnation = 0;
                    current_prob = current_prob * smoothing_factor + base_prob * (1.0 - smoothing_factor);
                }

                coin=ExactCoin::new(current_prob);
                last_check_residual = residual.len();
            
            end=rounds.saturating_add(check_interval).min(max_flips);
        }
    }

    cache.restore_variables(&cl,&co,&mut vars);
    let _ = save_solution(&Solution { variables: vars });
    Ok(())
}

// Called only at deterministic phase/capacity boundaries. No allocation,
// progress controller, kick loop or save callback is present in this hot loop.
#[inline(always)]unsafe fn run_hot_phase<C:CacheOps,const PACKED:bool,const SMALL:bool,const WEIGHTED:bool>(
 cache:&mut C,order:&mut SignedOrder,ranges:&CompactRanges<PACKED>,
 residual:&mut Vec<u32>,rng:&mut SmallRng,coin:&super::donor_kernel::exact_coin::ExactCoin,
 all_data:&[u32],
 rounds_ref:&mut usize,capacity_end:usize
)->bool{
 let mut rounds=*rounds_ref;
            while rounds<capacity_end{
                // Phase-entry and no-shrink flip invariant prove non-emptiness here.
            let rand_val = rng.gen::<usize>();
            let cid=loop {
                let len=residual.len();
                let id=if SMALL{phase_div::rem_nonzero_small(rand_val,len)}else{exact_div::rem(rand_val,len)};
                let c=*residual.get_unchecked(id) as usize;
                if cache.good(c)==0 {break c;}
                // len>0 and id<len are proven by the phase invariant and exact
                // remainder. Keep every original swap-removal in the same order.
                let p=residual.as_mut_ptr();
                p.add(id).write(*p.add(len-1));
                residual.set_len(len-1);
                if len==1 {*rounds_ref=rounds;return true;}
            };

            let cs = 0usize;
            let ce = order.len_bounded(cid);
            let clen = ce - cs;

            let permutation_rank=if clen>1{
                let rank=exact_div::clause_rem(rand_val,clen);order.swap(cid,0,rank);rank
            }else{0};


            let ll=order.codes(cid);
            let vv=[ll[0]>>1,ll[1]>>1,ll[2]>>1];
            let b0=cache.breaks_of(vv[0]);
            let b1=if clen>1{cache.breaks_of(vv[1])}else{1};
            let b2=if clen>2{cache.breaks_of(vv[2])}else{1};
            let zero_mask=((b0==0)as usize)|(((b1==0)as usize)<<1)|(((b2==0)as usize)<<2);
            let chosen_code=if zero_mask!=0 {
                ClauseOrder::choose_zero_rank(ll,zero_mask,rand_val,permutation_rank)
            }else if WEIGHTED {
                // Use the existing integer break-weight table from engine_b.
                // Cached counts avoid rescanning occurrences for the roulette.
                // Explicit base_prob/max_prob parameters select the old policy.
                const WEIGHTS: [u32; 16] = [2535, 551, 233, 127, 80, 55, 41, 30, 24, 19, 16, 13, 11, 9, 8, 7];
                let w0 = WEIGHTS[b0.min(15)];
                let w1 = if clen > 1 { WEIGHTS[b1.min(15)] } else { 0 };
                let w2 = if clen > 2 { WEIGHTS[b2.min(15)] } else { 0 };
                let draw = rng.gen_range(0..(w0 + w1 + w2));
                if draw < w0 { ll[0] } else if draw < w0 + w1 { ll[1] } else { ll[2] }
            }else if coin.draw(rng){ll[0]}else{
                // R5 chooses the first strictly smaller break count in the
                // current clause order, stopping once it reaches one. Its rule
                // uses neither occurrence counts nor ages, and consumes no RNG.
                let mut selected=ll[0];let mut min_sad=b0;
                if clen>1 && min_sad>1 && b1<min_sad {
                    selected=ll[1];min_sad=b1;
                }
                if clen>2 && min_sad>1 && b2<min_sad {
                    selected=ll[2];
                }
                selected
            };

            let v_idx=chosen_code>>1;
            
    let (is,ie,ds,de)=ranges.of(chosen_code);
    let gains=cache.gain_many(all_data.get_unchecked(is..ie),v_idx);
    // Covered by phase capacity bound.
    let old_len=residual.len();
    let appended=cache.lose_many(all_data.get_unchecked(ds..de),v_idx,residual.as_mut_ptr().add(old_len));
    residual.set_len(old_len+appended);
    cache.set_break(v_idx,gains);

    // Assignment of v_idx is represented exactly in the clause cache.
            rounds += 1;

            }
 *rounds_ref=rounds;
 false
}

}
mod track_fallback {
// sat_tailwalk_v8 derivative/composite source; constituent origins and retained copyrights are listed in README.md.
use anyhow::Result;
use rand::{rngs::SmallRng, Rng};
use tig_challenges::satisfiability::*;
use super::Hyperparameters;

pub fn solve(
    hp: &Option<Hyperparameters>,
    rng: &mut SmallRng,
    nv: usize, nc: usize, density: f64,
    p_cnt: Vec<u32>, n_cnt: Vec<u32>,
    all_off: &[u32], p_bound: &[u32],
    all_data: &[u32],
    cl: &mut Vec<i32>, co: &[u32],
    save_solution: &dyn Fn(&Solution) -> Result<()>,
) -> Result<()> {
    let nvf = nv as f64;
    let max_fuel = hp.as_ref().and_then(|h| h.max_fuel_low).unwrap_or(150_000_000_000.0);
    let avg_clause_size = cl.len() as f64 / nc as f64;
    let difficulty_factor = density * avg_clause_size.sqrt();
    let scale_factor = if nv > 25000 { 1.5 } else { 1.0 };
    let base_fuel = (2000.0 + 100.0 * difficulty_factor) * (nv as f64).sqrt() * scale_factor;
    let flip_fuel = (200.0 + difficulty_factor) / scale_factor;
    let remaining = (max_fuel - base_fuel).max(0.0);
    let max_flips = if flip_fuel > 0.0 { (remaining / flip_fuel) as usize } else { 0 };

    let mut vars = vec![false; nv];
    let nad = 1.0;
    let random_threshold = 0.003 + 0.007 / (1.0 + (-(nvf - 30000.0) / 8000.0).exp());
    let steep = 0.35 / (1.0 + (density - 4.18).max(0.0) * 12.0);
    for v in 0..nv {
        let np = p_cnt[v] as f64;
        let nn = n_cnt[v] as f64;
        if nn == 0.0 && np > 0.0 { vars[v] = true; continue; }
        if np == 0.0 { continue; }
        let vad = np / nn;
        let bias_prob = (np + 0.25) / (np + nn + 1.2);
        let s = 1.0 / (1.0 + (-(vad - nad) / steep).exp());
        let prob = (random_threshold * (1.0 - s) + bias_prob * s).max(0.0).min(1.0);
        vars[v] = rng.gen_bool(prob);
    }

    drop(p_cnt);
    drop(n_cnt);

    let ng_len = (nc + 3) >> 2;
    let mut num_good = vec![0u8; ng_len];

    for i in 0..nc {
        let s = co[i] as usize;
        let e = co[i + 1] as usize;
        let shift = (i & 3) << 1;
        let byte_idx = i >> 2;
        for j in s..e {
            let l = cl[j];
            let v = (l.abs() - 1) as usize;
            if (l > 0 && vars[v]) || (l < 0 && !vars[v]) {
                num_good[byte_idx] += 1u8 << shift;
            }
        }
    }

    let mut unsat_list: Vec<u32> = Vec::with_capacity(nc);
    let mut unsat_pos = vec![u32::MAX; nc];
    for i in 0..nc {
        if (num_good[i >> 2] >> ((i & 3) << 1)) & 3 == 0 {
            unsat_pos[i] = unsat_list.len() as u32;
            unsat_list.push(i as u32);
        }
    }

    if unsat_list.is_empty() {
        let _ = save_solution(&Solution { variables: vars });
        return Ok(());
    }

    let large_problem_scale = ((nvf - 25000.0) / 35000.0).max(0.0).min(1.0);
    let base_interval = 60.0 - 30.0 * large_problem_scale;
    let min_interval = 25.0 - 10.0 * large_problem_scale;
    let density_s = 1.0 / (1.0 + (-(density - 4.0) / 0.5).exp());
    let density_factor = 1.0 + 0.2 * density_s;
    let check_interval = hp.as_ref().and_then(|h| h.check_interval)
        .unwrap_or((base_interval * density_factor * (1.0 + (density / 3.0).ln().max(0.0))).max(min_interval) as usize);

    let size_scale = 1.0 / (1.0 + (-(nvf - 30000.0) / 7000.0).exp());
    let perturbation_flips = hp.as_ref().and_then(|h| h.perturbation_flips)
        .unwrap_or(1 + (2.0 * size_scale) as usize);
    let stagnation_limit = hp.as_ref().and_then(|h| h.stagnation_limit)
        .unwrap_or(2 + (2.0 * (1.0 - (density / 5.0).min(1.0))) as usize);

    let mut last_check_residual = unsat_list.len();
    let mut stagnation = 0usize;
    let mut countdown = check_interval;
    let mut rounds = 0usize;

    let cb = if avg_clause_size > 4.5 {
        3.5f64
    } else if avg_clause_size > 3.5 {
        2.85f64
    } else {
        2.06f64
    };
    let mut probs_break = [0.0f64; 256];
    for i in 0..256 {
        probs_break[i] = cb.powf(-(i as f64));
    }

    unsafe {
        loop {
            if unsat_list.is_empty() || rounds >= max_flips { break; }

            countdown -= 1;
            if countdown == 0 {
                countdown = check_interval;
                let progress = last_check_residual as i64 - unsat_list.len() as i64;

                if progress <= 0 {
                    stagnation += 1;

                    if stagnation >= stagnation_limit {
                        let kicks = if stagnation >= 5 {
                            (perturbation_flips * 12).min(100)
                        } else if stagnation >= 4 {
                            (perturbation_flips * 6).min(50)
                        } else if stagnation >= 3 {
                            (perturbation_flips * 3).min(20)
                        } else {
                            (perturbation_flips + 2).min(10)
                        };

                        for _ in 0..kicks {
                            if unsat_list.is_empty() { break; }
                            let rid = rng.gen::<usize>() % unsat_list.len();
                            let pcid = *unsat_list.get_unchecked(rid) as usize;

                            let pcs = *co.get_unchecked(pcid) as usize;
                            let pce = *co.get_unchecked(pcid + 1) as usize;
                            if pcs == pce { continue; }
                            let lit = *cl.get_unchecked(pcs + super::short_clause_index(rng.gen::<usize>(), pce - pcs));
                            let v = (lit.abs() - 1) as usize;

                            let was_true = *vars.get_unchecked(v);
                            let (is, ie) = if was_true {
                                (*p_bound.get_unchecked(v) as usize, *all_off.get_unchecked(v + 1) as usize)
                            } else {
                                (*all_off.get_unchecked(v) as usize, *p_bound.get_unchecked(v) as usize)
                            };
                            let (ds, de) = if was_true {
                                (*all_off.get_unchecked(v) as usize, *p_bound.get_unchecked(v) as usize)
                            } else {
                                (*p_bound.get_unchecked(v) as usize, *all_off.get_unchecked(v + 1) as usize)
                            };

                            for k in is..ie {
                                let c = *all_data.get_unchecked(k) as usize;
                                let shift = (c & 3) << 1;
                                let byte_idx = c >> 2;
                                let old = (*num_good.get_unchecked(byte_idx) >> shift) & 3;
                                *num_good.get_unchecked_mut(byte_idx) += 1u8 << shift;
                                if old == 0 {
                                    let pos = *unsat_pos.get_unchecked(c) as usize;
                                    let last_idx = unsat_list.len() - 1;
                                    let last_c = *unsat_list.get_unchecked(last_idx) as usize;
                                    *unsat_list.get_unchecked_mut(pos) = last_c as u32;
                                    *unsat_pos.get_unchecked_mut(last_c) = pos as u32;
                                    *unsat_pos.get_unchecked_mut(c) = u32::MAX;
                                    unsat_list.set_len(last_idx);
                                }
                            }

                            for k in ds..de {
                                let c = *all_data.get_unchecked(k) as usize;
                                let shift = (c & 3) << 1;
                                let byte_idx = c >> 2;
                                let ng_before = (*num_good.get_unchecked(byte_idx) >> shift) & 3;
                                *num_good.get_unchecked_mut(byte_idx) -= 1u8 << shift;
                                if ng_before == 1 {
                                    *unsat_pos.get_unchecked_mut(c) = unsat_list.len() as u32;
                                    unsat_list.push(c as u32);
                                }
                            }
                            *vars.get_unchecked_mut(v) = !was_true;
                        }
                        stagnation = 0;
                    }
                } else {
                    stagnation = 0;
                }

                last_check_residual = unsat_list.len();
            }

            let rand_val = rng.gen::<usize>();

            if unsat_list.is_empty() { break; }
            let cid = *unsat_list.get_unchecked(rand_val % unsat_list.len()) as usize;

            let cs = *co.get_unchecked(cid) as usize;
            let ce = *co.get_unchecked(cid + 1) as usize;
            let clen = ce - cs;

            if clen > 1 {
                let ri = super::short_clause_index(rand_val, clen);
                cl.swap(cs, cs + ri);
            }

            let mut zero_buf: [usize; 3] = [0; 3];
            let mut zero_cnt: usize = 0;
            'outer: for j in cs..ce {
                let l = *cl.get_unchecked(j);
                let abs_l = (l.abs() - 1) as usize;
                let (os, oe) = if l > 0 {
                    (*p_bound.get_unchecked(abs_l) as usize, *all_off.get_unchecked(abs_l + 1) as usize)
                } else {
                    (*all_off.get_unchecked(abs_l) as usize, *p_bound.get_unchecked(abs_l) as usize)
                };
                for k in os..oe {
                    let c = *all_data.get_unchecked(k) as usize;
                    if (*num_good.get_unchecked(c >> 2) >> ((c & 3) << 1)) & 3 == 1 {
                        continue 'outer;
                    }
                }
                *zero_buf.get_unchecked_mut(zero_cnt) = abs_l;
                zero_cnt += 1;
            }

            let v_idx = if zero_cnt > 0 {
                if zero_cnt == 1 {
                    *zero_buf.get_unchecked(0)
                } else {
                    *zero_buf.get_unchecked(super::short_clause_index(rand_val, zero_cnt))
                }
            } else {
                let mut sum_scores = 0.0;
                let mut scores = [0.0; 3];
                let limit = ce - cs;
                for idx in 0..limit {
                    let j = cs + idx;
                    let l = *cl.get_unchecked(j);
                    let abs_l = (l.abs() - 1) as usize;
                    let (os, oe) = if l > 0 {
                        (*p_bound.get_unchecked(abs_l) as usize, *all_off.get_unchecked(abs_l + 1) as usize)
                    } else {
                        (*all_off.get_unchecked(abs_l) as usize, *p_bound.get_unchecked(abs_l) as usize)
                    };
                    let mut sad = 0usize;
                    for k in os..oe {
                        let c = *all_data.get_unchecked(k) as usize;
                        if (*num_good.get_unchecked(c >> 2) >> ((c & 3) << 1)) & 3 == 1 {
                            sad += 1;
                        }
                    }
                    let score = *probs_break.get_unchecked(sad.min(255));
                    sum_scores += score;
                    *scores.get_unchecked_mut(idx) = score;
                }
                
                let threshold = rng.gen::<f64>() * sum_scores;
                let mut accum = 0.0;
                let mut v_sel = (cl.get_unchecked(cs).abs() - 1) as usize;
                for idx in 0..limit {
                    accum += *scores.get_unchecked(idx);
                    if accum >= threshold {
                        v_sel = (cl.get_unchecked(cs + idx).abs() - 1) as usize;
                        break;
                    }
                }
                v_sel
            };

            let was_true = *vars.get_unchecked(v_idx);
            let (is, ie) = if was_true {
                (*p_bound.get_unchecked(v_idx) as usize, *all_off.get_unchecked(v_idx + 1) as usize)
            } else {
                (*all_off.get_unchecked(v_idx) as usize, *p_bound.get_unchecked(v_idx) as usize)
            };
            let (ds, de) = if was_true {
                (*all_off.get_unchecked(v_idx) as usize, *p_bound.get_unchecked(v_idx) as usize)
            } else {
                (*p_bound.get_unchecked(v_idx) as usize, *all_off.get_unchecked(v_idx + 1) as usize)
            };

            for k in is..ie {
                let c = *all_data.get_unchecked(k) as usize;
                let shift = (c & 3) << 1;
                let byte_idx = c >> 2;
                let old = (*num_good.get_unchecked(byte_idx) >> shift) & 3;
                *num_good.get_unchecked_mut(byte_idx) += 1u8 << shift;
                if old == 0 {
                    let pos = *unsat_pos.get_unchecked(c) as usize;
                    let last_idx = unsat_list.len() - 1;
                    let last_c = *unsat_list.get_unchecked(last_idx) as usize;
                    *unsat_list.get_unchecked_mut(pos) = last_c as u32;
                    *unsat_pos.get_unchecked_mut(last_c) = pos as u32;
                    *unsat_pos.get_unchecked_mut(c) = u32::MAX;
                    unsat_list.set_len(last_idx);
                }
            }

            for k in ds..de {
                let c = *all_data.get_unchecked(k) as usize;
                let shift = (c & 3) << 1;
                let byte_idx = c >> 2;
                let ng_before = (*num_good.get_unchecked(byte_idx) >> shift) & 3;
                *num_good.get_unchecked_mut(byte_idx) -= 1u8 << shift;
                if ng_before == 1 {
                    *unsat_pos.get_unchecked_mut(c) = unsat_list.len() as u32;
                    unsat_list.push(c as u32);
                }
            }
            *vars.get_unchecked_mut(v_idx) = !was_true;
            rounds += 1;
        }
    }

    let _ = save_solution(&Solution { variables: vars });
    Ok(())
}

}
use anyhow::Result;
use rand::{rngs::SmallRng, Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use tig_challenges::satisfiability::*;

#[derive(Clone, Serialize, Deserialize)]
pub struct Hyperparameters {
    pub base_prob: Option<f64>,
    pub max_prob: Option<f64>,
    pub check_interval: Option<usize>,
    pub stagnation_limit: Option<usize>,
    pub perturbation_flips: Option<usize>,
    pub max_fuel_high: Option<f64>,
    pub max_fuel_low: Option<f64>,
}

// mod.rs guarantees n <= 5000 for Track1. Skipping tautologies may lower density.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SolverRoute {
    Track1,
    Track4,
    Fallback,
}

fn select_route(density: f64) -> SolverRoute {
    if density >= 4.25 {
        SolverRoute::Track1
    } else if density < 4.18 {
        SolverRoute::Track4
    } else {
        SolverRoute::Fallback
    }
}

use self::a115 as reference_a115;

/// Per-track composite derived from v6 and the public solvers acknowledged in README.md.
/// Alternate routes forward complete SAT assignments; failed alternates retain the original fallback seed.
pub fn solve_challenge(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    hyperparameters: &Option<Map<String, Value>>,
) -> Result<()> {
    solve_portfolio(challenge, save_solution, hyperparameters, None)
}

// Only the raw default T1 entry supplies a metering origin.
pub(super) fn solve_portfolio(
    challenge: &Challenge,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    hyperparameters: &Option<Map<String, Value>>,
    started: Option<u64>,
) -> Result<()> {
    // The online a128 T1 configuration supplies only max_fuel_high. Route this
    // supported override through our existing composite and apply it to its
    // cached R5 primary search, instead of silently falling back to a115.
    // Other explicit configurations retain the previous compatibility path.
    let t1_primary_fuel = hyperparameters.as_ref().and_then(|m| {
        if m.len() == 1 {
            m.get("max_fuel_high").and_then(Value::as_f64)
                .filter(|v| v.is_finite() && *v >= 0.0)
        } else { None }
    });
    let t1_composite_hp = hyperparameters.as_ref().map_or(true, |m| m.is_empty())
        || t1_primary_fuel.is_some();
    if (challenge.num_variables, challenge.clauses.len()) == (5000, 21335)
        && !t1_composite_hp {
        // The complement and original R5 each seed their own RNG. Forward
        // complete SAT results only, otherwise use the unchanged R5 below.
        let solved = std::cell::Cell::new(false);
        let accept_sat = |solution: &Solution| {
            if solution.variables.len() == challenge.num_variables
                && challenge.clauses.iter().all(|clause| clause.iter().any(|&lit| {
                    solution.variables[(lit.abs()-1) as usize] == (lit > 0)
                }))
            {
                save_solution(solution)?;
                solved.set(true);
            }
            Ok(())
        };
        let budget = hyperparameters.as_ref()
            .and_then(|m| m.get("t4_fuel_b")).and_then(Value::as_u64)
            .unwrap_or(50_000_000_000);
        let mut complement_hp = Map::new();
        complement_hp.insert("max_fuel_high".into(), Value::from(budget));
        engine_iv::solve(challenge, &accept_sat, &Some(complement_hp))?;
        if solved.get() { return Ok(()); }
    }
    if (challenge.num_variables, challenge.clauses.len()) == (5000, 21335) {
        // t4_fuel_b configures only the preceding complement. The original
        // a115 fallback ignores it. Other keys retain a115's complete parser,
        // diagnostics and defaults, including whole-object parse failures.
        let default_fallback = hyperparameters.as_ref()
            .map_or(true, |m| m.keys().all(|key| key == "t4_fuel_b"))
            || t1_primary_fuel.is_some();
        if default_fallback {
            if t1_composite_hp {
                let solved = std::cell::Cell::new(false);
                let single_residual_seed = std::cell::RefCell::new(None::<Vec<bool>>);
                let weak_primary = std::cell::Cell::new(false);
                let original_fallback = |solution: &Solution| -> Result<()> {
                    save_solution(solution)?;
                    if solution.variables.len() == challenge.num_variables {
                        let unsat = challenge.clauses.iter().filter(|clause| {
                            !clause.iter().any(|&lit| solution.variables[(lit.abs() - 1) as usize] == (lit > 0))
                        }).take(4).count();
                        weak_primary.set(unsat >= 4);
                        if unsat == 0 { solved.set(true); }
                        *single_residual_seed.borrow_mut() = (unsat == 1).then(|| solution.variables.clone());
                    }
                    Ok(())
                };
                let progress_gate = t1_primary_fuel == Some(160_000_000_000.0);
                let progress_gated = track1_cached::solve_with_fuel(
                    challenge, &original_fallback, t1_primary_fuel, progress_gate,
                )?;
                let seed = single_residual_seed.into_inner();
                enum Tail {
                    As(f64),
                    IndependentR5,
                }
                let (iv_fuel, tail) = if progress_gate && seed.is_some() {
                    (130_000_000_000u64, Tail::As(80_000_000_000.0))
                } else if progress_gated {
                    // Replace AS only on the weak-progress path with IV50.
                    (50_000_000_000u64, Tail::IndependentR5)
                } else {
                    (50_000_000_000u64, Tail::As(160_000_000_000.0))
                };
                let accept_complete = |solution: &Solution| -> Result<()> {
                    if solution.variables.len() == challenge.num_variables
                        && challenge.clauses.iter().all(|clause| clause.iter().any(|&lit| {
                            solution.variables[(lit.abs() - 1) as usize] == (lit > 0)
                        })) {
                        save_solution(solution)?;
                        solved.set(true);
                    }
                    Ok(())
                };
                // IV can occasionally get closer than R5. Keep its first
                // one-conflict state independent of the primary route choice.
                let iv_single = std::cell::RefCell::new(None::<Vec<bool>>);
                let record_iv = |solution: &Solution| -> Result<()> {
                    if !progress_gate || seed.is_some() {
                        return accept_complete(solution);
                    }
                    let missing = challenge.clauses.iter().filter(|clause| {
                        !clause.iter().any(|&lit| {
                            solution.variables[lit.unsigned_abs() as usize - 1] == (lit > 0)
                        })
                    }).take(2).count();
                    if missing == 1 {
                        *iv_single.borrow_mut() = Some(solution.variables.clone());
                    } else if missing == 0 {
                        accept_complete(solution)?;
                    }
                    Ok(())
                };
                // Only a default primary that actually stopped at its
                // quarter gate and returned at least four violations qualifies.
                let screen = started.is_some() && progress_gated && weak_primary.get();
                let iv = if !solved.get() && !budget_stop() {
                    let mut complement_hp = Map::new();
                    complement_hp.insert("max_fuel_high".into(), Value::from(iv_fuel));
                    // A default full primary goes on to AS. Quarter-gated
                    // primaries and explicit HP keep their existing IV walk.
                    let shorten_for_as = started.is_some() && progress_gate && !progress_gated
                        && matches!(&tail, Tail::As(_));
                    engine_iv_sat::solve(
                        challenge, &record_iv, &Some(complement_hp), screen, shorten_for_as,
                    )?
                } else {
                    engine_iv_sat::Progress::default()
                };
                if !solved.get() && !budget_stop() {
                    let iv_seed = iv_single.borrow();
                    if let Some(seed) = seed.as_ref().or(iv_seed.as_ref()) {
                        let mut rescue_hp = Map::new();
                        rescue_hp.insert("max_fuel_high".into(), Value::from(10_000_000_000u64));
                        engine_iv_rescue_sat::solve(challenge, &accept_complete, &Some(rescue_hp), seed)?;
                    }
                }
                // Start one tail only if the primary, IV and any seeded rescue
                // have yet to solve. The same complete-assignment callback guards
                // both tails from overwriting the saved result with partial states.
                if !solved.get() && !budget_stop() {
                    match tail {
                        Tail::As(fuel) => {
                            track1_as_tail::solve(
                                challenge, &accept_complete, fuel, started, iv.as_reduction,
                            )?;
                        }
                        Tail::IndependentR5 => {
                            // Keep the prior IV-high rule. If IV came close
                            // enough to trigger a hot start, do not tighten it.
                            let quarter_limit = if iv.stayed_high {
                                5
                            } else if started.is_some() && iv_single.borrow().is_none() {
                                8
                            } else {
                                usize::MAX
                            };
                            let screen_eighth = iv.screen_tail && iv_single.borrow().is_none();
                            track1_cached::solve_independent_tail(
                                challenge, &accept_complete, quarter_limit, screen_eighth,
                            )?;
                        }
                    }
                }
                return Ok(());
            }
            return track1_cached::solve(challenge, save_solution);
        }
        return reference_a115::solve_challenge(challenge, save_solution, hyperparameters);
    }
    let hp: Option<Hyperparameters> = hyperparameters.as_ref().and_then(|m| {
        serde_json::from_value(Value::Object(m.clone())).ok()
    });

    let nv = challenge.num_variables;
    let _ = save_solution(&Solution { variables: vec![false; nv] });
    let mut rng = SmallRng::seed_from_u64(u64::from_le_bytes(challenge.seed[..8].try_into().unwrap()));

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
    let density = nc as f64 / nv as f64;
    let route = select_route(density);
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

    match route {
        SolverRoute::Track1 => {
            track1::solve(
                &hp, &mut rng, nv, nc, density, p_cnt, n_cnt, &all_off,
                &p_bound, &all_data, &mut cl, &co, save_solution,
            )
        }
        SolverRoute::Track4 => {
            track4::solve(
                &hp, &mut rng, nv, nc, density, p_cnt, n_cnt, &all_off,
                &p_bound, &all_data, &mut cl, &co, save_solution,
            )
        }
        SolverRoute::Fallback => {
            track_fallback::solve(
                &hp, &mut rng, nv, nc, density, p_cnt, n_cnt, &all_off,
                &p_bound, &all_data, &mut cl, &co, save_solution,
            )
        }
    }
}

#[repr(C, align(16))]
struct SearchClause {
    literals: [i32; 3],
    len: u32,
}

fn pack_search_clauses(flat: &[i32], offsets: &[u32]) -> Vec<SearchClause> {
    offsets.windows(2).map(|pair| {
        let slice = &flat[pair[0] as usize..pair[1] as usize];
        let mut literals = [0i32; 3];
        literals[..slice.len()].copy_from_slice(slice);
        SearchClause { literals, len: slice.len() as u32 }
    }).collect()
}

// Normalization produces one to three distinct literals. Keep the generic case
// explicit so this helper also retains modulo semantics for other lengths.
#[inline(always)]
fn short_clause_index(value: usize, len: usize) -> usize {
    match len {
        1 => 0,
        2 => value & 1,
        3 => value % 3,
        _ => value % len,
    }
}

// Preserve the measured whole-SO budget thresholds, using the self-contained fuel reader.

#[inline(always)] pub(crate) fn budget_stop()->bool{unsafe{
 super::fuel::remaining()<=100_000_000
}}

mod pairs {
// Bounded exact two-flip lookahead through a critical original clause.
// No learned formula, incremental weight system, or main-search replacement.
#[derive(Default,serde::Serialize)]
pub struct Stats {pub events:u64,pub local_min_events:u64,pub candidate_pairs:u64,pub literal_work:u64,pub opportunities:u64,pub applied:u64,pub total_residual_decrease:u64,pub budget_exits:u64}
pub struct Pairs {last_best:usize,pub stats:Stats}
#[derive(Clone,Copy,Debug)]
pub struct Move {pub first:usize,pub second:usize,pub expected_delta:i32,pub second_make:usize}
fn truth(l:i32,x:&[bool])->bool{x[l.unsigned_abs()as usize-1]==(l>0)}
impl Pairs {
 pub fn new()->Self{Self{last_best:usize::MAX,stats:Stats::default()}}
 pub fn select(&mut self,cl:&[i32],co:&[u32],off:&[u32],occ:&[u32],x:&[bool],bad:&[u32],best:usize,breaks:impl Fn(usize)->usize,mut stop:impl FnMut()->bool)->Option<Move>{
  self.stats.events+=1;let stalled=best>=self.last_best;self.last_best=best;
  if !stalled||bad.is_empty()||bad.len()>7||stop(){return None}
  let mut active:Vec<(usize,usize)>=Vec::with_capacity(21);
  for &cid in bad {for &l in &cl[co[cid as usize]as usize..co[cid as usize+1]as usize]{
   let v=l.unsigned_abs()as usize-1;
   if let Some(p)=active.iter_mut().find(|p|p.0==v){p.1+=1}else{active.push((v,1))}
  }}
  // Prepared clauses have distinct variables. make is counted per clause.
  if active.iter().any(|&(v,make)|breaks(v)<make){return None}
  self.stats.local_min_events+=1;
  let mut seen=Vec::with_capacity(64);let mut work=0u64;let mut result=None;let mut best_delta=0;
  'search: for &(w,make)in &active {
   for &cid in &occ[off[w]as usize..off[w+1]as usize] {
    if stop(){self.stats.budget_exits+=1;break 'search}
    let c=&cl[co[cid as usize]as usize..co[cid as usize+1]as usize];work+=c.len()as u64;
    if work>100000{break 'search}
    let mut true_count=0;let mut sole=usize::MAX;
    for &l in c{if truth(l,x){true_count+=1;sole=l.unsigned_abs()as usize-1}}
    if true_count!=1||sole!=w{continue}
    for &l in c {
     let v=l.unsigned_abs()as usize-1;
     if active.iter().any(|p|p.0==v)||breaks(v)!=0||seen.contains(&(v,w)){continue}
     if seen.len()>=64{break 'search}seen.push((v,w));self.stats.candidate_pairs+=1;
     let mut delta=0i32;
     for &j in &occ[off[w]as usize..off[w+1]as usize] {
      let d=&cl[co[j as usize]as usize..co[j as usize+1]as usize];work+=2*d.len()as u64;
      if work>100000||stop(){self.stats.budget_exits+=1;break 'search}
      let before=d.iter().any(|&q|truth(q,x));
      let after=d.iter().any(|&q|{let u=q.unsigned_abs()as usize-1;truth(q,x)^(u==v||u==w)});
      delta+=i32::from(!after)-i32::from(!before);
     }
     // v has make=break=0, so clauses without w cannot change unsat status.
     if delta<best_delta{best_delta=delta;result=Some(Move{first:v,second:w,expected_delta:delta,second_make:make})}
    }
   }
  }
  self.stats.literal_work+=work;
  if result.is_some(){self.stats.opportunities+=1}
  result
 }
 pub fn applied(&mut self,actual_delta:i32,expected:i32){assert_eq!(actual_delta,expected);assert!(actual_delta<0);self.stats.applied+=1;self.stats.total_residual_decrease+=(-actual_delta)as u64;}
}

}
#[inline(always)] pub(crate) fn fuel_remaining()->u64{unsafe{super::fuel::remaining()}}
