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

    // Normalization keeps exactly 1..=3 distinct variables. Preserve the
    // complete packed permutation, including the upper 16-bit length.
    #[inline(always)]
    pub(crate) unsafe fn pivot(&mut self, cid:usize, word:usize, fold:bool) -> (usize,[usize;3]) {
        let slot=self.words.get_unchecked_mut(cid);
        let w=*slot;
        let len=(w>>48) as usize;
        let shift=if len==3 {
            let r=if fold { word^(word>>(usize::BITS/2)) } else { word };
            (r%3)*16
        } else if len==2 { (word&1)*16 } else { 0 };
        let diff=(w^(w>>shift))&65535;
        let next=w^diff^(diff<<shift);
        *slot=next;
        (len,[(next&65535)as usize,((next>>16)&65535)as usize,((next>>32)&65535)as usize])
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
mod track2 {
// v6 Track2 lineage with a112 give-up reference, a125 cache helpers and v7-family controller/rescue changes.
// vars is a deferred snapshot while an attempt searches. Gain/loss
// orientation, not vars, drives flips; restore only before original observations.
// In COMPACT mode all appearance/age penalties lie in [-50,255].
// After excluding zero counts and consuming the ORIGINAL noise word, the
// first break-one variable strictly beats every candidate whose count>=2.
// The original greedy loop stops on minimum one, so later ties are not read.
// Raw degrees>255 retain the original full arithmetic branch unchanged.
// Integer equivalence: x<best && x<=12 iff x<min(best,13).
// best changes only on strict baseline record events; cache this derived limit
// on every such write, including initial state, periodic checks and attempt end.
// Copies and best_unsat values stay at exactly the same events.
use super::donor_kernel::phase_div;
use super::donor_kernel::exact_coin::ExactCoin;
// Retained-clause degree<=nc<=32002 on this track, so u16 appearances
// preserve every value. Age is only observed through min(age/2,50); u8 and
// u16 saturation are indistinguishable after age 100 and reset identically.
use super::donor_kernel::paged_flip_ranges::FlipRanges;
// Best snapshots are copied only on the baseline's strict-improvement events.
// best_unsat strictly decreases globally, so the total number of copies is
// bounded by its initial value. No per-flip history is necessary: the saved
// snapshot is not read by move selection within an attempt.
use super::donor_kernel::paged_small_order::ClauseOrder;
use super::donor_kernel::exact_div;
use super::donor_kernel::paged_cache::{SmallBreakCache,Byte13BreakCache,CacheOps};
use anyhow::Result;
use rand::{rngs::SmallRng, Rng, SeedableRng};
use tig_challenges::satisfiability::*;
use super::Hyperparameters;

// Capture the first segment boundary before extending the primary search.
// The primary search continues in place. Weighted rescue can later resume
// from the saved state without replaying the shared prefix.
struct RestartCheckpoint {
    rng: SmallRng,
    best_vars: Vec<bool>,
    best_unsat: usize,
    order: ClauseOrder,
    consumed_rounds: usize,
    giveup_latched: bool,
}
const ENABLE_RESCUE: bool = true;
const RESCUE_MAX_UNSAT: usize = usize::MAX;
const EARLY_ALTERNATE_ROUND: usize = 1 << 25;
const EARLY_ALTERNATE_MIN_FUEL: u64 = 10_000_000_000;
const TAIL_WINDOW: usize = 16_000_000;

#[cold]
#[inline(never)]
unsafe fn pick_late_joint<C: CacheOps>(
    mut probe: SmallRng, residual: &[u32], cache: &C, unsat: usize,
    ranges: &FlipRanges, vars: &mut [bool], cl: &[i32], co: &[u32],
    all_off: &[u32], p_bound: &[u32], all_data: &[u32],
) -> Option<(usize, Option<usize>)> {
    let mut bad: Vec<u32> = residual.iter().copied()
        .filter(|&cid| cache.good(cid as usize) == 0).collect();
    bad.sort_unstable();
    bad.dedup();
    assert_eq!(bad.len(), unsat);
    let cid = bad[probe.gen::<usize>() % unsat] as usize;
    let row = &cl[co[cid] as usize..co[cid + 1] as usize];
    let word = probe.gen::<usize>();
    let r0 = (row[word % row.len()].abs() - 1) as usize;
    // The sampled root makes at least one clause, limiting net loss to one.
    if cache.breaks_of(r0) > 2 { return None; }
    ranges.restore_variables(all_off, p_bound, vars);
    super::super::joint_move::joint_pick(cid, r0, word, unsat, vars, cl, co, all_off, all_data)
}

// Every small-list draw reuses the original word across swap-removals
// and commits the shortened length once, before pivoting. The caller
// guarantees at least one live ID and a length below phase_div::LIMIT.
#[inline(always)]
unsafe fn live_id_small<C: CacheOps>(ids: &mut Vec<u32>, cache: &C, word: usize) -> usize {
    let mut d = ids.len();
    let mut i = phase_div::rem_nonzero_small(word, d);
    let p = ids.as_mut_ptr();
    let first = *p.add(i) as usize;
    if cache.good(first) == 0 { return first; }
    loop {
        // A stale entry and a live entry imply d >= 2. Only the next
        // index may be computed early: j can equal the overwritten i.
        d -= 1;
        let j = phase_div::rem_nonzero_small(word, d);
        p.add(i).write(*p.add(d));
        let next = *p.add(j) as usize;
        if cache.good(next) == 0 {
            ids.set_len(d);
            return next;
        }
        i = j;
    }
}


#[inline(always)]
unsafe fn apply_flip<C:CacheOps,const PACKED_METADATA:bool,const WEIGHTED_RESCUE:bool>(
    v_idx: usize,
    all_data:&[u32],
    ranges:&mut FlipRanges,
    cache: &mut C,
    residual: &mut Vec<u32>,
    unsat_count: &mut usize,
    metadata: &mut [u16],
    var_age: &mut [u8],
) {
    
    let (is,ie,ds,de)=ranges.flip(v_idx);
    let ia=all_data;let da=all_data;

    let gains=cache.gain_many(ia.get_unchecked(is..ie),v_idx);
    residual.reserve(de-ds);
    let old_len=residual.len();
    let appended=cache.lose_many(da.get_unchecked(ds..de),v_idx,residual.as_mut_ptr().add(old_len));
    residual.set_len(old_len+appended);
    cache.set_break(v_idx,gains);
    *unsat_count=*unsat_count+appended-gains as usize;

    if !WEIGHTED_RESCUE {
        set_selector_age::<PACKED_METADATA>(v_idx, 0, metadata, var_age);
    }

}

#[inline(always)]
unsafe fn set_selector_age<const PACKED_METADATA:bool>(
    v: usize, value: u8, metadata: &mut [u16], var_age: &mut [u8],
) {
    if PACKED_METADATA {
        let word = metadata.get_unchecked_mut(v);
        *word = (*word & 0xff00) | value as u16;
    } else {
        *var_age.get_unchecked_mut(v) = value;
    }
}

#[inline(always)]
unsafe fn increment_selector_age<const PACKED_METADATA:bool>(
    v: usize, metadata: &mut [u16], var_age: &mut [u8],
) {
    if PACKED_METADATA {
        let word = metadata.get_unchecked_mut(v);
        let age = (*word as u8).saturating_add(1);
        *word = (*word & 0xff00) | age as u16;
    } else {
        let age = var_age.get_unchecked_mut(v);
        *age = age.saturating_add(1);
    }
}

fn guide_initial_assignment(vars: &mut [bool], cl: &[i32], co: &[u32]) {
    let mut bucket_heads = vec![usize::MAX; vars.len()];
    let mut links = Vec::with_capacity(co.len() - 1);
    for (cid, bounds) in co.windows(2).enumerate() {
        let clause = &cl[bounds[0] as usize..bounds[1] as usize];
        let &last_lit = clause.iter().max_by_key(|&&lit| lit.abs()).unwrap();
        let v = (last_lit.abs() - 1) as usize;
        links.push((bucket_heads[v], last_lit > 0));
        bucket_heads[v] = cid;
    }

    // Each clause votes when its last variable is set, using phases already fixed.
    for (v, &head) in bucket_heads.iter().enumerate() {
        let mut votes = [0i64; 2];
        let mut cid = head;
        while cid != usize::MAX {
            let clause = &cl[co[cid] as usize..co[cid + 1] as usize];
            let (next, satisfying_phase) = links[cid];
            if clause.iter().all(|&lit| {
                let var = (lit.abs() - 1) as usize;
                var == v || vars[var] != (lit > 0)
            }) {
                votes[satisfying_phase as usize] += 1;
            }
            cid = next;
        }
        if votes[0] != votes[1] {
            vars[v] = votes[1] > votes[0];
        }
    }
}

/// Solves the SAT problem using SLS with Adaptive Phase Saving on Restarts.
/// Variables with higher appearance counts or polarity skew have a higher
/// probability of maintaining their phase (`best_vars`) during restarts.
pub fn solve(
    challenge: &Challenge,
    hp: &Option<Hyperparameters>,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
) -> Result<()> {
    let nv=challenge.num_variables;
    let mut degree=vec![0u32;nv];
    for orig in &challenge.clauses {for &l in orig {degree[(l.abs()-1)as usize]+=1;}}
    let mut ignored = false;
    if nv <= 8192 && degree.iter().all(|&d| d <= 255) {
        if (nv, challenge.clauses.len()) == (7500, 32002) {
            // Only a failed early diversion opts in. Run the vote with a new
            // RNG, order, cache and restart state after releasing the first run.
            let mut retry = false;
            solve_impl::<Byte13BreakCache,true,false,true>(challenge,hp,save_solution,None,false,&mut retry)?;
            if retry && super::fuel_remaining() > EARLY_ALTERNATE_MIN_FUEL {
                let checked = |s: &Solution| -> Result<()> {
                    if s.variables.len() != nv { return Ok(()); }
                    for clause in &challenge.clauses {
                        let mut sat = false;
                        for &l in clause {
                            let i = l.unsigned_abs() as usize;
                            if i == 0 || i > nv { return Ok(()); }
                            sat |= s.variables[i - 1] == (l > 0);
                        }
                        if !sat { return Ok(()); }
                    }
                    save_solution(s)
                };
                solve_impl::<Byte13BreakCache,true,false,true>(challenge,hp,&checked,None,true,&mut ignored)?;
            }
            Ok(())
        } else {
            solve_impl::<Byte13BreakCache,true,false,false>(challenge,hp,save_solution,None,false,&mut ignored)
        }
    } else {
        solve_impl::<SmallBreakCache,false,false,false>(challenge,hp,save_solution,None,false,&mut ignored)
    }
}
fn solve_impl<C:CacheOps,const COMPACT:bool,const WEIGHTED_RESCUE:bool,const PACKED_METADATA:bool>(
    challenge: &Challenge,
    hp: &Option<Hyperparameters>,
    save_solution: &dyn Fn(&Solution) -> Result<()>,
    resume: Option<RestartCheckpoint>,
    vote: bool,
    retry: &mut bool,
) -> Result<()> {
    let resumed = resume.is_some();
    let nv = challenge.num_variables;
    let target_track = (nv, challenge.clauses.len()) == (7500, 32002);
    let neutral_tabu = !WEIGHTED_RESCUE && target_track;
    let _ = save_solution(&Solution { variables: vec![false; nv] });
    let mut rng = SmallRng::seed_from_u64(u64::from_le_bytes(challenge.seed[..8].try_into().unwrap()));

    let mut p_cnt = vec![0u32; nv];
    let mut n_cnt = vec![0u32; nv];
    let mut compact_clauses = Vec::with_capacity(challenge.clauses.len());
    let mut compact_len = Vec::with_capacity(challenge.clauses.len());
    let mut total_lits = 0usize;

    for orig in &challenge.clauses {
        let (a, b, c) = (orig[0], orig[1], orig[2]);
        if a == -b || a == -c || b == -c { continue; }

        let mut lits = [0i32; 3];
        let mut len = 1usize;
        lits[0] = a;

        let va = (a.abs() - 1) as usize;
        if a > 0 { p_cnt[va] += 1; } else { n_cnt[va] += 1; }

        if b != a {
            lits[len] = b;
            len += 1;
            let vb = (b.abs() - 1) as usize;
            if b > 0 { p_cnt[vb] += 1; } else { n_cnt[vb] += 1; }
        }
        if c != a && c != b {
            lits[len] = c;
            len += 1;
            let vc = (c.abs() - 1) as usize;
            if c > 0 { p_cnt[vc] += 1; } else { n_cnt[vc] += 1; }
        }

        total_lits += len;
        compact_clauses.push(lits);
        compact_len.push(len as u8);
    }

    let nc = compact_clauses.len();

    let mut p_off = vec![0u32; nv + 1];
    let mut n_off = vec![0u32; nv + 1];
    for v in 0..nv {
        p_off[v + 1] = p_off[v] + p_cnt[v];
        n_off[v + 1] = n_off[v] + n_cnt[v];
    }
    let mut p_data = vec![0u32; p_off[nv] as usize];
    let mut n_data = vec![0u32; n_off[nv] as usize];

    let mut p_pos = p_off[..nv].to_vec();
    let mut n_pos = n_off[..nv].to_vec();
    let mut cl = Vec::with_capacity(total_lits);
    let mut co = Vec::with_capacity(nc + 1);
    co.push(0u32);
    for (ci, lits) in compact_clauses.iter().enumerate() {
        let ci_u32 = ci as u32;
        let len = compact_len[ci] as usize;
        for j in 0..len {
            let lit = lits[j];
            let v = (lit.abs() - 1) as usize;
            if lit > 0 {
                p_data[p_pos[v] as usize] = ci_u32;
                p_pos[v] += 1;
            } else {
                n_data[n_pos[v] as usize] = ci_u32;
                n_pos[v] += 1;
            }
        }
        cl.extend_from_slice(&lits[..len]);
        co.push(cl.len() as u32);
    }

    let density = nc as f64 / nv as f64;
    let max_fuel = hp.as_ref().and_then(|h| h.max_fuel_high).unwrap_or(250_000_000_000.0);

    let mut var_appearances: Vec<u16> = (0..nv)
        .map(|v| (p_cnt[v] + n_cnt[v]) as u16)
        .collect();

    let max_app = *var_appearances.iter().max().unwrap_or(&1) as f64;
    let base_keep_prob = if nv <= 20000 { 0.15 } else { 0.09 };
    
    let phase_save_threshold: Vec<u32> = (0..nv).map(|v| {
        let app = var_appearances[v] as f64;
        let np = p_cnt[v] as f64;
        let nn = n_cnt[v] as f64;
        let skew = if np + nn > 0.0 { (np - nn).abs() / (np + nn) } else { 0.0 };
        let prob = (base_keep_prob + 0.35 * (app / max_app) + 0.25 * skew).clamp(0.0, 0.90);
        (prob * 4294967295.0) as u32
    }).collect();

    // Only the exact COMPACT primary route packs these words. Raw degrees
    // are at most 255; phase-save probabilities above use the original counts.
    if PACKED_METADATA {
        for appearance in &mut var_appearances {
            *appearance <<= 8;
        }
    }

    let avg_clause_size = cl.len() as f64 / nc as f64;
    let difficulty_factor = density * avg_clause_size.sqrt();
    let scale_factor = if nv > 25000 { 1.5 } else { 1.0 };
    let base_fuel = (2000.0 + 100.0 * difficulty_factor) * (nv as f64).sqrt() * scale_factor;
    let flip_fuel = (200.0 + difficulty_factor) / scale_factor;
    let remaining = (max_fuel - base_fuel).max(0.0);
    let max_flips = if flip_fuel > 0.0 { (remaining / flip_fuel) as usize } else { 0 };

    let nad = 1.0;
    let random_threshold = if nv >= 30000 { 0.01 } else { 0.003 };

    let base_prob: f64 = 0.52;
    let max_random_prob: f64 = 0.9;
    let smoothing_factor: f64 = 0.8;

    let large_problem_scale = ((nv as f64 - 25000.0) / 35000.0).max(0.0).min(1.0);
    let base_interval = 60.0 - 30.0 * large_problem_scale;
    let min_interval = if large_problem_scale > 0.0 { 15.0 } else { 25.0 };
    let density_factor_ci = if density > 4.0 { 1.2 } else { 1.0 };
    let check_interval = (base_interval * density_factor_ci * (1.0 + (density / 3.0).ln().max(0.0))).max(min_interval) as usize;
    let variance_interval = 1000usize;

    let raw_restarts = if nv <= 12000 { 4usize } else if nv <= 40000 { 3usize } else { 2usize };
    let restart_attempts = raw_restarts
        .saturating_sub(if density > 5.0 { 1 } else { 0 })
        .max(1)
        .min(max_flips.max(1));

    let mut best_unsat = nc + 1;
    let mut record_limit=best_unsat.min(13);
    let mut best_vars = vec![false; nv];
    let mut vars = vec![false; nv];
    let mut num_good = vec![0u8; nc];
    let mut residual: Vec<u32> = Vec::with_capacity(nc);
    // The weighted selector uses break counts alone.
    let mut var_age = vec![0u8; if PACKED_METADATA || WEIGHTED_RESCUE { 0 } else { nv }];

    let mut order = ClauseOrder::new(&cl, &co);
    let mut all_off=Vec::with_capacity(nv+1);let mut p_bound=Vec::with_capacity(nv);
    let mut all_data=Vec::with_capacity(p_data.len()+n_data.len());all_off.push(0u32);
    for v in 0..nv {
        all_data.extend_from_slice(&p_data[p_off[v]as usize..p_off[v+1]as usize]);
        p_bound.push(all_data.len()as u32);
        all_data.extend_from_slice(&n_data[n_off[v]as usize..n_off[v+1]as usize]);
        all_off.push(all_data.len()as u32);
    }
    let all_data=super::donor_kernel::large_buffer::from_slice(&all_data);
    let mut giveup_latched = false;
    let mut giveup_abandon = false;
    let mut consumed_rounds = 0usize;
    let mut checkpoint: Option<RestartCheckpoint> = None;
    let start_attempt = if let Some(saved) = resume {
        rng = saved.rng;
        best_vars = saved.best_vars;
        best_unsat = saved.best_unsat;
        record_limit = best_unsat.min(13);
        order = saved.order;
        consumed_rounds = saved.consumed_rounds;
        giveup_latched = saved.giveup_latched;
        1
    } else { 0 };
    // Weighted rescue only resumes a first-segment checkpoint. That
    // segment is at least as long as any restart. If it passed 67.5M,
    // abandonment is already latched off. Otherwise every restart ends
    // before or at that deadline (budget exit precedes the latch check).
    // Only the primary and the vote need the batch minimum for latching.
    debug_assert!(!WEIGHTED_RESCUE || resumed);
    // The vote shares the packed engine but cannot schedule another restart.
    let use_progress_budget = target_track && COMPACT && max_fuel == 250_000_000_000.0;
    let use_long_segments = use_progress_budget && !vote && restart_attempts == 4;
    let long_primary = use_long_segments && !resumed && !WEIGHTED_RESCUE;
    let long_rescue = use_long_segments && resumed && WEIGHTED_RESCUE;
    // Size long segments from the 275B budget.
    let m275 = if long_primary || long_rescue {
        let remaining = (275_000_000_000.0 - base_fuel).max(0.0);
        if flip_fuel > 0.0 { (remaining / flip_fuel) as usize } else { 0 }
    } else { 0 };
    let (q, r) = (m275 / 4, m275 % 4);
    // mod.rs sets max_fuel_high to 250B for default hyperparameters.
    // use_progress_budget already requires an effective budget of 250B.
    let full_schedule = (long_primary || long_rescue) && hp.as_ref().map_or(true, |h| {
        h.base_prob.is_none()
            && h.max_prob.is_none()
            && h.check_interval.is_none()
            && h.stagnation_limit.is_none()
            && h.perturbation_flips.is_none()
            && h.max_fuel_low.is_none()
    });
    let max_flips = if full_schedule { m275 } else { max_flips };
    // Preserve the two-restart cap on custom long schedules.
    let attempts = if vote { 1 } else if long_rescue && !full_schedule { 3 } else { restart_attempts };
    for attempt in start_attempt..attempts {
        if super::budget_stop(){break;}
        if consumed_rounds >= max_flips { break; }
        let long_first = long_primary && attempt == 0;
        let extension_step = if long_first { q } else { (max_flips / restart_attempts).max(1) };
        let mut attempt_budget = if long_first {
            q + usize::from(r > 0)
        } else if long_rescue {
            q + usize::from(attempt < r)
        } else if restart_attempts == 1 {
            max_flips
        } else {
            max_flips / restart_attempts
                + if attempt < (max_flips % restart_attempts) { 1 } else { 0 }
        };
        attempt_budget = attempt_budget.min(max_flips - consumed_rounds);
        // Retain the half segment outside the full 275B schedule.
        if !full_schedule && target_track && resumed && attempt + 1 == restart_attempts {
            attempt_budget = (attempt_budget / 2).max(1);
        }
        // Check the third weighted restart at 5/8 on the full schedule.
        // Keep attempt_budget intact so pair eligibility never changes.
        let (tail_check, tail_limit) = if full_schedule && long_rescue && attempt + 1 == restart_attempts {
            let t = attempt_budget * 5 / 8;
            ((t / variance_interval) * variance_interval, 3usize)
        } else if WEIGHTED_RESCUE && resumed && !vote && use_progress_budget
            && !full_schedule && attempt + 1 == restart_attempts
        {
            ((attempt_budget / 2 / variance_interval) * variance_interval, 2usize)
        } else {
            (0, 2usize)
        };
        let mut tail_window_best = usize::MAX;
        let attempt_random_threshold = if attempt == 0 {
            random_threshold
        } else {
            (random_threshold * (1.0 + 0.45 * attempt as f64)).min(0.08)
        };
        let attempt_relax = if attempt == 0 {
            0.0
        } else {
            (0.06 * attempt as f64).min(0.18)
        };

        vars.fill(false);
        for v in 0..nv {
            let np = p_cnt[v] as usize;
            let nn = n_cnt[v] as usize;
            if nn == 0 && np > 0 { vars[v] = true; continue; }
            if np == 0 && nn > 0 { continue; }
            let vad = if nn > 0 { np as f64 / nn as f64 } else { nad + 1.0 };
            if vad <= nad {
                vars[v] = rng.gen_bool(attempt_random_threshold);
            } else {
                let bias_prob = (np as f64 + 0.25) / ((np + nn) as f64 + 1.2);
                let prob = (bias_prob * (1.0 - attempt_relax) + 0.5 * attempt_relax).clamp(0.0, 1.0);
                vars[v] = rng.gen_bool(prob);
            }
        }

        if attempt > 0 && best_unsat < nc {
            for v in 0..nv {
                if p_cnt[v] > 0 && n_cnt[v] > 0 && rng.gen::<u32>() < phase_save_threshold[v] {
                    vars[v] = best_vars[v];
                }
            }
        }


        // Apply only to the independent second run, after all original draws.
        if vote {
            guide_initial_assignment(&mut vars, &cl, &co);
        }
        num_good.fill(0);
        residual.clear();
        for i in 0..nc {
            let s = co[i] as usize;
            let e = co[i + 1] as usize;
            let mut ng = 0u8;
            for j in s..e {
                let l = cl[j];
                let v = (l.abs() - 1) as usize;
                if (l > 0 && vars[v]) || (l < 0 && !vars[v]) {
                    ng += 1;
                }
            }
            num_good[i] = ng;
            if ng == 0 {
                residual.push(i as u32);
            }
        }
        let mut unsat_count = residual.len();

        if unsat_count < best_unsat {
            best_unsat = unsat_count;
                        record_limit=best_unsat.min(13);
            best_vars.copy_from_slice(&vars);
        }
        if unsat_count == 0 {
            let _ = save_solution(&Solution { variables: vars });
            return Ok(());
        }

        let mut current_prob = base_prob;
        if PACKED_METADATA {
            for metadata in &mut var_appearances {
                *metadata &= 0xff00;
            }
        } else if !WEIGHTED_RESCUE {
            var_age.fill(0);
        }
        let mut rounds = 0usize;
        // Restarts and checkpoint resumes start with empty flip history.
        let mut last_var = usize::MAX;
        let mut last_neutral = false;
        let mut stagnation = 0usize;
        let mut max_unsat_window = unsat_count;
        let mut min_unsat_window = unsat_count;
        let mut extension_best = unsat_count;
        // The old loop checks control once before its periodic events. A kick
        // can change unsat at the same round without a second control check.
        // Batching must not accidentally observe that intermediate state.
        let mut observed_round = usize::MAX;
        let early_alternate = PACKED_METADATA && target_track && !resumed && attempt == 0
            && attempt_budget > EARLY_ALTERNATE_ROUND;
        let mut early_alternate_checked = false;
        let mut early_kick_min = usize::MAX;
        let mut window_best_unsat = usize::MAX;
        let mut windows_without_improvement = 0usize;
        let mut reduced_noise_at_best = false;
        let mut vote_extension = 0usize;

        let mut coin=ExactCoin::new(current_prob);
        let mut cache = C::new(nv, &cl, &co, &vars);
        let mut ranges=FlipRanges::new(&all_off,&p_bound,&vars);
        let mut pair_search=super::pairs::Pairs::new();
        let mut next_pair=65536usize;
        let mut joint_best = usize::MAX;
        let mut joint_since = 0usize;
        let mut joint_probes = 0usize;
        let mut next_check_interval = check_interval;
        let mut next_variance_interval = variance_interval;
        unsafe {
            // The control events occur before the flip at their exact
            // original round. Capacity-only boundaries do not trigger events.
            if rounds<attempt_budget && unsat_count>0{
                if check_interval==0{let _=rounds%check_interval;}
                if variance_interval==0{let _=rounds%variance_interval;}
            }
            let max_loss_per_flip=(0..nv).map(|v|(p_bound[v]-all_off[v]).max(all_off[v+1]-p_bound[v])as usize).max().unwrap_or(0);
            let capacity_batch_limit=(4096usize/max_loss_per_flip.max(1)).max(1).min(64);
            macro_rules! observe_original_round {
                ($exit:lifetime) => {
                    if observed_round != rounds {
                        if unsat_count == 0 { break $exit; }
                        extension_best = extension_best.min(unsat_count);
                        if early_alternate && !early_alternate_checked && rounds >= EARLY_ALTERNATE_ROUND {
                            early_alternate_checked = true;
                            if !giveup_latched && extension_best.min(early_kick_min) > 32
                                && rounds < attempt_budget && super::fuel_remaining() > EARLY_ALTERNATE_MIN_FUEL
                            {
                                // The majority arm has already run on this formula.
                                if vote { break $exit; }
                                if let Some(instance) = super::a140_cold_arm::prepare(challenge) {
                                    if let Some(solution) = super::a140_cold_arm::solve(challenge, &instance) {
                                        return save_solution(&solution);
                                    }
                                    if unsat_count < best_unsat {
                                        ranges.restore_variables(&all_off, &p_bound, &mut vars);
                                        best_vars.copy_from_slice(&vars);
                                    }
                                    *retry = use_progress_budget;
                                    let _ = save_solution(&Solution { variables: best_vars });
                                    return Ok(());
                                }
                            }
                        }
                        if rounds >= attempt_budget {
                            if resumed { break $exit; }
                            if vote {
                                // Keep the same 33.5M / 67.5M early checks. Continue
                                // the vote past a full segment only after real progress.
                                let limit = match vote_extension {
                                    0 => 8,
                                    1 => 4,
                                    2 => 2,
                                    _ => break $exit,
                                };
                                if extension_best > limit { break $exit; }
                                vote_extension += 1;
                            }
                            if !vote && ENABLE_RESCUE && attempt == 0 && checkpoint.is_none()
                                && extension_best <= 16 && consumed_rounds + rounds < max_flips {
                                let phase = if unsat_count < best_unsat {
                                    ranges.restore_variables(&all_off,&p_bound,&mut vars);
                                    vars.clone()
                                } else { best_vars.clone() };
                                checkpoint = Some(RestartCheckpoint {
                                    rng: rng.clone(), best_vars: phase,
                                    best_unsat: best_unsat.min(unsat_count), order: order.clone(),
                                    consumed_rounds: consumed_rounds + rounds, giveup_latched,
                                });
                            }
                            let remaining = max_flips - consumed_rounds - rounds;
                            if remaining == 0 || extension_best > 16 { break $exit; }
                            attempt_budget += extension_step.min(remaining);
                            extension_best = unsat_count;
                        }
                        if !giveup_latched {
                            if unsat_count <= 16 { giveup_latched = true; }
                            else if rounds >= 67_500_000 {
                                giveup_abandon = true;
                                break $exit;
                            }
                        }
                        observed_round = rounds;
                    }
                }
            }
            'attempt_search: loop{
                if !use_progress_budget && super::budget_stop(){break 'attempt_search;}
                observe_original_round!('attempt_search);
                // Every budget/deadline event is a batch boundary. Inside the
                // phase, only unsat minima and the monotone latch can change.
                let mut event_end=next_check_interval.min(next_variance_interval).min(attempt_budget);
                if !giveup_latched { event_end=event_end.min(67_500_000); }
                if super::PAIR_ON && rounds>=next_pair {
                    next_pair=rounds.saturating_add(65536);
                    if unsat_count>0 && unsat_count<=7 && rounds+1<event_end && super::fuel_remaining()>2_000_000_000 {
                        ranges.restore_variables(&all_off,&p_bound,&mut vars);
                        let mut bad:Vec<u32>=residual.iter().copied().filter(|&c|cache.good(c as usize)==0).collect();bad.sort_unstable();bad.dedup();assert_eq!(bad.len(),unsat_count);
                        if let Some(m)=pair_search.select::<false>(&cl,&co,&all_off,&all_data,&vars,&bad,best_unsat,|v|cache.breaks_of(v),||super::budget_stop()) {
                            let before=unsat_count;
                            apply_flip::<C,PACKED_METADATA,WEIGHTED_RESCUE>(m.first,&all_data,&mut ranges,&mut cache,&mut residual,&mut unsat_count,&mut var_appearances,&mut var_age);
                            if !WEIGHTED_RESCUE {
                                set_selector_age::<PACKED_METADATA>(m.first,1,&mut var_appearances,&mut var_age);
                            }
                            assert_eq!(unsat_count,before);assert!(cache.breaks_of(m.second)<m.second_make);
                            apply_flip::<C,PACKED_METADATA,WEIGHTED_RESCUE>(m.second,&all_data,&mut ranges,&mut cache,&mut residual,&mut unsat_count,&mut var_appearances,&mut var_age);
                            if !WEIGHTED_RESCUE {
                                set_selector_age::<PACKED_METADATA>(m.second,1,&mut var_appearances,&mut var_age);
                            }
                            let _:usize=rng.gen();let _:usize=rng.gen();rounds+=2;
                            pair_search.applied(unsat_count as i32-before as i32,m.expected_delta);
                            if neutral_tabu {
                                last_var = m.second;
                                last_neutral = false;
                            }
                            if !WEIGHTED_RESCUE {
                                extension_best=extension_best.min(unsat_count);
                                giveup_latched=true;
                            }
                            max_unsat_window=max_unsat_window.max(before);min_unsat_window=min_unsat_window.min(unsat_count);
                            if unsat_count<record_limit {best_unsat=unsat_count;record_limit=best_unsat.min(13);ranges.restore_variables(&all_off,&p_bound,&mut vars);best_vars.copy_from_slice(&vars);}
                            continue;
                        }
                    }
                    // Only the extended primary can probe, after strict pairs decline.
                    if full_schedule && long_first && checkpoint.is_some() && joint_probes < 120 {
                        // Both an observed record and a probe restart the quiet interval.
                        if best_unsat < joint_best {
                            joint_best = best_unsat;
                            joint_since = rounds;
                        } else if rounds.saturating_sub(joint_since) >= (1usize << 23)
                            && (1..=10).contains(&best_unsat) && (3..=32).contains(&unsat_count)
                            && event_end.min(next_pair).saturating_sub(rounds) >= 3
                            && super::fuel_remaining() > 2_000_000_000 && !super::budget_stop()
                        {
                            joint_since = rounds;
                            joint_probes += 1;
                            if let Some((root, helper)) = pick_late_joint(
                                rng.clone(), &residual, &cache, unsat_count,
                                &ranges, &mut vars, &cl, &co, &all_off, &p_bound, &all_data,
                            ) {
                                if super::budget_stop() { break 'attempt_search; }
                                for v in core::iter::once(root).chain(helper) {
                                    let before = unsat_count;
                                    let _: usize = rng.gen();
                                    apply_flip::<C,PACKED_METADATA,WEIGHTED_RESCUE>(
                                        v, &all_data, &mut ranges, &mut cache, &mut residual,
                                        &mut unsat_count, &mut var_appearances, &mut var_age,
                                    );
                                    set_selector_age::<PACKED_METADATA>(v, 1, &mut var_appearances, &mut var_age);
                                    rounds += 1;
                                    last_var = v;
                                    last_neutral = unsat_count == before;
                                    max_unsat_window = max_unsat_window.max(before).max(unsat_count);
                                    min_unsat_window = min_unsat_window.min(before).min(unsat_count);
                                    extension_best = extension_best.min(unsat_count);
                                    giveup_latched |= unsat_count <= 16;
                                    if unsat_count < record_limit {
                                        best_unsat = unsat_count;
                                        record_limit = best_unsat.min(13);
                                        ranges.restore_variables(&all_off, &p_bound, &mut vars);
                                        best_vars.copy_from_slice(&vars);
                                    }
                                    if unsat_count == 0 { break 'attempt_search; }
                                }
                                continue;
                            }
                        }
                    }
                }
                if super::PAIR_ON {event_end=event_end.min(next_pair);}
                let capacity_steps = if use_progress_budget && (resumed || early_alternate_checked) {
                    (4096usize / max_loss_per_flip.max(1)).clamp(1,128)
                } else { capacity_batch_limit };
                let steps=(event_end-rounds).min(capacity_steps);
                residual.reserve(steps*max_loss_per_flip);
                let batch_end=rounds+steps;
                // The variance window includes the incoming state, which
                // can be a kick result. Only ordinary post-flip counts may
                // update the extension minimum or latch during this batch.
                let mut batch_best = usize::MAX;
                if !WEIGHTED_RESCUE {
                    min_unsat_window = min_unsat_window.min(unsat_count);
                }
                // Events/kicks are outside this bounded main phase.
                // At most steps*max_loss_per_flip new IDs can be appended.
                let small=residual.len().checked_add(steps*max_loss_per_flip).map_or(false,|n|n<phase_div::LIMIT);
                if small{
                while (rounds<batch_end) & (unsat_count!=0){
                if unsat_count > max_unsat_window { max_unsat_window = unsat_count; }
                if WEIGHTED_RESCUE { min_unsat_window = min_unsat_window.min(unsat_count); }

                let rand_val = rng.gen::<usize>();
                // Positive exact unsat_count at main-loop entry proves
                // at least one live residual ID. Removing only satisfied IDs
                // cannot empty the list before a valid clause is selected.
                let cid = live_id_small(&mut residual, &cache, rand_val);


                let fold = COMPACT && PACKED_METADATA && neutral_tabu && residual.len() % 3 == 0;
                let (clen,vv) = order.pivot(cid,rand_val,fold);
            let v_idx=if COMPACT && PACKED_METADATA && neutral_tabu && clen==3 {
                let tabu0 = vv[0] == last_var;
                let tabu1 = vv[1] == last_var;
                let tabu2 = vv[2] == last_var;
                if last_neutral & (tabu0 | tabu1 | tabu2) {
                    let a=if tabu0{vv[1]}else{vv[0]};
                    let b=if tabu2{vv[1]}else{vv[2]};
                    choose_shape::<C,COMPACT,2>([a,b,0],2,&cache,&coin,&mut rng,&var_appearances,&var_age)
                } else {
                    choose_packed_three(vv,&cache,&coin,&mut rng,&var_appearances)
                }
            } else if neutral_tabu && last_neutral && clen>1 && vv[..clen].contains(&last_var) {
                let mut candidates = [0usize; 3];
                let mut candidate_count = 0usize;
                for &v in &vv[..clen] {
                    if v != last_var {
                        candidates[candidate_count] = v;
                        candidate_count += 1;
                    }
                }
                choose_shape::<C,COMPACT,0>(candidates,candidate_count,&cache,&coin,&mut rng,&var_appearances,&var_age)
            } else {
                if WEIGHTED_RESCUE {choose_weighted(vv,clen,&cache,&mut rng)} else {if clen==3{choose_shape::<C,COMPACT,3>(vv,clen,&cache,&coin,&mut rng,&var_appearances,&var_age)}else{choose_short::<C,COMPACT>(vv,clen,&cache,&coin,&mut rng,&var_appearances,&var_age)}}
            };
                // Selection is complete. The flip kernel never reads ages,
                // so the full clause need not stay live across its dispatch.
                if !WEIGHTED_RESCUE {
                    update_selector_ages::<PACKED_METADATA>(v_idx,vv,clen,&mut var_appearances,&mut var_age);
                }
                let before = unsat_count;
                apply_flip_main(
                    v_idx, &all_data, &mut ranges, &mut cache, &mut residual, &mut unsat_count,
                );
                if neutral_tabu {
                    last_var = v_idx;
                    last_neutral = unsat_count == before;
                }
                rounds += 1;
                if !WEIGHTED_RESCUE {
                    batch_best = batch_best.min(unsat_count);
                }
                if unsat_count < record_limit {
                    best_unsat = unsat_count;
                        record_limit=best_unsat.min(13);
                    ranges.restore_variables(&all_off,&p_bound,&mut vars);
                    best_vars.copy_from_slice(&vars);
                }

                }
                }else{
                while (rounds<batch_end) & (unsat_count!=0){
                if unsat_count > max_unsat_window { max_unsat_window = unsat_count; }
                if WEIGHTED_RESCUE { min_unsat_window = min_unsat_window.min(unsat_count); }

                let rand_val = rng.gen::<usize>();
                // Positive exact unsat_count at main-loop entry proves
                // at least one live residual ID. Removing only satisfied IDs
                // cannot empty the list before a valid clause is selected.
                let cid=loop{
                    let id=exact_div::rem(rand_val,residual.len());
                    let c=*residual.get_unchecked(id)as usize;
                    if cache.good(c)>0{
                        let last=residual.len()-1;let ptr=residual.as_mut_ptr();ptr.add(id).write(*ptr.add(last));residual.set_len(last);
                    }else{break c;}
                };


                let fold = COMPACT && PACKED_METADATA && neutral_tabu && residual.len() % 3 == 0;
                let (clen,vv) = order.pivot(cid,rand_val,fold);
            let v_idx=if COMPACT && PACKED_METADATA && neutral_tabu && clen==3 {
                let tabu0 = vv[0] == last_var;
                let tabu1 = vv[1] == last_var;
                let tabu2 = vv[2] == last_var;
                if last_neutral & (tabu0 | tabu1 | tabu2) {
                    let a=if tabu0{vv[1]}else{vv[0]};
                    let b=if tabu2{vv[1]}else{vv[2]};
                    choose_shape::<C,COMPACT,2>([a,b,0],2,&cache,&coin,&mut rng,&var_appearances,&var_age)
                } else {
                    choose_packed_three(vv,&cache,&coin,&mut rng,&var_appearances)
                }
            } else if neutral_tabu && last_neutral && clen>1 && vv[..clen].contains(&last_var) {
                let mut candidates = [0usize; 3];
                let mut candidate_count = 0usize;
                for &v in &vv[..clen] {
                    if v != last_var {
                        candidates[candidate_count] = v;
                        candidate_count += 1;
                    }
                }
                choose_shape::<C,COMPACT,0>(candidates,candidate_count,&cache,&coin,&mut rng,&var_appearances,&var_age)
            } else {
                if WEIGHTED_RESCUE {choose_weighted(vv,clen,&cache,&mut rng)} else {if clen==3{choose_shape::<C,COMPACT,3>(vv,clen,&cache,&coin,&mut rng,&var_appearances,&var_age)}else{choose_short::<C,COMPACT>(vv,clen,&cache,&coin,&mut rng,&var_appearances,&var_age)}}
            };
                // Selection is complete. The flip kernel never reads ages,
                // so the full clause need not stay live across its dispatch.
                if !WEIGHTED_RESCUE {
                    update_selector_ages::<PACKED_METADATA>(v_idx,vv,clen,&mut var_appearances,&mut var_age);
                }
                let before = unsat_count;
                apply_flip_main(
                    v_idx, &all_data, &mut ranges, &mut cache, &mut residual, &mut unsat_count,
                );
                if neutral_tabu {
                    last_var = v_idx;
                    last_neutral = unsat_count == before;
                }
                rounds += 1;
                if !WEIGHTED_RESCUE {
                    batch_best = batch_best.min(unsat_count);
                }
                if unsat_count < record_limit {
                    best_unsat = unsat_count;
                        record_limit=best_unsat.min(13);
                    ranges.restore_variables(&all_off,&p_bound,&mut vars);
                    best_vars.copy_from_slice(&vars);
                }

                }
                }
                // No control event reads these values inside an ordinary
                // batch. Merge even at capacity-only boundaries. An empty
                // batch contributes MAX and cannot trip the latch.
                if !WEIGHTED_RESCUE {
                    min_unsat_window = min_unsat_window.min(batch_best);
                    extension_best = extension_best.min(batch_best);
                    giveup_latched |= batch_best <= 16;
                }
                if unsat_count==0{break 'attempt_search;}
                if rounds<event_end{continue;}
                observe_original_round!('attempt_search);
                if unsat_count > max_unsat_window { max_unsat_window = unsat_count; }
                if unsat_count < min_unsat_window { min_unsat_window = unsat_count; }


                if rounds==next_check_interval{
                    next_check_interval=next_check_interval.checked_add(check_interval).unwrap_or(usize::MAX);


                    if unsat_count < best_unsat {
                        best_unsat = unsat_count;
                        record_limit=best_unsat.min(13);
                        ranges.restore_variables(&all_off,&p_bound,&mut vars);
                    best_vars.copy_from_slice(&vars);
                    }
                
                }
                if rounds==next_variance_interval{
                    // Packed T2 has degree <= 255. Poll the outer guard at
                    // this existing 1,000-flip boundary and every attempt entry.
                    if use_progress_budget && super::budget_stop() { break 'attempt_search; }
                    if WEIGHTED_RESCUE && tail_check >= TAIL_WINDOW {
                        // Ordinary and paired flips already feed this 1,000-round
                        // minimum. Start before the boundary kicks, discarding
                        // the preceding window and all previous restarts.
                        if rounds == tail_check - TAIL_WINDOW {
                            tail_window_best = unsat_count;
                        } else {
                            tail_window_best = tail_window_best.min(min_unsat_window);
                        }
                        if (rounds == tail_check && tail_window_best > tail_limit)
                            || rounds == tail_check + TAIL_WINDOW
                        {
                            break 'attempt_search;
                        }
                    }
                    next_variance_interval=next_variance_interval.checked_add(variance_interval).unwrap_or(usize::MAX);


                    let variance = max_unsat_window.saturating_sub(min_unsat_window);

                    if variance <= 2 {
                        stagnation += 1;
                        current_prob = (current_prob + 0.15).min(max_random_prob);
                    } else if variance <= 6 {
                        stagnation += 1;
                        current_prob = (current_prob + 0.05).min(max_random_prob);
                    } else if variance >= 20 {
                        stagnation = 0;
                        current_prob = base_prob;
                    } else {
                        stagnation = 0;
                        current_prob = current_prob * smoothing_factor + base_prob * (1.0 - smoothing_factor);
                    }

                    if stagnation >= 3 {
                        let kicks = if stagnation >= 6 { 8 } else { 4 };
                        for _ in 0..kicks {
                            if residual.is_empty() || unsat_count == 0 { break; }
                            let rid = exact_div::rem(rng.gen::<usize>(), residual.len());
                            let pcid = *residual.get_unchecked(rid) as usize;
                            if cache.good(pcid) > 0 {
                                residual.swap_remove(rid);
                                continue;
                            }
                            let pcs = 0usize;
                            let pce = order.len(pcid);
                            if pcs == pce { continue; }
                            let lit = order.lit(pcid, pcs + exact_div::clause_rem(rng.gen::<usize>(), pce - pcs));
                            let v = (lit.abs() - 1) as usize;

                            let before = unsat_count;
                            apply_flip::<C,PACKED_METADATA,WEIGHTED_RESCUE>(
                                v,
                                &all_data,&mut ranges,

                                &mut cache,
                                &mut residual,
                                &mut unsat_count,
                                &mut var_appearances,
                                &mut var_age,
                                
                            );
                            if WEIGHTED_RESCUE {
                                // A later kick at this same round can erase a near miss.
                                tail_window_best = tail_window_best.min(unsat_count);
                            }
                            if early_alternate && !early_alternate_checked {
                                early_kick_min = early_kick_min.min(unsat_count);
                            }
                            if neutral_tabu {
                                last_var = v;
                                last_neutral = unsat_count == before;
                            }
                        }
                        stagnation = 0;
                    }

                    let mut selection_prob = current_prob;
                    if vote {
                        if min_unsat_window < window_best_unsat {
                            window_best_unsat = min_unsat_window;
                            windows_without_improvement = 0;
                            reduced_noise_at_best = false;
                        } else {
                            windows_without_improvement += 1;
                            if !reduced_noise_at_best
                                && windows_without_improvement >= 8
                                && (1..=16).contains(&window_best_unsat)
                                && min_unsat_window <= window_best_unsat + 2
                                && variance >= 12
                            {
                                selection_prob = base_prob * 0.5;
                                reduced_noise_at_best = true;
                            }
                        }
                    }

                    coin=ExactCoin::new(selection_prob);
                    max_unsat_window = unsat_count;
                    min_unsat_window = unsat_count;
                
                }
                // The original post-kick terminal cleanup consumes this one
                // word but makes no further flip or RNG draw when already solved.
                if unsat_count==0{let _:usize=rng.gen();break;}
            }
        }

        consumed_rounds += rounds;
        if unsat_count < best_unsat {
            best_unsat = unsat_count;
                        record_limit=best_unsat.min(13);
            ranges.restore_variables(&all_off,&p_bound,&mut vars);
                    best_vars.copy_from_slice(&vars);
        }
        if unsat_count == 0 {
            ranges.restore_variables(&all_off,&p_bound,&mut vars);
            let _ = save_solution(&Solution { variables: vars });
            return Ok(());
        }
        if giveup_abandon { break; }
    }

    let mut majority_failed = false;
    if use_progress_budget && !vote && !resumed && giveup_abandon && checkpoint.is_none()
        && super::fuel_remaining() > EARLY_ALTERNATE_MIN_FUEL
    {
        // The earlier 33M gate returns immediately after trying this arm.
        // Here only failures that passed that gate but missed 16 at 67.5M
        // can run the cold arm. No previous cold trajectory is repeated.
        if let Some(instance) = super::a140_cold_arm::prepare(challenge) {
            if let Some(solution) = super::a140_cold_arm::solve(challenge, &instance) {
                return save_solution(&solution);
            }
            majority_failed = true;
        }
    }
    use super::super::repair;
    if target_track && (1..=repair::MAX_RESIDUAL).contains(&best_unsat)
        && !super::budget_stop()
        && repair::solve(&mut best_vars, &cl, &co, &all_off, &p_bound, &all_data)
    {
        return save_solution(&Solution { variables: best_vars });
    }
    if majority_failed { *retry = true; }
    let _ = save_solution(&Solution { variables: best_vars });
    if !super::budget_stop() && ENABLE_RESCUE && !resumed && best_unsat > 0 && best_unsat <= RESCUE_MAX_UNSAT {
        if let Some(saved) = checkpoint {
            let save_complete = |solution: &Solution| -> Result<()> {
                if solution.variables.len() == nv && challenge.clauses.iter().all(|clause| {
                    clause.iter().any(|&lit| solution.variables[(lit.abs()-1) as usize] == (lit>0))
                }) { save_solution(solution)?; }
                Ok(())
            };
            solve_impl::<C,COMPACT,true,false>(challenge,hp,&save_complete,Some(saved),false,retry)?;
        }
    }
    Ok(())
}

#[inline(always)]
unsafe fn update_selector_ages<const PACKED_METADATA:bool>(
    v_idx: usize, vv: [usize;3], clen: usize,
    metadata: &mut [u16], var_age: &mut [u8],
) {
    if PACKED_METADATA && clen==3 {
        // Every lane is distinct, even when the selector excludes a tabu
        // variable. The full clause still ages once, the chosen lane resets.
        let advance = |v:usize, word:u16| {
            let age=if v==v_idx { 1 } else { (word as u8).saturating_add(1) };
            (word&0xff00) | age as u16
        };
        let [a,b,c]=vv;
        let ma=*metadata.get_unchecked(a);
        let mb=*metadata.get_unchecked(b);
        let mc=*metadata.get_unchecked(c);
        *metadata.get_unchecked_mut(a)=advance(a,ma);
        *metadata.get_unchecked_mut(b)=advance(b,mb);
        *metadata.get_unchecked_mut(c)=advance(c,mc);
        return;
    }
    set_selector_age::<PACKED_METADATA>(v_idx,1,metadata,var_age);
    if clen==3 {
        let a=if vv[0]==v_idx{vv[1]}else{vv[0]};
        let b=if vv[2]==v_idx{vv[1]}else{vv[2]};
        increment_selector_age::<PACKED_METADATA>(a,metadata,var_age);
        increment_selector_age::<PACKED_METADATA>(b,metadata,var_age);
    } else if clen==2 {
        let a=if vv[0]==v_idx{vv[1]}else{vv[0]};
        increment_selector_age::<PACKED_METADATA>(a,metadata,var_age);
    }
}

#[inline(always)]
unsafe fn apply_flip_main<C:CacheOps>(
    v_idx: usize,
    all_data:&[u32],
    ranges:&mut FlipRanges,
    cache: &mut C,
    residual: &mut Vec<u32>,
    unsat_count: &mut usize,
) {
    let (is,ie,ds,de)=ranges.flip(v_idx);
    let ia=all_data;let da=all_data;

    let gains=cache.gain_many(ia.get_unchecked(is..ie),v_idx);
    // Main-flip capacity is proven once per bounded phase batch.
    let old_len=residual.len();
    let appended=cache.lose_many(da.get_unchecked(ds..de),v_idx,residual.as_mut_ptr().add(old_len));
    residual.set_len(old_len+appended);
    cache.set_break(v_idx,gains);
    *unsat_count=*unsat_count+appended-gains as usize;
}

#[inline(always)]
unsafe fn selector_penalty(v:usize,var_appearances:&[u16],var_age:&[u8])->i32 {
    // Only the packed primary specialization passes an empty age slice.
    let metadata = *var_appearances.get_unchecked(v);
    let (appearance, age) = if var_age.is_empty() {
        (metadata >> 8, metadata as u8)
    } else {
        (metadata, *var_age.get_unchecked(v))
    };
    appearance as i32 - (((age as usize) / 2).min(50) as i32)
}

#[inline(always)]
unsafe fn choose_shape<C:CacheOps,const COMPACT:bool,const LENGTH:usize>(vv:[usize;3],length:usize,cache:&C,coin:&ExactCoin,rng:&mut SmallRng,var_appearances:&[u16],var_age:&[u8])->usize{
 let clen=if LENGTH==0{length}else{LENGTH};
            let b0=cache.breaks_of(vv[0]);
            let b1=if clen>1{cache.breaks_of(vv[1])}else{1};
            let b2=if clen>2{cache.breaks_of(vv[2])}else{1};
            let zero_mask=((b0==0)as usize)|(((b1==0)as usize)<<1)|(((b2==0)as usize)<<2);
            let chosen_result=if zero_mask!=0 {
                if zero_mask&1!=0{vv[0]}else if zero_mask&2!=0{vv[1]}else{vv[2]}
            }else if b0==1{let _:u64=rng.gen();vv[0]}else if coin.draw(rng){vv[0]}
            else if COMPACT && clen>1 && b1==1{vv[1]}
            else if COMPACT && clen>2 && b2==1{vv[2]}else{
                // COMPACT is selected only when every raw degree<=255. Then
                // 1000*(one count) dominates the full [-50,255] penalty range.
                if COMPACT {
                let mut selected=vv[0];
                let mut min_sad=b0;
                let mut penalty=selector_penalty(vv[0],var_appearances,var_age);
                if clen>1 && min_sad>1 {
                    let p=selector_penalty(vv[1],var_appearances,var_age);
                    if b1<min_sad || p<penalty {selected=vv[1];min_sad=b1.min(min_sad);penalty=p;}
                }
                if clen>2 && min_sad>1 {
                    let p=selector_penalty(vv[2],var_appearances,var_age);
                    if b2<min_sad || p<penalty {selected=vv[2];min_sad=b2.min(min_sad);penalty=p;}
                }
                selected
                }else{
let mut selected=vv[0];
                let mut min_sad=b0;
                let mut min_weight=(b0)*1000+(*var_appearances.get_unchecked(vv[0]) as usize)-(((*var_age.get_unchecked(vv[0]) as usize)/2).min(50));
                if clen>1 && min_sad>1 {
                    let sad=b1.min(min_sad);
                    let weight=(sad)*1000+(*var_appearances.get_unchecked(vv[1]) as usize)-(((*var_age.get_unchecked(vv[1]) as usize)/2).min(50));
                    if weight<min_weight {selected=vv[1];min_sad=sad;min_weight=weight;}
                }
                if clen>2 && min_sad>1 {
                    let sad=b2.min(min_sad);
                    let weight=(sad)*1000+(*var_appearances.get_unchecked(vv[2]) as usize)-(((*var_age.get_unchecked(vv[2]) as usize)/2).min(50));
                    if weight<min_weight {selected=vv[2];min_sad=sad;min_weight=weight;}
                }
                selected
                }
            };


 chosen_result
}
#[inline(always)]
unsafe fn choose_packed_three<C: CacheOps>(vv: [usize; 3], cache: &C, coin: &ExactCoin, rng: &mut SmallRng, meta: &[u16]) -> usize {
    let [v0, v1, v2] = vv;
    let b0 = cache.breaks_of(v0);
    let b1 = cache.breaks_of(v1);
    let b2 = cache.breaks_of(v2);

    // The earliest zero wins without consuming RNG.
    if (b0 == 0) | (b1 == 0) | (b2 == 0) {
        let later = if b1 == 0 { v1 } else { v2 };
        return if b0 == 0 { v0 } else { later };
    }

    // Every nonzero triple consumes exactly one word, even when b0 == 1.
    let keep0 = coin.draw(rng) | (b0 == 1);
    let penalty = |v: usize| -> i32 {
        let m = unsafe { *meta.get_unchecked(v) };
        (m >> 8) as i32 - (((m as u8) >> 1).min(50) as i32)
    };
    let p0 = penalty(v0);
    let p1 = penalty(v1);
    let p2 = penalty(v2);

    // A lower penalty can replace a larger break. Track the minimum separately.
    let take1 = (b1 < b0) | (p1 < p0);
    let selected01 = if take1 { v1 } else { v0 };
    let penalty01 = if take1 { p1 } else { p0 };
    let min01 = b0.min(b1);

    // A break of one wins by strict improvement and blocks later replacements.
    let take2 = (min01 > 1) & ((b2 < min01) | (p2 < penalty01));
    let selected = if take2 { v2 } else { selected01 };
    if keep0 { v0 } else { selected }
}

// The weighted restart draws a u32 only when all three breaks are positive.
// For total d in 21..=1653 let m=ceil(2^44/d), r=q*d+s, e=m*d-2^44.
// Then low44(r*m) = s*m + q*e, since q*e < 2^32 < m. Consecutive
// residues differ by more than 2*2^32. The two integer thresholds below
// therefore classify the original r%d exactly after shifting by 32.
const fn positive_cuts() -> [u64;4096] {
    const W:[u64;16]=[2535,551,233,127,80,55,41,30,24,19,16,13,11,9,8,7];
    let mut out=[0u64;4096];
    let mut i=0usize;
    while i<4096 {
        let (a,b,c)=(i>>8,(i>>4)&15,i&15);
        if a!=0 && b!=0 && c!=0 {
            let total=W[a]+W[b]+W[c];
            let m=((1u64<<44)+total-1)/total;
            let lo=(W[a]*m)>>32;
            let hi=((W[a]+W[b])*m)>>32;
            out[i]=m|(lo<<40)|(hi<<52);
        }
        i+=1;
    }
    out
}
static POSITIVE_CUTS:[u64;4096]=positive_cuts();

#[inline(always)]
fn weighted_rank(a:usize,b:usize,c:usize,word:u32) -> usize {
    let key=(a.min(15)<<8)|(b.min(15)<<4)|c.min(15);
    let packed=POSITIVE_CUTS[key];
    let m=packed&((1u64<<40)-1);
    let r=(m.wrapping_mul(word as u64)>>32)&4095;
    (r>=((packed>>40)&4095)) as usize+(r>=(packed>>52)) as usize
}

#[inline(always)]
unsafe fn choose_weighted<C: CacheOps>(
    vv: [usize; 3],
    clen: usize,
    cache: &C,
    rng: &mut SmallRng,
) -> usize {
 // Development: positive break values select by probability, not hard ranking.
 if clen<=1{return vv[0];}
 let b0=cache.breaks_of(vv[0]);
 let b1=cache.breaks_of(vv[1]);
 let b2=if clen>2{cache.breaks_of(vv[2])}else{1};
 if (b0==0)|(b1==0)|(b2==0) {
   return if b0==0{vv[0]}else if b1==0{vv[1]}else{vv[2]};
 }
 let word=rng.gen::<u32>();
 if clen==3{
   let slot=weighted_rank(b0,b1,b2,word);
   if slot==0{vv[0]}else if slot==1{vv[1]}else{vv[2]}
 }else{
   const W:[u32;16]=[2535,551,233,127,80,55,41,30,24,19,16,13,11,9,8,7];
   let w0=W[b0.min(15)];let w1=W[b1.min(15)];
   if word%(w0+w1)<w0{vv[0]}else{vv[1]}
 }
}

#[cold]#[inline(never)]
unsafe fn choose_short<C:CacheOps,const COMPACT:bool>(vv:[usize;3],length:usize,cache:&C,coin:&ExactCoin,rng:&mut SmallRng,var_appearances:&[u16],var_age:&[u8])->usize{
 choose_shape::<C,COMPACT,0>(vv,length,cache,coin,rng,var_appearances,var_age)
}







}
mod a140_cold_arm {
// tekinon_v2 / c001_a140, copyright 2026 tilk. Adapted from TIG monorepo
// f2868750acecfa2bcf01161ff7d586640d3dbd6e, satisfiability/tekinon_v2/mod.rs.
// Retains the official T2 majority initializer, short-clause preprocessing,
// exact unsatisfied list, polynomial break weights and progress gates.
// This route caps the single arm and polls the existing outer Fuel guard.
use rand::{rngs::SmallRng, Rng, SeedableRng};
use tig_challenges::satisfiability::{Challenge, Solution};

const MAX_FLIPS: u64 = 1 << 27;
const FUEL_CHECK_INTERVAL: u64 = 1 << 16;
const GIVEUP: [(u64, usize, u64, usize); 5] = [
    (1 << 21, usize::MAX, 0, 0),
    (1 << 23, 27, 1 << 21, 47),
    (1 << 24, 24, 1 << 23, 32),
    (1 << 25, 8, 0, 0),
    (1 << 26, 6, 0, 0),
];

pub(super) struct Inst {
    nv: usize,
    nvx: usize,
    nc: usize,
    lits: Vec<u32>,
    deg: Vec<u32>,
    off: Vec<u32>,
    occ: Vec<u32>,
}

pub(super) fn prepare(ch: &Challenge) -> Option<Inst> {
    let nv = ch.num_variables;
    let m = ch.clauses.len();
    let mut lits = vec![0u32; 3 * m + 3];
    let mut special: Vec<usize> = Vec::new();
    let mut nc = 0usize;
    for (i, literals) in ch.clauses.iter().enumerate() {
        let &[a, b, d] = literals.as_slice() else { return None; };
        if [a, b, d].iter().any(|lit| !(1..=nv).contains(&(lit.unsigned_abs() as usize))) {
            return None;
        }
        let ea = (((a.abs() - 1) as u32) << 1) | (a > 0) as u32;
        let eb = (((b.abs() - 1) as u32) << 1) | (b > 0) as u32;
        let ed = (((d.abs() - 1) as u32) << 1) | (d > 0) as u32;
        lits[3 * nc..3 * nc + 3].copy_from_slice(&[ea, eb, ed]);
        let same = ((ea >> 1) == (eb >> 1)) | ((ea >> 1) == (ed >> 1)) | ((eb >> 1) == (ed >> 1));
        nc += (!same) as usize;
        if same { special.push(i); }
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
    // The local-search arm uses a u8 counter for each variable. Count both
    // polarities in the normalized formula, including any padding variables.
    if deg.chunks_exact(2).any(|counts| counts[0] + counts[1] > u32::from(u8::MAX)) {
        return None;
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
    Some(Inst { nv, nvx, nc, lits, deg, off, occ })
}

#[inline(always)]
unsafe fn g<T: Copy>(v: &[T], i: usize) -> T { *v.get_unchecked(i) }
#[inline(always)]
unsafe fn gm<T>(v: &mut [T], i: usize) -> &mut T { v.get_unchecked_mut(i) }

#[inline(always)]
fn range(r: u32, n: usize) -> usize { ((r as u64 * n as u64) >> 32) as usize }

const SENT: u32 = 0x40 << 24;

trait Count: Copy {
    fn of(v: u32) -> Self;
    fn get(self) -> usize;
    fn inc(&mut self, v: u32);
    fn dec(&mut self, v: u32);
}

impl Count for u8 {
    #[inline(always)]
    fn of(v: u32) -> u8 { v as u8 }
    #[inline(always)]
    fn get(self) -> usize { self as usize }
    #[inline(always)]
    fn inc(&mut self, v: u32) { *self += v as u8; }
    #[inline(always)]
    fn dec(&mut self, v: u32) { *self -= v as u8; }
}

fn sls<B: Count>(inst: &Inst, x: &mut [u8], rng: &mut SmallRng) -> bool {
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
    for b in 0..63 { wt[b] = ((1u64 << 22) as f64 * (1.0 + b as f64).powf(-2.2)).max(1.0) as u32; }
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
        let mut minlen = usize::MAX;
        let mut best = [usize::MAX; 64];
        let mut gi = 0;
        loop {
            if super::budget_stop() { break; }
            let gate = GIVEUP.get(gi);
            let seg = MAX_FLIPS.min(gate.map_or(u64::MAX, |g| g.0)).min(flips + FUEL_CHECK_INTERVAL);
            while (len > 0) & (flips < seg) {
                *csp.add(nc) = SENT;
                let r = rng.gen::<u64>();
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
            if (len == 0) | (flips >= MAX_FLIPS) { break; }
            if let Some(&(_, lim, f1, lim1)) = gate.filter(|g| g.0 == flips) {
                best[flips.trailing_zeros() as usize] = minlen;
                if minlen > lim && (f1 == 0 || best[f1.trailing_zeros() as usize] > lim1) { break; }
                gi += 1;
            }
        }
    }
    len == 0
}

pub(super) fn solve(challenge: &Challenge, inst: &Inst) -> Option<Solution> {
    let seed = u64::from_le_bytes(challenge.seed[..8].try_into().unwrap());
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut x = vec![0u8; inst.nvx];
    for (v, state) in x[..inst.nv].iter_mut().enumerate() {
        let negative = inst.deg[2 * v];
        let positive = inst.deg[2 * v + 1];
        *state = u8::from(if positive == negative { rng.gen() } else { positive > negative });
    }
    if !sls::<u8>(inst, &mut x, &mut rng) { return None; }
    let variables: Vec<_> = x[..inst.nv].iter().map(|&value| value == 1).collect();
    let verified = challenge.clauses.iter().all(|clause| clause.iter().any(|&lit| {
        variables[(lit.abs() - 1) as usize] == (lit > 0)
    }));
    verified.then_some(Solution { variables })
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

// mod.rs guarantees 5001 <= n <= 7500 for Track2. Skipping tautologies may lower density.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SolverRoute {
    Track2,
    Track4,
    Fallback,
}

fn select_route(density: f64) -> SolverRoute {
    if density >= 4.25 {
        SolverRoute::Track2
    } else if density < 4.18 {
        SolverRoute::Track4
    } else {
        SolverRoute::Fallback
    }
}

pub fn solve_challenge(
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
    let density = nc as f64 / nv as f64;
    let route = select_route(density);

    if route == SolverRoute::Track2 {
        return track2::solve(challenge, &hp, save_solution);
    }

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
        SolverRoute::Track2 => {
            unreachable!("Track2 returns before the shared index build")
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
 super::fuel::remaining()<=1_000_000_000
}}

mod pairs {
// Bounded exact two-flip lookahead through a critical original clause.
// No learned formula, incremental weight system, or main-search replacement.
#[derive(Default,serde::Serialize)]
pub struct Stats {pub events:u64,pub local_min_events:u64,pub candidate_pairs:u64,pub literal_work:u64,pub opportunities:u64,pub applied:u64,pub total_residual_decrease:u64,pub budget_exits:u64}
pub struct Pairs {last_best:usize,pub stats:Stats}
#[derive(Clone,Copy,Debug)]
pub struct Move {pub first:usize,pub second:usize,pub expected_delta:i32,pub second_make:usize}
fn var<const E:bool>(l:i32)->usize{if E{(l>>1)as usize}else{l.unsigned_abs()as usize-1}}
fn truth<const E:bool>(l:i32,x:&[bool])->bool{x[var::<E>(l)]==if E{l&1==1}else{l>0}}
impl Pairs {
 pub fn new()->Self{Self{last_best:usize::MAX,stats:Stats::default()}}
 pub fn select<const E:bool>(&mut self,cl:&[i32],co:&[u32],off:&[u32],occ:&[u32],x:&[bool],bad:&[u32],best:usize,breaks:impl Fn(usize)->usize,mut stop:impl FnMut()->bool)->Option<Move>{
  self.stats.events+=1;let stalled=best>=self.last_best;self.last_best=best;
  if !stalled||bad.is_empty()||bad.len()>7||stop(){return None}
  let mut active:Vec<(usize,usize)>=Vec::with_capacity(21);
  for &cid in bad {for &l in &cl[co[cid as usize]as usize..co[cid as usize+1]as usize]{
   let v=var::<E>(l);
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
    for &l in c{if truth::<E>(l,x){true_count+=1;sole=var::<E>(l)}}
    if true_count!=1||sole!=w{continue}
    for &l in c {
     let v=var::<E>(l);
     if active.iter().any(|p|p.0==v)||breaks(v)!=0||seen.contains(&(v,w)){continue}
     if seen.len()>=64{break 'search}seen.push((v,w));self.stats.candidate_pairs+=1;
     let mut delta=0i32;
     for &j in &occ[off[w]as usize..off[w+1]as usize] {
      let d=&cl[co[j as usize]as usize..co[j as usize+1]as usize];work+=2*d.len()as u64;
      if work>100000||stop(){self.stats.budget_exits+=1;break 'search}
      let before=d.iter().any(|&q|truth::<E>(q,x));
      let after=d.iter().any(|&q|{let u=var::<E>(q);truth::<E>(q,x)^(u==v||u==w)});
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

// a130 state adapters: counts are either four 2-bit counters per byte or one byte per clause.
#[inline(always)] pub fn good<const P:bool>(g:&[u8],c:usize)->u8{if P{(g[c>>2]>>((c&3)*2))&3}else{g[c]}}
#[inline(always)] fn set_good<const P:bool>(g:&mut[u8],c:usize,v:u8){assert!(v<=3);if P{let sh=(c&3)*2;g[c>>2]=(g[c>>2]&!(3<<sh))|(v<<sh)}else{g[c]=v}}
pub fn break_count<const P:bool>(v:usize,x:&[bool],g:&[u8],off:&[u32],bound:&[u32],occ:&[u32])->usize{
 let (s,e)=if x[v]{(off[v],bound[v])}else{(bound[v],off[v+1])};occ[s as usize..e as usize].iter().filter(|&&c|good::<P>(g,c as usize)==1).count()
}
pub fn flip_packed(v:usize,x:&mut[bool],g:&mut[u8],off:&[u32],bound:&[u32],occ:&[u32],bad:&mut Vec<u32>,age:&mut[u8]){
 let (is,ie,ds,de)=if x[v]{(bound[v],off[v+1],off[v],bound[v])}else{(off[v],bound[v],bound[v],off[v+1])};
 for &c in &occ[is as usize..ie as usize]{let k=good::<true>(g,c as usize);set_good::<true>(g,c as usize,k+1);}
 for &c in &occ[ds as usize..de as usize]{let k=good::<true>(g,c as usize);assert!(k>0);set_good::<true>(g,c as usize,k-1);if k==1{bad.push(c)}}
 x[v]=!x[v];age[v]=1;
}
pub fn flip_exact(v:usize,x:&mut[bool],g:&mut[u8],off:&[u32],bound:&[u32],occ:&[u32],bad:&mut Vec<u32>,pos:&mut[u32]){
 let (is,ie,ds,de)=if x[v]{(bound[v],off[v+1],off[v],bound[v])}else{(off[v],bound[v],bound[v],off[v+1])};
 for &c in &occ[is as usize..ie as usize]{let k=g[c as usize];g[c as usize]+=1;if k==0{let p=pos[c as usize]as usize;let last=*bad.last().unwrap();bad.swap_remove(p);if p<bad.len(){pos[last as usize]=p as u32}pos[c as usize]=u32::MAX;}}
 for &c in &occ[ds as usize..de as usize]{let k=g[c as usize];assert!(k>0);g[c as usize]-=1;if k==1{pos[c as usize]=bad.len()as u32;bad.push(c)}}
 x[v]=!x[v];
}

}
pub(crate) const PAIR_ON:bool=true;
#[inline(always)] pub(crate) fn fuel_remaining()->u64{unsafe{super::fuel::remaining()}}
