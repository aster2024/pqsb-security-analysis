#ifndef LOGC
#define LOGC 16
#endif
struct Cache {
 struct alignas(32) Cell {__m128i tag;I n;};
 Cell f[1<<LOGC]{};
};
thread_local Cache *cachep;
struct Memo {
 Cache::Cell *p;
 __m128i sig;
 // 8 slots of 16 bits, last holds cap/b. Used for exact subproblems with r <= 2.
 inline bool query(Vec *x,int m,int r,I&res){
   if(pc(m)>7) return false;
   auto pack=_mm512_maskz_compress_epi32(m|HIGH,(__m512i)x[0]);
   if(r==1){
     Vec v=x[1]+64;
     if((nz(v&~127)&(m|HIGH)))return false;
     pack=_mm512_or_si512(pack,_mm512_slli_epi32(_mm512_maskz_compress_epi32(m|HIGH,(__m512i)v),8));
   }else{
     Vec v=x[1]+8,w=x[2]+8;
     if(nz(((v|w)&~15)|(x[0]&~127))&(m|HIGH))return false;
     pack=_mm512_or_si512(pack,_mm512_slli_epi32(_mm512_maskz_compress_epi32(m|HIGH,(__m512i)(v+(w<<4))),7));
     pack=_mm512_or_si512(pack,_mm512_set1_epi32(32768));
   }
   sig=_mm256_castsi256_si128(_mm512_cvtepi32_epi16(pack));
   // The top bit distinguishes r=1 and r=2.
   U a=_mm_cvtsi128_si64(sig),b=_mm_extract_epi64(sig,1);
   auto key=(a*0x9e3779b97f4a7c15ULL+b*0xd1342543de82ef95ULL);
   p=&cachep->f[key>>(64-LOGC)];
   if(!_mm_test_all_zeros(_mm_xor_si128(p->tag,sig),_mm_set1_epi32(-1)))return false;
   res=p->n;return true;
 }
 I save(I n){p->tag=sig;p->n=n;return n;}
};
