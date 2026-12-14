// g++ -std=c++17 -O3 -march=native -fopenmp count_cert.cpp -o count_cert
// Integer certificate for schedule AllBlCllllf, joins 422 and cap 1.
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <omp.h>
#include <immintrin.h>
#include <vector>
#ifdef NDEBUG
#error "Checks are required, do not define NDEBUG"
#endif
using namespace std;
using I = int64_t;
using U = uint64_t;
using Wide = __int128;
using Bits = unsigned __int128;
static_assert(sizeof(int)==4);
constexpr int ALL=(1<<11)-1, RHS=15, HIGH=1<<RHS, TOP=124;
constexpr I V113=10518987769612830LL;
constexpr I GOAL=3847388748260598LL;
constexpr I MIN_MASS=450000000LL;
struct Clock {
    chrono::steady_clock::time_point start=chrono::steady_clock::now();
    double elapsed()const{return chrono::duration<double>(chrono::steady_clock::now()-start).count();}
};
inline I checked(Wide a){assert(a>=0 && a<=INT64_MAX);return I(a);}
inline I plus_count(I a,I b){
    I res;
    if(__builtin_add_overflow(a,b,&res))abort();
    return res;
}
inline int pc(int a){return __builtin_popcount((unsigned)a);}
inline int idx(int a){assert(a);return __builtin_ctz((unsigned)a);}
inline int low(int a){return a&-a;}
inline bool one(int nonzero){return !(nonzero&(nonzero-1));}
I chooseN[TOP+12][12];
void init_choose(){
    chooseN[0][0]=1;
    for(int i=1;i<=TOP+11;i++){
        chooseN[i][0]=1;
        for(int j=1;j<=11;j++)chooseN[i][j]=plus_count(chooseN[i-1][j],chooseN[i-1][j-1]);
    }
}

// Rank enumeration uses no sorted positions, gaps or linear systems.
I volume(int n){
    I a=0,b=0,c=0;
    for(int x=0;x<n-1;x++)for(int y=0;y<n-2;y++)for(int z=0;z<n-9;z++){
        int t=x-y+z-2;a+=0<=t && t<n;
    }
    for(int x=0;x<n-4;x++)for(int y=0;y<n-8;y++){
        int t=abs(y-x-1)-3;b+=0<=t && t<n-3;
    }
    for(int x=0;x<n-6;x++)for(int y=0;y<n-7;y++){
        int t=abs(y-x-1)-4;c+=0<=t && t<n-5;
    }
    I v=checked(Wide(a)*b*c*(n-10));
    printf("N=%d factors=%ld,%ld,%ld,%d V=%ld\n",n,a,b,c,n-10,v);
    if(n==113)assert(v==V113);
    return v;
}

// Each row encodes a.g=b for the 11 nonnegative gaps.  Bits in a mask
// mark the three tag positions among the eleven sorted values.
struct Mat {
    int8_t a[3][11],b[3];
    uint32_t key;
    bool same_left(const Mat &other)const{return !memcmp(a,other.a,sizeof(a));}
    bool operator<(const Mat& o)const{
        if(key!=o.key)return key<o.key;
        return lexicographical_compare(b,b+3,o.b,o.b+3);
    }
    bool feasible_row(int i,int j,int k)const{
        int h=i*b[0]+j*b[1]+k*b[2];
        if(h==0)return true;
        for(int l=10;l>=0;--l)if((i*a[0][l]+j*a[1][l]+k*a[2][l])*h>0)return true;
        return false;
    }
    void row(int r,int plus,int minus,int target){
        assert(-127<=target && target<=127 && !(plus&minus));
        b[r]=target;
        int x=0;
        for(int k=10;k>=0;k--){
            x+=((plus>>k)&1)-((minus>>k)&1);
            a[r][k]=x;
        }
    }
};
vector<Mat> source[2048];
void enumerate(){
    int p[11];iota(p,p+11,0);
    do{
        int h[11],l[11]={};
        for(int i=0;i<11;i++){
            h[i]=1<<p[i];
            for(int j=i+1;j<11;j++)l[i]+=p[j]<p[i];
        }
        Mat x{};
        x.row(0,h[1]|h[9],h[0]|h[2],2+l[0]+l[2]-l[1]-l[9]);
        if(!x.feasible_row(1,0,0))continue;
        int rb=p[3]<p[5]?1:2,rc=3-rb;
        int lo=p[6]<p[7]?6:7,hi=13-lo;
        x.row(rc,h[hi],h[lo]|h[5],4+(lo==6?1:-1)+l[5]+l[lo]-l[hi]);
        if(!x.feasible_row(0,rc==1,rc==2))continue;
        for(int s:{-1,1}){
            if(s==1 && p[8]<p[4])continue;
            int u=s==1?4:8,v=12-u;
            x.row(rb,h[v],h[3]|h[u],3+s+l[3]+l[u]-l[v]);
            if(!x.feasible_row(0,rb==1,rb==2))continue;
            bool ok=true;
            for(int j=-1;j<=1 && ok;j++)for(int k=-1;k<=1;k++){
                if((j||k)&&!x.feasible_row(1,j,k)){ok=false;break;}
            }
            if(!ok||!x.feasible_row(0,1,1)||!x.feasible_row(0,1,-1))continue;
            uint32_t code=0;
            for(int z:{p[0],p[2],min(p[1],p[9]),max(p[1],p[9]),
                       p[rb==1?v:hi],p[rb==1?u:lo],p[rb==1?hi:v],p[rb==1?lo:u]})
                code=code*16+z;
            x.key=code;
            source[h[0]|h[3]|h[5]].push_back(x);
        }
    }while(next_permutation(p,p+11));
    I systems=0,blocks=0;
    for(auto &g:source)if(!g.empty()){
        sort(g.begin(),g.end());
        systems+=g.size();
        for(size_t i=0;i<g.size();i++){
            if(!i||g[i-1].key!=g[i].key){blocks++;continue;}
            assert(g[i-1].same_left(g[i])&&g[i-1]<g[i]);
        }
    }
    printf("systems=%ld blocks=%ld\n",systems,blocks);fflush(stdout);
}

// SIMD only packs independent signed integers. Every stored row is
// bounded, so each add, subtract or multiply-subtract fits int32_t.
using Vec = int __attribute__((vector_size(64)));
inline int pos(Vec x){return _mm512_cmpgt_epi32_mask((__m512i)x,_mm512_setzero_si512());}
inline int neg(Vec x){return _mm512_cmpgt_epi32_mask(_mm512_setzero_si512(),(__m512i)x);}
inline int nz(Vec x){return _mm512_cmpneq_epi32_mask((__m512i)x,_mm512_setzero_si512());}
inline Vec maskv(int m){return (Vec)_mm512_maskz_set1_epi32(m,-1);}
inline Vec absvec(Vec x){return (Vec)_mm512_abs_epi32((__m512i)x);}
inline void bounded(Vec x){assert(!pos(absvec(x)-32767));}
inline int norm(Vec x){
    // Used only in row reduction, where each input has L1 norm <=44.
    __m128i a=_mm512_cvtsepi32_epi8((__m512i)x);
    a=_mm_sad_epu8(_mm_abs_epi8(a),_mm_setzero_si128());
    return _mm_extract_epi16(a,0)+_mm_extract_epi16(a,4);
}

// K(w,c) counts nonnegative vectors of total cost <=c. The table key
// includes the full sorted weight multiset. Hash collisions just recompute.
struct Coins {
    static constexpr int LOG=16;
    struct Entry {Bits key=0;I f[TOP+1];};
    Entry *tab=new Entry[1<<LOG];
    ~Coins(){delete[] tab;}
    I get(Vec weights,int mask,int cap){
        if(cap<0)return 0;
        if(!mask)return 1;
        assert(cap<=TOP);
        if(one(mask))return cap/weights[idx(mask)]+1;
        int sorted[11],n=0;
        while(mask){
            int v=weights[idx(mask)];mask&=mask-1;
            assert(1<=v && v<=TOP);
            int i=n++;
            while(i && sorted[i-1]>v){sorted[i]=sorted[i-1];i--;}
            sorted[i]=v;
        }
        Bits key=0;
        for(int i=0;i<n;i++)key=key*128+sorted[i];
        U h=(U(key)^U(key>>64))*0x9e3779b97f4a7c15ULL;
        Entry &e=tab[h>>(64-LOG)];
        if(e.key!=key){
            e.key=key;
            fill(e.f,e.f+TOP+1,1);
            // Every intermediate value is <= chooseN[TOP+11][11].
            for(int i=0;i<n;i++)for(int t=sorted[i];t<=TOP;t++)e.f[t]+=e.f[t-sorted[i]];
        }
        return e.f[cap];
    }
};
thread_local Coins coin;
struct Policy {int shift,limit;};
constexpr Policy EXACT{0,0}, TIGHT{1,500}, FAST{4,5000};

// x[0] is the weight/budget row. Other rows are equalities.
// Only columns in m are variables. An exact call keeps all inequalities.
struct System {
    Vec x[7];
    int m;
    void fix(int r,int j,int value){
        m^=1<<j;
        for(int i=0;i<=r;i++){
            int y=x[i][RHS]-x[i][j]*value;
            assert(abs(y)<=32767);x[i][RHS]=y;
        }
    }
    void eliminate(int &r,int row,int p){
        int j=idx(p);
        Vec v=x[row];
        if(v[j]<0)v=-v;
        assert(v[j]==1 && one(p));
        x[row]=x[r--];m^=p;
        v&=maskv(m|HIGH);
        assert(!(pos(v)&m));
        for(int k=0;k<=r;k++){
            x[k]-=v*x[k][j];
            bounded(x[k]);
        }
        assert(x[0][RHS]<=TOP);
    }
    // When sum_{k in support} z_k=b, subtract multiples of that equation
    // to obtain one more unit pivot. A negative constant can be relaxed.
    bool extra_pivot(int &r,int row,int support,int allowed){
        Vec t=x[row];if(t[RHS]<0)t=-t;
        if(nz(t-1)&support)return false;
        int outside=m^support;
        for(int i=1;i<=r;i++)if(i!=row){
            Vec v=x[i];
            for(int sign=0;sign<2;sign++,v=-v){
                int p=pos(v)&outside;
                if(!p||!one(p)||v[idx(p)]!=1)continue;
                int f=v[idx(support)];
                for(int q=support&(support-1);q;q&=q-1)f=max(f,v[idx(q)]);
                if(!f)continue;
                int b=v[RHS]-f*t[RHS];
                if(b < -allowed || b>x[0][RHS] || x[0][RHS]-b*x[0][idx(p)]>TOP)continue;
                x[i]=(v-t*f)&maskv(m|HIGH);
                bounded(x[i]);eliminate(r,i,p);
                return true;
            }
        }
        return false;
    }
    // Pick independent columns over F_2. Assigning all other columns
    // determines these uniquely over Q, even if there are additional rows.
    I project(int r,int limit)const{
        int odd[7],cover=0,support[6],rhs[6],n=0;
        for(int i=1;i<=r;i++){
            Vec v=x[i];
            int p=pos(v)&m,q=neg(v)&m;
            if(!p||!q){
                cover|=p|q;support[n]=p|q;rhs[n++]=abs(v[RHS]);
            }
            odd[i]=nz(v&1)&m;
        }
        int remaining=m;
        for(int i=1;i<=r;i++){
            int candidates=odd[i];
            if(!candidates)continue;
            int mask=candidates&~cover,j=low(candidates);
            if(mask){
                j=low(mask);
                for(int q=mask&(mask-1);q;q&=q-1)if(x[0][idx(q)]<x[0][idx(j)])j=low(q);
            }
            assert(remaining&j);remaining^=j;
            for(int k=i+1;k<=r;k++)if(odd[k]&j)odd[k]^=candidates;
        }
        I prod=coin.get(x[0],remaining&~cover,x[0][RHS]);
        if(prod>limit)return -1;
        for(int i=0;i<n;i++){
            int s=pc(remaining&support[i]);if(!s)continue;
            if(rhs[i]>TOP)return -1;
            I mult=chooseN[rhs[i]+s][s];
            if(mult>limit)return -1;
            prod*=mult;
            if(prod>limit)return -1;
            remaining&=~support[i];
        }
        return prod;
    }
    // Sum a single same-sign equation first. Give the other columns
    // the largest possible residual budget, if the bound is small.
    I last(int i,int support,int limit)const{
        int b=abs(x[i][RHS]),cap=x[0][RHS],free=m^support;
        if(b>TOP)return -1;
        Vec a=absvec(x[i]);
        int j=idx(support),k=j;
        for(int q=support&(support-1);q;q&=q-1){
            int l=idx(q);
            if(x[0][l]*a[j]<x[0][j]*a[l])j=l;
            if(x[0][l]*a[k]>x[0][k]*a[l])k=l;
        }
        int lo=(b*x[0][j]+a[j]-1)/a[j],hi=b*x[0][k]/a[k];
        if(lo>cap)return 0;
        int n=pc(support);
        I mult;
        if(!(nz(a-1)&support))mult=chooseN[b+n-1][n-1];
        else {
            int active=support&~pos(a-b);
            mult=coin.get(a,active,b)-coin.get(a,active,b-1);
        }
        if(!mult)return 0;
        if(!free && hi<=cap)return mult;
        I upper=checked(Wide(mult)*coin.get(x[0],free,cap-lo));
        if(lo==hi||upper<=limit)return upper;
        return -1;
    }
    I solve(int r,const Policy pol){
        for(;;){
            int cap=x[0][RHS];if(cap<0)return 0;
            m&=~pos(x[0]-cap);
            if(!r)return coin.get(x[0],m,cap);
            int row=0,pm=0,nm=0,score=INT_MAX,mode=0;
            int candidate=0,pivot=0,gain=0;
            for(int i=1;i<=r;i++){
                Vec v=x[i];int p=pos(v)&m,q=neg(v)&m;
                if(v[RHS]<0||(v[RHS]==0&&pc(q)<pc(p))){v=-v;swap(p,q);}
                int b=v[RHS];
                if(!p){
                    if(b)return 0;
                    m&=~q;x[i]=x[r--];row=0;break;
                }
                if(!q&&!b){m&=~p;x[i]=x[r--];row=0;break;}
                if(one(p)){
                    int j=idx(p),a=v[j];
                    if(!q){
                        if(b%a||b/a>cap/x[0][j])return 0;
                        x[i]=x[r--];fix(r,j,b/a);row=0;break;
                    }
                    if(a==1){
                        if(pc(q)<score){score=pc(q);row=i;pm=p;mode=1;}
                        continue;
                    }
                }
                if(mode==1)continue;
                if(!q){
                    int t=100+min(b,100)*10+pc(p);
                    if(t<score){score=t;row=i;pm=p;mode=2;}
                }else{
                    if(pol.shift && one(q) && v[idx(q)]==-1 &&
                       b<=pol.shift+2*max(0,pc(p)-2) && cap+b*x[0][idx(q)]<=TOP){
                        int t=pc(p)*6-b;
                        if(pc(p)==1&&b>2)t=0;
                        if(t>gain){candidate=i;pivot=q;gain=t;}
                    }
                    int t=700+pc(p)*pc(q)+pc(p)+pc(q);
                    if(t<score){score=t;row=i;pm=p;nm=q;mode=3;}
                }
            }
            if(!row)continue;
            if(mode==1){eliminate(r,row,pm);continue;}
            if(candidate){eliminate(r,candidate,pivot);continue;}
            if(mode==2){
                if(r==1){
                    I u=last(row,pm,pol.limit);
                    if(u>=0)return u;
                }else{
                    if(pol.limit){
                        I u=project(r,pol.limit);if(u>=0)return u;
                    }
                    if(extra_pivot(r,row,pm,pol.shift))continue;
                }
                // A positive sum bounds every variable in its support.
                int j=idx(pm),best=-1;
                for(int q=pm;q;q&=q-1){
                    int k=idx(q),s=8*abs(x[row][k]);
                    for(int h=1;h<=r;h++)s+=(x[h][k]!=0);
                    if(s>best){best=s;j=k;}
                }
                int end=min(abs(x[row][RHS])/abs(x[row][j]),cap/x[0][j]);
                m^=1<<j;
                I ans=0;
                for(int d=0;d<=end;d++){
                    System a=*this;
                    ans=plus_count(ans,a.solve(r,pol));
                    if(d<end)for(int k=0;k<=r;k++){
                        x[k][RHS]-=x[k][j];assert(abs(x[k][RHS])<=32767);
                    }
                }
                return ans;
            }
            // Mixed signs. Split into z_i >= z_j and z_i < z_j.
            int i=idx(pm),j=idx(nm),bestcost=INT_MAX;
            for(int p=pm;p;p&=p-1)for(int q=nm;q;q&=q-1){
                int a=idx(p),b=idx(q),cost=4*abs(x[row][a]+x[row][b]);
                for(int k=1;k<=r;k++)
                    cost+=abs(x[k][a]+x[k][b])-abs(x[k][a])-abs(x[k][b]);
                if(cost<bestcost){bestcost=cost;i=a;j=b;}
            }
            System a=*this;
            for(int k=0;k<=r;k++){
                int s=x[k][i]+x[k][j],b=x[k][RHS]-x[k][j];
                assert(abs(s)<=32767 && abs(b)<=32767);
                a.x[k][j]=s;x[k][RHS]=b;x[k][i]=s;
            }
            I left=a.solve(r,pol);
            return plus_count(left,solve(r,pol));
        }
    }
};

I single_count(const Mat& f,int cap){
    System t{};t.m=ALL;t.x[0]=-maskv(ALL);t.x[0][RHS]=cap;
    for(int i=0;i<3;i++){
        for(int j=0;j<11;j++)t.x[i+1][j]=f.a[i][j];
        t.x[i+1][RHS]=f.b[i];
    }
    for(bool changed=true;changed;){
        changed=false;
        for(int i=1;i<=3;i++){
            Vec best=t.x[i];int size=norm(best&maskv(ALL));
            for(int j=1;j<=3;j++)if(j!=i)for(int s:{-1,1}){
                Vec v=t.x[i]+t.x[j]*s;int z=norm(v&maskv(ALL));
                if(z<size){size=z;best=v;changed=true;}
            }
            bounded(best);t.x[i]=best;
        }
    }
    return t.solve(3,EXACT);
}

struct Block {
    Vec row[3]{},rhs[3]{};
    int start=0,n=0;
};
struct Group {
    int tag=0,part=0;
    I all=0,kept=0,raw=0,expected_pairs=0;
    size_t offset=0;
    vector<Block> blocks;
    vector<I> mass;
    vector<Bits> incidence;
    I work()const{return I(mass.size())*(I(mass.size())-1)/2;}
    I pairs()const{return I(blocks.size())*(I(blocks.size())-1)/2;}
};
struct SmallExpected {I total,unique,ordered;};
constexpr SmallExpected small_ref[3]={{2916,1,470384},{35640,25,4683910},{244530,237,30140838}};
vector<array<int,11>> samples;
void gaps(int i,int remain,array<int,11> g){
    if(i==11){samples.push_back(g);return;}
    for(int x=0;x<=remain;x++){g[i]=x;gaps(i+1,remain-x,g);}
}
int size128(Bits a){return __builtin_popcountll(U(a))+__builtin_popcountll(U(a>>64));}
Bits incidence(const Mat& f){
    Bits result=0;
    for(int k=0;k<int(samples.size());k++){
        bool ok=true;
        for(int u=0;u<3 && ok;u++){
            int sum=0;for(int j=0;j<11;j++)sum+=samples[k][j]*f.a[u][j];
            ok=sum==f.b[u];
        }
        if(ok)result|=Bits(1)<<k;
    }
    return result;
}
vector<Group> build(int n,I threshold,I total){
    const bool small=n!=113;
    samples.clear();
    if(small){gaps(0,n-11,{});assert(samples.size()<=128);}
    vector<Mat*> all;
    for(auto &g:source)for(auto &f:g)all.push_back(&f);
    vector<I> ways(all.size());
    vector<Bits> points(small?all.size():0);
    #pragma omp parallel for schedule(dynamic,128)
    for(int k=0;k<int(all.size());k++){
        I count=single_count(*all[k],n-11);
        ways[k]=count;
        if(small){
            points[k]=incidence(*all[k]);assert(size128(points[k])==count);
        }
    }
    vector<Group> groups;
    int id=0;
    I unique=0,coll=0,kept=0,raw=0,full=0,nb=0,ns=0,np=0;
    for(int tag=0;tag<2048;tag++)if(!source[tag].empty()){
        groups.emplace_back();
        Group& g=groups.back();
        g.tag=tag;
        uint32_t prev=0;
        for(const Mat &f:source[tag]){
            int k=id++;
            I v=ways[k];
            g.all=plus_count(g.all,v);
            if(v<threshold)continue;
            if(g.blocks.empty()||f.key!=prev){
                prev=f.key;
                g.blocks.emplace_back();
                Block& b=g.blocks.back();b.start=g.mass.size();
                for(int i=0;i<3;i++)for(int j=0;j<11;j++)b.row[i][j]=f.a[i][j];
            }
            Block &b=g.blocks.back();
            assert(b.n<16);
            for(int i=0;i<3;i++)b.rhs[i][b.n]=f.b[i];
            b.n++;
            g.kept=plus_count(g.kept,v);
            g.mass.push_back(v);
            if(small)g.incidence.push_back(points[k]);
        }
        if(small){
            vector<int> freq(samples.size());
            for(Bits m:g.incidence)for(int i=0;i<int(samples.size());i++)freq[i]+=(m>>i)&1;
            for(I r:freq){unique+=r==1;g.expected_pairs+=r*(r-1)/2;}
            coll+=2*g.expected_pairs;
        }
        raw+=g.work();np+=g.pairs();nb+=g.blocks.size();ns+=g.mass.size();
        full=plus_count(full,g.all);kept=plus_count(kept,g.kept);
    }
    assert(id==int(all.size()) && full==total);
    printf("full=%ld kept=%ld removed=%ld systems_kept=%ld blocks_kept=%ld block_pairs=%ld system_pairs=%ld\n",
           full,kept,full-kept,ns,nb,np,raw);
    if(small){
        auto expect=small_ref[n-11];
        assert(full==expect.total&&unique==expect.unique&&coll==expect.ordered);
        printf("Direct gaps N=%d unique=%ld ordered_pairs=%ld\n",n,unique,coll);
    }
    fflush(stdout);
    return groups;
}

// Six linear equations share their coefficient rows for an entire pair
// of blocks. Row operations keep left and right RHS contributions separate.
struct Batch {
    Vec row[7],a[7],b[7];
    int r=6,l,h;
    int valid[16];
    bool screen(Vec y,Vec x,int sign){
        if(sign<0){y=-y;x=-x;}
        bool any=false;
        for(int i=0;i<l;i++)if(valid[i]){
            valid[i]&=~neg(x+y[i]);
            any|=valid[i]!=0;
        }
        return any;
    }
    bool test(Vec v,Vec y,Vec x){
        if(!pos(v)&&!screen(y,x,-1))return false;
        if(!neg(v)&&!screen(y,x,1))return false;
        return true;
    }
    bool reduce(const Block& A,const Block& B){
        l=A.n;h=B.n;
        for(int i=0;i<l;i++)valid[i]=(1<<h)-1;
        int size[7];
        for(int i=1;i<=6;i++){
            int j=(i-1)%3;
            row[i]=(i<=3?A:B).row[j];
            size[i]=norm(row[i]);
            a[i]=i<=3?A.rhs[j]:Vec{};
            b[i]=i<=3?Vec{}:B.rhs[j];
        }
        for(bool changed=true;changed;){
            changed=false;
            for(int i=1;i<=r;i++){
                int m=size[i],other=0,s=0;
                for(int j=1;j<=r;j++)if(i!=j&&size[j]<2*m){
                    int sum=norm(row[i]+row[j]),diff=norm(row[i]-row[j]);
                    if(min(sum,diff)<m){other=j;s=sum<diff?1:-1;m=min(sum,diff);}
                }
                if(other){
                    changed=true;
                    row[i]+=row[other]*s;
                    a[i]+=a[other]*s;b[i]+=b[other]*s;
                    assert(!pos((absvec(a[i])|absvec(b[i]))-16383));
                    size[i]=m;
                    if(!test(row[i],a[i],b[i]))return false;
                    if(!m){
                        row[i]=row[r];a[i]=a[r];b[i]=b[r];size[i]=size[r];--r;--i;
                    }
                }
            }
        }
        for(int i=1;i<=r;i++)for(int j=1;j<i;j++){
            if(!test(row[i]+row[j],a[i]+a[j],b[i]+b[j]))return false;
            if(!test(row[i]-row[j],a[i]-a[j],b[i]-b[j]))return false;
        }
        return true;
    }
    // 'small' checks exact intersections against explicit gap sets.
    // 'audit' compares every retained RHS pair in the selected blocks with
    // exact recursion, including RHS pairs rejected by reduction.
    template<bool small,bool audit>
    I evaluate(const Block& A,const Block& B,const Group& g,I *loss,int cap,I& checked_pairs){
        bool ok=reduce(A,B);
        if(!ok&&!audit)return 0;
        System t{};t.m=ALL;t.x[0]=-maskv(ALL);t.x[0][RHS]=cap;
        if(ok)for(int k=1;k<=r;k++)t.x[k]=row[k];
        const Policy policy=small?EXACT:(r==6?FAST:TIGHT);
        I total=0;
        for(int i=0;i<l;i++){
            int available=ok?valid[i]:0;
            for(int q=audit?(1<<h)-1:available;q;q&=q-1){
                int j=idx(q),u=A.start+i,v=B.start+j;
                I z=0;
                if(available&(1<<j)){
                    System s=t;
                    for(int k=1;k<=r;k++)s.x[k][RHS]=a[k][i]+b[k][j];
                    z=s.solve(r,policy);
                    if(!small)z=min(z,min(g.mass[u],g.mass[v]));
                }
                if(small){
                    assert(z==size128(g.incidence[u]&g.incidence[v]));
                }
                if(audit){
                    System w{};w.m=ALL;w.x[0]=-maskv(ALL);w.x[0][RHS]=cap;
                    for(int k=0;k<3;k++){
                        w.x[k+1]=A.row[k];w.x[k+1][RHS]=A.rhs[k][i];
                        w.x[k+4]=B.row[k];w.x[k+4][RHS]=B.rhs[k][j];
                    }
                    I exact=w.solve(6,EXACT);
                    assert(exact<=z);
                }
                checked_pairs++;
                total=plus_count(total,z);
                loss[u]=plus_count(loss[u],z);loss[v]=plus_count(loss[v],z);
            }
        }
        return total;
    }
};

struct Job {int group,first,last;};
struct Subtotal {I pairs=0,tests=0,upper=0;};
struct Cert {
    I masks=0,full=0,kept=0,blockpairs=0,tests=0,upper=0,exclusive=0,lower=0;
    void add(const Cert& o){
        masks+=o.masks;blockpairs+=o.blockpairs;tests+=o.tests;
        full=plus_count(full,o.full);kept=plus_count(kept,o.kept);upper=plus_count(upper,o.upper);
        exclusive=plus_count(exclusive,o.exclusive);lower=plus_count(lower,o.lower);
    }
    void print(const char* kind,int i)const{
        printf("%s %d %ld %ld %ld %ld %ld %ld %ld %ld\n",kind,i,masks,full,kept,blockpairs,tests,upper,exclusive,lower);
    }
};
void assign_parts(vector<Group>& groups,int parts){
    vector<int> order(groups.size());iota(order.begin(),order.end(),0);
    sort(order.begin(),order.end(),[&](int a,int b){
        I x=groups[a].work(),y=groups[b].work();
        return x!=y?x>y:a<b;
    });
    vector<I> load(parts);
    for(int i:order){
        auto &g=groups[i];
        g.part=min_element(load.begin(),load.end())-load.begin();
        load[g.part]+=g.work();
    }
}
U mix(U v){
    v^=v>>30;v*=0xbf58476d1ce4e5b9ULL;
    v^=v>>27;v*=0x94d049bb133111ebULL;
    return v^(v>>31);
}
template<bool small,bool audit>
Cert calculate(vector<Group>& groups,int n,int part,int parts,int stride){
    Clock tm;
    assign_parts(groups,parts);
    vector<Job> jobs;
    size_t slots=0;
    I expected=0;
    for(int k=0;k<int(groups.size());k++){
        Group &g=groups[k];if(g.part!=part)continue;
        g.offset=slots;slots+=g.mass.size();
        expected+=g.pairs();
        for(int i=1;i<int(g.blocks.size());i+=4)jobs.push_back({k,i,min(i+4,int(g.blocks.size()))});
    }
    const int threads=omp_get_max_threads();
    vector<vector<I>> losses(threads,vector<I>(slots));
    vector<vector<Subtotal>> subtotals(threads,vector<Subtotal>(groups.size()));
    printf("start part=%d/%d scheduled=%ld stride=%d jobs=%zu\n",part,parts,expected,stride,jobs.size());
    fflush(stdout);
    int progress=0;
    #pragma omp parallel for schedule(dynamic,1)
    for(int z=0;z<int(jobs.size());z++){
        int tid=omp_get_thread_num();
        auto [k,lo,hi]=jobs[z];
        auto &g=groups[k];
        auto &s=subtotals[tid][k];
        I* loss=losses[tid].data()+g.offset;
        for(int i=lo;i<hi;i++){
            int begin=stride==1?0:mix((U(g.tag)<<32)+i+104729)%stride;
            for(int j=begin;j<i;j+=stride){
                Batch b;
                I u=b.evaluate<small,audit>(g.blocks[i],g.blocks[j],g,loss,n-11,s.tests);
                ++s.pairs;s.upper=plus_count(s.upper,u);
            }
        }
        if(stride==1&&!small){
            int value;
            #pragma omp atomic capture
            value=++progress;
            if(value%2000==0){
                printf("progress part=%d jobs=%d/%zu elapsed=%.3f\n",part,value,jobs.size(),tm.elapsed());fflush(stdout);
            }
        }
    }
    Cert out;
    for(int k=0;k<int(groups.size());k++){
        auto &g=groups[k];if(g.part!=part)continue;
        Cert local;
        local.masks=1;local.full=g.all;local.kept=g.kept;
        for(const auto &st:subtotals){
            local.blockpairs+=st[k].pairs;local.tests+=st[k].tests;
            local.upper=plus_count(local.upper,st[k].upper);
        }
        if(stride==1)assert(local.blockpairs==g.pairs());
        if(small)assert(local.upper==g.expected_pairs);
        I sum=0;
        for(int i=0;i<int(g.mass.size());i++){
            I y=0;
            for(const auto& loss:losses)y=plus_count(y,loss[g.offset+i]);
            sum=plus_count(sum,y);
            local.exclusive=plus_count(local.exclusive,max(I(0),g.mass[i]-y));
        }
        assert(Wide(sum)==Wide(2)*local.upper);
        local.lower=max(I(0),local.exclusive-(local.full-local.kept));
        if(stride==1&&!small)local.print("MASK",g.tag);
        out.add(local);
    }
    printf("work part=%d elapsed=%.3f\n",part,tm.elapsed());
    if(stride!=1){
        printf("DIAGNOSTIC tested_blocks=%ld tested_rhs=%ld pair_upper=%ld projected_seconds=%.2f\n",
               out.blockpairs,out.tests,out.upper,tm.elapsed()*expected/max(I(1),out.blockpairs));
    }else out.print("PART",part);
    fflush(stdout);
    return out;
}
int integer(const char* s){
    char *end;long v=strtol(s,&end,10);assert(*s&&!*end&&v>=0&&v<=1000000000);return int(v);
}
int main(int argc,char**argv){
    if(argc<2){
        fprintf(stderr,"use --part K P, --small, --probe STEP or --audit STEP\n");return 2;
    }
    omp_set_dynamic(0);
    omp_set_num_threads(min(4,omp_get_max_threads()));
    Clock all;
    printf("threads=%d\n",omp_get_max_threads());
    init_choose();enumerate();
    printf("generated %.3f\n",all.elapsed());
    if(!strcmp(argv[1],"--small")){
        for(int n=11;n<=13;n++){
            auto groups=build(n,1,volume(n));
            auto c=calculate<true,false>(groups,n,0,1,1);
            assert(2*c.upper==small_ref[n-11].ordered);
            printf("PASS N=%d small gap sets and exact pair intersections\n",n);
        }
    }else{
        const bool probe=!strcmp(argv[1],"--probe"),audit=!strcmp(argv[1],"--audit");
        int stride=1,part=0,parts=1;
        if(probe||audit){
            assert(argc==3);stride=integer(argv[2]);assert(stride>1);
        }else{
            assert(!strcmp(argv[1],"--part")&&argc==4);
            part=integer(argv[2]);parts=integer(argv[3]);assert(parts>0&&parts<=154&&part<parts);
        }
        auto groups=build(113,MIN_MASS,volume(113));
        printf("prepared %.3f\n",all.elapsed());fflush(stdout);
        if(audit)calculate<false,true>(groups,113,part,parts,stride);
        else{
            auto c=calculate<false,false>(groups,113,part,parts,stride);
            if(parts==1&&stride==1)assert(c.full==V113&&c.lower>=GOAL);
        }
    }
    printf("DONE seconds=%.3f\n",all.elapsed());
}

