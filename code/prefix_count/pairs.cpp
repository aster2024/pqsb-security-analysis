#define SKIP_MAIN
#include "prepare.cpp"
#include "contain.hpp"
#include <cstdlib>
#include <string>
using namespace std;
constexpr U stamp=82741391;
struct Item {I mass;int id,rank;};
struct Cost {
    I loss[4]{};
    vector<Item> list;
    void add(int j,int r,I v,I own){
        loss[r]=plus_count(loss[r],v);
        if(r==1||v*Wide(3000)>=own)list.push_back({v,j,r});
    }
};
struct Work {
    vector<Cost>w;
    I checks=0,solveN[4]{},positive[4]{},skip[4]{},keep[4]{},bh[4]{};
    Cache *pure=nullptr,*relax=nullptr,*ref=nullptr;
    void init(int n){w.resize(n);}
    void clear(){delete pure;delete relax;delete ref;cachep=nullptr;}
};
struct Sweep {
    int m,n,cap;
    vector<int> ids;
    vector<I> vol;
    vector<Bundle> g;
    vector<Bits> pts;
    void setup(int mask,int N){
        n=N;cap=n-11;m=mask;
        uint32_t key=0;I total=0;
        for(int i=0;i<(int)source[m].size();i++){
            auto&f=source[m][i];I v=masses[m][i];total+=v;
            if(v<(n==113?MIN_MASS:1))continue;
            if(n<113)pts.push_back(incidence(f));
            if(g.empty()||f.key!=key){
                key=f.key;Block&b=g.emplace_back().b;b.start=ids.size();
                for(int i=0;i<3;i++)for(int j=0;j<11;j++)b.row[i][j]=f.a[i][j];
            }
            auto&b=g.back().b;assert(b.n<16);
            for(int i=0;i<3;i++)b.rhs[i][b.n]=f.b[i];
            b.n++;ids.push_back(i);vol.push_back(v);
        }
        for(auto&v:g)v.setup(source[m][ids[v.b.start]],m);
    }
    void graph(){
        // Directed by owner to keep writes separate. Rejected pairs need never act as witnesses.
        #pragma omp parallel for schedule(dynamic,2)
        for(int a=0;a<int(g.size());a++){
            auto&A=g[a];
            for(int b=0;b<(int)g.size();b++)if(b!=a){
                Basis f(A,g[b]);if(f.rank==3)continue;
                Batch t;if(!t.reduce(A.b,g[b].b))continue;
                A.lower[f.rank].push_back(b);
            }
        }
    }
    void eval(int a,int b,Work&s,Policy pol,bool audit){
        auto&A=g[a].b;auto&B=g[b].b;
        s.checks++;
        Batch t;bool ok=t.reduce(A,B);
        if(!ok&&!audit)return;
        Basis f(g[a],g[b]);int r=f.rank;s.bh[r]++;
        assert(1<=r && r<=3);
        if(ok)assert(t.r>=3+r);
        int aa[16],bb[16];
        for(int i=0;i<A.n;i++)aa[i]=bb[i]=ok?t.valid[i]:0;
        if(r>1&&ok){
            prune<true>(g,a,b,f,aa);
            prune<false>(g,a,b,f,bb);
        }
        System base{};base.m=ALL;base.x[0]=-maskv(ALL);base.x[0][RHS]=cap;
        if(ok)for(int k=1;k<=t.r;k++)base.x[k]=t.row[k];
        bool exact=r<=2||n<113;
        cachep=exact?s.pure:s.relax;
        for(int i=0;i<A.n;i++){
            int need=aa[i]|bb[i];
            if(ok)s.skip[r]+=2*pc(t.valid[i])-pc(aa[i])-pc(bb[i]);
            for(int q=audit?(1<<B.n)-1:need;q;q&=q-1){
                int j=idx(q),u=A.start+i,v=B.start+j;I w=0;
                if(need>>j&1){
                    System x=base;
                    for(int k=1;k<=t.r;k++)x.x[k][RHS]=t.a[k][i]+t.b[k][j];
                    w=min(min(vol[u],vol[v]),x.solve(t.r,exact?EXACT:pol));
                    s.solveN[r]++;
                    if(w){
                        s.positive[r]++;
                        if(aa[i]>>j&1)s.w[u].add(v,r,w,vol[u]);
                        if(bb[i]>>j&1)s.w[v].add(u,r,w,vol[v]);
                    }
                }
                if(audit){
                    I orig=0;
                    if(n<113)orig=size128(pts[u]&pts[v]);
                    else{
                        System x{};x.m=ALL;x.x[0]=-maskv(ALL);x.x[0][RHS]=cap;
                        for(int k=0;k<3;k++){
                            x.x[k+1]=A.row[k];x.x[k+1][RHS]=A.rhs[k][i];
                            x.x[k+4]=B.row[k];x.x[k+4][RHS]=B.rhs[k][j];
                        }
                        Cache *tmp=cachep;cachep=s.ref;
                        orig=x.solve(6,EXACT);
                        s.ref=cachep;cachep=tmp;
                    }
                    if(need>>j&1)assert(exact?orig==w:orig<=w);
                    if(!ok||!(t.valid[i]>>j&1))assert(orig==0);
                    if(orig&&!(aa[i]>>j&1))verify(a,b,i,j,r,orig);
                    if(orig&&!(bb[i]>>j&1))verify(b,a,j,i,r,orig);
                }
            }
        }
        if(exact)s.pure=cachep;else s.relax=cachep;
    }
    void verify(int a,int b,int i,int j,int r,I orig)const;
    void run(int stride,Policy pol,bool audit,const char* out);
};
// Independent audit: fraction-free row elimination on the augmented gap systems.
struct CheckRows {
    array<array<I,12>,9> basis{};
    int p[9],r=0;
    void push(const Mat& f){
        for(int i=0;i<3;i++){
            array<I,12> v{};
            for(int j=0;j<11;j++)v[j]=f.a[i][j];
            v[11]=f.b[i];
            for(int j=0;j<r;j++){
                auto t=v[p[j]];if(!t)continue;
                I d=0;
                for(int k=0;k<12;k++){
                    Wide z=Wide(v[k])*basis[j][p[j]]-Wide(t)*basis[j][k];assert(z>-INT64_MAX&&z<INT64_MAX);
                    v[k]=I(z);d=gcd(d,v[k]);
                }
                if(d)for(auto&u:v)u/=d;
            }
            int k=0;while(k<12&&!v[k])k++;
            if(k<12){p[r]=k;basis[r++]=v;}
        }
    }
};
void Sweep::verify(int a,int b,int i,int j,int r,I orig)const{
    int u=g[a].b.start+i,v=g[b].b.start+j;
    CheckRows x;x.push(source[m][ids[u]]);
    auto y=x;y.push(source[m][ids[v]]);assert(y.r==3+r&&orig>0);
    for(int q=1;q<r;q++)for(int c:g[a].lower[q]){
        for(int l=0;l<g[c].b.n;l++){
            int w=g[c].b.start+l;
            auto z=y;z.push(source[m][ids[w]]);
            if(z.r==y.r){
                auto h=x;h.push(source[m][ids[w]]);assert(h.r==3+q);
                if(n<113)assert(!(pts[u]&pts[v]&~pts[w]));
                return;
            }
        }
    }
    abort();
}
struct Writer {
    FILE*f;
    Writer(const char* path):f(path?fopen(path,"wbx"):nullptr){assert(!path||f);}
    template<class T>void put(T x){if(f)assert(fwrite(&x,sizeof(T),1,f)==1);}
    void finish(){if(f){put(stamp);assert(!fclose(f));f=nullptr;}}
};
void Sweep::run(int stride,Policy pol,bool audit,const char* out){
    Clock t;graph();
    double t0=t.elapsed();int size=vol.size();
    Work st[4];for(auto&s:st)s.init(size);
    #pragma omp parallel for schedule(dynamic,1)
    for(int a=1;a<int(g.size());a++){
        int start=mix((U(m)<<32)+a+104729)%stride;
        auto&s=st[omp_get_thread_num()];
        for(int b=start;b<a;b+=stride)eval(a,b,s,pol,audit);
    }
    I loss[4]{},checked=0,tests[4]{},skip[4]{},positive[4]{},kept[4]{},upper=0,clipped=0,total=0,nav=0,nsel=0;
    for(auto&s:st){
        checked+=s.checks;
        for(int r=1;r<=3;r++)tests[r]+=s.solveN[r],skip[r]+=s.skip[r],positive[r]+=s.positive[r];
        s.clear();
    }
    if(stride==1)assert(checked==I(g.size())*(I(g.size())-1)/2);
    Writer writer(out);
    writer.put(stamp);writer.put(m);writer.put(size);writer.put(pol.shift);writer.put(pol.limit);
    for(int i=0;i<size;i++){
        I val[4]{};vector<Item> choices;
        for(auto&s:st){
            auto&w=s.w[i];
            for(int r=1;r<=3;r++)val[r]=plus_count(val[r],w.loss[r]);
            choices.insert(choices.end(),w.list.begin(),w.list.end());
        }
        sort(choices.begin(),choices.end(),[](const Item&a,const Item&b){
            if((a.rank==1)!=(b.rank==1))return a.rank==1;
            return a.mass!=b.mass?a.mass>b.mass:a.id<b.id;
        });
        I full=0;
        for(int r=1;r<=3;r++)loss[r]+=val[r],full+=val[r];
        total+=vol[i];clipped+=max(I(0),vol[i]-full);
        writer.put(ids[i]);writer.put(vol[i]);for(int r=1;r<=3;r++)writer.put(val[r]);
        int limit=0;while(limit<(int)choices.size()&&choices[limit].rank==1)limit++;
        int end=min(int(choices.size()),limit+192);
        writer.put(end);
        I seq[4]{};
        for(int j=0;j<end;j++){
            auto z=choices[j];
            writer.put(z.id*4+z.rank);
            seq[z.rank]+=z.mass;kept[z.rank]++;
            if(z.rank<3)writer.put(z.mass);
        }
        assert(val[1]==seq[1]);for(int r=2;r<=3;r++)assert(val[r]>=seq[r]);
        nav+=val[2]+val[3];nsel+=seq[2]+seq[3];
        if(n<113){
            Bits w=0;for(int j=0;j<size;j++)if(i!=j)w|=pts[j];
            I truth=size128(pts[i]&~w);assert(truth>=vol[i]-full);
            upper+=truth;
        }
    }
    writer.finish();
    printf("PAIR %d %d %d %zu %ld %ld %ld %ld %ld %ld %ld %ld %ld\n",n,m,size,g.size(),checked,total,loss[1],loss[2],loss[3],clipped,upper,nav,nsel);
    for(int i=1;i<=3;i++)printf("COST %d %d %ld %ld %ld %ld\n",m,i,tests[i],positive[i],skip[i],kept[i]);
    printf("TIME %d graph=%.3f seconds=%.3f\n",m,t0,t.elapsed());fflush(stdout);
}
int main(int argc,char**argv){
    omp_set_dynamic(0);omp_set_num_threads(min(4,omp_get_max_threads()));
    assert(argc>=2);
    if(string(argv[1])=="small"){
        const char* forms=getenv("FORMS_BIN");
        restore(forms?forms:"forms.bin");
        for(int n=11;n<=13;n++){
            samples.clear();gaps(0,n-11,{});
            for(int m=0;m<=ALL;m++)if(pc(m)==3){
                for(int i=0;i<int(source[m].size());i++)masses[m][i]=size128(incidence(source[m][i]));
                string path=to_string(n)+"/"+to_string(m)+".bin";
                if(argc==3)path=string(argv[2])+"/"+path;
                Sweep a;a.setup(m,n);a.run(1,EXACT,argc==2,argc==2?nullptr:path.c_str());
            }
        }
        return 0;
    }
    assert(argc>=7);
    string dir=argv[1];int stride=integer(argv[2]);bool audit=integer(argv[3]);
    Policy pol{integer(argv[4]),integer(argv[5])};assert(stride>0&&pol.shift<=4&&pol.limit<=5000);
    assert(dir=="-"||stride==1);
    const char* forms=getenv("FORMS_BIN");
    restore(forms?forms:"forms.bin");
    for(int i=6;i<argc;i++){
        int m=integer(argv[i]);assert(m<=ALL&&pc(m)==3);
        string path=dir+"/"+to_string(m)+".bin";
        Sweep a;a.setup(m,113);a.run(stride,pol,audit,dir=="-"?nullptr:path.c_str());
    }
}
