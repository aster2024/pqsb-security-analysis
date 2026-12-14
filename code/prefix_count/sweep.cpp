// All 13 projections with 0,+1,-1 coefficients up to global sign, and greedy pairwise packing on O.
#include "contain.hpp"
#include <cstdlib>
#include <tuple>
using Dir=array<int,3>;
const vector<Dir> dir=[](){
    vector<Dir> a;
    for(int x=0;x<=1;x++)for(int y=x?-1:0;y<=1;y++)
        for(int z=(x||y)?-1:1;z<=1;z++)a.push_back({x,y,z});
    assert(a.size()==13);return a;
}();
struct Part {
    vector<Bundle> g;
    vector<int> id;
    void add(int i,const Mat&a,bool first){
        if(first){
            auto &p=g.emplace_back().b;
            p.start=id.size();
            for(int j=0;j<3;j++)for(int l=0;l<11;l++)p.row[j][l]=a.a[j][l];
        }
        auto &p=g.back().b;assert(p.n<16);
        for(int j=0;j<3;j++)p.rhs[j][p.n]=a.b[j];
        ++p.n;id.push_back(i);
    }
};
struct Edge {int i,j,r;I v;};
struct Tot {
    I blocks=0,screened=0,tests=0,n1=0,n2=0,x1=0,x2=0,o1=0,o2=0;
    I sep=0,adj=0,loss=0,pack=0,inc=0;
    void add(const Tot&t){
        blocks+=t.blocks;screened+=t.screened;tests+=t.tests;n1+=t.n1;n2+=t.n2;
        x1+=t.x1;x2+=t.x2;o1+=t.o1;o2+=t.o2;
        sep+=t.sep;adj+=t.adj;loss+=t.loss;pack+=t.pack;inc+=t.inc;
    }
};
struct Thread: Tot {vector<Edge> edges;};
struct Row {vector<Candidate> one,two;};
struct Work {
    int mask,cap;
    const vector<Mat>&f;
    const vector<I>&v;
    Part p;
    int nout=0,firstK=0;
    I mass=0,omitted=0;
    vector<Bits> pts;
    Thread th[4];
    vector<Row> rows;
    Work(int m,int n,I cut):mask(m),cap(n-11),f(source[m]),v(masses[m]){
        for(int k=0;k<2;k++){
            int last=-1;
            for(int i=0;i<int(f.size());i++)if(v[i]&&int(v[i]>=cut)==k){
                p.add(i,f[i],last<0||f[i].key!=f[last].key);last=i;
                mass+=v[i];if(!k)omitted+=v[i];
            }
            if(!k){nout=p.id.size();firstK=p.g.size();}
        }
        for(auto&z:p.g)z.setup(f[p.id[z.b.start]],m);
        rows.resize(nout);
        if(cap<3){
            pts.resize(f.size());
            for(int i:p.id)pts[i]=incidence(f[i]);
        }
    }
    // Eight base-four digits for the projected coefficients. Only one
    // nonzero entry per root column in each signed arrangement.
    int key(int a,Dir d)const{
        const auto&b=p.g[a];
        Vec x=b.x[0]*d[0]+b.x[1]*d[1]+b.x[2]*d[2];
        int v=0;for(int i=0;i<8;i++){assert(abs(x[i])<=1);v=v*4+1+x[i];}
        return v;
    }
    void solve(int a,int b,Thread&t,bool onlyCross){
        const auto&A=p.g[a];const auto&B=p.g[b];
        assert(a<firstK&&a<b);t.blocks++;
        if(f[p.id[A.b.start]].key==f[p.id[B.b.start]].key)return;
        Basis h(A,B);
        assert(h.rank==1||h.rank==2);
        bool outside=b<firstK;
        if(onlyCross&&outside&&h.rank==2)return;
        Batch z;if(!z.reduce(A.b,B.b))return;
        t.screened++;
        System w;w.m=ALL;w.x[0]=-maskv(ALL);w.x[0][RHS]=cap;
        for(int k=1;k<=z.r;k++)w.x[k]=z.row[k];
        for(int i=0;i<A.b.n;i++)for(int q=z.valid[i];q;q&=q-1){
            int j=idx(q);t.tests++;
            int u=A.b.start+i,y=B.b.start+j;
            System s;s.m=w.m;s.x[0]=w.x[0];
            for(int k=1;k<=z.r;k++){s.x[k]=w.x[k];s.x[k][RHS]=z.a[k][i]+z.b[k][j];}
            I count=s.solve(z.r,EXACT);if(!count)continue;
            assert(count<=min(v[p.id[u]],v[p.id[y]]));
            if(h.rank==1){t.n1++;(outside?t.o1:t.x1)+=count;}
            else{t.n2++;(outside?t.o2:t.x2)+=count;}
            t.edges.push_back({u,y,h.rank,count});
        }
    }
    void project(bool onlyCross){
        vector<vector<int>> targets(firstK);
        vector<pair<int,int>> order;
        for(Dir d:dir){
            order.clear();
            for(int i=0;i<int(p.g.size());i++)order.emplace_back(key(i,d),i);
            sort(order.begin(),order.end());
            for(int i=0,e;i<int(order.size());i=e){
                for(e=i+1;e<int(order.size())&&order[e].first==order[i].first;e++);
                for(int j=i;j<e&&order[j].second<firstK;j++)
                    for(int k=j+1;k<e;k++)targets[order[j].second].push_back(order[k].second);
            }
        }
        #pragma omp parallel for schedule(dynamic,1)
        for(int a=0;a<firstK;a++){
            auto&z=targets[a];sort(z.begin(),z.end());z.erase(unique(z.begin(),z.end()),z.end());
            auto&t=th[omp_get_thread_num()];for(int b:z)solve(a,b,t,onlyCross);
        }
        for(auto&t:th){
            for(auto z:t.edges){
                auto put=[&](int a,int b){
                    Row&r=rows[a];(z.r==1?r.one:r.two).push_back({p.id[b],z.v});
                };
                put(z.i,z.j);if(z.j<nout)put(z.j,z.i);
            }
            vector<Edge>().swap(t.edges);
        }
    }
    I cost(int a,int b,Thread&t)const{
        assert(a!=b);t.sep++;
        if(f[a].key==f[b].key)return 0;
        Flat z;z.r=0;z.push(f[a]);z.push(f[b]);I w=z.reduce()?z.count(cap):0;
        if(cap<3)assert(w==size128(pts[a]&pts[b]));
        if(!w)t.adj++;
        return w;
    }
    void packing(int i,Thread&t,int variant){
        int u=p.id[i];auto&x=rows[i];
        auto cmp=[](auto a,auto b){return a.vol!=b.vol?a.vol>b.vol:a.id<b.id;};
        sort(x.one.begin(),x.one.end(),cmp);sort(x.two.begin(),x.two.end(),cmp);
        I r=0;
        Enumerator e{cap,f,{}};
        for(int j=0;j<int(x.one.size())&&r<v[u];j++){
            auto b=x.one[j];
            if(!j){r+=b.vol;continue;}
            Flat z;z.r=0;z.push(f[u]);z.push(f[b.id]);assert(z.reduce());
            r+=e.counts(z,b.vol,x.one,j,1,false).zero;
        }
        t.loss+=r;
        vector<Candidate> group=x.one;
        I dis=r,inc=r;
        int considered=0;
        for(auto b:x.two){
            if(variant>1&&considered++>=variant)break;
            if(inc==v[u])break;
            I gain=b.vol;
            for(auto a:group){
                I w=cost(a.id,b.id,t);if(w&&variant==0){gain=0;break;}
                gain-=w;if(gain<=0)break;
            }
            if(gain<=0)continue;
            if(gain==b.vol)dis+=gain;
            inc+=gain;group.push_back(b);
        }
        assert(0<=r&&r<=dis&&dis<=inc&&inc<=v[u]);t.pack+=dis-r;t.inc+=inc-r;
        if(cap<3){
            Bits b=0,c=0,d=0;for(auto z:x.one)b|=pts[z.id];
            for(auto z:x.two)c|=pts[z.id];
            for(auto z:group)d|=pts[z.id];
            assert(size128(b&pts[u])==r&&inc<=size128(d&pts[u])&&!(d&~(b|c)));
        }
    }
    int rank(int i,int j)const{
        int c[3][8]={};
        for(int w:{i,j}){
            for(int a=0;a<3;a++){
                int l=0,k=0;int b[8];
                for(int t=0;t<11;t++){
                    int h=f[w].a[a][t]-(t==10?0:f[w].a[a][t+1]);
                    if((mask>>t)&1){if(h)l=pc(mask&((1<<t)-1));}
                    else b[k++]=h;
                }
                for(int t=0;t<8;t++)c[l][t]+=(w==i?1:-1)*b[t];
            }
        }
        int r=0;
        for(int a=0;a<3;a++)for(int x=0;x<8;x++)if(c[a][x])r=1;
        for(int a=0;a<3;a++)for(int b=a+1;b<3;b++)for(int x=0;x<8;x++)for(int y=x+1;y<8;y++)
            if(c[a][x]*c[b][y]!=c[a][y]*c[b][x])r=2;
        if(r==2)for(int x=0;x<8;x++)for(int y=x+1;y<8;y++)for(int z=y+1;z<8;z++){
            int d=0;for(int a=0;a<3;a++){
                int b=(a+1)%3,h=(a+2)%3;
                d+=c[a][x]*(c[b][y]*c[h][z]-c[h][y]*c[b][z]);
            }
            if(d)return 3;
        }
        return r;
    }
    void audit(bool onlyCross)const{
        for(int i=0;i<nout;i++){
            int a=p.id[i];vector<int> labels(f.size());
            for(auto z:rows[i].one){assert(!labels[z.id]&&z.vol==size128(pts[a]&pts[z.id]));labels[z.id]=1;}
            for(auto z:rows[i].two){assert(!labels[z.id]&&z.vol==size128(pts[a]&pts[z.id]));labels[z.id]=2;}
            for(int j=0;j<int(p.id.size());j++)if(i!=j){
                int b=p.id[j];
                if(pts[a]&pts[b]){
                    int r=rank(a,b);assert(r>=1);
                    assert(labels[b]==((r==3||(r==2&&onlyCross&&j<nout))?0:r));
                }else assert(!labels[b]);
            }
        }
    }
    void truth(const Tot&t)const{
        I lk=0,lo=0,remain=0;
        for(int i=0;i<nout;i++){
            Bits all=0,a=0,b=0;
            for(int j:p.id)if(j!=p.id[i])all|=pts[j];
            for(auto v:rows[i].one)a|=pts[v.id];
            for(auto v:rows[i].two)b|=pts[v.id];
            lk+=size128(pts[p.id[i]]&~all);
            lo+=size128(pts[p.id[i]]&~(a|b));
            remain+=size128(pts[p.id[i]]&~a);
        }
        assert(remain==omitted-t.loss&&lk<=lo&&lo<=remain-t.inc);
        assert(lo>=remain-t.x2-2*t.o2);
    }
    void run(int mode,int variant){
        Clock clock;project(mode==1);double first=clock.elapsed();
        if(cap<3)audit(mode==1);
        #pragma omp parallel for schedule(dynamic,32)
        for(int i=0;i<nout;i++)packing(i,th[omp_get_thread_num()],variant);
        Tot t;for(auto&z:th)t.add(z);
        if(cap<3)truth(t);
        printf("ROW %d %d %d %d %zu %d %ld %ld %ld %ld %ld %ld %ld %ld %ld %ld %ld %ld %ld %ld %ld %ld %ld %.4f %.4f\n",
            cap+11,mask,mode,variant,p.id.size(),nout,mass,omitted,t.blocks,t.screened,t.tests,t.n1,t.n2,
            t.x1,t.o1,t.x2,t.o2,t.loss,t.pack,t.inc,t.sep,t.adj,omitted-t.loss-t.inc,first,clock.elapsed()-first);
        fflush(stdout);
    }
};
int main(int argc,char**argv){
    omp_set_dynamic(false);omp_set_num_threads(min(4,omp_get_max_threads()));
    assert(argc>=5);int n=integer(argv[1]),mode=integer(argv[2]),variant=integer(argv[3]);
    assert((n==113||(n>=11&&n<=13))&&mode<=1&&variant<=10000);
    const char* forms=getenv("FORMS_BIN");
    restore(forms?forms:"forms.bin");
    if(n<14)gaps(0,n-11,{});
    auto one=[&](int m){
        assert(m<=ALL&&pc(m)==3);
        if(n<14)for(int i=0;i<int(source[m].size());i++)masses[m][i]=size128(incidence(source[m][i]));
        Work z(m,n,n==113?MIN_MASS:I(2));z.run(mode,variant);
    };
    for(int i=4;i<argc;i++)if(integer(argv[i])==0){
        assert(n<14);for(int m=0;m<=ALL;m++)if(pc(m)==3)one(m);
    }else one(integer(argv[i]));
}
