// Delete the terminal root. In the generator it is a formal sentinel at
// position 10, never earlier than a remaining position. Column 10 is zero.
#include "contain.hpp"
struct Counts{
    I block=0,tests=0,both=0,unique=0,nonempty=0,ordered=0;
};
void core(int n,int m,int stride){
    Clock tm;auto& f=source[m];int cap=n-10;
    vector<I> weights(f.size());
    #pragma omp parallel for schedule(dynamic,64)
    for(int i=0;i<int(f.size());i++)weights[i]=single_count(f[i],cap);
    vector<Bundle> g;vector<int> ids;I mass=0;
    for(int i=0;i<int(f.size());i++)if(weights[i]){
        const auto&v=f[i];
        if(!ids.size()||v.key!=f[ids.back()].key){
            auto&b=g.emplace_back().b;b.start=ids.size();
            for(int j=0;j<3;j++){
                assert(!v.a[j][10]);
                for(int l=0;l<10;l++)b.row[j][l]=v.a[j][l];
            }
        }
        auto&b=g.back().b;assert(b.n<16);
        for(int j=0;j<3;j++)b.rhs[j][b.n]=v.b[j];
        b.n++;ids.push_back(i);mass+=weights[i];
    }
    for(auto&a:g)a.setup(f[ids[a.b.start]],m);
    Counts t[4];int size=g.size();
    #pragma omp parallel for schedule(dynamic,1)
    for(int a=1;a<size;a++){
        auto&A=g[a];auto&s=t[omp_get_thread_num()];
        for(int b=mix((U(m)<<32)+a)%stride;b<a;b+=stride){
            s.block++;
            auto&B=g[b];Batch z;if(!z.reduce(A.b,B.b))continue;
            Basis h(A,B);
            if(h.rank!=3&&n==113)continue;
            for(int i=0;i<A.b.n;i++)for(int q=z.valid[i];q;q&=q-1){
                int j=idx(q);s.tests++;
                System p;p.m=1023;p.x[0]=-maskv(1023);p.x[0][RHS]=cap;
                for(int k=1;k<=z.r;k++){
                    p.x[k]=z.row[k];p.x[k][RHS]=z.a[k][i]+z.b[k][j];
                }
                I w=p.solve(z.r,EXACT);
                assert(w<=min(weights[ids[A.b.start+i]],weights[ids[B.b.start+j]]));
                if(w){
                    s.ordered=plus_count(s.ordered,2*w);
                    if(h.rank==3){s.nonempty++;s.both=plus_count(s.both,2*w);}
                }
            }
        }
    }
    Counts sum;
    for(auto&s:t){
        sum.block+=s.block;sum.tests+=s.tests;sum.nonempty+=s.nonempty;
        sum.both=plus_count(sum.both,s.both);sum.ordered=plus_count(sum.ordered,s.ordered);
    }
    if(stride==1)assert(sum.block==I(size)*(size-1)/2);
    printf("CORE %d %d %d %zu %d %ld %ld %ld %ld %ld %ld %.4f\n",n,m,stride,ids.size(),
           size,mass,sum.block,sum.tests,sum.nonempty,sum.both,sum.ordered,tm.elapsed());fflush(stdout);
}
int main(int argc,char**argv){
    omp_set_dynamic(false);omp_set_num_threads(min(4,omp_get_max_threads()));
    assert(argc==5);int n=integer(argv[1]),stride=integer(argv[2]),l=integer(argv[3]),r=integer(argv[4]);
    assert((n==113||(11<=n&&n<=13))&&stride>0&&l<=r&&r<=1023);
    init_choose();enumerate();
    for(int m=l;m<=r;m++)if(pc(m)==3)core(n,m,stride);
}
