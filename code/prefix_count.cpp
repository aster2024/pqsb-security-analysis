// Reuse the supplied gap enumeration and the EXACT integer recursion.
#define main original_main
#include "./count_cert.cpp"
#undef main
#include <map>
#include <string>
using namespace std;
#include "prefix_exact.hpp"
#include "prefix_rankone.hpp"
#include "prefix_branch.hpp"
#include "prefix_witness.hpp"
void check_small() {
    for(int n=11;n<=13;n++){
        samples.clear();gaps(0,n-11,{});
        map<array<int,11>,int> inverse;
        for(int k=0;k<(int)samples.size();k++)inverse[samples[k]]=k;
        vector<vector<int>> freq(2048,vector<int>(samples.size()));
        I count=0,uniq=0,ord=0;
        for(int mask=0;mask<=ALL;mask++)for(const Mat& f:source[mask]){
            Bits pts=incidence(f);
            assert(size128(pts)==single_count(f,n-11));
            for(int k=0;k<(int)samples.size();k++)freq[mask][k]+=(pts>>k)&1;
        }
        int ntest=165*samples.size();int expected[2048]{};
        for(int z=0;z<ntest;z++){
            int N,m,r;array<int,11> a;
            assert(scanf("%d%d%d",&N,&m,&r)==3 && N==n && m>=0 && m<=ALL && pc(m)==3 && r>=0);
            for(int &v:a)assert(scanf("%d",&v)==1);
            int &obs=freq[m][inverse.at(a)];assert(obs==r);obs=-1;
            count+=r;uniq+=r==1;ord+=r*(r-1);
            expected[m]+=r==1;
        }
        assert(count==volume(n) && uniq==small_ref[n-11].unique && ord==small_ref[n-11].ordered);
        for(int m=0;m<=ALL;m++)if(pc(m)==3)assert(expected[m]==exact_mask(n,m,0,0,128,true));
        for(int m=0;m<=ALL;m++)if(pc(m)==3)rank_one(m,n,expected[m]);
        printf("PASS groups=%d n=%d total=%ld singleton=%ld ordered=%ld\n",ntest,n,count,uniq,ord);
    }
    int x;assert(scanf("%d",&x)==EOF);
}
void inspect(int m){
    auto &a=source[m];
    vector<I> w(a.size());
    #pragma omp parallel for schedule(dynamic,64)
    for(int i=0;i<(int)a.size();i++) w[i]=single_count(a[i],102);
    I s=0;int num=0,kept=0;map<int,int> hist;
    for(I x:w)if(x){
        num++;kept+=x>=MIN_MASS;s+=x;
        int d=0;while(x>=10)x/=10,d++;
        hist[d]++;
    }
    printf("mask=%d raw=%zu positive=%d kept=%d V=%ld by_power10",m,a.size(),num,kept,s);
    for(auto e:hist)printf(" %d=%d",e.first,e.second);
    puts("");fflush(stdout);
}
int main(int argc,char**argv) {
    assert(argc>1);
    omp_set_dynamic(0);omp_set_num_threads(min(4,omp_get_max_threads()));
    Clock tm;init_choose();enumerate();
    string mode=argv[1];
    if(mode=="witness")witnesses();
    else if(mode=="small")check_small();
    else if(mode=="branch"){
        assert(argc==7);
        branch(integer(argv[2]),integer(argv[3]),integer(argv[4]),integer(argv[5]),integer(argv[6]));
    }
    else if(mode=="scan"){
        vector<int> masks;
        if(argc==2){for(int m=0;m<=ALL;m++)if(!source[m].empty())masks.push_back(m);}
        else for(int b=2;b<argc;b++)masks.push_back(integer(argv[b]));
        sort(masks.begin(),masks.end(),[](int a,int b){return source[a].size()>source[b].size();});
        #pragma omp parallel for schedule(dynamic,1)
        for(int i=0;i<(int)masks.size();i++)rank_one(masks[i],113,-1);
    }
    else if(mode=="unique") {
        assert(argc==6);
        exact_mask(integer(argv[2]),integer(argv[3]),integer(argv[4]),integer(argv[5]));
    }
    else if(mode=="batch" || mode=="graph"){
        assert(argc>=6);
        int step=integer(argv[2]);assert(step>0 && argc%3==0);
        for(int b=3;b<argc;b+=3){
            int m=integer(argv[b]),lo=integer(argv[b+1]),hi=integer(argv[b+2]);
            exact_mask(113,m,lo,hi,step,mode=="graph");
        }
    }
    else if(mode=="inspect")for(int i=2;i<argc;i++)inspect(integer(argv[i]));
    else abort();
    printf("DONE seconds=%.3f\n",tm.elapsed());
}
