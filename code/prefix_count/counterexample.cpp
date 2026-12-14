// Find two arrangements of a fixed small group which remain valid at N=113.
// Start from raw event coordinates, then count with the unmodified exact solver.
#define SKIP_MAIN
#include "prepare.cpp"
#include "contain.hpp"
struct Example{
    array<int,11> x;
    Mat w;
    Bundle b;
    I mass;
};
void show(const Example &e){
    printf("events");for(int t:e.x)printf(" %d",t);
    printf(" mass=%ld\n",e.mass);
    for(auto&r:e.w.a){
        printf("gap");for(int z:r)printf(" %d",z);puts(" = 0");
    }
}
int main(){
    init_choose();vector<Example> examples;
    array<int,3> t={0,1,2};array<int,8> j={3,4,5,6,7,8,9,10};
    do{
        do{
            Example e{};
            auto&x=e.x;
            x={t[0],j[0],j[1],t[1],j[2],t[2],j[3],j[4],j[5],j[6],j[7]};
            int a[11],h[11];for(int i=0;i<11;i++){
                h[i]=1<<x[i];a[i]=x[i];for(int k=0;k<i;k++)a[i]-=x[k]<x[i];
            }
            if(a[0]!=a[1]-a[2]+a[9]-2||a[3]!=abs(a[8]-a[4]-1)-3||a[5]!=abs(a[7]-a[6]-1)-4)continue;
            e.w.row(0,h[1]|h[9],h[0]|h[2],0);
            int u=a[8]>a[4]+1?4:8,v=a[7]>a[6]+1?6:7;
            e.w.row(1,h[12-u],h[u]|h[3],0);
            e.w.row(2,h[13-v],h[v]|h[5],0);
            e.b.setup(e.w,7);
            e.mass=single_count(e.w,102);assert(e.mass);
            examples.push_back(e);
        }while(next_permutation(j.begin(),j.end()));
    }while(next_permutation(t.begin(),t.end()));
    assert(examples.size()==396);
    printf("multiplicity %zu\n",examples.size());
    sort(examples.begin(),examples.end(),[](auto&x,auto&y){return x.mass!=y.mass?x.mass<y.mass:x.x<y.x;});
    for(auto&e:examples)for(auto&f:examples){
        bool same=true;for(int i=0;i<3;i++)same &= !nz(e.b.x[i]-f.b.x[i]);
        if(same||Basis(e.b,f.b).rank!=3)continue;
        System s{};s.m=ALL;s.x[0]=-maskv(ALL);s.x[0][RHS]=102;
        for(int r=0;r<3;r++)for(int i=0;i<11;i++){
            s.x[r+1][i]=e.w.a[r][i];s.x[r+4][i]=f.w.a[r][i];
        }
        I volume=s.solve(6,EXACT);
        if(Wide(volume)*1000>e.mass){
            show(e);show(f);
            printf("rank = 3, intersection = %ld\n",volume);return 0;
        }
    }
    puts("no example in the zero-gap group");return 0;
}
