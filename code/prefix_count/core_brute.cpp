// Independent ten-event enumeration. Uses actual symbols as coordinates.
#include <bits/stdc++.h>
using namespace std;
using L=long long;
struct W {
    int c[3][13]{};
    bool independent(const W&b)const{
        int q[3][13];
        for(int i=0;i<3;i++)for(int j=0;j<13;j++)q[i][j]=c[i][j]-b.c[i][j];
        for(int i=0;i<3;i++){
            int j=0;while(j<13&&!q[i][j])j++;
            if(j==13)return false;
            for(int k=i+1;k<3;k++){
                int val=q[k][j];
                for(int l=0;l<13;l++)q[k][l]=q[k][l]*q[i][j]-q[i][l]*val;
            }
        }
        return true;
    }
};
void run(int n){
    map<pair<int,int>,vector<W>> seen;
    L v[1024]{},p[1024]{},h[1024]{},s[1024]{};
    int a[10]{},x[10]{};
    constexpr int order[]={1,2,9,4,8,6,7};
    auto rec=[&](auto&&self,int l)->void{
        if(l<7){
            int t=order[l];for(a[t]=0;a[t]<n-t;a[t]++)self(self,l+1);
            return;
        }
        a[0]=a[1]-a[2]+a[9]-2;a[3]=abs(a[8]-a[4]-1)-3;a[5]=abs(a[7]-a[6]-1)-4;
        int pool=(1<<n)-1;
        for(int i=0;i<10;i++){
            if(a[i]<0||a[i]>=n-i)return;
            int z=pool;for(int t=0;t<a[i];t++)z&=z-1;
            x[i]=__builtin_ctz(z);pool^=1<<x[i];
        }
        int tags=0,mask=0,used=((1<<n)-1)^pool;W w;
        for(int i:{0,3,5})tags|=1<<x[i];
        for(int i:{0,3,5}){
            int r=__builtin_popcount(tags&((1<<x[i])-1));
            mask|=1<<__builtin_popcount(used&((1<<x[i])-1));
            if(i==0){w.c[r][x[1]]=w.c[r][x[9]]=1;w.c[r][x[2]]=-1;}
            else{
                int u=i==3?4:6,y=i==3?8:7;
                w.c[r][x[y]]=a[y]>a[u]+1?1:-1;
                w.c[r][x[u]]=-w.c[r][x[y]];
            }
        }
        auto&g=seen[{used,tags}];
        v[mask]++;p[mask]+=2*g.size();
        for(auto&e:g)if(w.independent(e))h[mask]+=2;
        s[mask]+=g.empty()?1:g.size()==1?-1:0;
        g.push_back(w);
    };
    rec(rec,0);
    L ways=0,unique=0,unions=0,veto=0,twins=0;
    for(auto&[roles,g]:seen)if(g.size()==1){
        auto [used,tags]=roles;
        int roots=used^tags,free=((1<<n)-1)^used,blocked=0;
        for(int z=roots;z;z&=z-1){
            int item=z&-z;
            for(int w=free;w;w&=w-1){
                int add=w&-w;
                if(seen.count({(used^item)|add,tags})){
                    twins++;blocked|=add;
                }
            }
        }
        ways+=n-10;unique+=__builtin_popcount(free^blocked);
        unions+=__builtin_popcount(blocked);
        if(blocked)veto++;
    }
    assert(ways==unique+unions&&twins>=unions);
    fprintf(stderr,"LINK %d %lld %lld %lld %lld %lld\n",n,ways,unique,unions,veto,twins);
    for(int m=0;m<1024;m++)if(__builtin_popcount(m)==3)
        printf("BRUTE %d %d %lld %lld %lld %lld\n",n,m,v[m],p[m],h[m],s[m]);
}
int main(){for(int n=11;n<=13;n++)run(n);}
