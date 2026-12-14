#include <random>
// At a multiply covered point, the sampled arrangement must be isolated.
// Compare the three rows in increasing order of the tags. The change from
// sorted values to gaps is invertible, hence preserves the difference rank.
void witnesses(){
    mt19937_64 gen(113);
    bool done[2048]{};
    int remaining=154;
    for(int trial=1;trial<=7177975 && remaining;trial++){
        int a[11]{},p[11],x[11],g[11],pool[113];
        for(int i:{1,2,4,6,7,8,9,10})a[i]=gen()%(113-i);
        a[0]=a[1]-a[2]+a[9]-2;
        a[3]=abs(a[8]-a[4]-1)-3;
        a[5]=abs(a[7]-a[6]-1)-4;
        if(a[0]<0||a[0]>=113||a[3]<0||a[3]>=110||a[5]<0||a[5]>=108)continue;
        iota(pool,pool+113,0);
        for(int i=0;i<11;i++){
            x[i]=pool[a[i]];
            for(int j=a[i];j<112-i;j++)pool[j]=pool[j+1];
        }
        for(int i=0;i<11;i++){
            p[i]=count_if(x,x+11,[&](int v){return v<x[i];});
            g[p[i]]=x[i]-p[i];
        }
        int m=(1<<p[0])|(1<<p[3])|(1<<p[5]);
        if(done[m])continue;
        for(int i=10;i;i--)g[i]-=g[i-1];
        Mat chosen{};
        auto h=[&](int i){return 1<<p[i];};
        chosen.row(0,h(1)|h(9),h(0)|h(2),0);
        for(int j:{1,2}){
            int i=j==1?4:6,k=j==1?8:7;
            if(a[k]-a[i]-1<0)swap(k,i);
            chosen.row(j,h(k),h(i)|h(j==1?3:5),0);
        }
        ByTag first(chosen,m);
        int seen=0,own=0;
        bool isolated=true;
        for(const Mat &v:source[m]){
            bool hit=true;
            for(int i=0;i<3;i++){
                int b=0;
                for(int j=0;j<11;j++)b+=v.a[i][j]*g[j];
                if(b!=v.b[i]){hit=false;break;}
            }
            if(!hit)continue;
            ++seen;
            ByTag other(v,m);
            int diff[3][11],r=-1,c=-1;
            for(int i=0;i<3;i++)for(int j=0;j<11;j++){
                diff[i][j]=chosen.a[first.idx[i]][j]-v.a[other.idx[i]][j];
                if(diff[i][j]){r=i;c=j;}
            }
            if(r<0){own++;continue;}
            bool minor=false;
            for(int i=0;i<3;i++)for(int j=0;j<11;j++)
                if(diff[r][c]*diff[i][j]!=diff[r][j]*diff[i][c])minor=true;
            if(!minor){isolated=false;break;}
        }
        if(!isolated)continue;
        if(own!=1)continue;
        if(seen<2)continue;
        done[m]=true;--remaining;
        printf("WITNESS %d %d %d",m,trial,seen);
        for(int v:x)printf(" %d",v);
        puts("");
    }
    assert(!remaining);
}
