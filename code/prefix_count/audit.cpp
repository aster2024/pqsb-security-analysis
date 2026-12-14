// Find a group with exactly three arrangements. Verify by trying every
// ordering of the two sets. A deterministic search only supplies the input.
#include <cstdlib>
#include <random>
#include <set>
int rank3(const Mat&a,const Mat&b,int m,bool show=true,int (*rows)[11]=nullptr){
    int d[3][11]={};
    for(auto z:{&a,&b})for(int i=0;i<3;i++){
        int h=-1,w[11];
        for(int j=0;j<11;j++){
            w[j]=z->a[i][j]-(j==10?0:z->a[i][j+1]);
            if(w[j]&&(m>>j&1))h=pc(m&((1<<j)-1));
        }
        assert(h>=0);for(int j=0;j<11;j++)d[h][j]+=(z==&a?1:-1)*w[j];
    }
    if(rows)memcpy(rows,d,sizeof(d));
    for(int i=0;i<11;i++)for(int j=i+1;j<11;j++)for(int k=j+1;k<11;k++){
        int det=0;
        for(int t=0;t<3;t++){
            int l=(t+1)%3,r=(t+2)%3;
            det+=d[t][i]*(d[l][j]*d[r][k]-d[r][j]*d[l][k]);
        }
        if(det){
            if(show)printf("minor %d %d %d det %d\n",i,j,k,det);
            return 1;
        }
    }
    return 0;
}
int unused(const Mat&f){
    int j=-1;
    for(int i=0;i<11;i++){
        bool missing=true;
        for(auto&row:f.a)if(row[i]!=(i==10?0:row[i+1]))missing=false;
        if(missing){assert(j<0);j=i;}
    }
    assert(j>=0);return j;
}
struct File {
    FILE*f;
    template<class T>T read(){T t;assert(fread(&t,sizeof(t),1,f)==1);return t;}
};
bool outside(const string&blocks_dir,int m,const vector<int>&ids){
    if(blocks_dir=="-")return true;
    File f{fopen((blocks_dir+"/"+to_string(m)+".bin").c_str(),"rb")};
    if(!f.f)return false;
    assert(f.read<U>()==82741391&&f.read<int>()==m);
    int n=f.read<int>();assert(f.read<int>()==1&&f.read<int>()==300);
    set<int> chosen,seen;
    for(int i=0;i<n;i++){
        int u=f.read<int>();bool found=find(ids.begin(),ids.end(),u)!=ids.end();
        if(found)chosen.insert(i);
        assert(f.read<I>()==masses[m][u]);
        for(int h=0;h<3;h++)f.read<I>();
        int len=f.read<int>();
        for(int j=0;j<len;j++){
            int z=f.read<int>();if(found)seen.insert(z/4);
            if((z&3)<3)f.read<I>();
        }
    }
    assert(f.read<U>()==82741391&&!fclose(f.f));
    assert(chosen.size()==ids.size());
    for(int u:chosen)if(seen.count(u))return false;
    return true;
}
void brute(array<int,11> y,int m){
    vector<int> r,t;
    for(int i=0;i<11;i++)(m>>i&1?t:r).push_back(y[i]);
    int tries=0,hits=0;
    do{
        do{
            int x[]={t[0],r[0],r[1],t[1],r[2],t[2],r[3],r[4],r[5],r[6],r[7]},a[11];
            for(int i=0;i<11;i++){a[i]=x[i];for(int j=0;j<i;j++)a[i]-=x[j]<x[i];}
            tries++;
            if(a[0]==a[1]-a[2]+a[9]-2&&a[3]==abs(a[8]-a[4]-1)-3&&a[5]==abs(a[7]-a[6]-1)-4){
                hits++;printf("event");for(int b:x)printf(" %d",b);
                printf("\nranks");for(int b:a)printf(" %d",b);puts("");
            }
        }while(next_permutation(r.begin(),r.end()));
    }while(next_permutation(t.begin(),t.end()));
    assert(tries==241920&&hits==3);printf("tried %d hits %d\n",tries,hits);
}
int main(int argc,char**argv){
    assert(argc==1||(argc==2&&!strcmp(argv[1],"dependent")));
    const char* forms=getenv("FORMS_BIN");
    const char* blocks_env=getenv("BLOCKS_DIR");
    string blocks_dir=blocks_env?blocks_env:"blocks";
    restore(forms?forms:"forms.bin");mt19937_64 gen(510);
    for(int trial=1;trial<=100000;trial++){
        int a[11];array<int,11>x;
        for(int i:{1,2,4,6,7,8,9,10})a[i]=gen()%(113-i);
        a[0]=a[1]-a[2]+a[9]-2;a[3]=abs(a[8]-a[4]-1)-3;a[5]=abs(a[7]-a[6]-1)-4;
        if(a[0]<0||a[0]>112||a[3]<0||a[5]<0)continue;
        for(int i=0;i<11;i++){
            int v=a[i];for(int l=i-1;l>=0;l--)v+=v>=a[l];x[i]=v;
        }
        auto y=x;sort(y.begin(),y.end());
        int m=0,g[11];for(int i:{0,3,5})m|=1<<(find(y.begin(),y.end(),x[i])-y.begin());
        for(int i=0;i<11;i++)g[i]=i?y[i]-y[i-1]-1:y[i];
        auto&f=source[m];vector<int>ids;set<int> last;bool ok=true;
        for(int i=0;i<int(f.size());i++){
            bool hit=true;
            for(int h=0;h<3&&hit;h++){
                int d=-f[i].b[h];for(int l=0;l<11;l++)d+=g[l]*f[i].a[h][l];
                if(d)hit=false;
            }
            if(hit){
                ids.push_back(i);last.insert(unused(f[i]));
                if(masses[m][i]<MIN_MASS||ids.size()>3){ok=false;break;}
            }
        }
        if(!ok||last.size()!=3)continue;
        int rows[6][11]={};
        if(!rank3(f[ids[0]],f[ids[1]],m,false,rows)||
           !rank3(f[ids[0]],f[ids[2]],m,false,rows+3)||
           !rank3(f[ids[1]],f[ids[2]],m,false))continue;
        int dep=0;
        if(argc==2){
            if(*min_element(g+1,g+11)==0)continue;
            for(int z=1;z<729;z++){
                int w[11]={},c=z;
                for(auto&row:rows){
                    int v=c%3;if(v==2)v=-1;c/=3;
                    for(int k=0;k<11;k++)w[k]+=v*row[k];
                }
                if(all_of(w,w+11,[](int a){return !a;})){dep=z;break;}
            }
            if(!dep)continue;
        }
        if(!outside(blocks_dir,m,ids))continue;
        if(dep){
            printf("dependence");for(int x=0;x<6;x++){int v=dep%3;dep/=3;printf(" %d",v==2?-1:v);}puts("");
            for(auto&row:rows){for(int k=0;k<11;k++)if(!(m>>k&1))printf(" %d",row[k]);puts("");}
        }
        for(int i:ids)for(int j:ids)if(i<j)assert(rank3(f[i],f[j],m));
        printf("trial %d mask %d\n",trial,m);
        for(int i:ids)printf("id %d mass %ld last %d\n",i,masses[m][i],y[unused(f[i])]);
        brute(y,m);return 0;
    }
    return 1;
}
