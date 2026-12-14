// Independent pass over native binary block receipts without invoking the counting solver.
#include <bits/stdc++.h>
using namespace std;
using I=int64_t;
using U=uint64_t;
struct Reader{
    vector<unsigned char> a;
    size_t offset=0;
    explicit Reader(string name){
        ifstream f(name,ios::binary|ios::ate);assert(f);
        a.resize(f.tellg());f.seekg(0);f.read((char*)a.data(),a.size());assert(f);
    }
    template<class T>T rd(){
        assert(offset+sizeof(T)<=a.size());
        T v;memcpy(&v,a.data()+offset,sizeof(v));offset+=sizeof(v);return v;
    }
    void done(U n){assert(rd<U>()==n&&a.size()==offset);}
};
struct Values{
    vector<int> ids; vector<I> weights;
    I full=0,kept=0;
};
Values form[2048];
int main(int argc,char**argv){
    string forms_path=argc>1?argv[1]:"forms.bin";
    string blocks_dir=argc>2?argv[2]:"blocks";
    vector<string> logs;
    if(argc>3){
        for(int i=3;i<argc;i++)logs.emplace_back(argv[i]);
    }else{
        logs.emplace_back("logs/pairs.log");
    }
    Reader f(forms_path);assert(f.rd<U>()==71213813094ULL);
    int positive=0;
    for(auto&g:form){
        U count=f.rd<U>();assert(count<=241920);
        f.offset+=40*count;
        for(U t=0;t<count;t++){
            I v=f.rd<I>();assert(v>=0);
            if(v)positive++;
            g.full+=v;
            if(v>=450000000)g.ids.push_back(t),g.weights.push_back(v),g.kept+=v;
        }
    }
    f.done(71213813094ULL);assert(positive==7376503);
    int masks=0;I owners=0,listed[4]{},sum[4]{},potential=0;
    bool seen[2048]{};
    for(const auto&log_path:logs){
        ifstream log(log_path);assert(log);
        string word;int a,m,n,nb;I nc,w,p[4],clip,zero,rem,sel;
        while(log>>word){
            assert(word=="PAIR");
            log>>a>>m>>n>>nb>>nc>>w>>p[1]>>p[2]>>p[3]>>clip>>zero>>rem>>sel;
            assert(log&&m>=0&&m<2048&&!seen[m]&&a==113&&nc==I(nb)*(nb-1)/2);
            seen[m]=true;
            auto&g=form[m];assert(int(g.ids.size())==n&&g.kept==w);
            Reader b(blocks_dir+"/"+to_string(m)+".bin");
            assert(b.rd<U>()==82741391&&b.rd<int>()==m&&b.rd<int>()==n);
            assert(b.rd<int>()==1&&b.rd<int>()==300);
            I totals[4]{},nums[4]{},q=0,low=0,high=0;
            vector<int> used(n,-1);
            for(int i=0;i<n;i++){
                assert(b.rd<int>()==g.ids[i]&&b.rd<I>()==g.weights[i]);
                I d[4]{};for(int r=1;r<4;r++){d[r]=b.rd<I>();assert(d[r]>=0);totals[r]+=d[r];}
                q+=max(I(0),g.weights[i]-d[1]-d[2]-d[3]);
                int len=b.rd<int>(),c=0;assert(0<=len&&len<n);
                I ab[4]{},prev[4]={INT64_MAX,INT64_MAX,INT64_MAX,INT64_MAX};
                for(int h=0;h<len;h++){
                    int x=b.rd<int>(),r=x&3,j=x>>2;
                    assert(1<=r&&r<=3&&0<=j&&j<n&&j!=i&&used[j]!=i);used[j]=i;
                    if(r==1)assert(!c);else c++;
                    if(r<3){
                        I u=b.rd<I>();
                        assert(u>0&&u<=min(g.weights[i],g.weights[j])&&u<=prev[r]);prev[r]=u;
                        if(r==2)assert(__int128(u)*3000>=g.weights[i]);
                        ab[r]+=u;
                    }
                    nums[r]++;
                }
                assert(c<=192&&ab[1]==d[1]&&ab[2]<=d[2]);
                low+=ab[2];high+=ab[2]+d[3];
            }
            b.done(82741391);assert(q==clip&&low<=sel&&sel<=high&&rem==p[2]+p[3]);
            for(int r=1;r<4;r++){
                int tag,rank;I tc,z,skip,l;
                log>>word>>tag>>rank>>tc>>z>>skip>>l;
                assert(log&&word=="COST"&&tag==m&&rank==r&&l==nums[r]&&p[r]==totals[r]);
                listed[r]+=l;sum[r]+=totals[r];
            }
            string tmp;int tag;log>>word>>tag>>tmp>>tmp;assert(word=="TIME"&&tag==m);
            masks++;owners+=n;potential+=sel;
        }
    }
    assert(masks==136);
    cout<<"PASS masks "<<masks<<" kept "<<owners<<" sum of selected bounds "<<potential<<endl;
    for(int r=1;r<=3;r++)cout<<r<<" listed "<<listed[r]<<" loss "<<sum[r]<<endl;
}
