// Separate rank-2 volumes from the mixed rank-2 and rank-3 budgets in saved block receipts.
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
};
int main(int argc,char**argv){
    string blocks_dir=argc>1?argv[1]:"blocks";
    vector<string> logs;
    if(argc>2){
        for(int i=2;i<argc;i++)logs.emplace_back(argv[i]);
    }else{
        logs.emplace_back("logs/pairs.log");
    }
    for(const auto&log_path:logs){
        ifstream log(log_path);assert(log);
        string word;
        while(log>>word){
            int N,m,n,nb;I b,w,p1,p2,p3,clip,z,rr,sel;
            assert(word=="PAIR");
            log>>N>>m>>n>>nb>>b>>w>>p1>>p2>>p3>>clip>>z>>rr>>sel;
            assert(N==113&&p2+p3==rr&&sel<=rr&&w>sel);
            Reader r(blocks_dir+"/"+to_string(m)+".bin");
            assert(r.rd<U>()==82741391 && r.rd<int>()==m && r.rd<int>()==n);
            assert(r.rd<int>()==1 && r.rd<int>()==300);
            I a=0,d=0,e=0,sole=0,H=0,S=0,floor=0,n2=0,n3=0;
            I price=0,tight=0;
            vector<int> seen(n,-1);
            for(int i=0;i<n;i++){
                int id=r.rd<int>();I v=r.rd<I>(),x=r.rd<I>(),y=r.rd<I>(),z=r.rd<I>();
                assert(id>=0&&v>=450000000&&x>=0&&y>=0&&z>=0);
                a+=x;d+=y;e+=z;H+=v;sole+=max(I(0),v-x-y-z);floor+=max(I(0),v-x-y);
                int len=r.rd<int>();assert(0<=len&&len<n);
                I one=0,two=0,last=v;
                int other=0,third=0;
                for(int j=0;j<len;j++){
                    int h=r.rd<int>(),t=h&3,k=h>>2;
                    assert(1<=t&&t<=3&&0<=k&&k<n&&k!=i&&seen[k]!=i);seen[k]=i;
                    if(t==1)one+=r.rd<I>();
                    if(t==2){I q=r.rd<I>();assert(q<=last&&3000*q>=v);last=q;two+=q;n2++;other++;}
                    if(t==3)n3++,other++,third++;
                }
                assert(one==x&&two<=y);S+=two;
                assert(other<=192);
                if(other==192)++tight;
                price+=min(other==192?last:(v-1)/3000,z/(third+1));
            }
            assert(r.rd<U>()==82741391&&r.offset==r.a.size());
            assert(a==p1&&d==p2&&e==p3&&H==w&&sole==clip&&sel>=S&&sel-S<=p3);
#ifdef EXTRA
            printf("PRICE %d %ld %ld\n",m,price,tight);
#else
            printf("LIST %d %ld %ld %ld %ld %ld %ld\n",m,sel,S,sel-S,floor,n2,n3);
#endif
            for(int j=1;j<=3;j++){
                I k,t,c,h;int tag,rank;
                log>>word>>tag>>rank>>k>>t>>c>>h;
                assert(log&&word=="COST"&&tag==m&&rank==j);
                if(j==2)assert(h==n2);
                if(j==3)assert(h==n3);
            }
            string first,last;int u;
            log>>word>>u>>first>>last;assert(log&&word=="TIME"&&u==m);
        }
    }
}
