#define SKIP_MAIN
#include "prepare.cpp"
#include <cstdlib>
#include <string>
#include "../prefix_exact.hpp"
#include "../prefix_rankone.hpp"
constexpr U stamp=82741391;
struct Input {
    FILE*f;
    Input(const string&path){f=fopen(path.c_str(),"rb");assert(f&&get<U>()==stamp);}
    template<class T>T get(){T x;assert(fread(&x,sizeof(T),1,f)==1);return x;}
    void finish(){assert(get<U>()==stamp&&fgetc(f)==EOF&&!ferror(f));assert(!fclose(f));}
};
struct Line {
    I loss[4]{};
    vector<Candidate> prime,other,external;
};
struct Result {
    I used=0,tries=0,hits=0,recover=0,lower=0,gain=0,extra=0,skips=0;
    void add(const Result&v){
        used+=v.used;tries+=v.tries;hits+=v.hits;
        recover+=v.recover;lower+=v.lower;gain+=v.gain;extra+=v.extra;skips+=v.skips;
    }
};
struct Mask {
    int n,m,cap;I cut,kept=0;const vector<Mat>&a;const vector<I>&v;
    vector<int> ids,index;
    vector<Bits> points;
    Bits oneOnly=0;
    vector<Line> c;
    Mask(int mask,int N):n(N),m(mask),cap(n-11),cut(n==113?MIN_MASS:1),a(source[m]),v(masses[m]){
        index.resize(a.size(),-1);
        for(int i=0;i<int(a.size());i++)if(v[i]>=cut){
            index[i]=ids.size();ids.push_back(i);kept+=v[i];
        }
        c.resize(ids.size());
        if(n<113){
            points.resize(a.size());Bits seen=0,dup=0;
            for(int i:ids){
                points[i]=incidence(a[i]);
                dup|=seen&points[i];seen|=points[i];
            }
            oneOnly=seen&~dup;
        }
    }
    void load(const string&dir){
        Input f(dir+"/"+to_string(m)+".bin");
        assert(f.get<int>()==m&&f.get<int>()==int(c.size()));
        int shift=f.get<int>(),limit=f.get<int>();assert(shift>=0&&shift<=4&&limit>=0&&limit<=5000);
        for(int i=0;i<int(c.size());i++){
            Line&t=c[i];
            assert(f.get<int>()==ids[i]&&f.get<I>()==v[ids[i]]);
            for(int r=1;r<=3;r++){t.loss[r]=f.get<I>();assert(t.loss[r]>=0);}
            int len=f.get<int>();assert(len>=0&&len<=int(c.size()));
            I sum1=0,sum2=0;
            for(int k=0;k<len;k++){
                int val=f.get<int>();int j=val/4,r=val%4;
                assert(j>=0&&j<int(ids.size())&&i!=j&&r>=1&&r<=3);
                I w=r==3?-1:f.get<I>();
                if(r<3)assert(w>0&&w<=min(v[ids[i]],v[ids[j]]));
                if(r==1){sum1+=w;t.prime.push_back({ids[j],w});}
                else{if(r==2)sum2+=w;t.other.push_back({ids[j],w});}
            }
            assert(sum1==t.loss[1]&&sum2<=t.loss[2]);
        }
        f.finish();
    }
    // Recover rank-one neighbors of K outside K.
    void external(){
        if(n<113)return;
        vector<array<U,3>> code(a.size());
        vector<Key> keys;
        for(int i=0;i<int(a.size());i++)if(v[i]){
            ByTag y(a[i],m);for(int j=0;j<3;j++)code[i][j]=y.pack(a[i],j);
            keys.push_back({0,0,i});
        }
        vector<pair<int,int>> jobs;
        for(int d=0;d<3;d++)for(int s=-1;s<=1;s++){
            for(auto&h:keys){
                auto&w=code[h.id];
                U x=w[(d+1)%3],y=w[(d+2)%3];h.a=w[d];h.b=s==0?x:s==1?x+y:x+bias-y;
            }
            sort(keys.begin(),keys.end());
            for(int b=0,e;b<int(keys.size());b=e){
                for(e=b+1;e<int(keys.size())&&keys[e].a==keys[b].a&&keys[e].b==keys[b].b;e++);
                for(int i=b;i<e;i++)if(index[keys[i].id]>=0)for(int j=b;j<e;j++)if(index[keys[j].id]<0)
                    jobs.emplace_back(keys[i].id,keys[j].id);
            }
        }
        vector<I> weight(jobs.size());
        #pragma omp parallel for schedule(dynamic,64)
        for(int k=0;k<int(jobs.size());k++){
            auto[i,j]=jobs[k];Flat x;x.r=0;x.push(a[i]);x.push(a[j]);
            if(x.reduce())weight[k]=x.count(cap);
        }
        for(int k=0;k<int(jobs.size());k++)if(weight[k]){
            auto[i,j]=jobs[k];assert(weight[k]<=min(v[i],v[j]));
            c[index[i]].external.push_back({j,weight[k]});
        }
    }
    Result analyze(int i,int limit,bool exact) const;
    void run(int limit,bool exact,int stride);
};
Result Mask::analyze(int i,int limit,bool exact) const{
    int owner=ids[i];I val=v[owner];auto&t=c[i];Result s;
    vector<Candidate> list=t.prime;
    list.insert(list.end(),t.external.begin(),t.external.end());
    Enumerator e{cap,a,{}};
    I primary=0,loss1=0;
    for(int j=0;j<int(list.size());j++){
        auto z=list[j];I fresh=z.vol;
        if(j){
            Flat x;x.r=0;x.push(a[owner]);x.push(a[z.id]);assert(x.reduce());
            fresh=e.counts(x,z.vol,list,j,1,false).zero;
        }
        if(j<int(t.prime.size()))loss1+=fresh;
        primary+=fresh;
    }
    assert(0<=loss1&&loss1<=t.loss[1]&&loss1<=primary&&primary<=val);
    s.recover=t.loss[1]-loss1;
    int first=int(list.size());
    I gross=t.loss[2]+t.loss[3],actual=0;
    for(int l=0;l<min(limit,int(t.other.size()));l++){
        auto z=t.other[l];Flat x;x.r=0;x.push(a[owner]);x.push(a[z.id]);
        if(!x.reduce()){assert(z.vol==-1);continue;}
        if(z.vol==-1)z.vol=x.count(cap);
        if(!z.vol)continue;
        assert(z.vol<=min(val,v[z.id]));
        actual+=z.vol;
        int j=list.size();I overlap=0,fresh=z.vol;
        if(exact){
            vector<Candidate> reorder=list;
            rotate(reorder.begin()+t.prime.size(),reorder.begin()+first,reorder.end());
            int inner=j-int(t.external.size());
            overlap=z.vol-e.counts(x,z.vol,reorder,inner,1,false).zero;
            fresh=t.external.empty()?z.vol-overlap:e.counts(x,z.vol,reorder,j,1,false).zero;
        }else{
            for(int k=0;k<j;k++){
                if(a[z.id].key==a[list[k].id].key){s.skips++;continue;}
                Flat y;y.r=x.r;copy_n(x.row,x.r,y.row);y.push(a[list[k].id]);
                s.tries++;if(!y.reduce())continue;
                I w=y.count(cap);if(!w)continue;
                assert(w<=min(z.vol,list[k].vol));s.hits++;
                fresh=max(I(0),fresh-w);
                if(k<int(t.prime.size())||k>=first)overlap=max(overlap,w);
            }
        }
        s.used++;s.extra+=overlap;s.gain+=fresh;
        list.push_back(z);
    }
    assert(s.gain<=val-primary&&s.extra<=actual&&actual<=gross);
    s.lower=max(I(0),val-loss1-gross+s.extra);
    if(n<113){
        Bits all=points[owner],r=0;
        for(auto b:t.prime)r|=points[b.id];
        I real=size128(all&oneOnly);
        assert(loss1==size128(all&r)&&s.lower<=real&&real<=val-primary-s.gain);
        if(exact&&limit>=int(t.other.size())&&int(t.other.size())<192)
            assert(real==val-primary-s.gain&&real==s.lower);
    }
    return s;
}
void Mask::run(int limit,bool exact,int stride){
    Clock t;
    vector<int> pick;
    for(int i=0;i<int(c.size());i++)if(mix(i+U(m)*1000000)%stride==0)pick.push_back(i);
    int z=pick.size();Result st[4];
    #pragma omp parallel for schedule(dynamic,8)
    for(int k=0;k<z;k++)st[omp_get_thread_num()].add(analyze(pick[k],limit,exact));
    Result s;for(auto&w:st)s.add(w);
    assert(s.lower+s.gain<=kept);
    printf("%s %d %d %ld %ld %ld %ld %ld %ld\n",stride==1?"COVER":"TRIAL",m,limit,s.used,s.tries,s.hits,s.recover,s.lower,s.gain);
    printf("POST %d %d %d %ld %ld seconds=%.3f\n",m,z,stride,s.extra,s.skips,t.elapsed());fflush(stdout);
}
int main(int argc,char**argv){
    assert(argc>=6);
    omp_set_dynamic(0);omp_set_num_threads(min(4,omp_get_max_threads()));
    int limit=integer(argv[2]),stride=integer(argv[3]),n=integer(argv[4]);
    assert(stride>=1&&(n==113||(n>=11&&n<=13)));
    const char* forms=getenv("FORMS_BIN");
    restore(forms?forms:"forms.bin");
    if(n<113){samples.clear();gaps(0,n-11,{});}
    for(int i=5;i<argc;i++){
        int m=integer(argv[i]);assert(m<=ALL&&pc(m)==3);
        if(n<113)for(int j=0;j<int(source[m].size());j++)masses[m][j]=size128(incidence(source[m][j]));
        Mask z(m,n);z.load(argv[1]);Clock t;z.external();
        printf("CROSS %d sec=%.3f\n",m,t.elapsed());fflush(stdout);
        z.run(limit,false,stride);
    }
}
