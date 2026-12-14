// The basis need not be independent. All row replacements are reversible.
struct Flat {
    Vec row[39];
    int r;
    void push(const Mat &f){
        assert(r<=36);
        for(int i=0;i<3;i++){
            Vec v{};
            for(int j=0;j<11;j++)v[j]=f.a[i][j];
            v[RHS]=f.b[i];row[r++]=v;
        }
    }
    // Shorten via integral additions, rejecting impossible sign constraints.
    bool reduce(){
        int size[39];
        for(int i=0;i<r;i++)size[i]=norm(row[i]&maskv(ALL));
        for(bool changed=true;changed;){
            changed=false;
            for(int i=0;i<r;i++){
                int m=size[i],other=-1,s=0;
                Vec v=row[i]&maskv(ALL);
                for(int j=0;j<r;j++)if(i!=j&&size[j]<2*m){
                    Vec w=row[j]&maskv(ALL);
                    int a=norm(v+w),b=norm(v-w);
                    if(min(a,b)<m){m=min(a,b);other=j;s=a<b?1:-1;}
                }
                if(other==-1)continue;
                changed=true;
                row[i]+=row[other]*s;size[i]=m;
                bounded(row[i]);
                if((row[i][RHS]>0&&!(pos(row[i])&ALL))||
                   (row[i][RHS]<0&&!(neg(row[i])&ALL)))return false;
                if(!m){--r;row[i]=row[r];size[i]=size[r];--i;}
            }
        }
        return true;
    }
    I count(int cap)const{
        System t;
        t.m=ALL;t.x[0]=-maskv(ALL);t.x[0][RHS]=cap;
        assert(r+1<=int(size(t.x)));
        for(int i=0;i<r;i++)t.x[i+1]=row[i];
        return t.solve(r,EXACT);
    }
};
struct Numbers {I zero,unique;};
struct Candidate {int id;I vol;};
struct Stats {I tries[14]{},hits[14]{},full[14]{},skips[14]{};};
// Only proven empty pairs set bits. During a parallel wave each worker
// writes its own row, and all workers read only completed earlier waves.
struct EmptyPairs {
    int start,complete;
    vector<int> index;
    vector<vector<U>> bits;
    void init(int size, const vector<Candidate>& a,int lo,int hi){
        start=complete=lo;index.assign(size,-1);bits.resize(hi-lo);
        for(int i=0;i<hi;i++)index[a[i].id]=i;
    }
    bool skip(int x,int y)const{
        int i=index[x],j=index[y];if(i<j)swap(i,j);
        if(i<start||i>=complete)return false;
        return (bits[i-start][j>>6]>>(j&63))&1;
    }
    void record(int i,int j){
        assert(i>j && i>=complete);bits[i-start][j>>6]|=U(1)<<(j&63);
    }
};
struct Enumerator {
    int cap;
    const vector<Mat> &forms;
    Stats stats;
    EmptyPairs *graph=nullptr;
    int root=-1;
    // Return counts with 0 and exactly 1 hits among cand, inside P.
    // At the root we split off the first hit loop by distributing its terms.
    Numbers counts(const Flat &p, I total, const vector<Candidate> &cand,
                   int stop, int depth, bool needOne, int last=-1){
        assert(depth<=12);
        if(stop==0)return {total,0};
        vector<Candidate> children;
        int full=0;
        for(int i=0;i<stop;i++){
            int j=cand[i].id;
            if(graph && depth>1 && graph->skip(last,j)){stats.skips[depth]++;continue;}
            Flat f;f.r=p.r;copy_n(p.row,p.r,f.row);f.push(forms[j]);
            stats.tries[depth]++;
            I mass=f.reduce()?f.count(cap):0;
            if(!mass){
                if(graph && depth==1)graph->record(root,i);
                continue;
            }
            assert(mass<=min(total,cand[i].vol));stats.hits[depth]++;
            if(mass==total){
                stats.full[depth]++;
                if(++full>int(needOne))return {0,0};
            }else children.push_back({j,mass});
        }
        I z=total,u=0;
        // Put large flats first to detect absorption quickly.
        sort(children.begin(),children.end(),[](auto a,auto b){return a.vol>b.vol;});
        for(int i=0;i<int(children.size()) && (z || (needOne&&!full && u));i++){
            auto a=children[i];
            Numbers sub{a.vol,0};
            if(i>0){
                Flat f;f.r=p.r;copy_n(p.row,p.r,f.row);f.push(forms[a.id]);assert(f.reduce());
                sub=counts(f,a.vol,children,i,depth+1,needOne&&!full,a.id);
            }
            assert(z>=sub.zero && (!needOne || full || u>=sub.unique));
            z-=sub.zero;
            if(needOne&&!full)u=plus_count(u,sub.zero)-sub.unique;
        }
        return full ? Numbers{0,z} : Numbers{z,u};
    }
};
I exact_mask(int n,int m,int lo,int hi,int step=1000000,bool use_graph=false){
    assert(n>=11&&n<=113 && m<=ALL && pc(m)==3);
    Clock t;auto &forms=source[m];int cap=n-11;
    vector<Candidate> cand;
    I volume=0;
    for(int i=0;i<(int)forms.size();i++){
        I v=single_count(forms[i],cap);
        if(v)cand.push_back({i,v}),volume+=v;
    }
    sort(cand.begin(),cand.end(),[](auto a,auto b){return a.vol!=b.vol?a.vol>b.vol:a.id<b.id;});
    if(!hi)hi=cand.size();
    assert(0<=lo && lo<=hi && hi<=(int)cand.size());
    if(n<=13 && cand.empty())return 0;
    printf("EXACT n=%d mask=%d V=%ld active=%zu range=[%d,%d)\n",n,m,volume,cand.size(),lo,hi);fflush(stdout);
    int end=hi;
    EmptyPairs graph;
    if(use_graph)graph.init(forms.size(),cand,lo,hi);
    I sum=0;
    for(;lo<end;lo=hi){
    hi=min(end,lo+step);
    Clock section;
    I plus=0,minus=0,covered=0;
    Stats st[4]{};
    #pragma omp parallel for schedule(dynamic,1) reduction(+:plus,minus,covered)
    for(int i=lo;i<hi;i++){
        auto a=cand[i];
        Flat f;f.r=0;f.push(forms[a.id]);assert(f.reduce());
        Enumerator e{cap,forms,{}};
        if(use_graph){
            e.graph=&graph;e.root=i;
            graph.bits[i-graph.start].resize((i+63)/64);
        }
        Numbers ans=e.counts(f,a.vol,cand,i,1,true);
        assert(ans.zero+ans.unique<=a.vol);
        plus+=ans.zero;minus+=ans.unique;covered+=a.vol;
        auto &s=st[omp_get_thread_num()];
        for(int d=1;d<=12;d++){
            s.tries[d]+=e.stats.tries[d];s.hits[d]+=e.stats.hits[d];s.full[d]+=e.stats.full[d];
            s.skips[d]+=e.stats.skips[d];
        }
    }
    if(use_graph)graph.complete=hi;
    for(int d=1;d<=12;d++){
        I a=0,b=0,c=0,q=0;
        for(auto&s:st)a+=s.tries[d],b+=s.hits[d],c+=s.full[d],q+=s.skips[d];
        if(a||q)printf("depth=%d tests=%ld hits=%ld full=%ld skipped=%ld\n",d,a,b,c,q);
    }
    printf("DELTA %d %d %d %d %ld %ld %ld %ld seconds=%.3f\n",n,m,lo,hi,covered,plus,minus,plus-minus,section.elapsed());fflush(stdout);
    sum+=plus-minus;
    }
    printf("SUMMARY m=%d delta=%ld seconds=%.3f\n",m,sum,t.elapsed());fflush(stdout);
    return sum;
}
