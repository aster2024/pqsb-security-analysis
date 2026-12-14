// The three affine equations are indexed by sorted tag, regardless of role.
struct ByTag {
    int idx[3];
    ByTag(const Mat &a,int m){
        for(int j=0;j<3;j++){
            int k=__builtin_ctz((unsigned)m);m&=m-1;
            int h=-1;
            for(int i=0;i<3;i++){
                int c=a.a[i][k]-(k==10?0:a.a[i][k+1]);
                if(c){assert(c==-1&&h<0);h=i;}
            }
            assert(h>=0);idx[j]=h;
        }
    }
    U pack(const Mat &a,int i)const{
        // Biased digits in base 16. A sum or difference of two rows
        // is injectively encoded (use pack(i) + offset - pack(j)).
        int k=idx[i];U v=128+a.b[k];
        for(int j=0;j<11;j++){
            int c=a.a[k][j];assert(-2<=c&&c<=2);v=v*16+4+c;
        }
        return v;
    }
};
constexpr U bias=(U(128)<<44)+0x44444444444ULL;
struct Key {
    U a,b;
    int id;
    bool operator<(const Key&w)const{
        return a!=w.a?a<w.a:b!=w.b?b<w.b:id<w.id;
    }
};
void rank_one(int m,int n,int expected){
    assert(m<=ALL && pc(m)==3);
    Clock t;
    auto &all=source[m];
    int cap=n-11;
    I cut=n==113?MIN_MASS:2;
    vector<I> v(all.size());
    I total=0,kept=0;
    vector<int> ids;
    for(int i=0;i<int(all.size());i++){
        v[i]=single_count(all[i],cap);
        if(!v[i])continue;
        ids.push_back(i);
        total+=v[i];if(v[i]>=cut)kept+=v[i];
    }
    int z=ids.size();if(!z){assert(expected<=0);return;}
    double time0=t.elapsed();
    vector<array<U,3>> code(all.size());
    vector<vector<Candidate>> neighbors(all.size());
    vector<Key> keys(z);
    I tests=0,edges=0;
    for(int i:ids){
        ByTag h(all[i],m);
        for(int k=0;k<3;k++)code[i][k]=h.pack(all[i],k);
    }
    for(int d=0;d<3;d++)for(int s=-1;s<=1;s++){
        // Keep row d, and either a second row or a signed combination.
        for(int j=0;j<z;j++){
            int i=ids[j];auto w=code[i];
            U a=w[(d+1)%3],b=w[(d+2)%3];
            keys[j]={w[d],s==0?a:(s==1?a+b:a+bias-b),i};
        }
        sort(keys.begin(),keys.end());
        for(int b=0,e;b<z;b=e){
            for(e=b+1;e<z&&keys[e].a==keys[b].a&&keys[e].b==keys[b].b;e++);
            for(int l=b;l<e;l++)for(int u=l+1;u<e;u++){
                int i=keys[l].id,j=keys[u].id;
                assert(code[i]!=code[j]);tests++;
                Flat f;f.r=0;f.push(all[i]);f.push(all[j]);
                if(!f.reduce())continue;
                I mass=f.count(cap);
                if(!mass)continue;
                edges++;
                assert(mass<=min(v[i],v[j]));
                neighbors[i].push_back({j,mass});neighbors[j].push_back({i,mass});
            }
        }
    }
    if(n==113){
        printf("EDGES %d %d %ld %ld single=%.3f paired=%.3f\n",m,z,tests,edges,time0,t.elapsed());fflush(stdout);
    }
    I save=0,correction=0,upper=0,loss=0,largest=0;
    Enumerator e{cap,all,{}};
    for(int i:ids){
        auto &p=neighbors[i];largest=max(largest,I(p.size()));
        if(p.empty()){upper+=v[i];continue;}
        auto first=[&](int j){return v[i]>=cut?v[j]>=cut:v[j]<cut&&j<i;};
        sort(p.begin(),p.end(),[&](auto a,auto b){
            if(first(a.id)!=first(b.id))return first(a.id)>first(b.id);
            return a.vol!=b.vol?a.vol>b.vol:a.id<b.id;
        });
        I left=v[i];
        for(int j=0;j<(int)p.size();j++){
            auto a=p[j];assert(j==0||a.id!=p[j-1].id);
            I fresh=left?a.vol:0;
            if(j && left){
                Flat f;f.r=0;f.push(all[i]);f.push(all[a.id]);assert(f.reduce());
                fresh=e.counts(f,a.vol,p,j,1,false).zero;
            }
            assert(fresh<=left);left-=fresh;
            if(first(a.id)){
                if(v[i]>=cut)correction+=a.vol-fresh;
                else save+=fresh;
            }
        }
        loss+=v[i]-left;upper+=left;
    }
    assert(upper+loss==total && save<=total-kept);
    if(n<14){
        I realsave=0,corr=0,up=0;
        for(int i:ids){
            Bits a=incidence(all[i]),seen=0,earlier=0;I value=0;
            for(auto b:neighbors[i]){
                Bits w=incidence(all[b.id])&a;assert(size128(w)==b.vol);
                seen|=w;
                if(v[i]<cut && v[b.id]<cut && b.id<i)earlier|=w;
                if(v[i]>=cut&&v[b.id]>=cut)value+=b.vol,earlier|=w;
            }
            if(v[i]<cut)realsave+=size128(earlier);
            else corr+=value-size128(earlier);
            up+=size128(a&~seen);
        }
        assert(save==realsave && corr==correction && up==upper && upper>=expected);
    }
    printf("ONE %d %d %d %ld %ld %ld %ld %ld %ld %ld %ld sec=%.3f\n",
        n,m,z,total,kept,tests,edges,largest,save,correction,upper,t.elapsed());fflush(stdout);
}
