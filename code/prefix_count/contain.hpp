// Relative-rank basis and fraction-free containment pruning in root coordinates.
// Each block stores three equations ordered by increasing tag position.
// x holds the eight sorted root coefficients (with sorted positions subtracted);
// y holds the reordered right-hand sides; b retains the original gap coordinates.
struct Bundle {
    Block b;
    Vec x[3]{}, y[3]{};
    vector<int> lower[3];
    void setup(const Mat& f,int m){
        int tags=m;
        for(int i=0;i<3;i++){
            int t=idx(tags);tags&=tags-1;
            auto coef=[&](int j,int l){return f.a[j][l]-(l==10?0:f.a[j][l+1]);};
            int z=-1;for(int j=0;j<3;j++)if(coef(j,t)){assert(z==-1&&coef(j,t)==-1);z=j;}
            assert(z>=0);
            int k=0;for(int l=0;l<11;l++)if(!(m>>l&1)){
                x[i][k++]=coef(z,l); assert(abs(coef(z,l))<=1);
            }
            y[i]=b.rhs[z];assert(!pos(absvec(y[i])-32));
        }
    }
};
// Fraction-free elimination on D = A - B in root coordinates. Slots 8..10 track
// integer multiples of D. For a row E, slots 8..10 of reduce(E) give W with
// L * E + W * D = 0 if and only if slots 0..7 vanish.
struct Basis {
    int rank=0,p[3],d[3],L=1;
    Vec row[3];
    Basis(const Bundle&A,const Bundle&B){
        for(int j=0;j<3;j++){
            Vec v=A.x[j]-B.x[j];v[8+j]=1;
            for(int i=0;i<rank;i++)v=v*d[i]-row[i]*v[p[i]];
            int q=nz(v)&255;
            if(!q)continue;
            int k=idx(q);
            if(v[k]<0)v=-v;
            p[rank]=k;d[rank]=v[k];L*=v[k];row[rank]=v;
            ++rank;
        }
        assert(rank>0 && L<=2048);
    }
    inline Vec reduce(Vec v)const{
        v=v*d[0]-row[0]*v[p[0]];
        if(rank>=2)v=v*d[1]-row[1]*v[p[1]];
        if(rank==3)v=v*d[2]-row[2]*v[p[2]];
        return v;
    }
};
// Clear bit j of remain[i] whenever a strictly lower relative-rank witness C
// satisfies S_owner \cap S_other \subseteq S_C on that right-hand-side pair.
template<bool first>
void prune(const vector<Bundle>&g,int a,int b,const Basis&f,int *remain){
    auto&A=g[a];auto&B=g[b];auto&O=first?A:B;
    for(int r=1;r<f.rank;r++)for(int c:O.lower[r]){
        auto&C=g[c]; Vec W[3];bool good=true;
        for(int i=0;i<3;i++){
            W[i]=f.reduce(O.x[i]-C.x[i]);
            if(nz(W[i])&255){good=false;break;}
        }
        if(!good)continue;
        assert(c!=a&&c!=b);
        Vec va[3],vb[3],vc[3];int k=0;
        for(int i=0;i<3;i++){
            assert(!pos(absvec(W[i])-32767));
            va[i]=first?A.y[i]*f.L:Vec{};
            vb[i]=first?Vec{}:B.y[i]*f.L;
            for(int j=0;j<3;j++){
                va[i]+=A.y[j]*W[i][8+j];vb[i]-=B.y[j]*W[i][8+j];
            }
            vc[i]=C.y[i]*f.L;
            if(nz(vb[i]))k=i;
        }
        const int l=(k+1)%3,h=(k+2)%3;
        for(int i=0;i<A.b.n;i++)if(remain[i]){
            for(int j=0;j<C.b.n && remain[i];j++){
                int q=remain[i]&~nz(vb[k]+va[k][i]-vc[k][j]);
                if(!q)continue;
                q&=~nz(vb[l]+va[l][i]-vc[l][j]);
                q&=~nz(vb[h]+va[h][i]-vc[h][j]);
                remain[i]&=~q;
            }
        }
    }
}
