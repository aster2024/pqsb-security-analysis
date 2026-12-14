// Split one high-degree outer term. Branch ordering uses an explicit
// tie break, so disjoint ranges can also be computed in separate processes.
void branch(int m,int i,int step,int lo,int hi){
    assert(m<=ALL && pc(m)==3 && step>0);
    const auto &forms=source[m];
    vector<I> mass(forms.size());
    #pragma omp parallel for schedule(dynamic,64)
    for(int j=0;j<(int)forms.size();j++)mass[j]=single_count(forms[j],102);
    vector<Candidate> order,children;
    I total=0;
    for(int j=0;j<(int)forms.size();j++)if(mass[j]){
        order.push_back({j,mass[j]});total+=mass[j];
    }
    auto cmp=[](Candidate a,Candidate b){return a.vol!=b.vol?a.vol>b.vol:a.id<b.id;};
    sort(order.begin(),order.end(),cmp);
    assert(i>=0 && i<(int)order.size());
    Candidate root=order[i];
    int full=0;
    vector<I> weight(i);
    #pragma omp parallel for schedule(dynamic,32)
    for(int j=0;j<i;j++){
        Flat f;f.r=0;f.push(forms[root.id]);f.push(forms[order[j].id]);
        if(f.reduce())weight[j]=f.count(102);
    }
    for(int j=0;j<i;j++)if(weight[j]){
        assert(weight[j]<=min(root.vol,order[j].vol));
        if(weight[j]==root.vol)++full;
        else children.push_back({order[j].id,weight[j]});
    }
    sort(children.begin(),children.end(),cmp);
    if(full>=2)children.clear();
    int n=children.size();
    printf("NODE 113 %d %zu %ld %d %ld %d %d\n",m,order.size(),total,i,root.vol,full,n);fflush(stdout);
    if(!hi)hi=n;
    hi=min(hi,n);assert(0<=lo && lo<=hi);
    for(int l=lo;l<hi;l+=step){
        int h=min(hi,l+step);
        Clock t;
        I added=0,removed=0,tests=0;
        #pragma omp parallel for schedule(dynamic,1) reduction(+:added,removed,tests)
        for(int j=l;j<h;j++){
            auto a=children[j];Flat f;f.r=0;
            f.push(forms[root.id]);f.push(forms[a.id]);assert(f.reduce());
            Enumerator e{102,forms,{}};
            Numbers s=e.counts(f,a.vol,children,j,2,!full);
            added+=s.zero;removed+=s.unique;
            for(int d=2;d<=12;d++)tests+=e.stats.tries[d];
        }
        assert(added<=root.vol && removed<=root.vol);
        printf("PIECE 113 %d %d %d %d %ld %ld %ld seconds=%.3f\n",
               m,i,l,h,added,removed,tests,t.elapsed());fflush(stdout);
    }
}
