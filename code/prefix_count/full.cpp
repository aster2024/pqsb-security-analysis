#include <cstdlib>
int main(int argc,char**argv){
    assert(argc==5);
    omp_set_dynamic(false);omp_set_num_threads(min(4,omp_get_max_threads()));
    const char* forms=getenv("FORMS_BIN");
    restore(forms?forms:"forms.bin");
    if(!strcmp(argv[1],"small")){
        for(int n=11;n<=13;n++)for(int m=0;m<=ALL;m++)if(pc(m)==3){
            I q=exact_mask(n,m,0,0,64,true);
            printf("CHECK %d %d %ld\n",n,m,q);
        }
        return 0;
    }
    int m=integer(argv[1]),lo=integer(argv[2]),hi=integer(argv[3]),step=integer(argv[4]);
    assert(m<2048 && step>0);
    exact_mask(113,m,lo,hi,step,true);
}
