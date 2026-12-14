#define main old_main
#include "../count_cert.cpp"
#undef main
#include <string>
constexpr U magic=71213813094ULL;
void save(const char* path){
 Clock timer;
 init_choose(); enumerate();
 vector<Mat*> ptr;
 for(auto &g:source)for(auto &v:g)ptr.push_back(&v);
 vector<I> vol(ptr.size());
 #pragma omp parallel for schedule(dynamic,64)
 for(int k=0;k<(int)ptr.size();k++)vol[k]=single_count(*ptr[k],102);
 assert(accumulate(vol.begin(),vol.end(),I(0))==volume(113));
 auto f=fopen(path,"wbx");assert(f);
 auto write=[&](const auto&x){assert(fwrite(&x,sizeof(x),1,f)==1);};
 write(magic);
 int k=0;
 for(int m=0;m<=ALL;m++){
   auto&g=source[m];U n=g.size();write(n);
   if(n){
     assert(fwrite(g.data(),sizeof(Mat),n,f)==n);
     assert(fwrite(vol.data()+k,sizeof(I),n,f)==n);
     k+=n;
   }
 }
 write(magic);assert(!fclose(f));
 printf("prepared %d in %.3f seconds\n",k,timer.elapsed());
}
vector<I> masses[2048];
void restore(const char* path){
 init_choose();
 auto f=fopen(path,"rb");assert(f);
 auto read=[&](){U x;assert(fread(&x,sizeof(x),1,f)==1);return x;};
 assert(read()==magic);
 I vs=0,ks=0,ns=0,nk=0;
 for(int m=0;m<=ALL;m++){
   U n=read();assert(n<=241920);
   auto&g=source[m];g.resize(n);
   auto&v=masses[m];v.resize(n);
   if(n){
     assert(fread(g.data(),sizeof(Mat),n,f)==n);
     assert(fread(v.data(),sizeof(I),n,f)==n);
     for(auto x:v){
       assert(0<=x && x<=chooseN[113][11]);ns+=x>0;vs=plus_count(vs,x);
       if(x>=MIN_MASS)ks=plus_count(ks,x),nk++;
     }
   }
 }
 assert(read()==magic&&fgetc(f)==EOF&&!ferror(f));assert(!fclose(f));
 assert(vs==V113&&ks==10167456460957278LL&&ns==7376503&&nk==3350757);
}
#ifndef SKIP_MAIN
int main(int argc,char**argv){assert(argc==2);omp_set_num_threads(min(4,omp_get_max_threads()));save(argv[1]);restore(argv[1]);}
#endif
