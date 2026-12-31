// rule: which half-lives and weights keep the right experts, by size of the pool. Misses a token after 150 tokens
#include <cstdio>
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <thread>
#include <atomic>
const int L=40,E=256,N=1100; typedef std::vector<float> V; std::vector<uint8_t> R; int F; std::vector<V> prior;
struct Rule{ const char* name; float h[4],w[4]; float pr; };
double run(int i,int slots,const Rule&r){ V u[4]; for(auto&x:u)x.assign(L*E,0); std::vector<int> where(L*E,-1),owner(slots,-1),stamp(slots,-10); float q[4]; for(int k=0;k<4;k++)q[k]=exp2(-1/r.h[k]); int clock=0; long miss=0; std::vector<std::pair<float,int>> o; int m[8];
  for(int t=0;t<N;t++){ for(int k=0;k<4;k++)if(r.w[k])for(auto&x:u[k])x*=q[k]; for(int l=0;l<L;l++){ clock++; const uint8_t* p=&R[((size_t(i)*N+t)*L+l)*8]; int n=0; for(int k=0;k<8;k++){int e=l*E+p[k]; for(int j=0;j<4;j++)if(r.w[j])u[j][e]+=1; if(where[e]>=0)stamp[where[e]]=clock; else m[n++]=e;} if(!n)continue; if(t>=150)miss+=n;
    o.clear(); for(int s=0;s<slots;s++) if(stamp[s]<clock-4){int e=owner[s]; float w=-1; if(e>=0){w=r.pr*prior[i][e]; for(int j=0;j<4;j++)if(r.w[j])w+=r.w[j]*u[j][e];} o.push_back({w,s});} std::partial_sort(o.begin(),o.begin()+n,o.end()); for(int k=0;k<n;k++){int s=o[k].second; if(owner[s]>=0)where[owner[s]]=-1; owner[s]=m[k];where[m[k]]=s;stamp[s]=clock;} } }
  return miss/double(N-150); }
int main(){ FILE*f=fopen("sim/routes.bin","rb"); fseek(f,0,2); size_t n=ftell(f); rewind(f); R.resize(n); fread(R.data(),1,n,f); fclose(f); F=n/(N*L*8); std::vector<V> pop(F,V(L*E)); V all(L*E); for(int i=0;i<F;i++){for(int t=0;t<N;t++)for(int l=0;l<L;l++)for(int k=0;k<8;k++)pop[i][l*E+R[((size_t(i)*N+t)*L+l)*8+k]]+=1; for(int e=0;e<L*E;e++)all[e]+=pop[i][e];} prior.resize(F); for(int i=0;i<F;i++){prior[i].resize(L*E); for(int e=0;e<L*E;e++)prior[i][e]=(all[e]-pop[i][e])/((F-1)*float(N));}
  std::vector<Rule> rules={{"now: 2 20 200 / 1 .4 .05",{2,20,200,1},{1,.4,.05,0},0},{"slower: 4 40 400",{4,40,400,1},{1,.4,.05,0},0},{"5 50 500 / 1 .4 .1",{5,50,500,1},{1,.4,.1,0},0},{"8 80 800 / 1 .3 .1",{8,80,800,1},{1,.3,.1,0},0},{"2 20 200 / 1 .4 .1",{2,20,200,1},{1,.4,.1,0},0},{"2 20 200 / 1 .6 .2",{2,20,200,1},{1,.6,.2,0},0},{"2 20 200 1000 / 1 .4 .05 .02",{2,20,200,1000},{1,.4,.05,.02},0},{"4 32 256 2000 / 1 .5 .1 .03",{4,32,256,2000},{1,.5,.1,.03},0},{"only 100",{100,1,1,1},{1,0,0,0},0},{"only 40",{40,1,1,1},{1,0,0,0},0},{"10 100 / 1 .3",{10,100,1,1},{1,.3,0,0},0},{"now + prior 1",{2,20,200,1},{1,.4,.05,0},1},{"4 40 400 / 1 .4 .05 + prior .3",{4,40,400,1},{1,.4,.05,0},.3},{"1 10 100 / 1 .4 .05",{1,10,100,1},{1,.4,.05,0},0}};
  printf("%-34s %8s %8s %8s\n","misses a token","4 GB","6 GB","8 GB"); for(auto&r:rules){ printf("%-34s",r.name); for(int slots:{2260,3390,4520}){ std::atomic<int> next{0}; std::vector<double> g(F); std::vector<std::thread> T; for(int c=0;c<10;c++)T.emplace_back([&]{for(int i;(i=next++)<F;)if(i%2==0)g[i]=run(i,slots,r);}); for(auto&t:T)t.join(); double s=0; for(double x:g)s+=x; printf(" %8.2f",s/((F+1)/2)); fflush(stdout);} puts(""); } }
