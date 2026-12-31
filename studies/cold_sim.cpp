// cold: misses a token when the pool starts with what 50 tokens of a question used, with and without popular experts put in beforehand
#include <cstdio>
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <thread>
const int L=40,E=256,N=1100; typedef std::vector<float> V;
int main(int c,char**v){ std::vector<uint8_t> R; FILE*f=fopen("sim/routes.bin","rb"); fseek(f,0,2); size_t n=ftell(f); rewind(f); R.resize(n); fread(R.data(),1,n,f); fclose(f); int F=n/(N*L*8);
  std::vector<V> pop(F,V(L*E)); V all(L*E); for(int i=0;i<F;i++){ for(int t=0;t<N;t++)for(int l=0;l<L;l++)for(int k=0;k<8;k++) pop[i][l*E+R[((size_t(i)*N+t)*L+l)*8+k]]+=1; for(int e=0;e<L*E;e++) all[e]+=pop[i][e]; }
  const char* names[]={"empty","popular in","popular in, and a say in who leaves"}; int edges[]={0,100,200,400,1050};
  for(int slots:{2260,3390,4520,5085}) for(int way=0;way<3;way++){ double miss[4]={0}; std::vector<std::thread> T; std::vector<std::vector<double>> got(F,std::vector<double>(4));
    for(int i=0;i<F;i++) T.emplace_back([&,i]{ V p(L*E); for(int e=0;e<L*E;e++) p[e]=(all[e]-pop[i][e])/((F-1)*double(N)); float al=way==2?atof(c>1?v[1]:"1"):0; V u[3]; for(auto&x:u)x.assign(L*E,0); std::vector<int> where(L*E,-1),owner(slots,-1); std::vector<int> stamp(slots,-10);
      if(way){ std::vector<int> o(L*E); for(int e=0;e<L*E;e++)o[e]=e; std::sort(o.begin(),o.end(),[&](int a,int b){return p[a]>p[b];}); for(int s=0;s<slots;s++){owner[s]=o[s];where[o[s]]=s;} }
      float h[3]={2,20,200},q[3]; for(int k=0;k<3;k++)q[k]=exp2(-1/h[k]); int clock=0;
      for(int t=0;t<N;t++){ for(int k=0;k<3;k++)for(auto&x:u[k])x*=q[k]; for(int l=0;l<L;l++){ clock++; const uint8_t* r=&R[((size_t(i)*N+t)*L+l)*8]; std::vector<int> m; for(int k=0;k<8;k++){int e=l*E+r[k]; for(auto&x:u)x[e]+=1; if(where[e]>=0)stamp[where[e]]=clock; else m.push_back(e);} if(m.empty())continue;
          std::vector<std::pair<float,int>> o; for(int s=0;s<slots;s++) if(stamp[s]<clock-4){int e=owner[s]; o.push_back({e<0?-1:u[0][e]+.4f*u[1][e]+.05f*u[2][e]+al*p[e],s});} std::partial_sort(o.begin(),o.begin()+m.size(),o.end());
          for(size_t k=0;k<m.size();k++){int s=o[k].second; if(owner[s]>=0)where[owner[s]]=-1; owner[s]=m[k];where[m[k]]=s;stamp[s]=clock;} int tt=t-50; if(tt>=0)for(int b=0;b<4;b++)if(tt<edges[b+1]){got[i][b]+=m.size();break;} } } });
    for(auto&t:T)t.join(); for(auto&g:got)for(int b=0;b<4;b++)miss[b]+=g[b]/F/(edges[b+1]-edges[b]); printf("%d slots (%.0f GB) %-38s misses a token: 0-100 %5.1f | 100-200 %5.1f | 200-400 %5.1f | 400-1050 %5.1f\n",slots,slots*1769472/1e9,names[way],miss[0],miss[1],miss[2],miss[3]); fflush(stdout);} }
