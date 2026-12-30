// cache_sim: misses per token of an expert cache on recorded routes (tokens x 40 layers x 8 experts, bytes)
// policies: lru one pool for all layers; lru equal share per layer; lfu with decay, one pool; belady (knows the future), the floor
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <queue>
#include <string>
#include <thread>
#include <vector>
using namespace std; const int L=40,E=256,K=8; const double MB=1.769472;
int main(int c,char**v){ vector<string> out(64); vector<thread> th; int n=0;
 for(int f=1;f<c;f++){ ifstream in(v[f],ios::binary); vector<uint8_t> all((istreambuf_iterator<char>(in)),{}); static vector<uint8_t> R[8]; R[f].assign(all.begin()+128,all.end());
  for(double gb:{2.,3.,4.,5.,6.,7.,8.}){ int id=n++; th.emplace_back([=,&out]{ auto&r=R[f]; int T=r.size()/(L*K),S=gb*1000/MB,W=T/3; char b[400]; string s;
   snprintf(b,400,"%-10s %.0f GB %4d slots | miss per token: ",string(v[f]).substr(string(v[f]).rfind('/')+1).c_str(),gb,S); s=b;
   for(int pol=0;pol<4;pol++){ vector<double> key(L*E,-1); vector<char> has(L*E,0); vector<int> cnt(L,0); int used=0; long miss=0; vector<vector<int>> fut; vector<size_t> at;
    if(pol==3){fut.resize(L*E);at.assign(L*E,0);for(int t=0;t<T;t++)for(int l=0;l<L;l++)for(int k=0;k<K;k++)fut[l*E+r[(t*L+l)*K+k]].push_back(t*L+l);}
    for(int t=0;t<T;t++)for(int l=0;l<L;l++){ double now=t*L+l; for(int k=0;k<K;k++){ int e=l*E+r[(t*L+l)*K+k];
      if(pol==3){while(at[e]<fut[e].size()&&fut[e][at[e]]<=now)at[e]++;}
      double nk=pol==3?-(at[e]<fut[e].size()?fut[e][at[e]]:1e18):pol==2?log2(exp2(max(-1000.,(key[e]<0&&!has[e]?-1e9:key[e])-now/(L*200.)))+1)+now/(L*200.):now;
      if(!has[e]){ if(t>=W)miss++; bool full=pol==1?cnt[l]>=S/L:used>=S;
        if(full){ int lo=pol==1?l*E:0,hi=pol==1?lo+E:L*E,w=-1; for(int x=lo;x<hi;x++)if(has[x]&&(w<0||key[x]<key[w])&&!(x/E==l&&find(&r[(t*L+l)*K],&r[(t*L+l)*K]+K,x%E)!=&r[(t*L+l)*K]+K))w=x; has[w]=0;used--;cnt[w/E]--; }
        has[e]=1;used++;cnt[l]++; }
      key[e]=nk; } }
    double m=miss/double(T-W); const char*nm[]={"lru","lru/layer","lfu","future"}; snprintf(b,400,"%s %.1f (%.0f%% hit, %.0f MB)  ",nm[pol],m,100-100*m/(L*K),m*MB); s+=b; }
   out[id]=s; }); } }
 for(auto&t:th)t.join(); for(int i=0;i<n;i++)puts(out[i].c_str()); }
