// best_pool TRACE...: how good could the pool be if it knew the future (Belady), against the rule in use, in MB a token; passes of two tokens
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>
#include <set>
using namespace std; const int L=40,E=256,N=L*E;
int main(int c,char**v){ for(int f=1;f<c;f++){ ifstream in(v[f],ios::binary); vector<char> all((istreambuf_iterator<char>(in)),{}); int T=(all.size()-128)/(L*5*E*2)/2*2; const __fp16*z=(const __fp16*)(all.data()+128);
  vector<vector<int>> use; for(int q=0;q<T;q+=2)for(int l=0;l<L;l++){ vector<int> u; for(int t=q;t<q+2;t++){ const __fp16*p=z+(size_t(t)*L+l)*5*E+4*E; vector<pair<float,int>> o(E); for(int e=0;e<E;e++)o[e]={-float(p[e]),e}; partial_sort(o.begin(),o.begin()+8,o.end()); for(int j=0;j<8;j++)u.push_back(l*E+o[j].second);} sort(u.begin(),u.end()); u.erase(unique(u.begin(),u.end()),u.end()); use.push_back(u); }
  int M=use.size(); vector<vector<int>> at(N); for(int i=0;i<M;i++)for(int e:use[i])at[e].push_back(i);
  for(double gb:{3.,4.,5.,6.,8.}){ int S=gb*1000/1.769472; vector<size_t> ptr(N,0); vector<int> next(N,1<<30); vector<char> home(N,0); set<pair<int,int>> h; long miss=0; for(int i=0;i<M;i++){ if(i==30*L)miss=0; for(int e:use[i]){ while(ptr[e]<at[e].size()&&at[e][ptr[e]]<=i)ptr[e]++; int n=ptr[e]<at[e].size()?at[e][ptr[e]]:1<<30; if(home[e])h.erase({next[e],e}); else { miss++; if((int)h.size()>=S){auto w=prev(h.end()); home[w->second]=0; h.erase(w);} } home[e]=1; next[e]=n; h.insert({n,e}); } }
    for(int half=0;half<1;half++){ vector<float>u(3*N,0.f); vector<int> st(N,-99); vector<char> in(N,0); vector<int> sl; long m2=0; for(int i=0;i<M;i++){ if(i==30*L)m2=0; if(i%L==0)for(int x=0;x<N;x++){u[x]*=.5f;u[x+N]*=.933f;u[x+2*N]*=.9931f;} for(int e:use[i]){st[e]=i;for(int k=0;k<3;k++)u[k*N+e]+=1;} for(int e:use[i])if(!in[e]){ m2++; if((int)sl.size()>=S){int w=-1;float lo=1e30;for(int k=0;k<S;k++){int x=sl[k];if(st[x]>=i-3)continue;float s=u[x]+.4f*u[x+N]+.05f*u[x+2*N];if(s<lo){lo=s;w=k;}} in[sl[w]]=0; sl[w]=e;} else sl.push_back(e); in[e]=1; } }
      printf("%-10s %.0f GB: our rule %5.1f MB a token, knowing the future %5.1f\n",string(v[f]).substr(string(v[f]).rfind('/')+1).c_str(),gb,m2*1.769472/(T-60),miss*1.769472/(T-60)); } } } }
