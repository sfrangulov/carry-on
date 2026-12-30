// pool_sim DIR TASK GB SCORE...: misses of a pool that pushes out the expert with the lowest score (files of learn_pool.py), and of one that knows the future
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>
using namespace std; const int L=40,E=256,N=L*E;
template<class X> vector<X> load(string f){ ifstream in(f,ios::binary); vector<char> a((istreambuf_iterator<char>(in)),{}); vector<X> v(a.size()/sizeof(X)); memcpy(v.data(),a.data(),v.size()*sizeof(X)); return v; }
int main(int c,char**v){ string d=v[1],k=v[2]; int S=atof(v[3])*1000/1.769472; auto top=load<int>(d+"/"+k+".top.i32"); int Q=top.size()/(2*L*8); vector<vector<int>> use(Q*L); vector<vector<int>> at(N);
  for(int q=0;q<Q;q++)for(int l=0;l<L;l++){ auto&u=use[q*L+l]; for(int t=0;t<2;t++)for(int j=0;j<8;j++)u.push_back(l*E+top[((q*2+t)*L+l)*8+j]); sort(u.begin(),u.end()); u.erase(unique(u.begin(),u.end()),u.end()); for(int e:u)at[e].push_back(q*L+l); }
  printf("%-6s %.1f GB:",k.c_str(),atof(v[3])); for(int a=4;a<=c;a++){ bool future=a==c; vector<float> sc; if(!future)sc=load<float>(d+"/"+k+"."+v[a]+".f32"); vector<int> st(N,-99),sl; vector<char> in(N,0); vector<size_t> p(N,0); long miss=0; for(int i=0;i<Q*L;i++){ if(i==30*L)miss=0; int q=i/L,l=i%L; for(int e:use[i])st[e]=i;
      for(int e:use[i])if(!in[e]){ miss++; if((int)sl.size()<S)sl.push_back(e); else { int w=-1; float lo=1e30; for(int s=0;s<S;s++){ int x=sl[s]; if(st[x]>=i-3)continue; float f; if(future){ auto&A=at[x]; while(p[x]<A.size()&&A[p[x]]<=i)p[x]++; f=p[x]<A.size()?-A[p[x]]:-1e9; } else f=sc[size_t(x/E<=l?q:max(0,q-1))*N+x]; if(f<lo){lo=f;w=s;} } in[sl[w]]=0; sl[w]=e; } in[e]=1; } }
    printf("  %s %.1f",future?"future":v[a],miss*1.769472/(2*(Q-30))); } printf("\n"); }
