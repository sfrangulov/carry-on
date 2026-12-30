// runahead_sim TRACE...: real expert choices replayed with a clock. While a layer waits for the SSD the GPU runs ahead over the next layers and orders what they miss (names 90% of it, 10% of the orders are wrong).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <vector>
using namespace std; const int L=40,E=256,N=L*E; const double MB=1.769472;
struct Out{double ms,wait,mb,ahead;};
Out run(const vector<uint8_t>&need,int T,int S,double G,double A,int far,bool finish,double RD=.55){ vector<float> u(3*N,0.f); vector<int> stamp(N,-1000000),pos(N,-1),slots; vector<char> st(N,0); vector<double> done(N,0); deque<int> dq; double busy[2]={0,0},t=0,t0=0,wait=0; long reads=0,ra=0; int clk=0; mt19937 g(3); auto chance=[&]{return (g()%1000)/1000.;};
  auto pump=[&](double now){ while(!dq.empty()){ int k=busy[0]<=busy[1]?0:1; int e=dq.front(); double b=max(busy[k],done[e]); if(b>now)break; dq.pop_front(); busy[k]=b+RD; done[e]=busy[k]; st[e]=2; reads++; } };
  auto bring=[&](int e,double now){ if((int)slots.size()>=S){ int w=-1; float lo=1e30; for(int x:slots){ if(st[x]==1||done[x]>now||stamp[x]>=clk-3)continue; float s=u[x]+.4f*u[x+N]+.05f*u[x+2*N]; if(s<lo){lo=s;w=x;} } st[w]=0; int p=pos[w]; slots[p]=slots.back(); pos[slots[p]]=p; slots.pop_back(); } pos[e]=slots.size(); slots.push_back(e); st[e]=1; done[e]=now; dq.push_back(e); };
  for(int k=0;k<T;k++){ if(k==100){t0=t;reads=0;wait=0;ra=0;} for(int x=0;x<N;x++){u[x]*=.7071f;u[x+N]*=.9659f;u[x+2*N]*=.99654f;}
    for(int l=0;l<L;l++){ clk++; double now=t+G*.8; pump(now); const uint8_t*a=&need[size_t(k*L+l)*8]; for(int j=0;j<8;j++){ int e=l*E+a[j]; stamp[e]=clk; for(int q=0;q<3;q++)u[q*N+e]+=1; if(!st[e])bring(e,now); } pump(now);
      auto ready=[&]{ double r=now; for(int j=0;j<8;j++){ int e=l*E+a[j]; while(st[e]==1){ double m=min(busy[0],busy[1]); pump(max(m,now)+1e-9); } r=max(r,done[e]); } return r; }; double r=ready();
      if(r>now+1e-6){ double c=now; for(int d=1;d<=far&&l+d<L;d++){ c+=A; if(c>r&&!finish)break; ra++; pump(c); for(int j=0;j<8;j++){ int e=(l+d)*E+need[size_t(k*L+l+d)*8+j]; if(!st[e]&&chance()<.9){ stamp[e]=clk+d; bring(e,c); if(chance()<.1){ int w=(l+d)*E+g()%E; if(!st[w]){stamp[w]=clk;bring(w,c);} } } } pump(c); if(c>r){ r=c; break; } } wait+=r-now; }
      t=r+G*.2; } }
  double n=T-100; return {(t-t0)/n,wait/n,reads*MB/n,ra/n}; }
int main(int c,char**v){ for(int f=1;f<c;f++){ ifstream in(v[f],ios::binary); vector<char> all((istreambuf_iterator<char>(in)),{}); int T=(all.size()-128)/(L*5*E*2); const __fp16*z=(const __fp16*)(all.data()+128); vector<uint8_t> need(size_t(T)*L*8); for(int i=0;i<T*L;i++){ const __fp16*p=z+size_t(i*5+4)*E; vector<pair<float,int>> o(E); for(int e=0;e<E;e++)o[e]={-float(p[e]),e}; nth_element(o.begin(),o.begin()+7,o.end()); for(int k=0;k<8;k++)need[i*8+k]=o[k].second; }
   for(double gb:{4.,6.}){ int S=gb*1000/MB; auto show=[&](const char*n,Out o){ printf("%-10s %.0f GB %-34s %5.1f ms = %4.1f tok/s, wait %4.1f, %3.0f MB, layers run ahead %.0f\n",string(v[f]).substr(string(v[f]).rfind('/')+1).c_str(),gb,n,o.ms,1000/o.ms,o.wait,o.mb,o.ahead); }; show("as now",run(need,T,S,.41,.41,0,false)); for(int far:{1,2,3,6})show(("run ahead up to "+to_string(far)).c_str(),run(need,T,S,.42,.42,far,false)); show("up to 3, the last one finishes",run(need,T,S,.42,.42,3,true)); show("up to 3, two times quicker",run(need,T,S,.42,.21,3,false)); } } }
