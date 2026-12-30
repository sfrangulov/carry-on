// timing_sim GB TRACE...: real router scores (guess_trace.py) replayed with a clock: a layer takes the GPU 0.41 ms and 0.02 more for every distance it looks ahead, one expert the SSD 0.55 ms, two at a time (6.4 GB/s).
// Looks for the rule that gives the shortest token: how sure a guess must be at each distance, how much a guess counts as a use, whether guesses proved wrong are taken off the queue.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <thread>
#include <vector>
#include <mutex>
using namespace std; const int L=40,E=256,F=4; const double MB=1.769472;
struct Rule { float th[F]; float w; float h[3], c[3]; bool cancel; int cap; float a=0, price=0; };
struct Trace { int T; vector<float> m; vector<uint8_t> need; };   // margins T*L*4*E, true 8
static vector<Trace> tr; struct Out { double ms, mb, wait, late; };
Out run(const Trace& R, const Rule& q, int S, double G, double RD, int from) { for(int d=0;d<F;d++)if(q.th[d]<50)G+=.02;
  const int N=L*E; vector<float> u(3*N,0.f); vector<int> stamp(N,-1000000); vector<char> st(N,0); vector<int> in; /* 0 out, 1 queued, 2 reading, 3 here */ deque<int> dq; double busy[2]={0,0}; vector<double> done(N,0); int used=0, clk=0; double t=0,t0=0,wait=0; long miss=0,late=0; vector<int> slots; slots.reserve(S);
  auto pump=[&](double now){ while(!dq.empty()){ int k=busy[0]<=busy[1]?0:1; if(busy[k]>now)break; int e=dq.front(); dq.pop_front(); double b=max(busy[k],done[e]); if(b>now){dq.push_front(e);break;} busy[k]=b+RD; done[e]=busy[k]; st[e]=2; miss++; } };
  auto pos=vector<int>(N,-1);
  auto bring=[&](int e,bool front,double now){ if((int)slots.size()>=S){ int w=-1; float lo=1e30; for(int x:slots){ if(st[x]==1||(st[x]==2&&done[x]>now)||stamp[x]>=clk-3)continue; float s=q.c[0]*u[x]+q.c[1]*u[x+N]+q.c[2]*u[x+2*N]; if(s<lo){lo=s;w=x;} } if(w<0)return; st[w]=0; int p=pos[w]; slots[p]=slots.back(); pos[slots[p]]=p; slots.pop_back(); pos[w]=-1; }
    pos[e]=slots.size(); slots.push_back(e); st[e]=1; done[e]=now; if(front)dq.push_front(e); else dq.push_back(e); };
  float dk[3]; for(int k=0;k<3;k++)dk[k]=exp2(-1/q.h[k]);
  for(int tok=0;tok<R.T;tok++){ if(tok==from){t0=t;miss=0;late=0;wait=0;} for(int k=0;k<3;k++)for(int x=0;x<N;x++)u[k*N+x]*=dk[k];
    for(int l=0;l<L;l++){ clk++; double s=t; const float* M=&R.m[size_t(tok*L+l)*F*E];
      for(int d=0;d<F&&l+d<L;d++){ double now=s+G*(d<2?.3:.4); pump(now); vector<pair<float,int>> v; for(int e=0;e<E;e++)if(M[d*E+e]>=q.th[d]){ int x=(l+d)*E+e; if(!st[x]&&q.a>0&&M[d*E+e]+q.a*log2(.05f+q.c[0]*u[x]+q.c[1]*u[x+N]+q.c[2]*u[x+2*N])<q.price)continue; v.push_back({-M[d*E+e],e}); } sort(v.begin(),v.end()); if((int)v.size()>q.cap)v.resize(q.cap); for(auto&p:v){ int e=(l+d)*E+p.second; stamp[e]=clk+d; if(!st[e]){ for(int k=0;k<3;k++)u[k*N+e]+=q.w; bring(e,false,now); } } pump(now); }
      double now=s+G*.8; pump(now); const uint8_t* a=&R.need[size_t(tok*L+l)*8]; double r=now; for(int k=0;k<8;k++){ int e=l*E+a[k]; stamp[e]=clk; for(int j=0;j<3;j++)u[j*N+e]+=1; }
      if(q.cancel)for(size_t i=0;i<dq.size();){ int e=dq[i]; if(e/E==l&&find(a,a+8,e%E)==a+8){ dq.erase(dq.begin()+i); st[e]=0; int p=pos[e]; slots[p]=slots.back(); pos[slots[p]]=p; slots.pop_back(); pos[e]=-1; } else i++; }
      for(int k=0;k<8;k++){ int e=l*E+a[k]; if(!st[e]){bring(e,true,now);late++;} else if(st[e]==1){ auto i=find(dq.begin(),dq.end(),e); if(i!=dq.end()){dq.erase(i);dq.push_front(e);} } }
      for(;;){ bool all=true; for(int k=0;k<8;k++)if(st[l*E+a[k]]==1)all=false; if(all)break; r=max(r,min(busy[0],busy[1])); pump(r); r+=1e-6; }
      for(int k=0;k<8;k++)r=max(r,st[l*E+a[k]]==2?done[l*E+a[k]]:0.); wait+=r-now; pump(r); t=r+G*.2; } }
  double n=R.T-from; return {(t-t0)/n,miss*MB/n,wait/n,late/n}; }
double PRICE=.02;   // a megabyte read costs energy: count it as time
int main(int c,char**v){ if(getenv("PRICE"))PRICE=atof(getenv("PRICE")); int S=atof(v[1])*1000/MB; double G=.41,RD=.55; for(int f=2;f<c;f++){ ifstream in(v[f],ios::binary); vector<char> all((istreambuf_iterator<char>(in)),{}); int T=(all.size()-128)/(L*5*E*2); const __fp16* z=(const __fp16*)(all.data()+128); Trace R; R.T=T; R.m.resize(size_t(T)*L*F*E); R.need.resize(size_t(T)*L*8);
    for(int i=0;i<T*L;i++){ for(int d=0;d<5;d++){ const __fp16* p=z+size_t(i*5+d)*E; vector<pair<float,int>> o(E); for(int e=0;e<E;e++)o[e]={-float(p[e]),e}; nth_element(o.begin(),o.begin()+7,o.end()); float low=-o[7].first; if(d<4)for(int e=0;e<E;e++)R.m[size_t(i*4+d)*E+e]=float(p[e])-low; else for(int k=0;k<8;k++)R.need[i*8+k]=o[k].second; } } tr.push_back(move(R)); }
  auto show=[&](const char*n,const Rule&q){ printf("%-22s",n); for(auto&R:tr){ auto o=run(R,q,S,G,RD,100); printf(" | %5.1f ms, wait %4.1f, %3.0f MB, late %.1f",o.ms,o.wait,o.mb,o.late); } puts(""); };
  Rule base={{0,0,99,99},0,{2,20,200},{1,.316f,.05f},false,8}; show("now",base); Rule b2=base; b2.w=.3; show("guess counts .3",b2); b2.cancel=true; show("+ wrong ones off queue",b2); b2.th[2]=.4;b2.th[3]=.6; show("+ 3 and 4 ahead",b2);
  Rule none=base; for(auto&x:none.th)x=99; show("no guesses",none); Rule oracle=base; show("",oracle);
  struct Named{const char*n;vector<int> on;}; for(auto&nm:vector<Named>{{"look 1",{0}},{"look 2",{1}},{"look 3",{2}},{"look 1+2",{0,1}},{"look 2+3",{1,2}},{"look 2+4",{1,3}},{"look 1+3",{0,2}},{"all four",{0,1,2,3}}}){
    mutex mu; Rule start=b2; for(auto&x:start.th)x=99; for(int d:nm.on)start.th[d]=.3; Rule best=start; double bm=1e9; vector<thread> th; for(int id=0;id<10;id++)th.emplace_back([&,id]{ mt19937 g(id+1); auto U=[&](float a,float b){return a+(b-a)*float(g()%10000)/10000;}; for(int it=0;it<5;it++){ Rule q; { lock_guard<mutex> k(mu); q=best; } if(it<3){ for(int d:nm.on)q.th[d]=U(-.1,1); q.a=g()%2?U(0,.4):0; q.price=U(-1,1); q.w=U(0,.6); } else { for(int d:nm.on)q.th[d]+=U(-.15,.15); q.price+=U(-.2,.2); }
      double s=0; for(auto&R:tr){ auto o=run(R,q,S,G,RD,100); s+=o.ms+PRICE*o.mb; } lock_guard<mutex> k(mu); if(s<bm){bm=s;best=q;} } }); for(auto&t:th)t.join(); show(nm.n,best); printf("      sure %.2f %.2f %.2f %.2f, guess counts %.2f, slope %.2f, bar %.2f\n",best.th[0],best.th[1],best.th[2],best.th[3],best.w,best.a,best.price); } }
