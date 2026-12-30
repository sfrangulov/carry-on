// policy: which experts to throw out? One pool for all layers, the last two thirds of 6,000 tokens counted. Score of an expert = sum over scales of weight * exp-decayed use count.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <thread>
#include <vector>
using namespace std; const int L=40,E=256,K=8; const double MB=1.769472;
int main(int c,char**v){ vector<thread> th; vector<string> out(200); int n=0; static vector<uint8_t> R[8];
 struct P{const char*nm;double a,ha,b,hb,g;}; static const P ps[]={{"lru",0,1,0,1,0},{"freq half 30",1,30,0,1,0},{"freq half 100",1,100,0,1,0},{"freq half 300",1,300,0,1,0},{"freq half 1000",1,1000,0,1,0},{"10+100",1,10,1,100,0},{"5+100",1,5,1,100,0},{"5+300",1,5,1,300,0},{"5+1000",1,5,1,1000,0},{"5+100+1000",1,5,1,100,1},{"3+30+300",1,3,1,30,.5}};
 for(int f=1;f<c;f++){ ifstream in(v[f],ios::binary); vector<uint8_t> all((istreambuf_iterator<char>(in)),{}); R[f].assign(all.begin()+128,all.end());
  for(double gb:{3.,4.,6.}) for(auto&p:ps){ int id=n++; th.emplace_back([=,&out]{ auto&r=R[f]; int T=r.size()/(L*K),S=gb*1000/MB,W=T/3; vector<double> A(L*E,0),B(L*E,0),C(L*E,0); vector<float> last(L*E,-1e9); vector<char> has(L*E,0); int used=0; long miss=0; bool lru=p.a==0;
    double da=exp2(-1/p.ha),db=exp2(-1/p.hb),dc=exp2(-1/(p.hb*10)); 
    for(int t=0;t<T;t++){ for(int x=0;x<L*E;x++){A[x]*=da;B[x]*=db;C[x]*=dc;}
     for(int l=0;l<L;l++){ for(int k=0;k<K;k++){ int e=l*E+r[(t*L+l)*K+k]; if(!has[e]){ if(t>=W)miss++; if(used>=S){ int w=-1; double lo=1e300; for(int x=0;x<L*E;x++)if(has[x]&&last[x]<t*L+l){ double s=lru?last[x]:p.a*A[x]+p.b*B[x]*(p.ha/p.hb<1&&p.b?sqrt(p.ha/p.hb):1)+p.g*C[x]*sqrt(p.ha/(p.hb*10)); if(s<lo){lo=s;w=x;} } has[w]=0;used--; } has[e]=1;used++; } last[e]=t*L+l; A[e]+=1;B[e]+=1;C[e]+=1; } } }
    char b[200]; double m=miss/double(T-W); string nm=v[f]; snprintf(b,200,"%-8s %.0f GB %-16s hit %.1f%%, %.0f MB a token",nm.substr(nm.rfind('/')+1).c_str(),gb,p.nm,100-100*m/(L*K),m*MB); out[id]=b; }); if(th.size()%10==0){for(auto&t:th)if(t.joinable())t.join();} } }
 for(auto&t:th)if(t.joinable())t.join(); for(int i=0;i<n;i++)puts(out[i].c_str()); }
