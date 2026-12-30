// home_sim TRACE...: real router scores replayed. A missing expert gives way to one that is at home when their scores differ by less than d (natural log): how many reads go, how many places change?
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>
using namespace std; const int L=40,E=256,N=L*E;
int main(int c,char**v){ for(int f=1;f<c;f++){ ifstream in(v[f],ios::binary); vector<char> all((istreambuf_iterator<char>(in)),{}); int T=(all.size()-128)/(L*5*E*2); const __fp16*z=(const __fp16*)(all.data()+128);
  for(double gb:{4.}) for(int invite:{0,1}) for(float d:{0.f,.02f,.05f,.1f,.2f,.3f,.5f,1.f,9.f}){ if(!d&&invite)continue; int S=gb*1000/1.769472; vector<float>u(3*N,0.f); vector<int> stamp(N,-1000),slots,pos(N,-1); vector<char> home(N,0); long miss=0,swaps=0,waits=0,bg=0; double lost=0; int clk=0;
    auto bring=[&](int e){ if((int)slots.size()>=S){ int w=-1; float lo=1e30; for(int x:slots){ if(stamp[x]>=clk-3)continue; float s=u[x]+.4f*u[x+N]+.05f*u[x+2*N]; if(s<lo){lo=s;w=x;} } home[w]=0; int p=pos[w]; slots[p]=slots.back(); pos[slots[p]]=p; slots.pop_back(); } pos[e]=slots.size(); slots.push_back(e); home[e]=1; stamp[e]=clk; };
    for(int k=0;k<T;k++){ if(k==60)miss=swaps=waits=bg=0,lost=0; for(int x=0;x<N;x++){u[x]*=.7071f;u[x+N]*=.9659f;u[x+2*N]*=.99654f;}
      for(int l=0;l<L;l++){ clk++; const __fp16*p=z+(size_t(k)*L+l)*5*E+4*E; vector<pair<float,int>> o(E); for(int e=0;e<E;e++)o[e]={-float(p[e]),e}; partial_sort(o.begin(),o.begin()+40,o.end()); float sum=0; for(int j=0;j<8;j++)sum+=exp(-o[j].first+o[0].first);
        vector<int> use; int next=8; vector<pair<float,int>> m; for(int j=0;j<8;j++){ int e=l*E+o[j].second; for(int q=0;q<3;q++)u[q*N+e]+=1; if(home[e]){use.push_back(e);stamp[e]=clk;} else m.push_back(o[j]); } bool w=false; reverse(m.begin(),m.end());
        for(auto&x:m){ while(next<40&&!home[l*E+o[next].second])next++; if(next<40&&o[next].first-x.first<d){ stamp[l*E+o[next].second]=clk; next++; swaps++; lost+=exp(-x.first+o[0].first)/sum; if(invite){bg++;bring(l*E+x.second);} } else { miss++; w=true; bring(l*E+x.second);} } waits+=w; } }
    double n=T-60; printf("%s %.0f GB %-26s d %.2f: waited for %5.1f MB a token in %4.1f layers, in the background %5.1f MB; %5.1f of 320 places change, their share %.3f\n",string(v[f]).substr(string(v[f]).rfind('/')+1).c_str(),gb,invite?"invited for the next time":"sent away",d,miss*1.769472/n,waits/n,bg*1.769472/n,swaps/n,swaps?lost/swaps:0.); } } }
