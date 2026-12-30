// invite_sim TRACE...: an expert that gave way is fetched in the background only if it is worth more than the one it would push out (times k). Two tokens a pass, as with the look-ahead head.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>
using namespace std; const int L=40,E=256,N=L*E;
int main(int c,char**v){ for(int f=1;f<c;f++){ ifstream in(v[f],ios::binary); vector<char> all((istreambuf_iterator<char>(in)),{}); int T=(all.size()-128)/(L*5*E*2); const __fp16*z=(const __fp16*)(all.data()+128);
  for(float share:{0.f,1.f}) for(float d:{0.f,.1f,.2f,.3f,.4f}) for(float k:{1e9f,4.f,2.f,1.f,.5f,0.f}){ if(!d&&k<1e9)continue; int S=4000/1.769472; vector<float>u(3*N,0.f); vector<int> stamp(N,-1000),slots,pos(N,-1); vector<char> home(N,0); long miss=0,swaps=0,waits=0,bg=0; double lost=0; int clk=0;
    auto worth=[&](int e){return u[e]+.4f*u[e+N]+.05f*u[e+2*N];};
    auto bring=[&](int e,float need){ if((int)slots.size()>=S){ int w=-1; float lo=1e30; for(int x:slots){ if(stamp[x]>=clk-3)continue; float s=worth(x); if(s<lo){lo=s;w=x;} } if(need>=0&&need<=lo)return false; home[w]=0; int p=pos[w]; slots[p]=slots.back(); pos[slots[p]]=p; slots.pop_back(); } pos[e]=slots.size(); slots.push_back(e); home[e]=1; stamp[e]=clk; return true; };
    for(int q=0;q+1<T;q+=2){ if(q==60)miss=swaps=waits=bg=0,lost=0; for(int x=0;x<N;x++){u[x]*=.5f;u[x+N]*=.933f;u[x+2*N]*=.9931f;}
      for(int l=0;l<L;l++){ clk++; vector<int> need; vector<int> inv; for(int t=q;t<q+2;t++){ const __fp16*p=z+(size_t(t)*L+l)*5*E+4*E; vector<pair<float,int>> o(E); for(int e=0;e<E;e++)o[e]={-float(p[e]),e}; partial_sort(o.begin(),o.begin()+40,o.end()); float sum=0; for(int j=0;j<8;j++)sum+=exp(-o[j].first+o[0].first);
          int next=8; for(int j=7;j>=0;j--){ int e=l*E+o[j].second; for(int h=0;h<3;h++)u[h*N+e]+=1; if(home[e]){stamp[e]=clk;continue;} while(next<40&&!home[l*E+o[next].second])next++; float mine=exp(-o[j].first+o[0].first)/sum, gap=next<40?o[next].first-o[j].first:9; bool ok=share?mine*(1-exp(-gap))<d*.085f:gap<d; if(ok&&next<40){stamp[l*E+o[next].second]=clk;next++;swaps++;lost+=mine*(1-exp(-gap));inv.push_back(e);} else need.push_back(e);} }
        sort(need.begin(),need.end()); need.erase(unique(need.begin(),need.end()),need.end()); for(int e:need){miss++;bring(e,-1);} waits+=!need.empty(); if(k<1e9) for(int e:inv) if(!home[e]&&bring(e,worth(e)/max(k,1e-3f)))bg++; } }
    double n=T/2*2-60; if(k==1e9f||true)printf("%-10s %s d %.1f, invited if worth > %4.1f x the one out: waited %5.1f MB a token in %4.1f layers a pass, background %5.1f MB; %5.1f of 320 change, share given up %.3f\n",string(v[f]).substr(string(v[f]).rfind('/')+1).c_str(),share?"by share":"by score",d,k>1e8?INFINITY:k,miss*1.769472/n,waits*2/n,bg*1.769472/n,swaps/n,lost/n); } } }
