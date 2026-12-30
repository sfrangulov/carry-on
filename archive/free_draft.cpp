// How many tokens per pass of the big model a draft copied from old text gives, with nothing computed for the draft.
// Sources: the session itself (what is already in it) and the archive (replies up to last midnight, as if learned at night).
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <map>
#include <unordered_map>
#include <vector>
using namespace std; using u32=uint32_t; using u64=uint64_t; using i64=int64_t;
template<class T> vector<T> rd(string p){ifstream f(p,ios::binary|ios::ate);vector<T>v(f.tellg()/sizeof(T));f.seekg(0);f.read((char*)v.data(),v.size()*sizeof(T));return v;}
const int N[3]={8,5,3};
vector<u32> T; struct Ev{i64 day,ses,kind,pos,len;};
u64 key(const u32*p,int n){u64 h=n*0x9E3779B97F4A7C15ull;for(int i=0;i<n;i++){h^=p[i];h*=0xff51afd7ed558ccdull;h^=h>>32;}return h;}
struct Ix{unordered_map<u64,u32> m[3]; void add(i64 a,i64 b,i64 s){for(int j=0;j<3;j++)for(i64 i=a;i<b;i++)if(i-N[j]>=s)m[j][key(&T[i-N[j]],N[j])]=(u32)i;}};
int main(int c,char**v){string d=v[1];T=rd<u32>(d+"/tokens.u32");auto R=rd<i64>(d+"/events.i64");vector<Ev>E(R.size()/5);for(size_t i=0;i<E.size();i++)E[i]={R[i*5],R[i*5+1],R[i*5+2],R[i*5+3],R[i*5+4]};
 i64 last=E.back().day,first=last-atoi(v[2])+1; int cap=atoi(v[3]);
 struct Wd{const char*n;int lo,hi;}; // archive: replies from hi to lo days before the day tested; sessions since Dec 21 are Opus 5.6, before that 5.5
 Wd W[]={{"session only     ",0,0},{"+ last 3 days    ",1,3},{"+ new (10 days)  ",1,10},{"+ old only       ",11,99},{"+ old and new    ",1,99}};
 struct S{double tok=0,pass=0,draft=0,acc=0;};
 for(auto&wd:W){int w=wd.hi;Ix ar;S st[3];map<i64,S> byday;size_t ai=0;unordered_map<i64,vector<size_t>> bys;for(size_t i=0;i<E.size();i++)if(E[i].day>=first)bys.try_emplace(E[i].ses);
  for(size_t i=0;i<E.size();i++)if(bys.count(E[i].ses))bys[E[i].ses].push_back(i);
  map<i64,vector<i64>> order; for(auto&p:bys)for(size_t i:p.second)if(E[i].day>=first&&E[i].kind){auto&o=order[E[i].day];if(o.empty()||o.back()!=p.first)o.push_back(p.first);}
  for(auto&od:order){i64 day=od.first; if(w){ar=Ix();for(auto&e:E)if(e.kind&&e.day<=day-wd.lo&&e.day>=day-w)ar.add(e.pos,e.pos+e.len,e.pos);}
   for(i64 s:od.second){Ix se;vector<u32> cx; // tokens of the session are looked up at their places in T
    for(size_t ei:bys[s]){auto&e=E[ei]; if(e.day>day)break; if(!e.kind||e.day<day){se.add(e.pos,e.pos+e.len,e.pos);continue;}
     i64 p=e.pos,end=e.pos+e.len,done=e.pos; S&q=st[e.kind];S&bd=byday[day];
     while(p<end){u32 best=0;int ml=0; for(int j=0;j<3&&!ml;j++)if(p-N[j]>=e.pos){u64 k=key(&T[p-N[j]],N[j]);auto a=se.m[j].find(k);if(a!=se.m[j].end()){best=a->second;ml=N[j];}else if(w){auto b=ar.m[j].find(k);if(b!=ar.m[j].end()){best=b->second;ml=N[j];}}}
      int dl=ml==8?cap:ml==5?min(cap,4):ml==3?2:0,ac=0; while(ac<dl&&p+ac<end&&best+ac<T.size()&&best+ac<(u32)p&&T[best+ac]==T[p+ac])ac++;
      i64 np=min(end,p+ac+1); q.tok+=np-p;q.pass++;q.draft+=dl;q.acc+=ac;bd.tok+=np-p;bd.pass++; p=np; se.add(done,p,e.pos);done=p;}
    }}}
  printf("%s | ",wd.n);for(int k=1;k<3;k++)printf("%s: %.0f tok, %.2f tok/pass, drafted right %.0f%% | ",k==1?"prose":"code",st[k].tok,st[k].tok/st[k].pass,100*st[k].acc/st[k].draft);puts("");fflush(stdout);}
}
