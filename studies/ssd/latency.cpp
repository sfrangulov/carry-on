// latency DIR: how long one, two or four experts (1.77 MB each) take from the SSD, by the number of parts and the way threads wait
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <pthread.h>
#include <random>
#include <string>
#include <thread>
#include <time.h>
#include <unistd.h>
#include <vector>
using namespace std; static double us(){return clock_gettime_nsec_np(CLOCK_UPTIME_RAW)/1e3;}
struct Job{int fd;size_t at,n;char*to;}; static Job ring[4096]; static atomic<uint64_t> head{0},tail{0}; static atomic<int> left_{0}; static atomic<bool> stop_{false}; static bool spin; static pthread_mutex_t mu=PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t cv=PTHREAD_COND_INITIALIZER;
void work(){ pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE,0); for(;;){ uint64_t t; if(spin){ for(;;){ if(stop_)return; t=tail.load(); if(t<head.load()&&tail.compare_exchange_weak(t,t+1))break; __asm__ volatile("wfe"); } } else { pthread_mutex_lock(&mu); while(!stop_&&tail.load()>=head.load())pthread_cond_wait(&cv,&mu); if(stop_){pthread_mutex_unlock(&mu);return;} t=tail++; pthread_mutex_unlock(&mu); } Job j=ring[t%4096]; if(pread(j.fd,j.to,j.n,j.at)!=(ssize_t)j.n)perror("pread"); left_--; } }
int main(int c,char**v){ const size_t X=1769472; vector<int> fd; for(int i=0;i<40;i++){ char p[600]; snprintf(p,600,"%s/experts/%02d.bin",v[1],i); int f=open(p,O_RDONLY); fcntl(f,F_NOCACHE,1); fcntl(f,F_RDAHEAD,0); fd.push_back(f); } char*mem; posix_memalign((void**)&mem,16384,X*64); for(size_t i=0;i<X*64;i+=4096)mem[i]=1; mt19937 g(7);
 for(int s=0;s<2;s++){ spin=s; for(int th:{6,12,18}){ stop_=false; vector<thread> T; for(int i=0;i<th;i++)T.emplace_back(work); for(int parts:{1,3,6,9,12,27}){ printf("%s %2d threads, %2d parts of %4zu KB:",s?"spin":"wait",th,parts,X/parts/1024); for(int n:{1,2,4}){ vector<double> d; for(int r=0;r<120;r++){ left_=n*parts; double a=us(); if(!spin)pthread_mutex_lock(&mu); uint64_t h=head; for(int e=0;e<n;e++){ int f=fd[g()%40]; size_t at=(g()%256)*X; for(int p=0;p<parts;p++){ size_t z=X/parts/16384*16384,lo=p*z,hi=p==parts-1?X:lo+z; ring[(h++)%4096]={f,at+lo,hi-lo,mem+(e+r%8*4)*X+lo}; } } head=h; if(!spin){pthread_mutex_unlock(&mu);pthread_cond_broadcast(&cv);} while(left_>0)__asm__ volatile("yield"); d.push_back(us()-a); usleep(300); } sort(d.begin(),d.end()); printf("  %d: %4.0f us (p90 %4.0f)",n,d[60],d[108]); } puts(""); } stop_=true; pthread_cond_broadcast(&cv); for(auto&t:T)t.join(); } } }
