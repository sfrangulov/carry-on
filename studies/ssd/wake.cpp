// lat: how long until k experts (1.77 MB each) are in memory, whole or in parts, by threads that sleep or spin
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>
#include <atomic>
#include <fcntl.h>
#include <unistd.h>
#include <time.h>
#include <algorithm>
#include <pthread.h>
#include <mutex>
#include <condition_variable>
#include <deque>
static double now(){return clock_gettime_nsec_np(CLOCK_UPTIME_RAW)/1e6;}
const size_t X=1769472; struct J{int fd;off_t o;char*p;size_t n;}; std::deque<J> q; std::mutex m; std::condition_variable cv; std::atomic<int> left{0}; std::atomic<bool> stop{false}; bool spin=false; std::atomic<int> waiting{0};
void work(){ pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE,0); for(;;){ J j; if(spin){ for(;;){ if(stop)return; if(m.try_lock()){ if(!q.empty()){j=q.front();q.pop_front();m.unlock();break;} m.unlock(); } for(int i=0;i<50;i++)__asm__ volatile("yield"); } } else { std::unique_lock<std::mutex> k(m); cv.wait(k,[]{return stop||!q.empty();}); if(stop)return; j=q.front();q.pop_front(); } if(pread(j.fd,j.p,j.n,j.o)!=(ssize_t)j.n)perror("read"); left--; } }
int main(int c,char**v){ int fd[40]; char f[300]; for(int i=0;i<40;i++){snprintf(f,300,"%s/experts/%02d.bin",v[1],i);fd[i]=open(f,O_RDONLY);fcntl(fd[i],F_NOCACHE,1);fcntl(fd[i],F_RDAHEAD,0);} char*b; posix_memalign((void**)&b,16384,X*16); 
 for(int sp:{0,1}) for(int parts:{1,2,3,4,6,12}){ spin=sp; stop=false; std::vector<std::thread> T; for(int i=0;i<(sp?std::min(parts*2,6):12);i++)T.emplace_back(work); printf("%s %2d parts of %4zu KB:",sp?"spinning":"sleeping",parts,X/parts/1024); for(int k:{1,2,4}){ std::vector<double> t; for(int it=0;it<120;it++){ usleep(1500); double a=now(); left=k*parts; { std::lock_guard<std::mutex> g(m); for(int e=0;e<k;e++){int l=rand()%40; off_t o=off_t(rand()%256)*X; for(int s=0;s<parts;s++)q.push_back({fd[l],off_t(o+off_t(s)*off_t(X/parts)),b+e*X+s*(X/parts),X/parts});} } if(!sp)cv.notify_all(); while(left)__asm__ volatile("yield"); t.push_back(now()-a);} std::sort(t.begin(),t.end()); printf("  %d experts %.2f ms (best tenth %.2f)",k,t[60],t[12]); } puts(""); fflush(stdout); stop=true; cv.notify_all(); for(auto&x:T)x.join(); } }
