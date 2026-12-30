#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <unistd.h>
static int fd; static size_t bs; static off_t sz; static int per;
static double now(){struct timeval t;gettimeofday(&t,0);return t.tv_sec+t.tv_usec/1e6;}
static void*w(void*a){unsigned s=(unsigned)(long)a*7919+arc4random();void*b;posix_memalign(&b,16384,bs);
 for(int i=0;i<per;i++){off_t o=((off_t)rand_r(&s)*32768+rand_r(&s))%(sz/16384-bs/16384);if(pread(fd,b,bs,o*16384)!=(ssize_t)bs)perror("pread");}return 0;}
int main(int c,char**v){fd=open(v[1],O_RDONLY);fcntl(fd,F_NOCACHE,1);fcntl(fd,F_RDAHEAD,0);struct stat st;fstat(fd,&st);sz=st.st_size;
 size_t B[]={16384,589824,1769472};int T[]={1,4,8,16,32};
 for(int i=0;i<3;i++)for(int j=0;j<5;j++){bs=B[i];per=(int)((i?3e9:2e8)/bs/T[j]);pthread_t t[32];double s=now();
  for(long k=0;k<T[j];k++)pthread_create(&t[k],0,w,(void*)(k+1));for(int k=0;k<T[j];k++)pthread_join(t[k],0);double e=now()-s;
  printf("%8zu B  threads %2d  %6.2f GB/s  %8.0f reads/s  %.2f ms each\n",bs,T[j],(double)per*T[j]*bs/e/1e9,per*T[j]/e,e*1000*T[j]/(per*T[j]));}}
