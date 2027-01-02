// steady.c SECONDS FILE...: 12 threads read pieces of 1.77 MB at random places without the cache; GB/s of every second: does the SSD keep its pace? cc -O2 steady.c -o steady
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
enum { THREADS = 12, PIECE = 1769472, PAGE = 16384 };
static int files, *fd; static off_t *size; static atomic_llong done; static atomic_int stop;
static void *reader(void *seed) { unsigned s = (unsigned)(long)seed * 7919 + arc4random(); void *b; posix_memalign(&b, PAGE, PIECE);
  while (!stop) { int f = rand_r(&s) % files; off_t o = ((off_t)rand_r(&s) * 32768 + rand_r(&s)) % ((size[f] - PIECE) / PAGE); if (pread(fd[f], b, PIECE, o * PAGE) == PIECE) done += PIECE; } return 0; }
int main(int n, char **a) {
  files = n - 2; fd = calloc(files, sizeof *fd); size = calloc(files, sizeof *size); pthread_t t[THREADS]; int slow = 0, all = atoi(a[1]); double best = 0, v[36000];
  for (int i = 0; i < files; i++) { struct stat st; fd[i] = open(a[i + 2], O_RDONLY); fcntl(fd[i], F_NOCACHE, 1); fcntl(fd[i], F_RDAHEAD, 0); fstat(fd[i], &st); size[i] = st.st_size; }
  for (long k = 0; k < THREADS; k++) pthread_create(&t[k], 0, reader, (void *)(k + 1));
  for (int i = 0; i < all; i++) { long long b = done; sleep(1); v[i] = (done - b) / 1e9; if (v[i] > best) best = v[i]; time_t now = time(0); char c[16]; strftime(c, 16, "%T", localtime(&now)); printf("%s %.2f%s", c, v[i], i % 10 == 9 ? "\n" : "  "); fflush(stdout); }
  stop = 1; for (int k = 0; k < THREADS; k++) pthread_join(t[k], 0);
  for (int i = 0; i < all; i++) slow += v[i] < .7 * best;
  printf("best %.2f GB/s, %d of %d seconds under 70%% of it\n", best, slow, all); }
