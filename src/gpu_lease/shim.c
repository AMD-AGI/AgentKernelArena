// GPU lease shim: loaded into every dynamically linked process of a worker container through
// /etc/ld.so.preload when a run shares GPUs between agents (gpu_sharing.agents_per_gpu > 1).
//
// It interposes hsa_init, which HIP, PyTorch, Triton, FlyDSL, rocminfo and rocprofv3 call before they use a
// GPU. The first call asks this worker's lease broker for the GPU and waits until it is granted, sets
// ROCR_VISIBLE_DEVICES to the granted device, then calls the real hsa_init. The connection stays open for the
// life of the process, so the kernel tells the broker when the process ends, however it ends. A process that
// never initializes ROCm never asks for a lease.
//
// The broker address is fixed and not read from the environment: an agent must not be able to point its
// processes at a broker of its own. Where the lease directory exists but the broker cannot be reached, GPU
// use is refused. Where the directory does not exist the shim does nothing.
//
// Build: cc -O2 -fPIC -shared -o libaka_gpu_lease.so shim.c -ldl -lpthread
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#ifndef AKA_GPU_LEASE_ROOT
#define AKA_GPU_LEASE_ROOT "/run/aka-gpu"
#endif
#define AKA_GPU_LEASE_SOCKET AKA_GPU_LEASE_ROOT "/broker.sock"
#define HSA_STATUS_ERROR 0x1000
#define STOP_GRACE_SECONDS 5

// The worker checks for this symbol to prove the shim is loaded before it shares a GPU.
const int aka_gpu_lease_abi = 1;

typedef int (*hsa_init_fn)(void);
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
static int lease_fd = -1;
static int lease_refused = 0;

static void say(const char *prefix, const char *text) {
  char buf[640];
  int n = snprintf(buf, sizeof buf, "aka-gpu: %s%s\n", prefix, text);
  if (n > 0) (void)!write(2, buf, (size_t)(n < (int)sizeof buf ? n : (int)sizeof buf - 1));
}

// One line from the broker, without the newline. Returns 0 at end of stream.
static int read_line(int fd, char *line, size_t size) {
  size_t got = 0;
  while (got < size - 1) {
    ssize_t n = read(fd, line + got, 1);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) {
      line[got] = 0;
      return got > 0;
    }
    if (line[got] == '\n') break;
    got++;
  }
  line[got] = 0;
  return 1;
}

static void *watch(void *arg) {
  int fd = (int)(long)arg;
  char line[512];
  // The broker closing the stream (it stopped) does not end the process: its lease is still recorded by the
  // connection it held, and the device audit still sees the process.
  while (read_line(fd, line, sizeof line)) {
    if (strncmp(line, "STOP", 4) == 0) {
      say("", line[4] ? line + 5 : "the GPU time limit was reached; stopping this process");
      kill(getpid(), SIGTERM);
      sleep(STOP_GRACE_SECONDS);
      kill(getpid(), SIGKILL);
    } else if (strncmp(line, "NOTE ", 5) == 0) {
      say("", line + 5);
    }
  }
  return NULL;
}

static int acquire(void) {
  struct stat st;
  if (stat(AKA_GPU_LEASE_ROOT, &st) != 0) return 0;  // not a GPU-sharing container
  int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
  struct sockaddr_un addr = {.sun_family = AF_UNIX};
  strncpy(addr.sun_path, AKA_GPU_LEASE_SOCKET, sizeof addr.sun_path - 1);
  if (fd < 0 || connect(fd, (struct sockaddr *)&addr, sizeof addr) != 0) {
    say("cannot reach the GPU lease broker; GPU use is refused: ", strerror(errno));
    if (fd >= 0) close(fd);
    return -1;
  }
  char exe[256] = "?";
  ssize_t m = readlink("/proc/self/exe", exe, sizeof exe - 1);
  if (m > 0) exe[m] = 0;
  for (char *c = exe; *c; c++)
    if (*c == '\n' || *c == '\r') *c = '?';
  char request[384];
  int len = snprintf(request, sizeof request, "LEASE %d %s\n", (int)getpid(), exe);
  if (len <= 0 || write(fd, request, (size_t)len) != len) {
    say("the GPU lease broker did not accept the request; GPU use is refused", "");
    close(fd);
    return -1;
  }
  char line[512];
  for (;;) {  // "NOTE <text>" lines may precede the answer: "GPU <index>" or "ERR <reason>"
    if (!read_line(fd, line, sizeof line)) {
      say("the GPU lease broker closed the connection; GPU use is refused", "");
      close(fd);
      return -1;
    }
    if (strncmp(line, "NOTE ", 5) == 0) {
      say("", line + 5);
      continue;
    }
    break;
  }
  if (strncmp(line, "GPU ", 4) != 0 || !line[4]) {
    say("GPU use is refused: ", strncmp(line, "ERR ", 4) == 0 ? line + 4 : line);
    close(fd);
    return -1;
  }
  setenv("ROCR_VISIBLE_DEVICES", line + 4, 1);
  lease_fd = fd;
  pthread_t thread;
  pthread_attr_t attributes;
  pthread_attr_init(&attributes);
  pthread_attr_setdetachstate(&attributes, PTHREAD_CREATE_DETACHED);
  pthread_create(&thread, &attributes, watch, (void *)(long)fd);
  pthread_attr_destroy(&attributes);
  return 0;
}

int hsa_init(void) {
  static hsa_init_fn real;
  if (!real) real = (hsa_init_fn)dlsym(RTLD_NEXT, "hsa_init");
  if (!real) return HSA_STATUS_ERROR;
  pthread_mutex_lock(&mu);
  if (lease_fd < 0 && !lease_refused && acquire() < 0) lease_refused = 1;
  int refused = lease_refused;
  pthread_mutex_unlock(&mu);
  if (refused) return HSA_STATUS_ERROR;
  return real();
}
