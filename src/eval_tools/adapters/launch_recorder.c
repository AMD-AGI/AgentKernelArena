/*
 * Kernel launch recorder for the sanitize capture lane (HIP and FlyDSL roles).
 *
 * The image-owned schema-v3 entry point builds this file into a shared library
 * and preloads it into the capture process only. It interposes the HIP launch
 * entry points that compiled HIP extensions (hipLaunchKernel through the
 * <<<>>> stub, hipExtLaunchKernel) and module-based runtimes
 * (hipModuleLaunchKernel, hipExtModuleLaunchKernel) call through their PLT,
 * and remembers which code object image and kernel name every hipFunction_t
 * came from. Each launch is forwarded to the real runtime unchanged; when the
 * workspace runner has installed a callback, it is called before the launch
 * (phase 0) and after it returns (phase 1, with the runtime's status) so the
 * runner can snapshot the memory the launch reaches; it also receives the
 * caller's return address, so launches made by PyTorch's and ROCm's own
 * libraries can be told apart. The dispatch APIs a launch cannot be recorded
 * from (cooperative, multi-device, launch-config and graph launches) are
 * reported the same way, so the runner lists them as unrecorded instead of
 * missing them. Only the outermost API call of a thread is reported, and the
 * callback's own HIP calls are not recorded.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <link.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  unsigned x, y, z;
} aka_dim3;

typedef void (*aka_launch_callback_t)(int phase, int api, const void *function, const unsigned *dims,
                                      size_t shared, void *stream, void **args, void **extra, int status,
                                      const void *caller);

enum {
  AKA_API_LAUNCH_KERNEL = 0,
  AKA_API_MODULE_LAUNCH = 1,
  AKA_API_EXT_MODULE_LAUNCH = 2,
  AKA_API_EXT_LAUNCH_KERNEL = 3,
  /* Not recorded: the runner lists each such launch as unrecorded. */
  AKA_API_COOPERATIVE = 10,
  AKA_API_MODULE_COOPERATIVE = 11,
  AKA_API_COOPERATIVE_MULTI_DEVICE = 12,
  AKA_API_EXT_MULTI_KERNEL_MULTI_DEVICE = 13,
  AKA_API_MODULE_COOPERATIVE_MULTI_DEVICE = 14,
  AKA_API_LAUNCH_KERNEL_EXC = 15,
  AKA_API_DRV_LAUNCH_KERNEL_EX = 16,
  AKA_API_GRAPH_LAUNCH = 17,
  AKA_API_LAUNCH_BY_PTR = 18,
  AKA_API_HCC_MODULE_LAUNCH = 19,
  AKA_API_LAUNCH_KERNEL_SPT = 20,
  AKA_API_COOPERATIVE_SPT = 21,
  AKA_API_GRAPH_LAUNCH_SPT = 22
};

static aka_launch_callback_t callback;
static __thread int inside;
static __thread int dispatching;

typedef struct {
  void *module;
  unsigned char *image;
  size_t size;
} module_entry;

typedef struct {
  void *function;
  void *module;
  char *name;
} function_entry;

static pthread_mutex_t table_lock = PTHREAD_MUTEX_INITIALIZER;
static module_entry *modules;
static size_t module_count, module_capacity;
static function_entry *functions;
static size_t function_count, function_capacity;

void aka_launch_recorder_install(aka_launch_callback_t value) { callback = value; }

/* 1 when this library is loaded; lets the runner tell "not preloaded" from "no launch". */
int aka_launch_recorder_version(void) { return 2; }

static uint64_t read_u64(const unsigned char *at) {
  uint64_t value;
  memcpy(&value, at, sizeof value);
  return value;
}

static uint16_t read_u16(const unsigned char *at) {
  uint16_t value;
  memcpy(&value, at, sizeof value);
  return value;
}

/* The length of the ELF64 code object or uncompressed offload bundle at data; 0 if unknown. */
static size_t image_size(const unsigned char *data) {
  static const char bundle[] = "__CLANG_OFFLOAD_BUNDLE__";
  if (memcmp(data, "\177ELF", 4) == 0 && data[4] == 2) {
    uint64_t phoff = read_u64(data + 0x20), shoff = read_u64(data + 0x28);
    uint16_t phentsize = read_u16(data + 0x36), phnum = read_u16(data + 0x38);
    uint16_t shentsize = read_u16(data + 0x3A), shnum = read_u16(data + 0x3C);
    uint64_t end = 64;
    if (phoff + (uint64_t)phentsize * phnum > end) end = phoff + (uint64_t)phentsize * phnum;
    if (shoff + (uint64_t)shentsize * shnum > end) end = shoff + (uint64_t)shentsize * shnum;
    for (uint16_t i = 0; shoff && i < shnum; ++i) {
      const unsigned char *section = data + shoff + (uint64_t)i * shentsize;
      uint32_t type;
      memcpy(&type, section + 4, sizeof type);
      uint64_t offset = read_u64(section + 0x18), size = read_u64(section + 0x20);
      if (type != 8 /* SHT_NOBITS */ && offset + size > end) end = offset + size;
    }
    return end > (1ULL << 32) ? 0 : (size_t)end;
  }
  if (memcmp(data, bundle, sizeof bundle - 1) == 0) {
    uint64_t count = read_u64(data + 24), at = 32, end = 32;
    for (uint64_t i = 0; i < count && i < 4096; ++i) {
      uint64_t offset = read_u64(data + at), size = read_u64(data + at + 8), triple = read_u64(data + at + 16);
      at += 24 + triple;
      if (offset + size > end) end = offset + size;
      if (at > end) end = at;
    }
    return end > (1ULL << 32) ? 0 : (size_t)end;
  }
  return 0;
}

static void remember_module(void *module, const void *image, size_t size) {
  unsigned char *copy = NULL;
  if (image && size == 0) size = image_size((const unsigned char *)image);
  if (image && size) {
    copy = malloc(size);
    if (copy) memcpy(copy, image, size);
    else size = 0;
  }
  pthread_mutex_lock(&table_lock);
  for (size_t i = 0; i < module_count; ++i) {
    if (modules[i].module == module) {
      free(modules[i].image);
      modules[i].image = copy;
      modules[i].size = size;
      pthread_mutex_unlock(&table_lock);
      return;
    }
  }
  if (module_count == module_capacity) {
    size_t capacity = module_capacity ? 2 * module_capacity : 64;
    module_entry *grown = realloc(modules, capacity * sizeof *grown);
    if (!grown) {
      pthread_mutex_unlock(&table_lock);
      free(copy);
      return;
    }
    modules = grown;
    module_capacity = capacity;
  }
  modules[module_count++] = (module_entry){module, copy, size};
  pthread_mutex_unlock(&table_lock);
}

static void remember_function(void *function, void *module, const char *name) {
  char *copy = name ? strdup(name) : NULL;
  pthread_mutex_lock(&table_lock);
  for (size_t i = 0; i < function_count; ++i) {
    if (functions[i].function == function) {
      free(functions[i].name);
      functions[i].module = module;
      functions[i].name = copy;
      pthread_mutex_unlock(&table_lock);
      return;
    }
  }
  if (function_count == function_capacity) {
    size_t capacity = function_capacity ? 2 * function_capacity : 256;
    function_entry *grown = realloc(functions, capacity * sizeof *grown);
    if (!grown) {
      pthread_mutex_unlock(&table_lock);
      free(copy);
      return;
    }
    functions = grown;
    function_capacity = capacity;
  }
  functions[function_count++] = (function_entry){function, module, copy};
  pthread_mutex_unlock(&table_lock);
}

/* Copies of the code object image and kernel name a hipFunction_t came from, made under the
 * table lock (another thread may replace the entries); 0 when it is unknown. The caller frees
 * both with aka_launch_recorder_release. */
int aka_launch_recorder_function(const void *function, unsigned char **image, size_t *size, char **name) {
  int found = 0;
  pthread_mutex_lock(&table_lock);
  for (size_t i = 0; i < function_count && !found; ++i) {
    if (functions[i].function != function) continue;
    for (size_t j = 0; j < module_count; ++j) {
      if (modules[j].module == functions[i].module && modules[j].image) {
        unsigned char *image_copy = malloc(modules[j].size);
        char *name_copy = functions[i].name ? strdup(functions[i].name) : NULL;
        if (!image_copy || (functions[i].name && !name_copy)) {
          free(image_copy);
          free(name_copy);
          break;
        }
        memcpy(image_copy, modules[j].image, modules[j].size);
        *image = image_copy;
        *size = modules[j].size;
        *name = name_copy;
        found = 1;
        break;
      }
    }
  }
  pthread_mutex_unlock(&table_lock);
  return found;
}

void aka_launch_recorder_release(void *pointer) { free(pointer); }

static int find_hip_runtime(struct dl_phdr_info *info, size_t size, void *data) {
  (void)size;
  if (info->dlpi_name && strstr(info->dlpi_name, "libamdhip64.so")) {
    *(const char **)data = info->dlpi_name;
    return 1;
  }
  return 0;
}

/* The HIP runtime's own definition of a symbol. A runtime a Python extension
   loaded into a local scope (RTLD_LOCAL) is not in the global lookup that
   RTLD_NEXT searches, so the loaded runtime is then asked directly. */
static void *hip_symbol(const char *symbol) {
  void *found = dlsym(RTLD_NEXT, symbol);
  if (found) return found;
  const char *path = NULL;
  dl_iterate_phdr(find_hip_runtime, &path);
  if (!path) return NULL;
  void *handle = dlopen(path, RTLD_LAZY | RTLD_NOLOAD);
  if (!handle) return NULL;
  found = dlsym(handle, symbol);
  dlclose(handle); /* a RTLD_NOLOAD handle: the runtime stays loaded */
  return found;
}

/* Resolved once per symbol; two threads that both resolve it store the same pointer. */
#define NEXT(symbol, type)                                                                         \
  static __typeof__(type) resolved_##symbol;                                                      \
  __typeof__(type) next_##symbol = __atomic_load_n(&resolved_##symbol, __ATOMIC_ACQUIRE);          \
  if (!next_##symbol) {                                                                            \
    next_##symbol = (type)hip_symbol(#symbol);                                                     \
    __atomic_store_n(&resolved_##symbol, next_##symbol, __ATOMIC_RELEASE);                         \
  }                                                                                                \
  if (!next_##symbol) {                                                                            \
    fprintf(stderr, "aka launch recorder: %s is not in the HIP runtime\n", #symbol);               \
    abort();                                                                                       \
  }

int hipModuleLoadData(void **module, const void *image) {
  NEXT(hipModuleLoadData, int (*)(void **, const void *));
  int status = next_hipModuleLoadData(module, image);
  if (status == 0 && module) remember_module(*module, image, 0);
  return status;
}

int hipModuleLoadDataEx(void **module, const void *image, unsigned count, void *options, void **values) {
  NEXT(hipModuleLoadDataEx, int (*)(void **, const void *, unsigned, void *, void **));
  int status = next_hipModuleLoadDataEx(module, image, count, options, values);
  if (status == 0 && module) remember_module(*module, image, 0);
  return status;
}

int hipModuleLoad(void **module, const char *path) {
  NEXT(hipModuleLoad, int (*)(void **, const char *));
  int status = next_hipModuleLoad(module, path);
  if (status == 0 && module && path) {
    FILE *file = fopen(path, "rb");
    unsigned char *data = NULL;
    long size = -1;
    if (file && fseek(file, 0, SEEK_END) == 0 && (size = ftell(file)) > 0 && fseek(file, 0, SEEK_SET) == 0) {
      data = malloc((size_t)size);
      if (data && fread(data, 1, (size_t)size, file) != (size_t)size) {
        free(data);
        data = NULL;
      }
    }
    if (file) fclose(file);
    remember_module(*module, data, data ? (size_t)size : 0);
    free(data);
  }
  return status;
}

/* An unloaded module's image copy and function names are released: a JIT that cycles through
 * modules keeps only the live ones. */
static void forget_module(void *module) {
  pthread_mutex_lock(&table_lock);
  for (size_t i = 0; i < module_count; ++i) {
    if (modules[i].module == module) {
      free(modules[i].image);
      modules[i] = modules[--module_count];
      break;
    }
  }
  for (size_t i = 0; i < function_count;) {
    if (functions[i].module == module) {
      free(functions[i].name);
      functions[i] = functions[--function_count];
    } else {
      ++i;
    }
  }
  pthread_mutex_unlock(&table_lock);
}

int hipModuleUnload(void *module) {
  NEXT(hipModuleUnload, int (*)(void *));
  int status = next_hipModuleUnload(module);
  if (status == 0) forget_module(module);
  return status;
}

int hipModuleGetFunction(void **function, void *module, const char *name) {
  NEXT(hipModuleGetFunction, int (*)(void **, void *, const char *));
  int status = next_hipModuleGetFunction(function, module, name);
  if (status == 0 && function) remember_function(*function, module, name);
  return status;
}

static void notify(int phase, int api, const void *function, const unsigned *dims, size_t shared,
                   void *stream, void **args, void **extra, int status, const void *caller) {
  aka_launch_callback_t current = callback;
  if (!current || inside) return;
  inside = 1;
  current(phase, api, function, dims, shared, stream, args, extra, status, caller);
  inside = 0;
}

/* Calls the real API between the two callbacks; a launch API the runtime calls
 * from inside another (outer) one is the same launch and is not reported again. */
#define DISPATCH(api, function, dims, shared, stream, args, extra, call)                            \
  do {                                                                                             \
    const void *caller_ = __builtin_return_address(0);                                             \
    int outer_ = dispatching++ == 0;                                                               \
    if (outer_) notify(0, api, function, dims, shared, stream, args, extra, 0, caller_);           \
    status = (call);                                                                               \
    if (outer_) notify(1, api, function, dims, shared, stream, args, extra, status, caller_);      \
    --dispatching;                                                                                 \
  } while (0)

static const unsigned no_dims[6];

int hipLaunchKernel(const void *function, aka_dim3 grid, aka_dim3 block, void **args, size_t shared,
                    void *stream) {
  NEXT(hipLaunchKernel, int (*)(const void *, aka_dim3, aka_dim3, void **, size_t, void *));
  const unsigned dims[6] = {grid.x, grid.y, grid.z, block.x, block.y, block.z};
  int status;
  DISPATCH(AKA_API_LAUNCH_KERNEL, function, dims, shared, stream, args, NULL,
           next_hipLaunchKernel(function, grid, block, args, shared, stream));
  return status;
}

/* hipExtLaunchKernelGGL's entry point: a <<<>>>-style launch with events and flags. */
int hipExtLaunchKernel(const void *function, aka_dim3 grid, aka_dim3 block, void **args, size_t shared,
                       void *stream, void *start, void *stop, int flags) {
  NEXT(hipExtLaunchKernel, int (*)(const void *, aka_dim3, aka_dim3, void **, size_t, void *, void *, void *, int));
  const unsigned dims[6] = {grid.x, grid.y, grid.z, block.x, block.y, block.z};
  int status;
  DISPATCH(AKA_API_EXT_LAUNCH_KERNEL, function, dims, shared, stream, args, NULL,
           next_hipExtLaunchKernel(function, grid, block, args, shared, stream, start, stop, flags));
  return status;
}

int hipModuleLaunchKernel(void *function, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by,
                          unsigned bz, unsigned shared, void *stream, void **params, void **extra) {
  NEXT(hipModuleLaunchKernel, int (*)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                                      unsigned, void *, void **, void **));
  const unsigned dims[6] = {gx, gy, gz, bx, by, bz};
  int status;
  DISPATCH(AKA_API_MODULE_LAUNCH, function, dims, shared, stream, params, extra,
           next_hipModuleLaunchKernel(function, gx, gy, gz, bx, by, bz, shared, stream, params, extra));
  return status;
}

/* Global sizes are in work-items here; the runner converts them to workgroups. */
int hipExtModuleLaunchKernel(void *function, uint32_t wx, uint32_t wy, uint32_t wz, uint32_t lx, uint32_t ly,
                             uint32_t lz, size_t shared, void *stream, void **params, void **extra, void *start,
                             void *stop, uint32_t flags) {
  NEXT(hipExtModuleLaunchKernel, int (*)(void *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                         size_t, void *, void **, void **, void *, void *, uint32_t));
  const unsigned dims[6] = {wx, wy, wz, lx, ly, lz};
  int status;
  DISPATCH(AKA_API_EXT_MODULE_LAUNCH, function, dims, shared, stream, params, extra,
           next_hipExtModuleLaunchKernel(function, wx, wy, wz, lx, ly, lz, shared, stream, params, extra, start,
                                         stop, flags));
  return status;
}

/* ---- dispatch APIs a launch is not recorded from ---- */

int hipLaunchCooperativeKernel(const void *function, aka_dim3 grid, aka_dim3 block, void **args, unsigned shared,
                               void *stream) {
  NEXT(hipLaunchCooperativeKernel, int (*)(const void *, aka_dim3, aka_dim3, void **, unsigned, void *));
  int status;
  DISPATCH(AKA_API_COOPERATIVE, function, no_dims, 0, stream, NULL, NULL,
           next_hipLaunchCooperativeKernel(function, grid, block, args, shared, stream));
  return status;
}

int hipModuleLaunchCooperativeKernel(void *function, unsigned gx, unsigned gy, unsigned gz, unsigned bx,
                                     unsigned by, unsigned bz, unsigned shared, void *stream, void **params) {
  NEXT(hipModuleLaunchCooperativeKernel, int (*)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                                                 unsigned, void *, void **));
  int status;
  DISPATCH(AKA_API_MODULE_COOPERATIVE, function, no_dims, 0, stream, NULL, NULL,
           next_hipModuleLaunchCooperativeKernel(function, gx, gy, gz, bx, by, bz, shared, stream, params));
  return status;
}

int hipLaunchCooperativeKernelMultiDevice(void *list, int devices, unsigned flags) {
  NEXT(hipLaunchCooperativeKernelMultiDevice, int (*)(void *, int, unsigned));
  int status;
  DISPATCH(AKA_API_COOPERATIVE_MULTI_DEVICE, NULL, no_dims, 0, NULL, NULL, NULL,
           next_hipLaunchCooperativeKernelMultiDevice(list, devices, flags));
  return status;
}

int hipExtLaunchMultiKernelMultiDevice(void *list, int devices, unsigned flags) {
  NEXT(hipExtLaunchMultiKernelMultiDevice, int (*)(void *, int, unsigned));
  int status;
  DISPATCH(AKA_API_EXT_MULTI_KERNEL_MULTI_DEVICE, NULL, no_dims, 0, NULL, NULL, NULL,
           next_hipExtLaunchMultiKernelMultiDevice(list, devices, flags));
  return status;
}

int hipModuleLaunchCooperativeKernelMultiDevice(void *list, unsigned devices, unsigned flags) {
  NEXT(hipModuleLaunchCooperativeKernelMultiDevice, int (*)(void *, unsigned, unsigned));
  int status;
  DISPATCH(AKA_API_MODULE_COOPERATIVE_MULTI_DEVICE, NULL, no_dims, 0, NULL, NULL, NULL,
           next_hipModuleLaunchCooperativeKernelMultiDevice(list, devices, flags));
  return status;
}

int hipLaunchKernelExC(const void *config, const void *function, void **args) {
  NEXT(hipLaunchKernelExC, int (*)(const void *, const void *, void **));
  int status;
  DISPATCH(AKA_API_LAUNCH_KERNEL_EXC, function, no_dims, 0, NULL, NULL, NULL,
           next_hipLaunchKernelExC(config, function, args));
  return status;
}

int hipDrvLaunchKernelEx(const void *config, void *function, void **params, void **extra) {
  NEXT(hipDrvLaunchKernelEx, int (*)(const void *, void *, void **, void **));
  int status;
  DISPATCH(AKA_API_DRV_LAUNCH_KERNEL_EX, function, no_dims, 0, NULL, NULL, NULL,
           next_hipDrvLaunchKernelEx(config, function, params, extra));
  return status;
}

int hipGraphLaunch(void *graph, void *stream) {
  NEXT(hipGraphLaunch, int (*)(void *, void *));
  int status;
  DISPATCH(AKA_API_GRAPH_LAUNCH, NULL, no_dims, 0, stream, NULL, NULL, next_hipGraphLaunch(graph, stream));
  return status;
}

/* Deprecated, still exported by some runtimes: global sizes in work-items, with timing events. */
int hipHccModuleLaunchKernel(void *function, uint32_t wx, uint32_t wy, uint32_t wz, uint32_t lx, uint32_t ly,
                             uint32_t lz, size_t shared, void *stream, void **params, void **extra, void *start,
                             void *stop) {
  NEXT(hipHccModuleLaunchKernel, int (*)(void *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                         size_t, void *, void **, void **, void *, void *));
  int status;
  DISPATCH(AKA_API_HCC_MODULE_LAUNCH, function, no_dims, 0, stream, NULL, NULL,
           next_hipHccModuleLaunchKernel(function, wx, wy, wz, lx, ly, lz, shared, stream, params, extra, start,
                                         stop));
  return status;
}

/* Per-thread default stream variants (HIP_API_PER_THREAD_DEFAULT_STREAM). */
int hipLaunchKernel_spt(const void *function, aka_dim3 grid, aka_dim3 block, void **args, size_t shared,
                        void *stream) {
  NEXT(hipLaunchKernel_spt, int (*)(const void *, aka_dim3, aka_dim3, void **, size_t, void *));
  int status;
  DISPATCH(AKA_API_LAUNCH_KERNEL_SPT, function, no_dims, 0, stream, NULL, NULL,
           next_hipLaunchKernel_spt(function, grid, block, args, shared, stream));
  return status;
}

int hipLaunchCooperativeKernel_spt(const void *function, aka_dim3 grid, aka_dim3 block, void **args,
                                   uint32_t shared, void *stream) {
  NEXT(hipLaunchCooperativeKernel_spt, int (*)(const void *, aka_dim3, aka_dim3, void **, uint32_t, void *));
  int status;
  DISPATCH(AKA_API_COOPERATIVE_SPT, function, no_dims, 0, stream, NULL, NULL,
           next_hipLaunchCooperativeKernel_spt(function, grid, block, args, shared, stream));
  return status;
}

int hipGraphLaunch_spt(void *graph, void *stream) {
  NEXT(hipGraphLaunch_spt, int (*)(void *, void *));
  int status;
  DISPATCH(AKA_API_GRAPH_LAUNCH_SPT, NULL, no_dims, 0, stream, NULL, NULL, next_hipGraphLaunch_spt(graph, stream));
  return status;
}

int hipLaunchByPtr(const void *function) {
  NEXT(hipLaunchByPtr, int (*)(const void *));
  int status;
  DISPATCH(AKA_API_LAUNCH_BY_PTR, function, no_dims, 0, NULL, NULL, NULL, next_hipLaunchByPtr(function));
  return status;
}
