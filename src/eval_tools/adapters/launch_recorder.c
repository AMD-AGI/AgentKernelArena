/*
 * Kernel launch recorder for the sanitize capture lane (HIP and FlyDSL roles).
 *
 * The image-owned schema-v3 entry point builds this file into a shared library
 * and preloads it into the capture process only. It interposes the HIP launch
 * entry points that compiled HIP extensions (hipLaunchKernel, through the
 * <<<>>> stub) and module-based runtimes (hipModuleLaunchKernel,
 * hipExtModuleLaunchKernel) call through their PLT, and remembers which code
 * object image and kernel name every hipFunction_t came from. Each launch is
 * forwarded to the real runtime unchanged; when the workspace runner has
 * installed a callback, it is called before the launch (phase 0) and after it
 * returns (phase 1, with the runtime's status) so the runner can snapshot the
 * memory the launch reaches; it also receives the caller's return address, so
 * launches made by PyTorch's and ROCm's own libraries can be told apart. The
 * callback's own HIP calls are not recorded.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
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

enum { AKA_API_LAUNCH_KERNEL = 0, AKA_API_MODULE_LAUNCH = 1, AKA_API_EXT_MODULE_LAUNCH = 2 };

static aka_launch_callback_t callback;
static __thread int inside;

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
int aka_launch_recorder_version(void) { return 1; }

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

/* The code object image and kernel name a hipFunction_t came from; 0 when it is unknown. */
int aka_launch_recorder_function(const void *function, const unsigned char **image, size_t *size,
                                 const char **name) {
  int found = 0;
  pthread_mutex_lock(&table_lock);
  for (size_t i = 0; i < function_count && !found; ++i) {
    if (functions[i].function != function) continue;
    for (size_t j = 0; j < module_count; ++j) {
      if (modules[j].module == functions[i].module && modules[j].image) {
        *image = modules[j].image;
        *size = modules[j].size;
        *name = functions[i].name;
        found = 1;
        break;
      }
    }
  }
  pthread_mutex_unlock(&table_lock);
  return found;
}

#define NEXT(symbol, type)                                                                         \
  static __typeof__(type) next_##symbol;                                                          \
  if (!next_##symbol) next_##symbol = (type)dlsym(RTLD_NEXT, #symbol);                             \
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

int hipLaunchKernel(const void *function, aka_dim3 grid, aka_dim3 block, void **args, size_t shared,
                    void *stream) {
  NEXT(hipLaunchKernel, int (*)(const void *, aka_dim3, aka_dim3, void **, size_t, void *));
  const void *caller = __builtin_return_address(0);
  const unsigned dims[6] = {grid.x, grid.y, grid.z, block.x, block.y, block.z};
  notify(0, AKA_API_LAUNCH_KERNEL, function, dims, shared, stream, args, NULL, 0, caller);
  int status = next_hipLaunchKernel(function, grid, block, args, shared, stream);
  notify(1, AKA_API_LAUNCH_KERNEL, function, dims, shared, stream, args, NULL, status, caller);
  return status;
}

int hipModuleLaunchKernel(void *function, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by,
                          unsigned bz, unsigned shared, void *stream, void **params, void **extra) {
  NEXT(hipModuleLaunchKernel, int (*)(void *, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                                      unsigned, void *, void **, void **));
  const void *caller = __builtin_return_address(0);
  const unsigned dims[6] = {gx, gy, gz, bx, by, bz};
  notify(0, AKA_API_MODULE_LAUNCH, function, dims, shared, stream, params, extra, 0, caller);
  int status = next_hipModuleLaunchKernel(function, gx, gy, gz, bx, by, bz, shared, stream, params, extra);
  notify(1, AKA_API_MODULE_LAUNCH, function, dims, shared, stream, params, extra, status, caller);
  return status;
}

/* Global sizes are in work-items here; the runner converts them to workgroups. */
int hipExtModuleLaunchKernel(void *function, uint32_t wx, uint32_t wy, uint32_t wz, uint32_t lx, uint32_t ly,
                             uint32_t lz, size_t shared, void *stream, void **params, void **extra, void *start,
                             void *stop, uint32_t flags) {
  NEXT(hipExtModuleLaunchKernel, int (*)(void *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                         size_t, void *, void **, void **, void *, void *, uint32_t));
  const void *caller = __builtin_return_address(0);
  const unsigned dims[6] = {wx, wy, wz, lx, ly, lz};
  notify(0, AKA_API_EXT_MODULE_LAUNCH, function, dims, shared, stream, params, extra, 0, caller);
  int status =
      next_hipExtModuleLaunchKernel(function, wx, wy, wz, lx, ly, lz, shared, stream, params, extra, start, stop,
                                    flags);
  notify(1, AKA_API_EXT_MODULE_LAUNCH, function, dims, shared, stream, params, extra, status, caller);
  return status;
}
