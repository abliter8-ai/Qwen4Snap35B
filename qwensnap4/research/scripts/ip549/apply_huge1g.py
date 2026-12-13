#!/usr/bin/env python3
"""IP-549 decode pass, step 17: the CPU weights on 1 GiB huge pages in one half of the memory (patch 0017 candidate).
usage: apply_huge1g.py <source tree>

The Snap's memory has two halves (34 to 48 GiB and 48 to 64 GiB of physical address); reads inside one half run at
105 to 108 GB/s, reads spread over both at 86 to 93 GB/s (qwensnap4/kernel/BANDWIDTH.md).
Under -rtr with deferred n-gram tables the loader gives each repacked weight its own CPU buffer (several hundred
buffers, none of 1 GiB). With IP549_HUGE1G=1 the CPU buffer type maps, at its first call, all free 1 GiB huge pages
(or IP549_HUGE1G_GB of them) as one arena, and places each CPU buffer of 64 KiB up to 1 GiB in it, one after another,
until the arena is full; larger buffers (KV cache, compute buffers) and the rest use malloc. Buffers in the arena are
never freed (weights live as long as the process). Pages reserved at boot (hugepagesz=1G hugepages=15) are taken
from the top of the physical memory, so the weights sit in the upper half. The data is the same; only its place in
memory changes."""
import sys
from pathlib import Path

p = Path(sys.argv[1]) / "ggml/src/ggml-backend.cpp"
s = p.read_text()
a = "// for buffers from ptr, free is not called\nstatic struct ggml_backend_buffer_i cpu_backend_buffer_i_from_ptr = {\n"
assert s.count(a) == 1
s = s.replace(a, r'''#if defined(__linux__)
// IP-549 step 17: CPU buffers in an arena of 1 GiB huge pages (IP549_HUGE1G=1)
#include <sys/mman.h>
#include <cerrno>
#include <mutex>
#ifndef MAP_HUGE_SHIFT
#define MAP_HUGE_SHIFT 26
#endif
GGML_CALL static void ggml_backend_cpu_buffer_free_buffer_arena(ggml_backend_buffer_t buffer) {
    GGML_UNUSED(buffer); // weights in the arena live as long as the process
}
static struct ggml_backend_buffer_i cpu_backend_buffer_i_arena = {
    /* .get_name        = */ ggml_backend_cpu_buffer_name,
    /* .free_buffer     = */ ggml_backend_cpu_buffer_free_buffer_arena,
    /* .get_base        = */ ggml_backend_cpu_buffer_get_base,
    /* .init_tensor     = */ NULL,
    /* .memset_tensor   = */ ggml_backend_cpu_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cpu_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cpu_buffer_get_tensor,
    /* .cpy_tensor      = */ ggml_backend_cpu_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cpu_buffer_clear,
    /* .reset           = */ NULL,
};
static void * ip549_arena_get(size_t size) {
    static std::mutex mu;
    static int state = -1;          // -1 not tried, 0 off, 1 on
    static char * base = nullptr;
    static size_t len = 0, off = 0, n_bufs = 0;
    static bool full_said = false;
    std::lock_guard<std::mutex> lock(mu);
    if (state < 0) {
        const char * e = getenv("IP549_HUGE1G");
        state = 0;
        if (e && *e == '1') {
            long n = 0;
            if (const char * g = getenv("IP549_HUGE1G_GB")) n = atol(g);
            if (n <= 0) {
                if (FILE * f = fopen("/sys/kernel/mm/hugepages/hugepages-1048576kB/free_hugepages", "r")) {
                    if (fscanf(f, "%ld", &n) != 1) n = 0;
                    fclose(f);
                }
            }
            if (n > 0) {
                void * p = mmap(NULL, (size_t) n << 30, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | (30 << MAP_HUGE_SHIFT), -1, 0);
                if (p != MAP_FAILED) {
                    base = (char *) p; len = (size_t) n << 30; state = 1;
                    fprintf(stderr, "IP-549: weight arena on %ld huge pages of 1 GiB\n", n);
                } else {
                    fprintf(stderr, "IP-549: no arena of %ld huge pages of 1 GiB (%s); malloc\n", n, strerror(errno));
                }
            } else {
                fprintf(stderr, "IP-549: no free 1 GiB huge pages; malloc\n");
            }
        }
    }
    if (state != 1 || size < (64u << 10) || size >= (1ull << 30)) return nullptr;
    const size_t start = (off + 4095) & ~(size_t) 4095;
    if (start + size > len) {
        if (!full_said) {
            fprintf(stderr, "IP-549: weight arena full after %zu buffers, %.1f MiB; malloc for the rest\n", n_bufs, off/1048576.0);
            full_said = true;
        }
        return nullptr;
    }
    off = start + size;
    n_bufs++;
    if ((n_bufs % 200) == 0) fprintf(stderr, "IP-549: weight arena: %zu buffers, %.1f MiB\n", n_bufs, off/1048576.0);
    return base + start;
}
#endif

''' + a)
b = "    size += TENSOR_ALIGNMENT;   // malloc may return an address that is not aligned\n    void * data = malloc(size); // TODO: use GGML_ALIGNED_MALLOC (move to ggml-impl.h)\n"
assert s.count(b) == 1
s = s.replace(b, r'''    size += TENSOR_ALIGNMENT;   // malloc may return an address that is not aligned
#if defined(__linux__)
    if (void * ap = ip549_arena_get(size)) {
        return ggml_backend_buffer_init(buft, cpu_backend_buffer_i_arena, ap, size);
    }
#endif
    void * data = malloc(size); // TODO: use GGML_ALIGNED_MALLOC (move to ggml-impl.h)
''')
p.write_text(s)
print("huge1g arena applied")
