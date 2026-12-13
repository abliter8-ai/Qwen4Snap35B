/* IP-465: how much DMA-heap memory can one CDSP user PD map through FastRPC on this kernel? */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "remote.h"
#include "rpcmem.h"
int main(int argc, char **argv) {
    size_t mib   = argc > 1 ? strtoull(argv[1], 0, 0) : 255;
    int    mode  = argc > 2 ? atoi(argv[2]) : 0;           /* 0 = FD_DELAYED, 1 = FD (pinned) */
    int    maxn  = argc > 3 ? atoi(argv[3]) : 64;
    size_t size  = mib << 20;
    struct remote_rpc_control_unsigned_module um = { .domain = CDSP_DOMAIN_ID, .enable = 1 };
    int err = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &um, sizeof(um));
    printf("unsigned PD control: 0x%x\n", err);
    remote_handle64 h = 0;
    err = remote_handle64_open("file:///libggml-htp-v73.so?htp_iface_skel_handle_invoke&_modver=1.0&_dom=cdsp", &h);
    printf("open skel: 0x%x\n", err);
    if (err) return 2;
    size_t total = 0; int n = 0;
    for (; n < maxn; n++) {
        void *p = rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int) size);
        if (!p) { printf("rpcmem_alloc failed at #%d\n", n); break; }
        int fd = rpcmem_to_fd(p);
        err = fastrpc_mmap(CDSP_DOMAIN_ID, fd, p, 0, size, mode ? FASTRPC_MAP_FD : FASTRPC_MAP_FD_DELAYED);
        if (err) { printf("fastrpc_mmap failed at #%d (0x%x) after %zu MiB mapped\n", n, err, total >> 20); break; }
        total += size;
    }
    printf("RESULT chunk=%zu MiB mode=%s mapped=%d chunks = %zu MiB\n", mib, mode ? "FD" : "FD_DELAYED", n, total >> 20);
    remote_handle64_close(h);
    return 0;
}
