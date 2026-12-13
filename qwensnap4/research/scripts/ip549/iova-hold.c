/* IP-549 step 11: does each process get its own DSP mapping room? As scripts/ip465/iova-probe.c, but it keeps its
 * mappings for <hold> seconds before it closes. Run one copy that maps <max chunks> and holds, then a second copy while
 * the first holds: if the second maps the full room (3,570 MiB on the Snaps), the room is per process.
 * usage: iova-hold <chunk MiB> <max chunks> <hold seconds>
 * build: gcc -O2 -o iova-hold iova-hold.c -I<fastrpc>/include/fastrpc -L<fastrpc>/lib -lcdsprpc */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "remote.h"
#include "rpcmem.h"
int main(int argc, char **argv) {
    size_t mib  = argc > 1 ? strtoull(argv[1], 0, 0) : 255;
    int    maxn = argc > 2 ? atoi(argv[2]) : 64;
    int    hold = argc > 3 ? atoi(argv[3]) : 0;
    size_t size = mib << 20;
    struct remote_rpc_control_unsigned_module um = { .domain = CDSP_DOMAIN_ID, .enable = 1 };
    int err = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &um, sizeof(um));
    remote_handle64 h = 0;
    err = remote_handle64_open("file:///libggml-htp-v73.so?htp_iface_skel_handle_invoke&_modver=1.0&_dom=cdsp", &h);
    if (err) { printf("open skel: 0x%x\n", err); return 2; }
    size_t total = 0; int n = 0;
    for (; n < maxn; n++) {
        void *p = rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int) size);
        if (!p) { printf("rpcmem_alloc failed at #%d\n", n); break; }
        int fd = rpcmem_to_fd(p);
        err = fastrpc_mmap(CDSP_DOMAIN_ID, fd, p, 0, size, FASTRPC_MAP_FD_DELAYED);
        if (err) { printf("fastrpc_mmap failed at #%d (0x%x) after %zu MiB mapped\n", n, err, total >> 20); break; }
        total += size;
    }
    printf("RESULT pid=%d mapped=%d chunks = %zu MiB, holding %d s\n", (int) getpid(), n, total >> 20, hold);
    fflush(stdout);
    sleep(hold);
    remote_handle64_close(h);
    return 0;
}
