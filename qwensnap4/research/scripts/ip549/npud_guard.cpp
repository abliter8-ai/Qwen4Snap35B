// IP-549: the Hexagon backend throws a C++ exception when a buffer does not map in the DSP session (fastrpc_mmap).
// npud is C, so the exception ended the process inside a FastRPC call; the kernel then keeps that session's memory and
// the NPU takes no new mapping until the host restarts (10 December). This guard turns the exception into an error code.
#include "ggml.h"
#include "ggml-backend.h"
#include <cstdio>
#include <exception>

extern "C" { int npud_failed = 0; } // set once; the coprocessor then refuses every later request and closes in the normal way

extern "C" int npud_compute(ggml_backend_t be, struct ggml_cgraph * gr) {
    if (npud_failed) return -100;
    try {
        return (int) ggml_backend_graph_compute(be, gr);
    } catch (const std::exception & e) {
        fprintf(stderr, "npud: the NPU refused a call (%s); no more NPU work in this session\n", e.what());
    } catch (...) {
        fprintf(stderr, "npud: the NPU refused a call; no more NPU work in this session\n");
    }
    fflush(stderr);
    npud_failed = 1;
    return -100;
}
