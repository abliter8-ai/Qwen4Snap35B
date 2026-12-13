// IP-540: message format between an inference engine and the NPU product coprocessor (npud).
// One fixed-size message per request and per reply on a SOCK_SEQPACKET unix socket. Bulk data moves through a
// shared-memory object that the client creates and names in HELLO.
#pragma once
#include <stdint.h>

enum {
    IP540_HELLO  = 1, // name = shm object name, u = shm size, a = largest block (tokens)
    IP540_WEIGHT = 2, // a = ggml type, b = rows (outputs), c = cols (inputs), d = matrices (0 or 1: one), u = bytes, off[0] = shm offset,
                      // v = type to upload as (0: the coprocessor chooses); reply status = id
    IP540_COMMIT = 3, // upload the staged weights; reply a = weights on the NPU, u = bytes, int32 ok[id] at shm offset 0
    IP540_RUN    = 4, // a = tokens, b = cols, c = products, ids[] = weight ids, off[0] = input, off[1 + i] = output i
    IP540_BYE    = 5,
    IP540_IOBUF  = 7, // a = size in MB of a data buffer on the NPU that the client maps too; the reply carries its fd (SCM_RIGHTS) and u = bytes.
                      // RUN and RUNID with d = 1 take their offsets in that buffer: no copy inside the coprocessor
    IP540_RUNID  = 6, // a = rows of the input, b = cols, c = most rows a later call can have, ids[0] = weight id (a stack of matrices), off[0] = input (a x b f32),
                      // off[1] = output (a x rows f32), v = shm offset of a int32 matrix indices (one per input row)
};

#define IP540_MAX_GROUP 16

struct ip540_msg {
    uint32_t op;
    int32_t  status; // reply: 0 or an id on success, negative on failure
    uint32_t a, b, c, d;
    uint64_t u, v;
    char     name[128];
    int32_t  ids[IP540_MAX_GROUP];
    uint64_t off[IP540_MAX_GROUP + 1];
    double   t[4]; // reply to RUN: milliseconds for input copy, compute, output copy, total
};
