// IP-549: memory read bandwidth of the iGPU through a Vulkan compute shader (vkbw.comp).
// usage: vkbw <device index> <buffer MB> <t_start> <t_end> <vkbw.spv> [vec4s per invocation]     (times: unix seconds, so that the CPU test
// bw2 can measure the same window). Each dispatch reads the whole buffer once; dispatches run back to back.
#define _GNU_SOURCE
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#define CK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { fprintf(stderr, "%s -> %d (line %d)\n", #x, r_, __LINE__); exit(1); } } while (0)
static double now(void) { struct timespec t; clock_gettime(CLOCK_REALTIME, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static VkDevice dev; static VkPhysicalDevice pd;
static void mkbuf(VkDeviceSize size, VkBuffer *b, VkDeviceMemory *m) {
    VkBufferCreateInfo bi = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, .sharingMode = VK_SHARING_MODE_EXCLUSIVE };
    CK(vkCreateBuffer(dev, &bi, 0, b));
    VkMemoryRequirements rq; vkGetBufferMemoryRequirements(dev, *b, &rq);
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    uint32_t want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, ti = UINT32_MAX;
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) if ((rq.memoryTypeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) { ti = i; break; }
    if (ti == UINT32_MAX) { fprintf(stderr, "no host-visible memory type\n"); exit(1); }
    VkMemoryAllocateInfo ai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = rq.size, .memoryTypeIndex = ti };
    CK(vkAllocateMemory(dev, &ai, 0, m)); CK(vkBindBufferMemory(dev, *b, *m, 0));
}
int main(int argc, char **argv) {
    if (argc < 6) { fprintf(stderr, "usage: vkbw <dev> <MB> <t_start> <t_end> <spv>\n"); return 2; }
    uint32_t di = atoi(argv[1]); VkDeviceSize sz = (VkDeviceSize)atol(argv[2]) << 20; double t0 = atof(argv[3]), t1 = atof(argv[4]);
    const uint32_t chunk = argc > 6 ? (uint32_t)atoi(argv[6]) : 4096; uint32_t nchunks = (uint32_t)(sz / 16 / chunk);   // vec4s per invocation (default 64 KiB)
    VkApplicationInfo app = { VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_1 };
    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app };
    VkInstance inst; CK(vkCreateInstance(&ici, 0, &inst));
    uint32_t n = 8; VkPhysicalDevice pds[8]; vkEnumeratePhysicalDevices(inst, &n, pds);
    if (di >= n) { fprintf(stderr, "device %u of %u\n", di, n); return 1; }
    pd = pds[di]; VkPhysicalDeviceProperties pp; vkGetPhysicalDeviceProperties(pd, &pp);
    uint32_t nq = 16, qf = UINT32_MAX; VkQueueFamilyProperties qp[16]; vkGetPhysicalDeviceQueueFamilyProperties(pd, &nq, qp);
    for (uint32_t i = 0; i < nq; i++) if (qp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qf = i; break; }
    float prio = 1; VkDeviceQueueCreateInfo qi = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueFamilyIndex = qf, .queueCount = 1, .pQueuePriorities = &prio };
    VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .queueCreateInfoCount = 1, .pQueueCreateInfos = &qi };
    CK(vkCreateDevice(pd, &dci, 0, &dev)); VkQueue q; vkGetDeviceQueue(dev, qf, 0, &q);
    VkBuffer bin, bout; VkDeviceMemory min, mout; mkbuf(sz, &bin, &min); mkbuf(65536 * 4, &bout, &mout);
    void *p; CK(vkMapMemory(dev, min, 0, sz, 0, &p)); memset(p, 1, sz); vkUnmapMemory(dev, min);
    uint32_t *po; CK(vkMapMemory(dev, mout, 0, 65536 * 4, 0, (void **)&po)); memset(po, 0, 65536 * 4);
    VkDescriptorSetLayoutBinding lb[2] = { { 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, 0 }, { 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, 0 } };
    VkDescriptorSetLayoutCreateInfo li = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = 2, .pBindings = lb };
    VkDescriptorSetLayout dsl; CK(vkCreateDescriptorSetLayout(dev, &li, 0, &dsl));
    VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, 8 };
    VkPipelineLayoutCreateInfo pli = { VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr };
    VkPipelineLayout pl; CK(vkCreatePipelineLayout(dev, &pli, 0, &pl));
    FILE *f = fopen(argv[5], "rb"); if (!f) { perror(argv[5]); return 1; } fseek(f, 0, SEEK_END); long cs = ftell(f); rewind(f);
    uint32_t *code = malloc(cs); if (fread(code, 1, cs, f) != (size_t)cs) return 1; fclose(f);
    VkShaderModuleCreateInfo smi = { VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = cs, .pCode = code };
    VkShaderModule sm; CK(vkCreateShaderModule(dev, &smi, 0, &sm));
    VkComputePipelineCreateInfo cpi = { VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .stage = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sm, .pName = "main" }, .layout = pl };
    VkPipeline pipe; CK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi, 0, &pipe));
    VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2 };
    VkDescriptorPoolCreateInfo dpi = { VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &ps };
    VkDescriptorPool dp; CK(vkCreateDescriptorPool(dev, &dpi, 0, &dp));
    VkDescriptorSetAllocateInfo dai = { VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dp, .descriptorSetCount = 1, .pSetLayouts = &dsl };
    VkDescriptorSet ds; CK(vkAllocateDescriptorSets(dev, &dai, &ds));
    VkDescriptorBufferInfo b0 = { bin, 0, VK_WHOLE_SIZE }, b1 = { bout, 0, VK_WHOLE_SIZE };
    VkWriteDescriptorSet wr[2] = { { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &b0 },
                                   { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &b1 } };
    vkUpdateDescriptorSets(dev, 2, wr, 0, 0);
    VkCommandPoolCreateInfo cpci = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = qf };
    VkCommandPool cp; CK(vkCreateCommandPool(dev, &cpci, 0, &cp));
    VkCommandBufferAllocateInfo cai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = cp, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
    VkCommandBuffer cb; CK(vkAllocateCommandBuffers(dev, &cai, &cb));
    VkCommandBufferBeginInfo bgi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    CK(vkBeginCommandBuffer(cb, &bgi));
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, 0);
    uint32_t pc[2] = { chunk, nchunks }; vkCmdPushConstants(cb, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, pc);
    vkCmdDispatch(cb, (nchunks + 63) / 64, 1, 1);
    CK(vkEndCommandBuffer(cb));
    VkFenceCreateInfo fi = { VK_STRUCTURE_TYPE_FENCE_CREATE_INFO }; VkFence fence; CK(vkCreateFence(dev, &fi, 0, &fence));
    VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb };
    // warm-up and proof that the shader read the data: each uint is 0x01010101, four per vec4
    double w0 = now(); CK(vkQueueSubmit(q, 1, &si, fence)); CK(vkWaitForFences(dev, 1, &fence, VK_TRUE, 20000000000ull)); CK(vkResetFences(dev, 1, &fence)); double w1 = now();
    uint32_t expect = (uint32_t)(chunk * 4ull * 0x01010101u);
    uint32_t last = (nchunks - 1) & 65535u;                       // every part has the same sum, so cells that are written twice still prove the read
    int ok = po[0] == expect && po[last] == expect && po[last / 2] == expect;
    if (!ok) fprintf(stderr, "sum check: expect %08x, got s[0]=%08x s[1]=%08x s[%u]=%08x\n", expect, po[0], po[1], last, po[last]);
    while (now() < t0) { struct timespec ts = { 0, 1000000 }; nanosleep(&ts, 0); }
    double a = now(), b = a; uint64_t cnt = 0;
    while (b < t1) { CK(vkQueueSubmit(q, 1, &si, fence)); CK(vkWaitForFences(dev, 1, &fence, VK_TRUE, 20000000000ull)); CK(vkResetFences(dev, 1, &fence)); cnt++; b = now(); }
    printf("gpu %s  buffer=%lu MiB  part=%u B  first=%.1f ms  sum_ok=%d  dispatches=%lu  %.1f ms each  %.1f GB/s\n", pp.deviceName, (unsigned long)(sz >> 20), chunk * 16, (w1 - w0) * 1e3, ok,
           (unsigned long)cnt, (b - a) * 1e3 / (cnt ? cnt : 1), cnt * (double)sz / 1e9 / (b - a));
    return ok ? 0 : 3;
}
