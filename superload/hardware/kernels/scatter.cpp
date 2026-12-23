#include "scatter_spans.h"

extern "C" __global__ __aicore__ void superload_scatter(GM_ADDR payload, GM_ADDR descriptors, uint32_t count)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    ScatterSpans<false>(payload, descriptors, count);
}
