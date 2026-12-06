#include "kernel_operator.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void superload_scatter(GM_ADDR payload, GM_ADDR descriptors, uint32_t count)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    InitSocState();

    constexpr uint32_t tileBytes = 32 * 1024;
    LocalTensor<uint8_t> tile(TPosition::VECCALC, 0, tileBytes);
    GlobalTensor<uint64_t> table;
    table.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t *>(descriptors));
    GlobalTensor<uint8_t> source;
    source.SetGlobalBuffer(payload);

    for (uint32_t span = GetBlockIdx(); span < count; span += GetBlockNum()) {
        const uint64_t offset = table.GetValue(span * 3);
        const uint64_t address = table.GetValue(span * 3 + 1);
        const uint64_t bytes = table.GetValue(span * 3 + 2);
        GlobalTensor<uint8_t> destination;
        destination.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(address));
        for (uint64_t copied = 0; copied < bytes;) {
            const uint64_t remaining = bytes - copied;
            const uint32_t size = remaining < tileBytes ? remaining : tileBytes;
            DataCopy(tile, source[offset + copied], size);
            SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
            DataCopy(destination[copied], tile, size);
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            copied += size;
        }
    }
    PipeBarrier<PIPE_ALL>();
}
