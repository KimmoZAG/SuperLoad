#pragma once

#include "kernel_operator.h"

using namespace AscendC;

template<bool Duplicate>
__aicore__ inline void ScatterSpans(GM_ADDR payload, GM_ADDR descriptors, uint32_t count)
{
    InitSocState();
    constexpr uint32_t fields = Duplicate ? 4 : 3;

    constexpr uint32_t tileBytes = 32 * 1024;
    LocalTensor<uint8_t> tiles(TPosition::VECCALC, 0, Duplicate ? 2 * tileBytes : tileBytes);
    GlobalTensor<uint64_t> table;
    table.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t *>(descriptors));
    GlobalTensor<uint8_t> source;
    source.SetGlobalBuffer(payload);

    for (uint32_t span = GetBlockIdx(); span < count; span += GetBlockNum()) {
        const uint64_t offset = table.GetValue(span * fields);
        const uint64_t address = table.GetValue(span * fields + 1);
        const uint64_t bytes = table.GetValue(span * fields + fields - 1);
        GlobalTensor<uint8_t> destination;
        destination.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(address));
        GlobalTensor<uint8_t> second;
        if constexpr (Duplicate) {
            second.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(table.GetValue(span * fields + 2)));
        }
        uint32_t tileIndex = 0;
        for (uint64_t copied = 0; copied < bytes;) {
            const uint64_t remaining = bytes - copied;
            const uint32_t size = remaining < tileBytes ? remaining : tileBytes;
            if constexpr (Duplicate) {
                // Load the next tile while MTE3 writes the other tile to both targets.
                const uint32_t slot = tileIndex % 2;
                const auto event = slot == 0 ? EVENT_ID0 : EVENT_ID1;
                auto tile = tiles[slot * tileBytes];
                if (tileIndex >= 2) {
                    WaitFlag<HardEvent::MTE3_MTE2>(event);
                }
                DataCopy(tile, source[offset + copied], size);
                SetFlag<HardEvent::MTE2_MTE3>(event);
                WaitFlag<HardEvent::MTE2_MTE3>(event);
                DataCopy(destination[copied], tile, size);
                DataCopy(second[copied], tile, size);
                SetFlag<HardEvent::MTE3_MTE2>(event);
                ++tileIndex;
            } else {
                DataCopy(tiles, source[offset + copied], size);
                SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
                WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
                DataCopy(destination[copied], tiles, size);
                SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            }
            copied += size;
        }
        if constexpr (Duplicate) {
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            if (tileIndex > 1) {
                WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID1);
            }
        }
    }
    PipeBarrier<PIPE_ALL>();
}
