// Q [rows, columns] int8 and S [rows, columns / 32] fp32 from X [rows,
// columns] at half precision: each run of 32 columns of a row scaled by its
// largest magnitude over 127 and rounded to the nearest. One thread per run.

#include "common.hlsl"

cbuffer Constants : register(b0)
{
    uint rows;
    uint columns;
    uint ldx;
    uint groupsX;
};

RWByteAddressBuffer X : register(u0);
RWByteAddressBuffer Q : register(u1);
RWByteAddressBuffer S : register(u2);

[numthreads(256, 1, 1)]
void main(uint3 groupId : SV_GroupID, uint tid : SV_GroupIndex)
{
    uint run = (groupId.y * groupsX + groupId.x) * 256u + tid;
    uint runsPerRow = columns / 32u;
    uint row = run / runsPerRow;
    if (row >= rows)
    {
        return;
    }
    uint column = (run % runsPerRow) * 32u;
    uint words[16];
    [unroll] for (uint c = 0; c < 4; c++)
    {
        uint4 v = X.Load4((row * ldx + column) * 2u + c * 16u);
        words[c * 4u + 0u] = v.x;
        words[c * 4u + 1u] = v.y;
        words[c * 4u + 2u] = v.z;
        words[c * 4u + 3u] = v.w;
    }
    float largest = 0.0f;
    [unroll] for (uint i = 0; i < 16; i++)
    {
        float2 pair = (float2)unpack_half2(words[i]);
        largest = max(largest, max(abs(pair.x), abs(pair.y)));
    }
    float scale = largest / 127.0f;
    float inverse = largest > 0.0f ? 127.0f / largest : 0.0f;
    uint packed[8];
    [unroll] for (uint p = 0; p < 8; p++)
    {
        float2 lo = (float2)unpack_half2(words[p * 2u]);
        float2 hi = (float2)unpack_half2(words[p * 2u + 1u]);
        int4 q = int4(round(float4(lo, hi) * inverse));
        packed[p] = (uint)(q.x & 0xff) | ((uint)(q.y & 0xff) << 8) | ((uint)(q.z & 0xff) << 16)
            | ((uint)(q.w & 0xff) << 24);
    }
    uint address = row * columns + column;
    Q.Store4(address, uint4(packed[0], packed[1], packed[2], packed[3]));
    Q.Store4(address + 16u, uint4(packed[4], packed[5], packed[6], packed[7]));
    S.Store((row * runsPerRow + column / 32u) * 4u, asuint(scale));
}
