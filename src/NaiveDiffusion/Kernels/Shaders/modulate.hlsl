// One row of the residual stream normalized and modulated:
//   y = norm(x) * (1 + scale) + shift
// norm is LayerNorm without affine, (x - mean) / sqrt(var + eps), or with
// RMS, x / sqrt(mean(x^2) + eps) * w. scale and shift are vectors of the
// width taken from S at offset scale0 (shift0) for rows below split and
// scale1 (shift1) from there on, each plus T's vector at scaleAdd
// (shiftAdd) when ADD. Everything in fp32; y stored at the compute
// precision. One group of 256 threads per row; PER = width / 256.
//
// Defines: RMS, SHIFT, ADD, HALF (y half), PER.

#include "common.hlsl"

cbuffer Constants : register(b0)
{
    uint rows;
    uint width;
    uint ldx;
    uint ldy;
    uint split;
    uint scale0;
    uint scale1;
    uint shift0;
    uint shift1;
    uint scaleAdd;
    uint shiftAdd;
    float epsilon;
    uint groupsX;
};

RWByteAddressBuffer X : register(u0);
RWByteAddressBuffer NW : register(u1);
RWByteAddressBuffer S : register(u2);
RWByteAddressBuffer T : register(u3);
RWByteAddressBuffer Y : register(u4);

#ifndef RMS
#define RMS 0
#endif
#ifndef SHIFT
#define SHIFT 0
#endif
#ifndef ADD
#define ADD 0
#endif

groupshared float partial[8];

float group_sum(float value, uint tid)
{
    float wave = WaveActiveSum(value);
    uint lanes = WaveGetLaneCount();
    if (WaveIsFirstLane())
    {
        partial[tid / lanes] = wave;
    }
    GroupMemoryBarrierWithGroupSync();
    float total = 0.0f;
    for (uint i = 0; i < 256u / lanes; i++)
    {
        total += partial[i];
    }
    GroupMemoryBarrierWithGroupSync();
    return total;
}

[numthreads(256, 1, 1)]
void main(uint3 groupId : SV_GroupID, uint tid : SV_GroupIndex)
{
    uint row = groupId.y * groupsX + groupId.x;
    if (row >= rows)
    {
        return;
    }
    float v[PER];
    float sum = 0.0f;
    [unroll] for (uint c = 0; c < PER; c++)
    {
        v[c] = load_float(X, row * ldx + tid + 256u * c);
        sum += RMS ? v[c] * v[c] : v[c];
    }
    float inverse;
#if RMS
    inverse = rsqrt(group_sum(sum, tid) / (float)width + epsilon);
#else
    float mean = group_sum(sum, tid) / (float)width;
    float squares = 0.0f;
    [unroll] for (uint c2 = 0; c2 < PER; c2++)
    {
        v[c2] -= mean;
        squares += v[c2] * v[c2];
    }
    inverse = rsqrt(group_sum(squares, tid) / (float)width + epsilon);
#endif

    uint scaleBase = row < split ? scale0 : scale1;
#if SHIFT
    uint shiftBase = row < split ? shift0 : shift1;
#endif
    [unroll] for (uint c3 = 0; c3 < PER; c3++)
    {
        uint column = tid + 256u * c3;
        float n = v[c3] * inverse;
#if RMS
        n *= load_float(NW, column);
#endif
        float scale = load_float(S, scaleBase + column);
#if ADD
        scale += load_float(T, scaleAdd + column);
#endif
        float y = n * (scale + 1.0f);
#if SHIFT
        float shift = load_float(S, shiftBase + column);
#if ADD
        shift += load_float(T, shiftAdd + column);
#endif
        y += shift;
#endif
#if HALF
        Y.Store<half>((row * ldy + column) * 2u, to_half(y));
#else
        Y.Store((row * ldy + column) * 4u, asuint(y));
#endif
    }
}
