// Per-head RMSNorm of 128 features with a weight, then optionally the
// rotary positions in rotate-half form:
//   n = x / sqrt(mean(x^2) + eps) * w      (rounded to the output precision)
//   y = [n_lo * cos - n_hi * sin, n_hi * cos + n_lo * sin]
// One group of 64 threads per (head, row); thread p takes features p and
// p + 64. Heads below qHeads use the first 128 weights, the rest the next
// 128 (a stacked q|k projection normed in one dispatch). The weights are
// fp32; cos and sin [rows, 64] fp32 at row ropeRow0 + row.
//
// Defines: INHALF, OUTHALF, ROPE.

#include "common.hlsl"

cbuffer Constants : register(b0)
{
    uint rows;
    uint ldx;
    uint ldy;
    uint qHeads;
    uint ropeRow0;
    float epsilon;
};

RWByteAddressBuffer X : register(u0);
RWByteAddressBuffer NW : register(u1);
RWByteAddressBuffer C : register(u2);
RWByteAddressBuffer Sn : register(u3);
RWByteAddressBuffer Y : register(u4);

#ifndef ROPE
#define ROPE 0
#endif

groupshared float partial[2];

float load_x(uint element)
{
#if INHALF
    return load_half(X, element);
#else
    return load_float(X, element);
#endif
}

float round_out(float value)
{
#if OUTHALF
    return round_half(value);
#else
    return value;
#endif
}

void store_y(uint element, float value)
{
#if OUTHALF
    Y.Store<half>(element * 2u, to_half(value));
#else
    Y.Store(element * 4u, asuint(value));
#endif
}

[numthreads(64, 1, 1)]
void main(uint3 groupId : SV_GroupID, uint p : SV_GroupIndex)
{
    uint head = groupId.x;
    uint row = groupId.y;
    uint xBase = row * ldx + head * 128u;
    float lo = load_x(xBase + p);
    float hi = load_x(xBase + p + 64u);

    float wave = WaveActiveSum(lo * lo + hi * hi);
    uint lanes = WaveGetLaneCount();
    float total;
    if (lanes >= 64u)
    {
        total = wave;
    }
    else
    {
        if (WaveIsFirstLane())
        {
            partial[p / lanes] = wave;
        }
        GroupMemoryBarrierWithGroupSync();
        total = partial[0] + partial[1];
    }
    float inverse = rsqrt(total / 128.0f + epsilon);
    uint w = head < qHeads ? 0u : 128u;
    lo = round_out(lo * inverse * load_float(NW, w + p));
    hi = round_out(hi * inverse * load_float(NW, w + p + 64u));

#if ROPE
    uint r = (ropeRow0 + row) * 64u + p;
    float c = load_float(C, r);
    float s = load_float(Sn, r);
    float a = lo * c - hi * s;
    float b = hi * c + lo * s;
    lo = a;
    hi = b;
#endif
    uint yBase = row * ldy + head * 128u;
    store_y(yBase + p, lo);
    store_y(yBase + p + 64u, hi);
}
