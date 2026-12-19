// Multi-head attention, softmax(q k^T / sqrt(128)) v, over heads of 128
// features, one group per (block of BQ queries, head), walking the keys a
// tile of BK at a time with the online softmax: the scores never leave the
// group, so the cost is the two products and nothing is written but the
// output.
//
// Q [queries, heads*128], K and V [keys, kvHeads*128] at the compute
// precision, rows at the given strides (in elements); query head h reads
// key head h / group. O [queries, heads*128] likewise, optionally times a
// gate G at the same layout (Krea 2's sigmoid gate).
//
// Key j of query i is read when j < limit and, with CAUSAL, j <= i; limit
// is keys, or the int32 at limitIndex of L minus limitBias when USELIMIT.
// Disallowed keys get no weight; a query always has at least key 0.
//
// HALF 1: fp16 data, products on dot2add, BQ 64 x BK 32 (32 KiB of LDS);
// HALF 0: fp32 data and products, BQ 32 x BK 16.

#include "common.hlsl"

cbuffer Constants : register(b0)
{
    uint queries;
    uint keys;
    uint qStride;
    uint kStride;
    uint vStride;
    uint oStride;
    uint group;
    uint limitIndex;
    uint limitBias;
    uint gStride;
    uint gColumn;
    uint queryOffset;
};

RWByteAddressBuffer Q : register(u0);
RWByteAddressBuffer K : register(u1);
RWByteAddressBuffer V : register(u2);
RWByteAddressBuffer O : register(u3);
RWByteAddressBuffer L : register(u4);
RWByteAddressBuffer G : register(u5);

#ifndef CAUSAL
#define CAUSAL 0
#endif
#ifndef USELIMIT
#define USELIMIT 0
#endif
#ifndef GATE
#define GATE 0
#endif

#define D 128
// Scores scaled by 1/sqrt(128), in base 2 for exp2.
#define SCALE_LOG2 (0.08838834764831845f * 1.4426950408889634f)
#define NEG_BIG (-1e30f)

#if HALF
#define BQ 64
#define BK 32
// Phase 1: each thread 2 query rows x 4 keys (two adjacent pairs).
#define SR 2
#define SCG 8        // threads across the keys of a row
// Phase 2: each thread 4 query rows x 8 features.
#define OR 4
#define OC 8
groupshared half2 Qs[D / 2][BQ];          // 16 KiB, feature pairs
groupshared half2 KV[(D / 2) * BK];       //  8 KiB: K as [D/2][BK], then V as [BK/2][D]
groupshared float PM[BQ * SCG];           //  2 KiB: partial maxima
groupshared float PS[BQ * SCG];           //  2 KiB: partial sums
groupshared half2 Ps[(BK / 2) * BQ];      //  4 KiB: probabilities, key pairs
#else
#define BQ 32
#define BK 16
#define SR 1
#define SCG 8
#define OR 2
#define OC 8
groupshared float Qs[D][BQ];              // 16 KiB
groupshared float KV[D * BK];             //  8 KiB: K as [D][BK], then V as [BK][D]
groupshared float PM[BQ * SCG];
groupshared float PS[BQ * SCG];
groupshared float Ps[BK * BQ];
#endif

// Keys per thread in phase 1.
#define SC (BQ * BK / 256 / SR)

uint key_limit()
{
#if USELIMIT
    int limit = asint(L.Load(limitIndex * 4u)) - (int)limitBias;
    return (uint)clamp(limit, 1, (int)keys);
#else
    return keys;
#endif
}

[numthreads(256, 1, 1)]
void main(uint3 groupId : SV_GroupID, uint tid : SV_GroupIndex)
{
    // A dispatch may cover a range of the queries only, to keep it short.
    uint q0 = queryOffset + groupId.x * BQ;
    uint head = groupId.y;
    uint kvHead = head / group;
    uint limit = key_limit();
    uint qColumn = head * D;
    uint kColumn = kvHead * D;

    // Phase-1 layout: rows r1 = rg + (BQ/SR) * i, keys by cg.
    uint rg = tid / SCG;
    uint cg = tid % SCG;
    // Phase-2 layout: rows r2 = rg2 + (BQ/OR) * i, features fc + 16 * j.
    uint rg2 = tid / 16u;
    uint fc = tid % 16u;

    // The query block, once.
#if HALF
    // 64 rows x 16 uint4 (8 halves each) = 1024 loads, 4 per thread.
    [unroll] for (uint p = 0; p < 4; p++)
    {
        uint idx = tid + 256u * p;
        uint row = idx / 16u;
        uint chunk = idx % 16u;
        uint qi = q0 + row;
        uint4 raw = qi < queries ? Q.Load4(((qi * qStride + qColumn) + chunk * 8u) * 2u) : uint4(0, 0, 0, 0);
        Qs[chunk * 4u + 0u][row] = unpack_half2(raw.x);
        Qs[chunk * 4u + 1u][row] = unpack_half2(raw.y);
        Qs[chunk * 4u + 2u][row] = unpack_half2(raw.z);
        Qs[chunk * 4u + 3u][row] = unpack_half2(raw.w);
    }
#else
    // 32 rows x 32 uint4 (4 floats each) = 1024 loads.
    [unroll] for (uint p = 0; p < 4; p++)
    {
        uint idx = tid + 256u * p;
        uint row = idx / 32u;
        uint chunk = idx % 32u;
        uint qi = q0 + row;
        uint4 raw = qi < queries ? Q.Load4(((qi * qStride + qColumn) + chunk * 4u) * 4u) : uint4(0, 0, 0, 0);
        Qs[chunk * 4u + 0u][row] = asfloat(raw.x);
        Qs[chunk * 4u + 1u][row] = asfloat(raw.y);
        Qs[chunk * 4u + 2u][row] = asfloat(raw.z);
        Qs[chunk * 4u + 3u][row] = asfloat(raw.w);
    }
#endif

    float m1[SR];        // running maximum of this thread's phase-1 rows
    float m2[OR];        // ... and of its phase-2 rows
    float l2[OR];        // running sum of its phase-2 rows
    float o[OR][OC];
    [unroll] for (uint a = 0; a < SR; a++)
    {
        m1[a] = NEG_BIG;
    }
    [unroll] for (uint b = 0; b < OR; b++)
    {
        m2[b] = NEG_BIG;
        l2[b] = 0.0f;
        [unroll] for (uint c = 0; c < OC; c++)
        {
            o[b][c] = 0.0f;
        }
    }

    // The keys this block can read at most: with CAUSAL, none past its last query.
    uint end = limit;
#if CAUSAL
    end = min(end, min(q0 + BQ, queries));
#endif

    for (uint k0 = 0; k0 < end; k0 += BK)
    {
        // K tile into LDS as [D/2][BK] (or [D][BK]).
        GroupMemoryBarrierWithGroupSync();
#if HALF
        // 32 keys x 16 uint4 = 512 loads, 2 per thread.
        [unroll] for (uint p = 0; p < 2; p++)
        {
            uint idx = tid + 256u * p;
            uint key = idx % BK;
            uint chunk = idx / BK;
            uint kj = k0 + key;
            uint4 raw = kj < keys ? K.Load4(((kj * kStride + kColumn) + chunk * 8u) * 2u) : uint4(0, 0, 0, 0);
            KV[(chunk * 4u + 0u) * BK + key] = unpack_half2(raw.x);
            KV[(chunk * 4u + 1u) * BK + key] = unpack_half2(raw.y);
            KV[(chunk * 4u + 2u) * BK + key] = unpack_half2(raw.z);
            KV[(chunk * 4u + 3u) * BK + key] = unpack_half2(raw.w);
        }
#else
        // 16 keys x 32 uint4 = 512 loads.
        [unroll] for (uint p = 0; p < 2; p++)
        {
            uint idx = tid + 256u * p;
            uint key = idx % BK;
            uint chunk = idx / BK;
            uint kj = k0 + key;
            uint4 raw = kj < keys ? K.Load4(((kj * kStride + kColumn) + chunk * 4u) * 4u) : uint4(0, 0, 0, 0);
            KV[(chunk * 4u + 0u) * BK + key] = asfloat(raw.x);
            KV[(chunk * 4u + 1u) * BK + key] = asfloat(raw.y);
            KV[(chunk * 4u + 2u) * BK + key] = asfloat(raw.z);
            KV[(chunk * 4u + 3u) * BK + key] = asfloat(raw.w);
        }
#endif
        GroupMemoryBarrierWithGroupSync();

        // V tile into registers while the scores are computed.
#if HALF
        // Key pairs x feature chunks: 16 x 16 = 256, two uint4 each.
        uint vPair = tid / 16u;
        uint vChunk = tid % 16u;
        uint vk0 = k0 + 2u * vPair;
        uint4 v0 = vk0 < keys ? V.Load4(((vk0 * vStride + kColumn) + vChunk * 8u) * 2u) : uint4(0, 0, 0, 0);
        uint4 v1 = vk0 + 1u < keys ? V.Load4((((vk0 + 1u) * vStride + kColumn) + vChunk * 8u) * 2u) : uint4(0, 0, 0, 0);
#else
        // 16 keys x 32 chunks = 512, two per thread.
        uint4 vr[2];
        [unroll] for (uint p = 0; p < 2; p++)
        {
            uint idx = tid + 256u * p;
            uint key = idx / 32u;
            uint chunk = idx % 32u;
            uint kj = k0 + key;
            vr[p] = kj < keys ? V.Load4(((kj * vStride + kColumn) + chunk * 4u) * 4u) : uint4(0, 0, 0, 0);
        }
#endif

        // Phase 1: scores of rows rg + (BQ/SR) i against this thread's keys.
        float s[SR][SC];
        [unroll] for (uint i0 = 0; i0 < SR; i0++)
        {
            [unroll] for (uint j0 = 0; j0 < SC; j0++)
            {
                s[i0][j0] = 0.0f;
            }
        }
#if HALF
        // Keys 2cg, 2cg+1, 2cg+16, 2cg+17: pairs adjacent so P packs.
        [unroll] for (uint dd = 0; dd < D / 2; dd++)
        {
            half2 qv[SR];
            half2 kv[SC];
            [unroll] for (uint i1 = 0; i1 < SR; i1++)
            {
                qv[i1] = Qs[dd][rg + (BQ / SR) * i1];
            }
            [unroll] for (uint j1 = 0; j1 < SC; j1++)
            {
                kv[j1] = KV[dd * BK + 2u * cg + (j1 & 1u) + 16u * (j1 >> 1)];
            }
            [unroll] for (uint i2 = 0; i2 < SR; i2++)
            {
                [unroll] for (uint j2 = 0; j2 < SC; j2++)
                {
                    s[i2][j2] = dot2add(qv[i2], kv[j2], s[i2][j2]);
                }
            }
        }
#define KEY_OF(j) (2u * cg + ((j) & 1u) + 16u * ((j) >> 1))
#else
        // Keys cg, cg + 8.
        [unroll] for (uint dd = 0; dd < D; dd++)
        {
            float qv[SR];
            float kv[SC];
            [unroll] for (uint i1 = 0; i1 < SR; i1++)
            {
                qv[i1] = Qs[dd][rg + (BQ / SR) * i1];
            }
            [unroll] for (uint j1 = 0; j1 < SC; j1++)
            {
                kv[j1] = KV[dd * BK + cg + 8u * j1];
            }
            [unroll] for (uint i2 = 0; i2 < SR; i2++)
            {
                [unroll] for (uint j2 = 0; j2 < SC; j2++)
                {
                    s[i2][j2] = mad(qv[i2], kv[j2], s[i2][j2]);
                }
            }
        }
#define KEY_OF(j) (cg + 8u * (j))
#endif

        // Mask, scale, and this thread's share of each row's maximum.
        [unroll] for (uint i3 = 0; i3 < SR; i3++)
        {
            uint row = rg + (BQ / SR) * i3;
            float peak = NEG_BIG;
            [unroll] for (uint j3 = 0; j3 < SC; j3++)
            {
                uint kj = k0 + KEY_OF(j3);
                bool allowed = kj < limit;
#if CAUSAL
                allowed = allowed && kj <= q0 + row;
#endif
                s[i3][j3] = allowed ? s[i3][j3] * SCALE_LOG2 : NEG_BIG;
                peak = max(peak, s[i3][j3]);
            }
            PM[row * SCG + cg] = peak;
        }
        GroupMemoryBarrierWithGroupSync();

        // V into LDS (K is no longer read); probabilities into Ps.
#if HALF
        {
            half2 a0 = unpack_half2(v0.x), a1 = unpack_half2(v0.y), a2 = unpack_half2(v0.z), a3 = unpack_half2(v0.w);
            half2 b0 = unpack_half2(v1.x), b1 = unpack_half2(v1.y), b2 = unpack_half2(v1.z), b3 = unpack_half2(v1.w);
            uint base = vPair * D + vChunk * 8u;
            KV[base + 0u] = half2(a0.x, b0.x);
            KV[base + 1u] = half2(a0.y, b0.y);
            KV[base + 2u] = half2(a1.x, b1.x);
            KV[base + 3u] = half2(a1.y, b1.y);
            KV[base + 4u] = half2(a2.x, b2.x);
            KV[base + 5u] = half2(a2.y, b2.y);
            KV[base + 6u] = half2(a3.x, b3.x);
            KV[base + 7u] = half2(a3.y, b3.y);
        }
#else
        [unroll] for (uint p2 = 0; p2 < 2; p2++)
        {
            uint idx = tid + 256u * p2;
            uint key = idx / 32u;
            uint chunk = idx % 32u;
            uint base = key * D + chunk * 4u;
            KV[base + 0u] = asfloat(vr[p2].x);
            KV[base + 1u] = asfloat(vr[p2].y);
            KV[base + 2u] = asfloat(vr[p2].z);
            KV[base + 3u] = asfloat(vr[p2].w);
        }
#endif
        [unroll] for (uint i4 = 0; i4 < SR; i4++)
        {
            uint row = rg + (BQ / SR) * i4;
            float peak = m1[i4];
            [unroll] for (uint c = 0; c < SCG; c++)
            {
                peak = max(peak, PM[row * SCG + c]);
            }
            m1[i4] = peak;
            float sum = 0.0f;
            float pr[SC];
            [unroll] for (uint j4 = 0; j4 < SC; j4++)
            {
                pr[j4] = s[i4][j4] <= NEG_BIG ? 0.0f : exp2(s[i4][j4] - peak);
                sum += pr[j4];
            }
            PS[row * SCG + cg] = sum;
#if HALF
            // Pairs (2cg, 2cg+1) and (2cg+16, 2cg+17).
            Ps[(cg) * BQ + row] = to_half2(float2(pr[0], pr[1]));
            Ps[(cg + 8u) * BQ + row] = to_half2(float2(pr[2], pr[3]));
#else
            [unroll] for (uint j5 = 0; j5 < SC; j5++)
            {
                Ps[KEY_OF(j5) * BQ + row] = pr[j5];
            }
#endif
        }
        GroupMemoryBarrierWithGroupSync();

        // Phase 2: rescale and accumulate this thread's rows and features.
        [unroll] for (uint i5 = 0; i5 < OR; i5++)
        {
            uint row = rg2 + (BQ / OR) * i5;
            float peak = m2[i5];
            float sum = 0.0f;
            [unroll] for (uint c = 0; c < SCG; c++)
            {
                peak = max(peak, PM[row * SCG + c]);
                sum += PS[row * SCG + c];
            }
            float factor = exp2(m2[i5] - peak);
            m2[i5] = peak;
            l2[i5] = l2[i5] * factor + sum;
            [unroll] for (uint j6 = 0; j6 < OC; j6++)
            {
                o[i5][j6] *= factor;
            }
        }
#if HALF
        [unroll] for (uint kp = 0; kp < BK / 2; kp++)
        {
            half2 pv[OR];
            half2 vv[OC];
            [unroll] for (uint i6 = 0; i6 < OR; i6++)
            {
                pv[i6] = Ps[kp * BQ + rg2 + (BQ / OR) * i6];
            }
            [unroll] for (uint j7 = 0; j7 < OC; j7++)
            {
                vv[j7] = KV[kp * D + fc + 16u * j7];
            }
            [unroll] for (uint i7 = 0; i7 < OR; i7++)
            {
                [unroll] for (uint j8 = 0; j8 < OC; j8++)
                {
                    o[i7][j8] = dot2add(pv[i7], vv[j8], o[i7][j8]);
                }
            }
        }
#else
        [unroll] for (uint kk = 0; kk < BK; kk++)
        {
            float pv[OR];
            float vv[OC];
            [unroll] for (uint i6 = 0; i6 < OR; i6++)
            {
                pv[i6] = Ps[kk * BQ + rg2 + (BQ / OR) * i6];
            }
            [unroll] for (uint j7 = 0; j7 < OC; j7++)
            {
                vv[j7] = KV[kk * D + fc + 16u * j7];
            }
            [unroll] for (uint i7 = 0; i7 < OR; i7++)
            {
                [unroll] for (uint j8 = 0; j8 < OC; j8++)
                {
                    o[i7][j8] = mad(pv[i7], vv[j8], o[i7][j8]);
                }
            }
        }
#endif
    }

    // Normalize and store.
    [unroll] for (uint i8 = 0; i8 < OR; i8++)
    {
        uint qi = q0 + rg2 + (BQ / OR) * i8;
        if (qi >= queries)
        {
            continue;
        }
        float inverse = 1.0f / l2[i8];
        [unroll] for (uint j9 = 0; j9 < OC; j9++)
        {
            uint feature = qColumn + fc + 16u * j9;
            float value = o[i8][j9] * inverse;
#if HALF
#if GATE
            value = round_half(value) * load_half(G, qi * gStride + gColumn + feature);
#endif
            O.Store<half>((qi * oStride + feature) * 2u, to_half(value));
#else
#if GATE
            value *= load_float(G, qi * gStride + gColumn + feature);
#endif
            O.Store((qi * oStride + feature) * 4u, asuint(value));
#endif
        }
    }
}
