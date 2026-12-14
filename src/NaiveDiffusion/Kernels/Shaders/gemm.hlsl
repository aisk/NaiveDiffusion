// Y = X * W^T, X [M, K] row-major, W [N, K] row-major (a linear layer's
// weight as stored), with the epilogue fused.
//
// Defines:
//   HALF  1: X and Y at half precision, products on dot2add (two fp16
//            multiplies accumulated in fp32); 0: X and Y at single
//            precision, the fp16 weights widened, products on mad.
//   QW    0: W fp16; 1: W int8 with an fp16 scale per 32 columns of a row
//            (S [N, K/32]), dequantized in the tile as fp16(q * scale),
//            as the graphs' Dequantize to fp16 does.
//   EPI   0: Y = act(acc), act applied from column actColumn on;
//         1: Y (fp32) += gate[n] * acc, gate = G[g0 + n] for rows below
//            split and G[g1 + n] from there on, plus G2[g2 + n] if GADD;
//            acc rounded to the compute precision first;
//         2: SwiGLU over W's rows interleaved in blocks of 64 (gate block,
//            up block, ...): Y [M, N/2] = silu(gate) * up. BN 128.
//   QA    1 (with QW and HALF): X int8 [M, K] with an fp32 scale per 32
//         columns of a row (XS [M, K/32], from quantize.hlsl), products on
//         dot4add_i8packed, each run of 32 scaled by both scales; lda = K.
//   BIAS  EPI 0 only: B[biasOffset + n] (fp32) added before the activation.
//   ACT   0 none, 1 silu, 2 gelu (tanh), 3 gelu (erf), 4 sigmoid.
//   BM, BN  the tile, multiples of 16; BN a multiple of 32 for EPI 2.
// K must be a multiple of 32; lda a multiple of 8, ldy of 2.

#include "common.hlsl"

cbuffer Constants : register(b0)
{
    uint M;
    uint N;
    uint K;
    uint lda;
    uint ldy;
    uint split;
    uint g0;
    uint g1;
    uint g2;
    uint actColumn;
    uint biasOffset;
};

RWByteAddressBuffer X : register(u0);
RWByteAddressBuffer W : register(u1);
RWByteAddressBuffer S : register(u2);
RWByteAddressBuffer Y : register(u3);
RWByteAddressBuffer G : register(u4);
RWByteAddressBuffer G2 : register(u5);
RWByteAddressBuffer B : register(u6);
RWByteAddressBuffer XS : register(u7);

#ifndef QA
#define QA 0
#endif

#ifndef GADD
#define GADD 0
#endif
#ifndef ACT
#define ACT 0
#endif
#ifndef BIAS
#define BIAS 0
#endif

#define BK 32
#define TM (BM / 16)
#define TN (BN / 16)
// At half precision a thread's rows (columns) of the tile come in groups of
// up to four consecutive ones, 64 apart: tile reads of four values at once,
// and no two lanes of a row of threads on the same bank. Single precision
// is faster with them 16 apart one by one. Either way a thread's column j
// and j + TN/2 are 64 apart, which SwiGLU pairs.
#if HALF
#define GM (TM < 4 ? TM : 4)
#define GN (TN < 4 ? TN : 4)
#else
#define GM 1
#define GN 1
#endif
#define ROW(i) (((i) / GM) * (16u * GM) + ty * GM + (i) % GM)
#define COL(j) (((j) / GN) * (16u * GN) + tx * GN + (j) % GN)

#if EPI == 2 && BN != 128
#error SwiGLU pairs columns 64 apart within the tile: BN 128
#endif

#if QA
// k-major, a dword holding four consecutive k of one row; one run of 32
// per tile, so one scale per row.
groupshared uint Xs[BK / 4][BM];
groupshared uint Ws[BK / 4][BN];
groupshared float XSs[BM];
groupshared float WSs[BN];
#define XCHUNKS 2
#elif HALF
// k-major, a dword holding two consecutive k of one row.
groupshared half2 Xs[BK / 2][BM];
groupshared half2 Ws[BK / 2][BN];
#define XCHUNKS 4
#else
groupshared float Xs[BK][BM];
groupshared float Ws[BK][BN];
#define XCHUNKS 8
#endif
// uint4 loads per tile row, and per thread (the last pass guarded).
#define XITEMS (BM * XCHUNKS)
#define XLOADS ((XITEMS + 255) / 256)

#if QW
// A tile row of W is 32 bytes: two uint4 per row.
#define WCHUNKS 2
#else
// 32 halves: four uint4 per row.
#define WCHUNKS 4
#endif
#define WITEMS (BN * WCHUNKS)
#define WLOADS ((WITEMS + 255) / 256)

float activate(float v)
{
#if ACT == 1
    return silu(v);
#elif ACT == 2
    return gelu_tanh(v);
#elif ACT == 3
    return gelu_erf(v);
#elif ACT == 4
    return sigmoid(v);
#else
    return v;
#endif
}

[numthreads(256, 1, 1)]
void main(uint3 group : SV_GroupID, uint gi : SV_GroupIndex)
{
#if HALF
    // A wave of 32 is 8 threads across and 4 down: fewer distinct tile
    // values per read than 16 across and 2 down. Eight waves, 2 by 4.
    uint lane = gi % 32u;
    uint wave = gi / 32u;
    uint tx = (wave % 2u) * 8u + lane % 8u;
    uint ty = (wave / 2u) * 4u + lane / 8u;
#else
    uint tx = gi % 16u;
    uint ty = gi / 16u;
#endif
    uint n0 = group.x * BN;
    uint m0 = group.y * BM;

    float acc[TM][TN];
    [unroll] for (uint i0 = 0; i0 < TM; i0++)
    {
        [unroll] for (uint j0 = 0; j0 < TN; j0++)
        {
            acc[i0][j0] = 0.0f;
        }
    }

    uint4 xr[XLOADS];
    uint4 wr[WLOADS];
#if QW
    half ws[WLOADS];
#endif
#if QA
    float xsr[XLOADS];
#endif

    // Fetch the tile at k0 into registers; rows past the edge read as zero.
    #define FETCH(k0)                                                              \
    {                                                                             \
        [unroll] for (uint p = 0; p < XLOADS; p++)                               \
        {                                                                         \
            uint idx = gi + 256u * p;                                             \
            uint row = idx / XCHUNKS;                                             \
            uint chunk = idx % XCHUNKS;                                           \
            uint m = m0 + row;                                                    \
            XFETCH(p, idx, m, chunk, k0)                                         \
        }                                                                         \
        [unroll] for (uint q = 0; q < WLOADS; q++)                               \
        {                                                                         \
            uint idx = gi + 256u * q;                                             \
            uint row = idx / WCHUNKS;                                             \
            uint chunk = idx % WCHUNKS;                                           \
            uint n = idx < WITEMS ? n0 + row : N;                                 \
            WFETCH(q, n, chunk, k0)                                              \
        }                                                                         \
    }

#if QA
    #define XFETCH(p, idx, m, chunk, k0)                                          \
        xr[p] = idx < XITEMS && m < M ? X.Load4(m * lda + (k0) + chunk * 16u) : uint4(0, 0, 0, 0); \
        xsr[p] = idx < XITEMS && m < M ? asfloat(XS.Load((m * (K / 32u) + (k0) / 32u) * 4u)) : 0.0f;
#else
    #define XFETCH(p, idx, m, chunk, k0)                                          \
        xr[p] = idx < XITEMS && m < M ? X.Load4(((m * lda + (k0)) * (HALF ? 2u : 4u)) + chunk * 16u) : uint4(0, 0, 0, 0);
#endif

#if QW
    #define WFETCH(q, n, chunk, k0)                                               \
        wr[q] = n < N ? W.Load4(n * K + (k0) + chunk * 16u) : uint4(0, 0, 0, 0);  \
        ws[q] = n < N ? (half)load_half(S, n * (K / 32u) + (k0) / 32u) : (half)0;
#else
    #define WFETCH(q, n, chunk, k0)                                               \
        wr[q] = n < N ? W.Load4((n * K + (k0)) * 2u + chunk * 16u) : uint4(0, 0, 0, 0);
#endif

    FETCH(0u)

    for (uint k0 = 0; k0 < K; k0 += BK)
    {
        GroupMemoryBarrierWithGroupSync();
        // Registers to the tile.
        [unroll] for (uint p = 0; p < XLOADS; p++)
        {
            uint idx = gi + 256u * p;
            uint row = idx / XCHUNKS;
            uint chunk = idx % XCHUNKS;
            if (idx >= XITEMS)
            {
                continue;
            }
#if QA
            // 16 int8: k = chunk*16 .. +15, four quads.
            Xs[chunk * 4u + 0u][row] = xr[p].x;
            Xs[chunk * 4u + 1u][row] = xr[p].y;
            Xs[chunk * 4u + 2u][row] = xr[p].z;
            Xs[chunk * 4u + 3u][row] = xr[p].w;
            if (chunk == 0u)
            {
                XSs[row] = xsr[p];
            }
#elif HALF
            // 8 halves: k = chunk*8 .. +7, four pairs.
            Xs[chunk * 4u + 0u][row] = unpack_half2(xr[p].x);
            Xs[chunk * 4u + 1u][row] = unpack_half2(xr[p].y);
            Xs[chunk * 4u + 2u][row] = unpack_half2(xr[p].z);
            Xs[chunk * 4u + 3u][row] = unpack_half2(xr[p].w);
#else
            // 4 floats: k = chunk*4 .. +3.
            Xs[chunk * 4u + 0u][row] = asfloat(xr[p].x);
            Xs[chunk * 4u + 1u][row] = asfloat(xr[p].y);
            Xs[chunk * 4u + 2u][row] = asfloat(xr[p].z);
            Xs[chunk * 4u + 3u][row] = asfloat(xr[p].w);
#endif
        }
        [unroll] for (uint q = 0; q < WLOADS; q++)
        {
            uint idx = gi + 256u * q;
            uint row = idx / WCHUNKS;
            uint chunk = idx % WCHUNKS;
            if (idx >= WITEMS)
            {
                continue;
            }
#if QA
            Ws[chunk * 4u + 0u][row] = wr[q].x;
            Ws[chunk * 4u + 1u][row] = wr[q].y;
            Ws[chunk * 4u + 2u][row] = wr[q].z;
            Ws[chunk * 4u + 3u][row] = wr[q].w;
            if (chunk == 0u)
            {
                WSs[row] = (float)ws[q];
            }
#elif QW
            // 16 int8: k = chunk*16 .. +15, eight pairs.
            uint words[4] = { wr[q].x, wr[q].y, wr[q].z, wr[q].w };
            [unroll] for (uint w = 0; w < 4; w++)
            {
                int b0 = ((int)(words[w] << 24)) >> 24;
                int b1 = ((int)(words[w] << 16)) >> 24;
                int b2 = ((int)(words[w] << 8)) >> 24;
                int b3 = ((int)words[w]) >> 24;
                half2 lo = half2((half)b0, (half)b1) * ws[q];
                half2 hi = half2((half)b2, (half)b3) * ws[q];
#if HALF
                Ws[chunk * 8u + w * 2u + 0u][row] = lo;
                Ws[chunk * 8u + w * 2u + 1u][row] = hi;
#else
                Ws[chunk * 16u + w * 4u + 0u][row] = (float)lo.x;
                Ws[chunk * 16u + w * 4u + 1u][row] = (float)lo.y;
                Ws[chunk * 16u + w * 4u + 2u][row] = (float)hi.x;
                Ws[chunk * 16u + w * 4u + 3u][row] = (float)hi.y;
#endif
            }
#else
#if HALF
            Ws[chunk * 4u + 0u][row] = unpack_half2(wr[q].x);
            Ws[chunk * 4u + 1u][row] = unpack_half2(wr[q].y);
            Ws[chunk * 4u + 2u][row] = unpack_half2(wr[q].z);
            Ws[chunk * 4u + 3u][row] = unpack_half2(wr[q].w);
#else
            uint words[4] = { wr[q].x, wr[q].y, wr[q].z, wr[q].w };
            [unroll] for (uint w = 0; w < 4; w++)
            {
                half2 h = unpack_half2(words[w]);
                Ws[chunk * 8u + w * 2u + 0u][row] = (float)h.x;
                Ws[chunk * 8u + w * 2u + 1u][row] = (float)h.y;
            }
#endif
#endif
        }
        GroupMemoryBarrierWithGroupSync();

        if (k0 + BK < K)
        {
            FETCH(k0 + BK)
        }

#if QA
        {
            int iacc[TM][TN];
            [unroll] for (uint i3 = 0; i3 < TM; i3++)
            {
                [unroll] for (uint j3 = 0; j3 < TN; j3++)
                {
                    iacc[i3][j3] = 0;
                }
            }
            [unroll] for (uint kk = 0; kk < BK / 4; kk++)
            {
                uint a[TM];
                uint b[TN];
                [unroll] for (uint i1 = 0; i1 < TM; i1++)
                {
                    a[i1] = Xs[kk][ROW(i1)];
                }
                [unroll] for (uint j1 = 0; j1 < TN; j1++)
                {
                    b[j1] = Ws[kk][COL(j1)];
                }
                [unroll] for (uint i2 = 0; i2 < TM; i2++)
                {
                    [unroll] for (uint j2 = 0; j2 < TN; j2++)
                    {
                        iacc[i2][j2] = dot4add_i8packed(a[i2], b[j2], iacc[i2][j2]);
                    }
                }
            }
            [unroll] for (uint i4 = 0; i4 < TM; i4++)
            {
                float xs = XSs[ROW(i4)];
                [unroll] for (uint j4 = 0; j4 < TN; j4++)
                {
                    acc[i4][j4] = mad((float)iacc[i4][j4], xs * WSs[COL(j4)], acc[i4][j4]);
                }
            }
        }
#elif HALF
        [unroll] for (uint kk = 0; kk < BK / 2; kk++)
        {
            half2 a[TM];
            half2 b[TN];
            [unroll] for (uint i1 = 0; i1 < TM; i1++)
            {
                a[i1] = Xs[kk][ROW(i1)];
            }
            [unroll] for (uint j1 = 0; j1 < TN; j1++)
            {
                b[j1] = Ws[kk][COL(j1)];
            }
            [unroll] for (uint i2 = 0; i2 < TM; i2++)
            {
                [unroll] for (uint j2 = 0; j2 < TN; j2++)
                {
                    acc[i2][j2] = dot2add(a[i2], b[j2], acc[i2][j2]);
                }
            }
        }
#else
        [unroll] for (uint kk = 0; kk < BK; kk++)
        {
            float a[TM];
            float b[TN];
            [unroll] for (uint i1 = 0; i1 < TM; i1++)
            {
                a[i1] = Xs[kk][ROW(i1)];
            }
            [unroll] for (uint j1 = 0; j1 < TN; j1++)
            {
                b[j1] = Ws[kk][COL(j1)];
            }
            [unroll] for (uint i2 = 0; i2 < TM; i2++)
            {
                [unroll] for (uint j2 = 0; j2 < TN; j2++)
                {
                    acc[i2][j2] = mad(a[i2], b[j2], acc[i2][j2]);
                }
            }
        }
#endif
    }

    // The epilogue.
    [unroll] for (uint i = 0; i < TM; i++)
    {
        uint m = m0 + ROW(i);
        if (m >= M)
        {
            continue;
        }
#if EPI == 2
        // Columns 0..63 of the tile are a block of gate rows, 64..127 the
        // matching up rows.
        [unroll] for (uint j = 0; j < TN / 2; j++)
        {
            if (n0 + COL(j) >= N)
            {
                continue;
            }
            uint o = n0 / 2u + COL(j);
#if HALF
            float g = round_half(acc[i][j]);
            float u = round_half(acc[i][j + TN / 2]);
            Y.Store<half>((m * ldy + o) * 2u, to_half(silu(g) * u));
#else
            Y.Store((m * ldy + o) * 4u, asuint(silu(acc[i][j]) * acc[i][j + TN / 2]));
#endif
        }
#else
        [unroll] for (uint j = 0; j < TN; j++)
        {
            uint n = n0 + COL(j);
            if (n >= N)
            {
                continue;
            }
#if EPI == 1
            float y = HALF ? round_half(acc[i][j]) : acc[i][j];
            float gate = load_float(G, (m < split ? g0 : g1) + n);
#if GADD
            gate += load_float(G2, g2 + n);
#endif
            uint address = (m * ldy + n) * 4u;
            Y.Store(address, asuint(asfloat(Y.Load(address)) + gate * y));
#else
            float v = acc[i][j];
#if BIAS
            v += load_float(B, biasOffset + n);
#endif
#if ACT
            if (n >= actColumn)
            {
#if HALF
                v = activate(round_half(v));
#else
                v = activate(v);
#endif
            }
#endif
#if HALF
            Y.Store<half>((m * ldy + n) * 2u, to_half(v));
#else
            Y.Store((m * ldy + n) * 4u, asuint(v));
#endif
#endif
        }
#endif
    }
}
