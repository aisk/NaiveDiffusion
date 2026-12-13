// Y [rows, columns] at half precision from X [rows, columns] at single,
// rows at their own strides. One thread per element pair; columns even.

#include "common.hlsl"

cbuffer Constants : register(b0)
{
    uint rows;
    uint columns;
    uint ldx;
    uint ldy;
    uint groupsX;
};

RWByteAddressBuffer X : register(u0);
RWByteAddressBuffer Y : register(u1);

[numthreads(256, 1, 1)]
void main(uint3 groupId : SV_GroupID, uint tid : SV_GroupIndex)
{
    uint pair = (groupId.y * groupsX + groupId.x) * 256u + tid;
    uint pairsPerRow = columns / 2u;
    uint row = pair / pairsPerRow;
    if (row >= rows)
    {
        return;
    }
    uint column = (pair % pairsPerRow) * 2u;
    float2 value = asfloat(X.Load2((row * ldx + column) * 4u));
    Y.Store((row * ldy + column) * 2u, pack_half2(to_half2(value)));
}
