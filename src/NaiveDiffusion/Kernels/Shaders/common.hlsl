// Shared by every kernel: the binding layout and the conversions.
// Bindings: root constants at b0, buffers as RWByteAddressBuffer at u0..
// Compiled with -enable-16bit-types for shader model 6.4.

// Two halves packed in a dword, low half first: the layout of fp16 data.
half2 unpack_half2(uint packed)
{
    return half2(asfloat16((uint16_t)(packed & 0xFFFFu)), asfloat16((uint16_t)(packed >> 16)));
}

uint pack_half2(half2 value)
{
    return (uint)asuint16(value.x) | ((uint)asuint16(value.y) << 16);
}

// Single to half precision, rounding to nearest even. The plain conversion
// rounds toward zero on some hardware (RDNA2 among it), which pulls every
// narrowed value toward zero; rounded first at single precision to the 10
// mantissa bits half keeps, the conversion has nothing left to round. Three
// integer operations and no branch: a branchy version costs the GEMM and
// attention kernels half their speed in register pressure. Exact for normal
// halves; below 2^-14, where half is subnormal, it can round twice.
half to_half(float value)
{
    uint bits = asuint(value);
    bits = (bits + 0x0FFFu + ((bits >> 13) & 1u)) & 0xFFFFE000u;
    return (half)asfloat(bits);
}

half2 to_half2(float2 value)
{
    return half2(to_half(value.x), to_half(value.y));
}

// A value as it comes back from being stored at half precision.
float round_half(float value)
{
    return (float)to_half(value);
}

float load_float(RWByteAddressBuffer buffer, uint element)
{
    return asfloat(buffer.Load(element * 4u));
}

float load_half(RWByteAddressBuffer buffer, uint element)
{
    uint packed = buffer.Load((element * 2u) & ~3u);
    return (float)asfloat16((uint16_t)((element & 1u) != 0u ? packed >> 16 : packed & 0xFFFFu));
}

float gelu_tanh(float x)
{
    // x * sigmoid(2 * sqrt(2/pi) * (x + 0.044715 x^3)), as the graphs compute it.
    float inner = 1.5957691216057308f * (x + 0.044715f * x * x * x);
    return x / (1.0f + exp(-inner));
}

float erf_approx(float x)
{
    // Abramowitz and Stegun 7.1.26 is too coarse; use the 1.2e-7 form.
    float t = 1.0f / (1.0f + 0.5f * abs(x));
    float y = 1.0f - t * exp(-x * x - 1.26551223f + t * (1.00002368f + t * (0.37409196f +
        t * (0.09678418f + t * (-0.18628806f + t * (0.27886807f + t * (-1.13520398f +
        t * (1.48851587f + t * (-0.82215223f + t * 0.17087277f)))))))));
    return x >= 0.0f ? y : -y;
}

float gelu_erf(float x)
{
    return 0.5f * x * (1.0f + erf_approx(x * 0.70710678118654752f));
}

float silu(float x)
{
    return x / (1.0f + exp(-x));
}

float sigmoid(float x)
{
    return 1.0f / (1.0f + exp(-x));
}
