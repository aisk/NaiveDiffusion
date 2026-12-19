using DirectDiffusion.Dml;
using DirectDiffusion.Tensors;

namespace DirectDiffusion.Graph;

/// <summary>The pieces a diffusion transformer's blocks are made of that
/// no family owns: the sinusoid of the noise level, the per-head norm on
/// queries and keys, rotary positions in the rotate-half layout, and the
/// adaLN modulation of a LayerNorm. Each takes the head layout as numbers
/// so that a family reads them off its weights rather than fixing them;
/// each computes at the precision it is told, since the blocks run wide
/// (see <see cref="Models.Anima.AnimaDit"/>) while the weights stay
/// narrow.</summary>
public static class Transformer
{
    /// <summary>What a single-stream sequence must be a multiple of when
    /// the blocks compute at half precision. A half-precision GEMM whose
    /// weight is a constant of the graph keeps a second, row-aligned copy
    /// of it in the persistent resource when the rows are not a multiple of
    /// 64 — 4121 rows at 1024² double every block's weights and exhaust
    /// video memory — while at single precision the weight passes through a
    /// Cast first and the GEMM never sees a constant.</summary>
    public const int HalfComputeAlignment = 64;

    /// <summary>The text rows a single-stream sequence is compiled for: the
    /// longest branch's, padded so that the image's tokens and the text
    /// together come to a multiple of <paramref name="alignment"/>.</summary>
    public static int PaddedRows(int imageTokens, int longest, int alignment) =>
        (imageTokens + longest + alignment - 1) / alignment * alignment - imageTokens;

    /// <summary>A query or key projection, or its per-head norm, with each
    /// head's features reordered from adjacent pairs (2i, 2i+1) to halves
    /// (i, d/2+i): the references rotate pairs, <see cref="Rotate"/> rotates
    /// halves, and a norm and a dot product do not care which order the
    /// features come in as long as the query and the key agree.</summary>
    public static HostTensor PairsToHalves(HostTensor tensor, int headDim)
    {
        int[] shape = tensor.Shape;
        int half = headDim / 2;
        int rows = shape[0];
        int columns = shape.Length == 2 ? shape[1] : 1;
        float[] wide = tensor.ToFloats();
        var permuted = new float[wide.Length];
        for (int row = 0; row < rows; row++)
        {
            int head = row / headDim, feature = row % headDim;
            int source = head * headDim + (feature < half ? 2 * feature : 2 * (feature - half) + 1);
            Array.Copy(wide, source * columns, permuted, row * columns, columns);
        }
        return HostTensor.FromFloats(permuted, shape).ConvertTo(tensor.DataType);
    }

    /// <summary>A norm's weight stored zero-centred — the weight less one,
    /// as Qwen-Image's text norm and Krea 2's norms keep it — as the weight
    /// it means, at single precision.</summary>
    public static HostTensor ZeroCentred(HostTensor stored)
    {
        float[] weight = stored.ToFloats();
        for (int i = 0; i < weight.Length; i++)
        {
            weight[i] += 1f;
        }
        return HostTensor.FromFloats(weight, weight.Length);
    }

    /// <summary>The sinusoidal embedding of a time: half cosines then half
    /// sines of t × 10000^(−i/half), i from 0, computed in float as the
    /// references do. <paramref name="time"/> is the model's own time —
    /// the level itself for Cosmos, a thousand times it for Flux.</summary>
    public static float[] Sinusoid(float time, int width)
    {
        int half = width / 2;
        var embedding = new float[width];
        for (int i = 0; i < half; i++)
        {
            float frequency = MathF.Exp(-MathF.Log(10000f) * i / half);
            float angle = time * frequency;
            embedding[i] = MathF.Cos(angle);
            embedding[half + i] = MathF.Sin(angle);
        }
        return embedding;
    }

    /// <summary>Each head's query or key normalized on its own: the packed
    /// [1, 1, tokens, width] viewed as [1, tokens, heads, dim], which the
    /// result stays.</summary>
    public static DmlExpression HeadNorm(ModelBuilder model, DmlExpression x, HostTensor weight,
        int heads, int headDim, float epsilon)
    {
        uint tokens = x.Shape[2];
        DmlExpression view = DmlOps.Reinterpret(x, new[] { 1u, tokens, (uint)heads, (uint)headDim });
        return Layers.RmsNorm(model, view, weight, epsilon);
    }

    /// <summary>Rotary positions over [1, tokens, heads, dim] in the
    /// rotate-half layout: the first half of each head's features turned
    /// against the second by the [1, tokens, 1, dim/2] tables, at single
    /// precision as the references apply them, then back at
    /// <paramref name="compute"/>.</summary>
    public static DmlExpression Rotate(DmlExpression heads, DmlExpression cos, DmlExpression sin,
        int headCount, int headDim, HostDataType compute)
    {
        uint[] shape = heads.Shape;
        int half = headDim / 2;
        DmlExpression wide = Layers.Cast(heads, HostDataType.Float32);
        DmlExpression Half(int offset) => DmlOps.Slice(wide, new[] { 0, 0, 0, offset },
            new[] { 1, (int)shape[1], headCount, half }, new[] { 1, 1, 1, 1 });
        uint[] halfShape = { 1, shape[1], (uint)headCount, (uint)half };
        DmlExpression c = Layers.Broadcast(cos, halfShape);
        DmlExpression s = Layers.Broadcast(sin, halfShape);
        DmlExpression low = Half(0), high = Half(half);
        DmlExpression rotated = DmlOps.Join(new[] { low * c - high * s, high * c + low * s }, axis: 3);
        return Layers.Cast(rotated, compute);
    }

    /// <summary>[1, tokens, heads, dim] back to the packed [1, 1, tokens, width].</summary>
    public static DmlExpression Flat(DmlExpression heads, int width) =>
        DmlOps.Reinterpret(heads, new[] { 1u, 1u, heads.Shape[1], (uint)width });

    /// <summary>LayerNorm without an affine, then (1 + scale), at the
    /// precision the block computes at.</summary>
    public static DmlExpression Modulate(DmlExpression x, DmlExpression scale, float epsilon,
        HostDataType compute) =>
        Layers.Cast(Layers.LayerNorm(x, epsilon) * (scale + 1.0f), compute);

    /// <summary>LayerNorm without an affine, then (1 + scale) and shift, at
    /// the precision the block computes at.</summary>
    public static DmlExpression Modulate(DmlExpression x, DmlExpression shift, DmlExpression scale,
        float epsilon, HostDataType compute) =>
        Layers.Cast(Layers.LayerNorm(x, epsilon) * (scale + 1.0f) + shift, compute);
}
