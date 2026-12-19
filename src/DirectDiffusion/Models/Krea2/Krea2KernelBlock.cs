using DirectDiffusion.Dml;
using DirectDiffusion.Graph;
using DirectDiffusion.Kernels;
using DirectDiffusion.Tensors;

namespace DirectDiffusion.Models.Krea2;

/// <summary>One of Krea 2's blocks on the hand-written kernels: the same
/// arithmetic as the graph blocks of <see cref="Krea2Dit"/>. The query,
/// key, value and gate projections are one product over a stacked matrix,
/// whose epilogue applies the sigmoid to the gate's columns; the query and
/// key heads are normed and rotated in one pass; the attention reads each
/// key head for the query heads that share it without repeating it, and
/// multiplies the gate in as it writes; the gate and up projections of the
/// feed-forward are one product whose epilogue applies SwiGLU. Every
/// modulation vector is the shared projection plus the block's own offset,
/// added as the kernels read them.</summary>
internal sealed class Krea2KernelBlock : KernelLink
{
    private const int HeadDim = 128;

    private readonly int _rows;
    private readonly int _width;
    private readonly int _heads;
    private readonly int _keyHeads;
    private readonly int _mlpWidth;
    private readonly bool _half;
    private readonly float _epsilon;
    private readonly string[] _reads;

    public Krea2KernelBlock(GraphChain chain, bool half,
        int rows, int heads, int keyHeads, float epsilon, string x, string modulation, string keyLength,
        string cos, string sin, IReadOnlyDictionary<string, HostTensor> parameters, string prefix)
    {
        _rows = rows;
        _heads = heads;
        _keyHeads = keyHeads;
        _half = half;
        _epsilon = epsilon;
        _reads = new[] { x, modulation, keyLength, cos, sin };

        HostTensor P(string name) => parameters[$"{prefix}.{name}"];
        HostTensor Permuted(string name) => Transformer.PairsToHalves(P(name), HeadDim);
        _width = P("attn.wo.weight").Shape[0];
        _mlpWidth = P("mlp.gate.weight").Shape[0];

        // The head norms at the precision the projections come out at, as
        // the graphs hold them.
        float[] Norm(string name) => KernelWeightsBuilder.AtPrecision(
            Transformer.PairsToHalves(Transformer.ZeroCentred(P(name)), HeadDim).ToFloats(), half);

        KernelWeightsBuilder builder = chain.KernelWeights(half);
        builder.Linear("qkvg", KernelWeightsBuilder.Stack(Permuted("attn.wq.weight"), Permuted("attn.wk.weight"),
            P("attn.wv.weight"), P("attn.gate.weight")));
        builder.Linear("out", P("attn.wo.weight"));
        builder.Linear("gate_up", KernelWeightsBuilder.InterleaveSwiGlu(P("mlp.gate.weight"), P("mlp.up.weight")));
        builder.Linear("down", P("mlp.down.weight"));
        builder.Vector("head_norms", Norm("attn.qknorm.qnorm.scale").Concat(Norm("attn.qknorm.knorm.scale")).ToArray());
        builder.Vector("prenorm", Transformer.ZeroCentred(P("prenorm.scale")).ToFloats());
        builder.Vector("postnorm", Transformer.ZeroCentred(P("postnorm.scale")).ToFloats());
        builder.Vector("offsets", P("mod.lin").ToFloats());
        Weights = chain.Upload(builder);
    }

    public override IReadOnlyList<string> Reads => _reads;

    public override void Run(KernelOps ops, Func<string, DeviceTensor> value)
    {
        int n = _rows, w = _width, kv = _keyHeads * HeadDim;
        int stride = 2 * w + 2 * kv;
        long e = _half ? 2 : 4;
        HostDataType type = _half ? HostDataType.Float16 : HostDataType.Float32;
        GpuView x = GpuView.Of(value(_reads[0]));
        GpuView shared = GpuView.Of(value(_reads[1]));
        GpuView keyLength = GpuView.Of(value(_reads[2]));
        GpuView cos = GpuView.Of(value(_reads[3]));
        GpuView sin = GpuView.Of(value(_reads[4]));

        using DeviceTensor normedTensor = ops.Allocate(type, n, w);
        using DeviceTensor projectedTensor = ops.Allocate(type, n, stride);
        using DeviceTensor attendedTensor = ops.Allocate(type, n, w);
        using DeviceTensor hiddenTensor = ops.Allocate(type, n, _mlpWidth);
        GpuView normed = GpuView.Of(normedTensor), projected = GpuView.Of(projectedTensor);
        GpuView attended = GpuView.Of(attendedTensor), hidden = GpuView.Of(hiddenTensor);
        KernelWeights.Bound weights = Weights.Bind();
        GpuView offsets = weights.Vector("offsets");

        RowVectors Vector(int index) => RowVectors.Uniform(shared, index * w, offsets, index * w);

        ops.Modulate(x, n, w, w, normed, w, _half, _epsilon, Vector(0), Vector(1), weights.Vector("prenorm"));
        ops.Linear(normed, n, w, weights.Linear("qkvg"), projected, stride, _half, Activation.Sigmoid,
            actColumn: w + 2 * kv);
        ops.HeadNorm(projected, _half, stride, projected, _half, stride, n, _heads + _keyHeads, _heads,
            weights.Vector("head_norms"), _epsilon, (cos, sin, 0));
        ops.Attention(projected, stride, projected.From(w * e), stride, projected.From((w + kv) * e), stride,
            attended, w, n, n, _heads, _keyHeads, _half, limit: new KernelOps.KeyLimit(keyLength, 0, 0),
            gate: (projected, stride, w + 2 * kv));
        ops.Residual(attended, n, w, weights.Linear("out"), x, w, _half, RowVectors.Uniform(shared, 2 * w, offsets, 2 * w));

        ops.Modulate(x, n, w, w, normed, w, _half, _epsilon, Vector(3), Vector(4), weights.Vector("postnorm"));
        ops.SwiGlu(normed, n, w, weights.Linear("gate_up"), hidden, _mlpWidth, _half);
        ops.Residual(hidden, n, _mlpWidth, weights.Linear("down"), x, w, _half,
            RowVectors.Uniform(shared, 5 * w, offsets, 5 * w));
    }
}
