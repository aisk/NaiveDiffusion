using DirectDiffusion.Dml;
using DirectDiffusion.Graph;
using DirectDiffusion.Kernels;
using DirectDiffusion.Tensors;

namespace DirectDiffusion.Models.Anima;

/// <summary>One of Anima's blocks on the hand-written kernels: the same
/// arithmetic as the graph blocks of <see cref="AnimaDit"/>. The three
/// low-rank modulations are two small products each, the embedder's shared
/// term added as the second one's bias; the self-attention's query, key and
/// value are one product over a stacked matrix, normed and rotated in one
/// pass; the cross-attention's keys and values come from the context at
/// single precision, as the graphs compute them, and are narrowed after;
/// each branch's output is added into the residual stream by its last
/// product's epilogue.</summary>
internal sealed class AnimaKernelBlock : KernelLink
{
    /// <summary>The time embedding through SiLU, which every block's
    /// modulations start from: the first link computes it once.</summary>
    public const string SiluTime = "temb_silu";

    private readonly int _tokens;
    private readonly int _contextRows;
    private readonly int _contextWidth;
    private readonly int _width;
    private readonly int _heads;
    private readonly int _mlpWidth;
    private readonly int _rank;
    private readonly bool _half;
    private readonly float _epsilon;
    private readonly string[] _reads;

    private static readonly string[] Modulations = { "self", "cross", "mlp" };

    public AnimaKernelBlock(GraphChain chain, bool half,
        int tokens, int contextRows, int heads, float epsilon, string x, string lora, string context,
        string cos, string sin, IReadOnlyDictionary<string, HostTensor> parameters, string prefix)
    {
        _tokens = tokens;
        _contextRows = contextRows;
        _heads = heads;
        _half = half;
        _epsilon = epsilon;
        _reads = new[] { x, SiluTime, lora, context, cos, sin };

        HostTensor P(string name) => parameters[$"{prefix}.{name}"];
        _width = P("self_attn.q_proj.weight").Shape[0];
        _contextWidth = P("cross_attn.k_proj.weight").Shape[1];
        _mlpWidth = P("mlp.layer1.weight").Shape[0];
        _rank = P("adaln_modulation_self_attn.1.weight").Shape[0];

        KernelWeightsBuilder builder = chain.KernelWeights(half);
        foreach (string name in Modulations)
        {
            string attention = name == "mlp" ? "mlp" : name + "_attn";
            builder.Linear($"adaln.{name}.1", P($"adaln_modulation_{attention}.1.weight"));
            builder.Linear($"adaln.{name}.2", P($"adaln_modulation_{attention}.2.weight"));
        }
        builder.Linear("self.qkv", KernelWeightsBuilder.Stack(
            P("self_attn.q_proj.weight"), P("self_attn.k_proj.weight"), P("self_attn.v_proj.weight")));
        builder.Linear("self.out", P("self_attn.output_proj.weight"));
        // The norms at the precision of what they norm, as the graphs hold
        // them: the cross-attention's keys come from the context wide.
        builder.Vector("self.norms", KernelWeightsBuilder.AtPrecision(P("self_attn.q_norm.weight").ToFloats()
            .Concat(P("self_attn.k_norm.weight").ToFloats()), half));
        builder.Linear("cross.q", P("cross_attn.q_proj.weight"));
        builder.Linear("cross.k", P("cross_attn.k_proj.weight"));
        builder.Linear("cross.v", P("cross_attn.v_proj.weight"));
        builder.Linear("cross.out", P("cross_attn.output_proj.weight"));
        builder.Vector("cross.q_norm", KernelWeightsBuilder.AtPrecision(P("cross_attn.q_norm.weight").ToFloats(), half));
        builder.Vector("cross.k_norm", P("cross_attn.k_norm.weight").ToFloats());
        builder.Linear("mlp.1", P("mlp.layer1.weight"));
        builder.Linear("mlp.2", P("mlp.layer2.weight"));
        Weights = chain.Upload(builder);
    }

    public override IReadOnlyList<string> Reads => _reads;

    public override void Run(KernelOps ops, Func<string, DeviceTensor> value)
    {
        int t = _tokens, r = _contextRows, w = _width, h = _heads;
        long e = _half ? 2 : 4;
        HostDataType type = _half ? HostDataType.Float16 : HostDataType.Float32;
        GpuView x = GpuView.Of(value(_reads[0]));
        GpuView siluTime = GpuView.Of(value(_reads[1]));
        GpuView lora = GpuView.Of(value(_reads[2]));
        GpuView context = GpuView.Of(value(_reads[3]));
        GpuView cos = GpuView.Of(value(_reads[4]));
        GpuView sin = GpuView.Of(value(_reads[5]));

        using DeviceTensor hiddenRankTensor = ops.Allocate(HostDataType.Float32, 3, _rank);
        using DeviceTensor modulationTensor = ops.Allocate(HostDataType.Float32, 3, 3 * w);
        using DeviceTensor normedTensor = ops.Allocate(type, t, w);
        using DeviceTensor qkvTensor = ops.Allocate(type, t, 3 * w);
        using DeviceTensor attendedTensor = ops.Allocate(type, t, w);
        using DeviceTensor crossWideTensor = ops.Allocate(HostDataType.Float32, 2 * r, w);
        using DeviceTensor crossTensor = ops.Allocate(type, 2 * r, w);
        using DeviceTensor hiddenTensor = ops.Allocate(type, t, _mlpWidth);
        GpuView hiddenRank = GpuView.Of(hiddenRankTensor), modulation = GpuView.Of(modulationTensor);
        GpuView normed = GpuView.Of(normedTensor), qkv = GpuView.Of(qkvTensor);
        GpuView attended = GpuView.Of(attendedTensor), hidden = GpuView.Of(hiddenTensor);
        GpuView crossWide = GpuView.Of(crossWideTensor), cross = GpuView.Of(crossTensor);
        KernelWeights.Bound weights = Weights.Bind();

        // The modulations, [3, 3w] at single precision: per branch shift,
        // scale, gate, each plus the embedder's shared term.
        for (int i = 0; i < 3; i++)
        {
            GpuView rank = hiddenRank.Slice((ulong)(i * _rank * 4), (ulong)(_rank * 4));
            ops.Linear(siluTime, 1, w, weights.Linear($"adaln.{Modulations[i]}.1"), rank, _rank, half: false);
            ops.Linear(rank, 1, _rank, weights.Linear($"adaln.{Modulations[i]}.2"),
                modulation.Slice((ulong)(i * 3 * w * 4), (ulong)(3 * w * 4)), 3 * w, half: false,
                bias: (lora, 0));
        }
        RowVectors Vector(int branch, int chunk) =>
            RowVectors.Uniform(modulation, branch * 3 * w + chunk * w);

        // Self-attention.
        ops.Modulate(x, t, w, w, normed, w, _half, _epsilon, Vector(0, 1), Vector(0, 0));
        ops.Linear(normed, t, w, weights.Linear("self.qkv"), qkv, 3 * w, _half);
        ops.HeadNorm(qkv, _half, 3 * w, qkv, _half, 3 * w, t, 2 * h, h, weights.Vector("self.norms"), _epsilon,
            (cos, sin, 0));
        ops.Attention(qkv, 3 * w, qkv.From(w * e), 3 * w,
            qkv.From(2 * w * e), 3 * w, attended, w, t, t, h, h, _half);
        ops.Residual(attended, t, w, weights.Linear("self.out"), x, w, _half, RowVectors.Uniform(modulation, 2 * w));

        // Cross-attention: the keys and values from the context at single
        // precision, the keys normed there, both narrowed after.
        ops.Modulate(x, t, w, w, normed, w, _half, _epsilon, Vector(1, 1), Vector(1, 0));
        ops.Linear(normed, t, w, weights.Linear("cross.q"), qkv, w, _half);
        ops.HeadNorm(qkv, _half, w, qkv, _half, w, t, h, h, weights.Vector("cross.q_norm"), _epsilon);
        GpuView keysWide = crossWide.Slice(0, (ulong)(r * w * 4));
        GpuView valuesWide = crossWide.Slice((ulong)(r * w * 4), (ulong)(r * w * 4));
        ops.Linear(context, r, _contextWidth, weights.Linear("cross.k"), keysWide, w, half: false);
        ops.Linear(context, r, _contextWidth, weights.Linear("cross.v"), valuesWide, w, half: false);
        GpuView keys = _half ? cross.Slice(0, (ulong)(r * w * e)) : keysWide;
        GpuView values = _half ? cross.Slice((ulong)(r * w * e), (ulong)(r * w * e)) : valuesWide;
        ops.HeadNorm(keysWide, false, w, keys, _half, w, r, h, h, weights.Vector("cross.k_norm"), _epsilon);
        if (_half)
        {
            ops.ToHalf(valuesWide, w, values, w, r, w);
        }
        ops.Attention(qkv, w, keys, w, values, w, attended, w, t, r, h, h, _half);
        ops.Residual(attended, t, w, weights.Linear("cross.out"), x, w, _half, RowVectors.Uniform(modulation, 5 * w));

        // Feed-forward.
        ops.Modulate(x, t, w, w, normed, w, _half, _epsilon, Vector(2, 1), Vector(2, 0));
        ops.Linear(normed, t, w, weights.Linear("mlp.1"), hidden, _mlpWidth, _half, Activation.GeluErf);
        ops.Residual(hidden, t, _mlpWidth, weights.Linear("mlp.2"), x, w, _half, RowVectors.Uniform(modulation, 8 * w));
    }
}
