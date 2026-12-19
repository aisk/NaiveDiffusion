using DirectDiffusion.Tensors;
using DirectDiffusion.Text;
using DirectDiffusion.Text.Qwen;

namespace DirectDiffusion.Tests;

/// <summary>A Qwen3's stream taken as it enters chosen layers, on a small
/// random model: tap 0 is the embeddings, the last tap is what the forward
/// pass returns before its final norm, and the taps sit side by side per
/// token.</summary>
public class Qwen3TapsTests
{
    private static readonly Qwen3TextModel.Config Small = new(Width: 8, LayerCount: 3, Heads: 2,
        KeyValueHeads: 1, HeadDim: 4, MlpWidth: 16, NormEpsilon: 1e-6f, RopeTheta: 1e4);

    private static TowerWeights RandomModel(int vocabulary)
    {
        var random = new Random(7);
        HostTensor Random(params int[] shape)
        {
            var values = new float[shape.Aggregate(1, (a, b) => a * b)];
            for (int i = 0; i < values.Length; i++)
            {
                values[i] = (float)(random.NextDouble() - 0.5);
            }
            return HostTensor.FromFloats(values, shape);
        }
        HostTensor Ones(int width) => HostTensor.FromFloats(Enumerable.Repeat(1f, width).ToArray(), width);

        int q = Small.Heads * Small.HeadDim, kv = Small.KeyValueHeads * Small.HeadDim;
        var tensors = new Dictionary<string, HostTensor>
        {
            ["model.embed_tokens.weight"] = Random(vocabulary, Small.Width),
            ["model.norm.weight"] = Ones(Small.Width),
        };
        for (int layer = 0; layer < Small.LayerCount; layer++)
        {
            string p = $"model.layers.{layer}";
            tensors[$"{p}.input_layernorm.weight"] = Ones(Small.Width);
            tensors[$"{p}.post_attention_layernorm.weight"] = Ones(Small.Width);
            tensors[$"{p}.self_attn.q_norm.weight"] = Ones(Small.HeadDim);
            tensors[$"{p}.self_attn.k_norm.weight"] = Ones(Small.HeadDim);
            tensors[$"{p}.self_attn.q_proj.weight"] = Random(q, Small.Width);
            tensors[$"{p}.self_attn.k_proj.weight"] = Random(kv, Small.Width);
            tensors[$"{p}.self_attn.v_proj.weight"] = Random(kv, Small.Width);
            tensors[$"{p}.self_attn.o_proj.weight"] = Random(Small.Width, q);
            tensors[$"{p}.mlp.gate_proj.weight"] = Random(Small.MlpWidth, Small.Width);
            tensors[$"{p}.mlp.up_proj.weight"] = Random(Small.MlpWidth, Small.Width);
            tensors[$"{p}.mlp.down_proj.weight"] = Random(Small.Width, Small.MlpWidth);
        }
        return new TowerWeights(tensors);
    }

    [Test]
    public void TheTapsAreTheEmbeddingsTheMiddleAndTheUnnormedEnd()
    {
        TowerWeights model = RandomModel(10);
        int[] ids = { 3, 1, 4, 1, 5 };
        int width = Small.Width;

        float[] taps = Qwen3TextModel.Taps(model, ids, Small, new[] { 0, 3 });
        float[] last = Qwen3TextModel.Forward(model, ids, Small, finalNorm: false);
        HostTensor table = model.Matrix("model.embed_tokens.weight");
        var embedding = new float[width];
        for (int m = 0; m < ids.Length; m++)
        {
            CpuMath.CopyRow(table, ids[m], width, embedding, 0);
            Assert.That(taps.AsSpan((m * 2) * width, width).ToArray(), Is.EqualTo(embedding), $"row {m}, tap 0");
            Assert.That(taps.AsSpan((m * 2 + 1) * width, width).ToArray(),
                Is.EqualTo(last.AsSpan(m * width, width).ToArray()), $"row {m}, tap 3");
        }

        // A middle tap runs no further than it has to and agrees with the
        // same tap taken beside a deeper one.
        float[] middle = Qwen3TextModel.Taps(model, ids, Small, new[] { 2 });
        float[] both = Qwen3TextModel.Taps(model, ids, Small, new[] { 2, 3 });
        for (int m = 0; m < ids.Length; m++)
        {
            Assert.That(both.AsSpan(m * 2 * width, width).ToArray(),
                Is.EqualTo(middle.AsSpan(m * width, width).ToArray()));
        }
        Assert.That(() => Qwen3TextModel.Taps(model, ids, Small, new[] { 4 }),
            Throws.InstanceOf<ArgumentOutOfRangeException>());
    }
}
