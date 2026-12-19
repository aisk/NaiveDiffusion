using DirectDiffusion.Tensors;
using DirectDiffusion.Vae;
using DirectDiffusion.Weights;

namespace DirectDiffusion.Models.Krea2;

/// <summary>Where Krea 2's tensors come from: three files — the transformer
/// with its text fusion, the Qwen3-VL-4B text encoder, and the VAE — mapped
/// and owned by <see cref="SplitWeights"/>, read a model at a time.</summary>
public sealed class Krea2Weights : SplitWeights
{
    public Krea2Weights(string checkpointPath, string? textEncoderPath = null, string? vaePath = null)
        : base(checkpointPath, textEncoderPath, vaePath)
    {
    }

    protected override string? CheckpointPrefix(SafetensorsFile file) => Krea2Checkpoint.DitPrefix(file);

    protected override string CheckpointKind => "a Krea 2 checkpoint";

    private static bool IsTextSide(string name) =>
        name.StartsWith(Krea2Checkpoint.FusionPrefix, StringComparison.Ordinal)
        || name.StartsWith(Krea2Checkpoint.TextInputPrefix, StringComparison.Ordinal);

    /// <summary>The transformer's tensors under their bare names — the text
    /// fusion and projection left out, which the text side runs — at half
    /// precision, converted lazily as the graphs read them, with the
    /// <paramref name="loras"/>' deltas folded in the same way. The files are
    /// matched against the whole transformer, text side included, so one
    /// that fits nothing is refused here, before the build starts.</summary>
    public LazyWeights LoadDit(IReadOnlyList<LoraSpec>? loras = null)
    {
        Dictionary<string, HostTensor> raw = Checkpoint.ReadPrefix(Prefix);
        LoraPatchSet? patches = loras is { Count: > 0 }
            ? LoraPatchSet.Prepare(raw, Krea2Loras.Layout, Krea2Loras.Dit, loras, Krea2Loras.DitAliases)
            : null;
        foreach (string name in raw.Keys.Where(IsTextSide).ToArray())
        {
            raw.Remove(name);
        }
        return new LazyWeights(raw, patches, HostDataType.Float16);
    }

    /// <summary>The text fusion's and projection's tensors under their bare
    /// names, at the width the file stored them — or, for a weight a LoRA
    /// changes, at half precision with the delta folded in.</summary>
    public Dictionary<string, HostTensor> LoadFusion(IReadOnlyList<LoraSpec>? loras = null)
    {
        Dictionary<string, HostTensor> all = Checkpoint.ReadPrefix(Prefix);
        Dictionary<string, HostTensor> fusion = all.Where(pair => IsTextSide(pair.Key))
            .ToDictionary(pair => pair.Key, pair => pair.Value);
        if (loras is not { Count: > 0 })
        {
            return fusion;
        }
        using LoraPatchSet patches = LoraPatchSet.Prepare(all, Krea2Loras.Layout, Krea2Loras.Dit, loras,
            Krea2Loras.DitAliases);
        foreach (string name in fusion.Keys.ToArray())
        {
            fusion[name] = patches.Apply(name, fusion[name]);
        }
        return fusion;
    }

    /// <summary>The language model's tensors, as stored — but for the
    /// weights the <paramref name="loras"/> change, which come at half
    /// precision with the delta folded in; the vision tower is left in the
    /// file. The last layer and the final norm come too, and are never read:
    /// the taps stop before them.</summary>
    public Dictionary<string, HostTensor> LoadTextEncoder(IReadOnlyList<LoraSpec>? loras = null)
    {
        if (!Krea2Checkpoint.IsTextEncoder(TextEncoderFile))
        {
            throw new InvalidDataException($"{TextEncoderPath}: not the Qwen3-VL-4B text encoder");
        }
        Dictionary<string, HostTensor> tensors = SafetensorsInspector.ReadQwen3LanguageModel(TextEncoderFile);
        if (loras is { Count: > 0 })
        {
            LoraMerge.Apply(tensors, Krea2Loras.Layout, Krea2Loras.TextEncoder, loras,
                Krea2Loras.TextEncoderAliases);
        }
        return tensors;
    }

    /// <summary>The VAE's tensors as the single-frame 2-D graph wants them,
    /// at float32 — see <see cref="WanVae.SingleFrame"/>.</summary>
    public Dictionary<string, HostTensor> LoadVae()
    {
        if (!Krea2Checkpoint.IsVae(VaeFile))
        {
            throw new InvalidDataException($"{VaePath}: not the Wan 2.1 VAE");
        }
        return WanVae.SingleFrame(VaeFile.ReadPrefix(""));
    }
}
