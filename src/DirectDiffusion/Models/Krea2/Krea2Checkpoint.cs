using DirectDiffusion.Weights;
using static DirectDiffusion.Weights.SafetensorsInspector;

namespace DirectDiffusion.Models.Krea2;

/// <summary>The names in Krea 2's files. The transformer ships under its
/// reference names (<c>first</c>, <c>blocks.*</c>, <c>txtfusion.*</c>), bare
/// as Comfy-Org saves it or under ComfyUI's <c>model.diffusion_model.</c>;
/// the text encoder is Qwen3-VL-4B under transformers' own names
/// (<c>model.language_model.…</c> beside <c>model.visual.…</c>); the VAE is Wan
/// 2.1's. This is where a file is recognized and where the prefix comes off;
/// the graphs read the bare names.</summary>
public static class Krea2Checkpoint
{
    /// <summary>The prefixes a checkpoint's transformer may sit under.</summary>
    public static readonly string[] DitPrefixes = { "", "model.diffusion_model." };

    /// <summary>What the text side reads out of the transformer's file: the
    /// fusion of the encoder's layers and the projection to the model width.
    /// To a LoRA they are part of the transformer.</summary>
    public const string FusionPrefix = "txtfusion.";
    public const string TextInputPrefix = "txtmlp.";

    /// <summary>The tensors that together say "Krea 2": the fusion's
    /// projection across the encoder's layers, which no other transformer
    /// has, the shared time projection and a block's sigmoid gate.</summary>
    private static readonly string[] Markers =
    {
        "txtfusion.projector.weight", "first.weight", "tproj.1.weight",
        "blocks.0.attn.wq.weight", "blocks.0.attn.gate.weight", "last.linear.weight",
    };

    /// <summary>The width of one attention head, which the reference fixes.</summary>
    public const int HeadDim = 128;

    /// <summary>The prefix the transformer sits under in this file, or null
    /// when the file is not a Krea 2 checkpoint.</summary>
    public static string? DitPrefix(SafetensorsFile file)
    {
        foreach (string prefix in DitPrefixes)
        {
            if (Markers.All(marker => Has(file, prefix + marker)))
            {
                return prefix;
            }
        }
        return null;
    }

    public static bool IsKrea2(SafetensorsFile file) => DitPrefix(file) is not null;

    /// <summary>How many of the text encoder's layers the fusion reads and
    /// how wide each is, from the fusion's own weights: twelve of 2560 in
    /// the release.</summary>
    public static (int Layers, int Width) ContextShape(SafetensorsFile file)
    {
        string prefix = DitPrefix(file) ?? throw new InvalidDataException("not a Krea 2 checkpoint");
        if (!file.TryGetInfo(prefix + "txtfusion.projector.weight", out _, out int[] projector)
            || projector.Length != 2
            || !file.TryGetInfo(prefix + "txtfusion.layerwise_blocks.0.prenorm.scale", out _, out int[] norm)
            || norm.Length != 1)
        {
            throw new InvalidDataException("the text fusion has an unexpected shape");
        }
        return (projector[1], norm[0]);
    }

    /// <summary>Whether a file holds the Qwen3-VL-4B the transformer was
    /// trained against: a Qwen3-VL 2560 wide. Qwen-Image's 8B, Anima's
    /// 0.6B and a plain Qwen3-4B without the vision tower are not it.</summary>
    public static bool IsTextEncoder(SafetensorsFile file) =>
        IsQwen3Vl(file) && TextEncoderWidth(file) == Krea2TextEncoder.Width;

    /// <summary>Whether a file is the Wan 2.1 VAE Krea 2 decodes with (the
    /// Qwen-Image VAE Anima also reads): sixteen latent channels.</summary>
    public static bool IsVae(SafetensorsFile file) =>
        IsWanVae(file) && WanVaeLatentChannels(file) == Vae.WanVae.LatentChannels;
}
