using System.Text.RegularExpressions;
using DirectDiffusion.Weights;

namespace DirectDiffusion.Models.Krea2;

/// <summary>How Krea 2's LoRAs name the two models they change, as ComfyUI's
/// <c>lora.py</c> maps them: the transformer — its text fusion included —
/// under its own names (kohya's <c>lora_unet_…</c> or the generic
/// <c>diffusion_model.…</c>) or under diffusers' (<c>transformer_blocks.N.attn.to_q</c>
/// and the rest, bare, under <c>transformer.</c> or under
/// <c>diffusion_model.</c>), and the Qwen3-VL text encoder as kohya's single
/// <c>lora_te_…</c> or the generic <c>text_encoders.…</c>. SDXL's two CLIP
/// towers are refused on their names.</summary>
public static partial class Krea2Loras
{
    public const string Dit = "dit";
    public const string TextEncoder = "te";

    public static readonly LoraLayout Layout = new("Krea 2",
        new[]
        {
            new LoraTower(Dit, "transformer", "unet", "diffusion_model", "transformer", ""),
            new LoraTower(TextEncoder, "Qwen3-VL text encoder", "te", "text_encoders"),
        },
        new Dictionary<string, string>
        {
            ["te1"] = "was trained for SDXL, whose text encoders are two CLIP towers " +
                      "where Krea 2 has Qwen3-VL",
            ["te2"] = "was trained for SDXL, whose text encoders are two CLIP towers " +
                      "where Krea 2 has Qwen3-VL",
        });

    /// <summary>A block layer's own name and its diffusers name.</summary>
    private static readonly (string Own, string Diffusers)[] BlockLayers =
    {
        ("attn.wq", "attn.to_q"), ("attn.wk", "attn.to_k"), ("attn.wv", "attn.to_v"),
        ("attn.gate", "attn.to_gate"), ("attn.wo", "attn.to_out.0"),
        ("mlp.gate", "ff.gate"), ("mlp.up", "ff.up"), ("mlp.down", "ff.down"),
    };

    /// <summary>The layers outside the blocks, by their own names and
    /// diffusers'.</summary>
    private static readonly Dictionary<string, string> Basic = new(StringComparer.Ordinal)
    {
        ["first"] = "img_in",
        ["tmlp.0"] = "time_embed.linear_1",
        ["tmlp.2"] = "time_embed.linear_2",
        ["tproj.1"] = "time_mod_proj",
        ["txtmlp.1"] = "txt_in.linear_1",
        ["txtmlp.3"] = "txt_in.linear_2",
        ["txtfusion.projector"] = "text_fusion.projector",
        ["last.linear"] = "final_layer.linear",
    };

    [GeneratedRegex(@"^(blocks|txtfusion\.layerwise_blocks|txtfusion\.refiner_blocks)\.(\d+)\.(.+)\.weight$")]
    private static partial Regex BlockWeight();

    /// <summary>The diffusers names a transformer weight goes by, for a key
    /// under the checkpoint's own names; some trainers also drop the
    /// <c>.0</c> of <c>to_out.0</c>.</summary>
    public static IEnumerable<string> DitAliases(string key)
    {
        Match match = BlockWeight().Match(key);
        if (match.Success)
        {
            string stack = match.Groups[1].Value switch
            {
                "blocks" => "transformer_blocks",
                "txtfusion.layerwise_blocks" => "text_fusion.layerwise_blocks",
                _ => "text_fusion.refiner_blocks",
            };
            foreach ((string own, string diffusers) in BlockLayers)
            {
                if (match.Groups[3].Value == own)
                {
                    yield return $"{stack}.{match.Groups[2].Value}.{diffusers}.weight";
                    if (diffusers == "attn.to_out.0")
                    {
                        yield return $"{stack}.{match.Groups[2].Value}.attn.to_out.weight";
                    }
                }
            }
            yield break;
        }
        if (key.EndsWith(".weight", StringComparison.Ordinal)
            && Basic.TryGetValue(key[..^".weight".Length], out string? name))
        {
            yield return name + ".weight";
        }
    }

    /// <summary>The other names a text encoder weight goes by in a LoRA,
    /// for a file keyed <c>model.layers.…</c>: kohya drops the
    /// <c>model.</c>, and ComfyUI's generic names put its wrapper,
    /// <c>qwen3vl_4b.transformer.</c>, in front — or only
    /// <c>transformer.</c>.</summary>
    public static IEnumerable<string> TextEncoderAliases(string key)
    {
        if (key.StartsWith("model.", StringComparison.Ordinal))
        {
            yield return key["model.".Length..];
        }
        yield return "transformer." + key;
        yield return "qwen3vl_4b.transformer." + key;
    }
}
