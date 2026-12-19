using DirectDiffusion.Models.Krea2;
using DirectDiffusion.Tensors;
using DirectDiffusion.Tests.Fixtures;
using DirectDiffusion.Weights;

namespace DirectDiffusion.Tests;

/// <summary>Krea 2's LoRAs under the names ComfyUI reads them by: the
/// transformer under its own names or diffusers' (<c>transformer_blocks.N.attn.to_out.0</c>
/// for <c>blocks.N.attn.wo</c>, with or without the <c>.0</c>), bare or under
/// <c>transformer.</c> or <c>diffusion_model.</c>; the text fusion, which
/// the text side reads out of the same file, reached the same way; the
/// Qwen3-VL encoder as <c>lora_te_…</c> or <c>text_encoders.…</c>.</summary>
public class Krea2LoraTests
{
    private TempFolder _folder = null!;
    private FakeSafetensors _files = null!;
    private string _checkpoint = "";
    private string _textEncoder = "";

    private const string Output = "blocks.1.attn.wo.weight";
    private const string Fusion = "txtfusion.refiner_blocks.0.attn.wv.weight";
    private const string TextInput = "txtmlp.1.weight";
    private const string Encoder = "model.layers.0.self_attn.q_proj.weight";

    private static readonly float[] Weight = { 1f, 1f, 1f, 2f, 2f, 2f };
    private static readonly float[] Merged = { 11f, 21f, 31f, 102f, 202f, 302f };

    [SetUp]
    public void WriteTheFiles()
    {
        _folder = new TempFolder();
        _files = new FakeSafetensors(_folder);
        _checkpoint = _files.Write("krea2", FakeSafetensors.Krea2Dit().Concat(new[]
        {
            new Tensor(Output, new[] { 2, 3 }, "F32", Weight),
            new Tensor(Fusion, new[] { 2, 3 }, "F32", Weight),
            new Tensor(TextInput, new[] { 2, 3 }, "F32", Weight),
        }));
        // Under transformers' own names, as the release is.
        _textEncoder = _files.Write("qwen3vl4b", FakeSafetensors.Qwen3VlTextEncoder(width: 2560,
            languageModel: "model.language_model.").Append(
            new Tensor("model.language_model.layers.0.self_attn.q_proj.weight", new[] { 2, 3 }, "F32", Weight)));
    }

    [TearDown]
    public void DropFolder() => _folder.Dispose();

    /// <summary>A rank-1 pair whose product is <paramref name="up"/> ⊗ [1, 2, 3].</summary>
    private static IEnumerable<Tensor> Pair(string module, string downName, string upName, params float[] up) => new[]
    {
        new Tensor($"{module}.{downName}", new[] { 1, 3 }, "F32", new[] { 1f, 2f, 3f }),
        new Tensor($"{module}.{upName}", new[] { up.Length, 1 }, "F32", up),
    };

    private static IEnumerable<Tensor> Peft(string module, params float[] up) =>
        Pair(module, "lora_A.weight", "lora_B.weight", up);

    [Test]
    public void EveryWayOfNamingTheTransformerReachesIt()
    {
        var files = new Dictionary<string, IEnumerable<Tensor>>
        {
            ["own"] = Peft("diffusion_model.blocks.1.attn.wo", 10f, 100f),
            ["kohya"] = Pair("lora_unet_blocks_1_attn_wo", "lora_down.weight", "lora_up.weight", 10f, 100f),
            ["diffusers"] = Peft("transformer.transformer_blocks.1.attn.to_out.0", 10f, 100f),
            ["comfyui"] = Pair("diffusion_model.transformer_blocks.1.attn.to_out.0",
                "lora_down.weight", "lora_up.weight", 10f, 100f),
            ["bare"] = Pair("transformer_blocks.1.attn.to_out",
                "lora_A.default.weight", "lora_B.default.weight", 10f, 100f),
        };
        using var weights = new Krea2Weights(_checkpoint, _textEncoder);
        foreach ((string name, IEnumerable<Tensor> tensors) in files)
        {
            var loras = new[] { new LoraSpec(_files.Write(name, tensors), 1f) };
            using LazyWeights dit = weights.LoadDit(loras);
            Assert.That(dit[Output].DataType, Is.EqualTo(HostDataType.Float16), name);
            Assert.That(dit[Output].ToFloats(), Is.EqualTo(Merged), name);
        }
    }

    [Test]
    public void TheTextFusionIsPartOfTheTransformerToALora()
    {
        string lora = _files.Write("fusion",
            Peft("diffusion_model.text_fusion.refiner_blocks.0.attn.to_v", 10f, 100f)
                .Concat(Pair("lora_unet_txtmlp_1", "lora_down.weight", "lora_up.weight", 10f, 100f)));
        using var weights = new Krea2Weights(_checkpoint, _textEncoder);
        var loras = new[] { new LoraSpec(lora, 1f) };
        Dictionary<string, HostTensor> fusion = weights.LoadFusion(loras);
        Assert.That(fusion[Fusion].ToFloats(), Is.EqualTo(Merged));
        Assert.That(fusion[TextInput].ToFloats(), Is.EqualTo(Merged));

        // The graphs never see the text side, and a file that changes only
        // it still fits the transformer.
        using LazyWeights dit = weights.LoadDit(loras);
        Assert.That(dit.ContainsKey(Fusion), Is.False);
        Assert.That(dit.ContainsKey(TextInput), Is.False);
        Assert.That(dit[Output].ToFloats(), Is.EqualTo(Weight));
    }

    [Test]
    public void TheDiffusersNamesCoverEveryLayerComfyUiMaps()
    {
        Assert.That(Krea2Loras.DitAliases("blocks.27.mlp.down.weight"),
            Is.EqualTo(new[] { "transformer_blocks.27.ff.down.weight" }));
        Assert.That(Krea2Loras.DitAliases("txtfusion.layerwise_blocks.1.attn.gate.weight"),
            Is.EqualTo(new[] { "text_fusion.layerwise_blocks.1.attn.to_gate.weight" }));
        Assert.That(Krea2Loras.DitAliases("tproj.1.weight"), Is.EqualTo(new[] { "time_mod_proj.weight" }));
        Assert.That(Krea2Loras.DitAliases("last.linear.weight"), Is.EqualTo(new[] { "final_layer.linear.weight" }));
        Assert.That(Krea2Loras.DitAliases("blocks.0.attn.qknorm.qnorm.scale"), Is.Empty);
        Assert.That(Krea2Loras.DitAliases("blocks.0.mod.lin"), Is.Empty);
    }

    [Test]
    public void TheTextEncoderIsReachedUnderKohyasNamesAndComfyUis()
    {
        var files = new Dictionary<string, IEnumerable<Tensor>>
        {
            ["kohya"] = Pair("lora_te_layers_0_self_attn_q_proj", "lora_down.weight", "lora_up.weight", 10f, 100f),
            ["wrapped"] = Peft("text_encoders.qwen3vl_4b.transformer.model.layers.0.self_attn.q_proj", 10f, 100f),
            ["bare"] = Peft("text_encoders.transformer.model.layers.0.self_attn.q_proj", 10f, 100f),
        };
        using var weights = new Krea2Weights(_checkpoint, _textEncoder);
        foreach ((string name, IEnumerable<Tensor> tensors) in files)
        {
            var loras = new[] { new LoraSpec(_files.Write(name, tensors), 1f) };
            Assert.That(weights.LoadTextEncoder(loras)[Encoder].ToFloats(), Is.EqualTo(Merged), name);
        }
    }

    [Test]
    public void AFileMadeForAnotherModelIsRefused()
    {
        using var weights = new Krea2Weights(_checkpoint, _textEncoder);
        string sdxl = _files.Write("sdxl", FakeSafetensors.SdxlLora());
        Assert.That(() => weights.LoadDit(new[] { new LoraSpec(sdxl, 1f) }),
            Throws.InstanceOf<InvalidDataException>().With.Message.Contains("SDXL"));
        string anima = _files.Write("anima", FakeSafetensors.AnimaLora());
        Assert.That(() => weights.LoadDit(new[] { new LoraSpec(anima, 1f) }),
            Throws.InstanceOf<InvalidDataException>());
    }
}
