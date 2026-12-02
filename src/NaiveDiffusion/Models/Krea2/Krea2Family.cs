using NaiveDiffusion.Dml;
using NaiveDiffusion.Pipeline;
using NaiveDiffusion.Sampling;
using NaiveDiffusion.Text;
using NaiveDiffusion.Vae;
using NaiveDiffusion.Weights;
using static NaiveDiffusion.Models.CheckpointInspector;

namespace NaiveDiffusion.Models.Krea2;

/// <summary>Krea 2 as the pipeline runs it: twelve layers of Qwen3-VL-4B's
/// language model over a chat template and the checkpoint's text fusion on
/// the CPU, the single-stream transformer as a chain of graphs,
/// classifier-free guidance that is off at a scale of 1 — the Turbo model is
/// released to run without it — Wan 2.1's VAE on one frame, and rectified
/// flow with Flux's shift of e^1.15. Three files, the text encoder and the
/// VAE declared as required parts. Raw and Turbo share the layout and are
/// told apart by nothing in the header, so the defaults are Turbo's. Text
/// to image only, for now: the reference images the style workflows splice
/// into the sequence are not done yet.</summary>
public sealed class Krea2Family : IModelFamily
{
    /// <summary>Qwen3-VL-4B, as Comfy-Org repacks it
    /// (qwen3vl_4b_bf16.safetensors): the fusion was trained on this model's
    /// layers and no other reads the prompt for it. The vision tower in the
    /// file is not read.</summary>
    public static readonly ModelComponent TextEncoderComponent =
        new("text_encoder", "text encoder", Required: true, PipelineParts.Conditioner);

    /// <summary>Wan 2.1's VAE as the Qwen-Image VAE file carries it
    /// (qwen_image_vae.safetensors), the one Anima reads too.</summary>
    public static readonly ModelComponent VaeComponent =
        new("vae", "VAE", Required: true, PipelineParts.Codec, ParametersKey: "VAE");

    public static readonly Krea2Family Instance = new();

    /// <summary>ComfyUI's sampling for the family: Flux's time shift at a
    /// fixed mu of 1.15, the release's own, over Flux's table of ten
    /// thousand training steps.</summary>
    private static readonly ModelSampling Flow =
        new(new FlowShiftSchedule(Math.Exp(1.15), trainTimesteps: 10000), FlowPrediction.Instance);

    private Krea2Family()
    {
    }

    public string Name => "krea2";

    public IConditioner Conditioner { get; } = new Krea2Conditioner();

    public ILatentCodec Codec { get; } = new Krea2LatentCodec();

    public GuidanceStrategy Guidance => OptionalClassifierFreeGuidance.Instance;

    /// <summary>Turbo's: no guidance, one branch. Raw wants 3.5, which its
    /// header does not tell apart.</summary>
    public float DefaultGuidance => 1f;

    public IReadOnlyList<ModelComponent> Components { get; } =
        new[] { TextEncoderComponent, VaeComponent };

    /// <summary>The transformer with its text fusion, stored at a width this
    /// library reads.</summary>
    public bool Runs(CheckpointReport report) =>
        report.Kind == CheckpointKind.Krea2 && report.UnsupportedDataType is null;

    /// <summary>The fusion reads twelve fixed layers of the encoder.</summary>
    public int MaxClipSkip => 0;

    /// <summary>Folded into the transformer, its text fusion and the text
    /// encoder under the names ComfyUI reads them by (<see cref="Krea2Loras"/>).</summary>
    public bool SupportsLoras => true;

    public bool SupportsWeights(WeightStorage weights) => true;

    public bool SupportsCompute(ComputePrecision compute) => true;

    public ComputePrecision DefaultCompute => ComputePrecision.Float16;

    /// <summary>Sentences: the prompt goes into Qwen3-VL's template as
    /// written, and the model is prompted in prose.</summary>
    public PromptStyle PromptStyle => PromptStyle.Sentences;

    /// <summary>A token is 2×2 latent cells of eight pixels, so a side has
    /// to divide by sixteen.</summary>
    public int SizeAlignment => Krea2Dit.Patch * WanVae.Latent.ScaleFactor;

    /// <summary>No Align Your Steps table has been solved for Krea 2.</summary>
    public bool SupportsSchedule(ScheduleKind schedule) =>
        schedule != ScheduleKind.AlignYourSteps;

    /// <summary>A flow model starts from pure noise: the first sigma has to
    /// be 1, which evenly spaced from the last training timestep gives.</summary>
    public ScheduleKind DefaultSchedule => ScheduleKind.Linspace;

    public bool SizeWastesMemory(int height, int width) => false;

    /// <summary>At 1024² the largest link needs 2749 MiB computing at
    /// float32 and 1523 at half precision.</summary>
    public ulong DenoiserScratchBytes(GenerationOptions options) => DenoiserBudget.ScaleScratch(
        (options.DenoiserCompute == ComputePrecision.Float32 ? 3072UL : 2048UL) << 20,
        options.Height, options.Width);

    public int? NearbyEfficientHeight(int height, int width, int step, int reach, int minimum,
        int maximum) => null;

    public ComponentVerdict InspectComponent(ModelComponent component, string path)
    {
        if (component == TextEncoderComponent)
        {
            return ComponentVerdicts.Inspect(path, file =>
            {
                if (!SafetensorsInspector.IsQwen3TextEncoder(file))
                {
                    return ComponentVerdict.NotThisComponent;
                }
                // Anima's 0.6B, Qwen-Image's 8B, a plain Qwen3-4B without
                // the vision tower: text encoders, but not this one.
                return Krea2Checkpoint.IsTextEncoder(file)
                    ? ComponentVerdict.Accepted
                    : ComponentVerdict.WrongArchitecture;
            });
        }
        if (component == VaeComponent)
        {
            return ComponentVerdicts.Inspect(path, file =>
            {
                if (SafetensorsInspector.IsWanVae(file))
                {
                    // Qwen-Image 2.1's sixty-four channels are a Wan VAE too.
                    return Krea2Checkpoint.IsVae(file)
                        ? ComponentVerdict.Accepted
                        : ComponentVerdict.WrongArchitecture;
                }
                return SafetensorsInspector.IsBareVae(file)
                       || SafetensorsInspector.HasPrefix(file, "first_stage_model.")
                    ? ComponentVerdict.WrongArchitecture
                    : ComponentVerdict.NotThisComponent;
            });
        }
        throw new ArgumentException($"Krea 2 has no component named {component.Id}");
    }

    public ModelSampling Sampling(CheckpointReport report, GenerationOptions options) => Flow;

    /// <summary>Nothing beyond what the pipeline checks for every family.</summary>
    public void Validate(GenerationOptions options)
    {
    }

    public IDenoiser BuildDenoiser(DmlDevice device, GenerationOptions options,
        Conditioning conditioning, ulong? residentBudget, CancellationToken cancellation)
    {
        using var weights = new Krea2Weights(options.CheckpointPath);
        using LazyWeights parameters = weights.LoadDit(options.Loras);
        cancellation.ThrowIfCancellationRequested();
        var dit = new Krea2Dit(device, parameters, options.Height, options.Width,
            ((Krea2Conditioning)conditioning).Rows, residentBudget,
            options.DenoiserWeights == WeightStorage.Int8,
            options.DenoiserCompute == ComputePrecision.Float16);
        parameters.Dispose();
        return dit;
    }

    public void ReadDenoiserWeights(string checkpointPath, Action<LazyWeights> read)
    {
        using var weights = new Krea2Weights(checkpointPath);
        using LazyWeights parameters = weights.LoadDit();
        read(parameters);
    }
}
