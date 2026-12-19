using DirectDiffusion.Models;
using DirectDiffusion.Models.Anima;
using DirectDiffusion.Models.Krea2;
using DirectDiffusion.Models.QwenImage;
using DirectDiffusion.Models.Sdxl;
using DirectDiffusion.Pipeline;
using DirectDiffusion.Weights;

namespace DirectDiffusion.Cli;

/// <summary>The text side over a prompt, reported as statistics for
/// eyeballing against the reference: SDXL's two CLIP towers, Anima's
/// Qwen3 through its adapter, Qwen-Image's Qwen3-VL over its chat
/// template, or Krea 2's Qwen3-VL taps through its text fusion. A diagnostic, so it reaches past the family seam on purpose:
/// the tensors it dumps are the towers' own, which the conditioning the
/// pipeline sees does not expose.</summary>
internal static class EncodeCommand
{
    public static readonly string[] ValueOptions = new[]
    {
        "--checkpoint", "--dump", "--dump-hidden", "--clip-skip",
    }.Concat(CommandLine.ComponentOptions()).ToArray();

    // The text side runs on the CPU, so there is no device to open.
    public static int Run(CommandLine line)
    {
        string prompt = line.Argument ?? "an astronaut riding a horse on mars";
        IModelFamily family = line.Family(
            CheckpointInspector.CheckpointParts.TextEncoder
            | CheckpointInspector.CheckpointParts.TextEncoder2);
        return family switch
        {
            AnimaFamily => Anima(line, prompt),
            QwenImageFamily => QwenImage(line, prompt),
            Krea2Family => Krea2(line, prompt),
            SdxlFamily => Sdxl(line, prompt),
            _ => CommandLine.Fail<int>($"encode does not know {family.Name}'s text side"),
        };
    }

    private static int Sdxl(CommandLine line, string prompt)
    {
        line.Components(SdxlFamily.Instance);
        using var encoders = new SdxlTextEncoders(line.Checkpoint(), clipSkip: line.ClipSkip(SdxlFamily.Instance));
        float[] embeds, pooled;
        try
        {
            (embeds, pooled) = encoders.Encode(prompt);
        }
        catch (InvalidDataException exception)
        {
            // A checkpoint whose weights cannot give an answer at this clip
            // skip: the sentence is the whole story, no stack wanted.
            return CommandLine.Fail<int>(exception.Message);
        }

        // A prompt over 75 tokens encodes to more than one 77-token chunk.
        Console.WriteLine($"embeds [{embeds.Length / 2048}, 2048]: " +
                          $"mean {embeds.Average():+0.0000;-0.0000} " +
                          $"std {Statistics.Std(embeds):0.0000} first {embeds[0]:0.0000}");
        Console.WriteLine($"pooled [{pooled.Length}]: mean {pooled.Average():+0.0000;-0.0000} " +
                          $"std {Statistics.Std(pooled):0.0000} first {pooled[0]:0.0000}");

        // --dump writes both outputs raw, embeds then pooled, so two builds can
        // be compared bit for bit rather than to four decimals.
        if (line.Value("--dump") is string dump)
        {
            Dumps.Write(dump, embeds.Concat(pooled).ToArray());
        }
        return 0;
    }

    /// <summary>Anima's text side: the tokens both ways, the Qwen3 hidden
    /// states (--dump-hidden) and the adapter's padded context (--dump), the
    /// same tensors ComfyUI computes on the way to the transformer.</summary>
    private static int Anima(CommandLine line, string prompt)
    {
        Dictionary<string, string> components = line.Components(AnimaFamily.Instance,
            PipelineParts.Conditioner);
        line.ClipSkip(AnimaFamily.Instance);
        using var encoder = new AnimaTextEncoder(line.Checkpoint(),
            components[AnimaFamily.TextEncoderComponent.Id]);

        AnimaTokens tokens = encoder.Tokenize(prompt);
        Console.WriteLine($"qwen ids [{tokens.Qwen.Length}]: {string.Join(" ", tokens.Qwen)}");
        Console.WriteLine($"t5 ids [{tokens.T5.Length}]: {string.Join(" ", tokens.T5)}");
        float[] hidden = encoder.HiddenStates(tokens);
        Console.WriteLine($"qwen hidden [{tokens.Qwen.Length}, {LlmAdapter.Width}]: " +
                          $"mean {hidden.Average():+0.0000;-0.0000} " +
                          $"std {Statistics.Std(hidden):0.0000} first {hidden[0]:0.0000}");
        int rows = AnimaTextEncoder.ContextRows(tokens);
        float[] output = encoder.AdapterOutput(tokens, hidden);
        var context = new float[rows * LlmAdapter.Width];
        Array.Copy(output, context, output.Length);
        Console.WriteLine($"context [{rows}, {LlmAdapter.Width}]: " +
                          $"mean {context.Average():+0.00000;-0.00000} " +
                          $"std {Statistics.Std(context):0.00000} first {context[0]:0.0000}");

        if (line.Value("--dump-hidden") is string dumpHidden)
        {
            Dumps.Write(dumpHidden, hidden);
        }
        if (line.Value("--dump") is string dump)
        {
            Dumps.Write(dump, context);
        }
        return 0;
    }

    /// <summary>Qwen-Image's text side: the template's tokens, the hidden
    /// states of all of them (--dump-hidden) and the context past the
    /// system turn (--dump), as ComfyUI computes them.</summary>
    private static int QwenImage(CommandLine line, string prompt)
    {
        Dictionary<string, string> components = line.Components(QwenImageFamily.Instance,
            PipelineParts.Conditioner);
        line.ClipSkip(QwenImageFamily.Instance);
        using var encoder = new QwenImageTextEncoder(line.Checkpoint(),
            components[QwenImageFamily.TextEncoderComponent.Id]);

        (int[] ids, int drop) = encoder.Tokenize(prompt);
        Console.WriteLine($"ids [{ids.Length}], {drop} of the system turn: {string.Join(" ", ids)}");
        var stopwatch = System.Diagnostics.Stopwatch.StartNew();
        float[] hidden = encoder.HiddenStates(ids);
        Console.WriteLine($"hidden [{ids.Length}, {QwenImageTextEncoder.Width}] in {stopwatch.Elapsed.TotalSeconds:0.0} s: " +
                          $"mean {hidden.Average():+0.0000;-0.0000} " +
                          $"std {Statistics.Std(hidden):0.0000} first {hidden[0]:0.0000}");
        float[] context = QwenImageTextEncoder.Context(hidden, drop);
        int rows = context.Length / QwenImageTextEncoder.Width;
        Console.WriteLine($"context [{rows}, {QwenImageTextEncoder.Width}]: " +
                          $"mean {context.Average():+0.0000;-0.0000} " +
                          $"std {Statistics.Std(context):0.0000} first {context[0]:0.0000}");

        if (line.Value("--dump-hidden") is string dumpHidden)
        {
            Dumps.Write(dumpHidden, hidden);
        }
        if (line.Value("--dump") is string dump)
        {
            Dumps.Write(dump, context);
        }
        return 0;
    }

    /// <summary>Krea 2's text side: the template's tokens, the twelve taps
    /// of the rows past the prompt's opening (--dump-hidden, [rows, 12 x
    /// 2560] as ComfyUI lays them out) and the text fusion's
    /// rows at the model width (--dump).</summary>
    private static int Krea2(CommandLine line, string prompt)
    {
        Dictionary<string, string> components = line.Components(Krea2Family.Instance,
            PipelineParts.Conditioner);
        line.ClipSkip(Krea2Family.Instance);
        using var encoder = new Krea2TextEncoder(line.Checkpoint(),
            components[Krea2Family.TextEncoderComponent.Id]);

        (int[] ids, int drop) = encoder.Tokenize(prompt);
        Console.WriteLine($"ids [{ids.Length}], {drop} before the prompt: {string.Join(" ", ids)}");
        var stopwatch = System.Diagnostics.Stopwatch.StartNew();
        float[] context = Krea2TextEncoder.Context(encoder.Taps(ids), drop);
        int rows = ids.Length - drop;
        Console.WriteLine($"taps [{rows}, {Krea2TextEncoder.TapLayers.Length} x {Krea2TextEncoder.Width}] " +
                          $"in {stopwatch.Elapsed.TotalSeconds:0.0} s: " +
                          $"mean {context.Average():+0.0000;-0.0000} " +
                          $"std {Statistics.Std(context):0.0000} first {context[0]:0.0000}");
        stopwatch.Restart();
        float[] fused = encoder.Fuse(context);
        Console.WriteLine($"fused [{rows}, {fused.Length / rows}] in {stopwatch.Elapsed.TotalSeconds:0.0} s: " +
                          $"mean {fused.Average():+0.0000;-0.0000} " +
                          $"std {Statistics.Std(fused):0.0000} first {fused[0]:0.0000}");

        if (line.Value("--dump-hidden") is string dumpHidden)
        {
            Dumps.Write(dumpHidden, context);
        }
        if (line.Value("--dump") is string dump)
        {
            Dumps.Write(dump, fused);
        }
        return 0;
    }
}
