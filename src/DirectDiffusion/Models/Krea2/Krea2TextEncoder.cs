using DirectDiffusion.Text;
using DirectDiffusion.Text.Qwen;
using DirectDiffusion.Weights;

namespace DirectDiffusion.Models.Krea2;

/// <summary>Krea 2's whole text side, prompt in and the transformer's text
/// rows out: the chat template around the prompt through Qwen3-VL-4B's
/// language model on the CPU, its stream taken as it enters every third
/// layer from the second (twelve taps, none through the final norm), the
/// rows before the prompt dropped, and the taps through the checkpoint's
/// text fusion (<see cref="Krea2TextFusion"/>) to the model width. All of
/// it off the mapped files, which stay open for the life of this object.</summary>
public sealed class Krea2TextEncoder : IDisposable
{
    public const int Width = 2560;

    /// <summary>The layers whose input the fusion reads, as the reference
    /// taps them: hidden_states[2, 5, …, 35].</summary>
    public static readonly int[] TapLayers = { 2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35 };

    private readonly Krea2Weights _weights;
    private readonly TowerWeights _textEncoder;
    private readonly TowerWeights _fusion;
    private readonly Qwen2Tokenizer _tokenizer = Qwen2Tokenizer.Shared;

    public Krea2TextEncoder(string checkpointPath, string textEncoderPath,
        IReadOnlyList<LoraSpec>? loras = null)
    {
        _weights = new Krea2Weights(checkpointPath, textEncoderPath);
        try
        {
            _textEncoder = new TowerWeights(_weights.LoadTextEncoder(loras));
            _fusion = new TowerWeights(_weights.LoadFusion(loras));
        }
        catch
        {
            _weights.Dispose();
            throw;
        }
    }

    public (int[] Ids, int Drop) Tokenize(string prompt) => Krea2Prompt.Tokenize(prompt, _tokenizer);

    /// <summary>The taps for every token of the template, [ids.Length, 12, 2560].</summary>
    public float[] Taps(int[] ids) =>
        Qwen3TextModel.Taps(_textEncoder, ids, Qwen3TextModel.Config.Qwen3Vl_4B, TapLayers);

    /// <summary>The taps of the rows past the first <paramref name="drop"/>.</summary>
    public static float[] Context(float[] taps, int drop)
    {
        int row = TapLayers.Length * Width;
        var context = new float[taps.Length - drop * row];
        Array.Copy(taps, drop * row, context, 0, context.Length);
        return context;
    }

    /// <summary>The transformer's text rows from a prompt's taps, past the
    /// dropped rows: [rows, model width].</summary>
    public float[] Fuse(float[] context) =>
        Krea2TextFusion.Forward(_fusion, context, context.Length / (TapLayers.Length * Width));

    /// <summary>The transformer's text rows for a prompt.</summary>
    public float[] Encode(string prompt)
    {
        (int[] ids, int drop) = Tokenize(prompt);
        return Fuse(Context(Taps(ids), drop));
    }

    public void Dispose()
    {
        _textEncoder.Clear();
        _fusion.Clear();
        _weights.Dispose();
    }
}
