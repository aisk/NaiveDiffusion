using DirectDiffusion.Dml;
using DirectDiffusion.Graph;
using DirectDiffusion.Pipeline;
using DirectDiffusion.Tensors;
using DirectDiffusion.Vae;

namespace DirectDiffusion.Models.Krea2;

/// <summary>Krea 2's latent space as the pipeline sees it: Wan 2.1's VAE —
/// the same file Anima decodes with — on one frame, with the per-channel
/// standardization the transformer was trained in on either side.</summary>
public sealed class Krea2LatentCodec : VaeLatentCodec
{
    public override LatentSpace Latent => WanVae.Latent;

    /// <summary>The single-frame graph's tensors at single precision. A
    /// tensor the file already stores that way is a window onto the mapping
    /// rather than a copy, so the mapping goes back with them and stays open
    /// until they are uploaded.</summary>
    protected override (IDisposable? Mapping, Dictionary<string, HostTensor> Parameters) LoadVae(
        GenerationOptions options)
    {
        var weights = new Krea2Weights(options.CheckpointPath,
            vaePath: options.ComponentPath(Krea2Family.VaeComponent.Id)
                ?? throw new ArgumentException("Krea 2 needs its VAE file"));
        try
        {
            return (weights, weights.LoadVae());
        }
        catch
        {
            weights.Dispose();
            throw;
        }
    }

    protected override ModelBuilder BuildEncoder(DmlDevice device,
        IReadOnlyDictionary<string, HostTensor> parameters, int height, int width) =>
        WanVae.Encoder(device, parameters, height, width);

    protected override ModelBuilder BuildDecoder(DmlDevice device,
        IReadOnlyDictionary<string, HostTensor> parameters, int height, int width) =>
        WanVae.Decoder(device, parameters, height, width);

    /// <summary>As for Anima, which decodes with the same file.</summary>
    protected override ulong DecoderWeightBytes => 500UL << 20;
}
