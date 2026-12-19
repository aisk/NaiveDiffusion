using DirectDiffusion.Dml;
using DirectDiffusion.Pipeline;
using DirectDiffusion.Tensors;

namespace DirectDiffusion.Graph;

/// <summary>How a <see cref="ChainDenoiser"/> is built: how much of its
/// weights may stay in video memory (all when null), whether the large
/// matrices are int8, whether the blocks compute at half precision, whether
/// they run on the hand-written kernels, and whether those quantize their
/// half-precision activations too (W8A8).</summary>
public sealed record ChainSettings(ulong? ResidentBudget = null, bool Int8Weights = false,
    bool HalfCompute = false, bool Kernels = false, bool QuantizeActivations = false)
{
    /// <summary>The settings a run's options ask for, the backend already
    /// resolved (<see cref="GenerationPipeline.ResolveBackend"/>).</summary>
    public static ChainSettings For(GenerationOptions options, ulong? residentBudget) => options.DenoiserBackend == DenoiserBackend.Auto
        ? throw new ArgumentException("resolve the backend before building", nameof(options))
        : new(residentBudget, options.Int8Weights, options.DenoiserCompute == ComputePrecision.Float16,
            options.DenoiserBackend == DenoiserBackend.Kernels, options.DenoiserWeights == WeightStorage.W8A8);
}

/// <summary>A denoiser that is a <see cref="GraphChain"/>: what the
/// transformer families share around their graphs — the chain's memory
/// figures reported as the pipeline's, the build that releases the chain
/// when it fails part way, and the disposal. The subclass decides its
/// shape, builds the links and turns a latent into the chain's inputs.</summary>
public abstract class ChainDenoiser : IDenoiser
{
    private GraphChain? _chain;

    /// <summary>The chain, once <see cref="Build"/> has made it.</summary>
    protected GraphChain Chain =>
        _chain ?? throw new InvalidOperationException("the chain has not been built");

    /// <summary>Make the chain with the weights stored at
    /// <paramref name="stored"/> and build its links; a failure inside
    /// <paramref name="build"/> — out of memory, a shape that does not fit
    /// — releases what was made so the device goes on being usable.</summary>
    protected void Build(DmlDevice device, HostDataType stored, ChainSettings settings, Action<GraphChain> build)
    {
        var chain = new GraphChain(device, stored, settings.ResidentBudget, settings.Int8Weights,
            settings.QuantizeActivations);
        try
        {
            build(chain);
        }
        catch
        {
            chain.Dispose();
            throw;
        }
        _chain = chain;
    }

    public abstract HostTensor Predict(HostTensor latent, double timestep, double sigma,
        IReadOnlyDictionary<string, HostTensor> conditioning);

    public ulong PersistentBytes => Chain.PersistentBytes;

    public ulong StreamedBytes => Chain.StreamedBytes;

    public ulong ResidentBytes => Chain.ResidentBytes;

    public ulong TemporaryBytes => Chain.TemporaryBytes;

    public int GraphCount => Chain.LinkCount;

    public void Dispose() => _chain?.Dispose();
}
