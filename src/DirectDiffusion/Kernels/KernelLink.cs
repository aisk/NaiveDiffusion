using DirectDiffusion.Dml;

namespace DirectDiffusion.Kernels;

/// <summary>A link of a <see cref="Graph.GraphChain"/> made of hand-written
/// kernels rather than a DirectML graph — one transformer block with its
/// weights in one <see cref="KernelWeights"/>. It reads the chain's named
/// values (and may update them in place, as a block does the residual
/// stream), records its dispatches, and the chain submits them.</summary>
internal abstract class KernelLink : IDisposable
{
    private KernelWeights? _weights;

    /// <summary>The block's weights, set once its constructor has uploaded them.</summary>
    protected KernelWeights Weights
    {
        get => _weights ?? throw new ObjectDisposedException(GetType().Name);
        set => _weights = value;
    }

    /// <summary>The values the link reads.</summary>
    public abstract IReadOnlyList<string> Reads { get; }

    /// <summary>Record the link's dispatches.</summary>
    public abstract void Run(KernelOps ops, Func<string, DeviceTensor> value);

    /// <summary>The link's weights, in bytes.</summary>
    public ulong PersistentBytes => Weights.Size;

    /// <summary>Of those, the bytes in system memory.</summary>
    public ulong StreamedBytes => Weights.Streamed ? Weights.Size : 0;

    public void Dispose()
    {
        _weights?.Dispose();
        _weights = null;
    }
}
