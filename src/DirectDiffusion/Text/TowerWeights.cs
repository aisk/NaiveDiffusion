using DirectDiffusion.Tensors;

namespace DirectDiffusion.Text;

/// <summary>One tower's parameters, split by how they are consumed.
///
/// A matrix — a linear layer's weight, an embedding table — is read one row at a
/// time and stays at the width the checkpoint stored it; widening a whole tower
/// up front costs 4.8 GiB of host memory for 1.5 GiB of weights. A vector —
/// every bias and layer-norm scale — is read whole, and all of them together
/// come to a couple of megabytes, so they are widened once here rather than
/// repeatedly at the point of use.</summary>
public sealed class TowerWeights
{
    private readonly Dictionary<string, HostTensor> _matrices = new();
    private readonly Dictionary<string, float[]> _vectors = new();

    /// <summary>Takes the tensors and reads every page of the matrices once.
    /// They are mostly windows onto a mapped file, and a window costs nothing
    /// until it is read: left alone, the gigabytes would come off the disk a
    /// page fault at a time inside the first forward pass, which on a slow
    /// disk is minutes spent while the caller reports the prompt as being
    /// encoded. Read here, they arrive while it still says the encoder is
    /// loading.</summary>
    public TowerWeights(Dictionary<string, HostTensor> tensors)
    {
        foreach ((string name, HostTensor tensor) in tensors)
        {
            if (tensor.Shape.Length >= 2)
            {
                _matrices[name] = tensor;
                Touch(tensor);
            }
            else
            {
                _vectors[name] = tensor.ToFloats();
            }
        }
    }

    private const int PageSize = 4096;

    /// <summary>Where the touched bytes go, so the reads are not optimized away.</summary>
    private static int _sink;

    /// <summary>One byte of every page of the tensor, the last one included.</summary>
    private static void Touch(HostTensor tensor)
    {
        ReadOnlySpan<byte> bytes = tensor.Data.Span;
        if (bytes.IsEmpty)
        {
            return;
        }
        int sum = bytes[^1];
        for (int i = 0; i < bytes.Length; i += PageSize)
        {
            sum += bytes[i];
        }
        _sink += sum;
    }

    public HostTensor Matrix(string name) => _matrices[name];

    public float[] Vector(string name) => _vectors[name];

    /// <summary>Take a matrix out and hand it over widened — for the one weight
    /// that is neither read by row nor small, the pooled projection.</summary>
    public float[] TakeWidened(string name)
    {
        float[] widened = _matrices[name].ToFloats();
        _matrices.Remove(name);
        return widened;
    }

    public void Clear()
    {
        _matrices.Clear();
        _vectors.Clear();
    }
}
