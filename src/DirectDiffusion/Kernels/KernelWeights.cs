using System.Numerics.Tensors;
using System.Runtime.InteropServices;
using DirectDiffusion.Dml;
using DirectDiffusion.Tensors;
using Vortice.Direct3D12;

namespace DirectDiffusion.Kernels;

/// <summary>One block's weights in one buffer, laid out by
/// <see cref="KernelWeightsBuilder"/>: linear weights at fp16 (or int8 with
/// their scales) and vectors at fp32, each at a 256-byte boundary. The
/// buffer is in video memory, or — streamed — in system memory, copied into
/// the device's window before the block runs.</summary>
internal sealed class KernelWeights : IDisposable
{
    private readonly DmlDevice _device;
    private ID3D12Resource? _buffer;
    private readonly Dictionary<string, Entry> _entries;

    internal readonly record struct Entry(ulong Offset, ulong Bytes, int Rows, int Columns, bool Int8,
        ulong ScalesOffset, ulong ScalesBytes);

    private readonly bool _quantizeActivations;

    internal KernelWeights(DmlDevice device, ID3D12Resource buffer, ulong size, bool streamed,
        Dictionary<string, Entry> entries, bool quantizeActivations)
    {
        _quantizeActivations = quantizeActivations;
        _device = device;
        _buffer = buffer;
        Size = size;
        Streamed = streamed;
        _entries = entries;
    }

    public ulong Size { get; }

    public bool Streamed { get; }

    private ID3D12Resource Buffer => _buffer ?? throw new ObjectDisposedException(nameof(KernelWeights));

    /// <summary>Make the weights readable by the dispatches recorded next:
    /// a streamed block is copied into the window first. The views stay
    /// good until the next block is bound.</summary>
    public Bound Bind()
    {
        ID3D12Resource source = Buffer;
        if (!Streamed)
        {
            return new Bound(this, new GpuView(source, 0, Size));
        }
        ID3D12Resource window = _device.Window(Size);
        _device.AddResident(source);
        _device.AddResident(window);
        _device.RecordCopy(window, 0, source, 0, Size, sourceIsCopySource: true);
        return new Bound(this, new GpuView(window, 0, Size));
    }

    public readonly struct Bound
    {
        private readonly KernelWeights _owner;
        private readonly GpuView _base;

        internal Bound(KernelWeights owner, GpuView view)
        {
            _owner = owner;
            _base = view;
        }

        public KernelWeight Linear(string name)
        {
            Entry e = _owner.Find(name);
            return new KernelWeight(_base.Slice(e.Offset, e.Bytes),
                e.Int8 ? _base.Slice(e.ScalesOffset, e.ScalesBytes) : default, e.Int8, e.Rows, e.Columns,
                e.Int8 && _owner._quantizeActivations);
        }

        public GpuView Vector(string name)
        {
            Entry e = _owner.Find(name);
            return _base.Slice(e.Offset, e.Bytes);
        }
    }

    private Entry Find(string name) => _entries.TryGetValue(name, out Entry entry)
        ? entry
        : throw new KeyNotFoundException($"no weight {name} in this block");

    public void Dispose()
    {
        if (_buffer is not null)
        {
            _device.ForgetPersistent(Size, Streamed);
            _buffer.Dispose();
            _buffer = null;
        }
    }
}

/// <summary>Collects a block's weights and uploads them as one
/// <see cref="KernelWeights"/>. Nothing is converted until
/// <see cref="Upload"/>, which writes every row once, in parallel, from the
/// stored bytes straight into its place: into the system-memory buffer
/// itself for a streamed block, into one image for a resident one. Linear
/// weights become fp16, or int8 when the block is int8 and the weight is one
/// the graphs would quantize (at least 65536 elements, columns a multiple
/// of 32), quantized from the stored values as the graphs do.</summary>
internal sealed class KernelWeightsBuilder
{
    private const int Alignment = 256;

    /// <summary>Rows <see cref="Row0"/> to <see cref="Row0"/> + <see cref="Rows"/>
    /// of a [rows, columns] tensor.</summary>
    public readonly record struct Segment(HostTensor Source, int Row0, int Rows)
    {
        public static implicit operator Segment(HostTensor whole) => new(whole, 0, whole.Shape[0]);
    }

    private sealed record Item(string Name, Segment[]? Segments, float[]? Values, int Rows, int Columns, bool Int8);

    private readonly bool _int8;
    private readonly bool _quantizeActivations;
    private readonly List<Item> _items = new();

    /// <param name="quantizeActivations">The int8 weights' products quantize
    /// their activations too (W8A8).</param>
    public KernelWeightsBuilder(bool int8, bool quantizeActivations = false)
    {
        _int8 = int8;
        _quantizeActivations = int8 && quantizeActivations;
    }

    /// <summary>A linear weight: the segments' rows one after another, all
    /// of one width.</summary>
    public void Linear(string name, params Segment[] segments)
    {
        int columns = -1, rows = 0;
        foreach (Segment segment in segments)
        {
            int[] shape = segment.Source.Shape;
            if (shape.Length != 2 || segment.Row0 < 0 || segment.Row0 + segment.Rows > shape[0])
            {
                throw new ArgumentException($"{name}: rows {segment.Row0}+{segment.Rows} of [{string.Join(", ", shape)}]");
            }
            if (columns >= 0 && shape[1] != columns)
            {
                throw new ArgumentException($"{name}: stacked matrices must share their columns");
            }
            columns = shape[1];
            rows += segment.Rows;
        }
        long elements = (long)rows * columns;
        bool int8 = _int8 && elements >= BlockQuantizer.MinimumElements && BlockQuantizer.Fits(elements, rows);
        _items.Add(new Item(name, segments, null, rows, columns, int8));
    }

    /// <summary>The matrices stacked by rows.</summary>
    public static Segment[] Stack(params HostTensor[] parts) => parts.Select(part => (Segment)part).ToArray();

    /// <summary>The gate's and the up projection's rows interleaved in
    /// blocks of <see cref="KernelOps.SwiGluBlock"/>, as the SwiGLU epilogue
    /// reads them.</summary>
    public static Segment[] InterleaveSwiGlu(HostTensor gate, HostTensor up)
    {
        const int block = KernelOps.SwiGluBlock;
        int rows = gate.Shape[0];
        if (rows % block != 0 || !up.Shape.SequenceEqual(gate.Shape))
        {
            throw new ArgumentException($"the gate and up projections must match and have rows in {block}s");
        }
        var segments = new Segment[rows / block * 2];
        for (int b = 0; b < rows / block; b++)
        {
            segments[2 * b] = new Segment(gate, b * block, block);
            segments[2 * b + 1] = new Segment(up, b * block, block);
        }
        return segments;
    }

    /// <summary>The values as a graph holds a constant beside activations
    /// of that precision: rounded through fp16 when <paramref name="half"/>.</summary>
    public static float[] AtPrecision(IEnumerable<float> values, bool half) =>
        half ? values.Select(v => (float)(Half)v).ToArray() : values.ToArray();

    /// <summary>An fp32 vector.</summary>
    public void Vector(string name, float[] values) =>
        _items.Add(new Item(name, null, values, 1, values.Length, false));

    private static ulong Align(ulong value) => (value + Alignment - 1) / Alignment * Alignment;

    /// <summary>Upload the block, asking <paramref name="resident"/> with
    /// its size whether it stays in video memory.</summary>
    public KernelWeights Upload(DmlDevice device, Func<ulong, bool> resident)
    {
        var entries = new Dictionary<string, KernelWeights.Entry>(StringComparer.Ordinal);
        ulong size = 0;
        foreach (Item item in _items)
        {
            ulong bytes = item.Values is not null
                ? (ulong)item.Values.Length * 4
                : (ulong)item.Rows * (ulong)item.Columns * (item.Int8 ? 1UL : 2UL);
            ulong offset = Align(size);
            size = offset + bytes;
            ulong scalesOffset = 0, scalesBytes = 0;
            if (item.Int8)
            {
                scalesOffset = Align(size);
                scalesBytes = (ulong)item.Rows * (ulong)(item.Columns / BlockQuantizer.BlockSize) * 2;
                size = scalesOffset + scalesBytes;
            }
            if (!entries.TryAdd(item.Name, new KernelWeights.Entry(offset, bytes, item.Rows, item.Columns, item.Int8,
                    scalesOffset, scalesBytes)))
            {
                throw new ArgumentException($"{item.Name} was added twice");
            }
        }
        size = Align(Math.Max(size, 16));
        if (size > int.MaxValue)
        {
            throw new InvalidOperationException($"a block of {size} bytes is too large for one buffer");
        }

        bool streamed = !resident(size);
        ID3D12Resource buffer = device.CreateWeightBuffer(size, streamed);
        try
        {
            if (streamed)
            {
                unsafe
                {
                    byte* mapped = buffer.Map<byte>(0);
                    try
                    {
                        Write(new UnmanagedImage(mapped, (int)size), entries);
                    }
                    finally
                    {
                        buffer.Unmap(0);
                    }
                }
            }
            else
            {
                var image = new byte[size];
                unsafe
                {
                    fixed (byte* pointer = image)
                    {
                        Write(new UnmanagedImage(pointer, image.Length), entries);
                    }
                }
                device.UploadToBuffer(buffer, 0, image, firstUse: true);
            }
        }
        catch
        {
            device.ForgetPersistent(size, streamed);
            buffer.Dispose();
            throw;
        }
        _items.Clear();
        return new KernelWeights(device, buffer, size, streamed, entries, _quantizeActivations);
    }

    /// <summary>A pinned or mapped destination, shared by the threads that
    /// fill it, each writing rows of its own.</summary>
    private readonly unsafe struct UnmanagedImage
    {
        private readonly byte* _pointer;
        private readonly int _length;

        public UnmanagedImage(byte* pointer, int length)
        {
            _pointer = pointer;
            _length = length;
        }

        public Span<byte> Slice(ulong offset, int length) =>
            offset + (ulong)length <= (ulong)_length
                ? new Span<byte>(_pointer + offset, length)
                : throw new ArgumentOutOfRangeException(nameof(offset));
    }

    private void Write(UnmanagedImage image, Dictionary<string, KernelWeights.Entry> entries)
    {
        foreach (Item item in _items)
        {
            KernelWeights.Entry e = entries[item.Name];
            if (item.Values is not null)
            {
                MemoryMarshal.AsBytes(item.Values.AsSpan()).CopyTo(image.Slice(e.Offset, item.Values.Length * 4));
                continue;
            }

            // The output rows, each mapped to its segment and row there.
            var sources = new (HostTensor Tensor, int Row)[item.Rows];
            int next = 0;
            foreach (Segment segment in item.Segments!)
            {
                for (int r = 0; r < segment.Rows; r++)
                {
                    sources[next++] = (segment.Source, segment.Row0 + r);
                }
            }
            int columns = item.Columns, blocks = columns / BlockQuantizer.BlockSize;
            bool int8 = item.Int8;
            Parallel.For(0, item.Rows, () => new float[columns], (row, _, values) =>
            {
                (HostTensor tensor, int sourceRow) = sources[row];
                int rowBytes = columns * HostTensor.BytesPerElement(tensor.DataType);
                ReadOnlySpan<byte> stored = tensor.Data.Span.Slice(sourceRow * rowBytes, rowBytes);
                if (int8)
                {
                    HostTensor.Widen(tensor.DataType, stored, values);
                    BlockQuantizer.QuantizeRow(values,
                        image.Slice(e.Offset + (ulong)row * (ulong)columns, columns),
                        image.Slice(e.ScalesOffset + (ulong)row * (ulong)blocks * 2, blocks * 2));
                }
                else if (tensor.DataType == HostDataType.Float16)
                {
                    stored.CopyTo(image.Slice(e.Offset + (ulong)row * (ulong)columns * 2, columns * 2));
                }
                else
                {
                    HostTensor.Widen(tensor.DataType, stored, values);
                    TensorPrimitives.ConvertToHalf(values,
                        MemoryMarshal.Cast<byte, Half>(image.Slice(e.Offset + (ulong)row * (ulong)columns * 2, columns * 2)));
                }
                return values;
            }, _ => { });
        }
    }
}
