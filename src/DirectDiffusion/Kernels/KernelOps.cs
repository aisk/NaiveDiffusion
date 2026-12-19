using DirectDiffusion.Dml;

namespace DirectDiffusion.Kernels;

internal enum Activation
{
    None = 0,
    Silu = 1,
    GeluTanh = 2,
    GeluErf = 3,
    Sigmoid = 4,
}

/// <summary>A linear layer's weight as the kernels read it: [rows, columns]
/// row-major at fp16, or int8 with an fp16 scale per 32 columns of a row.</summary>
internal readonly record struct KernelWeight(GpuView Data, GpuView Scales, bool Int8, int Rows, int Columns,
    bool QuantizeActivations = false);

/// <summary>A per-column vector that a kernel reads for each row: the one
/// at float offset <see cref="First"/> of <see cref="Buffer"/> for rows below
/// <see cref="Split"/> and at <see cref="Second"/> from there on, plus, if
/// <see cref="Added"/> is set, the one at <see cref="AddedOffset"/> of it — a
/// modulation's scale, shift or gate.</summary>
internal readonly record struct RowVectors(GpuView Buffer, int First, int Second, int Split = int.MaxValue,
    GpuView? Added = null, int AddedOffset = 0)
{
    public static RowVectors Uniform(GpuView buffer, int offset, GpuView? added = null, int addedOffset = 0) =>
        new(buffer, offset, offset, int.MaxValue, added, addedOffset);

    /// <summary>Throw unless every vector of <paramref name="width"/>
    /// floats lies inside its buffer.</summary>
    public void Require(int width, string what)
    {
        KernelOps.Require(Buffer, ((ulong)Math.Max(First, Second) + (ulong)width) * 4, what);
        if (Added is GpuView added)
        {
            KernelOps.Require(added, ((ulong)AddedOffset + (ulong)width) * 4, what + " (added)");
        }
    }
}

/// <summary>The hand-written kernels as calls: each records one or more
/// dispatches into the device's open command list, with a UAV barrier
/// after, and checks its views against the shapes it was given.</summary>
internal sealed class KernelOps
{
    private readonly DmlDevice _device;
    private readonly KernelLibrary _library;

    public KernelOps(DmlDevice device)
    {
        _device = device;
        _library = device.Kernels;
    }

    public DmlDevice Device => _device;

    /// <summary>A host tensor copied into a pooled video-memory buffer.</summary>
    public DeviceTensor Upload(Tensors.HostTensor tensor)
    {
        var desc = DmlTensorDesc.Packed(DmlTensorDesc.ToDataType(tensor.DataType),
            tensor.Shape.Select(extent => checked((uint)extent)).ToArray());
        DeviceTensor result = _device.Rent(desc);
        try
        {
            _device.UploadToBuffer(result.Buffer, 0, tensor.Data.Span, firstUse: false);
        }
        catch
        {
            result.Dispose();
            throw;
        }
        return result;
    }

    /// <summary>A pooled video-memory tensor, its contents undefined.</summary>
    public DeviceTensor Allocate(Tensors.HostDataType type, params int[] shape) =>
        _device.Rent(DmlTensorDesc.Packed(DmlTensorDesc.ToDataType(type),
            shape.Select(extent => checked((uint)extent)).ToArray()));

    internal static void Require(GpuView view, ulong bytes, string what)
    {
        if (view.Length < bytes)
        {
            throw new ArgumentException($"{what}: a view of {view.Length} bytes, {bytes} needed");
        }
        if (view.Offset % 4 != 0)
        {
            throw new ArgumentException($"{what}: offset {view.Offset} is not 4-byte aligned");
        }
    }

    /// <summary>The rows of gate, then of up, that a SwiGLU weight
    /// alternates: half the tile's 128 columns, which one thread pairs.</summary>
    public const int SwiGluBlock = 64;

    private static uint Groups(int extent, int tile) => (uint)((extent + tile - 1) / tile);

    /// <summary>How much longer single precision takes than half, rounded up.</summary>
    private const double SingleCost = 2.0;

    /// <summary>The seconds <paramref name="flops"/> of products (or of
    /// attention) are estimated to take here; zero while unmeasured.</summary>
    private double Seconds(double flops, bool attention, bool half)
    {
        if (_library.Rates is not KernelRates rates)
        {
            return 0;
        }
        double rate = attention ? rates.AttentionFlopsPerSecond : rates.GemmFlopsPerSecond;
        return flops / rate * (half ? 1 : SingleCost);
    }

    /// <summary>The rows (or queries) of each part a dispatch of
    /// <paramref name="extent"/> estimated at <paramref name="seconds"/> is
    /// cut into — a multiple of <paramref name="tile"/> — so that no part
    /// takes more than half a submission's time.</summary>
    private int PartSize(int extent, int tile, double seconds)
    {
        double limit = _device.KernelSubmitSeconds / 2;
        if (seconds <= limit)
        {
            return extent;
        }
        int parts = (int)Math.Ceiling(seconds / limit);
        int size = (extent + parts - 1) / parts;
        return Math.Max(tile, (size + tile - 1) / tile * tile);
    }

    /// <summary>y = x · wᵀ over <paramref name="rows"/> rows, the result
    /// stored at the compute precision (<paramref name="half"/>), optionally
    /// through an activation from column <paramref name="actColumn"/> on.</summary>
    public void Linear(GpuView x, int rows, int lda, KernelWeight w, GpuView y, int ldy, bool half,
        Activation activation = Activation.None, int actColumn = 0, (GpuView Buffer, int Offset)? bias = null) =>
        Gemm(x, rows, lda, w, y, ldy, half, epilogue: 0, activation, actColumn, default, bias);

    /// <summary>y (fp32) += gate · (x · wᵀ): a residual stream's update.</summary>
    public void Residual(GpuView x, int rows, int lda, KernelWeight w, GpuView y, int ldy, bool half,
        RowVectors gate) =>
        Gemm(x, rows, lda, w, y, ldy, half, epilogue: 1, Activation.None, 0, gate, null);

    /// <summary>y [rows, w.Rows/2] = silu(gate) · up, w's rows interleaved
    /// in blocks of <see cref="SwiGluBlock"/> (<see cref="KernelWeightsBuilder.InterleaveSwiGlu"/>).</summary>
    public void SwiGlu(GpuView x, int rows, int lda, KernelWeight w, GpuView y, int ldy, bool half) =>
        Gemm(x, rows, lda, w, y, ldy, half, epilogue: 2, Activation.None, 0, default, null);

    private void Gemm(GpuView x, int rows, int lda, KernelWeight w, GpuView y, int ldy, bool half,
        int epilogue, Activation activation, int actColumn, RowVectors gate, (GpuView Buffer, int Offset)? bias)
    {
        int m = rows, n = w.Rows, k = w.Columns;
        if (k % 32 != 0 || lda % 8 != 0 || ldy % 2 != 0 || lda < k)
        {
            throw new ArgumentException($"a {m}x{n}x{k} product with lda {lda}, ldy {ldy} is not supported");
        }
        if (w.QuantizeActivations && w.Int8 && half)
        {
            using DeviceTensor quantized = Allocate(Tensors.HostDataType.Int8, m, k);
            using DeviceTensor runScales = Allocate(Tensors.HostDataType.Float32, m, k / 32);
            Quantize(x, lda, GpuView.Of(quantized), GpuView.Of(runScales), m, k);
            GemmCore(GpuView.Of(quantized), m, k, w, y, ldy, half, epilogue, activation, actColumn, gate, bias,
                GpuView.Of(runScales));
            return;
        }
        GemmCore(x, m, lda, w, y, ldy, half, epilogue, activation, actColumn, gate, bias, null);
    }

    /// <summary>Q (int8) and S (fp32 per 32 columns) from x at half
    /// precision, the activations of a W8A8 product.</summary>
    private void Quantize(GpuView x, int ldx, GpuView q, GpuView s, int rows, int columns)
    {
        Require(x, (ulong)(((long)(rows - 1) * ldx + columns) * 2), "x");
        if (ldx % 8 != 0)
        {
            throw new ArgumentException($"ldx {ldx} is not a multiple of 8");
        }
        ComputeKernel kernel = _library.Get("quantize.hlsl");
        (uint gx, uint gy) = Fold((int)(((long)rows * columns / 32 + 255) / 256));
        uint[] constants = { (uint)rows, (uint)columns, (uint)ldx, gx };
        GpuView[] buffers = { x, q, s };
        _library.Dispatch(kernel, gx, gy, 1, constants, buffers);
        _device.RecordUavBarrier();
    }

    private void GemmCore(GpuView x, int rows, int lda, KernelWeight w, GpuView y, int ldy, bool half,
        int epilogue, Activation activation, int actColumn, RowVectors gate, (GpuView Buffer, int Offset)? bias,
        GpuView? activationScales)
    {
        int m = rows, n = w.Rows, k = w.Columns;
        bool qa = activationScales is not null;
        int element = half ? 2 : 4;
        Require(x, (ulong)(((long)(m - 1) * lda + k) * (qa ? 1 : element)), "x");
        Require(w.Data, (ulong)n * (ulong)k * (w.Int8 ? 1UL : 2UL), "w");
        int outColumns = epilogue == 2 ? n / 2 : n;
        int outElement = epilogue == 1 ? 4 : element;
        Require(y, (ulong)(((long)(m - 1) * ldy + outColumns) * outElement), "y");
        if (w.Int8)
        {
            Require(w.Scales, (ulong)n * (ulong)(k / 32) * 2, "w scales");
        }
        if (activationScales is GpuView xs)
        {
            Require(xs, (ulong)m * (ulong)(k / 32) * 4, "x scales");
        }
        if (epilogue == 1)
        {
            gate.Require(n, "gate");
        }
        if (bias is (GpuView biasBuffer, int biasOffset))
        {
            Require(biasBuffer, ((ulong)biasOffset + (ulong)n) * 4, "bias");
        }
        if (epilogue == 2 && n % (2 * SwiGluBlock) != 0)
        {
            throw new ArgumentException($"a SwiGLU product needs a multiple of {2 * SwiGluBlock} rows");
        }

        // The large tile while it still gives the 60 compute units of the
        // card this was tuned on a few groups each; smaller ones below.
        int bm = 128, bn = 128;
        if ((long)Groups(m, 128) * Groups(n, 128) < 120)
        {
            bm = m <= 64 ? (m <= 16 ? 16 : 64) : 128;
            // SwiGLU pairs columns across the whole 128.
            bn = epilogue == 2 ? 128 : 64;
        }
        var defines = new List<(string, object)>
        {
            ("HALF", half ? 1 : 0), ("QW", w.Int8 ? 1 : 0), ("EPI", epilogue), ("BM", bm), ("BN", bn),
        };
        if (qa)
        {
            defines.Add(("QA", 1));
        }
        if (activation != Activation.None)
        {
            defines.Add(("ACT", (int)activation));
        }
        if (epilogue == 1 && gate.Added is not null)
        {
            defines.Add(("GADD", 1));
        }
        if (bias is not null)
        {
            defines.Add(("BIAS", 1));
        }
        ComputeKernel kernel = _library.Get("gemm.hlsl", defines.ToArray());

        GpuView scales = w.Int8 ? w.Scales : w.Data;
        GpuView g = epilogue == 1 ? gate.Buffer : y;
        GpuView g2 = epilogue == 1 && gate.Added is GpuView added ? added : g;
        double seconds = Seconds(2.0 * m * n * k, attention: false, half);
        int part = PartSize(m, bm, seconds);
        // Rows are independent, so a product cut into parts of rows gives
        // the same bits as one dispatch.
        for (int row0 = 0; row0 < m; row0 += part)
        {
            int rowsHere = Math.Min(part, m - row0);
            _device.BeforeKernelWork(seconds * rowsHere / m);
            int split = gate.Split == int.MaxValue ? int.MaxValue : Math.Max(0, gate.Split - row0);
            ReadOnlySpan<uint> constants = stackalloc uint[]
            {
                (uint)rowsHere, (uint)n, (uint)k, (uint)lda, (uint)ldy,
                (uint)split, (uint)gate.First, (uint)gate.Second,
                (uint)gate.AddedOffset, (uint)actColumn, (uint)(bias?.Offset ?? 0),
            };
            GpuView[] buffers =
            {
                x.From((long)row0 * lda * (qa ? 1 : element)), w.Data, scales,
                y.From((long)row0 * ldy * outElement), g, g2, bias?.Buffer ?? y,
                activationScales?.From((long)row0 * (k / 32) * 4) ?? y,
            };
            _library.Dispatch(kernel, Groups(n, bn), Groups(rowsHere, bm), 1, constants, buffers);
            _device.RecordUavBarrier();
        }
    }

    private static (uint X, uint Y) Fold(int groups) =>
        groups <= 65535 ? ((uint)groups, 1u) : (65535u, (uint)((groups + 65534) / 65535));

    /// <summary>y = norm(x) · (1 + scale) + shift per row of the fp32
    /// residual stream: LayerNorm without affine, or with
    /// <paramref name="rmsWeight"/> RMSNorm times that fp32 weight; y at the
    /// compute precision. The shift's vectors must use the scale's added
    /// buffer, if any.</summary>
    public void Modulate(GpuView x, int rows, int width, int ldx, GpuView y, int ldy, bool half, float epsilon,
        RowVectors scale, RowVectors? shift = null, GpuView? rmsWeight = null)
    {
        if (width % 256 != 0)
        {
            throw new ArgumentException($"a width of {width} is not a multiple of 256");
        }
        Require(x, (ulong)(((long)(rows - 1) * ldx + width) * 4), "x");
        Require(y, (ulong)(((long)(rows - 1) * ldy + width) * (half ? 2 : 4)), "y");
        scale.Require(width, "scale");
        shift?.Require(width, "shift");
        if (rmsWeight is GpuView weight)
        {
            Require(weight, (ulong)width * 4, "rms weight");
        }
        if (shift is RowVectors s && (s.Added is null) != (scale.Added is null) ||
            shift is RowVectors t && t.Split != scale.Split || !ReferenceEquals(shift?.Buffer.Resource ?? scale.Buffer.Resource, scale.Buffer.Resource))
        {
            throw new ArgumentException("the shift must come from the scale's buffers and split");
        }
        var defines = new List<(string, object)> { ("HALF", half ? 1 : 0), ("PER", width / 256) };
        if (rmsWeight is not null)
        {
            defines.Add(("RMS", 1));
        }
        if (shift is not null)
        {
            defines.Add(("SHIFT", 1));
        }
        if (scale.Added is not null)
        {
            defines.Add(("ADD", 1));
        }
        ComputeKernel kernel = _library.Get("modulate.hlsl", defines.ToArray());
        (uint gx, uint gy) = Fold(rows);
        uint[] constants =
        {
            (uint)rows, (uint)width, (uint)ldx, (uint)ldy, (uint)scale.Split,
            (uint)scale.First, (uint)scale.Second, (uint)(shift?.First ?? 0), (uint)(shift?.Second ?? 0),
            (uint)scale.AddedOffset, (uint)(shift?.AddedOffset ?? 0), BitConverter.SingleToUInt32Bits(epsilon), gx,
        };
        GpuView[] buffers =
        {
            x, rmsWeight ?? x, scale.Buffer, scale.Added ?? scale.Buffer, y,
        };
        _library.Dispatch(kernel, gx, gy, 1, constants, buffers);
        _device.RecordUavBarrier();
    }

    /// <summary>Per-head RMSNorm over heads of 128 with an fp32 weight —
    /// the first 128 weights for heads below <paramref name="qHeads"/>, the
    /// next 128 for the rest — then, with <paramref name="rope"/>, the
    /// rotate-half rotary positions from fp32 tables [rows, 64] starting at
    /// row <paramref name="ropeRow0"/>. In place when x and y are the same.</summary>
    public void HeadNorm(GpuView x, bool inHalf, int ldx, GpuView y, bool outHalf, int ldy, int rows, int heads,
        int qHeads, GpuView weights, float epsilon, (GpuView Cos, GpuView Sin, int Row0)? rope = null)
    {
        Require(x, (ulong)(((long)(rows - 1) * ldx + heads * 128) * (inHalf ? 2 : 4)), "x");
        Require(y, (ulong)(((long)(rows - 1) * ldy + heads * 128) * (outHalf ? 2 : 4)), "y");
        if (rows > 65535)
        {
            throw new ArgumentException($"{rows} rows is too many for one head-norm dispatch");
        }
        Require(weights, (qHeads < heads ? 256UL : 128UL) * 4, "norm weights");
        if (rope is (GpuView cos, GpuView sin, int row0))
        {
            ulong table = ((ulong)row0 + (ulong)rows) * 64 * 4;
            Require(cos, table, "cos");
            Require(sin, table, "sin");
        }
        var defines = new List<(string, object)> { ("INHALF", inHalf ? 1 : 0), ("OUTHALF", outHalf ? 1 : 0) };
        if (rope is not null)
        {
            defines.Add(("ROPE", 1));
        }
        ComputeKernel kernel = _library.Get("headnorm.hlsl", defines.ToArray());
        uint[] constants =
        {
            (uint)rows, (uint)ldx, (uint)ldy, (uint)qHeads, (uint)(rope?.Row0 ?? 0),
            BitConverter.SingleToUInt32Bits(epsilon),
        };
        GpuView[] buffers = { x, weights, rope?.Cos ?? weights, rope?.Sin ?? weights, y };
        _library.Dispatch(kernel, (uint)heads, (uint)rows, 1, constants, buffers);
        _device.RecordUavBarrier();
    }

    /// <summary>fp32 [rows, columns] to fp16, each at its row stride.</summary>
    public void ToHalf(GpuView x, int ldx, GpuView y, int ldy, int rows, int columns)
    {
        if (columns % 2 != 0)
        {
            throw new ArgumentException("an odd number of columns");
        }
        Require(x, (ulong)(((long)(rows - 1) * ldx + columns) * 4), "x");
        Require(y, (ulong)(((long)(rows - 1) * ldy + columns) * 2), "y");
        ComputeKernel kernel = _library.Get("convert.hlsl");
        (uint gx, uint gy) = Fold((int)(((long)rows * columns / 2 + 255) / 256));
        uint[] constants = { (uint)rows, (uint)columns, (uint)ldx, (uint)ldy, gx };
        GpuView[] buffers = { x, y };
        _library.Dispatch(kernel, gx, gy, 1, constants, buffers);
        _device.RecordUavBarrier();
    }

    /// <summary>Where an attention's key limit comes from: the int32 at
    /// element <see cref="Index"/> of <see cref="Buffer"/> less
    /// <see cref="Bias"/>.</summary>
    public readonly record struct KeyLimit(GpuView Buffer, int Index, int Bias);

    /// <summary>softmax(q kᵀ / √128) v over heads of 128 features: query
    /// head h reads key head h / (heads / kvHeads). Strides are in
    /// elements; with <paramref name="causal"/> query i reads keys up to i;
    /// with <paramref name="limit"/> none at or past it; with
    /// <paramref name="gate"/> the output is multiplied by that tensor's
    /// matching features (row stride, column offset).</summary>
    public void Attention(GpuView q, int qStride, GpuView k, int kStride, GpuView v, int vStride,
        GpuView o, int oStride, int queries, int keys, int heads, int kvHeads, bool half,
        bool causal = false, KeyLimit? limit = null, (GpuView Buffer, int Stride, int Column)? gate = null)
    {
        const int headSize = 128;
        if (heads % kvHeads != 0)
        {
            throw new ArgumentException($"{heads} heads do not group over {kvHeads}");
        }
        int element = half ? 2 : 4;
        Require(q, (ulong)(((long)(queries - 1) * qStride + heads * headSize) * element), "q");
        Require(k, (ulong)(((long)(keys - 1) * kStride + kvHeads * headSize) * element), "k");
        Require(v, (ulong)(((long)(keys - 1) * vStride + kvHeads * headSize) * element), "v");
        Require(o, (ulong)(((long)(queries - 1) * oStride + heads * headSize) * element), "o");
        if (limit is KeyLimit keyLimit)
        {
            Require(keyLimit.Buffer, ((ulong)keyLimit.Index + 1) * 4, "key limit");
        }
        if (gate is (GpuView gateBuffer, int gateStride, int gateColumn))
        {
            Require(gateBuffer, (ulong)(((long)(queries - 1) * gateStride + gateColumn + heads * headSize) * element), "gate");
        }
        if (q.Offset % 16 != 0 || k.Offset % 16 != 0 || v.Offset % 16 != 0 ||
            qStride % 8 != 0 || kStride % 8 != 0 || vStride % 8 != 0)
        {
            throw new ArgumentException("attention reads 16-byte rows: offsets and strides must align");
        }
        var defines = new List<(string, object)> { ("HALF", half ? 1 : 0) };
        if (causal)
        {
            defines.Add(("CAUSAL", 1));
        }
        if (limit is not null)
        {
            defines.Add(("USELIMIT", 1));
        }
        if (gate is not null)
        {
            defines.Add(("GATE", 1));
        }
        ComputeKernel kernel = _library.Get("attention.hlsl", defines.ToArray());
        int blockQueries = half ? 64 : 32;
        double seconds = Seconds(4.0 * queries * keys * headSize * heads, attention: true, half);
        int part = PartSize(queries, blockQueries, seconds);
        GpuView[] buffers = { q, k, v, o, limit?.Buffer ?? q, gate?.Buffer ?? q };
        // Each query is computed on its own, so parts of the queries give
        // the same bits as one dispatch.
        for (int query0 = 0; query0 < queries; query0 += part)
        {
            int queriesHere = Math.Min(part, queries - query0);
            _device.BeforeKernelWork(seconds * queriesHere / queries);
            uint[] constants =
            {
                (uint)queries, (uint)keys, (uint)qStride, (uint)kStride, (uint)vStride, (uint)oStride,
                (uint)(heads / kvHeads), (uint)(limit?.Index ?? 0), (uint)(limit?.Bias ?? 0),
                (uint)(gate?.Stride ?? 0), (uint)(gate?.Column ?? 0), (uint)query0,
            };
            _library.Dispatch(kernel, Groups(queriesHere, blockQueries), (uint)heads, 1, constants, buffers);
            _device.RecordUavBarrier();
        }
    }
}
