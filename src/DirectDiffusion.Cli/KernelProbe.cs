using System.Diagnostics;
using DirectDiffusion.Dml;
using DirectDiffusion.Kernels;
using DirectDiffusion.Tensors;

namespace DirectDiffusion.Cli;

/// <summary>The hand-written kernels against a CPU reference on small
/// shapes that cross every tile edge, then timed at the shapes the
/// transformers run at 1024². No model is needed.</summary>
public static class KernelProbe
{
    public static int Run(DmlDevice device)
    {
        if (!device.Kernels.Supported)
        {
            Console.WriteLine("this device does not run the kernels (shader model 6.4 and 16-bit types)");
            return 1;
        }
        var ops = new KernelOps(device);
        bool ok = true;
        ok &= CheckGemms(ops);
        ok &= CheckAttention(ops);
        ok &= CheckNorms(ops);
        ok &= CheckSplit(ops);
        if (Environment.GetEnvironmentVariable("DD_PROBE_QUICK") is null)
        {
            TimeGemms(ops);
        }
        TimeAttention(ops);
        device.ReleasePooledBuffers();
        Console.WriteLine(ok ? "all checks passed" : "SOME CHECKS FAILED");
        return ok ? 0 : 1;
    }

    // --- Checks --------------------------------------------------------------

    private static float[] Random(Random random, int count, float scale = 1) =>
        Enumerable.Range(0, count).Select(_ => (float)(random.NextDouble() * 2 - 1) * scale).ToArray();

    private static float[] RoundToHalf(float[] values) => values.Select(v => (float)(Half)v).ToArray();

    private static double RelativeRms(float[] actual, double[] expected)
    {
        double error = 0, norm = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            double d = actual[i] - expected[i];
            error += d * d;
            norm += expected[i] * expected[i];
        }
        return Math.Sqrt(error / Math.Max(norm, 1e-30));
    }

    /// <summary>Each output of the checks, by name, while they run whole;
    /// compared bit for bit when they run again cut into parts.</summary>
    private static readonly Dictionary<string, float[]> Whole = new();
    private static bool _split;
    private static int _differing;

    /// <summary>The products and attentions again, as on a device slow
    /// enough that every dispatch is cut into parts of one tile with a
    /// submission between them: the bits must not change.</summary>
    private static bool CheckSplit(KernelOps ops)
    {
        KernelLibrary library = ops.Device.Kernels;
        Console.WriteLine("the same, cut into parts:");
        library.Rates = new KernelRates(1e6, 1e6);
        _split = true;
        _differing = 0;
        try
        {
            CheckGemms(ops);
            CheckAttention(ops);
        }
        finally
        {
            _split = false;
            library.Rates = null;
        }
        Console.WriteLine($"  {(_differing == 0 ? "ok  " : "FAIL")} cut into parts and submitted apart: " +
                          $"{_differing} of {Whole.Count} outputs differ from whole");
        return _differing == 0;
    }

    private static bool Report(string name, float[] actual, double[] expected, double tolerance)
    {
        if (_split)
        {
            if (!Whole[name].AsSpan().SequenceEqual(actual))
            {
                _differing++;
                Console.WriteLine($"  FAIL {name} differs when cut into parts");
            }
            return true;
        }
        Whole[name] = actual;
        double rms = RelativeRms(actual, expected);
        bool pass = rms <= tolerance && actual.All(float.IsFinite);
        Console.WriteLine($"  {(pass ? "ok  " : "FAIL")} {name}: rel rms {rms:0.0e+0} (limit {tolerance:0.0e+0})");
        return pass;
    }

    private static double Activate(Activation activation, double v) => activation switch
    {
        Activation.Silu => v / (1 + Math.Exp(-v)),
        Activation.GeluTanh => v / (1 + Math.Exp(-1.5957691216057308 * (v + 0.044715 * v * v * v))),
        Activation.GeluErf => 0.5 * v * (1 + Erf(v / Math.Sqrt(2))),
        Activation.Sigmoid => 1 / (1 + Math.Exp(-v)),
        _ => v,
    };

    private static double Erf(double x)
    {
        // Enough digits for a check: the series, then the continued
        // fraction's tail.
        double t = 1 / (1 + 0.5 * Math.Abs(x));
        double y = 1 - t * Math.Exp(-x * x - 1.26551223 + t * (1.00002368 + t * (0.37409196 +
            t * (0.09678418 + t * (-0.18628806 + t * (0.27886807 + t * (-1.13520398 +
            t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
        return x >= 0 ? y : -y;
    }

    private static bool CheckGemms(KernelOps ops)
    {
        if (!_split)
        {
            Console.WriteLine("gemm against the CPU:");
        }
        var random = new Random(3);
        bool ok = true;
        // M crosses the 128 tile and a 16-row edge; N crosses 64 and 128.
        const int m = 200, n = 160, k = 96;
        float[] x = Random(random, m * k);
        float[] w = RoundToHalf(Random(random, n * k, 0.2f));
        float[] gates = Random(random, 3 * n);
        float[] residual = Random(random, m * n);

        foreach (bool half in new[] { true, false })
        {
            foreach (bool int8 in new[] { false, true })
            {
                float[] effectiveX = half ? RoundToHalf(x) : x;
                float[] effectiveW = w;
                HostTensor wq = HostTensor.FromHalves(w.Select(v => (Half)v).ToArray(), n, k);
                HostTensor? scales = null;
                if (int8)
                {
                    (wq, scales) = BlockQuantizer.Quantize(wq, n);
                    sbyte[] q = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, sbyte>(wq.Data.Span).ToArray();
                    float[] s = scales.ToFloats();
                    effectiveW = new float[n * k];
                    for (int r = 0; r < n; r++)
                    {
                        for (int c = 0; c < k; c++)
                        {
                            effectiveW[r * k + c] = (float)(Half)(q[r * k + c] * s[r * (k / 32) + c / 32]);
                        }
                    }
                }
                double[] product = new double[m * n];
                for (int r = 0; r < m; r++)
                {
                    for (int c = 0; c < n; c++)
                    {
                        double sum = 0;
                        for (int i = 0; i < k; i++)
                        {
                            sum += (double)effectiveX[r * k + i] * effectiveW[c * k + i];
                        }
                        product[r * n + c] = sum;
                    }
                }
                // Half stores round the result; their error is one fp16 ulp.
                double tolerance = half ? 1e-3 : 1e-6;
                string label = $"{(half ? "fp16" : "fp32")}{(int8 ? " int8" : "")}";

                using DeviceTensor dx = ops.Upload(half
                    ? HostTensor.FromHalves(x.Select(v => (Half)v).ToArray(), m, k)
                    : HostTensor.FromFloats(x, m, k));
                using DeviceTensor dw = ops.Upload(wq);
                using DeviceTensor? ds = scales is null ? null : ops.Upload(scales);
                var weight = new KernelWeight(GpuView.Of(dw), ds is null ? default : GpuView.Of(ds), int8, n, k);
                HostDataType outType = half ? HostDataType.Float16 : HostDataType.Float32;

                if (half && int8)
                {
                    // W8A8: the activations quantized per run of 32 as the
                    // quantizer does, both sides at their exact values.
                    sbyte[] q = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, sbyte>(wq.Data.Span).ToArray();
                    float[] s = scales!.ToFloats();
                    var exact = new double[m * n];
                    var xq = new double[m * k];
                    for (int r = 0; r < m; r++)
                    {
                        for (int run = 0; run < k / 32; run++)
                        {
                            float largest = 0;
                            for (int i = 0; i < 32; i++)
                            {
                                largest = Math.Max(largest, Math.Abs(effectiveX[r * k + run * 32 + i]));
                            }
                            float scale = largest / 127f, inverse = largest > 0 ? 127f / largest : 0;
                            for (int i = 0; i < 32; i++)
                            {
                                xq[r * k + run * 32 + i] =
                                    Math.Round(effectiveX[r * k + run * 32 + i] * inverse, MidpointRounding.AwayFromZero) * scale;
                            }
                        }
                        for (int c = 0; c < n; c++)
                        {
                            double sum = 0;
                            for (int i = 0; i < k; i++)
                            {
                                sum += xq[r * k + i] * q[c * k + i] * (double)s[c * (k / 32) + i / 32];
                            }
                            exact[r * n + c] = sum;
                        }
                    }
                    using DeviceTensor dy = ops.Allocate(outType, m, n);
                    ops.Linear(GpuView.Of(dx), m, k, weight with { QuantizeActivations = true }, GpuView.Of(dy), n, half);
                    ops.Device.SubmitKernels("probe");
                    ok &= Report("fp16 w8a8 linear", dy.Download().ToFloats(), exact, tolerance);
                    ok &= Report("fp16 w8a8 linear (vs unquantized)", dy.Download().ToFloats(), product, 2e-2);
                }

                foreach (Activation activation in new[] { Activation.None, Activation.Silu, Activation.GeluTanh,
                             Activation.GeluErf, Activation.Sigmoid })
                {
                    if (activation != Activation.None && int8)
                    {
                        continue;
                    }
                    using DeviceTensor dy = ops.Allocate(outType, m, n);
                    int actColumn = activation == Activation.None ? 0 : 32;
                    ops.Linear(GpuView.Of(dx), m, k, weight, GpuView.Of(dy), n, half, activation, actColumn);
                    ops.Device.SubmitKernels("probe");
                    double[] expected = product.Select((v, i) => i % n >= actColumn
                        ? Activate(activation, half ? (float)(Half)v : v) : v).ToArray();
                    ok &= Report($"{label} linear {activation}", dy.Download().ToFloats(), expected, tolerance);
                }

                {
                    using DeviceTensor dy = ops.Upload(HostTensor.FromFloats(residual, m, n));
                    using DeviceTensor dg = ops.Upload(HostTensor.FromFloats(gates, 3 * n));
                    const int split = 150;
                    ops.Residual(GpuView.Of(dx), m, k, weight, GpuView.Of(dy), n, half,
                        new RowVectors(GpuView.Of(dg), 0, n, split, GpuView.Of(dg), 2 * n));
                    ops.Device.SubmitKernels("probe");
                    double[] expected = new double[m * n];
                    for (int r = 0; r < m; r++)
                    {
                        for (int c = 0; c < n; c++)
                        {
                            double gate = gates[(r < split ? 0 : n) + c] + gates[2 * n + c];
                            double y = half ? (float)(Half)product[r * n + c] : product[r * n + c];
                            expected[r * n + c] = residual[r * n + c] + gate * y;
                        }
                    }
                    ok &= Report($"{label} residual", dy.Download().ToFloats(), expected, tolerance);
                }

                {
                    // The first 128 rows of the weight: a block of 64 gate
                    // rows, then 64 up rows.
                    const int rows = 2 * KernelOps.SwiGluBlock, outputs = rows / 2;
                    var gateUp = new KernelWeight(GpuView.Of(dw).Slice(0, (ulong)(rows * k * (int8 ? 1 : 2))),
                        ds is null ? default : GpuView.Of(ds).Slice(0, (ulong)(rows * (k / 32) * 2)), int8, rows, k);
                    using DeviceTensor dy = ops.Allocate(outType, m, outputs);
                    ops.SwiGlu(GpuView.Of(dx), m, k, gateUp, GpuView.Of(dy), outputs, half);
                    ops.Device.SubmitKernels("probe");
                    double[] expected = new double[m * outputs];
                    for (int r = 0; r < m; r++)
                    {
                        for (int o = 0; o < outputs; o++)
                        {
                            double g = product[r * n + o], u = product[r * n + o + outputs];
                            if (half)
                            {
                                g = (float)(Half)g;
                                u = (float)(Half)u;
                            }
                            expected[r * outputs + o] = g / (1 + Math.Exp(-g)) * u;
                        }
                    }
                    ok &= Report($"{label} swiglu", dy.Download().ToFloats(), expected, 2 * tolerance);
                }
            }
        }
        return ok;
    }

    private static double[] ReferenceAttention(float[] q, int qStride, float[] k, int kStride, float[] v,
        int queries, int keys, int heads, int kvHeads, bool causal, int limit, float[]? gate, bool half)
    {
        const int d = 128;
        var output = new double[queries * heads * d];
        var scores = new double[keys];
        for (int h = 0; h < heads; h++)
        {
            int kh = h / (heads / kvHeads);
            for (int i = 0; i < queries; i++)
            {
                double peak = double.NegativeInfinity;
                for (int j = 0; j < keys; j++)
                {
                    if (j >= limit || (causal && j > i))
                    {
                        scores[j] = double.NegativeInfinity;
                        continue;
                    }
                    double sum = 0;
                    for (int f = 0; f < d; f++)
                    {
                        sum += (double)q[i * qStride + h * d + f] * k[j * kStride + kh * d + f];
                    }
                    scores[j] = sum / Math.Sqrt(d);
                    peak = Math.Max(peak, scores[j]);
                }
                double total = 0;
                for (int j = 0; j < keys; j++)
                {
                    scores[j] = double.IsNegativeInfinity(scores[j]) ? 0 : Math.Exp(scores[j] - peak);
                    total += scores[j];
                }
                for (int f = 0; f < d; f++)
                {
                    double sum = 0;
                    for (int j = 0; j < keys; j++)
                    {
                        sum += scores[j] * v[j * kStride + kh * d + f];
                    }
                    double value = sum / total;
                    if (gate is not null)
                    {
                        value = (half ? (float)(Half)value : value) * gate[i * heads * d + h * d + f];
                    }
                    output[i * heads * d + h * d + f] = value;
                }
            }
        }
        return output;
    }

    private static bool CheckAttention(KernelOps ops)
    {
        if (!_split)
        {
            Console.WriteLine("attention against the CPU:");
        }
        var random = new Random(11);
        bool ok = true;
        const int d = 128;
        var cases = new (string Name, int Queries, int Keys, int Heads, int KvHeads, bool Causal, int Limit, bool Gate)[]
        {
            ("plain", 100, 150, 2, 2, false, 150, false),
            ("key limit", 130, 150, 2, 2, false, 117, false),
            ("causal with limit", 90, 90, 2, 2, true, 70, false),
            ("grouped, gated", 70, 75, 4, 1, false, 75, true),
        };
        foreach (bool half in new[] { true, false })
        {
            foreach ((string name, int queries, int keys, int heads, int kvHeads, bool causal, int limit, bool gated) in cases)
            {
                int qWidth = heads * d, kWidth = kvHeads * d;
                // Scores of a few units: neither flat nor one-hot.
                float[] q = Random(random, queries * qWidth, 1.7f);
                float[] k = Random(random, keys * kWidth, 1.7f);
                float[] v = Random(random, keys * kWidth);
                float[] g = Random(random, queries * qWidth);
                if (half)
                {
                    q = RoundToHalf(q);
                    k = RoundToHalf(k);
                    v = RoundToHalf(v);
                    g = RoundToHalf(g);
                }
                double[] expected = ReferenceAttention(q, qWidth, k, kWidth, v, queries, keys, heads, kvHeads,
                    causal, limit, gated ? g : null, half);
                HostTensor Tensor(float[] values, params int[] shape) => half
                    ? HostTensor.FromHalves(values.Select(x => (Half)x).ToArray(), shape)
                    : HostTensor.FromFloats(values, shape);
                using DeviceTensor dq = ops.Upload(Tensor(q, queries, qWidth));
                using DeviceTensor dk = ops.Upload(Tensor(k, keys, kWidth));
                using DeviceTensor dv = ops.Upload(Tensor(v, keys, kWidth));
                using DeviceTensor dg = ops.Upload(Tensor(g, queries, qWidth));
                using DeviceTensor dl = ops.Upload(HostTensor.FromInt32(new[] { 5, limit + 3 }, 2));
                using DeviceTensor dout = ops.Allocate(half ? HostDataType.Float16 : HostDataType.Float32,
                    queries, qWidth);
                ops.Attention(GpuView.Of(dq), qWidth, GpuView.Of(dk), kWidth, GpuView.Of(dv), kWidth,
                    GpuView.Of(dout), qWidth, queries, keys, heads, kvHeads, half, causal,
                    limit < keys ? new KernelOps.KeyLimit(GpuView.Of(dl), 1, 3) : null,
                    gated ? (GpuView.Of(dg), qWidth, 0) : null);
                ops.Device.SubmitKernels("probe");
                // fp16 probabilities round to 2^-11 relative.
                ok &= Report($"{(half ? "fp16" : "fp32")} attention {name}", dout.Download().ToFloats(), expected,
                    half ? 2e-3 : 1e-6);
            }
        }
        return ok;
    }

    private static bool CheckNorms(KernelOps ops)
    {
        Console.WriteLine("norms against the CPU:");
        var random = new Random(13);
        bool ok = true;
        const int rows = 37, width = 512, split = 20;
        float[] x = Random(random, rows * width, 3);
        for (int i = 0; i < x.Length; i++)
        {
            x[i] += 0.5f;
        }
        float[] vectors = Random(random, 4 * width, 0.5f);
        float[] added = Random(random, 2 * width, 0.5f);
        float[] weight = Random(random, width);
        using DeviceTensor dx = ops.Upload(HostTensor.FromFloats(x, rows, width));
        using DeviceTensor dv = ops.Upload(HostTensor.FromFloats(vectors, 4 * width));
        using DeviceTensor da = ops.Upload(HostTensor.FromFloats(added, 2 * width));
        using DeviceTensor dw = ops.Upload(HostTensor.FromFloats(weight, width));
        foreach (bool half in new[] { true, false })
        {
            foreach (bool rms in new[] { false, true })
            {
                using DeviceTensor dy = ops.Allocate(half ? HostDataType.Float16 : HostDataType.Float32, rows, width);
                ops.Modulate(GpuView.Of(dx), rows, width, width, GpuView.Of(dy), width, half, 1e-6f,
                    new RowVectors(GpuView.Of(dv), 0, width, split, GpuView.Of(da), 0),
                    new RowVectors(GpuView.Of(dv), 2 * width, 3 * width, split, GpuView.Of(da), width),
                    rms ? GpuView.Of(dw) : null);
                ops.Device.SubmitKernels("probe");
                var expected = new double[rows * width];
                for (int r = 0; r < rows; r++)
                {
                    double mean = 0, squares = 0;
                    for (int c = 0; c < width; c++)
                    {
                        mean += x[r * width + c];
                        squares += (double)x[r * width + c] * x[r * width + c];
                    }
                    mean /= width;
                    double variance = squares / width - (rms ? 0 : mean * mean);
                    double inverse = 1 / Math.Sqrt(variance + 1e-6);
                    for (int c = 0; c < width; c++)
                    {
                        double n = rms ? x[r * width + c] * inverse * weight[c] : (x[r * width + c] - mean) * inverse;
                        double scale = vectors[(r < split ? 0 : width) + c] + added[c];
                        double shift = vectors[(r < split ? 2 * width : 3 * width) + c] + added[width + c];
                        expected[r * width + c] = n * (1 + scale) + shift;
                    }
                }
                ok &= Report($"{(half ? "fp16" : "fp32")} modulate {(rms ? "rms" : "layer")}", dy.Download().ToFloats(),
                    expected, half ? 1e-3 : 1e-6);
            }
        }

        // The narrowing rounds to nearest even, bit for bit as the CPU does
        // (a truncating conversion would pass the tolerances above).
        {
            var values = new float[4096];
            for (int i = 0; i < values.Length; i++)
            {
                // Halfway cases and their neighbours, then random values.
                values[i] = i < 1024
                    ? BitConverter.UInt32BitsToSingle(0x3F800000u + ((uint)i << 12) + (uint)(i % 3 - 1 + 0x1000))
                    : (float)(random.NextDouble() * 8 - 4);
            }
            using DeviceTensor source = ops.Upload(HostTensor.FromFloats(values, 1, values.Length));
            using DeviceTensor narrowed = ops.Allocate(HostDataType.Float16, 1, values.Length);
            ops.ToHalf(GpuView.Of(source), values.Length, GpuView.Of(narrowed), values.Length, 1, values.Length);
            ops.Device.SubmitKernels("probe");
            ReadOnlySpan<Half> gpu = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, Half>(narrowed.Download().Data.Span);
            int wrong = 0;
            for (int i = 0; i < values.Length; i++)
            {
                if (BitConverter.HalfToUInt16Bits(gpu[i]) != BitConverter.HalfToUInt16Bits((Half)values[i]))
                {
                    wrong++;
                }
            }
            Console.WriteLine($"  {(wrong == 0 ? "ok  " : "FAIL")} fp32 to fp16 rounds to nearest even: {wrong} of {values.Length} differ");
            ok &= wrong == 0;
        }

        // Head norm with rotary positions, a q|k stack of 3 + 2 heads.
        const int heads = 5, qHeads = 3, hw = heads * 128;
        float[] h = Random(random, rows * hw, 2);
        float[] nw = Random(random, 256);
        float[] angles = Random(random, rows * 64, 3);
        float[] cos = angles.Select(MathF.Cos).ToArray(), sin = angles.Select(MathF.Sin).ToArray();
        using DeviceTensor dnw = ops.Upload(HostTensor.FromFloats(nw, 256));
        using DeviceTensor dcos = ops.Upload(HostTensor.FromFloats(cos, rows, 64));
        using DeviceTensor dsin = ops.Upload(HostTensor.FromFloats(sin, rows, 64));
        foreach (bool half in new[] { true, false })
        {
            float[] input = half ? RoundToHalf(h) : h;
            using DeviceTensor dh = ops.Upload(half
                ? HostTensor.FromHalves(input.Select(v => (Half)v).ToArray(), rows, hw)
                : HostTensor.FromFloats(input, rows, hw));
            // Rows 2.. of the tables, to exercise the offset.
            int used = rows - 2;
            ops.HeadNorm(GpuView.Of(dh), half, hw, GpuView.Of(dh), half, hw, used, heads, qHeads, GpuView.Of(dnw), 1e-6f,
                (GpuView.Of(dcos), GpuView.Of(dsin), 2));
            ops.Device.SubmitKernels("probe");
            var expected = new double[rows * hw];
            Array.Copy(input.Select(v => (double)v).ToArray(), expected, expected.Length);
            for (int r = 0; r < used; r++)
            {
                for (int head = 0; head < heads; head++)
                {
                    int b = r * hw + head * 128;
                    double squares = 0;
                    for (int f = 0; f < 128; f++)
                    {
                        squares += (double)input[b + f] * input[b + f];
                    }
                    double inverse = 1 / Math.Sqrt(squares / 128 + 1e-6);
                    int w = head < qHeads ? 0 : 128;
                    for (int p = 0; p < 64; p++)
                    {
                        double lo = input[b + p] * inverse * nw[w + p];
                        double hi = input[b + p + 64] * inverse * nw[w + p + 64];
                        double c = cos[(r + 2) * 64 + p], sn = sin[(r + 2) * 64 + p];
                        expected[b + p] = lo * c - hi * sn;
                        expected[b + p + 64] = hi * c + lo * sn;
                    }
                }
            }
            ok &= Report($"{(half ? "fp16" : "fp32")} head norm + rope", dh.Download().ToFloats(), expected,
                half ? 2e-3 : 1e-6);
        }
        return ok;
    }

    private static void TimeAttention(KernelOps ops)
    {
        Console.WriteLine("attention at 1024² shapes, TFLOPS (4 * queries * keys * 128 * heads):");
        var shapes = new (string Name, int Tokens, int Heads, int KvHeads)[]
        {
            ("Anima self 4096 x 16 heads", 4096, 16, 16),
            ("Qwen-Image 4160 x 32 heads", 4160, 32, 32),
            ("Krea 2 4160 x 48/12 heads", 4160, 48, 12),
        };
        foreach ((string name, int tokens, int heads, int kvHeads) in shapes)
        {
            foreach (bool half in new[] { true, false })
            {
                HostDataType type = half ? HostDataType.Float16 : HostDataType.Float32;
                using DeviceTensor q = ops.Upload(half
                    ? HostTensor.FromHalves(new Half[tokens * heads * 128], tokens, heads * 128)
                    : HostTensor.FromFloats(new float[tokens * heads * 128], tokens, heads * 128));
                using DeviceTensor kv = ops.Allocate(type, tokens, kvHeads * 128);
                using DeviceTensor o = ops.Allocate(type, tokens, heads * 128);
                double ms = Time(ops.Device, () => ops.Attention(GpuView.Of(q), heads * 128, GpuView.Of(q), heads * 128,
                    GpuView.Of(q), heads * 128, GpuView.Of(o), heads * 128, tokens, tokens, heads, heads, half), 3);
                Console.WriteLine($"  {name} {(half ? "fp16" : "fp32")}: {ms:0.00} ms, " +
                                  $"{4.0 * tokens * tokens * 128 * heads / ms / 1e9:0.0} TFLOPS");
            }
            ops.Device.ReleasePooledBuffers();
        }
    }

    // --- Timing --------------------------------------------------------------

    private static double Time(DmlDevice device, Action record, int rounds)
    {
        record();
        device.SubmitKernels("warm up");
        var times = new List<double>();
        for (int repeat = 0; repeat < 3; repeat++)
        {
            for (int i = 0; i < rounds; i++)
            {
                record();
            }
            long start = Stopwatch.GetTimestamp();
            device.SubmitKernels("timing");
            times.Add(Stopwatch.GetElapsedTime(start).TotalMilliseconds / rounds);
        }
        times.Sort();
        return times[1];
    }

    private static void TimeGemms(KernelOps ops)
    {
        Console.WriteLine("gemm at 1024² shapes (rows 4160), TFLOPS:");
        var shapes = new (string Name, int N, int K)[]
        {
            ("Qwen-Image qkv 12288x4096", 12288, 4096),
            ("Qwen-Image gate_up 24576x4096", 24576, 4096),
            ("Qwen-Image down 4096x12288", 4096, 12288),
            ("Anima qkv 6144x2048", 6144, 2048),
            ("Krea 2 gate_up 32768x6144", 32768, 6144),
        };
        const int m = 4160;
        var random = new Random(5);
        foreach ((string name, int n, int k) in shapes)
        {
            foreach (bool half in new[] { true, false })
            {
                foreach (bool int8 in new[] { false, true })
                {
                    HostTensor wHost = HostTensor.FromHalves(
                        Enumerable.Range(0, n * k).Select(_ => (Half)(random.NextDouble() * 0.02 - 0.01)).ToArray(), n, k);
                    HostTensor? sHost = null;
                    if (int8)
                    {
                        (wHost, sHost) = BlockQuantizer.Quantize(wHost, n);
                    }
                    HostDataType type = half ? HostDataType.Float16 : HostDataType.Float32;
                    using DeviceTensor dx = ops.Allocate(type, m, k);
                    using DeviceTensor dw = ops.Upload(wHost);
                    using DeviceTensor? ds = sHost is null ? null : ops.Upload(sHost);
                    using DeviceTensor dy = ops.Allocate(type, m, n);
                    var weight = new KernelWeight(GpuView.Of(dw), ds is null ? default : GpuView.Of(ds), int8, n, k);
                    double ms = Time(ops.Device,
                        () => ops.Linear(GpuView.Of(dx), m, k, weight, GpuView.Of(dy), n, half), 5);
                    Console.WriteLine($"  {name} {(half ? "fp16" : "fp32")}{(int8 ? " int8" : "")}: " +
                                      $"{ms:0.00} ms, {2.0 * m * n * k / ms / 1e9:0.0} TFLOPS");
                    if (half && int8)
                    {
                        ms = Time(ops.Device, () => ops.Linear(GpuView.Of(dx), m, k,
                            weight with { QuantizeActivations = true }, GpuView.Of(dy), n, half), 5);
                        Console.WriteLine($"  {name} w8a8: {ms:0.00} ms, {2.0 * m * n * k / ms / 1e9:0.0} TFLOPS");
                    }
                }
            }
            ops.Device.ReleasePooledBuffers();
        }
    }
}
