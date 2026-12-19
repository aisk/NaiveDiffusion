using System.Diagnostics;
using System.Text.Json;
using System.Text.Json.Serialization;
using DirectDiffusion.Dml;
using DirectDiffusion.Graph;
using DirectDiffusion.Tensors;

namespace DirectDiffusion.Kernels;

/// <summary>Floating-point operations a second the kernels reach on a
/// device, in products and in attention at half precision.</summary>
internal sealed record KernelRates(double GemmFlopsPerSecond, double AttentionFlopsPerSecond);

/// <summary>Seconds one product and one attention of a fixed size take on a
/// device, with the hand-written kernels and with DirectML; which of the two
/// runs a transformer block faster follows from them.
///
/// The kernels are not the faster choice everywhere: DirectML reaches matrix
/// units through its drivers' metacommands, which a shader cannot.</summary>
public sealed record BackendTimings(double KernelGemm, double KernelAttention, double DirectMLGemm,
    double DirectMLAttention)
{
    internal const int Tokens = 4096;
    internal const int Width = 3072;
    internal const int Heads = 16;
    internal const int HeadSize = 128;

    internal static double GemmFlops => 2.0 * Tokens * Width * Width;
    internal static double AttentionFlops => 4.0 * Tokens * Tokens * HeadSize * Heads;

    /// <summary>A transformer block does about five times as many flops in
    /// its products as in its attention, at a megapixel.</summary>
    private const double ProductShare = 5;

    /// <summary>A block's time with the kernels, in seconds, estimated.</summary>
    [JsonIgnore]
    public double KernelBlock => Block(KernelGemm, KernelAttention);

    /// <summary>A block's time with DirectML, in seconds, estimated.</summary>
    [JsonIgnore]
    public double DirectMLBlock => Block(DirectMLGemm, DirectMLAttention);

    [JsonIgnore]
    public bool KernelsFaster => KernelBlock < DirectMLBlock;

    private static double Block(double gemm, double attention) =>
        gemm * ProductShare * AttentionFlops / GemmFlops + attention;

    internal KernelRates Rates => new(GemmFlops / KernelGemm, AttentionFlops / KernelAttention);

    public override string ToString() =>
        $"kernels {KernelBlock * 1000:0.0} ms a block (product {KernelGemm * 1000:0.00} ms, " +
        $"attention {KernelAttention * 1000:0.00} ms), directml {DirectMLBlock * 1000:0.0} ms " +
        $"(product {DirectMLGemm * 1000:0.00} ms, attention {DirectMLAttention * 1000:0.00} ms)";
}

/// <summary>Measures <see cref="BackendTimings"/> once per adapter and
/// driver, and keeps them on disk.</summary>
public static class BackendBenchmark
{
    /// <summary>Where measurements are kept between runs, keyed by
    /// <see cref="DmlDevice.AdapterKey"/> and <see cref="Revision"/>. Null
    /// keeps nothing on disk.</summary>
    public static string? StorePath { get; set; } = Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
        "DirectDiffusion", "backends.json");

    /// <summary>The timings of <paramref name="device"/>: measured on this
    /// device object already, kept on disk for its adapter and driver, or
    /// measured now — a few seconds — and kept. They also give the kernels
    /// the rates they keep each submission short by.</summary>
    public static BackendTimings For(DmlDevice device, bool remeasure = false)
    {
        string key = $"{device.AdapterKey}/{Revision}";
        KernelLibrary library = device.Kernels;
        if (!library.Supported)
        {
            throw new InvalidOperationException($"{device.AdapterName} cannot run the kernels");
        }
        if (!remeasure && library.Timings is BackendTimings known)
        {
            return known;
        }
        BackendTimings? timings = remeasure ? null : Load(StorePath, key);
        if (timings is null)
        {
            timings = Measure(device);
            device.Sample($"backend benchmark: {timings}");
            Save(StorePath, key, timings);
        }
        library.Timings = timings;
        library.Rates = timings.Rates;
        return timings;
    }

    /// <summary>Part of the key timings are kept under: raised whenever a
    /// change to the kernels or to what is measured makes the timings kept
    /// so far stale, so each adapter measures again once.</summary>
    internal const int Revision = 2;

    /// <summary>The timings kept at <paramref name="path"/> for
    /// <paramref name="key"/>; null when there are none or the file cannot
    /// be read, which only means measuring again.</summary>
    internal static BackendTimings? Load(string? path, string key)
    {
        Dictionary<string, BackendTimings>? all = ReadAll(path);
        return all is not null && all.TryGetValue(key, out BackendTimings? timings) && Valid(timings)
            ? timings
            : null;
    }

    /// <summary>Keep <paramref name="timings"/> for <paramref name="key"/>;
    /// timings that cannot be true are not kept. Failing to write only
    /// means measuring again next time, so it does not stop a run.</summary>
    internal static void Save(string? path, string key, BackendTimings timings)
    {
        if (path is null || !Valid(timings))
        {
            return;
        }
        Dictionary<string, BackendTimings> all = ReadAll(path) ?? new(StringComparer.Ordinal);
        all[key] = timings;
        // Per process: the app and the command line may measure at once.
        string temporary = $"{path}.{Environment.ProcessId}.tmp";
        try
        {
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            File.WriteAllText(temporary, JsonSerializer.Serialize(all, BackendTimingsJsonContext.Default.DictionaryStringBackendTimings));
            File.Move(temporary, path, overwrite: true);
        }
        catch (Exception exception) when (exception is IOException or UnauthorizedAccessException)
        {
            try
            {
                File.Delete(temporary);
            }
            catch (Exception cleanup) when (cleanup is IOException or UnauthorizedAccessException)
            {
            }
        }
    }

    private static Dictionary<string, BackendTimings>? ReadAll(string? path)
    {
        if (path is null || !File.Exists(path))
        {
            return null;
        }
        try
        {
            return JsonSerializer.Deserialize(File.ReadAllText(path), BackendTimingsJsonContext.Default.DictionaryStringBackendTimings);
        }
        catch (Exception exception) when (exception is JsonException or IOException or UnauthorizedAccessException)
        {
            return null;
        }
    }

    private static bool Valid(BackendTimings? timings) =>
        timings is not null && new[] { timings.KernelGemm, timings.KernelAttention, timings.DirectMLGemm, timings.DirectMLAttention }
            .All(seconds => double.IsFinite(seconds) && seconds > 0);

    private static BackendTimings Measure(DmlDevice device)
    {
        const int tokens = BackendTimings.Tokens, width = BackendTimings.Width;
        KernelLibrary library = device.Kernels;
        // Measured unsplit: the rates that split come from here.
        library.Rates = null;
        var random = new Random(1);
        HostTensor Data(params int[] shape)
        {
            var values = new float[shape.Aggregate(1, (product, extent) => product * extent)];
            for (int i = 0; i < values.Length; i++)
            {
                values[i] = (float)(random.NextDouble() - 0.5);
            }
            return HostTensor.FromFloats(values, shape).ConvertTo(HostDataType.Float16);
        }

        HostTensor weight = Data(width, width);
        var ops = new KernelOps(device);
        var tensors = new List<DeviceTensor>();
        DeviceTensor Upload(HostTensor tensor)
        {
            DeviceTensor uploaded = ops.Upload(tensor);
            tensors.Add(uploaded);
            return uploaded;
        }
        try
        {
            GpuView x = GpuView.Of(Upload(Data(1, 1, tokens, width)));
            GpuView w = GpuView.Of(Upload(weight));
            GpuView y = GpuView.Of(Upload(Data(tokens, width)));
            var kernelWeight = new KernelWeight(w, w, false, width, width);
            double kernelGemm = Time(() => ops.Linear(x, tokens, width, kernelWeight, y, width, half: true),
                () => device.SubmitKernels("benchmark"));

            int heads = BackendTimings.Heads, columns = heads * BackendTimings.HeadSize;
            GpuView[] qkv = Enumerable.Range(0, 3)
                .Select(_ => GpuView.Of(Upload(Data(1, 1, tokens, columns)))).ToArray();
            GpuView o = GpuView.Of(Upload(Data(tokens, columns)));
            double kernelAttention = Time(
                () => ops.Attention(qkv[0], columns, qkv[1], columns, qkv[2], columns, o, columns,
                    tokens, tokens, heads, heads, half: true),
                () => device.SubmitKernels("benchmark"));

            double directMLGemm;
            using (var model = new ModelBuilder(device, HostDataType.Float16))
            {
                DmlExpression input = model.Placeholder(new[] { 1, 1, tokens, width });
                model.Compile(new[] { Layers.Linear(model, input, weight) });
                DeviceTensor bound = tensors[0];
                directMLGemm = Time(() => Dispose(model.RunOnDevice(bound)), () => { });
            }

            double directMLAttention;
            using (var model = new ModelBuilder(device, HostDataType.Float16))
            {
                DmlExpression[] inputs = Enumerable.Range(0, 3)
                    .Select(_ => model.Placeholder(new[] { 1, 1, tokens, columns })).ToArray();
                model.Compile(new[]
                {
                    DmlOps.MultiheadAttention(inputs[0], inputs[1], inputs[2], heads,
                        1.0f / MathF.Sqrt(BackendTimings.HeadSize)),
                });
                DeviceTensor[] bound = tensors.Skip(3).Take(3).ToArray();
                directMLAttention = Time(() => Dispose(model.RunOnDevice(bound)), () => { });
            }

            return new BackendTimings(kernelGemm, kernelAttention, directMLGemm, directMLAttention);
        }
        finally
        {
            foreach (DeviceTensor tensor in tensors)
            {
                tensor.Dispose();
            }
            device.ReleasePooledBuffers();
        }
    }

    private static void Dispose(DeviceTensor[] tensors)
    {
        foreach (DeviceTensor tensor in tensors)
        {
            tensor.Dispose();
        }
    }

    /// <summary>Seconds one <paramref name="run"/> takes: once to warm up
    /// (compile, page in), once to size the rounds, then as many rounds as
    /// fit a fifth of a second (at most eight), recorded back to back and
    /// submitted with <paramref name="submit"/>.</summary>
    private static double Time(Action run, Action submit)
    {
        run();
        submit();
        long start = Stopwatch.GetTimestamp();
        run();
        submit();
        double once = Stopwatch.GetElapsedTime(start).TotalSeconds;
        int rounds = Math.Clamp((int)(0.2 / Math.Max(once, 1e-6)), 1, 8);
        start = Stopwatch.GetTimestamp();
        for (int round = 0; round < rounds; round++)
        {
            run();
        }
        submit();
        return Stopwatch.GetElapsedTime(start).TotalSeconds / rounds;
    }
}

/// <summary>The store's serialization, generated: a trimmed application has
/// no reflection-based serializer.</summary>
[JsonSourceGenerationOptions(WriteIndented = true)]
[JsonSerializable(typeof(Dictionary<string, BackendTimings>))]
internal sealed partial class BackendTimingsJsonContext : JsonSerializerContext;
