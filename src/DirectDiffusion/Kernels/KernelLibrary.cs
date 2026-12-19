using DirectDiffusion.Dml;
using Vortice.Direct3D12;

namespace DirectDiffusion.Kernels;

/// <summary>One compiled compute shader with its defines, ready to record.</summary>
internal sealed class ComputeKernel
{
    public required string Name { get; init; }
    public required ID3D12PipelineState Pipeline { get; init; }
}

/// <summary>The hand-written kernels of one device: the root signature they
/// all share — root constants, then root UAVs only, no descriptor heap —
/// and a pipeline per (shader, defines), compiled on first use.
///
/// HLSL side: <c>cbuffer Constants : register(b0)</c> of at most
/// <see cref="MaxConstants"/> dwords and <c>RWByteAddressBuffer</c> at
/// u0..u<see cref="MaxBuffers"/>−1. Read-only inputs are bound as UAVs too:
/// every buffer the pool hands out lives in UNORDERED_ACCESS, so a kernel
/// never needs a state transition.</summary>
internal sealed class KernelLibrary : IDisposable
{
    public const int MaxConstants = 16;
    public const int MaxBuffers = 12;

    private readonly DmlDevice _device;
    private readonly ID3D12RootSignature _rootSignature;
    private readonly Dictionary<string, ComputeKernel> _kernels = new(StringComparer.Ordinal);

    /// <summary>Whether this device runs the kernels at all: shader model 6.4
    /// (dot2add, dot4add), native 16-bit arithmetic, and waves of at least
    /// 32 lanes, which the norms' reductions are laid out for.</summary>
    public bool Supported { get; }

    /// <summary>How fast this device runs the products and the attention,
    /// once <see cref="BackendBenchmark"/> has measured it: what a dispatch's
    /// time is estimated from, to keep each submission short. Until then
    /// nothing is split.</summary>
    public KernelRates? Rates { get; set; }

    /// <summary>What <see cref="BackendBenchmark"/> measured on this device.</summary>
    public BackendTimings? Timings { get; set; }

    public KernelLibrary(DmlDevice device)
    {
        _device = device;
        ID3D12Device d3d = device.D3D12;
        ShaderModel model = d3d.CheckHighestShaderModel(ShaderModel.Model6_7);
        bool sixteenBit, waves;
        try
        {
            sixteenBit = d3d.Options4.Native16BitShaderOpsSupported;
            FeatureDataD3D12Options1 options1 = d3d.Options1;
            waves = options1.WaveOps && options1.WaveLaneCountMin >= 32;
        }
        catch (SharpGen.Runtime.SharpGenException)
        {
            sixteenBit = waves = false;
        }
        Supported = model >= ShaderModel.Model6_4 && sixteenBit && waves;

        var parameters = new RootParameter1[1 + MaxBuffers];
        parameters[0] = new RootParameter1(new RootConstants(0, 0, MaxConstants), ShaderVisibility.All);
        for (int i = 0; i < MaxBuffers; i++)
        {
            parameters[1 + i] = new RootParameter1(RootParameterType.UnorderedAccessView,
                new RootDescriptor1((uint)i, 0, RootDescriptorFlags.DataVolatile), ShaderVisibility.All);
        }
        _rootSignature = d3d.CreateRootSignature(
            new VersionedRootSignatureDescription(new RootSignatureDescription1(RootSignatureFlags.None, parameters)));
    }

    /// <summary>The kernel <paramref name="file"/> compiled with
    /// <paramref name="defines"/>.</summary>
    public ComputeKernel Get(string file, params (string Name, object Value)[] defines)
    {
        var pairs = defines
            .Select(define => new KeyValuePair<string, string>(define.Name,
                Convert.ToString(define.Value, System.Globalization.CultureInfo.InvariantCulture)!))
            .OrderBy(pair => pair.Key, StringComparer.Ordinal)
            .ToList();
        string name = file + "[" + string.Join(",", pairs.Select(pair => $"{pair.Key}={pair.Value}")) + "]";
        if (_kernels.TryGetValue(name, out ComputeKernel? kernel))
        {
            return kernel;
        }

        const string profile = "cs_6_4";
        ID3D12PipelineState pipeline;
        byte[] bytecode = ShaderCompiler.Compile(file, pairs, profile, sixteenBitTypes: true);
        try
        {
            pipeline = CreatePipeline(bytecode);
        }
        catch (SharpGen.Runtime.SharpGenException exception) when (exception.ResultCode == SharpGen.Runtime.Result.InvalidArg)
        {
            // A cached blob the driver will not take: compile it afresh.
            ShaderCompiler.Forget(file, pairs, profile, sixteenBitTypes: true);
            pipeline = CreatePipeline(ShaderCompiler.Compile(file, pairs, profile, sixteenBitTypes: true));
        }
        pipeline.Name = name;
        kernel = new ComputeKernel { Name = name, Pipeline = pipeline };
        _kernels[name] = kernel;
        return kernel;
    }

    private ID3D12PipelineState CreatePipeline(byte[] bytecode) =>
        _device.D3D12.CreateComputePipelineState(new ComputePipelineStateDescription
        {
            RootSignature = _rootSignature,
            ComputeShader = bytecode,
        });

    /// <summary>Record <paramref name="kernel"/> over a grid of groups, with
    /// its constants and buffers. Groups past 65535 in x are the caller's to
    /// fold into y.</summary>
    public void Dispatch(ComputeKernel kernel, uint groupsX, uint groupsY, uint groupsZ,
        ReadOnlySpan<uint> constants, ReadOnlySpan<GpuView> buffers)
    {
        if (constants.Length > MaxConstants || buffers.Length > MaxBuffers)
        {
            throw new ArgumentException($"{kernel.Name}: too many constants or buffers");
        }
        if (groupsX == 0 || groupsY == 0 || groupsZ == 0)
        {
            return;
        }
        if (groupsX > 65535 || groupsY > 65535 || groupsZ > 65535)
        {
            throw new ArgumentException($"{kernel.Name}: {groupsX}x{groupsY}x{groupsZ} groups is too many");
        }
        Span<ulong> addresses = stackalloc ulong[buffers.Length];
        for (int i = 0; i < buffers.Length; i++)
        {
            addresses[i] = buffers[i].Address;
            _device.AddResident(buffers[i].Resource);
        }
        _device.RecordKernel(_rootSignature, kernel.Pipeline, constants, addresses, groupsX, groupsY, groupsZ);
    }

    public void Dispose()
    {
        foreach (ComputeKernel kernel in _kernels.Values)
        {
            kernel.Pipeline.Dispose();
        }
        _kernels.Clear();
        _rootSignature.Dispose();
    }
}

/// <summary>A byte range of a buffer as a kernel binds it: root UAVs carry
/// an address and no size, so the range is checked here, not by the GPU.</summary>
internal readonly record struct GpuView(ID3D12Resource Resource, ulong Offset, ulong Length)
{
    public ulong Address => Resource.GPUVirtualAddress + Offset;

    public static GpuView Of(DeviceTensor tensor) => new(tensor.Buffer, 0, tensor.TotalBytes);

    public GpuView Slice(ulong offset, ulong length)
    {
        if (offset > Length || length > Length - offset || offset % 4 != 0)
        {
            throw new ArgumentOutOfRangeException(nameof(offset),
                $"{offset}+{length} does not fit a view of {Length} bytes");
        }
        return new GpuView(Resource, Offset + offset, length);
    }

    /// <summary>The view from <paramref name="offset"/> bytes on.</summary>
    public GpuView From(long offset) => offset >= 0 && (ulong)offset <= Length
        ? Slice((ulong)offset, Length - (ulong)offset)
        : throw new ArgumentOutOfRangeException(nameof(offset),
            $"{offset} is outside a view of {Length} bytes");
}
