using DirectDiffusion.Dml;
using DirectDiffusion.Kernels;

namespace DirectDiffusion.Cli;

/// <summary>Measure afresh which way of running the transformers is faster
/// here, keep it for the adapter and driver, and say what auto picks.</summary>
internal static class BenchmarkCommand
{
    public static int Run(DmlDevice device)
    {
        Console.WriteLine($"{device.AdapterName} ({device.AdapterKey})");
        if (!device.Kernels.Supported)
        {
            Console.WriteLine("this device cannot run the kernels; auto picks directml");
            return 0;
        }
        BackendTimings timings = BackendBenchmark.For(device, remeasure: true);
        Console.WriteLine(timings);
        Console.WriteLine($"auto picks {(timings.KernelsFaster ? "kernels" : "directml")} for the transformers");
        return 0;
    }
}
