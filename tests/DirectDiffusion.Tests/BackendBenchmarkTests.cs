using DirectDiffusion.Kernels;

namespace DirectDiffusion.Tests;

/// <summary>Which backend a measurement picks, and how measurements are kept
/// per adapter and driver: a store that cannot be read means measuring
/// again, never an error.</summary>
public class BackendBenchmarkTests
{
    private string _path = "";

    [SetUp]
    public void CreatePath() =>
        _path = Path.Combine(Path.GetTempPath(), $"backends-{Guid.NewGuid():N}", "backends.json");

    [TearDown]
    public void DeletePath()
    {
        string folder = Path.GetDirectoryName(_path)!;
        if (Directory.Exists(folder))
        {
            Directory.Delete(folder, recursive: true);
        }
    }

    [Test]
    public void TheFasterBlockWins()
    {
        // Faster products but slower attention: the products weigh more.
        var timings = new BackendTimings(0.004, 0.020, 0.008, 0.016);
        Assert.That(timings.KernelsFaster, Is.True);
        Assert.That(new BackendTimings(0.008, 0.016, 0.004, 0.020).KernelsFaster, Is.False);
    }

    [Test]
    public void ABlockWeighsTheProductsFiveTimesTheAttentionsFlops()
    {
        var timings = new BackendTimings(BackendTimings.GemmFlops / 1e13, 0, 1, 1);
        Assert.That(timings.KernelBlock, Is.EqualTo(5 * BackendTimings.AttentionFlops / 1e13).Within(1e-12));
    }

    [Test]
    public void RatesAreFlopsOverSeconds()
    {
        var timings = new BackendTimings(0.005, 0.02, 1, 1);
        Assert.That(timings.Rates.GemmFlopsPerSecond, Is.EqualTo(BackendTimings.GemmFlops / 0.005));
        Assert.That(timings.Rates.AttentionFlopsPerSecond, Is.EqualTo(BackendTimings.AttentionFlops / 0.02));
    }

    [Test]
    public void WhatIsSavedIsLoadedUnderItsKeyOnly()
    {
        var timings = new BackendTimings(0.004, 0.016, 0.007, 0.028);
        BackendBenchmark.Save(_path, "1002:73bf driver 1", timings);
        BackendBenchmark.Save(_path, "10de:2684 driver 2", new BackendTimings(1, 2, 3, 4));

        Assert.That(BackendBenchmark.Load(_path, "1002:73bf driver 1"), Is.EqualTo(timings));
        Assert.That(BackendBenchmark.Load(_path, "1002:73bf driver 3"), Is.Null);
    }

    [Test]
    public void ANewMeasurementReplacesTheOldOne()
    {
        BackendBenchmark.Save(_path, "key", new BackendTimings(1, 2, 3, 4));
        BackendBenchmark.Save(_path, "key", new BackendTimings(5, 6, 7, 8));
        Assert.That(BackendBenchmark.Load(_path, "key"), Is.EqualTo(new BackendTimings(5, 6, 7, 8)));
    }

    [Test]
    public void AnUnreadableStoreMeansMeasuringAgain()
    {
        Assert.That(BackendBenchmark.Load(_path, "key"), Is.Null);
        Assert.That(BackendBenchmark.Load(null, "key"), Is.Null);

        Directory.CreateDirectory(Path.GetDirectoryName(_path)!);
        File.WriteAllText(_path, "{ not json");
        Assert.That(BackendBenchmark.Load(_path, "key"), Is.Null);

        // A broken store is replaced by the next measurement.
        BackendBenchmark.Save(_path, "key", new BackendTimings(1, 2, 3, 4));
        Assert.That(BackendBenchmark.Load(_path, "key"), Is.EqualTo(new BackendTimings(1, 2, 3, 4)));
    }

    [Test]
    public void TimingsThatCannotBeTrueAreNotUsed()
    {
        BackendBenchmark.Save(_path, "zero", new BackendTimings(0, 1, 1, 1));
        BackendBenchmark.Save(_path, "nan", new BackendTimings(1, double.NaN, 1, 1));
        Assert.That(BackendBenchmark.Load(_path, "zero"), Is.Null);
        Assert.That(BackendBenchmark.Load(_path, "nan"), Is.Null);

        // Nor are they read, should a store hold some.
        Directory.CreateDirectory(Path.GetDirectoryName(_path)!);
        File.WriteAllText(_path,
            """{ "negative": { "KernelGemm": -1, "KernelAttention": 1, "DirectMLGemm": 1, "DirectMLAttention": 1 } }""");
        Assert.That(BackendBenchmark.Load(_path, "negative"), Is.Null);
    }

    [Test]
    public void ANullEntryIsMeasuredAgain()
    {
        Directory.CreateDirectory(Path.GetDirectoryName(_path)!);
        File.WriteAllText(_path, """{ "key": null }""");
        Assert.That(BackendBenchmark.Load(_path, "key"), Is.Null);
    }

    [Test]
    public void AStoreThatCannotBeWrittenDoesNotStopTheRun()
    {
        // The store's folder is a file: creating it fails.
        Directory.CreateDirectory(Path.GetDirectoryName(_path)!);
        string blocked = Path.Combine(Path.GetDirectoryName(_path)!, "file", "backends.json");
        File.WriteAllText(Path.GetDirectoryName(blocked)!, "");
        Assert.DoesNotThrow(() => BackendBenchmark.Save(blocked, "key", new BackendTimings(1, 2, 3, 4)));
        Assert.That(BackendBenchmark.Load(blocked, "key"), Is.Null);
    }

    [Test]
    public void NoPathKeepsNothing()
    {
        Assert.DoesNotThrow(() => BackendBenchmark.Save(null, "key", new BackendTimings(1, 2, 3, 4)));
    }
}
