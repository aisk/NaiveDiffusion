using DirectDiffusion.Kernels;

namespace DirectDiffusion.Tests;

/// <summary>A view is the only range check between a kernel and the
/// buffer it reads, so a part outside it is refused however it is asked
/// for, unsigned wrap-around included.</summary>
public class GpuViewTests
{
    private static readonly GpuView View = new(null!, 256, 1024);

    [Test]
    public void APartInsideIsTheBufferAtTheSumOfTheOffsets()
    {
        GpuView part = View.Slice(64, 512);
        Assert.That(part.Offset, Is.EqualTo(320UL));
        Assert.That(part.Length, Is.EqualTo(512UL));
        Assert.That(View.From(1024).Length, Is.EqualTo(0UL));
    }

    [Test]
    public void APartPastTheEndIsRefused()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => View.Slice(512, 516));
        Assert.Throws<ArgumentOutOfRangeException>(() => View.Slice(2048, ulong.MaxValue - 1023));
        Assert.Throws<ArgumentOutOfRangeException>(() => View.From(1028));
        Assert.Throws<ArgumentOutOfRangeException>(() => View.From(-4));
    }

    [Test]
    public void APartOffTheDwordIsRefused() =>
        Assert.Throws<ArgumentOutOfRangeException>(() => View.Slice(2, 4));
}
