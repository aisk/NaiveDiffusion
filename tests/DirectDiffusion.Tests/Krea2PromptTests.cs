using DirectDiffusion.Models.Krea2;
using DirectDiffusion.Tests.Fixtures;
using DirectDiffusion.Text.Qwen;

namespace DirectDiffusion.Tests;

/// <summary>Krea 2's chat template around a prompt, against the ids
/// ComfyUI's Krea2Tokenizer writes for the same prompts
/// (Fixtures/Krea2Tokens.json), and the rows dropped before the prompt as
/// Krea2TEModel drops them: past the second <c>&lt;|im_start|&gt;</c>, and past
/// <c>user</c> and a newline when those follow — which a prompt that starts
/// with a newline breaks, BPE joining the two newlines into one token.</summary>
public class Krea2PromptTests
{
    public sealed record Sample(string Prompt, int[] Ids, int Drop);

    private static IEnumerable<Sample> Samples() =>
        TokenFixture.Entries("Krea2Tokens.json").Select(entry => new Sample(
            entry.GetProperty("prompt").GetString()!,
            entry.GetProperty("ids").EnumerateArray().Select(id => id.GetInt32()).ToArray(),
            entry.GetProperty("drop").GetInt32()));

    private static readonly Qwen2Tokenizer Tokenizer = Qwen2Tokenizer.Shared;

    private static IEnumerable<TestCaseData> Prompts() => TokenFixture.Cases(Samples(), sample => sample.Prompt);

    [TestCaseSource(nameof(Prompts))]
    public void TheTemplateTokenizesAsComfyUiDoes(Sample sample)
    {
        (int[] ids, int drop) = Krea2Prompt.Tokenize(sample.Prompt, Tokenizer);
        Assert.That(ids, Is.EqualTo(sample.Ids), "ids");
        Assert.That(drop, Is.EqualTo(sample.Drop), "the rows before the prompt");
        Assert.That(Krea2Prompt.ContextRows(sample.Prompt, Tokenizer),
            Is.EqualTo(sample.Ids.Length - sample.Drop));
    }

    [Test]
    public void TheFixtureHasSeventeenPrompts() =>
        Assert.That(Samples().Count(), Is.EqualTo(17));

    [Test]
    public void TheDropStopsShortWhenThePromptStartsWithANewline()
    {
        (int[] plain, int plainDrop) = Krea2Prompt.Tokenize("a", Tokenizer);
        (int[] _, int newlineDrop) = Krea2Prompt.Tokenize("\na", Tokenizer);
        Assert.That(plain[plainDrop - 3], Is.EqualTo(Qwen2Tokenizer.ImStart));
        Assert.That(newlineDrop, Is.EqualTo(plainDrop - 3));
    }
}
