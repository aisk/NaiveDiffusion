using DirectDiffusion.Text;
using DirectDiffusion.Text.Qwen;

namespace DirectDiffusion.Models.Krea2;

/// <summary>How a prompt becomes Qwen3-VL's input for Krea 2: the chat
/// template the model was trained with — a system turn asking for the
/// image to be described, the prompt as the user turn, an open assistant
/// turn — tokenized with the chat markers as single tokens. The whole
/// template goes through the language model; the rows before the prompt —
/// the system turn and the user turn's opening — are then dropped, as
/// ComfyUI drops them: past the second <c>&lt;|im_start|&gt;</c>, and past
/// the <c>user</c> and newline after it when those are the next two tokens.
///
/// The prompt is text as written, less the backslashes A1111 prompts put
/// before brackets (<see cref="PromptTags.Unescape"/>): no weights in
/// brackets.</summary>
public static class Krea2Prompt
{
    private const string Template =
        "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, " +
        "text, spatial relationships of the objects and background:<|im_end|>\n" +
        "<|im_start|>user\n{0}<|im_end|>\n<|im_start|>assistant\n";

    private const int ImStart = 151644;
    private const int User = 872;
    private const int Newline = 198;

    /// <summary>The token ids of the whole template around
    /// <paramref name="prompt"/>, and how many of them lead up to the prompt.</summary>
    public static (int[] Ids, int Drop) Tokenize(string prompt, Qwen2Tokenizer tokenizer)
    {
        int[] ids = tokenizer.EncodeWithSpecials(string.Format(Template, PromptTags.Unescape(prompt))).ToArray();
        int drop = Array.FindAll(Enumerable.Range(0, ids.Length).ToArray(), i => ids[i] == ImStart)[1];
        if (ids.Length > drop + 3 && ids[drop + 1] == User && ids[drop + 2] == Newline)
        {
            drop += 3;
        }
        return (ids, drop);
    }

    /// <summary>How many context rows a prompt gives the transformer.</summary>
    public static int ContextRows(string prompt, Qwen2Tokenizer tokenizer)
    {
        (int[] ids, int drop) = Tokenize(prompt, tokenizer);
        return ids.Length - drop;
    }
}
