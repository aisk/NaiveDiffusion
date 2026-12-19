using System.Diagnostics;
using System.Reflection;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using Vortice.Dxc;

namespace DirectDiffusion.Kernels;

/// <summary>Compiles the embedded HLSL compute shaders with DXC at run
/// time and keeps the DXIL on disk, keyed by the compiler, the arguments
/// and the expanded source: a compile costs tens to hundreds of
/// milliseconds, a cached load well under one. Includes are expanded
/// here, each file once, so the cache key covers every line that went in.</summary>
internal static partial class ShaderCompiler
{
    private const string ResourcePrefix = "Kernels.";

    private static readonly object Gate = new();
    private static string? _compilerTag;

    /// <summary>Where compiled shaders are kept between runs. Null keeps
    /// nothing on disk.</summary>
    public static string? CacheDirectory { get; set; } = Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
        "DirectDiffusion", "shaders");

    /// <summary>Compile <paramref name="file"/>'s <c>main</c> for
    /// <paramref name="profile"/> with the given defines.</summary>
    public static byte[] Compile(string file, IReadOnlyList<KeyValuePair<string, string>> defines,
        string profile, bool sixteenBitTypes)
    {
        string source = Expand(file);
        List<string> arguments = Arguments(defines, profile, sixteenBitTypes);
        string? path = CachePath(arguments, source);
        if (path is not null && TryLoad(path) is byte[] cached)
        {
            return cached;
        }

        byte[] bytecode;
        lock (Gate)
        {
            using IDxcResult result = DxcCompiler.Compile(source, arguments.ToArray());
            if (result.GetStatus().Failure)
            {
                throw new InvalidOperationException(
                    $"{file} did not compile ({string.Join(" ", arguments)}): {result.GetErrors()}");
            }
            bytecode = result.GetObjectBytecodeArray();
        }

        if (path is not null)
        {
            try
            {
                Directory.CreateDirectory(Path.GetDirectoryName(path)!);
                string temporary = path + "." + Environment.ProcessId + ".tmp";
                File.WriteAllBytes(temporary, bytecode);
                File.Move(temporary, path, overwrite: true);
            }
            catch (IOException)
            {
                // Another process wrote the same entry; either copy is good.
            }
            catch (UnauthorizedAccessException)
            {
            }
        }
        return bytecode;
    }

    /// <summary>Drop a cached entry the driver refused, so the next
    /// compile writes it afresh.</summary>
    public static void Forget(string file, IReadOnlyList<KeyValuePair<string, string>> defines,
        string profile, bool sixteenBitTypes)
    {
        if (CachePath(Arguments(defines, profile, sixteenBitTypes), Expand(file)) is string path)
        {
            try
            {
                File.Delete(path);
            }
            catch (IOException)
            {
            }
        }
    }

    private static List<string> Arguments(IReadOnlyList<KeyValuePair<string, string>> defines,
        string profile, bool sixteenBitTypes)
    {
        var arguments = new List<string>
        {
            "-E", "main", "-T", profile, "-HV", "2021", "-O3", "-Qstrip_debug", "-Qstrip_reflect",
        };
        if (sixteenBitTypes)
        {
            arguments.Add("-enable-16bit-types");
        }
        foreach ((string name, string value) in defines.OrderBy(pair => pair.Key, StringComparer.Ordinal))
        {
            arguments.Add("-D");
            arguments.Add($"{name}={value}");
        }
        return arguments;
    }

    private static string? CachePath(List<string> arguments, string source) =>
        CacheDirectory is string directory ? Path.Combine(directory, Key(arguments, source) + ".dxil") : null;

    private static byte[]? TryLoad(string path)
    {
        try
        {
            if (!File.Exists(path))
            {
                return null;
            }
            byte[] bytes = File.ReadAllBytes(path);
            // A DXIL container: "DXBC", then its size at byte 24.
            if (bytes.Length >= 32 && bytes[0] == 'D' && bytes[1] == 'X' && bytes[2] == 'B' &&
                bytes[3] == 'C' && BitConverter.ToUInt32(bytes, 24) == bytes.Length)
            {
                return bytes;
            }
            File.Delete(path);
        }
        catch (IOException)
        {
        }
        catch (UnauthorizedAccessException)
        {
        }
        return null;
    }

    private static string Key(List<string> arguments, string source)
    {
        var text = new StringBuilder();
        text.Append(CompilerTag()).Append('\n');
        text.AppendJoin('\u0001', arguments).Append('\n');
        text.Append(source);
        byte[] hash = SHA256.HashData(Encoding.UTF8.GetBytes(text.ToString()));
        return Convert.ToHexString(hash, 0, 16).ToLowerInvariant();
    }

    /// <summary>What identifies the loaded compiler: dxcompiler.dll's
    /// size and time stamp, read once it is loaded.</summary>
    private static string CompilerTag()
    {
        if (_compilerTag is not null)
        {
            return _compilerTag;
        }
        // Loading the compiler is what makes the module show up.
        _ = DxcCompiler.Compiler;
        string tag = "dxc";
        foreach (ProcessModule module in Process.GetCurrentProcess().Modules)
        {
            if (string.Equals(module.ModuleName, "dxcompiler.dll", StringComparison.OrdinalIgnoreCase))
            {
                var info = new FileInfo(module.FileName);
                tag = $"dxc {info.Length} {info.LastWriteTimeUtc.Ticks}";
                break;
            }
        }
        return _compilerTag = tag;
    }

    [GeneratedRegex(@"^\s*#include\s+""([^""]+)""\s*$", RegexOptions.Multiline)]
    private static partial Regex IncludePattern();

    /// <summary>The file with its includes inlined, each once.</summary>
    public static string Expand(string file)
    {
        var seen = new HashSet<string>(StringComparer.Ordinal);
        return Expand(file, seen);
    }

    private static string Expand(string file, HashSet<string> seen)
    {
        if (!seen.Add(file))
        {
            return "";
        }
        string text = ReadSource(file);
        return IncludePattern().Replace(text, match =>
            Expand(match.Groups[1].Value, seen));
    }

    private static string ReadSource(string file)
    {
        Assembly assembly = typeof(ShaderCompiler).Assembly;
        using Stream? stream = assembly.GetManifestResourceStream(ResourcePrefix + file)
            ?? throw new FileNotFoundException($"no embedded shader {file}");
        using var reader = new StreamReader(stream, Encoding.UTF8);
        return reader.ReadToEnd();
    }
}
