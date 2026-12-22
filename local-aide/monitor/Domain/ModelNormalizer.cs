using System;
using System.Linq;
using System.Text.RegularExpressions;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Domain;

public static class ModelNormalizer
{
    private static readonly string[] ProviderPrefixes =
    {
        "openrouter/", "anthropic/", "openai/", "google/",
        "vertex_ai/", "bedrock/", "xai/", "deepseek/", "qwen/", "models/"
    };

    private static readonly Regex ClaudeTierFirstRx = new(
        @"^claude-(opus|sonnet|haiku)-(\d+)(?:[-.](\d+))?(.*)$",
        RegexOptions.IgnoreCase | RegexOptions.Compiled);

    private static readonly Regex ClaudeVersionFirstRx = new(
        @"^claude-(\d+)(?:[-.](\d+))?-(opus|sonnet|haiku)(.*)$",
        RegexOptions.IgnoreCase | RegexOptions.Compiled);

    public static AiTool HarnessIdToAiTool(string? harnessId)
    {
        string id = (harnessId ?? string.Empty).Trim().ToLowerInvariant();
        return id switch
        {
            "local-aide" or "localaide" or "oflo" => AiTool.LocalAide,
            "antigravity" or "ag" => AiTool.Antigravity,
            "cursor" or "cr" => AiTool.Cursor,
            "grok" or "grok-cli" or "grokcli" => AiTool.GrokCli,
            "gemini-cli" or "geminicli" or "gm" => AiTool.GeminiCli,
            "claude" or "claude-code" or "claudecode" or "cc" => AiTool.ClaudeCode,
            "codex" or "codex-cli" or "codexcli" or "cx" => AiTool.CodexCli,
            "vscode" or "vs-code" or "code" or "vs" => AiTool.VsCode,
            "windsurf" or "ws" => AiTool.Windsurf,
            "cline" or "cl" => AiTool.Cline,
            "opencode" or "open-code" or "oc" => AiTool.OpenCode,
            "roocode" or "roo-code" or "roo" or "rc" => AiTool.RooCode,
            "continue" or "cn" => AiTool.Continue,
            "aider" or "ad" => AiTool.Aider,
            "zed" or "zd" => AiTool.Zed,
            "kilocode" or "kilo-code" or "kilo" or "kc" => AiTool.KiloCode,
            _ => AiTool.Antigravity
        };
    }

    public static string AiToolToHarnessId(AiTool tool) => tool switch
    {
        AiTool.LocalAide => "local-aide",
        AiTool.Antigravity => "antigravity",
        AiTool.Cursor => "cursor",
        AiTool.GrokCli => "grok-cli",
        AiTool.GeminiCli => "gemini-cli",
        AiTool.ClaudeCode => "claude",
        AiTool.CodexCli => "codex",
        AiTool.VsCode => "vscode",
        AiTool.Windsurf => "windsurf",
        AiTool.Cline => "cline",
        AiTool.OpenCode => "opencode",
        AiTool.RooCode => "roocode",
        AiTool.Continue => "continue",
        AiTool.Aider => "aider",
        AiTool.Zed => "zed",
        AiTool.KiloCode => "kilocode",
        _ => tool.ToString().ToLowerInvariant()
    };

    public static (ModelFamily Family, string CanonicalName) Normalize(string? rawModelId, AiTool tool)
    {
        string raw = (rawModelId ?? string.Empty).Trim();
        string lower = raw.ToLowerInvariant();

        if (string.IsNullOrEmpty(lower) || lower == "unknown" || lower == "<synthetic>")
        {
            return tool switch
            {
                AiTool.LocalAide => (ModelFamily.QwenLocal, "Qwen4 35B-A3B (Local)"),
                AiTool.ClaudeCode => (ModelFamily.Claude, "Claude"),
                AiTool.CodexCli => (ModelFamily.OpenAi, "OpenAI Codex"),
                AiTool.Cursor => (ModelFamily.Other, "Cursor Composer"),
                AiTool.GrokCli => (ModelFamily.Grok, "Grok"),
                AiTool.Antigravity => (ModelFamily.Gemini, "Antigravity Model"),
                AiTool.GeminiCli => (ModelFamily.Gemini, "Gemini"),
                AiTool.VsCode => (ModelFamily.Other, "VS Code Copilot"),
                AiTool.Windsurf => (ModelFamily.Other, "Windsurf Cascade"),
                AiTool.Cline => (ModelFamily.Other, "Cline"),
                AiTool.OpenCode => (ModelFamily.Other, "OpenCode"),
                AiTool.RooCode => (ModelFamily.Other, "Roo Code"),
                AiTool.Continue => (ModelFamily.Other, "Continue"),
                AiTool.Aider => (ModelFamily.Other, "Aider"),
                AiTool.Zed => (ModelFamily.Other, "Zed Assistant"),
                AiTool.KiloCode => (ModelFamily.Other, "Kilo Code"),
                _ => (ModelFamily.Other, "Unknown Model")
            };
        }

        string stripped = StripProviderPrefixes(lower);

        if (stripped == "zero-llm-parser" || stripped == "ast-parser")
            return (ModelFamily.QwenLocal, "Zero-LLM Parser (Local)");

        bool isLocalOllamaTag = tool == AiTool.LocalAide
            || stripped.StartsWith("qwen4", StringComparison.Ordinal)
            || stripped.Contains(":iq4", StringComparison.Ordinal)
            || stripped.Contains(":q4", StringComparison.Ordinal)
            || stripped.Contains(":q8", StringComparison.Ordinal)
            || (stripped.StartsWith("qwen3", StringComparison.Ordinal)
                && !stripped.Contains("plus", StringComparison.Ordinal)
                && !stripped.Contains("max", StringComparison.Ordinal)
                && !stripped.Contains("turbo", StringComparison.Ordinal))
            || (stripped.StartsWith("qwen2.5", StringComparison.Ordinal) && stripped.Contains(':', StringComparison.Ordinal))
            || stripped.Contains("local", StringComparison.Ordinal);

        if (isLocalOllamaTag)
        {
            string display = stripped.Contains("qwen4-35b", StringComparison.Ordinal) ? "Qwen4 35B-A3B (Local)"
                : stripped.StartsWith("qwen3:8b", StringComparison.Ordinal) ? "Qwen3 8B (Local)"
                : raw.EndsWith("(Local)", StringComparison.OrdinalIgnoreCase) ? raw : raw + " (Local)";
            return (ModelFamily.QwenLocal, display);
        }

        if (stripped.StartsWith("claude", StringComparison.Ordinal))
        {
            return (ModelFamily.Claude, NormalizeClaudeName(stripped, raw));
        }

        if (stripped.StartsWith("gpt-", StringComparison.Ordinal)
            || stripped.StartsWith("chatgpt-", StringComparison.Ordinal)
            || stripped.StartsWith("o1", StringComparison.Ordinal)
            || stripped.StartsWith("o3", StringComparison.Ordinal)
            || stripped.StartsWith("o4", StringComparison.Ordinal)
            || stripped.StartsWith("o5", StringComparison.Ordinal)
            || stripped.StartsWith("codex", StringComparison.Ordinal))
        {
            return (ModelFamily.OpenAi, NormalizeOpenAiName(stripped));
        }

        if (stripped.StartsWith("gemini", StringComparison.Ordinal))
        {
            string cleaned = StripDateSuffix(stripped);
            string name = cleaned switch
            {
                "gemini-4-neon-xhigh" => "Gemini 4 Neon (xHigh)",
                "gemini-4-neon-high" => "Gemini 4 Neon (High)",
                "gemini-4-neon-medium" => "Gemini 4 Neon (Medium)",
                "gemini-4-neon-low" => "Gemini 4 Neon (Low)",
                "gemini-helium-xhigh" or "gemini-4-helium-xhigh" => "Gemini Helium (xHigh)",
                "gemini-helium-high" or "gemini-4-helium-high" => "Gemini Helium (High)",
                "gemini-helium-medium" or "gemini-4-helium-medium" => "Gemini Helium (Medium)",
                "gemini-helium-low" or "gemini-4-helium-low" => "Gemini Helium (Low)",
                "gemini-4-hydrogen-tiered-xhigh" => "Gemini 4 Hydrogen Tiered (xHigh)",
                "gemini-4-hydrogen-tiered-high" => "Gemini 4 Hydrogen Tiered (High)",
                "gemini-4-hydrogen-high" => "Gemini 4 Hydrogen (High)",
                "gemini-4-hydrogen-medium" => "Gemini 4 Hydrogen (Medium)",
                "gemini-4-hydrogen-low" => "Gemini 4 Hydrogen (Low)",
                "gemini-4-carbon-high" => "Gemini 4 Carbon (High)",
                "gemini-4-carbon-medium" => "Gemini 4 Carbon (Medium)",
                _ when cleaned.StartsWith("gemini-4-neon", StringComparison.Ordinal) => "Gemini 4 Neon",
                _ when cleaned.StartsWith("gemini-helium", StringComparison.Ordinal) || cleaned.StartsWith("gemini-4-helium", StringComparison.Ordinal) => "Gemini Helium",
                _ when cleaned.StartsWith("gemini-4-hydrogen", StringComparison.Ordinal) => "Gemini 4 Hydrogen",
                _ when cleaned.StartsWith("gemini-4-carbon", StringComparison.Ordinal) => "Gemini 4 Carbon",
                _ when cleaned.StartsWith("gemini-3-pro", StringComparison.Ordinal) => "Gemini 3 Pro",
                _ when cleaned.StartsWith("gemini-3-flash", StringComparison.Ordinal) => "Gemini 3 Flash",
                _ when cleaned.StartsWith("gemini-2.5-pro", StringComparison.Ordinal) => "Gemini 2.5 Pro",
                _ when cleaned.StartsWith("gemini-2.5-flash-lite", StringComparison.Ordinal) => "Gemini 2.5 Flash Lite",
                _ when cleaned.StartsWith("gemini-2.5-flash", StringComparison.Ordinal) => "Gemini 2.5 Flash",
                _ when cleaned.StartsWith("gemini-2.0-flash", StringComparison.Ordinal) => "Gemini 2.0 Flash",
                _ => FormatSlug(cleaned)
            };
            return (ModelFamily.Gemini, name);
        }

        if (stripped.StartsWith("grok", StringComparison.Ordinal))
        {
            string cleaned = StripDateSuffix(stripped);
            string name = cleaned switch
            {
                "grok-4.7-xhigh" => "Grok 4.7 (xHigh)",
                "grok-4.7-build" => "Grok 4.7 Build",
                "grok-4.7" => "Grok 4.7",
                "grok-4.6-build" => "Grok 4.6 Build",
                "grok-4.6" => "Grok 4.6",
                _ when cleaned.StartsWith("grok-3-mini", StringComparison.Ordinal) => "Grok 3 Mini",
                _ when cleaned.StartsWith("grok-code-fast", StringComparison.Ordinal) => FormatSlug(cleaned),
                _ when cleaned.StartsWith("grok-code", StringComparison.Ordinal) => "Grok Code",
                _ => FormatSlug(cleaned)
            };
            return (ModelFamily.Grok, name);
        }

        if (stripped.StartsWith("deepseek", StringComparison.Ordinal))
        {
            string cleaned = StripDateSuffix(stripped);
            string name = cleaned switch
            {
                "deepseek-r1" => "DeepSeek R1",
                "deepseek-v3" => "DeepSeek V3",
                "deepseek-reasoner" => "DeepSeek Reasoner",
                "deepseek-chat" => "DeepSeek Chat",
                _ => FormatSlug(cleaned).Replace("Deepseek", "DeepSeek", StringComparison.Ordinal)
            };
            return (ModelFamily.DeepSeek, name);
        }

        if (stripped.StartsWith("qwen", StringComparison.Ordinal))
            return (ModelFamily.Other, FormatSlug(StripDateSuffix(stripped)));

        return (ModelFamily.Other, FormatSlug(StripDateSuffix(stripped)));
    }

    public static string HarnessDisplayName(string? harnessId, AiTool fallbackTool = AiTool.Antigravity)
    {
        string id = (harnessId ?? string.Empty).Trim().ToLowerInvariant();
        if (string.IsNullOrEmpty(id)) return ToolDisplayName(fallbackTool);
        return id switch
        {
            "local-aide" or "localaide" => "Local-Aide",
            "antigravity" => "Antigravity",
            "cursor" => "Cursor",
            "claude" or "claude-code" or "claudecode" => "Claude Code",
            "codex" or "codex-cli" or "codexcli" => "Codex CLI",
            "vscode" or "vs-code" => "VS Code",
            "windsurf" => "Windsurf",
            "cline" => "Cline",
            "opencode" or "open-code" => "OpenCode",
            "roocode" or "roo-code" => "Roo Code",
            "continue" => "Continue",
            "aider" => "Aider",
            "zed" => "Zed",
            "gemini-cli" => "Gemini CLI",
            "kilocode" or "kilo-code" => "Kilo Code",
            "grok-cli" => "Grok CLI",
            _ => FormatSlug(id)
        };
    }

    public static string ToolDisplayName(AiTool tool) => tool switch
    {
        AiTool.LocalAide => "Local-Aide",
        AiTool.Antigravity => "Antigravity",
        AiTool.Cursor => "Cursor",
        AiTool.GrokCli => "Grok CLI",
        AiTool.GeminiCli => "Gemini CLI",
        AiTool.ClaudeCode => "Claude Code",
        AiTool.CodexCli => "Codex CLI",
        AiTool.VsCode => "VS Code",
        AiTool.Windsurf => "Windsurf",
        AiTool.Cline => "Cline",
        AiTool.OpenCode => "OpenCode",
        AiTool.RooCode => "Roo Code",
        AiTool.Continue => "Continue",
        AiTool.Aider => "Aider",
        AiTool.Zed => "Zed",
        AiTool.KiloCode => "Kilo Code",
        _ => tool.ToString()
    };

    public static string FamilyDisplayName(ModelFamily family) => family switch
    {
        ModelFamily.QwenLocal => "Local Qwen",
        ModelFamily.Gemini => "Gemini",
        ModelFamily.Grok => "Grok",
        ModelFamily.Claude => "Claude",
        ModelFamily.OpenAi => "OpenAI",
        ModelFamily.DeepSeek => "DeepSeek",
        _ => "Other"
    };

    private static string NormalizeClaudeName(string strippedLower, string originalRaw)
    {
        bool isThinking = strippedLower.Contains("-thinking", StringComparison.Ordinal);
        string cleaned = StripDateSuffix(strippedLower);
        foreach (string suffix in new[] { "-thinking", "-latest", "-preview" })
        {
            if (cleaned.EndsWith(suffix, StringComparison.Ordinal) && cleaned.Length > suffix.Length)
                cleaned = cleaned[..^suffix.Length];
        }
        cleaned = StripDateSuffix(cleaned);

        var m1 = ClaudeTierFirstRx.Match(cleaned);
        if (m1.Success)
        {
            string tier = Capitalize(m1.Groups[1].Value);
            string major = m1.Groups[2].Value;
            string minor = m1.Groups[3].Value;
            string ver = string.IsNullOrEmpty(minor) ? major : $"{major}.{minor}";
            return isThinking ? $"Claude {tier} {ver} (Thinking)" : $"Claude {tier} {ver}";
        }

        var m2 = ClaudeVersionFirstRx.Match(cleaned);
        if (m2.Success)
        {
            string major = m2.Groups[1].Value;
            string minor = m2.Groups[2].Value;
            string tier = Capitalize(m2.Groups[3].Value);
            string ver = string.IsNullOrEmpty(minor) ? major : $"{major}.{minor}";
            return isThinking ? $"Claude {ver} {tier} (Thinking)" : $"Claude {ver} {tier}";
        }

        if (cleaned.Contains("opus", StringComparison.Ordinal)) return "Claude Opus";
        if (cleaned.Contains("sonnet", StringComparison.Ordinal)) return "Claude Sonnet";
        if (cleaned.Contains("haiku", StringComparison.Ordinal)) return "Claude Haiku";
        return FormatSlug(string.IsNullOrEmpty(cleaned) ? originalRaw : cleaned);
    }

    private static string NormalizeOpenAiName(string strippedLower)
    {
        string cleaned = StripDateSuffix(strippedLower);
        if (cleaned.EndsWith("-latest", StringComparison.Ordinal) && cleaned.Length > 7)
            cleaned = cleaned[..^7];

        if (cleaned.StartsWith("gpt-", StringComparison.Ordinal))
        {
            var parts = cleaned.Split('-', StringSplitOptions.RemoveEmptyEntries);
            if (parts.Length >= 2)
            {
                string head = $"GPT-{parts[1]}";
                if (parts.Length == 2) return head;
                var tail = parts.Skip(2).Select(Capitalize);
                return $"{head} {string.Join(' ', tail)}";
            }
            return "GPT";
        }

        if (cleaned.StartsWith("chatgpt-", StringComparison.Ordinal))
        {
            var parts = cleaned.Split('-', StringSplitOptions.RemoveEmptyEntries);
            return parts.Length >= 2 ? $"ChatGPT {string.Join(' ', parts.Skip(1).Select(Capitalize))}" : "ChatGPT";
        }

        if (cleaned.StartsWith("o1", StringComparison.Ordinal)
            || cleaned.StartsWith("o3", StringComparison.Ordinal)
            || cleaned.StartsWith("o4", StringComparison.Ordinal)
            || cleaned.StartsWith("o5", StringComparison.Ordinal))
        {
            var parts = cleaned.Split('-', StringSplitOptions.RemoveEmptyEntries);
            if (parts.Length == 1) return parts[0].ToLowerInvariant();
            return $"{parts[0].ToLowerInvariant()} {string.Join(' ', parts.Skip(1).Select(Capitalize))}";
        }

        return FormatSlug(cleaned);
    }

    private static string StripProviderPrefixes(string s)
    {
        bool stripped;
        do
        {
            stripped = false;
            foreach (var p in ProviderPrefixes)
            {
                if (s.StartsWith(p, StringComparison.Ordinal))
                {
                    s = s[p.Length..];
                    stripped = true;
                }
            }
        } while (stripped);
        return s;
    }

    private static string StripDateSuffix(string s)
    {
        if (s.Length > 9 && s[^9] == '-' && s[^8..].All(char.IsDigit))
            s = s[..^9];

        if (s.Length > 11 && s[^11] == '-' && s[^6] == '-' && s[^3] == '-'
            && s[^10..^6].All(char.IsDigit) && s[^5..^3].All(char.IsDigit) && s[^2..].All(char.IsDigit))
            s = s[..^11];

        return s;
    }

    private static string Capitalize(string token)
    {
        if (string.IsNullOrEmpty(token)) return token;
        if (token.Length > 0 && char.IsLetter(token[0]))
            return char.ToUpperInvariant(token[0]) + token[1..];
        return token;
    }

    private static string FormatSlug(string raw)
    {
        var parts = raw.Split(new[] { '-', '_' }, StringSplitOptions.RemoveEmptyEntries);
        for (int i = 0; i < parts.Length; i++)
        {
            parts[i] = Capitalize(parts[i]);
        }
        return string.Join(' ', parts);
    }
}
