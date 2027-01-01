using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Net.Http;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using System.Threading;
using System.Threading.Tasks;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Services;

public sealed record UniversalHarnessSnippet(
    string OpenAiBaseUrl,
    string OllamaBaseUrl,
    string ApiKeyPlaceholder,
    string ActiveModelTag,
    string McpJson,
    string OpenAiEnvSnippet
);

public sealed record OpenAiEndpointTestResult(
    bool Ok,
    int StatusCode,
    string Message,
    string[] Models
);

/// <summary>
/// Universal 14-harness auto-detection, backup-protected idempotent Connect/Verify/Disconnect
/// across JSON, JSONC, TOML, and YAML targets, plus Universal MCP + OpenAI API snippet generator.
/// Loads embedded <c>harnesses.json</c> v2 directly from assembly resources so single-file Oflo.exe
/// works with zero external path dependencies, prefers native <c>rust/bin/oflo-mcp.exe</c> when present
/// (Node fallback otherwise), and keeps <see cref="OfloConfig.ConnectedHarnesses"/> synced.
/// </summary>
public sealed class HarnessRegistryService
{
    private const string OfloYamlBeginMarker = "# BEGIN OFLO MANAGED";
    private const string OfloYamlEndMarker = "# END OFLO MANAGED";
    private const string OfloTomlBeginMarker = "# BEGIN OFLO MANAGED";
    private const string OfloTomlEndMarker = "# END OFLO MANAGED";

    private static readonly JsonSerializerOptions ReadOpts = new()
    {
        PropertyNameCaseInsensitive = true,
        ReadCommentHandling = JsonCommentHandling.Skip,
        AllowTrailingCommas = true
    };

    private static readonly JsonSerializerOptions WriteOpts = new()
    {
        WriteIndented = true
    };

    private static readonly Regex CodexMcpHeaderRx = new(
        @"^\s*\[mcp_servers\.(?:""(?:local-aide|oflo-local-aide)""|(?:local-aide|oflo-local-aide))\]\s*$",
        RegexOptions.Multiline | RegexOptions.Compiled);

    private readonly OfloConfigStore _configStore;
    private readonly string? _harnessesJsonPathOverride;

    // Injectable test overrides so unit tests execute completely isolated in temp directories
    public Func<string, string?>? EnvVarOverride { get; set; }
    public Func<string, string[], string, CancellationToken, Task<(int ExitCode, string Stdout, string Stderr)>>? ProcessRunnerOverride { get; set; }
    public Func<string, CancellationToken, Task<OpenAiEndpointTestResult>>? EndpointTestOverride { get; set; }

    public HarnessRegistryService(OfloConfigStore configStore, string? harnessesJsonPathOverride = null)
    {
        _configStore = configStore;
        _harnessesJsonPathOverride = harnessesJsonPathOverride;
    }

    public string BackupsDir => Path.Combine(_configStore.StateDir, "harness-backups");

    public HarnessRegistryDocument LoadRegistry()
    {
        // 1. Explicit test override path
        if (!string.IsNullOrWhiteSpace(_harnessesJsonPathOverride) && File.Exists(_harnessesJsonPathOverride))
        {
            var parsed = TryParseRegistryFile(_harnessesJsonPathOverride);
            if (parsed != null) return parsed;
        }

        // 2. Embedded v2 harnesses.json asset (always carries all 14 harnesses in single-file Oflo.exe!)
        string? embeddedJson = ModelPricingService.ReadEmbeddedAsset("harnesses.json");
        if (!string.IsNullOrWhiteSpace(embeddedJson))
        {
            try
            {
                var doc = JsonSerializer.Deserialize<HarnessRegistryDocument>(embeddedJson.TrimStart('\uFEFF'), ReadOpts);
                if (doc != null && doc.Harnesses is { Count: > 0 })
                    return doc;
            }
            catch { }
        }

        // 3. Disk fallback (repo root or BaseDirectory)
        foreach (string path in new[]
        {
            Path.Combine(_configStore.ResolveRepoRoot(), "harnesses.json"),
            Path.Combine(AppContext.BaseDirectory, "harnesses.json")
        })
        {
            var parsed = TryParseRegistryFile(path);
            if (parsed != null) return parsed;
        }

        return new HarnessRegistryDocument(
            SchemaVersion: 2,
            Universal: new UniversalHarnessTemplate("http://{hostIp}:{routerPort}/v1", "oflo-local", "local-aide", "", "oflo-mcp.exe"),
            Harnesses: new List<HarnessDescriptor>());
    }

    private static HarnessRegistryDocument? TryParseRegistryFile(string path)
    {
        try
        {
            if (!File.Exists(path)) return null;
            string raw = File.ReadAllText(path, Encoding.UTF8).TrimStart('\uFEFF');
            var doc = JsonSerializer.Deserialize<HarnessRegistryDocument>(raw, ReadOpts);
            if (doc != null && doc.Harnesses is { Count: > 0 })
                return doc;
        }
        catch { }
        return null;
    }

    public HashSet<string> GetOptedOutHarnessIds()
    {
        try
        {
            var cfg = _configStore.Load();
            return new HashSet<string>(
                (cfg.OptedOutHarnesses ?? new List<string>())
                    .Where(h => !string.IsNullOrWhiteSpace(h))
                    .Select(h => h.Trim().ToLowerInvariant()),
                StringComparer.OrdinalIgnoreCase);
        }
        catch
        {
            return new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        }
    }

    public IReadOnlyList<HarnessStatus> ScanHarnesses()
    {
        var doc = LoadRegistry();
        var optedOut = GetOptedOutHarnessIds();
        var results = new List<HarnessStatus>(doc.Harnesses.Count);
        foreach (var h in doc.Harnesses)
        {
            results.Add(EvaluateHarnessStatus(h, optedOut));
        }
        return results;
    }

    public async Task<HarnessActionResult> ConnectHarnessAsync(string harnessId, CancellationToken ct = default)
    {
        var doc = LoadRegistry();
        var harness = FindHarness(doc, harnessId);
        if (harness == null)
            return new HarnessActionResult(false, harnessId, "connect", $"Unknown harness '{harnessId}'.");

        HarnessActionResult result;
        if (IsJstackFull(harness) && ShouldDelegateToInstallMjs())
        {
            result = await RunJstackInstallerAsync(harness.Id, "connect", new[] { "--target", harness.Id, "--json" }, ct);
        }
        else
        {
            result = ConnectDeclarativeHarness(doc, harness);
            if (result.Ok && IsJstackFull(harness))
            {
                var hooks = InstallJstackHooks(harness);
                if (!hooks.Ok)
                    result = hooks;
                else if (!string.IsNullOrWhiteSpace(hooks.Message))
                    result = result with { Message = result.Message + " " + hooks.Message };
            }
        }

        if (result.Ok)
            SyncHarnessMembership(harness.Id, connected: true, optedOut: false);
        return result;
    }

    public async Task<HarnessActionResult> DisconnectHarnessAsync(string harnessId, CancellationToken ct = default)
    {
        var doc = LoadRegistry();
        var harness = FindHarness(doc, harnessId);
        if (harness == null)
            return new HarnessActionResult(false, harnessId, "disconnect", $"Unknown harness '{harnessId}'.");

        HarnessActionResult result = await DisconnectAllTargetsAsync(harness, "disconnect", ct);

        // Persist opt-out permanently across restarts, scans, and LAN syncs
        if (result.Ok)
            SyncHarnessMembership(harness.Id, connected: false, optedOut: true);
        return result;
    }

    public async Task<HarnessActionResult> OptOutHarnessAsync(string harnessId, CancellationToken ct = default)
    {
        var doc = LoadRegistry();
        var harness = FindHarness(doc, harnessId);
        if (harness == null)
            return new HarnessActionResult(false, harnessId, "opt-out", $"Unknown harness '{harnessId}'.");

        var result = await DisconnectAllTargetsAsync(harness, "opt-out", ct);
        SyncHarnessMembership(harness.Id, connected: false, optedOut: true);
        return new HarnessActionResult(
            Ok: result.Ok,
            HarnessId: harness.Id,
            Action: "opt-out",
            Message: result.Ok
                ? $"Opted out {harness.DisplayName} (removed managed entries across all config targets)."
                : $"Opted out {harness.DisplayName} with warning: {result.Message}",
            BackupPath: result.BackupPath);
    }

    private async Task<HarnessActionResult> DisconnectAllTargetsAsync(
        HarnessDescriptor harness,
        string actionName,
        CancellationToken ct)
    {
        HarnessActionResult? primaryResult = null;
        if (IsJstackFull(harness) && ShouldDelegateToInstallMjs())
        {
            primaryResult = await RunJstackInstallerAsync(harness.Id, actionName, new[] { "--disconnect", harness.Id, "--json" }, ct);
        }

        string? lastBackup = primaryResult?.BackupPath;
        var errors = new List<string>();
        if (primaryResult != null && !primaryResult.Ok)
            errors.Add(primaryResult.Message);

        foreach (var target in harness.AllConfigTargets)
        {
            var r = DisconnectTarget(harness, target);
            if (!string.IsNullOrWhiteSpace(r.BackupPath))
                lastBackup = r.BackupPath;
            if (!r.Ok)
                errors.Add(r.Message);
        }

        if (IsJstackFull(harness) && primaryResult == null)
        {
            var hooks = UninstallJstackHooks(harness);
            if (!hooks.Ok)
                errors.Add(hooks.Message);
        }

        if (primaryResult != null && errors.Count == 0)
            return primaryResult;

        if (errors.Count > 0)
            return new HarnessActionResult(false, harness.Id, actionName, string.Join(" | ", errors), lastBackup);

        return new HarnessActionResult(true, harness.Id, actionName, $"Disconnected {harness.DisplayName}.", lastBackup);
    }

    public async Task<HarnessActionResult> VerifyHarnessAsync(string harnessId, CancellationToken ct = default)
    {
        var doc = LoadRegistry();
        var harness = FindHarness(doc, harnessId);
        if (harness == null)
            return new HarnessActionResult(false, harnessId, "verify", $"Unknown harness '{harnessId}'.");

        if (IsJstackFull(harness) && ShouldDelegateToInstallMjs())
        {
            return await RunJstackInstallerAsync(harness.Id, "verify", new[] { "--target", harness.Id, "--verify", "--json" }, ct);
        }

        var status = EvaluateHarnessStatus(harness);
        return new HarnessActionResult(
            Ok: status.Connected,
            HarnessId: harness.Id,
            Action: "verify",
            Message: status.Connected
                ? $"{harness.DisplayName} verified at {status.ResolvedConfigPath}."
                : $"{harness.DisplayName} is not connected ({status.StatusNote}).");
    }

    public async Task<IReadOnlyList<HarnessActionResult>> ConnectAllInstalledAsync(CancellationToken ct = default)
    {
        var optedOut = GetOptedOutHarnessIds();
        var scanned = ScanHarnesses();
        var results = new List<HarnessActionResult>();
        foreach (var item in scanned)
        {
            if (!item.Installed) continue;
            if (item.IsOptedOut || optedOut.Contains(item.Id)) continue;
            ct.ThrowIfCancellationRequested();
            results.Add(await ConnectHarnessAsync(item.Id, ct));
        }
        SyncConnectedHarnessesFromDisk();
        return results;
    }

    public void SyncConnectedHarnessesFromDisk()
    {
        try
        {
            var cfg = _configStore.Load();
            var optedOut = new HashSet<string>(
                (cfg.OptedOutHarnesses ?? new List<string>())
                    .Where(x => !string.IsNullOrWhiteSpace(x))
                    .Select(x => x.Trim().ToLowerInvariant()),
                StringComparer.OrdinalIgnoreCase);

            var connectedIds = ScanHarnesses()
                .Where(h => h.Connected && !optedOut.Contains(h.Id))
                .Select(h => h.Id.Trim().ToLowerInvariant())
                .Distinct(StringComparer.OrdinalIgnoreCase)
                .OrderBy(id => id, StringComparer.OrdinalIgnoreCase)
                .ToList();
            _configStore.SaveConfig(cfg with
            {
                ConnectedHarnesses = connectedIds,
                OptedOutHarnesses = optedOut.OrderBy(x => x, StringComparer.OrdinalIgnoreCase).ToList()
            }, projectCompatFiles: false);
        }
        catch { }
    }

    private void SyncHarnessMembership(string harnessId, bool connected, bool optedOut)
    {
        try
        {
            string norm = harnessId.Trim().ToLowerInvariant();
            var cfg = _configStore.Load();
            var connSet = new HashSet<string>(cfg.ConnectedHarnesses ?? new List<string>(), StringComparer.OrdinalIgnoreCase);
            var outSet = new HashSet<string>(cfg.OptedOutHarnesses ?? new List<string>(), StringComparer.OrdinalIgnoreCase);

            if (optedOut)
            {
                outSet.Add(norm);
                connSet.Remove(norm);
            }
            else if (connected)
            {
                outSet.Remove(norm);
                connSet.Add(norm);
            }
            else
            {
                connSet.Remove(norm);
            }

            _configStore.SaveConfig(cfg with
            {
                ConnectedHarnesses = connSet.OrderBy(x => x, StringComparer.OrdinalIgnoreCase).ToList(),
                OptedOutHarnesses = outSet.OrderBy(x => x, StringComparer.OrdinalIgnoreCase).ToList()
            }, projectCompatFiles: false);
        }
        catch { }
    }

    private bool ShouldDelegateToInstallMjs()
    {
        if (ProcessRunnerOverride != null) return true;
        string installScript = Path.Combine(_configStore.ResolveRepoRoot(), "scripts", "install.mjs");
        return File.Exists(installScript);
    }

    public UniversalHarnessSnippet BuildUniversalSnippet(OfloConfig? config = null)
    {
        var cfg = config ?? _configStore.Load();
        var doc = LoadRegistry();
        var (hostIp, routerPort, hostsEnv) = ResolveHostEndpoint(cfg);
        string openAiUrl = (doc.Universal.OpenaiBaseUrlTemplate ?? "http://{hostIp}:{routerPort}/v1")
            .Replace("{hostIp}", hostIp, StringComparison.OrdinalIgnoreCase)
            .Replace("{routerPort}", routerPort.ToString(), StringComparison.OrdinalIgnoreCase);
        string ollamaUrl = $"http://{hostIp}:{routerPort}";
        string apiKey = string.IsNullOrWhiteSpace(doc.Universal.ApiKeyPlaceholder) ? "oflo-local" : doc.Universal.ApiKeyPlaceholder;
        string serverName = string.IsNullOrWhiteSpace(doc.Universal.McpServerName) ? "oflo-local-aide" : doc.Universal.McpServerName;
        string activeModel = string.IsNullOrWhiteSpace(cfg.ActiveModel.Tag) ? "auto" : cfg.ActiveModel.Tag;

        var (command, args) = ResolveMcpCommandAndArgs(doc);
        var envObj = new JsonObject
        {
            ["LOCAL_AIDE_PLATFORM"] = "universal",
            ["LOCAL_AIDE_STATE_DIR"] = _configStore.StateDir,
            ["OFLO_HOST"] = hostIp,
            ["LOCAL_AIDE_HOSTS"] = hostsEnv
        };

        var argsArr = new JsonArray();
        foreach (var a in args) argsArr.Add(a);

        var mcpDoc = new JsonObject
        {
            ["mcpServers"] = new JsonObject
            {
                [serverName] = new JsonObject
                {
                    ["command"] = command,
                    ["args"] = argsArr,
                    ["env"] = envObj
                }
            }
        };

        string mcpJson = mcpDoc.ToJsonString(WriteOpts);
        string envSnippet =
            $"OPENAI_BASE_URL={openAiUrl}\n" +
            $"OPENAI_API_KEY={apiKey}\n" +
            $"OLLAMA_HOST={ollamaUrl}\n" +
            $"OFLO_HOST={hostIp}";

        return new UniversalHarnessSnippet(
            OpenAiBaseUrl: openAiUrl,
            OllamaBaseUrl: ollamaUrl,
            ApiKeyPlaceholder: apiKey,
            ActiveModelTag: activeModel,
            McpJson: mcpJson,
            OpenAiEnvSnippet: envSnippet);
    }

    public async Task<OpenAiEndpointTestResult> TestOpenAiEndpointAsync(string baseUrl, CancellationToken ct = default)
    {
        if (EndpointTestOverride != null)
            return await EndpointTestOverride(baseUrl, ct);

        string trimmed = (baseUrl ?? "").Trim().TrimEnd('/');
        if (string.IsNullOrWhiteSpace(trimmed))
            return new OpenAiEndpointTestResult(false, 0, "Base URL is empty.", Array.Empty<string>());

        if (!Uri.TryCreate(trimmed, UriKind.Absolute, out var uri) || (uri.Scheme != "http" && uri.Scheme != "https"))
            return new OpenAiEndpointTestResult(false, 0, $"Invalid URL: '{trimmed}'.", Array.Empty<string>());

        bool allowDirect = LanAddressPolicy.HasLocalPhysicalWiredLinkLocalNic();
        if (!LanAddressPolicy.TryValidateClusterLanIp(uri.Host, allowEthernetDirectLinkLocal: allowDirect, out _, out string ipErr))
            return new OpenAiEndpointTestResult(false, 0, ipErr, Array.Empty<string>());

        string modelsUrl = trimmed.EndsWith("/v1", StringComparison.OrdinalIgnoreCase)
            ? trimmed + "/models"
            : trimmed + "/v1/models";

        try
        {
            using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(4) };
            using var resp = await http.GetAsync(modelsUrl, ct);
            int code = (int)resp.StatusCode;
            string body = await resp.Content.ReadAsStringAsync(ct);

            if (!resp.IsSuccessStatusCode)
                return new OpenAiEndpointTestResult(false, code, $"HTTP {code} from {modelsUrl}", Array.Empty<string>());

            var models = new List<string>();
            try
            {
                using var doc = JsonDocument.Parse(body);
                if (doc.RootElement.TryGetProperty("data", out var dataArr) && dataArr.ValueKind == JsonValueKind.Array)
                {
                    foreach (var el in dataArr.EnumerateArray())
                    {
                        if (el.TryGetProperty("id", out var idEl) && idEl.ValueKind == JsonValueKind.String)
                        {
                            string id = idEl.GetString() ?? "";
                            if (!string.IsNullOrWhiteSpace(id)) models.Add(id);
                        }
                    }
                }
                else if (doc.RootElement.TryGetProperty("models", out var mArr) && mArr.ValueKind == JsonValueKind.Array)
                {
                    foreach (var el in mArr.EnumerateArray())
                    {
                        if (el.TryGetProperty("name", out var nEl) && nEl.ValueKind == JsonValueKind.String)
                        {
                            string name = nEl.GetString() ?? "";
                            if (!string.IsNullOrWhiteSpace(name)) models.Add(name);
                        }
                    }
                }
            }
            catch { }

            string summary = models.Count > 0
                ? $"HTTP {code} OK — {models.Count} model(s): {string.Join(", ", models.Take(4))}"
                : $"HTTP {code} OK — endpoint reachable";
            return new OpenAiEndpointTestResult(true, code, summary, models.ToArray());
        }
        catch (Exception ex)
        {
            return new OpenAiEndpointTestResult(false, 0, $"Endpoint unreachable: {ex.Message}", Array.Empty<string>());
        }
    }

    public static (string HostIp, int RouterPort, string HostsEnvValue) ResolveHostEndpoint(OfloConfig cfg)
    {
        int routerPort = cfg.LanHost != null && cfg.LanHost.RouterPort > 0 && cfg.LanHost.RouterPort < 65536
            ? cfg.LanHost.RouterPort
            : 11434;

        bool allowDirect = OfloConfigStore.AllowsWiredLinkLocal(cfg);
        if (cfg.Role != OfloRole.Standalone
            && cfg.LanHost != null
            && (allowDirect
                ? LanAddressPolicy.TryValidateClusterLanIp(cfg.LanHost.Ip, allowEthernetDirectLinkLocal: true, out string lanIp, out _)
                : LanAddressPolicy.TryValidateManualLanIp(cfg.LanHost.Ip, out lanIp, out _))
            && !string.Equals(lanIp, "127.0.0.1", StringComparison.Ordinal))
        {
            return (lanIp, routerPort, $"{lanIp},127.0.0.1");
        }

        return ("127.0.0.1", routerPort, "127.0.0.1");
    }

    public static string StripJsonCommentsAndTrailingCommas(string input)
    {
        if (string.IsNullOrEmpty(input)) return "";
        string src = input.TrimStart('\uFEFF');

        var noComments = new StringBuilder(src.Length);
        bool inStr = false;
        for (int i = 0; i < src.Length; i++)
        {
            char c = src[i];
            if (inStr)
            {
                noComments.Append(c);
                if (c == '\\' && i + 1 < src.Length) noComments.Append(src[++i]);
                else if (c == '"') inStr = false;
                continue;
            }
            if (c == '"') { inStr = true; noComments.Append(c); continue; }
            if (c == '/' && i + 1 < src.Length)
            {
                char next = src[i + 1];
                if (next == '/')
                {
                    i += 2;
                    while (i < src.Length && src[i] != '\n') i++;
                    if (i < src.Length && src[i] == '\n') noComments.Append('\n');
                    continue;
                }
                if (next == '*')
                {
                    i += 2;
                    while (i + 1 < src.Length && !(src[i] == '*' && src[i + 1] == '/')) i++;
                    i += 1;
                    continue;
                }
            }
            noComments.Append(c);
        }

        string cleaned = noComments.ToString();
        var result = new StringBuilder(cleaned.Length);
        inStr = false;
        for (int i = 0; i < cleaned.Length; i++)
        {
            char c = cleaned[i];
            if (inStr)
            {
                result.Append(c);
                if (c == '\\' && i + 1 < cleaned.Length) result.Append(cleaned[++i]);
                else if (c == '"') inStr = false;
                continue;
            }
            if (c == '"') { inStr = true; result.Append(c); continue; }
            if (c == ',')
            {
                int j = i + 1;
                while (j < cleaned.Length && char.IsWhiteSpace(cleaned[j])) j++;
                if (j < cleaned.Length && (cleaned[j] == '}' || cleaned[j] == ']')) continue;
            }
            result.Append(c);
        }
        return result.ToString();
    }

    public string ExpandPathTemplate(string? template, string detectedPath)
    {
        if (string.IsNullOrWhiteSpace(template)) return "";
        string home = GetEnv("USERPROFILE") ?? Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        string appData = GetEnv("APPDATA") ?? Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData);
        string localAppData = GetEnv("LOCALAPPDATA") ?? Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);

        string s = template
            .Replace("{userProfile}", home, StringComparison.OrdinalIgnoreCase)
            .Replace("{home}", home, StringComparison.OrdinalIgnoreCase)
            .Replace("%USERPROFILE%", home, StringComparison.OrdinalIgnoreCase)
            .Replace("{appData}", appData, StringComparison.OrdinalIgnoreCase)
            .Replace("%APPDATA%", appData, StringComparison.OrdinalIgnoreCase)
            .Replace("{localAppData}", localAppData, StringComparison.OrdinalIgnoreCase)
            .Replace("%LOCALAPPDATA%", localAppData, StringComparison.OrdinalIgnoreCase)
            .Replace("{detectedPath}", detectedPath ?? "", StringComparison.OrdinalIgnoreCase);

        return s.Replace('/', Path.DirectorySeparatorChar);
    }

    private HarnessStatus EvaluateHarnessStatus(HarnessDescriptor h, HashSet<string>? optedOutOverride = null)
    {
        var optedOut = optedOutOverride ?? GetOptedOutHarnessIds();
        bool isOptedOut = optedOut.Contains(h.Id);
        string detectedPath = "";
        bool installed = false;

        foreach (string rawPath in h.DetectPaths ?? Array.Empty<string>())
        {
            string expanded = ExpandPathTemplate(rawPath, "");
            if (Directory.Exists(expanded) || File.Exists(expanded))
            {
                installed = true;
                detectedPath = expanded;
                break;
            }
        }

        if (!installed && h.Executables != null)
        {
            foreach (string exe in h.Executables)
            {
                string? foundExe = FindExecutableOnPath(exe);
                if (!string.IsNullOrWhiteSpace(foundExe))
                {
                    installed = true;
                    detectedPath = foundExe;
                    break;
                }
            }
        }

        string fallbackDetectedDir = (h.DetectPaths != null && h.DetectPaths.Length > 0)
            ? ExpandPathTemplate(h.DetectPaths[0], "")
            : "";
        string targetDetectedDir = (!string.IsNullOrEmpty(detectedPath) && Directory.Exists(detectedPath))
            ? detectedPath
            : fallbackDetectedDir;

        var target = h.PrimaryConfigTarget;
        string configPath = ExpandPathTemplate(target.Path, targetDetectedDir);
        bool connected = !isOptedOut && CheckIsConnected(h, target, configPath);

        string note;
        if (isOptedOut)
        {
            note = "Opted out — hidden from discovery & auto-connect";
        }
        else if (connected && installed)
        {
            note = IsJstackFull(h)
                ? "Connected (Full J-Stack MCP + hooks + skills)"
                : (string.Equals(h.ConnectMode, "openai-env", StringComparison.OrdinalIgnoreCase)
                    ? "Connected (Oflo MCP + OpenAI provider)"
                    : (string.Equals(h.ConnectMode, "yaml-config", StringComparison.OrdinalIgnoreCase)
                        ? "Connected (Oflo OpenAI YAML config)"
                        : "Connected (Oflo MCP server)"));
        }
        else if (installed)
        {
            note = "Installed — ready to connect";
        }
        else if (connected)
        {
            note = "Config entry present (app binary not detected)";
        }
        else
        {
            note = "Not detected on this PC";
        }

        return new HarnessStatus(
            Id: h.Id,
            DisplayName: h.DisplayName,
            Category: h.Category,
            ConnectMode: h.ConnectMode,
            Installed: installed,
            Connected: connected,
            DetectedPath: detectedPath,
            ResolvedConfigPath: configPath,
            Capabilities: h.Capabilities ?? Array.Empty<string>(),
            StatusNote: note,
            ShortBadge: string.IsNullOrWhiteSpace(h.ShortBadge) ? h.Id[..Math.Min(2, h.Id.Length)].ToUpperInvariant() : h.ShortBadge,
            AccentColorDark: string.IsNullOrWhiteSpace(h.AccentColorDark) ? "#60A5FA" : h.AccentColorDark,
            AccentColorLight: string.IsNullOrWhiteSpace(h.AccentColorLight) ? "#1D4ED8" : h.AccentColorLight,
            OpenaiCompatible: h.OpenaiCompatible,
            CloudUsageProvider: string.IsNullOrWhiteSpace(h.CloudUsageProvider) ? "multi" : h.CloudUsageProvider,
            IsOptedOut: isOptedOut);
    }

    private bool CheckIsConnected(HarnessDescriptor h, HarnessConfigTarget target, string configPath)
    {
        if (string.IsNullOrWhiteSpace(configPath) || !File.Exists(configPath))
            return false;

        try
        {
            string fmt = (target.Format ?? "json").Trim().ToLowerInvariant();
            string shape = (target.EntryShape ?? "").Trim().ToLowerInvariant();

            if (fmt == "toml" || shape == "codex-toml")
            {
                string toml = File.ReadAllText(configPath, Encoding.UTF8);
                if (toml.Contains(OfloTomlBeginMarker, StringComparison.Ordinal))
                    return true;
                string key = Regex.Escape(target.EntryKey);
                return Regex.IsMatch(toml, $@"^\s*\[mcp_servers\.(?:""{key}""|{key})\]\s*$", RegexOptions.Multiline);
            }

            if (fmt == "yaml" || fmt == "yml" || shape == "continue-yaml" || shape == "aider-yaml")
            {
                string yaml = File.ReadAllText(configPath, Encoding.UTF8);
                return yaml.Contains(OfloYamlBeginMarker, StringComparison.Ordinal);
            }

            string raw = File.ReadAllText(configPath, Encoding.UTF8);
            string stripped = StripJsonCommentsAndTrailingCommas(raw);
            if (string.IsNullOrWhiteSpace(stripped)) return false;
            if (JsonNode.Parse(stripped) is not JsonObject root) return false;

            var container = TryGetJsonObjectAtPointer(root, target.Pointer);
            if (container == null) return false;
            return container.ContainsKey(target.EntryKey);
        }
        catch
        {
            return false;
        }
    }

    private HarnessActionResult ConnectDeclarativeHarness(HarnessRegistryDocument doc, HarnessDescriptor harness)
    {
        var target = harness.PrimaryConfigTarget;
        string fmt = (target.Format ?? "json").Trim().ToLowerInvariant();
        string shape = (target.EntryShape ?? "").Trim().ToLowerInvariant();

        if (fmt == "toml" || shape == "codex-toml")
            return ConnectTomlHarness(doc, harness, target);
        if (fmt == "yaml" || fmt == "yml" || shape == "continue-yaml" || shape == "aider-yaml")
            return ConnectYamlHarness(doc, harness, target);

        return ConnectMcpJsonHarness(doc, harness, target);
    }

    private HarnessActionResult DisconnectTarget(HarnessDescriptor harness, HarnessConfigTarget target)
    {
        string fmt = (target.Format ?? "json").Trim().ToLowerInvariant();
        string shape = (target.EntryShape ?? "").Trim().ToLowerInvariant();

        if (fmt == "toml" || shape == "codex-toml")
            return DisconnectTomlHarness(harness, target);
        if (fmt == "yaml" || fmt == "yml" || shape == "continue-yaml" || shape == "aider-yaml")
            return DisconnectYamlHarness(harness, target);

        return DisconnectMcpJsonHarness(harness, target);
    }

    private HarnessActionResult ConnectMcpJsonHarness(HarnessRegistryDocument doc, HarnessDescriptor harness, HarnessConfigTarget target)
    {
        var status = EvaluateHarnessStatus(harness);
        string configPath = status.ResolvedConfigPath;
        if (string.IsNullOrWhiteSpace(configPath))
            return new HarnessActionResult(false, harness.Id, "connect", $"Could not resolve config path for {harness.DisplayName}.");

        string? existingRaw = null;
        JsonObject root;
        if (File.Exists(configPath))
        {
            existingRaw = File.ReadAllText(configPath, Encoding.UTF8);
            string stripped = StripJsonCommentsAndTrailingCommas(existingRaw);
            if (string.IsNullOrWhiteSpace(stripped))
            {
                root = new JsonObject();
            }
            else
            {
                try
                {
                    if (JsonNode.Parse(stripped) is not JsonObject parsed)
                        return new HarnessActionResult(false, harness.Id, "connect", $"Refusing to overwrite non-object JSON at {configPath}.");
                    root = parsed;
                }
                catch (Exception ex)
                {
                    return new HarnessActionResult(false, harness.Id, "connect", $"Refusing to overwrite malformed JSON at {configPath}: {ex.Message}");
                }
            }
        }
        else
        {
            root = new JsonObject();
        }

        var cfg = _configStore.Load();
        var (hostIp, routerPort, hostsEnv) = ResolveHostEndpoint(cfg);
        var (command, args) = ResolveMcpCommandAndArgs(doc);
        string openAiUrl = (doc.Universal.OpenaiBaseUrlTemplate ?? "http://{hostIp}:{routerPort}/v1")
            .Replace("{hostIp}", hostIp, StringComparison.OrdinalIgnoreCase)
            .Replace("{routerPort}", routerPort.ToString(), StringComparison.OrdinalIgnoreCase);
        string apiKey = string.IsNullOrWhiteSpace(doc.Universal.ApiKeyPlaceholder) ? "oflo-local" : doc.Universal.ApiKeyPlaceholder;
        string activeModel = string.IsNullOrWhiteSpace(cfg.ActiveModel.Tag) ? "local-model" : cfg.ActiveModel.Tag;

        var container = EnsureJsonObjectAtPointer(root, target.Pointer);
        container[target.EntryKey] = BuildMcpEntryNode(
            harness, target, command, args, _configStore.StateDir, hostIp, hostsEnv);

        if (!string.IsNullOrWhiteSpace(target.OpenaiProviderPointer))
        {
            SetJsonNodeAtPointer(root, target.OpenaiProviderPointer!, new JsonObject
            {
                ["npm"] = "@ai-sdk/openai-compatible",
                ["name"] = "Oflo Local",
                ["options"] = new JsonObject
                {
                    ["baseURL"] = openAiUrl,
                    ["apiKey"] = apiKey
                },
                ["models"] = new JsonObject
                {
                    [activeModel] = new JsonObject
                    {
                        ["name"] = activeModel
                    }
                }
            });
        }

        string nextJson = root.ToJsonString(WriteOpts) + "\n";
        if (existingRaw != null && string.Equals(existingRaw, nextJson, StringComparison.Ordinal))
        {
            return new HarnessActionResult(true, harness.Id, "connect", $"{harness.DisplayName} already connected (up to date).", null);
        }

        string? backupPath = existingRaw != null ? CreateTimestampedBackup(harness.Id, "connect", configPath) : null;
        WriteFileAtomic(configPath, nextJson);

        return new HarnessActionResult(true, harness.Id, "connect", $"Connected {harness.DisplayName} ({configPath}).", backupPath);
    }

    private string ResolveTargetConfigPath(HarnessDescriptor harness, HarnessConfigTarget target)
    {
        string detectedDir = "";
        foreach (string rawPath in harness.DetectPaths ?? Array.Empty<string>())
        {
            string expanded = ExpandPathTemplate(rawPath, "");
            if (Directory.Exists(expanded))
            {
                detectedDir = expanded;
                break;
            }
        }
        if (string.IsNullOrEmpty(detectedDir) && harness.DetectPaths != null && harness.DetectPaths.Length > 0)
            detectedDir = ExpandPathTemplate(harness.DetectPaths[0], "");
        return ExpandPathTemplate(target.Path, detectedDir);
    }

    private HarnessActionResult DisconnectMcpJsonHarness(HarnessDescriptor harness, HarnessConfigTarget target)
    {
        string configPath = ResolveTargetConfigPath(harness, target);
        if (string.IsNullOrWhiteSpace(configPath) || !File.Exists(configPath))
            return new HarnessActionResult(true, harness.Id, "disconnect", $"{harness.DisplayName} is already disconnected.", null);

        string existingRaw = File.ReadAllText(configPath, Encoding.UTF8);
        string stripped = StripJsonCommentsAndTrailingCommas(existingRaw);
        if (string.IsNullOrWhiteSpace(stripped))
            return new HarnessActionResult(true, harness.Id, "disconnect", $"{harness.DisplayName} is already disconnected.");

        JsonObject root;
        try
        {
            if (JsonNode.Parse(stripped) is not JsonObject parsed)
                return new HarnessActionResult(false, harness.Id, "disconnect", $"Cannot parse non-object JSON at {configPath}.");
            root = parsed;
        }
        catch (Exception ex)
        {
            return new HarnessActionResult(false, harness.Id, "disconnect", $"Cannot parse JSON at {configPath}: {ex.Message}");
        }

        bool changed = false;
        var container = TryGetJsonObjectAtPointer(root, target.Pointer);
        if (container != null)
        {
            if (container.Remove(target.EntryKey)) changed = true;
            if (string.Equals(target.EntryKey, "oflo-local-aide", StringComparison.OrdinalIgnoreCase)
                && container.Remove("oflo-local-aide"))
            {
                changed = true;
            }
        }

        if (!string.IsNullOrWhiteSpace(target.OpenaiProviderPointer))
        {
            if (RemoveAtPointer(root, target.OpenaiProviderPointer!))
                changed = true;
        }

        if (!changed)
            return new HarnessActionResult(true, harness.Id, "disconnect", $"{harness.DisplayName} is already disconnected.", null);

        string backupPath = CreateTimestampedBackup(harness.Id, "disconnect", configPath);
        string nextJson = root.ToJsonString(WriteOpts) + "\n";
        WriteFileAtomic(configPath, nextJson);

        return new HarnessActionResult(true, harness.Id, "disconnect", $"Disconnected {harness.DisplayName} (preserved unrelated user config).", backupPath);
    }

    private HarnessActionResult ConnectTomlHarness(HarnessRegistryDocument doc, HarnessDescriptor harness, HarnessConfigTarget target)
    {
        var status = EvaluateHarnessStatus(harness);
        string configPath = status.ResolvedConfigPath;
        if (string.IsNullOrWhiteSpace(configPath))
            return new HarnessActionResult(false, harness.Id, "connect", $"Could not resolve TOML config path for {harness.DisplayName}.");

        var cfg = _configStore.Load();
        var (hostIp, _, hostsEnv) = ResolveHostEndpoint(cfg);
        var (command, args) = ResolveMcpCommandAndArgs(doc);

        string existing = File.Exists(configPath) ? File.ReadAllText(configPath, Encoding.UTF8) : "";
        string stripped = StripManagedBlock(existing, OfloTomlBeginMarker, OfloTomlEndMarker);
        stripped = StripCodexMcpTable(stripped);

        string escapedCmd = EscapeTomlString(command);
        string argsLiteral = string.Join(", ", args.Select(a => $"\"{EscapeTomlString(a)}\""));
        string block =
            $"{OfloTomlBeginMarker}\n" +
            $"[mcp_servers.\"{target.EntryKey}\"]\n" +
            $"command = \"{escapedCmd}\"\n" +
            $"args = [{argsLiteral}]\n" +
            $"env = {{ LOCAL_AIDE_PLATFORM = \"{harness.Id}\", LOCAL_AIDE_STATE_DIR = \"{EscapeTomlString(_configStore.StateDir)}\", OFLO_HOST = \"{hostIp}\", LOCAL_AIDE_HOSTS = \"{hostsEnv}\" }}\n" +
            $"{OfloTomlEndMarker}\n";

        string next = (string.IsNullOrWhiteSpace(stripped) ? block : stripped.TrimEnd() + "\n\n" + block);
        if (string.Equals(existing, next, StringComparison.Ordinal))
            return new HarnessActionResult(true, harness.Id, "connect", $"{harness.DisplayName} already connected (up to date).", null);

        string? backupPath = File.Exists(configPath) ? CreateTimestampedBackup(harness.Id, "connect", configPath) : null;
        WriteFileAtomic(configPath, next);
        return new HarnessActionResult(true, harness.Id, "connect", $"Connected {harness.DisplayName} ({configPath}).", backupPath);
    }

    private HarnessActionResult DisconnectTomlHarness(HarnessDescriptor harness, HarnessConfigTarget target)
    {
        string configPath = ResolveTargetConfigPath(harness, target);
        if (string.IsNullOrWhiteSpace(configPath) || !File.Exists(configPath))
            return new HarnessActionResult(true, harness.Id, "disconnect", $"{harness.DisplayName} is already disconnected.", null);

        string existing = File.ReadAllText(configPath, Encoding.UTF8);
        string next = StripManagedBlock(existing, OfloTomlBeginMarker, OfloTomlEndMarker);
        next = StripCodexMcpTable(next);
        if (!string.IsNullOrWhiteSpace(next)) next = next.TrimEnd() + "\n";

        if (string.Equals(existing, next, StringComparison.Ordinal))
            return new HarnessActionResult(true, harness.Id, "disconnect", $"{harness.DisplayName} is already disconnected.", null);

        string backupPath = CreateTimestampedBackup(harness.Id, "disconnect", configPath);
        WriteFileAtomic(configPath, next);
        return new HarnessActionResult(true, harness.Id, "disconnect", $"Disconnected {harness.DisplayName}.", backupPath);
    }

    private HarnessActionResult ConnectYamlHarness(HarnessRegistryDocument doc, HarnessDescriptor harness, HarnessConfigTarget target)
    {
        var status = EvaluateHarnessStatus(harness);
        string configPath = status.ResolvedConfigPath;
        if (string.IsNullOrWhiteSpace(configPath))
            return new HarnessActionResult(false, harness.Id, "connect", $"Could not resolve YAML config path for {harness.DisplayName}.");

        var cfg = _configStore.Load();
        var (hostIp, routerPort, _) = ResolveHostEndpoint(cfg);
        string openAiUrl = (doc.Universal.OpenaiBaseUrlTemplate ?? "http://{hostIp}:{routerPort}/v1")
            .Replace("{hostIp}", hostIp, StringComparison.OrdinalIgnoreCase)
            .Replace("{routerPort}", routerPort.ToString(), StringComparison.OrdinalIgnoreCase);
        string apiKey = string.IsNullOrWhiteSpace(doc.Universal.ApiKeyPlaceholder) ? "oflo-local" : doc.Universal.ApiKeyPlaceholder;
        string activeModel = string.IsNullOrWhiteSpace(cfg.ActiveModel.Tag) ? "local-model" : cfg.ActiveModel.Tag;

        string existing = File.Exists(configPath) ? File.ReadAllText(configPath, Encoding.UTF8) : "";
        string stripped = StripManagedBlock(existing, OfloYamlBeginMarker, OfloYamlEndMarker);

        string shape = (target.EntryShape ?? "").Trim().ToLowerInvariant();
        string block;
        string next;
        if (shape == "continue-yaml")
        {
            if (stripped.Contains("models:", StringComparison.Ordinal))
            {
                block =
                    $"  {OfloYamlBeginMarker}\n" +
                    $"  - name: Oflo Local\n" +
                    $"    provider: openai\n" +
                    $"    model: {activeModel}\n" +
                    $"    apiBase: {openAiUrl}\n" +
                    $"    apiKey: {apiKey}\n" +
                    $"  {OfloYamlEndMarker}";
                int idx = stripped.IndexOf("models:", StringComparison.Ordinal);
                int lineEnd = stripped.IndexOf('\n', idx);
                if (lineEnd < 0)
                    next = stripped.TrimEnd() + "\n" + block + "\n";
                else
                    next = stripped[..(lineEnd + 1)] + block + "\n" + stripped[(lineEnd + 1)..];
            }
            else
            {
                block =
                    $"{OfloYamlBeginMarker}\n" +
                    $"models:\n" +
                    $"  - name: Oflo Local\n" +
                    $"    provider: openai\n" +
                    $"    model: {activeModel}\n" +
                    $"    apiBase: {openAiUrl}\n" +
                    $"    apiKey: {apiKey}\n" +
                    $"{OfloYamlEndMarker}\n";
                next = string.IsNullOrWhiteSpace(stripped) ? block : stripped.TrimEnd() + "\n\n" + block;
            }
        }
        else
        {
            // aider-yaml
            block =
                $"{OfloYamlBeginMarker}\n" +
                $"openai-api-base: {openAiUrl}\n" +
                $"openai-api-key: {apiKey}\n" +
                $"model: openai/{activeModel}\n" +
                $"{OfloYamlEndMarker}\n";
            next = string.IsNullOrWhiteSpace(stripped) ? block : stripped.TrimEnd() + "\n\n" + block;
        }

        if (string.Equals(existing, next, StringComparison.Ordinal))
            return new HarnessActionResult(true, harness.Id, "connect", $"{harness.DisplayName} already connected (up to date).", null);

        string? backupPath = File.Exists(configPath) ? CreateTimestampedBackup(harness.Id, "connect", configPath) : null;
        WriteFileAtomic(configPath, next);
        return new HarnessActionResult(true, harness.Id, "connect", $"Connected {harness.DisplayName} ({configPath}).", backupPath);
    }

    private HarnessActionResult DisconnectYamlHarness(HarnessDescriptor harness, HarnessConfigTarget target)
    {
        string configPath = ResolveTargetConfigPath(harness, target);
        if (string.IsNullOrWhiteSpace(configPath) || !File.Exists(configPath))
            return new HarnessActionResult(true, harness.Id, "disconnect", $"{harness.DisplayName} is already disconnected.", null);

        string existing = File.ReadAllText(configPath, Encoding.UTF8);
        string next = StripManagedBlock(existing, OfloYamlBeginMarker, OfloYamlEndMarker);
        if (!string.IsNullOrWhiteSpace(next)) next = next.TrimEnd() + "\n";

        if (string.Equals(existing, next, StringComparison.Ordinal))
            return new HarnessActionResult(true, harness.Id, "disconnect", $"{harness.DisplayName} is already disconnected.", null);

        string backupPath = CreateTimestampedBackup(harness.Id, "disconnect", configPath);
        WriteFileAtomic(configPath, next);
        return new HarnessActionResult(true, harness.Id, "disconnect", $"Disconnected {harness.DisplayName}.", backupPath);
    }

    private static string StripManagedBlock(string content, string beginMarker, string endMarker)
    {
        if (string.IsNullOrEmpty(content)) return "";
        var lines = content.Replace("\r\n", "\n").Split('\n');
        var kept = new List<string>(lines.Length);
        bool skipping = false;
        foreach (var line in lines)
        {
            if (line.Trim().Equals(beginMarker, StringComparison.Ordinal))
            {
                skipping = true;
                continue;
            }
            if (skipping)
            {
                if (line.Trim().Equals(endMarker, StringComparison.Ordinal))
                    skipping = false;
                continue;
            }
            kept.Add(line);
        }
        return string.Join("\n", kept).TrimEnd('\n') + (kept.Count > 0 ? "\n" : "");
    }

    private static string StripCodexMcpTable(string toml)
    {
        if (string.IsNullOrEmpty(toml)) return "";
        var lines = toml.Replace("\r\n", "\n").Split('\n');
        var kept = new List<string>(lines.Length);
        bool skipping = false;
        foreach (var line in lines)
        {
            string t = line.Trim();
            if (CodexMcpHeaderRx.IsMatch(t))
            {
                skipping = true;
                continue;
            }
            if (skipping && t.StartsWith("[", StringComparison.Ordinal))
            {
                skipping = false;
            }
            if (!skipping) kept.Add(line);
        }
        return string.Join("\n", kept);
    }

    private static string EscapeTomlString(string s)
        => (s ?? "").Replace("\\", "\\\\").Replace("\"", "\\\"");

    private JsonObject BuildMcpEntryNode(
        HarnessDescriptor harness,
        HarnessConfigTarget target,
        string command,
        string[] args,
        string stateDir,
        string hostIp,
        string hostsEnv)
    {
        var envObj = new JsonObject
        {
            ["LOCAL_AIDE_PLATFORM"] = harness.Id,
            ["LOCAL_AIDE_STATE_DIR"] = stateDir,
            ["OFLO_HOST"] = hostIp,
            ["LOCAL_AIDE_HOSTS"] = hostsEnv
        };

        var argsArr = new JsonArray();
        foreach (var a in args) argsArr.Add(a);

        string shape = (target.EntryShape ?? "standard-stdio").Trim().ToLowerInvariant();
        if (shape == "vscode-stdio")
        {
            return new JsonObject
            {
                ["type"] = "stdio",
                ["command"] = command,
                ["args"] = argsArr,
                ["env"] = envObj
            };
        }
        if (shape == "cline-stdio")
        {
            return new JsonObject
            {
                ["command"] = command,
                ["args"] = argsArr,
                ["env"] = envObj,
                ["disabled"] = false,
                ["autoApprove"] = new JsonArray()
            };
        }
        if (shape == "opencode-local")
        {
            var cmdArr = new JsonArray { command };
            foreach (var a in args) cmdArr.Add(a);
            return new JsonObject
            {
                ["type"] = "local",
                ["command"] = cmdArr,
                ["enabled"] = true,
                ["environment"] = envObj
            };
        }
        if (shape == "zed-context-server")
        {
            return new JsonObject
            {
                ["command"] = new JsonObject
                {
                    ["path"] = command,
                    ["args"] = argsArr,
                    ["env"] = envObj
                }
            };
        }

        // standard-stdio (Windsurf, Antigravity, Cursor, Claude, Gemini CLI)
        return new JsonObject
        {
            ["command"] = command,
            ["args"] = argsArr,
            ["env"] = envObj
        };
    }

    /// <summary>
    /// Resolves the MCP stdio server executable + args:
    /// prefers native Rust <c>rust/bin/oflo-mcp.exe</c> (or <c>OFLO_MCP_BIN</c>) when present,
    /// honors explicit <c>OFLO_NODE_EXE</c> override when set without <c>OFLO_MCP_BIN</c>,
    /// and falls back cleanly to <c>node + local-aide/scripts/local-aide-mcp.mjs</c>.
    /// </summary>
    public (string Command, string[] Args) ResolveMcpCommandAndArgs(HarnessRegistryDocument doc)
    {
        string? explicitBin = GetEnv("OFLO_MCP_BIN");
        if (!string.IsNullOrWhiteSpace(explicitBin) && File.Exists(explicitBin.Trim()))
            return (explicitBin.Trim(), Array.Empty<string>());

        string? explicitNode = GetEnv("OFLO_NODE_EXE");
        if (!string.IsNullOrWhiteSpace(explicitNode))
            return (explicitNode.Trim(), new[] { ResolveMcpScriptPath(doc) });

        string binName = string.IsNullOrWhiteSpace(doc.Universal.McpBinaryName) ? "oflo-mcp.exe" : doc.Universal.McpBinaryName;
        foreach (string candidate in new[]
        {
            Path.Combine(_configStore.ResolveRepoRoot(), "rust", "bin", binName),
            Path.Combine(AppContext.BaseDirectory, binName),
            Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "local-aide", "bin", binName)
        })
        {
            if (File.Exists(candidate))
                return (candidate, Array.Empty<string>());
        }

        return (ResolveNodeExecutable(), new[] { ResolveMcpScriptPath(doc) });
    }

    private async Task<HarnessActionResult> RunJstackInstallerAsync(
        string harnessId,
        string action,
        string[] extraArgs,
        CancellationToken ct)
    {
        string repoRoot = _configStore.ResolveRepoRoot();
        string installScript = Path.Combine(repoRoot, "scripts", "install.mjs");
        string nodeExe = ResolveNodeExecutable();
        var args = new List<string> { installScript };
        args.AddRange(extraArgs);

        if (ProcessRunnerOverride == null && !File.Exists(installScript))
            return new HarnessActionResult(false, harnessId, action, $"Installer script not found at {installScript}.");

        var (exitCode, stdout, stderr) = await RunProcessAsync(nodeExe, args.ToArray(), repoRoot, ct);
        string? backupDir = TryExtractBackupDir(stdout);

        if (exitCode == 0)
            return new HarnessActionResult(true, harnessId, action, $"{action} succeeded for {harnessId}.", backupDir);

        string detail = !string.IsNullOrWhiteSpace(stderr) ? stderr.Trim()
            : (!string.IsNullOrWhiteSpace(stdout) ? stdout.Trim() : $"Exit code {exitCode}");
        return new HarnessActionResult(false, harnessId, action, $"{action} failed for {harnessId}: {detail}", backupDir);
    }

    private async Task<(int ExitCode, string Stdout, string Stderr)> RunProcessAsync(
        string fileName,
        string[] args,
        string workingDirectory,
        CancellationToken ct)
    {
        if (ProcessRunnerOverride != null)
            return await ProcessRunnerOverride(fileName, args, workingDirectory, ct);

        var psi = new ProcessStartInfo
        {
            FileName = fileName,
            WorkingDirectory = workingDirectory,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true
        };
        foreach (var a in args) psi.ArgumentList.Add(a);

        using var proc = Process.Start(psi) ?? throw new InvalidOperationException($"Failed to start {fileName}");
        var outTask = proc.StandardOutput.ReadToEndAsync();
        var errTask = proc.StandardError.ReadToEndAsync();
        await proc.WaitForExitAsync(ct);
        return (proc.ExitCode, await outTask, await errTask);
    }

    private static string? TryExtractBackupDir(string stdout)
    {
        if (string.IsNullOrWhiteSpace(stdout)) return null;
        try
        {
            using var doc = JsonDocument.Parse(stdout);
            if (doc.RootElement.TryGetProperty("results", out var resArr) && resArr.ValueKind == JsonValueKind.Array)
            {
                foreach (var el in resArr.EnumerateArray())
                {
                    if (el.TryGetProperty("backupDir", out var b) && b.ValueKind == JsonValueKind.String)
                    {
                        string? v = b.GetString();
                        if (!string.IsNullOrWhiteSpace(v)) return v;
                    }
                }
            }
        }
        catch { }
        return null;
    }

    private string CreateTimestampedBackup(string harnessId, string action, string sourcePath)
    {
        Directory.CreateDirectory(BackupsDir);
        string stamp = DateTime.UtcNow.ToString("yyyyMMdd-HHmmss-fff");
        string safeFile = Path.GetFileName(sourcePath);
        string backupPath = Path.Combine(BackupsDir, $"{harnessId}-{action}-{stamp}-{safeFile}.bak");
        File.Copy(sourcePath, backupPath, overwrite: true);
        return backupPath;
    }

    private static void WriteFileAtomic(string targetPath, string content)
    {
        string? dir = Path.GetDirectoryName(targetPath);
        if (!string.IsNullOrWhiteSpace(dir)) Directory.CreateDirectory(dir);
        string tmp = targetPath + $".oflo-{Guid.NewGuid():N}.tmp";
        File.WriteAllText(tmp, content, new UTF8Encoding(encoderShouldEmitUTF8Identifier: false));
        File.Move(tmp, targetPath, overwrite: true);
    }

    private static JsonObject? TryGetJsonObjectAtPointer(JsonObject root, string pointer)
    {
        var segs = SplitPointer(pointer);
        JsonNode? cur = root;
        foreach (var seg in segs)
        {
            if (cur is not JsonObject obj || !obj.TryGetPropertyValue(seg, out cur))
                return null;
        }
        return cur as JsonObject;
    }

    private static JsonObject EnsureJsonObjectAtPointer(JsonObject root, string pointer)
    {
        var segs = SplitPointer(pointer);
        JsonObject cur = root;
        foreach (var seg in segs)
        {
            if (cur[seg] is JsonObject nextObj)
            {
                cur = nextObj;
            }
            else
            {
                var created = new JsonObject();
                cur[seg] = created;
                cur = created;
            }
        }
        return cur;
    }

    private static void SetJsonNodeAtPointer(JsonObject root, string pointer, JsonNode value)
    {
        var segs = SplitPointer(pointer);
        if (segs.Length == 0) return;
        JsonObject cur = root;
        for (int i = 0; i < segs.Length - 1; i++)
        {
            if (cur[segs[i]] is JsonObject nextObj) cur = nextObj;
            else
            {
                var created = new JsonObject();
                cur[segs[i]] = created;
                cur = created;
            }
        }
        cur[segs[^1]] = value;
    }

    private static bool RemoveAtPointer(JsonObject root, string pointer)
    {
        var segs = SplitPointer(pointer);
        if (segs.Length == 0) return false;
        JsonObject cur = root;
        for (int i = 0; i < segs.Length - 1; i++)
        {
            if (cur[segs[i]] is not JsonObject nextObj) return false;
            cur = nextObj;
        }
        return cur.Remove(segs[^1]);
    }

    private static string[] SplitPointer(string? pointer)
        => string.IsNullOrWhiteSpace(pointer) || pointer == "/"
            ? Array.Empty<string>()
            : pointer.Trim().TrimStart('/').Split('/', StringSplitOptions.RemoveEmptyEntries)
                .Select(s => s.Replace("~1", "/").Replace("~0", "~")).ToArray();

    private static bool IsJstackFull(HarnessDescriptor h)
        => string.Equals(h.ConnectMode, "jstack-full", StringComparison.OrdinalIgnoreCase);

    private static HarnessDescriptor? FindHarness(HarnessRegistryDocument doc, string harnessId)
        => doc.Harnesses.FirstOrDefault(h => string.Equals(h.Id, (harnessId ?? "").Trim(), StringComparison.OrdinalIgnoreCase));

    private string? GetEnv(string name)
        => EnvVarOverride != null ? EnvVarOverride(name) : Environment.GetEnvironmentVariable(name);

    private string? FindExecutableOnPath(string exe)
    {
        string? pathEnv = GetEnv("PATH");
        if (string.IsNullOrWhiteSpace(pathEnv)) return null;
        foreach (var dir in pathEnv.Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries))
        {
            try
            {
                string candidate = Path.Combine(dir.Trim().Trim('"'), exe);
                if (File.Exists(candidate)) return candidate;
            }
            catch { }
        }
        return null;
    }

    private const string JstackHookMarker = "--oflo-jstack-hook";

    private HarnessActionResult InstallJstackHooks(HarnessDescriptor harness)
    {
        try
        {
            string fast = ResolveJstackFastExecutable();
            string host = harness.Id;
            switch (host)
            {
                case "antigravity":
                    InstallAntigravityJstackPlugin(fast);
                    break;
                case "cursor":
                    MergeHostHooks(
                        ExpandPathTemplate("{userProfile}/.cursor/hooks.json", ""),
                        BuildCursorJstackHooks(fast),
                        nested: false);
                    break;
                case "claude":
                    MergeHostHooks(
                        ExpandPathTemplate("{userProfile}/.claude/settings.json", ""),
                        BuildClaudeJstackHooks(fast),
                        nested: true);
                    break;
                case "codex":
                    MergeHostHooks(
                        ExpandPathTemplate("{userProfile}/.codex/hooks.json", ""),
                        BuildCodexJstackHooks(fast),
                        nested: true);
                    break;
            }
            return new HarnessActionResult(true, harness.Id, "connect", $"Installed {harness.DisplayName} J-Stack hooks.");
        }
        catch (Exception ex)
        {
            return new HarnessActionResult(false, harness.Id, "connect", $"Hook install failed for {harness.DisplayName}: {ex.Message}");
        }
    }

    private HarnessActionResult UninstallJstackHooks(HarnessDescriptor harness)
    {
        try
        {
            switch (harness.Id)
            {
                case "antigravity":
                    string pluginDir = ExpandPathTemplate("{userProfile}/.gemini/config/plugins/jstack", "");
                    if (Directory.Exists(pluginDir))
                        Directory.Delete(pluginDir, recursive: true);
                    break;
                case "cursor":
                    StripHostHooks(ExpandPathTemplate("{userProfile}/.cursor/hooks.json", ""), nested: false);
                    break;
                case "claude":
                    StripHostHooks(ExpandPathTemplate("{userProfile}/.claude/settings.json", ""), nested: true);
                    break;
                case "codex":
                    StripHostHooks(ExpandPathTemplate("{userProfile}/.codex/hooks.json", ""), nested: true);
                    break;
            }
            return new HarnessActionResult(true, harness.Id, "disconnect", $"Removed {harness.DisplayName} J-Stack hooks.");
        }
        catch (Exception ex)
        {
            return new HarnessActionResult(false, harness.Id, "disconnect", $"Hook uninstall failed for {harness.DisplayName}: {ex.Message}");
        }
    }

    private string ResolveJstackFastExecutable()
    {
        string? explicitBin = GetEnv("JSTACK_FAST_BIN");
        if (!string.IsNullOrWhiteSpace(explicitBin) && File.Exists(explicitBin.Trim()))
            return explicitBin.Trim();

        string home = GetEnv("USERPROFILE") ?? Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        foreach (string candidate in new[]
        {
            Path.Combine(_configStore.ResolveRepoRoot(), "rust", "bin", "jstack-fast.exe"),
            Path.Combine(AppContext.BaseDirectory, "jstack-fast.exe"),
            Path.Combine(home, "local-aide", "bin", "jstack-fast.exe")
        })
        {
            if (File.Exists(candidate))
                return candidate;
        }
        return "jstack-fast.exe";
    }

    private static string QuoteCmd(string exe) => exe.Contains(' ') ? $"\"{exe}\"" : exe;

    private void InstallAntigravityJstackPlugin(string fast)
    {
        string pluginDir = ExpandPathTemplate("{userProfile}/.gemini/config/plugins/jstack", "");
        Directory.CreateDirectory(pluginDir);
        string exe = QuoteCmd(fast);
        var plugin = new JsonObject
        {
            ["name"] = "jstack",
            ["displayName"] = "Oflo J-Stack",
            ["version"] = "8.2.2",
            ["description"] = "Oflo PreToolUse guards and graph-first hooks for Antigravity."
        };
        var hooks = new JsonObject
        {
            ["jstack"] = new JsonObject
            {
                ["enabled"] = true,
                ["PreToolUse"] = new JsonArray
                {
                    AntigravityHookGroup("^(read_file|view_file|grep_search)$", $"{exe} hook read --host antigravity {JstackHookMarker}"),
                    AntigravityHookGroup("^(run_command)$", $"{exe} hook command --host antigravity {JstackHookMarker}"),
                    AntigravityHookGroup("^(write_file|edit_file|replace_file_content|multi_replace_file_content|write_to_file)$", $"{exe} hook write --host antigravity {JstackHookMarker}"),
                    AntigravityHookGroup("^(invoke_subagent)$", $"{exe} hook swarm --host antigravity {JstackHookMarker}")
                },
                ["PostToolUse"] = new JsonArray
                {
                    AntigravityHookGroup("^(run_command|read_file|view_file|grep_search)$", $"{exe} hook post-compress --host antigravity {JstackHookMarker}")
                }
            }
        };
        WriteFileAtomic(Path.Combine(pluginDir, "plugin.json"), plugin.ToJsonString(WriteOpts) + "\n");
        WriteFileAtomic(Path.Combine(pluginDir, "hooks.json"), hooks.ToJsonString(WriteOpts) + "\n");
    }

    private static JsonObject AntigravityHookGroup(string matcher, string command) => new()
    {
        ["matcher"] = matcher,
        ["hooks"] = new JsonArray
        {
            new JsonObject
            {
                ["type"] = "command",
                ["command"] = command,
                ["timeout"] = 5
            }
        }
    };

    private Dictionary<string, JsonArray> BuildCursorJstackHooks(string fast)
    {
        string exe = QuoteCmd(fast);
        return new Dictionary<string, JsonArray>
        {
            ["preToolUse"] = new JsonArray
            {
                CursorHook($"{exe} hook read --host cursor {JstackHookMarker}", "^(Read|Grep)$"),
                CursorHook($"{exe} hook command --host cursor {JstackHookMarker}", "^(Shell)$"),
                CursorHook($"{exe} hook write --host cursor {JstackHookMarker}", "^(Write|StrReplace|Edit)$")
            },
            ["postToolUse"] = new JsonArray
            {
                CursorHook($"{exe} hook post-compress --host cursor {JstackHookMarker}", "^(Read|Grep|Shell|Write|StrReplace|Edit)$")
            }
        };
    }

    private static JsonObject CursorHook(string command, string matcher) => new()
    {
        ["command"] = command,
        ["matcher"] = matcher,
        ["timeout"] = 5
    };

    private Dictionary<string, JsonArray> BuildClaudeJstackHooks(string fast)
    {
        string exe = QuoteCmd(fast);
        return new Dictionary<string, JsonArray>
        {
            ["PreToolUse"] = new JsonArray
            {
                NestedHook("Read|Grep", $"{exe} hook read --host claude {JstackHookMarker}"),
                NestedHook("Bash", $"{exe} hook command --host claude {JstackHookMarker}"),
                NestedHook("Write|Edit|MultiEdit", $"{exe} hook write --host claude {JstackHookMarker}")
            },
            ["PostToolUse"] = new JsonArray
            {
                NestedHook("Read|Grep|Bash|Write|Edit", $"{exe} hook post-compress --host claude {JstackHookMarker}")
            }
        };
    }

    private Dictionary<string, JsonArray> BuildCodexJstackHooks(string fast)
    {
        string exe = QuoteCmd(fast);
        return new Dictionary<string, JsonArray>
        {
            ["PreToolUse"] = new JsonArray
            {
                NestedHook("Bash", $"{exe} hook command --host codex {JstackHookMarker}")
            }
        };
    }

    private static JsonObject NestedHook(string matcher, string command) => new()
    {
        ["matcher"] = matcher,
        ["hooks"] = new JsonArray
        {
            new JsonObject
            {
                ["type"] = "command",
                ["command"] = command,
                ["timeout"] = 5
            }
        }
    };

    private void MergeHostHooks(string path, Dictionary<string, JsonArray> additions, bool nested)
    {
        JsonObject root = ReadHooksObjectOrThrow(path);
        JsonObject hooks = root["hooks"] as JsonObject ?? new JsonObject();
        foreach (var kv in additions)
        {
            JsonArray current = hooks[kv.Key] as JsonArray ?? new JsonArray();
            var kept = new JsonArray();
            foreach (var item in current)
            {
                JsonNode? cleaned = StripManagedHookEntry(item, nested);
                if (cleaned != null)
                    kept.Add(cleaned);
            }
            foreach (var item in kv.Value)
                kept.Add(item?.DeepClone());
            hooks[kv.Key] = kept;
        }
        root["hooks"] = hooks;
        if (root["version"] == null && !nested)
            root["version"] = 1;
        if (File.Exists(path))
            CreateTimestampedBackup("hooks", "connect", path);
        WriteFileAtomic(path, root.ToJsonString(WriteOpts) + "\n");
    }

    private void StripHostHooks(string path, bool nested)
    {
        if (!File.Exists(path)) return;
        JsonObject root = ReadHooksObjectOrThrow(path);
        if (root["hooks"] is not JsonObject hooks) return;
        bool changed = false;
        foreach (var key in hooks.Select(kv => kv.Key).ToList())
        {
            if (hooks[key] is not JsonArray current) continue;
            var kept = new JsonArray();
            foreach (var item in current)
            {
                JsonNode? cleaned = StripManagedHookEntry(item, nested);
                if (cleaned == null || !JsonNode.DeepEquals(cleaned, item))
                    changed = true;
                if (cleaned != null)
                    kept.Add(cleaned);
            }
            if (kept.Count == 0)
                hooks.Remove(key);
            else
                hooks[key] = kept;
        }
        if (!changed) return;
        CreateTimestampedBackup("hooks", "disconnect", path);
        WriteFileAtomic(path, root.ToJsonString(WriteOpts) + "\n");
    }

    private static JsonObject ReadHooksObjectOrThrow(string path)
    {
        if (!File.Exists(path)) return new JsonObject();
        string raw = File.ReadAllText(path, Encoding.UTF8);
        string stripped = StripJsonCommentsAndTrailingCommas(raw);
        if (string.IsNullOrWhiteSpace(stripped)) return new JsonObject();
        if (JsonNode.Parse(stripped) is not JsonObject parsed)
            throw new InvalidOperationException($"Refusing to overwrite non-object JSON at {path}.");
        return parsed;
    }

    private static JsonNode? StripManagedHookEntry(JsonNode? item, bool nested)
    {
        if (item is not JsonObject obj)
            return item?.DeepClone();
        if (!nested)
        {
            string command = obj["command"]?.GetValue<string>() ?? "";
            return command.Contains(JstackHookMarker, StringComparison.Ordinal) ? null : obj.DeepClone();
        }
        if (obj["hooks"] is not JsonArray inner)
            return obj.DeepClone();
        var keptInner = new JsonArray();
        foreach (var entry in inner)
        {
            if (entry is JsonObject hook)
            {
                string command = hook["command"]?.GetValue<string>() ?? "";
                if (command.Contains(JstackHookMarker, StringComparison.Ordinal))
                    continue;
            }
            keptInner.Add(entry?.DeepClone());
        }
        if (keptInner.Count == 0)
            return null;
        var clone = obj.DeepClone() as JsonObject ?? new JsonObject();
        clone["hooks"] = keptInner;
        return clone;
    }

    private string ResolveNodeExecutable()
    {
        string? explicitNode = GetEnv("OFLO_NODE_EXE");
        if (!string.IsNullOrWhiteSpace(explicitNode)) return explicitNode.Trim();
        return FindExecutableOnPath("node.exe") ?? "node";
    }

    private string ResolveMcpScriptPath(HarnessRegistryDocument doc)
    {
        string rel = string.IsNullOrWhiteSpace(doc.Universal.McpScriptRelPath)
            ? "local-aide/scripts/local-aide-mcp.mjs"
            : doc.Universal.McpScriptRelPath;
        string repoCandidate = Path.Combine(_configStore.ResolveRepoRoot(), rel.Replace('/', Path.DirectorySeparatorChar));
        if (File.Exists(repoCandidate)) return repoCandidate;
        string userCandidate = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "local-aide", "scripts", "local-aide-mcp.mjs");
        return File.Exists(userCandidate) ? userCandidate : repoCandidate;
    }
}
