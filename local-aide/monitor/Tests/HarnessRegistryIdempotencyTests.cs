using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json.Nodes;
using System.Threading;
using System.Threading.Tasks;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;
using Xunit;

namespace LocalAideMonitor.Tests;

public class HarnessRegistryIdempotencyTests : IDisposable
{
    private readonly string _root;
    private readonly string _stateDir;
    private readonly string _userProfile;
    private readonly string _appData;
    private readonly string _localAppData;
    private readonly string _repoRoot;

    public HarnessRegistryIdempotencyTests()
    {
        _root = Path.Combine(Path.GetTempPath(), $"oflo-harness-test-{Guid.NewGuid():N}");
        _stateDir = Path.Combine(_root, "state");
        _userProfile = Path.Combine(_root, "home");
        _appData = Path.Combine(_root, "roaming");
        _localAppData = Path.Combine(_root, "local");
        _repoRoot = LocateRepoRoot();

        Directory.CreateDirectory(_stateDir);
        Directory.CreateDirectory(_userProfile);
        Directory.CreateDirectory(_appData);
        Directory.CreateDirectory(_localAppData);
    }

    public void Dispose()
    {
        try { if (Directory.Exists(_root)) Directory.Delete(_root, recursive: true); } catch { }
    }

    private HarnessRegistryService CreateService(OfloConfig? initialConfig = null)
    {
        var store = new OfloConfigStore(_stateDir, _repoRoot);
        if (initialConfig != null)
            store.Save(initialConfig, projectCompatFiles: false);

        var envMap = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
        {
            ["USERPROFILE"] = _userProfile,
            ["APPDATA"] = _appData,
            ["LOCALAPPDATA"] = _localAppData,
            ["PATH"] = "",
            ["OFLO_NODE_EXE"] = @"C:\test\node.exe"
        };

        return new HarnessRegistryService(store, Path.Combine(_repoRoot, "harnesses.json"))
        {
            EnvVarOverride = key => envMap.TryGetValue(key, out string? v) ? v : null
        };
    }

    [Fact]
    public void ExpandPathTemplate_HonorsHomeWhenUserProfileUnset_AndUnixExecutableAliases()
    {
        var svc = CreateService();
        svc.EnvVarOverride = key => key switch
        {
            "HOME" => _userProfile,
            "APPDATA" => _appData,
            "LOCALAPPDATA" => _localAppData,
            _ => null
        };

        string expanded = svc.ExpandPathTemplate("{home}/.cursor", "");
        Assert.Equal(Path.Combine(_userProfile, ".cursor"), expanded);

        if (!OperatingSystem.IsWindows())
        {
            var names = HarnessRegistryService.ExecutableSearchNames("Cursor.exe");
            Assert.Contains("Cursor.exe", names);
            Assert.Contains("cursor", names);
        }
    }

    [Fact]
    public void StripJsonCommentsAndTrailingCommas_PreservesUrlsInsideStrings()
    {
        string jsonc =
            "\uFEFF{\n" +
            "  // Top-level VS Code comment\n" +
            "  \"servers\": {\n" +
            "    \"user-http\": {\n" +
            "      \"url\": \"http://192.168.1.50:11434/v1\", /* inline block */\n" +
            "      \"note\": \"keep // slashes and /* stars */ inside strings\",\n" +
            "    },\n" +
            "  },\n" +
            "}\n";

        string cleaned = HarnessRegistryService.StripJsonCommentsAndTrailingCommas(jsonc);
        var parsed = JsonNode.Parse(cleaned) as JsonObject;
        Assert.NotNull(parsed);
        var userServer = parsed!["servers"]?["user-http"] as JsonObject;
        Assert.NotNull(userServer);
        Assert.Equal("http://192.168.1.50:11434/v1", userServer!["url"]?.GetValue<string>());
        Assert.Equal("keep // slashes and /* stars */ inside strings", userServer["note"]?.GetValue<string>());
    }

    [Fact]
    public async Task VsCode_JsoncConnectIsIdempotent_CreatesBackup_AndSurgicalDisconnectPreservesUserServers()
    {
        string vsCodeUserDir = Path.Combine(_appData, "Code", "User");
        Directory.CreateDirectory(vsCodeUserDir);
        string mcpPath = Path.Combine(vsCodeUserDir, "mcp.json");
        string originalJsonc =
            "{\n" +
            "  // Existing user MCP config with comments & trailing comma\n" +
            "  \"inputs\": [ { \"id\": \"token\", \"type\": \"promptString\" }, ],\n" +
            "  \"servers\": {\n" +
            "    \"my-user-tool\": {\n" +
            "      \"type\": \"stdio\",\n" +
            "      \"command\": \"npx\",\n" +
            "      \"args\": [\"-y\", \"user-mcp\"],\n" +
            "    },\n" +
            "  },\n" +
            "}\n";
        File.WriteAllText(mcpPath, originalJsonc, Encoding.UTF8);

        var clientCfg = OfloConfig.Default with
        {
            Role = OfloRole.Client,
            LanHost = new LanHostBinding("192.168.10.42", "GPU-HOST", 11434, 11435, DateTimeOffset.UtcNow)
        };
        var svc = CreateService(clientCfg);

        var scanBefore = svc.ScanHarnesses().Single(h => h.Id == "vscode");
        Assert.True(scanBefore.Installed);
        Assert.False(scanBefore.Connected);

        // First Connect
        var conn1 = await svc.ConnectHarnessAsync("vscode");
        Assert.True(conn1.Ok, conn1.Message);
        Assert.False(string.IsNullOrWhiteSpace(conn1.BackupPath));
        Assert.True(File.Exists(conn1.BackupPath!));
        Assert.Equal(originalJsonc, File.ReadAllText(conn1.BackupPath!, Encoding.UTF8));

        string afterFirst = File.ReadAllText(mcpPath, Encoding.UTF8);
        var parsed1 = JsonNode.Parse(afterFirst) as JsonObject;
        Assert.NotNull(parsed1);
        Assert.NotNull(parsed1!["inputs"]);
        Assert.NotNull(parsed1["servers"]?["my-user-tool"]);
        var ofloEntry = parsed1["servers"]?["local-aide"] as JsonObject;
        Assert.NotNull(ofloEntry);
        Assert.Equal("stdio", ofloEntry!["type"]?.GetValue<string>());
        Assert.Equal(@"C:\test\node.exe", ofloEntry["command"]?.GetValue<string>());
        Assert.Equal("192.168.10.42", ofloEntry["env"]?["OFLO_HOST"]?.GetValue<string>());
        Assert.Equal("192.168.10.42,127.0.0.1", ofloEntry["env"]?["LOCAL_AIDE_HOSTS"]?.GetValue<string>());

        // Second Connect must be byte-identical and produce no redundant backup
        var conn2 = await svc.ConnectHarnessAsync("vscode");
        Assert.True(conn2.Ok, conn2.Message);
        Assert.Null(conn2.BackupPath);
        Assert.Equal(afterFirst, File.ReadAllText(mcpPath, Encoding.UTF8));

        // Simulate user adding a second MCP server AFTER connect
        parsed1["servers"]!["post-connect-server"] = new JsonObject { ["command"] = "uvx", ["args"] = new JsonArray("tool") };
        File.WriteAllText(mcpPath, parsed1.ToJsonString(new System.Text.Json.JsonSerializerOptions { WriteIndented = true }) + "\n", Encoding.UTF8);

        // Surgical Disconnect removes ONLY local-aide and preserves BOTH pre- and post-connect user servers
        var disc1 = await svc.DisconnectHarnessAsync("vscode");
        Assert.True(disc1.Ok, disc1.Message);
        Assert.False(string.IsNullOrWhiteSpace(disc1.BackupPath));
        Assert.True(File.Exists(disc1.BackupPath!));

        var parsedAfterDisc = JsonNode.Parse(File.ReadAllText(mcpPath, Encoding.UTF8)) as JsonObject;
        Assert.NotNull(parsedAfterDisc);
        Assert.Null(parsedAfterDisc!["servers"]?["local-aide"]);
        Assert.NotNull(parsedAfterDisc["servers"]?["my-user-tool"]);
        Assert.NotNull(parsedAfterDisc["servers"]?["post-connect-server"]);
        Assert.NotNull(parsedAfterDisc["inputs"]);

        // Second Disconnect is an idempotent no-op
        string bytesAfterDisc1 = File.ReadAllText(mcpPath, Encoding.UTF8);
        var disc2 = await svc.DisconnectHarnessAsync("vscode");
        Assert.True(disc2.Ok);
        Assert.Null(disc2.BackupPath);
        Assert.Equal(bytesAfterDisc1, File.ReadAllText(mcpPath, Encoding.UTF8));
    }

    [Fact]
    public async Task Windsurf_Cline_OpenCode_IdempotentConnectAndSurgicalDisconnect()
    {
        Directory.CreateDirectory(Path.Combine(_userProfile, ".codeium", "windsurf"));
        string clineBase = Path.Combine(_appData, "Code", "User", "globalStorage", "saoudrizwan.claude-dev");
        Directory.CreateDirectory(Path.Combine(clineBase, "settings"));
        string opencodeDir = Path.Combine(_userProfile, ".config", "opencode");
        Directory.CreateDirectory(opencodeDir);

        string opencodeCfgPath = Path.Combine(opencodeDir, "opencode.json");
        File.WriteAllText(
            opencodeCfgPath,
            "{\n  \"theme\": \"mono\",\n  \"mcp\": { \"user-mcp\": { \"type\": \"local\", \"command\": [\"echo\"] } },\n  \"provider\": { \"anthropic\": { \"name\": \"Anthropic\" } }\n}\n",
            Encoding.UTF8);

        var cfg = OfloConfig.Default with
        {
            Role = OfloRole.Standalone,
            ActiveModel = ActiveModelSelection.Empty with { Tag = "qwen2.5-coder:14b" }
        };
        var svc = CreateService(cfg);

        foreach (string id in new[] { "windsurf", "cline", "opencode" })
        {
            var r1 = await svc.ConnectHarnessAsync(id);
            Assert.True(r1.Ok, $"{id} connect1 failed: {r1.Message}");
            var st1 = svc.ScanHarnesses().Single(h => h.Id == id);
            Assert.True(st1.Installed, $"{id} should be detected");
            Assert.True(st1.Connected, $"{id} should report connected");
            string snap = File.ReadAllText(st1.ResolvedConfigPath, Encoding.UTF8);

            var r2 = await svc.ConnectHarnessAsync(id);
            Assert.True(r2.Ok, $"{id} connect2 failed: {r2.Message}");
            Assert.Equal(snap, File.ReadAllText(st1.ResolvedConfigPath, Encoding.UTF8));
        }

        // OpenCode should have BOTH /mcp/local-aide and /provider/oflo, while keeping user-mcp and anthropic
        var ocConnected = JsonNode.Parse(File.ReadAllText(opencodeCfgPath, Encoding.UTF8)) as JsonObject;
        Assert.NotNull(ocConnected!["mcp"]?["local-aide"]);
        Assert.NotNull(ocConnected["mcp"]?["user-mcp"]);
        Assert.Equal("http://127.0.0.1:11434/v1", ocConnected["provider"]?["oflo"]?["options"]?["baseURL"]?.GetValue<string>());
        Assert.NotNull(ocConnected["provider"]?["anthropic"]);

        // Surgical disconnect on OpenCode removes /mcp/local-aide and /provider/oflo ONLY
        var ocDisc = await svc.DisconnectHarnessAsync("opencode");
        Assert.True(ocDisc.Ok, ocDisc.Message);
        var ocAfter = JsonNode.Parse(File.ReadAllText(opencodeCfgPath, Encoding.UTF8)) as JsonObject;
        Assert.Null(ocAfter!["mcp"]?["local-aide"]);
        Assert.NotNull(ocAfter["mcp"]?["user-mcp"]);
        Assert.Null(ocAfter["provider"]?["oflo"]);
        Assert.NotNull(ocAfter["provider"]?["anthropic"]);
        Assert.Equal("mono", ocAfter["theme"]?.GetValue<string>());
    }

    [Fact]
    public async Task JstackFullHarnesses_DelegateToInstallMjs_AndConnectAllInstalledOnlyConnectsDetected()
    {
        Directory.CreateDirectory(Path.Combine(_userProfile, ".cursor"));
        Directory.CreateDirectory(Path.Combine(_appData, "Code", "User"));

        var invoked = new List<string>();
        var svc = CreateService();
        svc.ProcessRunnerOverride = (exe, args, cwd, ct) =>
        {
            invoked.Add(string.Join(" ", args));
            return Task.FromResult((0, "{\"ok\":true,\"results\":[{\"host\":\"cursor\",\"backupDir\":\"C:\\\\bak\"}]}", ""));
        };

        var allRes = await svc.ConnectAllInstalledAsync();
        Assert.Equal(2, allRes.Count);
        Assert.All(allRes, r => Assert.True(r.Ok, r.Message));
        Assert.Contains(allRes, r => r.HarnessId == "cursor");
        Assert.Contains(allRes, r => r.HarnessId == "vscode");
        Assert.Single(invoked);
        Assert.Contains("--target cursor --json", invoked[0]);

        var disc = await svc.DisconnectHarnessAsync("cursor");
        Assert.True(disc.Ok);
        Assert.Contains("--disconnect cursor --json", invoked[1]);

        var ver = await svc.VerifyHarnessAsync("cursor");
        Assert.True(ver.Ok);
        Assert.Contains("--target cursor --verify --json", invoked[2]);
    }

    [Fact]
    public void BuildUniversalSnippet_ReflectsLanHostForClientAndLoopbackForStandalone()
    {
        var svc = CreateService();

        var standalone = svc.BuildUniversalSnippet(OfloConfig.Default with { Role = OfloRole.Standalone });
        Assert.Equal("http://127.0.0.1:11434/v1", standalone.OpenAiBaseUrl);
        Assert.Equal("http://127.0.0.1:11434", standalone.OllamaBaseUrl);
        var sJson = JsonNode.Parse(standalone.McpJson) as JsonObject;
        Assert.Equal("127.0.0.1", sJson!["mcpServers"]?["local-aide"]?["env"]?["OFLO_HOST"]?.GetValue<string>());

        var client = svc.BuildUniversalSnippet(OfloConfig.Default with
        {
            Role = OfloRole.Client,
            LanHost = new LanHostBinding("10.0.0.77", "GPU-NODE", 11434, 11435, DateTimeOffset.UtcNow),
            ActiveModel = ActiveModelSelection.Empty with { Tag = "llama3.3:70b-q4" }
        });
        Assert.Equal("http://10.0.0.77:11434/v1", client.OpenAiBaseUrl);
        Assert.Equal("http://10.0.0.77:11434", client.OllamaBaseUrl);
        Assert.Equal("llama3.3:70b-q4", client.ActiveModelTag);
        var cJson = JsonNode.Parse(client.McpJson) as JsonObject;
        Assert.Equal("10.0.0.77", cJson!["mcpServers"]?["local-aide"]?["env"]?["OFLO_HOST"]?.GetValue<string>());
        Assert.Equal("10.0.0.77,127.0.0.1", cJson["mcpServers"]?["local-aide"]?["env"]?["LOCAL_AIDE_HOSTS"]?.GetValue<string>());
    }

    [Fact]
    public async Task TestOpenAiEndpointAsync_RejectsTailscaleCgnatBeforeNetworkCall()
    {
        var svc = CreateService();
        var res = await svc.TestOpenAiEndpointAsync("http://100.64.12.34:11434/v1");
        Assert.False(res.Ok);
        Assert.Contains("Tailscale", res.Message, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public async Task AntigravityConnect_WritesOfficialGeminiConfigMcpJson()
    {
        Directory.CreateDirectory(Path.Combine(_userProfile, ".gemini", "antigravity"));
        Directory.CreateDirectory(Path.Combine(_userProfile, ".gemini", "config"));

        var svc = CreateService();
        svc.ProcessRunnerOverride = null;
        var res = await svc.ConnectHarnessAsync("antigravity");
        Assert.True(res.Ok, res.Message);

        string official = Path.Combine(_userProfile, ".gemini", "config", "mcp_config.json");
        string legacy = Path.Combine(_userProfile, ".gemini", "antigravity", "mcp_config.json");
        Assert.True(File.Exists(official), "must write ~/.gemini/config/mcp_config.json");
        Assert.True(File.Exists(legacy), "must also write legacy antigravity mcp_config.json");

        var parsed = JsonNode.Parse(File.ReadAllText(official)) as JsonObject;
        Assert.NotNull(parsed?["mcpServers"]?["local-aide"]?["command"]);
        Assert.Equal(180, parsed!["mcpServers"]!["local-aide"]!["timeoutSeconds"]!.GetValue<int>());
        Assert.True(parsed["mcpServers"]!["local-aide"]!["tools"]!["local_analyze"]!["eager"]!.GetValue<bool>());

        var scanned = svc.ScanHarnesses().First(h => h.Id == "antigravity");
        Assert.Contains(Path.Combine(".gemini", "config", "mcp_config.json"), scanned.ResolvedConfigPath);

        var disc = await svc.DisconnectHarnessAsync("antigravity");
        Assert.True(disc.Ok, disc.Message);
        var after = JsonNode.Parse(File.ReadAllText(official)) as JsonObject;
        Assert.Null(after?["mcpServers"]?["local-aide"]);
    }

    private static string LocateRepoRoot()
    {
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        for (int i = 0; i < 8 && dir != null; i++, dir = dir.Parent)
        {
            if (File.Exists(Path.Combine(dir.FullName, "harnesses.json")))
                return dir.FullName;
        }
        throw new DirectoryNotFoundException("Could not locate repo root containing harnesses.json");
    }
}
