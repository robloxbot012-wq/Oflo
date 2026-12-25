using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Net.Http;
using System.Net.Http.Headers;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;

namespace LocalAideMonitor.Views.Settings;

public partial class LocalAiTestSettingsPanel : UserControl
{
    internal sealed record InferenceTargetInfo(
        string BaseUrl,
        string ChatCompletionsUrl,
        string RouterStatusUrl,
        string ModelsUrl,
        string HostLabel,
        string ConfiguredModelTag,
        bool IsRemoteHost);

    internal sealed record StreamDeltaParseResult(
        string? ContentDelta,
        string? ReasoningDelta,
        string? ModelName,
        int? CompletionTokens,
        double? ReportedTokPerSec,
        bool IsDone);

    private static readonly HttpClient SharedHttp = new(new SocketsHttpHandler
    {
        ConnectTimeout = TimeSpan.FromSeconds(5),
        PooledConnectionLifetime = TimeSpan.FromMinutes(2),
        PooledConnectionIdleTimeout = TimeSpan.FromSeconds(30)
    })
    {
        Timeout = Timeout.InfiniteTimeSpan
    };

    private OfloConfigStore? _configStore;
    private OfloControlClient? _controlClient;
    private ClusterDaemonService? _clusterDaemonService;
    private CancellationTokenSource? _activeRunCts;
    private string _resolvedModelTag = "";
    private bool _isRunning;

    public LocalAiTestSettingsPanel()
    {
        InitializeComponent();
        Unloaded += (_, _) => CancelActiveRun();
    }

    public void Configure(
        OfloConfigStore configStore,
        OfloControlClient? controlClient = null,
        ClusterDaemonService? clusterDaemonService = null)
    {
        _configStore = configStore;
        _controlClient = controlClient;
        _clusterDaemonService = clusterDaemonService;
        RefreshStatus();
    }

    internal static InferenceTargetInfo ResolveInferenceTarget(OfloConfig? cfg)
    {
        cfg ??= OfloConfig.Default;
        bool useRemote = (cfg.Role == OfloRole.Client || OfloConfigStore.IsClusterConsumerHost(cfg))
            && cfg.LanHost != null
            && !string.IsNullOrWhiteSpace(cfg.LanHost.Ip);

        string host = useRemote ? cfg.LanHost!.Ip.Trim() : "127.0.0.1";
        int port = useRemote && cfg.LanHost!.RouterPort is >= 1024 and <= 65535
            ? cfg.LanHost.RouterPort
            : 11434;
        string baseUrl = $"http://{host}:{port}";
        string hostLabel = useRemote
            ? (!string.IsNullOrWhiteSpace(cfg.LanHost!.HostName) ? $"{cfg.LanHost.HostName} ({host}:{port})" : $"{host}:{port}")
            : $"Local PC ({host}:{port})";
        string modelTag = (cfg.ActiveModel?.Tag ?? "").Trim();

        return new InferenceTargetInfo(
            BaseUrl: baseUrl,
            ChatCompletionsUrl: $"{baseUrl}/v1/chat/completions",
            RouterStatusUrl: $"{baseUrl}/router/status",
            ModelsUrl: $"{baseUrl}/v1/models",
            HostLabel: hostLabel,
            ConfiguredModelTag: modelTag,
            IsRemoteHost: useRemote);
    }

    internal static StreamDeltaParseResult TryExtractStreamDelta(string sseLine)
    {
        string trimmed = (sseLine ?? "").Trim();
        if (string.IsNullOrEmpty(trimmed) || !trimmed.StartsWith("data:", StringComparison.OrdinalIgnoreCase))
            return new StreamDeltaParseResult(null, null, null, null, null, false);

        string payload = trimmed.Substring(5).Trim();
        if (string.Equals(payload, "[DONE]", StringComparison.OrdinalIgnoreCase))
            return new StreamDeltaParseResult(null, null, null, null, null, true);

        return ParseChatCompletionJson(payload);
    }

    internal static StreamDeltaParseResult ParseChatCompletionJson(string jsonPayload)
    {
        if (string.IsNullOrWhiteSpace(jsonPayload))
            return new StreamDeltaParseResult(null, null, null, null, null, false);

        try
        {
            using var doc = JsonDocument.Parse(jsonPayload);
            var root = doc.RootElement;
            string? model = root.TryGetProperty("model", out var mEl) && mEl.ValueKind == JsonValueKind.String
                ? mEl.GetString()
                : null;

            string? content = null;
            string? reasoning = null;
            if (root.TryGetProperty("choices", out var choices)
                && choices.ValueKind == JsonValueKind.Array
                && choices.GetArrayLength() > 0)
            {
                var first = choices[0];
                if (first.TryGetProperty("delta", out var delta) && delta.ValueKind == JsonValueKind.Object)
                {
                    if (delta.TryGetProperty("content", out var cEl) && cEl.ValueKind == JsonValueKind.String)
                        content = cEl.GetString();
                    if (delta.TryGetProperty("reasoning_content", out var rEl) && rEl.ValueKind == JsonValueKind.String)
                        reasoning = rEl.GetString();
                }
                else if (first.TryGetProperty("message", out var msg) && msg.ValueKind == JsonValueKind.Object)
                {
                    if (msg.TryGetProperty("content", out var cEl) && cEl.ValueKind == JsonValueKind.String)
                        content = cEl.GetString();
                    if (msg.TryGetProperty("reasoning_content", out var rEl) && rEl.ValueKind == JsonValueKind.String)
                        reasoning = rEl.GetString();
                }
            }

            int? completionTokens = null;
            if (root.TryGetProperty("usage", out var usage)
                && usage.ValueKind == JsonValueKind.Object
                && usage.TryGetProperty("completion_tokens", out var ctEl)
                && ctEl.TryGetInt32(out int ctVal)
                && ctVal >= 0)
            {
                completionTokens = ctVal;
            }

            double? tokPerSec = null;
            if (root.TryGetProperty("timings", out var timings)
                && timings.ValueKind == JsonValueKind.Object
                && timings.TryGetProperty("predicted_per_second", out var tpsEl)
                && tpsEl.TryGetDouble(out double tpsVal)
                && tpsVal > 0)
            {
                tokPerSec = tpsVal;
            }

            return new StreamDeltaParseResult(content, reasoning, model, completionTokens, tokPerSec, false);
        }
        catch
        {
            return new StreamDeltaParseResult(null, null, null, null, null, false);
        }
    }

    internal static string FormatMetricsSummary(
        string status,
        string model,
        double? ttftMs,
        int tokens,
        double? tokPerSec,
        double elapsedSec)
    {
        string modelPart = string.IsNullOrWhiteSpace(model) ? "auto" : model;
        string ttftPart = ttftMs.HasValue ? $"{Math.Round(ttftMs.Value).ToString("0", CultureInfo.InvariantCulture)} ms" : "—";
        string tpsPart = tokPerSec.HasValue && tokPerSec.Value > 0
            ? $"{tokPerSec.Value.ToString("0.0", CultureInfo.InvariantCulture)} tok/s"
            : "—";
        string elapsedPart = $"{elapsedSec.ToString("0.00", CultureInfo.InvariantCulture)}s";
        return $"{status} · MODEL: {modelPart} · TTFT: {ttftPart} · TOKENS: {tokens} · SPEED: {tpsPart} · TIME: {elapsedPart}";
    }

    public void RefreshStatus()
    {
        var cfg = _configStore?.Load() ?? OfloConfig.Default;
        var target = ResolveInferenceTarget(cfg);
        TargetEndpointText.Text = $"Target: {target.HostLabel} · {target.ChatCompletionsUrl}";
        SetStatusPill("CHECKING...", isOk: true, isWarn: true);
        _ = ProbeTargetAsync(cfg, target);
    }

    internal static (string PillText, bool IsOnline, bool IsWarning, string StatusNote) ClassifyTargetAvailability(
        bool routerOnline,
        bool openAiModelsOnline,
        bool ofloMonitorOnline,
        bool isRemoteHost,
        string hostLabel)
    {
        if (routerOnline)
            return ("ONLINE", true, false, "Oflo router online");
        if (openAiModelsOnline && (!isRemoteHost || ofloMonitorOnline))
            return ("ONLINE", true, false, "Local AI endpoint online");
        if (openAiModelsOnline)
            return (
                "OLLAMA ONLY",
                false,
                true,
                $"Oflo on {hostLabel} is offline · Raw Ollama answering on :11434 (open Oflo on ServerPC for GPU cluster & stats)");
        return (
            "SERVER OFFLINE",
            false,
            false,
            isRemoteHost
                ? $"ServerPC ({hostLabel}) is offline · Open Oflo on ServerPC to reconnect"
                : "Local AI engine is stopped · Start Oflo engine or pick a model in MODELS & SLOTS");
    }

    private async Task ProbeTargetAsync(OfloConfig cfg, InferenceTargetInfo target)
    {
        string activeModel = target.ConfiguredModelTag;
        string engineLabel = "";
        string poolSummary = cfg.Role == OfloRole.Cluster ? "Cluster Mode" : cfg.Role.ToString();
        bool routerOnline = false;
        bool openAiModelsOnline = false;
        bool ofloMonitorOnline = !target.IsRemoteHost;

        try
        {
            using var probeCts = new CancellationTokenSource(TimeSpan.FromSeconds(3));
            // 1. Check Oflo Monitor :11435 on remote host so TEST status matches main dashboard & sidebar 1:1
            if (target.IsRemoteHost && cfg.LanHost != null && !string.IsNullOrWhiteSpace(cfg.LanHost.Ip))
            {
                int monPort = cfg.LanHost.MonitorPort is >= 1024 and <= 65535 ? cfg.LanHost.MonitorPort : 11435;
                try
                {
                    using var infoResp = await SharedHttp
                        .GetAsync($"http://{cfg.LanHost.Ip.Trim()}:{monPort}/oflo/info", probeCts.Token)
                        .ConfigureAwait(false);
                    ofloMonitorOnline = infoResp.IsSuccessStatusCode;
                }
                catch
                {
                    ofloMonitorOnline = false;
                }
            }

            // 2. Try Oflo Rust jstack-router /router/status
            try
            {
                using var resp = await SharedHttp.GetAsync(target.RouterStatusUrl, probeCts.Token).ConfigureAwait(false);
                if (resp.IsSuccessStatusCode)
                {
                    string json = await resp.Content.ReadAsStringAsync(probeCts.Token).ConfigureAwait(false);
                    using var doc = JsonDocument.Parse(json);
                    routerOnline = true;
                    if (doc.RootElement.TryGetProperty("model", out var mEl) && mEl.ValueKind == JsonValueKind.String)
                    {
                        string m = (mEl.GetString() ?? "").Trim();
                        if (!string.IsNullOrEmpty(m)) activeModel = m;
                    }
                    if (doc.RootElement.TryGetProperty("engine", out var eEl) && eEl.ValueKind == JsonValueKind.String)
                        engineLabel = (eEl.GetString() ?? "").Trim();
                }
            }
            catch { }

            // 3. Fallback to OpenAI-compatible /v1/models (detects raw Ollama even when Oflo on ServerPC is closed)
            if (!routerOnline || string.IsNullOrWhiteSpace(activeModel))
            {
                try
                {
                    using var resp = await SharedHttp.GetAsync(target.ModelsUrl, probeCts.Token).ConfigureAwait(false);
                    if (resp.IsSuccessStatusCode)
                    {
                        string json = await resp.Content.ReadAsStringAsync(probeCts.Token).ConfigureAwait(false);
                        using var doc = JsonDocument.Parse(json);
                        openAiModelsOnline = true;
                        if (string.IsNullOrWhiteSpace(activeModel)
                            && doc.RootElement.TryGetProperty("data", out var dataEl)
                            && dataEl.ValueKind == JsonValueKind.Array
                            && dataEl.GetArrayLength() > 0
                            && dataEl[0].TryGetProperty("id", out var idEl)
                            && idEl.ValueKind == JsonValueKind.String)
                        {
                            activeModel = (idEl.GetString() ?? "").Trim();
                        }
                        if (string.IsNullOrWhiteSpace(engineLabel))
                            engineLabel = "Ollama";
                    }
                }
                catch { }
            }

            // 4. Read live cluster pool topology if available from StatsPoller
            var clusterSnap = App.Instance?.StatsPoller?.LatestClusterStatus;
            if (clusterSnap != null && clusterSnap.Active && ofloMonitorOnline)
            {
                string mode = string.IsNullOrWhiteSpace(clusterSnap.OrchestratorPhase)
                    ? clusterSnap.InferencePoolMode.ToString()
                    : clusterSnap.OrchestratorPhase;
                string devs = clusterSnap.DeviceOrder is { Count: > 0 }
                    ? $" ({string.Join(" + ", clusterSnap.DeviceOrder)})"
                    : "";
                poolSummary = $"Cluster {mode}{devs}";
            }
            else if (target.IsRemoteHost && !ofloMonitorOnline)
            {
                poolSummary = "Oflo ServerPC Offline";
            }
        }
        catch { }

        var (pillText, isOnline, isWarn, statusNote) = ClassifyTargetAvailability(
            routerOnline,
            openAiModelsOnline,
            ofloMonitorOnline,
            target.IsRemoteHost,
            target.HostLabel);

        _resolvedModelTag = activeModel;
        await Dispatcher.InvokeAsync(() =>
        {
            string modelDisplay = string.IsNullOrWhiteSpace(activeModel) ? "auto-detect" : activeModel;
            string engPart = string.IsNullOrWhiteSpace(engineLabel) ? "" : $" · Engine: {engineLabel}";
            TargetClusterInfoText.Text = isOnline
                ? $"Model: {modelDisplay}{engPart} · {poolSummary}"
                : $"{statusNote} · Model: {modelDisplay}";
            SetStatusPill(pillText, isOk: isOnline, isWarn: isWarn);
        });
    }

    private void SetStatusPill(string text, bool isOk, bool isWarn)
    {
        StatusPillText.Text = text;
        if (isWarn)
        {
            StatusPillBorder.SetResourceReference(Border.BackgroundProperty, "TintWarningBg");
            StatusPillBorder.SetResourceReference(Border.BorderBrushProperty, "SignalWarning");
            StatusPillText.SetResourceReference(TextBlock.ForegroundProperty, "SignalWarning");
        }
        else if (isOk)
        {
            StatusPillBorder.SetResourceReference(Border.BackgroundProperty, "TintLocalBg");
            StatusPillBorder.SetResourceReference(Border.BorderBrushProperty, "SignalLocal");
            StatusPillText.SetResourceReference(TextBlock.ForegroundProperty, "SignalLocal");
        }
        else
        {
            StatusPillBorder.SetResourceReference(Border.BackgroundProperty, "TintDangerBg");
            StatusPillBorder.SetResourceReference(Border.BorderBrushProperty, "SignalDanger");
            StatusPillText.SetResourceReference(TextBlock.ForegroundProperty, "SignalDanger");
        }
    }

    internal static int? ParseMaxTokensInput(string? raw)
    {
        string s = (raw ?? "").Trim();
        if (string.IsNullOrEmpty(s)
            || string.Equals(s, "unlimited", StringComparison.OrdinalIgnoreCase)
            || string.Equals(s, "none", StringComparison.OrdinalIgnoreCase)
            || string.Equals(s, "max", StringComparison.OrdinalIgnoreCase)
            || string.Equals(s, "0", StringComparison.Ordinal))
        {
            return null;
        }
        if (int.TryParse(s, NumberStyles.Integer, CultureInfo.InvariantCulture, out int n) && n > 0)
            return Math.Clamp(n, 16, 32768);
        return 2048;
    }

    private int? GetSelectedMaxTokens()
    {
        string raw = MaxTokensCombo.IsEditable && !string.IsNullOrWhiteSpace(MaxTokensCombo.Text)
            ? MaxTokensCombo.Text
            : (MaxTokensCombo.SelectedItem is ComboBoxItem item ? item.Content?.ToString() ?? "" : "");
        return ParseMaxTokensInput(raw);
    }

    private void ResetMaxTokens_Click(object sender, RoutedEventArgs e)
    {
        MaxTokensCombo.SelectedIndex = 7; // Unlimited
        MaxTokensCombo.Text = "Unlimited";
    }

    private void SetRunningUi(bool running)
    {
        _isRunning = running;
        SendPromptBtn.IsEnabled = !running;
        if (ParallelTestBtn != null) ParallelTestBtn.IsEnabled = !running;
        StopPromptBtn.IsEnabled = running;
        RefreshTargetBtn.IsEnabled = !running;
    }

    private void CancelActiveRun()
    {
        var cts = Interlocked.Exchange(ref _activeRunCts, null);
        if (cts != null)
        {
            try { cts.Cancel(); } catch { }
            try { cts.Dispose(); } catch { }
        }
    }

    private void RefreshTarget_Click(object sender, RoutedEventArgs e) => RefreshStatus();

    private void PresetPrompt_Click(object sender, RoutedEventArgs e)
    {
        if (sender is Button btn && btn.Tag is string preset && !string.IsNullOrWhiteSpace(preset))
        {
            PromptInputBox.Text = preset;
            PromptInputBox.Focus();
            PromptInputBox.CaretIndex = PromptInputBox.Text.Length;
        }
    }

    private void PromptInputBox_PreviewKeyDown(object sender, KeyEventArgs e)
    {
        if (e.Key == Key.Enter && (Keyboard.Modifiers & ModifierKeys.Control) == ModifierKeys.Control)
        {
            e.Handled = true;
            if (!_isRunning)
                SendPrompt_Click(sender, e);
        }
    }

    private void StopPrompt_Click(object sender, RoutedEventArgs e)
    {
        CancelActiveRun();
        SetRunningUi(false);
        MetricsSummaryText.Text = "STOPPED · Prompt generation cancelled by user.";
    }

    private void ClearOutput_Click(object sender, RoutedEventArgs e)
    {
        if (_isRunning) return;
        OutputBox.Text = "";
        MetricsSummaryText.Text = "READY · Send a prompt above to measure first-token latency, output tokens, and tok/s.";
    }

    private void CopyOutput_Click(object sender, RoutedEventArgs e)
    {
        try
        {
            if (!string.IsNullOrEmpty(OutputBox.Text))
                Clipboard.SetText(OutputBox.Text);
        }
        catch { }
    }

    private void SendPrompt_Click(object sender, RoutedEventArgs e)
    {
        string prompt = (PromptInputBox.Text ?? "").Trim();
        if (string.IsNullOrEmpty(prompt))
        {
            MetricsSummaryText.Text = "Enter a prompt above first.";
            PromptInputBox.Focus();
            return;
        }

        CancelActiveRun();
        var cts = new CancellationTokenSource(TimeSpan.FromSeconds(600));
        _activeRunCts = cts;
        int? maxTokens = GetSelectedMaxTokens();
        var cfg = _configStore?.Load() ?? OfloConfig.Default;
        var target = ResolveInferenceTarget(cfg);
        string modelToRequest = !string.IsNullOrWhiteSpace(_resolvedModelTag)
            ? _resolvedModelTag
            : (!string.IsNullOrWhiteSpace(target.ConfiguredModelTag) ? target.ConfiguredModelTag : "default");

        SetRunningUi(true);
        OutputBox.Text = "";
        string limitLabel = maxTokens.HasValue ? $"{maxTokens.Value} max tok" : "unlimited tok";
        MetricsSummaryText.Text = $"SENDING · Waiting for first token from {target.HostLabel} ({modelToRequest} · {limitLabel})...";

        _ = RunPromptStreamAsync(target, modelToRequest, prompt, maxTokens, cts.Token);
    }

    private void ParallelTest_Click(object sender, RoutedEventArgs e)
    {
        string basePrompt = (PromptInputBox.Text ?? "").Trim();
        if (string.IsNullOrEmpty(basePrompt))
            basePrompt = "Explain in 6 concise technical bullet points how parallel multi-GPU inference scales LLM throughput.";

        CancelActiveRun();
        var cts = new CancellationTokenSource(TimeSpan.FromSeconds(600));
        _activeRunCts = cts;
        int? maxTokens = GetSelectedMaxTokens();
        var cfg = _configStore?.Load() ?? OfloConfig.Default;
        var target = ResolveInferenceTarget(cfg);
        string modelToRequest = !string.IsNullOrWhiteSpace(_resolvedModelTag)
            ? _resolvedModelTag
            : (!string.IsNullOrWhiteSpace(target.ConfiguredModelTag) ? target.ConfiguredModelTag : "default");

        SetRunningUi(true);
        OutputBox.Text = "";
        MetricsSummaryText.Text = $"PARALLEL 2-GPU TEST · Firing 2 simultaneous streams to {target.HostLabel} ({modelToRequest})...";

        _ = RunParallelDualStreamAsync(target, modelToRequest, basePrompt, maxTokens, cts.Token);
    }

    private async Task RunParallelDualStreamAsync(
        InferenceTargetInfo target,
        string modelName,
        string basePrompt,
        int? maxTokens,
        CancellationToken ct)
    {
        var sw = Stopwatch.StartNew();
        string nonceA = Guid.NewGuid().ToString("N")[..6];
        string nonceB = Guid.NewGuid().ToString("N")[..6];
        string promptA = $"[Stream-A {nonceA}] {basePrompt}";
        string promptB = $"[Stream-B {nonceB}] {basePrompt} Focus on hardware memory bandwidth and latency tradeoffs.";

        async Task<(bool Ok, string Text, int Tokens, double TtftMs, double Tps, string Error)> RunOneAsync(string promptText)
        {
            var oneSw = Stopwatch.StartNew();
            double ttft = -1;
            int chunks = 0;
            int? serverToks = null;
            double? reportedTps = null;
            var content = new StringBuilder();
            var reasoning = new StringBuilder();
            try
            {
                var payload = new Dictionary<string, object?>
                {
                    ["model"] = modelName,
                    ["messages"] = new[] { new { role = "user", content = promptText } },
                    ["temperature"] = 0.25,
                    ["stream"] = true
                };
                if (maxTokens.HasValue)
                    payload["max_tokens"] = maxTokens.Value;

                using var req = new HttpRequestMessage(HttpMethod.Post, target.ChatCompletionsUrl)
                {
                    Content = new StringContent(JsonSerializer.Serialize(payload), Encoding.UTF8, "application/json")
                };
                req.Headers.Accept.Add(new MediaTypeWithQualityHeaderValue("text/event-stream"));
                using var resp = await SharedHttp.SendAsync(req, HttpCompletionOption.ResponseHeadersRead, ct).ConfigureAwait(false);
                if (!resp.IsSuccessStatusCode)
                    return (false, "", 0, -1, 0, $"HTTP {(int)resp.StatusCode} ({resp.ReasonPhrase})");

                await using var stream = await resp.Content.ReadAsStreamAsync(ct).ConfigureAwait(false);
                using var cancelReg = ct.Register(() => { try { stream.Dispose(); } catch { } try { resp.Dispose(); } catch { } });
                using var reader = new StreamReader(stream, Encoding.UTF8);
                while (!ct.IsCancellationRequested)
                {
                    string? line = await reader.ReadLineAsync().ConfigureAwait(false);
                    if (line == null) break;
                    var delta = TryExtractStreamDelta(line);
                    if (delta.IsDone) break;
                    if (delta.CompletionTokens.HasValue) serverToks = delta.CompletionTokens;
                    if (delta.ReportedTokPerSec.HasValue) reportedTps = delta.ReportedTokPerSec;
                    if (!string.IsNullOrEmpty(delta.ContentDelta)) { content.Append(delta.ContentDelta); chunks++; if (ttft < 0) ttft = oneSw.Elapsed.TotalMilliseconds; }
                    else if (!string.IsNullOrEmpty(delta.ReasoningDelta)) { reasoning.Append(delta.ReasoningDelta); chunks++; if (ttft < 0) ttft = oneSw.Elapsed.TotalMilliseconds; }
                }
                int finalToks = serverToks ?? chunks;
                double genSec = ttft > 0 ? Math.Max(0.05, (oneSw.Elapsed.TotalMilliseconds - ttft) / 1000.0) : Math.Max(0.05, oneSw.Elapsed.TotalSeconds);
                double tps = reportedTps ?? (finalToks / genSec);
                return (true, BuildDisplayOutput(content, reasoning), finalToks, ttft, tps, "");
            }
            catch (Exception ex)
            {
                return (false, "", chunks, ttft, 0, ex.Message);
            }
        }

        try
        {
            var t1 = RunOneAsync(promptA);
            var t2 = RunOneAsync(promptB);
            var results = await Task.WhenAll(t1, t2).ConfigureAwait(false);
            var r1 = results[0];
            var r2 = results[1];
            double wallSec = Math.Max(0.05, sw.Elapsed.TotalSeconds);
            int totalToks = r1.Tokens + r2.Tokens;
            double combinedTps = totalToks / wallSec;

            await Dispatcher.InvokeAsync(() =>
            {
                string s1 = r1.Ok ? $"{r1.Tokens} tok · TTFT {r1.TtftMs:0}ms · {r1.Tps:0.0} tok/s" : $"ERR: {r1.Error}";
                string s2 = r2.Ok ? $"{r2.Tokens} tok · TTFT {r2.TtftMs:0}ms · {r2.Tps:0.0} tok/s" : $"ERR: {r2.Error}";
                MetricsSummaryText.Text = $"PARALLEL DONE · Combined {combinedTps:0.1} tok/s ({totalToks} tok in {wallSec:0.2}s) | GPU-A [{s1}] | GPU-B [{s2}]";
                OutputBox.Text = $"=== STREAM A ({s1}) ===\n{r1.Text}\n\n=== STREAM B ({s2}) ===\n{r2.Text}";
                SetStatusPill(r1.Ok && r2.Ok ? "ONLINE" : "PARTIAL", isOk: r1.Ok && r2.Ok, isWarn: r1.Ok || r2.Ok);
            });
        }
        finally
        {
            await Dispatcher.InvokeAsync(() => SetRunningUi(false));
        }
    }

    private async Task RunPromptStreamAsync(
        InferenceTargetInfo target,
        string modelName,
        string prompt,
        int? maxTokens,
        CancellationToken ct)
    {
        var sw = Stopwatch.StartNew();
        double? ttftMs = null;
        int streamedChunks = 0;
        int? serverCompletionTokens = null;
        double? serverTps = null;
        string actualModel = modelName;
        var contentBuf = new StringBuilder();
        var reasoningBuf = new StringBuilder();
        long lastUiFlushMs = 0;

        try
        {
            var payload = new Dictionary<string, object?>
            {
                ["model"] = modelName,
                ["messages"] = new[]
                {
                    new { role = "user", content = prompt }
                },
                ["temperature"] = 0.2,
                ["stream"] = true
            };
            if (maxTokens.HasValue)
            {
                payload["max_tokens"] = maxTokens.Value;
            }

            string jsonBody = JsonSerializer.Serialize(payload);
            using var req = new HttpRequestMessage(HttpMethod.Post, target.ChatCompletionsUrl)
            {
                Content = new StringContent(jsonBody, Encoding.UTF8, "application/json")
            };
            req.Headers.Accept.Add(new MediaTypeWithQualityHeaderValue("text/event-stream"));
            req.Headers.Accept.Add(new MediaTypeWithQualityHeaderValue("application/json"));

            using var resp = await SharedHttp.SendAsync(req, HttpCompletionOption.ResponseHeadersRead, ct).ConfigureAwait(false);
            if (!resp.IsSuccessStatusCode)
            {
                string errBody = "";
                try { errBody = (await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false)).Trim(); } catch { }
                if (errBody.Length > 360) errBody = errBody[..360] + "...";
                string errMsg = $"HTTP {(int)resp.StatusCode} ({resp.ReasonPhrase}) from {target.ChatCompletionsUrl}"
                    + (string.IsNullOrWhiteSpace(errBody) ? "" : $"\n{errBody}");
                await Dispatcher.InvokeAsync(() =>
                {
                    OutputBox.Text = errMsg;
                    MetricsSummaryText.Text = FormatMetricsSummary("ERROR", actualModel, null, 0, null, sw.Elapsed.TotalSeconds);
                    SetStatusPill("ERROR", isOk: false, isWarn: false);
                });
                return;
            }

            string mediaType = resp.Content.Headers.ContentType?.MediaType ?? "";
            bool isEventStream = mediaType.Contains("event-stream", StringComparison.OrdinalIgnoreCase);

            if (!isEventStream)
            {
                string fullBody = await resp.Content.ReadAsStringAsync(ct).ConfigureAwait(false);
                var parsed = ParseChatCompletionJson(fullBody);
                ttftMs = sw.Elapsed.TotalMilliseconds;
                if (!string.IsNullOrWhiteSpace(parsed.ModelName)) actualModel = parsed.ModelName!;
                if (!string.IsNullOrEmpty(parsed.ContentDelta)) contentBuf.Append(parsed.ContentDelta);
                else if (!string.IsNullOrEmpty(parsed.ReasoningDelta)) contentBuf.Append(parsed.ReasoningDelta);
                serverCompletionTokens = parsed.CompletionTokens;
                serverTps = parsed.ReportedTokPerSec;
                streamedChunks = serverCompletionTokens ?? Math.Max(1, contentBuf.Length / 4);
            }
            else
            {
                await using var stream = await resp.Content.ReadAsStreamAsync(ct).ConfigureAwait(false);
                // On net6.0-windows, StreamReader.ReadLineAsync() ignores CancellationToken; disposing the stream on cancel aborts immediately.
                using var cancelReg = ct.Register(() =>
                {
                    try { stream.Dispose(); } catch { }
                    try { resp.Dispose(); } catch { }
                });
                using var reader = new StreamReader(stream, Encoding.UTF8);

                while (!ct.IsCancellationRequested)
                {
                    string? line = await reader.ReadLineAsync().ConfigureAwait(false);
                    if (line == null) break;

                    var delta = TryExtractStreamDelta(line);
                    if (delta.IsDone) break;

                    if (!string.IsNullOrWhiteSpace(delta.ModelName))
                        actualModel = delta.ModelName!;
                    if (delta.CompletionTokens.HasValue)
                        serverCompletionTokens = delta.CompletionTokens;
                    if (delta.ReportedTokPerSec.HasValue)
                        serverTps = delta.ReportedTokPerSec;

                    bool gotText = false;
                    if (!string.IsNullOrEmpty(delta.ContentDelta))
                    {
                        contentBuf.Append(delta.ContentDelta);
                        streamedChunks++;
                        gotText = true;
                    }
                    else if (!string.IsNullOrEmpty(delta.ReasoningDelta))
                    {
                        reasoningBuf.Append(delta.ReasoningDelta);
                        streamedChunks++;
                        gotText = true;
                    }

                    if (gotText && !ttftMs.HasValue)
                        ttftMs = sw.Elapsed.TotalMilliseconds;

                    long nowMs = sw.ElapsedMilliseconds;
                    if (gotText && (nowMs - lastUiFlushMs >= 45 || streamedChunks <= 2))
                    {
                        lastUiFlushMs = nowMs;
                        string display = BuildDisplayOutput(contentBuf, reasoningBuf);
                        double genSec = ttftMs.HasValue ? Math.Max(0.05, (nowMs - ttftMs.Value) / 1000.0) : Math.Max(0.05, nowMs / 1000.0);
                        int estTok = serverCompletionTokens ?? streamedChunks;
                        double liveTps = serverTps ?? (estTok / genSec);
                        string metrics = FormatMetricsSummary("STREAMING", actualModel, ttftMs, estTok, liveTps, nowMs / 1000.0);

                        await Dispatcher.InvokeAsync(() =>
                        {
                            OutputBox.Text = display;
                            OutputBox.ScrollToEnd();
                            MetricsSummaryText.Text = metrics;
                        });
                    }
                }
            }

            sw.Stop();
            int finalTokens = serverCompletionTokens ?? streamedChunks;
            double decodeSec = ttftMs.HasValue
                ? Math.Max(0.05, (sw.Elapsed.TotalMilliseconds - ttftMs.Value) / 1000.0)
                : Math.Max(0.05, sw.Elapsed.TotalSeconds);
            double? finalTps = serverTps ?? (finalTokens > 0 ? finalTokens / decodeSec : (double?)null);
            string finalText = BuildDisplayOutput(contentBuf, reasoningBuf);
            if (string.IsNullOrWhiteSpace(finalText))
                finalText = "(Model returned an empty response.)";

            string finalMetrics = FormatMetricsSummary("DONE", actualModel, ttftMs, finalTokens, finalTps, sw.Elapsed.TotalSeconds);
            await Dispatcher.InvokeAsync(() =>
            {
                OutputBox.Text = finalText;
                OutputBox.ScrollToEnd();
                MetricsSummaryText.Text = finalMetrics;
                SetStatusPill("ONLINE", isOk: true, isWarn: false);
            });
        }
        catch (OperationCanceledException)
        {
            await Dispatcher.InvokeAsync(() =>
            {
                if (OutputBox.Text.Length == 0 && contentBuf.Length > 0)
                    OutputBox.Text = BuildDisplayOutput(contentBuf, reasoningBuf);
                MetricsSummaryText.Text = FormatMetricsSummary("CANCELLED", actualModel, ttftMs, serverCompletionTokens ?? streamedChunks, null, sw.Elapsed.TotalSeconds);
            });
        }
        catch (Exception ex)
        {
            await Dispatcher.InvokeAsync(() =>
            {
                OutputBox.Text = $"Could not reach {target.ChatCompletionsUrl}\n{ex.Message}\n\nCheck that your local AI or paired Server PC is running in Oflo.";
                MetricsSummaryText.Text = FormatMetricsSummary("UNREACHABLE", actualModel, null, 0, null, sw.Elapsed.TotalSeconds);
                SetStatusPill("OFFLINE", isOk: false, isWarn: false);
            });
        }
        finally
        {
            await Dispatcher.InvokeAsync(() => SetRunningUi(false));
        }
    }

    private static string BuildDisplayOutput(StringBuilder contentBuf, StringBuilder reasoningBuf)
    {
        if (contentBuf.Length > 0)
            return contentBuf.ToString();
        if (reasoningBuf.Length > 0)
            return $"[thinking]\n{reasoningBuf}";
        return "";
    }
}
