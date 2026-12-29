using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Net.Http;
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

public partial class QuickTestSettingsPanel : UserControl
{
    private static readonly HttpClient SharedHttp = new(new SocketsHttpHandler
    {
        UseProxy = false,
        PooledConnectionLifetime = TimeSpan.FromMinutes(10),
        PooledConnectionIdleTimeout = TimeSpan.FromSeconds(90),
        MaxConnectionsPerServer = 8
    }) { Timeout = Timeout.InfiniteTimeSpan };
    private OfloConfigStore? _configStore;
    private CancellationTokenSource? _activeCts;
    private CancellationTokenSource? _probeCts;
    private long _probeSeq;
    private long _activeRequestId;
    private readonly List<Dictionary<string, string>> _history = new();
    private string _sessionPrefixHash = NewSessionHash();
    private string _routerBaseUrl = "http://127.0.0.1:11434";
    private string _monitorHost = "127.0.0.1";
    private int _monitorPort = 11435;
    private bool _isUnpairedClient;
    private string _lastAutoModel = "";
    private string _historyModel = "";

    private static string NewSessionHash() => Guid.NewGuid().ToString("N")[..16];

    public QuickTestSettingsPanel()
    {
        InitializeComponent();
        Unloaded += (_, _) => CancelActive();
    }

    public void Configure(OfloConfigStore? configStore)
    {
        if (_configStore != null)
            _configStore.ConfigChanged -= OnConfigChanged;
        _configStore = configStore;
        if (_configStore != null)
            _configStore.ConfigChanged += OnConfigChanged;
    }

    private void OnConfigChanged(OfloConfig cfg)
    {
        _ = Dispatcher.BeginInvoke(RefreshView);
    }

    public void CancelActive()
    {
        Interlocked.Increment(ref _activeRequestId);
        try { _activeCts?.Cancel(); } catch { }
        try { _probeCts?.Cancel(); } catch { }
    }

    public void RefreshView()
    {
        ResolveTargetFromConfig();
        _ = ProbeEndpointAsync();
    }

    private void ResolveTargetFromConfig()
    {
        var cfg = _configStore?.Load();
        var targetMode = cfg != null ? OfloConfigStore.ResolveEngineTargetMode(cfg) : EngineTargetMode.LocalEngine;
        _isUnpairedClient = targetMode == EngineTargetMode.ClientUnpaired;
        if (targetMode == EngineTargetMode.ClientPaired && cfg?.LanHost != null)
        {
            string? liveIp = App.Instance?.StatsPoller?.ActiveServerHost;
            string ip = !string.IsNullOrWhiteSpace(liveIp)
                && !string.Equals(liveIp.Trim(), "127.0.0.1", StringComparison.Ordinal)
                && !string.Equals(liveIp.Trim(), "localhost", StringComparison.OrdinalIgnoreCase)
                ? liveIp.Trim()
                : cfg.LanHost.Ip.Trim();
            int rPort = cfg.LanHost.RouterPort > 0 ? cfg.LanHost.RouterPort : 11434;
            _routerBaseUrl = $"http://{ip}:{rPort}";
            _monitorHost = ip;
            _monitorPort = cfg.LanHost.MonitorPort > 0 ? cfg.LanHost.MonitorPort : 11435;
        }
        else if (targetMode == EngineTargetMode.LocalEngine)
        {
            _routerBaseUrl = "http://127.0.0.1:11434";
            _monitorHost = "127.0.0.1";
            _monitorPort = 11435;
        }
        else
        {
            _routerBaseUrl = "";
            _monitorHost = "";
            _monitorPort = 11435;
        }

        SetSendControlsEnabled(_activeCts == null && !_isUnpairedClient);
        if (_isUnpairedClient)
        {
            TargetEndpointText.Text = "Not paired with Main Server PC · Pair in Network & Cluster first.";
            MetricsBadgeText.Text = "Unpaired";
            return;
        }

        string cfgModel = cfg?.ActiveModel.Tag?.Trim() ?? "";
        if (!string.IsNullOrWhiteSpace(cfgModel)
            && (string.IsNullOrWhiteSpace(ModelTagBox.Text)
                || string.Equals(ModelTagBox.Text.Trim(), _lastAutoModel, StringComparison.OrdinalIgnoreCase)))
        {
            ModelTagBox.Text = cfgModel;
            _lastAutoModel = cfgModel;
        }
    }

    private void SetSendControlsEnabled(bool enabled)
    {
        if (SendBtn != null) SendBtn.IsEnabled = enabled;
        if (PresetPingBtn != null) PresetPingBtn.IsEnabled = enabled;
        if (PresetCodeBtn != null) PresetCodeBtn.IsEnabled = enabled;
        if (PresetMathBtn != null) PresetMathBtn.IsEnabled = enabled;
    }

    private async Task ProbeEndpointAsync()
    {
        if (!IsInitialized || _isUnpairedClient || string.IsNullOrWhiteSpace(_routerBaseUrl)) return;
        long seq = Interlocked.Increment(ref _probeSeq);
        try { _probeCts?.Cancel(); } catch { }
        try { _probeCts?.Dispose(); } catch { }
        var cts = new CancellationTokenSource(TimeSpan.FromSeconds(4));
        _probeCts = cts;
        string routerUrl = _routerBaseUrl;
        string monHost = _monitorHost;
        int monPort = _monitorPort;

        TargetEndpointText.Text = $"Probing {routerUrl}...";

        var infoTask = Task.Run(async () =>
        {
            try
            {
                using var infoResp = await SharedHttp.GetAsync($"http://{monHost}:{monPort}/oflo/info", cts.Token).ConfigureAwait(false);
                if (infoResp.IsSuccessStatusCode)
                {
                    using var doc = JsonDocument.Parse(await infoResp.Content.ReadAsStringAsync(cts.Token).ConfigureAwait(false));
                    if (doc.RootElement.TryGetProperty("activeModel", out var am))
                        return am.GetString() ?? "";
                }
            }
            catch { }
            return "";
        }, cts.Token);

        var statusTask = Task.Run(async () =>
        {
            bool routerReachable = false;
            bool engineHealthy = false;
            bool rpcReconfiguring = false;
            bool trainingLocked = false;
            string modelFound = "";
            try
            {
                using var hResp = await SharedHttp.GetAsync($"{routerUrl}/router/health", cts.Token).ConfigureAwait(false);
                routerReachable = true;
                engineHealthy = hResp.IsSuccessStatusCode;
            }
            catch { }
            try
            {
                using var sResp = await SharedHttp.GetAsync($"{routerUrl}/router/status", cts.Token).ConfigureAwait(false);
                if (sResp.IsSuccessStatusCode)
                {
                    routerReachable = true;
                    using var doc = JsonDocument.Parse(await sResp.Content.ReadAsStringAsync(cts.Token).ConfigureAwait(false));
                    var root = doc.RootElement;
                    if (root.TryGetProperty("model", out var mEl) && mEl.ValueKind == JsonValueKind.String)
                        modelFound = mEl.GetString() ?? "";
                    if (root.TryGetProperty("rpcReconfiguring", out var rcEl) && rcEl.ValueKind == JsonValueKind.True)
                        rpcReconfiguring = true;
                    if (root.TryGetProperty("locked", out var lkEl) && lkEl.ValueKind == JsonValueKind.True)
                        trainingLocked = true;
                    if (!engineHealthy && root.TryGetProperty("engineHealthy", out var ehEl) && ehEl.ValueKind == JsonValueKind.True)
                        engineHealthy = true;
                }
            }
            catch { }
            return (routerReachable, engineHealthy, rpcReconfiguring, trainingLocked, modelFound);
        }, cts.Token);

        await Task.WhenAll(infoTask, statusTask).ConfigureAwait(false);
        if (seq != Interlocked.Read(ref _probeSeq) || cts.IsCancellationRequested) return;

        string activeTag = infoTask.Result;
        var (routerReachable, engineHealthy, rpcReconfiguring, trainingLocked, modelFound) = statusTask.Result;
        string bestModel = !string.IsNullOrWhiteSpace(modelFound) ? modelFound : activeTag;

        await Dispatcher.InvokeAsync(() =>
        {
            if (seq != Interlocked.Read(ref _probeSeq)) return;
            if (!string.IsNullOrWhiteSpace(bestModel)
                && (string.IsNullOrWhiteSpace(ModelTagBox.Text)
                    || string.Equals(ModelTagBox.Text.Trim(), _lastAutoModel, StringComparison.OrdinalIgnoreCase)))
            {
                ModelTagBox.Text = bestModel;
                _lastAutoModel = bestModel;
            }
            if (trainingLocked)
                TargetEndpointText.Text = $"Target {routerUrl} · Paused (LoRA training active)";
            else if (rpcReconfiguring)
                TargetEndpointText.Text = $"Target {routerUrl} · Engine loading / reconfiguring...";
            else if (engineHealthy)
                TargetEndpointText.Text = !string.IsNullOrWhiteSpace(bestModel)
                    ? $"Connected to {routerUrl} · Ready ({bestModel})"
                    : $"Connected to {routerUrl} · Ready";
            else if (routerReachable)
                TargetEndpointText.Text = $"Target {routerUrl} · Engine starting or offline ({(string.IsNullOrWhiteSpace(bestModel) ? "no model" : bestModel)})";
            else
                TargetEndpointText.Text = $"Target {routerUrl} · Router unreachable";
        });
    }

    private void ProbeBtn_Click(object sender, RoutedEventArgs e) => RefreshView();

    private void ClearBtn_Click(object sender, RoutedEventArgs e)
    {
        Interlocked.Increment(ref _activeRequestId);
        try { _activeCts?.Cancel(); } catch { }
        _history.Clear();
        _sessionPrefixHash = NewSessionHash();
        TranscriptBox.Text = "";
        MetricsBadgeText.Text = "Cleared";
    }

    private void PresetPing_Click(object sender, RoutedEventArgs e) => _ = SendPromptAsync("Reply with OK and your model name in one short sentence.", 64, clearComposer: false);
    private void PresetCode_Click(object sender, RoutedEventArgs e) => _ = SendPromptAsync("Write a concise Python FizzBuzz function for 1..20.", 256, clearComposer: false);
    private void PresetMath_Click(object sender, RoutedEventArgs e) => _ = SendPromptAsync("What is 37 * 43? Show one short line of work.", 128, clearComposer: false);

    private void PromptBox_KeyDown(object sender, KeyEventArgs e)
    {
        if (e.Key == Key.Enter && (Keyboard.Modifiers & ModifierKeys.Shift) == 0)
        {
            e.Handled = true;
            if (_activeCts == null && !_isUnpairedClient)
                _ = SendPromptAsync(PromptBox.Text, 1024, clearComposer: true);
        }
    }

    private void SendBtn_Click(object sender, RoutedEventArgs e) => _ = SendPromptAsync(PromptBox.Text, 1024, clearComposer: true);
    private void StopBtn_Click(object sender, RoutedEventArgs e) => _activeCts?.Cancel();

    private async Task SendPromptAsync(string rawPrompt, int maxTokens, bool clearComposer = true)
    {
        string prompt = (rawPrompt ?? "").Trim();
        if (string.IsNullOrEmpty(prompt) || _activeCts != null) return;

        ResolveTargetFromConfig();
        if (_isUnpairedClient || string.IsNullOrWhiteSpace(_routerBaseUrl)) return;

        string model = string.IsNullOrWhiteSpace(ModelTagBox.Text) ? "default" : ModelTagBox.Text.Trim();
        if (!string.IsNullOrEmpty(_historyModel) && !string.Equals(_historyModel, model, StringComparison.OrdinalIgnoreCase))
        {
            _history.Clear();
            _sessionPrefixHash = NewSessionHash();
        }
        _historyModel = model;

        if (clearComposer) PromptBox.Text = "";
        var userTurn = new Dictionary<string, string> { ["role"] = "user", ["content"] = prompt };
        _history.Add(userTurn);
        while (_history.Count > 16)
            _history.RemoveAt(0);

        var sb = new StringBuilder(TranscriptBox.Text.StartsWith("Send a prompt", StringComparison.Ordinal) ? "" : TranscriptBox.Text);
        if (sb.Length > 0) sb.AppendLine().AppendLine();
        sb.AppendLine($"YOU: {prompt}").Append("MODEL: ");
        TranscriptBox.Text = sb.ToString();
        TranscriptBox.ScrollToEnd();

        long reqId = Interlocked.Increment(ref _activeRequestId);
        SetSendControlsEnabled(false);
        StopBtn.Visibility = Visibility.Visible;
        MetricsBadgeText.Text = "Connecting...";
        var cts = new CancellationTokenSource(TimeSpan.FromMinutes(10));
        _activeCts = cts;

        var sw = Stopwatch.StartNew();
        double? ttftSec = null;
        int chunks = 0;
        var answerBuf = new StringBuilder();
        var thinkingBuf = new StringBuilder();
        var pendingUiText = new StringBuilder();
        long lastUiFlushMs = 0;
        bool flushedFirstToken = false;
        string routerUrl = _routerBaseUrl;
        string prefixHash = _sessionPrefixHash;
        var historySnapshot = new List<Dictionary<string, string>>(_history);

        void FlushBufferedUi(bool force, double? ttftVal, int tokCount, double elapsedSec)
        {
            string deltaText;
            lock (pendingUiText)
            {
                if (!force && pendingUiText.Length == 0) return;
                deltaText = pendingUiText.ToString();
                pendingUiText.Clear();
            }
            var priority = !flushedFirstToken
                ? System.Windows.Threading.DispatcherPriority.Render
                : System.Windows.Threading.DispatcherPriority.Background;
            flushedFirstToken = true;
            _ = Dispatcher.BeginInvoke(new Action(() =>
            {
                if (reqId != Interlocked.Read(ref _activeRequestId)) return;
                if (!string.IsNullOrEmpty(deltaText))
                {
                    TranscriptBox.AppendText(deltaText);
                    TranscriptBox.ScrollToEnd();
                }
                if (ttftVal.HasValue)
                {
                    double genSec = Math.Max(0.001, elapsedSec - ttftVal.Value);
                    double tps = tokCount / genSec;
                    MetricsBadgeText.Text = string.Create(
                        CultureInfo.InvariantCulture,
                        $"TTFT {ttftVal.Value:F2}s · {tps:F1} tok/s · {tokCount} tok");
                }
            }), priority);
        }

        try
        {
            var payload = JsonSerializer.Serialize(new
            {
                model,
                messages = historySnapshot,
                stream = true,
                cache_prompt = true,
                temperature = 0.6,
                max_tokens = maxTokens,
                reasoning_effort = "none",
                chat_template_kwargs = new { enable_thinking = false },
                stream_options = new { include_usage = true }
            });

            HttpResponseMessage? resp = null;
            var retryDeadline = DateTime.UtcNow.AddSeconds(35);
            int retryAttempt = 0;
            while (true)
            {
                cts.Token.ThrowIfCancellationRequested();
                using var req = new HttpRequestMessage(HttpMethod.Post, $"{routerUrl}/v1/chat/completions")
                {
                    Content = new StringContent(payload, Encoding.UTF8, "application/json")
                };
                req.Headers.TryAddWithoutValidation("X-Aide-Priority", "interactive");
                req.Headers.TryAddWithoutValidation("X-Aide-Prefix-Hash", prefixHash);

                _ = Dispatcher.BeginInvoke(new Action(() =>
                {
                    if (reqId == Interlocked.Read(ref _activeRequestId))
                        MetricsBadgeText.Text = retryAttempt == 0 ? "Waiting for first token..." : $"Engine loading — retrying ({retryAttempt})...";
                }));

                resp = await SharedHttp.SendAsync(req, HttpCompletionOption.ResponseHeadersRead, cts.Token).ConfigureAwait(false);
                if (resp.IsSuccessStatusCode) break;

                string errBody = await resp.Content.ReadAsStringAsync(cts.Token).ConfigureAwait(false);
                int code = (int)resp.StatusCode;
                bool isRetryable503 = code == 503
                    && !errBody.Contains("training_active", StringComparison.OrdinalIgnoreCase)
                    && (errBody.Contains("engine_restarting", StringComparison.OrdinalIgnoreCase)
                        || errBody.Contains("rpc_reconfiguring", StringComparison.OrdinalIgnoreCase)
                        || errBody.Contains("Loading model", StringComparison.OrdinalIgnoreCase));
                resp.Dispose();
                resp = null;

                if (isRetryable503 && DateTime.UtcNow < retryDeadline)
                {
                    retryAttempt++;
                    await Task.Delay(1500, cts.Token).ConfigureAwait(false);
                    continue;
                }
                throw new InvalidOperationException($"HTTP {code}: {(string.IsNullOrWhiteSpace(errBody) ? "Service Unavailable" : errBody)}");
            }

            using (resp)
            {
                string? mediaType = resp.Content.Headers.ContentType?.MediaType;
                if (string.Equals(mediaType, "application/json", StringComparison.OrdinalIgnoreCase))
                {
                    string jsonBody = await resp.Content.ReadAsStringAsync(cts.Token).ConfigureAwait(false);
                    using var doc = JsonDocument.Parse(jsonBody);
                    if (doc.RootElement.TryGetProperty("error", out var errEl))
                        throw new InvalidOperationException(errEl.ToString());
                    if (doc.RootElement.TryGetProperty("choices", out var choices) && choices.GetArrayLength() > 0)
                    {
                        var msg = choices[0].TryGetProperty("message", out var mEl) ? mEl : default;
                        string content = msg.ValueKind == JsonValueKind.Object && msg.TryGetProperty("content", out var ct) && ct.ValueKind == JsonValueKind.String
                            ? ct.GetString() ?? ""
                            : "";
                        if (!string.IsNullOrEmpty(content))
                        {
                            ttftSec = sw.Elapsed.TotalSeconds;
                            chunks = Math.Max(1, content.Length / 4);
                            answerBuf.Append(content);
                            lock (pendingUiText) pendingUiText.Append(content);
                            FlushBufferedUi(true, ttftSec, chunks, sw.Elapsed.TotalSeconds);
                        }
                    }
                }
                else
                {
                    await using var stream = await resp.Content.ReadAsStreamAsync(cts.Token).ConfigureAwait(false);
                    using var reader = new StreamReader(stream, Encoding.UTF8);
                    string? line;
                    while ((line = await reader.ReadLineAsync().WaitAsync(cts.Token).ConfigureAwait(false)) != null)
                    {
                        cts.Token.ThrowIfCancellationRequested();
                        string trimmed = line.Trim();
                        if (!trimmed.StartsWith("data:", StringComparison.Ordinal)) continue;
                        string data = trimmed[5..].Trim();
                        if (data == "[DONE]") break;

                        string? streamError = null;
                        try
                        {
                            using var doc = JsonDocument.Parse(data);
                            if (doc.RootElement.TryGetProperty("error", out var errEl) && errEl.ValueKind != JsonValueKind.Null)
                            {
                                streamError = errEl.TryGetProperty("message", out var msgEl) && msgEl.ValueKind == JsonValueKind.String
                                    ? msgEl.GetString()
                                    : errEl.ToString();
                            }
                            else if (doc.RootElement.TryGetProperty("choices", out var choices) && choices.GetArrayLength() > 0)
                            {
                                var delta = choices[0].TryGetProperty("delta", out var dEl) ? dEl : default;
                                if (delta.ValueKind == JsonValueKind.Object)
                                {
                                    string ans = delta.TryGetProperty("content", out var ct) && ct.ValueKind == JsonValueKind.String
                                        ? ct.GetString() ?? ""
                                        : "";
                                    string think = delta.TryGetProperty("reasoning_content", out var rc) && rc.ValueKind == JsonValueKind.String
                                        ? rc.GetString() ?? ""
                                        : "";
                                    if (!string.IsNullOrEmpty(think)) thinkingBuf.Append(think);
                                    if (!string.IsNullOrEmpty(ans)) answerBuf.Append(ans);

                                    string displayPiece = !string.IsNullOrEmpty(ans) ? ans : think;
                                    if (!string.IsNullOrEmpty(displayPiece))
                                    {
                                        ttftSec ??= sw.Elapsed.TotalSeconds;
                                        chunks++;
                                        lock (pendingUiText) pendingUiText.Append(displayPiece);
                                        long nowMs = sw.ElapsedMilliseconds;
                                        if (!flushedFirstToken || nowMs - lastUiFlushMs >= 33)
                                        {
                                            lastUiFlushMs = nowMs;
                                            FlushBufferedUi(false, ttftSec, chunks, sw.Elapsed.TotalSeconds);
                                        }
                                    }
                                }
                            }
                        }
                        catch { }

                        if (!string.IsNullOrEmpty(streamError))
                            throw new InvalidOperationException(streamError);
                    }
                    FlushBufferedUi(true, ttftSec, chunks, sw.Elapsed.TotalSeconds);
                }
            }

            string finalAssistant = answerBuf.Length > 0 ? answerBuf.ToString() : thinkingBuf.ToString();
            await Dispatcher.InvokeAsync(() =>
            {
                if (reqId != Interlocked.Read(ref _activeRequestId)) return;
                _history.Add(new Dictionary<string, string> { ["role"] = "assistant", ["content"] = finalAssistant });
                if (!ttftSec.HasValue)
                    MetricsBadgeText.Text = "Done (0 tok)";
            });
        }
        catch (OperationCanceledException)
        {
            await Dispatcher.InvokeAsync(() =>
            {
                if (reqId != Interlocked.Read(ref _activeRequestId)) return;
                if (answerBuf.Length == 0 && thinkingBuf.Length == 0 && _history.Count > 0 && ReferenceEquals(_history[^1], userTurn))
                    _history.RemoveAt(_history.Count - 1);
                TranscriptBox.AppendText(" [stopped]");
                MetricsBadgeText.Text = "Stopped";
            });
        }
        catch (Exception ex)
        {
            await Dispatcher.InvokeAsync(() =>
            {
                if (reqId != Interlocked.Read(ref _activeRequestId)) return;
                if (_history.Count > 0 && ReferenceEquals(_history[^1], userTurn))
                    _history.RemoveAt(_history.Count - 1);
                TranscriptBox.AppendText($"[ERROR] {ex.Message}");
                TranscriptBox.ScrollToEnd();
                MetricsBadgeText.Text = "Error";
            });
        }
        finally
        {
            await Dispatcher.InvokeAsync(() =>
            {
                if (ReferenceEquals(_activeCts, cts))
                    _activeCts = null;
                cts.Dispose();
                SetSendControlsEnabled(!_isUnpairedClient);
                StopBtn.Visibility = Visibility.Collapsed;
            });
        }
    }
}
