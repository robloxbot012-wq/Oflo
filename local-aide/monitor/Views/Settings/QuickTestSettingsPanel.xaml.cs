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
    private readonly List<Dictionary<string, string>> _history = new();
    private string _routerBaseUrl = "http://127.0.0.1:11434";
    private string _monitorHost = "127.0.0.1";
    private int _monitorPort = 11435;

    public QuickTestSettingsPanel()
    {
        InitializeComponent();
    }

    public void Configure(OfloConfigStore? configStore)
    {
        _configStore = configStore;
    }

    public void RefreshView()
    {
        ResolveTargetFromConfig();
        _ = ProbeEndpointAsync();
    }

    private void ResolveTargetFromConfig()
    {
        var cfg = _configStore?.Load();
        if (cfg != null && OfloConfigStore.ResolveEngineTargetMode(cfg) == EngineTargetMode.ClientPaired
            && cfg.LanHost != null && !string.IsNullOrWhiteSpace(cfg.LanHost.Ip))
        {
            string ip = cfg.LanHost.Ip.Trim();
            int rPort = cfg.LanHost.RouterPort > 0 ? cfg.LanHost.RouterPort : 11434;
            _routerBaseUrl = $"http://{ip}:{rPort}";
            _monitorHost = ip;
            _monitorPort = cfg.LanHost.MonitorPort > 0 ? cfg.LanHost.MonitorPort : 11435;
        }
        else
        {
            _routerBaseUrl = "http://127.0.0.1:11434";
            _monitorHost = "127.0.0.1";
            _monitorPort = 11435;
        }
        if (cfg != null && !string.IsNullOrWhiteSpace(cfg.ActiveModel.Tag) && string.IsNullOrWhiteSpace(ModelTagBox.Text))
            ModelTagBox.Text = cfg.ActiveModel.Tag;
    }

    private async Task ProbeEndpointAsync()
    {
        if (!IsInitialized) return;
        TargetEndpointText.Text = $"Probing {_routerBaseUrl}...";
        using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(4));
        string activeTag = "";
        string modelFound = "";
        var infoTask = Task.Run(async () =>
        {
            try
            {
                using var infoResp = await SharedHttp.GetAsync($"http://{_monitorHost}:{_monitorPort}/oflo/info", cts.Token).ConfigureAwait(false);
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

        var modelsTask = Task.Run(async () =>
        {
            try
            {
                using var mResp = await SharedHttp.GetAsync($"{_routerBaseUrl}/v1/models", cts.Token).ConfigureAwait(false);
                if (mResp.IsSuccessStatusCode)
                {
                    using var doc = JsonDocument.Parse(await mResp.Content.ReadAsStringAsync(cts.Token).ConfigureAwait(false));
                    if (doc.RootElement.TryGetProperty("data", out var arr) && arr.ValueKind == JsonValueKind.Array)
                    {
                        foreach (var item in arr.EnumerateArray())
                        {
                            if (item.TryGetProperty("id", out var idEl) && !string.IsNullOrWhiteSpace(idEl.GetString()))
                                return idEl.GetString()!;
                        }
                    }
                }
            }
            catch { }
            return "";
        }, cts.Token);

        await Task.WhenAll(infoTask, modelsTask);
        activeTag = infoTask.Result;
        modelFound = modelsTask.Result;

        string bestModel = !string.IsNullOrWhiteSpace(modelFound) ? modelFound : activeTag;
        await Dispatcher.InvokeAsync(() =>
        {
            if (!string.IsNullOrWhiteSpace(bestModel))
                ModelTagBox.Text = bestModel;
            TargetEndpointText.Text = !string.IsNullOrWhiteSpace(modelFound)
                ? $"Connected to {_routerBaseUrl} · Ready ({modelFound})"
                : (!string.IsNullOrWhiteSpace(activeTag)
                    ? $"Target {_routerBaseUrl} · Active model: {activeTag}"
                    : $"Target {_routerBaseUrl} · Waiting for active model");
        });
    }

    private void ProbeBtn_Click(object sender, RoutedEventArgs e) => RefreshView();

    private void ClearBtn_Click(object sender, RoutedEventArgs e)
    {
        _history.Clear();
        TranscriptBox.Text = "";
        MetricsBadgeText.Text = "Cleared";
    }

    private void PresetPing_Click(object sender, RoutedEventArgs e) => _ = SendPromptAsync("Reply with OK and your model name in one short sentence.", 64);
    private void PresetCode_Click(object sender, RoutedEventArgs e) => _ = SendPromptAsync("Write a concise Python FizzBuzz function for 1..20.", 256);
    private void PresetMath_Click(object sender, RoutedEventArgs e) => _ = SendPromptAsync("What is 37 * 43? Show one short line of work.", 128);

    private void PromptBox_KeyDown(object sender, KeyEventArgs e)
    {
        if (e.Key == Key.Enter && (Keyboard.Modifiers & ModifierKeys.Shift) == 0)
        {
            e.Handled = true;
            _ = SendPromptAsync(PromptBox.Text, 1024);
        }
    }

    private void SendBtn_Click(object sender, RoutedEventArgs e) => _ = SendPromptAsync(PromptBox.Text, 1024);
    private void StopBtn_Click(object sender, RoutedEventArgs e) => _activeCts?.Cancel();

    private async Task SendPromptAsync(string rawPrompt, int maxTokens)
    {
        string prompt = (rawPrompt ?? "").Trim();
        if (string.IsNullOrEmpty(prompt) || _activeCts != null) return;

        ResolveTargetFromConfig();
        PromptBox.Text = "";
        _history.Add(new Dictionary<string, string> { ["role"] = "user", ["content"] = prompt });

        string model = string.IsNullOrWhiteSpace(ModelTagBox.Text) ? "default" : ModelTagBox.Text.Trim();
        var sb = new StringBuilder(TranscriptBox.Text.StartsWith("Send a prompt", StringComparison.Ordinal) ? "" : TranscriptBox.Text);
        if (sb.Length > 0) sb.AppendLine().AppendLine();
        sb.AppendLine($"YOU: {prompt}").Append("MODEL: ");
        TranscriptBox.Text = sb.ToString();
        TranscriptScroll.ScrollToEnd();

        SendBtn.IsEnabled = false;
        StopBtn.Visibility = Visibility.Visible;
        MetricsBadgeText.Text = "Streaming...";
        _activeCts = new CancellationTokenSource(TimeSpan.FromMinutes(10));

        var sw = Stopwatch.StartNew();
        double? ttftSec = null;
        int chunks = 0;
        var replyBuf = new StringBuilder();

        try
        {
            var payload = JsonSerializer.Serialize(new
            {
                model,
                messages = _history,
                stream = true,
                cache_prompt = true,
                temperature = 0.6,
                max_tokens = maxTokens
            });
            using var req = new HttpRequestMessage(HttpMethod.Post, $"{_routerBaseUrl}/v1/chat/completions")
            {
                Content = new StringContent(payload, Encoding.UTF8, "application/json")
            };
            req.Headers.TryAddWithoutValidation("X-Aide-Priority", "interactive");
            using var resp = await SharedHttp.SendAsync(req, HttpCompletionOption.ResponseHeadersRead, _activeCts.Token);
            if (!resp.IsSuccessStatusCode)
            {
                string err = await resp.Content.ReadAsStringAsync(_activeCts.Token);
                throw new InvalidOperationException($"HTTP {(int)resp.StatusCode}: {(string.IsNullOrWhiteSpace(err) ? resp.ReasonPhrase : err)}");
            }

            await using var stream = await resp.Content.ReadAsStreamAsync(_activeCts.Token);
            using var reader = new StreamReader(stream, Encoding.UTF8);
            string? line;
            while ((line = await reader.ReadLineAsync()) != null)
            {
                _activeCts.Token.ThrowIfCancellationRequested();
                string trimmed = line.Trim();
                if (!trimmed.StartsWith("data:", StringComparison.Ordinal)) continue;
                string data = trimmed[5..].Trim();
                if (data == "[DONE]") break;

                try
                {
                    using var doc = JsonDocument.Parse(data);
                    if (doc.RootElement.TryGetProperty("choices", out var choices) && choices.GetArrayLength() > 0)
                    {
                        var delta = choices[0].TryGetProperty("delta", out var dEl) ? dEl : default;
                        string piece = "";
                        if (delta.ValueKind == JsonValueKind.Object)
                        {
                            if (delta.TryGetProperty("reasoning_content", out var rc) && rc.ValueKind == JsonValueKind.String)
                                piece += rc.GetString();
                            if (delta.TryGetProperty("content", out var ct) && ct.ValueKind == JsonValueKind.String)
                                piece += ct.GetString();
                        }
                        if (!string.IsNullOrEmpty(piece))
                        {
                            ttftSec ??= sw.Elapsed.TotalSeconds;
                            chunks++;
                            replyBuf.Append(piece);
                            double genSec = Math.Max(0.001, sw.Elapsed.TotalSeconds - ttftSec.Value);
                            double tps = chunks / genSec;
                            string pieceCopy = piece;
                            double ttftCopy = ttftSec.Value;
                            int chunksCopy = chunks;
                            _ = Dispatcher.BeginInvoke(new Action(() =>
                            {
                                TranscriptBox.AppendText(pieceCopy);
                                TranscriptScroll.ScrollToEnd();
                                MetricsBadgeText.Text = string.Create(
                                    CultureInfo.InvariantCulture,
                                    $"TTFT {ttftCopy:0.2}s · {tps:0.1} tok/s · {chunksCopy} tok");
                            }), System.Windows.Threading.DispatcherPriority.Background);
                        }
                    }
                }
                catch { }
            }

            _history.Add(new Dictionary<string, string> { ["role"] = "assistant", ["content"] = replyBuf.ToString() });
        }
        catch (OperationCanceledException)
        {
            MetricsBadgeText.Text = "Stopped";
        }
        catch (Exception ex)
        {
            _history.RemoveAt(_history.Count - 1);
            TranscriptBox.Text = sb.ToString() + $"[ERROR] {ex.Message}";
            MetricsBadgeText.Text = "Error";
        }
        finally
        {
            _activeCts?.Dispose();
            _activeCts = null;
            SendBtn.IsEnabled = true;
            StopBtn.Visibility = Visibility.Collapsed;
        }
    }
}
