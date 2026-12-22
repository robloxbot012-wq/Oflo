using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Net.Http;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Threading;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;

namespace LocalAideMonitor.Views.Settings;

public sealed record PairedClientSummary(
    string ClientName,
    string Ip,
    DateTimeOffset PairedAtUtc
);

public partial class ConnectSettingsPanel : UserControl
{
    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        PropertyNameCaseInsensitive = true
    };

    private OfloConfigStore? _configStore;
    private LanDiscoveryService? _discoveryService;
    private LanPairingManager? _pairingManager;
    private OfloControlClient? _controlClient;
    private ServerModeController? _serverModeController;

    private Func<CancellationToken, Task<PairStartResponse>>? _startHostPairingAsync;
    private Func<CancellationToken, Task<(bool Ok, string Message)>>? _revokeAllClientsAsync;
    private Func<IReadOnlyList<PairedClientSummary>>? _getPairedClients;
    private Func<CancellationToken, Task<IReadOnlyList<DiscoveredLanHost>>>? _scanLanHostsAsync;
    private Func<string, int, string, CancellationToken, Task<(bool Ok, string Message, PairClaimResponse? Response)>>? _claimPairAsync;
    private Func<string[]>? _localLanIpsOverride;
    private Func<CancellationToken, Task<ServerModeSnapshot?>>? _serverModeStatusOverrideAsync;

    private readonly DispatcherTimer _pinTimer;
    private DateTimeOffset? _activePinExpiresUtc;
    private ServerModeSnapshot? _lastServerModeSnap;
    private bool _serverModeBusy;

    public event Action<OfloConfig>? ConfigUpdated;

    public ConnectSettingsPanel()
    {
        InitializeComponent();
        ApplyRoleVisibility(OfloConfig.Default);

        _pinTimer = new DispatcherTimer { Interval = TimeSpan.FromSeconds(1) };
        _pinTimer.Tick += (_, _) => UpdatePinCountdown();
        Unloaded += (_, _) => StopTimers();
    }

    public void Configure(
        OfloConfigStore configStore,
        LanDiscoveryService? discoveryService = null,
        LanPairingManager? pairingManager = null,
        OfloControlClient? controlClient = null,
        Func<CancellationToken, Task<PairStartResponse>>? startHostPairingAsync = null,
        Func<CancellationToken, Task<(bool Ok, string Message)>>? revokeAllClientsAsync = null,
        Func<IReadOnlyList<PairedClientSummary>>? getPairedClients = null,
        Func<CancellationToken, Task<IReadOnlyList<DiscoveredLanHost>>>? scanLanHostsAsync = null,
        Func<string, int, string, CancellationToken, Task<(bool Ok, string Message, PairClaimResponse? Response)>>? claimPairAsync = null,
        Func<string[]>? localLanIpsOverride = null,
        ServerModeController? serverModeController = null,
        Func<CancellationToken, Task<ServerModeSnapshot?>>? serverModeStatusOverrideAsync = null)
    {
        _configStore = configStore;
        _discoveryService = discoveryService;
        _pairingManager = pairingManager;
        _controlClient = controlClient;
        _startHostPairingAsync = startHostPairingAsync;
        _revokeAllClientsAsync = revokeAllClientsAsync;
        _getPairedClients = getPairedClients;
        _scanLanHostsAsync = scanLanHostsAsync;
        _claimPairAsync = claimPairAsync;
        _localLanIpsOverride = localLanIpsOverride;
        _serverModeController = serverModeController ?? (System.Windows.Application.Current as App)?.ServerModeController ?? new ServerModeController();
        _serverModeStatusOverrideAsync = serverModeStatusOverrideAsync;
        RefreshFromConfig();
    }

    public void RefreshFromConfig()
    {
        if (_configStore == null) return;
        var cfg = _configStore.Load();

        ApplyRoleVisibility(cfg);
        RefreshLocalLanIps();
        RefreshActivePinIfOpen();
        RefreshPairedClientsList();
        RefreshClientPairingBanner(cfg);

        if (_discoveryService != null && cfg.Role == OfloRole.Client)
        {
            var cached = _discoveryService.GetDiscoveredHosts();
            if (cached.Count > 0) RenderDiscoveredHosts(cached);
        }

        _ = RefreshServerModeStatusAsync(cfg);
    }

    public void ApplyServerModeSnapshotForCapture(ServerModeSnapshot snapshot)
    {
        if (snapshot == null) return;
        _lastServerModeSnap = snapshot;
        var cfg = _configStore?.Load() ?? OfloConfig.Default;
        RenderServerModeSnapshot(cfg, snapshot);
    }

    public void TriggerReconnectLastHost()
    {
        _ = ReconnectLastHostInternalAsync();
    }

    public void StopTimers()
    {
        _pinTimer.Stop();
    }

    private void RoleCard_Click(object sender, RoutedEventArgs e)
    {
        if (sender is not FrameworkElement fe || fe.Tag is not string tag) return;
        var role = tag switch
        {
            "Host" => OfloRole.Host,
            "Client" => OfloRole.Client,
            _ => OfloRole.Standalone
        };
        SelectRole(role);
    }

    private void SelectRole(OfloRole role)
    {
        if (_configStore == null) return;

        var cur = _configStore.Load();
        if (cur.Role == role)
        {
            ApplyRoleVisibility(cur);
            return;
        }

        var updated = _configStore.Save(cur with { Role = role });
        ApplyRoleVisibility(updated);
        RefreshLocalLanIps();
        RefreshActivePinIfOpen();
        RefreshPairedClientsList();
        RefreshClientPairingBanner(updated);
        _ = RefreshServerModeStatusAsync(updated);

        if (_discoveryService != null && updated.Role == OfloRole.Client)
        {
            var cached = _discoveryService.GetDiscoveredHosts();
            if (cached.Count > 0) RenderDiscoveredHosts(cached);
        }

        string status = role switch
        {
            OfloRole.Host => "Set this PC as GPU SERVER. Generate a 6-digit PIN to pair a Client PC.",
            OfloRole.Client => "Set this PC as CLIENT PC. Scan LAN or enter your GPU Server IP + 6-digit PIN.",
            _ => "Set this PC as THIS PC ONLY. Running all local AI models and training on 127.0.0.1."
        };
        SetStatus(status, isError: false);
        ConfigUpdated?.Invoke(updated);
    }

    private void ApplyRoleVisibility(OfloConfig cfg)
    {
        HostCard.Visibility = cfg.Role == OfloRole.Host ? Visibility.Visible : Visibility.Collapsed;
        ClientCard.Visibility = cfg.Role == OfloRole.Client ? Visibility.Visible : Visibility.Collapsed;
        StandaloneCard.Visibility = cfg.Role == OfloRole.Standalone ? Visibility.Visible : Visibility.Collapsed;

        StyleRoleCard(RoleStandaloneCardBtn, RoleStandaloneBadge, RoleStandaloneBadgeText, RoleStandaloneTitle, RoleStandaloneSubtitle, cfg.Role == OfloRole.Standalone);
        StyleRoleCard(RoleHostCardBtn, RoleHostBadge, RoleHostBadgeText, RoleHostTitle, RoleHostSubtitle, cfg.Role == OfloRole.Host);
        StyleRoleCard(RoleClientCardBtn, RoleClientBadge, RoleClientBadgeText, RoleClientTitle, RoleClientSubtitle, cfg.Role == OfloRole.Client);

        if (cfg.Role == OfloRole.Host)
        {
            RoleStatusBadgeText.Text = "GPU SERVER · :11435";
            RoleStatusBadge.SetResourceReference(Border.BorderBrushProperty, "SignalLocal");
            RoleStatusBadgeText.SetResourceReference(TextBlock.ForegroundProperty, "SignalLocal");
        }
        else if (cfg.Role == OfloRole.Client)
        {
            bool paired = cfg.LanHost != null && !string.IsNullOrWhiteSpace(cfg.LanHost.Ip);
            RoleStatusBadgeText.Text = paired ? $"CLIENT PC -> {cfg.LanHost!.Ip}" : "CLIENT PC · UNPAIRED";
            RoleStatusBadge.SetResourceReference(Border.BorderBrushProperty, paired ? "SignalLocal" : "SignalWarning");
            RoleStatusBadgeText.SetResourceReference(TextBlock.ForegroundProperty, paired ? "SignalLocal" : "SignalWarning");
        }
        else
        {
            RoleStatusBadgeText.Text = "THIS PC ONLY";
            RoleStatusBadge.SetResourceReference(Border.BorderBrushProperty, "BorderStrong");
            RoleStatusBadgeText.SetResourceReference(TextBlock.ForegroundProperty, "TextPrimary");
        }
    }

    private static void StyleRoleCard(
        Button cardBtn,
        Border badgeBorder,
        TextBlock badgeText,
        TextBlock titleText,
        TextBlock subtitleText,
        bool selected)
    {
        cardBtn.SetResourceReference(Control.BackgroundProperty, selected ? "SurfaceControl" : "SurfaceWindow");
        cardBtn.SetResourceReference(Control.BorderBrushProperty, selected ? "BorderActive" : "BorderHairline");
        cardBtn.BorderThickness = selected ? new Thickness(2) : new Thickness(1);
        cardBtn.Padding = selected ? new Thickness(9, 7, 9, 7) : new Thickness(10, 8, 10, 8);

        badgeText.Text = selected ? "[ SELECTED ]" : "[ SELECT ]";
        badgeBorder.SetResourceReference(Border.BackgroundProperty, selected ? "TerminalInvertBg" : "SurfaceCard");
        badgeBorder.SetResourceReference(Border.BorderBrushProperty, selected ? "BorderActive" : "BorderHairline");
        badgeText.SetResourceReference(TextBlock.ForegroundProperty, selected ? "TerminalInvertFg" : "TextTertiary");

        titleText.SetResourceReference(TextBlock.ForegroundProperty, selected ? "TextPrimary" : "TextSecondary");
        subtitleText.SetResourceReference(TextBlock.ForegroundProperty, selected ? "TextSecondary" : "TextTertiary");
    }

    private void RefreshLocalLanIps()
    {
        if (_localLanIpsOverride != null)
        {
            var custom = _localLanIpsOverride();
            LocalLanIpsBox.Text = custom.Length > 0
                ? string.Join("   ·   ", custom.Select(ip => $"{ip}:11435"))
                : "No active RFC1918 LAN interface found (127.0.0.1 loopback only)";
            return;
        }
        var ifaces = LanAddressPolicy.GetLocalRfc1918Interfaces();
        if (ifaces.Count == 0)
        {
            LocalLanIpsBox.Text = "No active RFC1918 LAN interface found (127.0.0.1 loopback only)";
            return;
        }
        LocalLanIpsBox.Text = string.Join("   ·   ", ifaces.Select(i => $"{i.Address}:11435"));
    }

    private void RefreshActivePinIfOpen()
    {
        if (_pairingManager == null) return;
        var info = _pairingManager.GetActivePinInfo();
        if (info.Active && info.ExpiresAtUtc != null && !string.IsNullOrWhiteSpace(info.Pin))
        {
            string digits = info.Pin.Trim();
            PinValueBox.Text = digits.Length == 6
                ? $"{digits.Substring(0, 3)} {digits.Substring(3, 3)}"
                : digits;
            _activePinExpiresUtc = info.ExpiresAtUtc;
            _pinTimer.Start();
            UpdatePinCountdown();
        }
    }

    private void RefreshPairedClientsList()
    {
        PairedClientsPanel.Children.Clear();
        IReadOnlyList<PairedClientSummary> clients;
        if (_getPairedClients != null)
        {
            clients = _getPairedClients();
        }
        else if (_pairingManager != null)
        {
            clients = _pairingManager.GetPairedClients()
                .Select(c => new PairedClientSummary(c.ClientName, c.RemoteIp, c.PairedAtUtc))
                .ToList();
        }
        else
        {
            clients = Array.Empty<PairedClientSummary>();
        }

        if (clients.Count == 0)
        {
            var empty = new TextBlock { Text = "No paired Client PCs recorded yet." };
            empty.SetResourceReference(StyleProperty, "TypeCallout");
            PairedClientsPanel.Children.Add(empty);
            return;
        }

        foreach (var c in clients)
        {
            var row = new DockPanel { Margin = new Thickness(0, 2, 0, 2) };
            var timeTxt = new TextBlock
            {
                Text = c.PairedAtUtc.ToLocalTime().ToString("yyyy-MM-dd HH:mm"),
                VerticalAlignment = VerticalAlignment.Center
            };
            timeTxt.SetResourceReference(StyleProperty, "TypeCaption");
            DockPanel.SetDock(timeTxt, Dock.Right);
            row.Children.Add(timeTxt);

            var label = new TextBlock
            {
                Text = $"{c.ClientName}  ({c.Ip})",
                VerticalAlignment = VerticalAlignment.Center
            };
            label.SetResourceReference(StyleProperty, "TypeBody");
            row.Children.Add(label);

            PairedClientsPanel.Children.Add(row);
        }
    }

    private void RefreshClientPairingBanner(OfloConfig cfg)
    {
        if (cfg.LanHost != null && !string.IsNullOrWhiteSpace(cfg.LanHost.Ip))
        {
            PairedHostBanner.Visibility = Visibility.Visible;
            ReconnectHostBanner.Visibility = Visibility.Collapsed;
            PairedHostHeadline.Text = $"CONNECTED TO GPU SERVER: {cfg.LanHost.HostName} ({cfg.LanHost.Ip})";
            PairedHostDetail.Text = $"Router :{cfg.LanHost.RouterPort} · Control :{cfg.LanHost.MonitorPort} · Paired {cfg.LanHost.PairedAtUtc.ToLocalTime():g}";
            ClientConnStatusText.Text = $"Connected to GPU Server {cfg.LanHost.Ip}";
            if (string.IsNullOrWhiteSpace(ManualIpBox.Text))
                ManualIpBox.Text = cfg.LanHost.Ip;
        }
        else
        {
            PairedHostBanner.Visibility = Visibility.Collapsed;
            ClientConnStatusText.Text = "Not paired with a GPU Server yet.";

            if (cfg.Role == OfloRole.Client && cfg.LastKnownLanHost != null && !string.IsNullOrWhiteSpace(cfg.LastKnownLanHost.Ip))
            {
                var last = cfg.LastKnownLanHost;
                ReconnectHostBanner.Visibility = Visibility.Visible;
                ReconnectHostHeadline.Text = $"LAST GPU SERVER: {last.HostName} ({last.Ip})";
                ReconnectHostDetail.Text = $"Saved LAN target :{last.RouterPort} / :{last.MonitorPort} — existing LAN routes preserved until re-paired.";
                if (string.IsNullOrWhiteSpace(ManualIpBox.Text))
                    ManualIpBox.Text = last.Ip;
            }
            else
            {
                ReconnectHostBanner.Visibility = Visibility.Collapsed;
            }
        }
    }

    private async void ReconnectLastHost_Click(object sender, RoutedEventArgs e)
    {
        await ReconnectLastHostInternalAsync();
    }

    private async Task ReconnectLastHostInternalAsync()
    {
        if (_configStore == null) return;
        var cfg = _configStore.Load();
        var last = cfg.LastKnownLanHost;
        if (last == null || string.IsNullOrWhiteSpace(last.Ip))
            return;

        ClearClientError();
        ManualIpBox.Text = last.Ip;
        ReconnectLastHostBtn.IsEnabled = false;
        SetStatus($"Probing last known GPU Server {last.HostName} ({last.Ip}:{last.MonitorPort})...", isError: false);

        try
        {
            OfloControlClient? owned = null;
            try
            {
                var client = _controlClient ?? (owned = new OfloControlClient(_configStore));
                string storedToken = (_configStore.LoadSecrets().PairedHostToken ?? "").Trim();

                // If a bearer token is still available, attempt immediate authenticated reconnect
                if (!string.IsNullOrWhiteSpace(storedToken))
                {
                    var cfgRes = await client.GetConfigAsync(last.Ip, last.MonitorPort, storedToken, CancellationToken.None);
                    if (cfgRes.Ok && cfgRes.Data != null)
                    {
                        var restored = OfloConfigStore.MergeRemoteHostConfig(
                            cfg with { Role = OfloRole.Client, LanHost = last, LastKnownLanHost = last },
                            cfgRes.Data);
                        var saved = _configStore.Save(restored, projectCompatFiles: true);
                        RefreshFromConfig();
                        ConfigUpdated?.Invoke(saved);
                        SetStatus($"Reconnected to GPU Server {last.HostName} ({last.Ip}).", isError: false);
                        return;
                    }
                }

                // Probe public /oflo/info so the user gets immediate reachability feedback
                var infoRes = await client.GetInfoAsync(last.Ip, last.MonitorPort, CancellationToken.None);
                PairPinBox.Focus();
                PairPinBox.SelectAll();
                if (infoRes.Ok && infoRes.Data != null)
                {
                    string pinPrompt = infoRes.Data.PairingOpen
                        ? $"GPU Server {infoRes.Data.HostName} ({last.Ip}) is online with pairing open — enter its 6-digit PIN and click [ CONNECT TO GPU SERVER ]."
                        : $"GPU Server {infoRes.Data.HostName} ({last.Ip}) is online. Click [ GENERATE 6-DIGIT PIN ] on the GPU Server, then enter the PIN below.";
                    SetStatus(pinPrompt, isError: false);
                }
                else
                {
                    SetStatus($"Pre-filled {last.Ip}. GPU Server did not respond on :{last.MonitorPort} ({infoRes.Error}). Ensure Oflo is running in GPU SERVER mode.", isError: true);
                }
            }
            finally
            {
                owned?.Dispose();
            }
        }
        catch (Exception ex)
        {
            SetStatus($"Reconnect probe failed: {ex.Message}", isError: true);
        }
        finally
        {
            ReconnectLastHostBtn.IsEnabled = true;
        }
    }

    private async void GeneratePin_Click(object sender, RoutedEventArgs e)
    {
        GeneratePinBtn.IsEnabled = false;
        SetStatus("Generating 6-digit single-use pairing PIN for this GPU Server...", isError: false);
        try
        {
            PairStartResponse resp;
            if (_startHostPairingAsync != null)
            {
                resp = await _startHostPairingAsync(CancellationToken.None);
            }
            else if (_pairingManager != null)
            {
                resp = _pairingManager.StartPairing();
            }
            else
            {
                resp = await DefaultStartHostPairingAsync(CancellationToken.None);
            }

            string pinDigits = (resp.Pin ?? "").Trim();
            PinValueBox.Text = pinDigits.Length == 6
                ? $"{pinDigits.Substring(0, 3)} {pinDigits.Substring(3, 3)}"
                : pinDigits;
            _activePinExpiresUtc = resp.ExpiresAtUtc;
            if (resp.LanIps != null && resp.LanIps.Length > 0)
            {
                LocalLanIpsBox.Text = string.Join("   ·   ", resp.LanIps.Select(ip => $"{ip}:{resp.MonitorPort}"));
            }
            _pinTimer.Start();
            UpdatePinCountdown();
            SetStatus("Pairing window open on private LAN (5 min TTL, max 5 attempts). Enter IP + PIN on your Client PC.", isError: false);
        }
        catch (Exception ex)
        {
            SetStatus($"Failed to start GPU Server pairing: {ex.Message}", isError: true);
        }
        finally
        {
            GeneratePinBtn.IsEnabled = true;
        }
    }

    private async void RevokeAllClients_Click(object sender, RoutedEventArgs e)
    {
        RevokeClientsBtn.IsEnabled = false;
        try
        {
            bool ok;
            string message;
            if (_revokeAllClientsAsync != null)
            {
                (ok, message) = await _revokeAllClientsAsync(CancellationToken.None);
            }
            else if (_pairingManager != null)
            {
                int count = _pairingManager.RevokeAllClients();
                ok = true;
                message = $"Revoked {count} paired Client PC(s) and rotated GPU Server 256-bit Bearer token.";
            }
            else
            {
                (ok, message) = await DefaultRevokeAllClientsAsync(CancellationToken.None);
            }

            _activePinExpiresUtc = null;
            _pinTimer.Stop();
            PinValueBox.Text = "--- ---";
            PinCountdownText.Text = "All paired Client PCs revoked. Generate a new PIN to re-pair.";
            RefreshPairedClientsList();
            SetStatus(message, isError: !ok);
        }
        catch (Exception ex)
        {
            SetStatus($"Revoke failed: {ex.Message}", isError: true);
        }
        finally
        {
            RevokeClientsBtn.IsEnabled = true;
        }
    }

    private void UpdatePinCountdown()
    {
        if (_activePinExpiresUtc == null)
        {
            _pinTimer.Stop();
            return;
        }
        TimeSpan rem = _activePinExpiresUtc.Value - DateTimeOffset.UtcNow;
        if (rem <= TimeSpan.Zero)
        {
            _activePinExpiresUtc = null;
            _pinTimer.Stop();
            PinValueBox.Text = "EXPIRED";
            PinCountdownText.Text = "PIN expired. Click [ GENERATE 6-DIGIT PIN ] to issue a new code.";
            return;
        }
        PinCountdownText.Text = $"EXPIRES IN {(int)rem.TotalMinutes:00}:{rem.Seconds:00} · SINGLE-USE · MAX 5 ATTEMPTS";
    }

    private async void ScanLan_Click(object sender, RoutedEventArgs e)
    {
        ScanLanBtn.IsEnabled = false;
        SetStatus("Scanning private RFC1918 LAN for Oflo GPU Servers (UDP :11437)...", isError: false);
        try
        {
            IReadOnlyList<DiscoveredLanHost> hosts;
            if (_scanLanHostsAsync != null)
            {
                hosts = await _scanLanHostsAsync(CancellationToken.None);
            }
            else if (_discoveryService != null)
            {
                hosts = await _discoveryService.ScanAsync(TimeSpan.FromMilliseconds(2000), CancellationToken.None);
            }
            else
            {
                using var ephemeral = new LanDiscoveryService();
                hosts = await ephemeral.ScanAsync(TimeSpan.FromMilliseconds(2000), CancellationToken.None);
            }

            RenderDiscoveredHosts(hosts);
            SetStatus(
                hosts.Count > 0
                    ? $"Found {hosts.Count} GPU Server(s) on your LAN. Click one to auto-fill its IP."
                    : "No UDP :11437 beacons heard. Enter your GPU Server RFC1918 LAN IP manually below.",
                isError: false);
        }
        catch (Exception ex)
        {
            SetStatus($"LAN scan error: {ex.Message}", isError: true);
        }
        finally
        {
            ScanLanBtn.IsEnabled = true;
        }
    }

    private void RenderDiscoveredHosts(IReadOnlyList<DiscoveredLanHost> hosts)
    {
        DiscoveredHostsPanel.Children.Clear();
        if (hosts.Count == 0)
        {
            var empty = new TextBlock
            {
                Text = "No GPU Servers discovered via UDP :11437 yet. Ensure your GPU Server is set to GPU SERVER, or enter its RFC1918 LAN IP below.",
                TextWrapping = TextWrapping.Wrap
            };
            empty.SetResourceReference(StyleProperty, "TypeCallout");
            DiscoveredHostsPanel.Children.Add(empty);
            return;
        }

        foreach (var h in hosts)
        {
            Action selectServer = () =>
            {
                ManualIpBox.Text = h.LanIp;
                ClearClientError();
                PairPinBox.Focus();
                PairPinBox.SelectAll();
                SetStatus($"Selected GPU Server {h.HostName} ({h.LanIp}). Enter its 6-digit PIN and click [ CONNECT TO GPU SERVER ].", isError: false);
            };

            var card = new Border
            {
                BorderThickness = new Thickness(1),
                CornerRadius = new CornerRadius(0),
                Padding = new Thickness(8, 6, 8, 6),
                Margin = new Thickness(0, 0, 0, 6),
                Cursor = Cursors.Hand
            };
            card.SetResourceReference(Border.BackgroundProperty, "SurfaceCard");
            card.SetResourceReference(Border.BorderBrushProperty, "BorderHairline");
            card.MouseEnter += (_, _) => card.SetResourceReference(Border.BorderBrushProperty, "BorderActive");
            card.MouseLeave += (_, _) => card.SetResourceReference(Border.BorderBrushProperty, "BorderHairline");
            card.MouseLeftButtonUp += (_, args) =>
            {
                if (args.Handled) return;
                selectServer();
                args.Handled = true;
            };

            var dock = new DockPanel();
            var selectBtn = new Button
            {
                Content = "[ SELECT ]",
                Padding = new Thickness(8, 2, 8, 2),
                MinHeight = 24,
                VerticalAlignment = VerticalAlignment.Center
            };
            selectBtn.SetResourceReference(StyleProperty, "AppleSecondaryButton");
            selectBtn.Click += (_, args) =>
            {
                selectServer();
                args.Handled = true;
            };
            DockPanel.SetDock(selectBtn, Dock.Right);
            dock.Children.Add(selectBtn);

            var info = new StackPanel();
            string openTag = h.PairingOpen ? "  [ PAIRING OPEN ]" : "";
            var title = new TextBlock
            {
                Text = $"{h.HostName}  ·  {h.LanIp}:{h.RouterPort}{openTag}"
            };
            title.SetResourceReference(StyleProperty, "TypeHeadline");
            if (h.PairingOpen)
                title.SetResourceReference(TextBlock.ForegroundProperty, "SignalLocal");
            info.Children.Add(title);

            string gpuInfo = !string.IsNullOrWhiteSpace(h.GpuName)
                ? $"{h.GpuName} ({h.VramTotalMb / 1024.0:0.#} GB)"
                : "GPU telemetry pending";
            string modelInfo = !string.IsNullOrWhiteSpace(h.ActiveModel)
                ? $"{h.ActiveModel} ({h.Slots} slots)"
                : $"{h.Slots} slots";
            var sub = new TextBlock
            {
                Text = $"{gpuInfo}  ·  {modelInfo}"
            };
            sub.SetResourceReference(StyleProperty, "TypeCaption");
            info.Children.Add(sub);

            dock.Children.Add(info);
            card.Child = dock;
            DiscoveredHostsPanel.Children.Add(card);
        }
    }

    private void ManualIpBox_TextChanged(object sender, TextChangedEventArgs e)
    {
        string raw = (ManualIpBox.Text ?? "").Trim();
        if (string.IsNullOrEmpty(raw))
        {
            ClearClientError();
            return;
        }
        if (System.Net.IPAddress.TryParse(raw, out var ip) && LanAddressPolicy.IsTailscaleCgnat(ip))
        {
            ShowClientError($"Tailscale address '{ip}' is disabled in Oflo. Use your GPU Server private RFC1918 LAN IPv4 address instead.");
        }
        else
        {
            ClearClientError();
        }
    }

    private async void ClientConnect_Click(object sender, RoutedEventArgs e)
    {
        ClearClientError();
        if (!LanAddressPolicy.TryValidateManualLanIp(ManualIpBox.Text, out string normalizedIp, out string ipError))
        {
            ShowClientError(ipError);
            return;
        }

        string pin = new string((PairPinBox.Text ?? "").Where(char.IsDigit).ToArray());
        if (pin.Length != 6)
        {
            ShowClientError("Enter the exact 6-digit pairing PIN displayed on your GPU Server.");
            return;
        }

        ClientConnectBtn.IsEnabled = false;
        SetStatus($"Connecting to GPU Server {normalizedIp}:11435...", isError: false);
        try
        {
            bool ok;
            string message;
            PairClaimResponse? response;
            bool persistedAlready = false;

            if (_claimPairAsync != null)
            {
                (ok, message, response) = await _claimPairAsync(normalizedIp, 11435, pin, CancellationToken.None);
            }
            else if (_controlClient != null)
            {
                var apiRes = await _controlClient.ClaimPairAsync(normalizedIp, pin, Environment.MachineName, 11435, persistToStore: true, CancellationToken.None);
                ok = apiRes.Ok;
                message = apiRes.Ok ? $"Connected to GPU Server {apiRes.Data?.HostName ?? normalizedIp}." : apiRes.Error;
                response = apiRes.Data;
                persistedAlready = apiRes.Ok;
            }
            else if (_configStore != null)
            {
                using var client = new OfloControlClient(_configStore);
                var apiRes = await client.ClaimPairAsync(normalizedIp, pin, Environment.MachineName, 11435, persistToStore: true, CancellationToken.None);
                ok = apiRes.Ok;
                message = apiRes.Ok ? $"Connected to GPU Server {apiRes.Data?.HostName ?? normalizedIp}." : apiRes.Error;
                response = apiRes.Data;
                persistedAlready = apiRes.Ok;
            }
            else
            {
                (ok, message, response) = await DefaultClaimPairAsync(normalizedIp, 11435, pin, CancellationToken.None);
            }

            if (!ok)
            {
                ShowClientError(message);
                SetStatus("", isError: false);
                return;
            }

            PairPinBox.Text = "";
            if (_configStore != null)
            {
                var updated = _configStore.Load();
                if (!persistedAlready && response != null)
                {
                    var sec = _configStore.LoadSecrets();
                    sec.PairedHostToken = response.Token;
                    _configStore.SaveSecrets(sec);

                    var binding = new LanHostBinding(
                        normalizedIp,
                        string.IsNullOrWhiteSpace(response.HostName) ? normalizedIp : response.HostName,
                        response.RouterPort > 0 ? response.RouterPort : 11434,
                        response.MonitorPort > 0 ? response.MonitorPort : 11435,
                        response.PairedAtUtc == default ? DateTimeOffset.UtcNow : response.PairedAtUtc);

                    var merged = OfloConfigStore.MergeRemoteHostConfig(
                        updated with
                        {
                            Role = OfloRole.Client,
                            LanHost = binding,
                            LastKnownLanHost = binding
                        },
                        response.Config ?? updated);
                    updated = _configStore.Save(merged);
                }
                RefreshFromConfig();
                ConfigUpdated?.Invoke(updated);
            }

            SetStatus(string.IsNullOrWhiteSpace(message) ? $"Connected to GPU Server {normalizedIp}." : message, isError: false);
        }
        catch (Exception ex)
        {
            ShowClientError($"Pairing failed: {ex.Message}");
        }
        finally
        {
            ClientConnectBtn.IsEnabled = true;
        }
    }

    private void UnpairClient_Click(object sender, RoutedEventArgs e)
    {
        if (_configStore == null) return;
        var updated = _configStore.UnpairClient(projectCompatFiles: true);
        RefreshFromConfig();
        SetStatus("Unpaired from GPU Server (last known LAN target preserved for 1-click reconnect).", isError: false);
        ConfigUpdated?.Invoke(updated);
    }

    // ── Reversible GPU Server Mode Card ──────────────────────────────────────

    private async Task RefreshServerModeStatusAsync(OfloConfig cfg)
    {
        var targetMode = OfloConfigStore.ResolveEngineTargetMode(cfg);
        if (targetMode == EngineTargetMode.ClientUnpaired)
        {
            _lastServerModeSnap = null;
            RenderServerModeUnpaired();
            return;
        }

        try
        {
            ServerModeSnapshot? snap = null;
            if (_serverModeStatusOverrideAsync != null)
            {
                snap = await _serverModeStatusOverrideAsync(CancellationToken.None);
            }
            else if (targetMode == EngineTargetMode.ClientPaired)
            {
                OfloControlClient? owned = null;
                try
                {
                    var client = _controlClient ?? (_configStore != null ? (owned = new OfloControlClient(_configStore)) : null);
                    if (client != null)
                    {
                        var res = await client.GetServerModeStatusAsync(cfg.LanHost!.Ip, cfg.LanHost.MonitorPort, ct: CancellationToken.None);
                        if (res.Ok) snap = res.Data;
                    }
                }
                finally
                {
                    owned?.Dispose();
                }
            }
            else
            {
                var ctrl = _serverModeController ?? new ServerModeController();
                snap = await Task.Run(() => ctrl.ReadStatus());
            }

            _lastServerModeSnap = snap;
            RenderServerModeSnapshot(cfg, snap);
        }
        catch (Exception ex)
        {
            SmActionNoteText.Text = $"Status probe error: {ex.Message}";
        }
    }

    private void RenderServerModeUnpaired()
    {
        ServerModePhaseText.Text = "UNPAIRED";
        ServerModePhaseBadge.SetResourceReference(Border.BackgroundProperty, "TintWarningBg");
        ServerModePhaseBadge.SetResourceReference(Border.BorderBrushProperty, "SignalWarning");
        ServerModePhaseText.SetResourceReference(TextBlock.ForegroundProperty, "SignalWarning");
        ServerModeSubtitleText.Text = "Pair this Client PC with your GPU Server above to control Reversible Server Mode remotely over :11435.";

        SmRamReclaimedText.Text = "—";
        SmCpuDeltaText.Text = "—";
        SmVramFreedText.Text = "—";
        SmTrimmedText.Text = "—";
        SmActionNoteText.Text = "Client PC never modifies local desktop services";
        SetServerModeButtonsEnabled(enableSafe: false, enableDedicated: false, enableRestore: false);
    }

    private void RenderServerModeSnapshot(OfloConfig cfg, ServerModeSnapshot? snap)
    {
        var targetMode = OfloConfigStore.ResolveEngineTargetMode(cfg);
        string targetLabel = targetMode == EngineTargetMode.ClientPaired
            ? $"Remote GPU Server ({cfg.LanHost!.Ip}:11435)"
            : (cfg.Role == OfloRole.Host ? "Local GPU Server" : "This PC (Local)");

        if (snap == null)
        {
            ServerModePhaseText.Text = "UNREACHABLE";
            ServerModePhaseBadge.SetResourceReference(Border.BackgroundProperty, "SurfaceControl");
            ServerModePhaseBadge.SetResourceReference(Border.BorderBrushProperty, "BorderStrong");
            ServerModePhaseText.SetResourceReference(TextBlock.ForegroundProperty, "TextSecondary");
            ServerModeSubtitleText.Text = $"{targetLabel} — Server Mode status unavailable.";
            SmRamReclaimedText.Text = "—";
            SmCpuDeltaText.Text = "—";
            SmVramFreedText.Text = "—";
            SmTrimmedText.Text = "—";
            SetServerModeButtonsEnabled(enableSafe: false, enableDedicated: false, enableRestore: false);
            return;
        }

        var phase = snap.ParsedPhase;
        bool isActive = snap.Enabled
            || phase == ServerModePhase.ServerModeSafe
            || phase == ServerModePhase.ServerModeDedicatedAI_Active
            || phase == ServerModePhase.ServerModeDedicatedAI_RebootPending;
        bool notInstalled = phase == ServerModePhase.NotInstalled;

        string badgeLabel = phase switch
        {
            ServerModePhase.ServerModeSafe => "ACTIVE · SAFE",
            ServerModePhase.ServerModeDedicatedAI_Active => "ACTIVE · DEDICATED AI",
            ServerModePhase.ServerModeDedicatedAI_RebootPending => "ACTIVE · REBOOT PENDING",
            ServerModePhase.NormalDesktop_RebootPending => "DESKTOP · REBOOT PENDING",
            ServerModePhase.Applying => "APPLYING...",
            ServerModePhase.Restoring => "RESTORING...",
            ServerModePhase.Degraded => "DEGRADED",
            ServerModePhase.NotInstalled => "NOT INSTALLED",
            _ => isActive ? "ACTIVE" : "DESKTOP"
        };

        ServerModePhaseText.Text = badgeLabel;
        if (isActive)
        {
            ServerModePhaseBadge.SetResourceReference(Border.BackgroundProperty, "TintLocalBg");
            ServerModePhaseBadge.SetResourceReference(Border.BorderBrushProperty, "SignalLocal");
            ServerModePhaseText.SetResourceReference(TextBlock.ForegroundProperty, "SignalLocal");
        }
        else if (phase == ServerModePhase.Degraded || phase == ServerModePhase.NormalDesktop_RebootPending)
        {
            ServerModePhaseBadge.SetResourceReference(Border.BackgroundProperty, "TintWarningBg");
            ServerModePhaseBadge.SetResourceReference(Border.BorderBrushProperty, "SignalWarning");
            ServerModePhaseText.SetResourceReference(TextBlock.ForegroundProperty, "SignalWarning");
        }
        else
        {
            ServerModePhaseBadge.SetResourceReference(Border.BackgroundProperty, "SurfaceControl");
            ServerModePhaseBadge.SetResourceReference(Border.BorderBrushProperty, "BorderStrong");
            ServerModePhaseText.SetResourceReference(TextBlock.ForegroundProperty, "TextPrimary");
        }

        string powerInfo = !string.IsNullOrWhiteSpace(snap.ActivePowerPlan) ? $" · Plan: {snap.ActivePowerPlan}" : "";
        ServerModeSubtitleText.Text = notInstalled
            ? $"{targetLabel} — Server Mode toolkit not installed on target machine."
            : $"{targetLabel} · Reversible RAM/CPU/VRAM reclaim{powerInfo}";

        double ramMb = snap.RamReclaimedMb > 0 ? snap.RamReclaimedMb : (snap.Summary?.RamReclaimedMb ?? snap.Summary?.RamFreedMb ?? 0);
        double cpuDelta = Math.Abs(snap.CpuDeltaPct) > 0.001 ? snap.CpuDeltaPct : (snap.Summary?.CpuDeltaPct ?? 0);
        double vramMb = snap.GpuVramFreedMb > 0 ? snap.GpuVramFreedMb : (snap.Summary?.GpuVramFreedMb ?? 0);
        int procs = snap.ProcessesTrimmedCount > 0 ? snap.ProcessesTrimmedCount : (snap.Summary?.ProcessesTrimmedCount ?? 0);
        int svcs = snap.ServicesSuspendedCount > 0 ? snap.ServicesSuspendedCount : (snap.Summary?.ServicesSuspendedCount ?? snap.Summary?.ServicesModified ?? 0);

        SmRamReclaimedText.Text = ramMb > 0.1
            ? (ramMb >= 1024 ? $"{ramMb / 1024.0:0.00} GB" : $"{ramMb:0} MB")
            : "0 MB";
        SmRamReclaimedText.SetResourceReference(TextBlock.ForegroundProperty, ramMb > 0.1 ? "SignalLocal" : "TextSecondary");

        SmCpuDeltaText.Text = Math.Abs(cpuDelta) > 0.05
            ? string.Format(CultureInfo.InvariantCulture, "{0:+0.0;-0.0}%", cpuDelta)
            : "0.0%";
        SmCpuDeltaText.SetResourceReference(TextBlock.ForegroundProperty, cpuDelta < -0.05 ? "SignalLocal" : "TextSecondary");

        SmVramFreedText.Text = vramMb > 0.1
            ? (vramMb >= 1024 ? $"{vramMb / 1024.0:0.00} GB" : $"{vramMb:0} MB")
            : "0 MB";
        SmVramFreedText.SetResourceReference(TextBlock.ForegroundProperty, vramMb > 0.1 ? "SignalLocal" : "TextSecondary");

        SmTrimmedText.Text = (procs > 0 || svcs > 0) ? $"{procs}p / {svcs}s" : "0p / 0s";
        SmTrimmedText.SetResourceReference(TextBlock.ForegroundProperty, (procs > 0 || svcs > 0) ? "TextPrimary" : "TextSecondary");

        bool canControl = !notInstalled && !_serverModeBusy;
        SetServerModeButtonsEnabled(
            enableSafe: canControl,
            enableDedicated: canControl,
            enableRestore: canControl && (isActive || snap.BootTierApplied));
    }

    private void SetServerModeButtonsEnabled(bool enableSafe, bool enableDedicated, bool enableRestore)
    {
        SmEnableSafeBtn.IsEnabled = enableSafe;
        SmDedicatedAiBtn.IsEnabled = enableDedicated;
        SmRestoreDesktopBtn.IsEnabled = enableRestore;
        ServerModeRefreshBtn.IsEnabled = !_serverModeBusy;
    }

    private async void ServerModeRefresh_Click(object sender, RoutedEventArgs e)
    {
        if (_configStore == null) return;
        await RefreshServerModeStatusAsync(_configStore.Load());
    }

    private async void SmEnableSafe_Click(object sender, RoutedEventArgs e)
        => await ExecuteServerModeAsync(ServerModeActionKind.ApplySafe, ServerModeProfile.Safe, revertBootTier: false);

    private async void SmDedicatedAi_Click(object sender, RoutedEventArgs e)
        => await ExecuteServerModeAsync(ServerModeActionKind.ApplyDedicatedAI, ServerModeProfile.DedicatedAI, revertBootTier: false);

    private async void SmRestoreDesktop_Click(object sender, RoutedEventArgs e)
    {
        bool revertBoot = _lastServerModeSnap?.BootTierApplied == true;
        await ExecuteServerModeAsync(
            revertBoot ? ServerModeActionKind.RestoreFull : ServerModeActionKind.RestoreLive,
            profile: null,
            revertBootTier: revertBoot);
    }

    private async Task ExecuteServerModeAsync(ServerModeActionKind action, ServerModeProfile? profile, bool revertBootTier)
    {
        if (_configStore == null || _serverModeBusy) return;
        var cfg = _configStore.Load();
        var targetMode = OfloConfigStore.ResolveEngineTargetMode(cfg);
        if (targetMode == EngineTargetMode.ClientUnpaired)
        {
            SetStatus("Pair a GPU Server before changing Server Mode.", isError: true);
            return;
        }

        _serverModeBusy = true;
        SetServerModeButtonsEnabled(false, false, false);
        SmActionNoteText.Text = $"Executing {action}...";
        SetStatus($"Running Reversible GPU Server Mode ({action})...", isError: false);

        try
        {
            ServerModeOperationResult res;
            if (targetMode == EngineTargetMode.ClientPaired)
            {
                OfloControlClient? owned = null;
                try
                {
                    var client = _controlClient ?? (owned = new OfloControlClient(_configStore));
                    OfloApiResult<ServerModeOperationResult> apiRes = profile.HasValue
                        ? await client.ApplyServerModeAsync(profile.Value, cfg.LanHost!.Ip, cfg.LanHost.MonitorPort, ct: CancellationToken.None)
                        : await client.RestoreServerModeAsync(revertBootTier, cfg.LanHost!.Ip, cfg.LanHost.MonitorPort, ct: CancellationToken.None);
                    res = apiRes.Ok && apiRes.Data != null
                        ? apiRes.Data
                        : new ServerModeOperationResult { Ok = false, Action = action.ToString(), ExitCode = apiRes.StatusCode, Summary = apiRes.Error };
                }
                finally
                {
                    owned?.Dispose();
                }
            }
            else
            {
                var ctrl = _serverModeController ?? new ServerModeController();
                res = await ctrl.ExecuteActionAsync(action, CancellationToken.None);
            }

            string summary = string.IsNullOrWhiteSpace(res.Summary)
                ? (res.Ok ? $"Server Mode {action} complete." : $"Server Mode {action} failed (exit {res.ExitCode}).")
                : res.Summary;
            SmActionNoteText.Text = summary;
            SetStatus(summary, isError: !res.Ok);
            (System.Windows.Application.Current as App)?.StatsPoller?.RequestSync(forceRefresh: true);
        }
        catch (Exception ex)
        {
            SmActionNoteText.Text = ex.Message;
            SetStatus($"Server Mode error: {ex.Message}", isError: true);
        }
        finally
        {
            _serverModeBusy = false;
            await RefreshServerModeStatusAsync(cfg);
        }
    }

    private async Task<PairStartResponse> DefaultStartHostPairingAsync(CancellationToken ct)
    {
        using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(5) };
        using var resp = await http.PostAsync("http://127.0.0.1:11435/pair/start", new StringContent(""), ct);
        string body = await resp.Content.ReadAsStringAsync(ct);
        if (!resp.IsSuccessStatusCode)
            throw new InvalidOperationException($"HTTP {(int)resp.StatusCode}: {body}");
        var parsed = JsonSerializer.Deserialize<PairStartResponse>(body, JsonOpts);
        if (parsed == null || string.IsNullOrWhiteSpace(parsed.Pin))
            throw new InvalidOperationException("GPU Server returned an empty pairing response.");
        return parsed;
    }

    private async Task<(bool Ok, string Message)> DefaultRevokeAllClientsAsync(CancellationToken ct)
    {
        try
        {
            using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(4) };
            using var resp = await http.PostAsync("http://127.0.0.1:11435/oflo/pair/revoke", new StringContent(""), ct);
            if (resp.IsSuccessStatusCode)
                return (true, "All paired Client PCs revoked and GPU Server bearer token rotated.");
        }
        catch { }

        if (_configStore != null)
        {
            _configStore.RotateHostAuthToken();
            return (true, "GPU Server bearer token rotated locally.");
        }
        return (false, "GPU Server pairing service not reachable.");
    }

    private async Task<(bool Ok, string Message, PairClaimResponse? Response)> DefaultClaimPairAsync(
        string lanIp,
        int monitorPort,
        string pin,
        CancellationToken ct)
    {
        if (!LanAddressPolicy.TryValidateManualLanIp(lanIp, out string safeIp, out string err))
            return (false, err, null);

        using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(6) };
        var req = new PairClaimRequest(pin, Environment.MachineName);
        var content = new StringContent(JsonSerializer.Serialize(req, JsonOpts), Encoding.UTF8, "application/json");
        using var resp = await http.PostAsync($"http://{safeIp}:{monitorPort}/pair/claim", content, ct);
        string body = await resp.Content.ReadAsStringAsync(ct);

        if ((int)resp.StatusCode == 429)
            return (false, "Too many pairing attempts (rate limited). Wait 60 seconds and try again.", null);
        if ((int)resp.StatusCode == 403)
            return (false, "GPU Server rejected this address (only private RFC1918 LAN is allowed).", null);
        if (!resp.IsSuccessStatusCode)
            return (false, $"Pairing rejected (HTTP {(int)resp.StatusCode}): {body}", null);

        var parsed = JsonSerializer.Deserialize<PairClaimResponse>(body, JsonOpts);
        if (parsed == null || string.IsNullOrWhiteSpace(parsed.Token))
            return (false, "GPU Server returned an invalid pairing payload.", null);

        return (true, $"Connected to GPU Server {parsed.HostName} ({safeIp}).", parsed);
    }

    private void ShowClientError(string message)
    {
        ClientErrorText.Text = message;
        ClientErrorText.Visibility = Visibility.Visible;
    }

    private void ClearClientError()
    {
        ClientErrorText.Text = "";
        ClientErrorText.Visibility = Visibility.Collapsed;
    }

    private void SetStatus(string text, bool isError)
    {
        StatusText.Text = text;
        StatusText.SetResourceReference(TextBlock.ForegroundProperty, isError ? "SignalDanger" : "SignalLocal");
    }
}
