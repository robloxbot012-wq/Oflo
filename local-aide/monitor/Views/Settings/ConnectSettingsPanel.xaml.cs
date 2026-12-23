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

    public event Action<OfloConfig>? ConfigUpdated;
    public event Action? GoToServerTabRequested;
    public event Action? GoToClusterTabRequested;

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
            "Cluster" => OfloRole.Cluster,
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

        var nextCluster = (cur.Cluster ?? ClusterConfigDto.Default) with
        {
            Enabled = role == OfloRole.Cluster
        };
        var updated = _configStore.Save(cur with { Role = role, Cluster = nextCluster });
        ApplyRoleVisibility(updated);
        RefreshLocalLanIps();
        RefreshActivePinIfOpen();
        RefreshPairedClientsList();
        RefreshClientPairingBanner(updated);

        if (_discoveryService != null && updated.Role == OfloRole.Client)
        {
            var cached = _discoveryService.GetDiscoveredHosts();
            if (cached.Count > 0) RenderDiscoveredHosts(cached);
        }

        string status = role switch
        {
            OfloRole.Host => "Set this PC as GPU SERVER. Generate a 6-digit PIN to pair a Client PC.",
            OfloRole.Client => "Set this PC as CLIENT PC. Scan LAN or enter your GPU Server IP + 6-digit PIN.",
            OfloRole.Cluster => "Enabled LAN CLUSTER mode (Auto-first). Open the CLUSTER tab to manage peers, Ethernet sync, and fastest-drive routing.",
            _ => "Set this PC as THIS PC ONLY. Running all local AI models and training on 127.0.0.1."
        };
        SetStatus(status, isError: false);
        ConfigUpdated?.Invoke(updated);
    }

    private void ApplyRoleVisibility(OfloConfig cfg)
    {
        HostCard.Visibility = cfg.Role == OfloRole.Host ? Visibility.Visible : Visibility.Collapsed;
        ClientCard.Visibility = cfg.Role == OfloRole.Client ? Visibility.Visible : Visibility.Collapsed;
        if (ClusterCard != null)
            ClusterCard.Visibility = cfg.Role == OfloRole.Cluster ? Visibility.Visible : Visibility.Collapsed;
        StandaloneCard.Visibility = cfg.Role == OfloRole.Standalone ? Visibility.Visible : Visibility.Collapsed;
        bool showServerTabLink = SettingsSheet.ShouldShowServerTab(cfg);
        if (GoToServerTabBtn != null)
            GoToServerTabBtn.Visibility = showServerTabLink ? Visibility.Visible : Visibility.Collapsed;

        StyleRoleCard(RoleStandaloneCardBtn, RoleStandaloneBadge, RoleStandaloneBadgeText, RoleStandaloneTitle, RoleStandaloneSubtitle, cfg.Role == OfloRole.Standalone);
        StyleRoleCard(RoleHostCardBtn, RoleHostBadge, RoleHostBadgeText, RoleHostTitle, RoleHostSubtitle, cfg.Role == OfloRole.Host);
        StyleRoleCard(RoleClientCardBtn, RoleClientBadge, RoleClientBadgeText, RoleClientTitle, RoleClientSubtitle, cfg.Role == OfloRole.Client);
        if (RoleClusterCardBtn != null)
            StyleRoleCard(RoleClusterCardBtn, RoleClusterBadge, RoleClusterBadgeText, RoleClusterTitle, RoleClusterSubtitle, cfg.Role == OfloRole.Cluster);

        if (cfg.Role == OfloRole.Cluster)
        {
            var cluster = cfg.Cluster ?? ClusterConfigDto.Default;
            bool isServer = cluster.EffectiveIsServer();
            RoleStatusBadgeText.Text = isServer
                ? "LAN CLUSTER · SERVER"
                : (cluster.ContributeHostHardware ? "LAN CLUSTER · HOST (POOL ON)" : "LAN CLUSTER · HOST (CONSUME ONLY)");
            RoleStatusBadge.SetResourceReference(Border.BorderBrushProperty, "SignalLocal");
            RoleStatusBadgeText.SetResourceReference(TextBlock.ForegroundProperty, "SignalLocal");
            UpdateClusterQuickCard(cfg, cluster);
        }
        else if (cfg.Role == OfloRole.Host)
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

    private void UpdateClusterQuickCard(OfloConfig cfg, ClusterConfigDto cluster)
    {
        bool isServer = cluster.EffectiveIsServer();

        if (ClusterRoleStatusBadge != null && ClusterRoleStatusBadgeText != null)
        {
            ClusterRoleStatusBadgeText.Text = isServer
                ? "CLUSTER ROLE: SERVER"
                : (cluster.ContributeHostHardware ? "CLUSTER ROLE: HOST · POOL ON" : "CLUSTER ROLE: HOST · CONSUME ONLY");
            string tone = isServer || cluster.ContributeHostHardware ? "SignalLocal" : "SignalWarning";
            string tint = isServer || cluster.ContributeHostHardware ? "TintLocalBg" : "TintWarningBg";
            ClusterRoleStatusBadge.SetResourceReference(Border.BackgroundProperty, tint);
            ClusterRoleStatusBadge.SetResourceReference(Border.BorderBrushProperty, tone);
            ClusterRoleStatusBadgeText.SetResourceReference(TextBlock.ForegroundProperty, tone);
        }

        if (ClusterQuickSummaryText != null)
        {
            ClusterQuickSummaryText.Text = isServer
                ? "This PC is the Main AI Server. Generate a 6-digit PIN below for Host PCs or OfloNodes to connect. Switch Server/Host role or Ethernet settings in CLUSTER."
                : (cluster.ContributeHostHardware
                    ? "This PC is a Cluster Host (Contributing GPU & RAM). Connect to your Main Server PC below, or manage Role/Contribute/Ethernet in CLUSTER."
                    : "This PC is a Cluster Host (Consume Only — showing ONLY Server PC + cluster-only GPUs). Connect to your Main Server PC below, or change in CLUSTER.");
        }

        if (ClusterWorkerJoinGrid != null)
            ClusterWorkerJoinGrid.Visibility = isServer ? Visibility.Collapsed : Visibility.Visible;
        if (ClusterCoordPinBar != null)
            ClusterCoordPinBar.Visibility = isServer ? Visibility.Visible : Visibility.Collapsed;

        if (ClusterPairedServerBanner != null && ClusterPairedServerText != null)
        {
            if (!isServer && cfg.LanHost != null && !string.IsNullOrWhiteSpace(cfg.LanHost.Ip))
            {
                ClusterPairedServerBanner.Visibility = Visibility.Visible;
                ClusterPairedServerText.Text = $"CONNECTED TO MAIN SERVER PC: {cfg.LanHost.HostName} ({cfg.LanHost.Ip}:{cfg.LanHost.MonitorPort})";
                if (string.IsNullOrWhiteSpace(ClusterCoordIpBox.Text))
                    ClusterCoordIpBox.Text = cfg.LanHost.Ip;
            }
            else
            {
                ClusterPairedServerBanner.Visibility = Visibility.Collapsed;
            }
        }

        var ifaces = LanAddressPolicy.GetLocalClusterInterfaces();
        string ifaceText = ifaces.Count > 0
            ? string.Join(" · ", ifaces.Take(2).Select(i => $"{i.NicName} {i.Address} ({(i.LinkClass == ClusterLinkClass.WiredEthernet ? "Wired" : "Wi-Fi")})"))
            : "127.0.0.1 loopback only";
        if (ClusterQuickNicText != null)
        {
            string linkLabel = cluster.NetworkLinkMode == ClusterNetworkLinkMode.Ethernet ? "ETHERNET" : "LAN";
            ClusterQuickNicText.Text = $"Link Mode: {linkLabel} · {cluster.TransportMode.ToDisplayLabel()} · {ifaceText}";
        }
        if (ClusterLocalIpsBox != null)
        {
            if (_localLanIpsOverride != null)
            {
                var custom = _localLanIpsOverride();
                ClusterLocalIpsBox.Text = custom.Length > 0
                    ? string.Join("   ·   ", custom.Select(ip => $"{ip}:11435"))
                    : "No active LAN/Ethernet interface found (127.0.0.1 loopback only)";
            }
            else
            {
                ClusterLocalIpsBox.Text = ifaces.Count > 0
                    ? string.Join("   ·   ", ifaces.Select(i => $"{i.Address}:11435 ({(i.LinkClass == ClusterLinkClass.WiredEthernet ? "Wired" : "Wi-Fi")})"))
                    : "No active LAN/Ethernet interface found (127.0.0.1 loopback only)";
            }
        }
    }

    private void OpenClusterSettings_Click(object sender, RoutedEventArgs e)
    {
        GoToClusterTabRequested?.Invoke();
    }

    private async void ClusterScanLan_Click(object sender, RoutedEventArgs e)
    {
        if (ClusterScanLanBtn == null) return;
        ClusterScanLanBtn.IsEnabled = false;
        SetStatus("Scanning private LAN for Main Server PCs (UDP :11437)...", isError: false);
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

            RenderClusterDiscoveredServers(hosts);
            SetStatus(
                hosts.Count > 0
                    ? $"Found {hosts.Count} Main Server PC(s) on LAN. Click one to fill its IP, enter the 6-digit PIN, and click [ CONNECT ]."
                    : "No UDP :11437 beacons heard. Enter your Main Server PC LAN or Direct Ethernet (169.254.x.x) IP manually below.",
                isError: false);
        }
        catch (Exception ex)
        {
            SetStatus($"LAN scan error: {ex.Message}", isError: true);
        }
        finally
        {
            ClusterScanLanBtn.IsEnabled = true;
        }
    }

    private void RenderClusterDiscoveredServers(IReadOnlyList<DiscoveredLanHost> hosts)
    {
        if (ClusterDiscoveredServersPanel == null || ClusterDiscoveredServersBorder == null) return;
        ClusterDiscoveredServersPanel.Children.Clear();
        if (hosts.Count == 0)
        {
            ClusterDiscoveredServersBorder.Visibility = Visibility.Collapsed;
            return;
        }

        ClusterDiscoveredServersBorder.Visibility = Visibility.Visible;
        foreach (var h in hosts)
        {
            Action selectServer = () =>
            {
                ClusterCoordIpBox.Text = h.LanIp;
                ClusterCoordPinBox.Focus();
                ClusterCoordPinBox.SelectAll();
                SetStatus($"Selected Main Server PC {h.HostName} ({h.LanIp}). Enter its 6-digit PIN and click [ CONNECT ].", isError: false);
            };

            var card = new Border
            {
                BorderThickness = new Thickness(1),
                CornerRadius = new CornerRadius(0),
                Padding = new Thickness(8, 5, 8, 5),
                Margin = new Thickness(0, 0, 0, 4),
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
                MinHeight = 22,
                FontSize = 10,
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
            var title = new TextBlock { Text = $"{h.HostName}  ·  {h.LanIp}:{h.RouterPort}{openTag}", FontSize = 11.5 };
            title.SetResourceReference(StyleProperty, "TypeHeadline");
            if (h.PairingOpen)
                title.SetResourceReference(TextBlock.ForegroundProperty, "SignalLocal");
            info.Children.Add(title);

            string gpuInfo = !string.IsNullOrWhiteSpace(h.GpuName)
                ? $"{h.GpuName} ({h.VramTotalMb / 1024.0:0.#} GB)"
                : "GPU telemetry pending";
            var sub = new TextBlock { Text = gpuInfo, FontSize = 10 };
            sub.SetResourceReference(StyleProperty, "TypeCaption");
            info.Children.Add(sub);

            dock.Children.Add(info);
            card.Child = dock;
            ClusterDiscoveredServersPanel.Children.Add(card);
        }
    }

    private void UnpairClusterHost_Click(object sender, RoutedEventArgs e)
    {
        if (_configStore == null) return;
        var cur = _configStore.Load();
        var updated = _configStore.Save(cur with { LanHost = null }, projectCompatFiles: true);
        var sec = _configStore.LoadSecrets();
        if (!string.IsNullOrWhiteSpace(sec.PairedHostToken))
        {
            sec.PairedHostToken = "";
            _configStore.SaveSecrets(sec);
        }
        RefreshFromConfig();
        SetStatus("Unpaired from Main Server PC. Enter a Server IP + 6-digit PIN to reconnect.", isError: false);
        ConfigUpdated?.Invoke(updated);
    }

    private async void ClusterJoinNow_Click(object sender, RoutedEventArgs e)
    {
        if (_configStore == null) return;
        ClearClientError();
        var cur = _configStore.Load();
        bool allowDirect = (cur.Cluster ?? ClusterConfigDto.Default).TransportMode.AllowsWiredLinkLocal();
        if (!LanAddressPolicy.TryValidateClusterLanIp(ClusterCoordIpBox.Text, allowDirect, out string normIp, out string err))
        {
            SetStatus(err, isError: true);
            return;
        }

        string pin = new string((ClusterCoordPinBox.Text ?? "").Where(char.IsDigit).ToArray());
        if (pin.Length != 6)
        {
            SetStatus("Enter the exact 6-digit pairing PIN displayed on your Main Server PC.", isError: true);
            return;
        }

        ClusterJoinNowBtn.IsEnabled = false;
        SetStatus($"Connecting to Main Server PC {normIp}:11435...", isError: false);
        try
        {
            bool ok;
            string message;
            PairClaimResponse? response;
            bool persistedAlready = false;

            if (_claimPairAsync != null)
            {
                (ok, message, response) = await _claimPairAsync(normIp, 11435, pin, CancellationToken.None);
            }
            else if (_controlClient != null)
            {
                var apiRes = await _controlClient.ClaimPairAsync(
                    normIp,
                    pin,
                    Environment.MachineName,
                    11435,
                    persistToStore: true,
                    ct: CancellationToken.None,
                    allowEthernetDirectLinkLocal: allowDirect,
                    preserveClusterRole: true);
                ok = apiRes.Ok;
                message = apiRes.Ok ? $"Connected to Main Server PC {apiRes.Data?.HostName ?? normIp}." : apiRes.Error;
                response = apiRes.Data;
                persistedAlready = apiRes.Ok;
            }
            else
            {
                using var client = new OfloControlClient(_configStore);
                var apiRes = await client.ClaimPairAsync(
                    normIp,
                    pin,
                    Environment.MachineName,
                    11435,
                    persistToStore: true,
                    ct: CancellationToken.None,
                    allowEthernetDirectLinkLocal: allowDirect,
                    preserveClusterRole: true);
                ok = apiRes.Ok;
                message = apiRes.Ok ? $"Connected to Main Server PC {apiRes.Data?.HostName ?? normIp}." : apiRes.Error;
                response = apiRes.Data;
                persistedAlready = apiRes.Ok;
            }

            if (!ok)
            {
                SetStatus(message, isError: true);
                return;
            }

            ClusterCoordPinBox.Text = "";
            var updated = _configStore.Load();
            if (!persistedAlready && response != null)
            {
                var sec = _configStore.LoadSecrets();
                sec.PairedHostToken = response.Token;
                _configStore.SaveSecrets(sec);

                var binding = new LanHostBinding(
                    normIp,
                    string.IsNullOrWhiteSpace(response.HostName) ? normIp : response.HostName,
                    response.RouterPort > 0 ? response.RouterPort : 11434,
                    response.MonitorPort > 0 ? response.MonitorPort : 11435,
                    response.PairedAtUtc == default ? DateTimeOffset.UtcNow : response.PairedAtUtc);

                var nextCluster = (updated.Cluster ?? ClusterConfigDto.Default) with
                {
                    Enabled = true,
                    NodeMode = ClusterMachineRole.Host
                };
                var localWithBinding = updated with
                {
                    Role = OfloRole.Cluster,
                    Cluster = nextCluster,
                    LanHost = binding,
                    LastKnownLanHost = binding
                };
                updated = _configStore.Save(
                    response.Config != null
                        ? OfloConfigStore.MergeRemoteHostConfig(localWithBinding, response.Config)
                        : localWithBinding);
            }

            var poller = App.Instance?.StatsPoller;
            if (poller != null)
            {
                poller.ReloadOfloConfig();
                try { await poller.NotifyHostContributionChangedAsync(updated); } catch { }
                try { await poller.RequestSyncAsync(forceRefresh: true); } catch { }
            }

            RefreshFromConfig();
            ConfigUpdated?.Invoke(updated);
            SetStatus(
                string.IsNullOrWhiteSpace(message)
                    ? $"Connected to Main Server PC {normIp} as Cluster Host — Server metrics & unified model catalog synced."
                    : message,
                isError: false);
        }
        catch (Exception ex)
        {
            SetStatus($"Cluster connect failed: {ex.Message}", isError: true);
        }
        finally
        {
            ClusterJoinNowBtn.IsEnabled = true;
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

        bool isCluster = cfg.Role == OfloRole.Cluster;
        string serverNoun = isCluster ? "Main Server PC" : "GPU Server";
        string connectLabel = isCluster ? "[ CONNECT ]" : "[ CONNECT TO GPU SERVER ]";
        string modeHint = isCluster ? "LAN CLUSTER (SERVER)" : "GPU SERVER";

        ClearClientError();
        if (isCluster && ClusterCoordIpBox != null)
            ClusterCoordIpBox.Text = last.Ip;
        else
            ManualIpBox.Text = last.Ip;

        ReconnectLastHostBtn.IsEnabled = false;
        SetStatus($"Probing last known {serverNoun} {last.HostName} ({last.Ip}:{last.MonitorPort})...", isError: false);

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
                        var localWithBinding = isCluster
                            ? cfg with
                            {
                                Role = OfloRole.Cluster,
                                Cluster = (cfg.Cluster ?? ClusterConfigDto.Default) with
                                {
                                    Enabled = true,
                                    NodeMode = ClusterMachineRole.Host
                                },
                                LanHost = last,
                                LastKnownLanHost = last
                            }
                            : cfg with { Role = OfloRole.Client, LanHost = last, LastKnownLanHost = last };

                        var restored = OfloConfigStore.MergeRemoteHostConfig(localWithBinding, cfgRes.Data);
                        var saved = _configStore.Save(restored, projectCompatFiles: true);

                        var poller = App.Instance?.StatsPoller;
                        if (poller != null)
                        {
                            poller.ReloadOfloConfig();
                            if (OfloConfigStore.IsClusterConsumerHost(saved))
                            {
                                try { await poller.NotifyHostContributionChangedAsync(saved); } catch { }
                            }
                            try { await poller.RequestSyncAsync(forceRefresh: true); } catch { }
                        }

                        RefreshFromConfig();
                        ConfigUpdated?.Invoke(saved);
                        SetStatus($"Reconnected to {serverNoun} {last.HostName} ({last.Ip}).", isError: false);
                        return;
                    }
                }

                // Probe public /oflo/info so the user gets immediate reachability feedback
                var infoRes = await client.GetInfoAsync(last.Ip, last.MonitorPort, CancellationToken.None);
                var pinBox = isCluster && ClusterCoordPinBox != null ? ClusterCoordPinBox : PairPinBox;
                pinBox.Focus();
                pinBox.SelectAll();
                if (infoRes.Ok && infoRes.Data != null)
                {
                    string pinPrompt = infoRes.Data.PairingOpen
                        ? $"{serverNoun} {infoRes.Data.HostName} ({last.Ip}) is online with pairing open — enter its 6-digit PIN and click {connectLabel}."
                        : $"{serverNoun} {infoRes.Data.HostName} ({last.Ip}) is online. Click [ GENERATE 6-DIGIT PIN ] on the {serverNoun}, then enter the PIN below.";
                    SetStatus(pinPrompt, isError: false);
                }
                else
                {
                    SetStatus($"Pre-filled {last.Ip}. {serverNoun} did not respond on :{last.MonitorPort} ({infoRes.Error}). Ensure Oflo is running in {modeHint} mode.", isError: true);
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
            string formattedPin = pinDigits.Length == 6
                ? $"{pinDigits.Substring(0, 3)} {pinDigits.Substring(3, 3)}"
                : pinDigits;
            PinValueBox.Text = formattedPin;
            if (ClusterCoordPinSummaryText != null)
            {
                string ipHint = resp.LanIps != null && resp.LanIps.Length > 0 ? $" · IP: {resp.LanIps[0]}" : "";
                ClusterCoordPinSummaryText.Text = $"ACTIVE CLUSTER PIN: {formattedPin}{ipHint} (5 min TTL, single-use)";
                ClusterCoordPinSummaryText.SetResourceReference(TextBlock.ForegroundProperty, "SignalLocal");
            }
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
                var poller = App.Instance?.StatsPoller;
                if (poller != null)
                {
                    poller.ReloadOfloConfig();
                    try { await poller.RequestSyncAsync(forceRefresh: true); } catch { }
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

    private void GoToServerTab_Click(object sender, RoutedEventArgs e)
    {
        GoToServerTabRequested?.Invoke();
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
