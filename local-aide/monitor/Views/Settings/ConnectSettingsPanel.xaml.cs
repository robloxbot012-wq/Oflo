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
    private LanPairingManager? _subscribedPairingManager;
    private OfloConfigStore? _subscribedConfigStore;
    private StatsPoller? _subscribedPoller;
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
        _pairingManager = pairingManager ?? App.Instance?.PairingManager ?? App.Instance?.StatsPoller?.PairingManager;
        _controlClient = controlClient;
        _startHostPairingAsync = startHostPairingAsync;
        _revokeAllClientsAsync = revokeAllClientsAsync;
        _getPairedClients = getPairedClients;
        _scanLanHostsAsync = scanLanHostsAsync;
        _claimPairAsync = claimPairAsync;
        _localLanIpsOverride = localLanIpsOverride;
        _serverModeController = serverModeController ?? (System.Windows.Application.Current as App)?.ServerModeController ?? new ServerModeController();
        _serverModeStatusOverrideAsync = serverModeStatusOverrideAsync;
        SubscribeLiveEvents();
        RefreshFromConfig();
    }

    private void SubscribeLiveEvents()
    {
        UnsubscribeLiveEvents();
        if (_pairingManager != null)
        {
            _subscribedPairingManager = _pairingManager;
            _subscribedPairingManager.PairingStateChanged += OnPairingStateChanged;
        }
        if (_configStore != null)
        {
            _subscribedConfigStore = _configStore;
            _subscribedConfigStore.ConfigChanged += OnExternalConfigChanged;
        }
        var poller = App.Instance?.StatsPoller;
        if (poller != null)
        {
            _subscribedPoller = poller;
            _subscribedPoller.RemotePairingRevoked += OnRemotePairingRevoked;
        }
    }

    private void UnsubscribeLiveEvents()
    {
        if (_subscribedPairingManager != null)
        {
            _subscribedPairingManager.PairingStateChanged -= OnPairingStateChanged;
            _subscribedPairingManager = null;
        }
        if (_subscribedConfigStore != null)
        {
            _subscribedConfigStore.ConfigChanged -= OnExternalConfigChanged;
            _subscribedConfigStore = null;
        }
        if (_subscribedPoller != null)
        {
            _subscribedPoller.RemotePairingRevoked -= OnRemotePairingRevoked;
            _subscribedPoller = null;
        }
    }

    private void OnPairingStateChanged()
    {
        Dispatcher.BeginInvoke(() =>
        {
            RefreshActivePinIfOpen();
            RefreshPairedClientsList();
        });
    }

    private void OnExternalConfigChanged(OfloConfig cfg)
    {
        Dispatcher.BeginInvoke(() =>
        {
            RefreshClientPairingBanner(cfg);
        });
    }

    private void OnRemotePairingRevoked(string serverIp, string reason)
    {
        Dispatcher.BeginInvoke(() =>
        {
            RefreshFromConfig();
            ShowClientError($"Unpaired by GPU Server ({serverIp}). Generate a new 6-digit PIN on the GPU Server to reconnect.");
        });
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
        UnsubscribeLiveEvents();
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
            OfloRole.Host => "Set this PC as GPU SERVER. Choose LAN or Ethernet and generate a 6-digit PIN to pair a Client PC.",
            OfloRole.Client => "Set this PC as CLIENT PC. Choose LAN or Ethernet, scan for your GPU Server, or enter its IP + 6-digit PIN.",
            OfloRole.Cluster => "LAN CLUSTER active automatically — configure Server/Host role, LAN or Ethernet pairing, and hardware settings in the CLUSTER tab.",
            _ => "Set this PC as THIS PC ONLY. Running all local AI models and training on 127.0.0.1."
        };
        SetStatus(status, isError: false);
        ConfigUpdated?.Invoke(updated);
    }

    private void NetworkLinkModeBtn_Click(object sender, RoutedEventArgs e)
    {
        if (_configStore == null || sender is not FrameworkElement fe || fe.Tag is not string tag) return;
        var mode = string.Equals(tag, "Ethernet", StringComparison.OrdinalIgnoreCase)
            ? ClusterNetworkLinkMode.Ethernet
            : ClusterNetworkLinkMode.Lan;

        var cur = _configStore.Load();
        if (cur.NetworkLinkMode == mode)
        {
            ApplyLinkModeVisuals(cur);
            RefreshLocalLanIps();
            return;
        }

        var updated = _configStore.Save(cur with { NetworkLinkMode = mode });
        ApplyRoleVisibility(updated);
        RefreshLocalLanIps();
        RefreshClientPairingBanner(updated);
        SetStatus(
            mode == ClusterNetworkLinkMode.Ethernet
                ? "Switched to ETHERNET mode — binds discovery and pairing to physical wired Ethernet (direct cable 169.254.x.x or wired switch)."
                : "Switched to LAN mode — uses private RFC1918 Wi-Fi & wired LAN (192.168.x.x / 10.x.x.x).",
            isError: false);
        ConfigUpdated?.Invoke(updated);
    }

    private void ApplyLinkModeVisuals(OfloConfig cfg)
    {
        bool isEth = cfg.NetworkLinkMode == ClusterNetworkLinkMode.Ethernet;

        if (HostLinkLanBtn != null && HostLinkEthBtn != null)
        {
            StyleRoleCard(HostLinkLanBtn, HostLinkLanBadge, HostLinkLanBadgeText, HostLinkLanTitle, HostLinkLanSubtitle, !isEth);
            StyleRoleCard(HostLinkEthBtn, HostLinkEthBadge, HostLinkEthBadgeText, HostLinkEthTitle, HostLinkEthSubtitle, isEth);
        }
        if (ClientLinkLanBtn != null && ClientLinkEthBtn != null)
        {
            StyleRoleCard(ClientLinkLanBtn, ClientLinkLanBadge, ClientLinkLanBadgeText, ClientLinkLanTitle, ClientLinkLanSubtitle, !isEth);
            StyleRoleCard(ClientLinkEthBtn, ClientLinkEthBadge, ClientLinkEthBadgeText, ClientLinkEthTitle, ClientLinkEthSubtitle, isEth);
        }

        if (LocalLanIpsLabel != null)
            LocalLanIpsLabel.Text = isEth ? "GPU SERVER ETHERNET IPS" : "GPU SERVER LAN IPS";
        if (HostStep1Text != null)
            HostStep1Text.Text = isEth
                ? "1. Plug in your Ethernet cable (direct or switch) and note the GPU Server Ethernet IP below"
                : "1. Note this GPU Server LAN IP below";

        if (ScanLanBtn != null)
            ScanLanBtn.Content = isEth ? "[ SCAN ETHERNET FOR GPU SERVER ]" : "[ SCAN LAN FOR GPU SERVER ]";
        if (ClientStep1Text != null)
            ClientStep1Text.Text = isEth
                ? "1. Plug in Ethernet cable, click [ SCAN ETHERNET FOR GPU SERVER ], or type its Ethernet IP (169.254.x.x or wired IP) below"
                : "1. Click [ SCAN LAN FOR GPU SERVER ] or type its LAN IP below";
        if (DiscoveredHostsHeaderText != null)
            DiscoveredHostsHeaderText.Text = isEth
                ? "DISCOVERED GPU SERVERS OVER ETHERNET (UDP :11437)"
                : "DISCOVERED GPU SERVERS (UDP :11437)";
        if (ManualIpLabel != null)
            ManualIpLabel.Text = isEth
                ? "GPU Server Ethernet IP (169.254.x.x or wired IP)"
                : "GPU Server LAN IP (e.g. 192.168.1.50)";

        if (ClientEthernetNicBanner != null && ClientEthernetNicText != null)
        {
            ClientEthernetNicBanner.Visibility = isEth ? Visibility.Visible : Visibility.Collapsed;
            if (isEth)
            {
                var wired = LanAddressPolicy.GetDiscoveryInterfaces(ethernetOnly: true, includeWiredLinkLocal: true);
                if (wired.Count > 0)
                {
                    string summary = string.Join(" · ", wired.Select(i =>
                    {
                        string spd = i.SpeedMbps >= 1000 ? $"{i.SpeedMbps / 1000.0:0.#} Gbps" : (i.SpeedMbps > 0 ? $"{i.SpeedMbps} Mbps" : "Wired");
                        return $"{i.NicName} ({spd}) {i.Address}{(i.IsLinkLocal ? " Direct Cable" : "")}";
                    }));
                    ClientEthernetNicText.Text = $"ETHERNET READY · {summary}";
                    ClientEthernetNicText.SetResourceReference(TextBlock.ForegroundProperty, "SignalLocal");
                    ClientEthernetNicBanner.SetResourceReference(Border.BorderBrushProperty, "SignalLocal");
                }
                else
                {
                    ClientEthernetNicText.Text = "NO ACTIVE ETHERNET NIC DETECTED — Plug in an Ethernet cable (direct PC-to-PC or via switch) to pair over Ethernet.";
                    ClientEthernetNicText.SetResourceReference(TextBlock.ForegroundProperty, "SignalWarning");
                    ClientEthernetNicBanner.SetResourceReference(Border.BorderBrushProperty, "SignalWarning");
                }
            }
        }
    }

    private void ApplyRoleVisibility(OfloConfig cfg)
    {
        HostCard.Visibility = cfg.Role == OfloRole.Host ? Visibility.Visible : Visibility.Collapsed;
        ClientCard.Visibility = cfg.Role == OfloRole.Client ? Visibility.Visible : Visibility.Collapsed;
        StandaloneCard.Visibility = cfg.Role == OfloRole.Standalone ? Visibility.Visible : Visibility.Collapsed;
        bool showServerTabLink = SettingsSheet.ShouldShowServerTab(cfg);
        if (GoToServerTabBtn != null)
            GoToServerTabBtn.Visibility = showServerTabLink ? Visibility.Visible : Visibility.Collapsed;

        StyleRoleCard(RoleStandaloneCardBtn, RoleStandaloneBadge, RoleStandaloneBadgeText, RoleStandaloneTitle, RoleStandaloneSubtitle, cfg.Role == OfloRole.Standalone);
        StyleRoleCard(RoleHostCardBtn, RoleHostBadge, RoleHostBadgeText, RoleHostTitle, RoleHostSubtitle, cfg.Role == OfloRole.Host);
        StyleRoleCard(RoleClientCardBtn, RoleClientBadge, RoleClientBadgeText, RoleClientTitle, RoleClientSubtitle, cfg.Role == OfloRole.Client);
        if (RoleClusterCardBtn != null)
            StyleRoleCard(RoleClusterCardBtn, RoleClusterBadge, RoleClusterBadgeText, RoleClusterTitle, RoleClusterSubtitle, cfg.Role == OfloRole.Cluster);

        ApplyLinkModeVisuals(cfg);

        if (cfg.Role == OfloRole.Cluster)
        {
            var cluster = cfg.Cluster ?? ClusterConfigDto.Default;
            bool isServer = cluster.EffectiveIsServer();
            RoleStatusBadgeText.Text = isServer
                ? "LAN CLUSTER · SERVER"
                : (cluster.ContributeHostHardware ? "LAN CLUSTER · HOST (POOL ON)" : "LAN CLUSTER · HOST (CONSUME ONLY)");
            RoleStatusBadge.SetResourceReference(Border.BorderBrushProperty, "SignalLocal");
            RoleStatusBadgeText.SetResourceReference(TextBlock.ForegroundProperty, "SignalLocal");
        }
        else if (cfg.Role == OfloRole.Host)
        {
            string linkTag = cfg.NetworkLinkMode == ClusterNetworkLinkMode.Ethernet ? "ETHERNET" : "LAN";
            RoleStatusBadgeText.Text = $"GPU SERVER · {linkTag} · :11435";
            RoleStatusBadge.SetResourceReference(Border.BorderBrushProperty, "SignalLocal");
            RoleStatusBadgeText.SetResourceReference(TextBlock.ForegroundProperty, "SignalLocal");
        }
        else if (cfg.Role == OfloRole.Client)
        {
            bool paired = cfg.LanHost != null && !string.IsNullOrWhiteSpace(cfg.LanHost.Ip);
            string linkTag = cfg.NetworkLinkMode == ClusterNetworkLinkMode.Ethernet ? "ETH" : "LAN";
            RoleStatusBadgeText.Text = paired ? $"CLIENT PC ({linkTag}) -> {cfg.LanHost!.Ip}" : $"CLIENT PC · {linkTag} · UNPAIRED";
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
        var cfg = _configStore?.Load() ?? OfloConfig.Default;
        bool isEth = cfg.NetworkLinkMode == ClusterNetworkLinkMode.Ethernet;

        if (_localLanIpsOverride != null)
        {
            var custom = _localLanIpsOverride();
            LocalLanIpsBox.Text = custom.Length > 0
                ? string.Join("   ·   ", custom.Select(ip => $"{ip}:11435"))
                : (isEth
                    ? "No active wired Ethernet interface found — plug in an Ethernet cable"
                    : "No active RFC1918 LAN interface found (127.0.0.1 loopback only)");
            return;
        }

        if (isEth)
        {
            var wired = LanAddressPolicy.GetDiscoveryInterfaces(ethernetOnly: true, includeWiredLinkLocal: true);
            if (wired.Count == 0)
            {
                LocalLanIpsBox.Text = "No active wired Ethernet interface found — plug in an Ethernet cable (direct PC-to-PC or switch)";
                return;
            }
            LocalLanIpsBox.Text = string.Join("   ·   ", wired.Select(i =>
            {
                string spd = i.SpeedMbps >= 1000 ? $"{i.SpeedMbps / 1000.0:0.#} Gbps" : (i.SpeedMbps > 0 ? $"{i.SpeedMbps} Mbps" : "Wired");
                return $"{i.Address}:11435 ({i.NicName} · {spd}{(i.IsLinkLocal ? " · Direct" : "")})";
            }));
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
        else
        {
            _activePinExpiresUtc = null;
            _pinTimer.Stop();
            PinValueBox.Text = "--- ---";
            bool hasPaired = _pairingManager.GetPairedClients().Count > 0;
            PinCountdownText.Text = hasPaired
                ? "Previous PIN claimed (single-use). Click [ GENERATE 6-DIGIT PIN ] to pair another PC."
                : "Click [ GENERATE 6-DIGIT PIN ] to open a 5-minute single-use pairing window.";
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
            var clientCopy = c;
            var row = new DockPanel { Margin = new Thickness(0, 2, 0, 2) };

            if (_pairingManager != null && _getPairedClients == null)
            {
                var unpairBtn = new Button
                {
                    Content = "[ UNPAIR ]",
                    Padding = new Thickness(7, 1, 7, 1),
                    MinHeight = 20,
                    FontSize = 9.5,
                    Margin = new Thickness(8, 0, 0, 0),
                    VerticalAlignment = VerticalAlignment.Center
                };
                unpairBtn.SetResourceReference(StyleProperty, "AppleSecondaryButton");
                unpairBtn.Click += (_, _) =>
                {
                    _pairingManager.RemovePairedClient(clientCopy.Ip, clientCopy.ClientName, null, markIpRevoked: true);
                    System.Net.IPAddress.TryParse(clientCopy.Ip, out var ipAddr);
                    App.Instance?.StatsPoller?.HostServer?.RemoveHostContribution(ipAddr, null, clientCopy.ClientName);
                    RefreshPairedClientsList();
                    SetStatus($"Unpaired {clientCopy.ClientName} ({clientCopy.Ip}). It will disconnect automatically within seconds.", isError: false);
                };
                DockPanel.SetDock(unpairBtn, Dock.Right);
                row.Children.Add(unpairBtn);
            }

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
                PairPinBox.Focus();
                PairPinBox.SelectAll();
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
            _activePinExpiresUtc = resp.ExpiresAtUtc;
            if (resp.LanIps != null && resp.LanIps.Length > 0)
            {
                LocalLanIpsBox.Text = string.Join("   ·   ", resp.LanIps.Select(ip => $"{ip}:{resp.MonitorPort}"));
            }
            _pinTimer.Start();
            UpdatePinCountdown();
            bool isEth = (_configStore?.Load().NetworkLinkMode ?? ClusterNetworkLinkMode.Lan) == ClusterNetworkLinkMode.Ethernet;
            SetStatus(
                isEth
                    ? "Pairing window open over physical Ethernet (5 min TTL, max 5 attempts). Enter Ethernet IP + PIN on your Client PC."
                    : "Pairing window open on private LAN (5 min TTL, max 5 attempts). Enter IP + PIN on your Client PC.",
                isError: false);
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
        var curCfg = _configStore?.Load() ?? OfloConfig.Default;
        bool isEth = curCfg.NetworkLinkMode == ClusterNetworkLinkMode.Ethernet;
        ScanLanBtn.IsEnabled = false;
        SetStatus(
            isEth
                ? "Scanning physical wired Ethernet (169.254.x.x direct cable & switch) for Oflo GPU Servers (UDP :11437)..."
                : "Scanning private RFC1918 LAN for Oflo GPU Servers (UDP :11437)...",
            isError: false);
        var hintIps = new List<string>();
        if (curCfg.LanHost != null && !string.IsNullOrWhiteSpace(curCfg.LanHost.Ip)) hintIps.Add(curCfg.LanHost.Ip);
        if (curCfg.LastKnownLanHost != null && !string.IsNullOrWhiteSpace(curCfg.LastKnownLanHost.Ip)) hintIps.Add(curCfg.LastKnownLanHost.Ip);
        if (ManualIpBox != null && !string.IsNullOrWhiteSpace(ManualIpBox.Text)) hintIps.Add(ManualIpBox.Text);

        try
        {
            IReadOnlyList<DiscoveredLanHost> hosts;
            if (_scanLanHostsAsync != null)
            {
                hosts = await _scanLanHostsAsync(CancellationToken.None);
            }
            else if (_discoveryService != null)
            {
                hosts = await _discoveryService.ScanAsync(
                    TimeSpan.FromMilliseconds(2000),
                    CancellationToken.None,
                    allowWiredLinkLocal: isEth,
                    ethernetOnly: isEth,
                    hintIps: hintIps);
            }
            else
            {
                using var ephemeral = new LanDiscoveryService();
                hosts = await ephemeral.ScanAsync(
                    TimeSpan.FromMilliseconds(2000),
                    CancellationToken.None,
                    allowWiredLinkLocal: isEth,
                    ethernetOnly: isEth,
                    hintIps: hintIps);
            }

            RenderDiscoveredHosts(hosts);
            SetStatus(
                hosts.Count > 0
                    ? $"Found {hosts.Count} GPU Server(s) over {(isEth ? "Ethernet" : "LAN")}. Click one to auto-fill its IP."
                    : (isEth
                        ? "No UDP :11437 beacons heard over Ethernet. Verify both PCs are set to ETHERNET and enter the GPU Server Ethernet IP (169.254.x.x or wired IP) below."
                        : "No UDP :11437 beacons heard. Enter your GPU Server RFC1918 LAN IP manually below."),
                isError: false);
        }
        catch (Exception ex)
        {
            SetStatus($"{(isEth ? "Ethernet" : "LAN")} scan error: {ex.Message}", isError: true);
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
        bool isEth = (_configStore?.Load().NetworkLinkMode ?? ClusterNetworkLinkMode.Lan) == ClusterNetworkLinkMode.Ethernet;
        LanAddressPolicy.ExtractIpAndOptionalPort(ManualIpBox.Text, out _, out int? parsedPort);
        int targetPort = parsedPort ?? 11435;
        bool validIp = isEth
            ? LanAddressPolicy.TryValidateClusterLanIp(ManualIpBox.Text, allowEthernetDirectLinkLocal: true, out string normalizedIp, out string ipError)
            : LanAddressPolicy.TryValidateManualLanIp(ManualIpBox.Text, out normalizedIp, out ipError);
        if (!validIp)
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

        ManualIpBox.Text = normalizedIp;
        ClientConnectBtn.IsEnabled = false;
        SetStatus($"Connecting to GPU Server {normalizedIp}:{targetPort}{(isEth ? " over Ethernet" : "")}...", isError: false);
        try
        {
            bool ok;
            string message;
            PairClaimResponse? response;
            bool persistedAlready = false;

            if (_claimPairAsync != null)
            {
                (ok, message, response) = await _claimPairAsync(normalizedIp, targetPort, pin, CancellationToken.None);
            }
            else if (_controlClient != null)
            {
                var apiRes = await _controlClient.ClaimPairAsync(
                    normalizedIp,
                    pin,
                    Environment.MachineName,
                    targetPort,
                    persistToStore: true,
                    ct: CancellationToken.None,
                    allowEthernetDirectLinkLocal: isEth);
                ok = apiRes.Ok;
                message = apiRes.Ok ? $"Connected to GPU Server {apiRes.Data?.HostName ?? normalizedIp}." : apiRes.Error;
                response = apiRes.Data;
                persistedAlready = apiRes.Ok;
            }
            else if (_configStore != null)
            {
                using var client = new OfloControlClient(_configStore);
                var apiRes = await client.ClaimPairAsync(
                    normalizedIp,
                    pin,
                    Environment.MachineName,
                    targetPort,
                    persistToStore: true,
                    ct: CancellationToken.None,
                    allowEthernetDirectLinkLocal: isEth);
                ok = apiRes.Ok;
                message = apiRes.Ok ? $"Connected to GPU Server {apiRes.Data?.HostName ?? normalizedIp}." : apiRes.Error;
                response = apiRes.Data;
                persistedAlready = apiRes.Ok;
            }
            else
            {
                (ok, message, response) = await DefaultClaimPairAsync(normalizedIp, targetPort, pin, CancellationToken.None, isEth);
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

    private async void UnpairClient_Click(object sender, RoutedEventArgs e)
    {
        if (_configStore == null) return;
        var cur = _configStore.Load();
        var oldHost = cur.LanHost;
        var sec = _configStore.LoadSecrets();
        string oldToken = (sec.PairedHostToken ?? "").Trim();
        bool isEth = cur.NetworkLinkMode == ClusterNetworkLinkMode.Ethernet;

        if (oldHost != null && !string.IsNullOrWhiteSpace(oldHost.Ip) && !string.IsNullOrWhiteSpace(oldToken))
        {
            OfloControlClient? owned = null;
            try
            {
                var client = _controlClient ?? (owned = new OfloControlClient(_configStore));
                string machine = !string.IsNullOrWhiteSpace(cur.MachineName) ? cur.MachineName.Trim() : Environment.MachineName;
                await client.NotifyUnpairAsync(
                    oldHost.Ip,
                    oldHost.MonitorPort,
                    oldToken,
                    machine,
                    null,
                    isEth,
                    CancellationToken.None);
            }
            catch { }
            finally
            {
                owned?.Dispose();
            }
        }

        var updated = _configStore.UnpairClient(projectCompatFiles: true);
        var poller = App.Instance?.StatsPoller;
        if (poller != null)
        {
            poller.ReloadOfloConfig();
            poller.RequestSync(forceRefresh: true);
        }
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
        CancellationToken ct,
        bool allowEthernetDirect = false)
    {
        bool valid = allowEthernetDirect
            ? LanAddressPolicy.TryValidateClusterLanIp(lanIp, allowEthernetDirectLinkLocal: true, out string safeIp, out string err)
            : LanAddressPolicy.TryValidateManualLanIp(lanIp, out safeIp, out err);
        if (!valid)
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
