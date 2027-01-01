using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Net.Http;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Threading;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;

namespace LocalAideMonitor.Views.Settings;

public partial class NetworkClusterSettingsPanel
{
    private void RefreshClusterPairCard(OfloConfig cfg, ClusterConfigDto cluster)
    {
        var machineMode = NetworkClusterViewState.ResolveMachineMode(cfg);
        bool isServer = machineMode == BasicMachineMode.MainServer;
        string linkKey = NetworkClusterViewState.ResolveBasicLinkModeKey(cfg);
        bool isEth = linkKey == "ethernet";
        bool isWifi = linkKey == "wifi";
        bool isEthSwitch = cluster.TransportMode == ClusterTransportMode.EthernetSwitch;

        if (ClusterPairHeaderText != null)
            ClusterPairHeaderText.Text = "Connect & Pair";
        if (ClusterPairSubtitleText != null)
            ClusterPairSubtitleText.Text = isEth
                ? (isEthSwitch
                    ? "Pair over physical wired Ethernet switch NICs (RFC1918 only; link-local 169.254.x.x disabled)."
                    : "Pair directly over physical wired Ethernet cable (169.254.x.x) or wired switch while Wi-Fi keeps serving internet.")
                : (isWifi
                    ? "Pair over private RFC1918 Wi-Fi LAN with 25s jitter-tolerant leases and lossless zstd compression."
                    : "Pair Main Server and Client or Host PCs over Ethernet or Wi-Fi — both work together automatically.");
        if (ClusterPairModeBadgeText != null)
            ClusterPairModeBadgeText.Text = isEth
                ? (isEthSwitch ? "Ethernet Switch" : "Ethernet · 12s Lease")
                : (isWifi ? "Wi-Fi · 25s Lease" : (linkKey == "mixed" ? "Mixed LAN" : "Auto · Eth + Wi-Fi"));

        if (ClusterLocalIpsLabel != null)
            ClusterLocalIpsLabel.Text = isEth
                ? "Main Server Ethernet IPs"
                : (isWifi ? "Main Server Wi-Fi LAN IPs" : "Active Interfaces (Ethernet & Wi-Fi)");

        var allDiscoveryIfaces = LanAddressPolicy.GetDiscoveryInterfaces(
            ethernetOnly: false,
            includeWiredLinkLocal: true,
            wifiOnly: false);
        var discoveryIfaces = FilterInterfacesForLinkMode(allDiscoveryIfaces, linkKey, cluster.TransportMode);

        if (ClusterLocalIpsBox != null)
        {
            if (discoveryIfaces.Count > 0)
            {
                ClusterLocalIpsBox.Text = string.Join("   ·   ", discoveryIfaces.Select(i =>
                {
                    string spd = i.SpeedMbps >= 1000 ? $"{i.SpeedMbps / 1000.0:0.#} Gbps" : (i.SpeedMbps > 0 ? $"{i.SpeedMbps} Mbps" : (i.LinkClass == ClusterLinkClass.WiredEthernet ? "Wired" : "Wi-Fi"));
                    string tag = i.LinkClass == ClusterLinkClass.WiredEthernet
                        ? (i.IsLinkLocal ? $"{i.NicName} · {spd} · Direct Cable" : $"{i.NicName} · {spd}")
                        : $"{i.NicName} · {spd} · Wi-Fi";
                    return $"{i.Address}:11435 ({tag})";
                }));
            }
            else
            {
                ClusterLocalIpsBox.Text = isEth
                    ? (isEthSwitch
                        ? "No active RFC1918 wired Ethernet NIC detected — connect to a wired switch/router or pick Direct Ethernet Cable"
                        : "No active wired Ethernet NIC detected — plug in an Ethernet cable (direct PC-to-PC or switch)")
                    : (isWifi
                        ? "No active Wi-Fi NIC detected — connect this PC to your private Wi-Fi LAN router"
                        : "No active LAN / Ethernet interface found (127.0.0.1 loopback only)");
            }
        }

        if (isServer)
        {
            RefreshClusterActivePin();
            RefreshClusterPairedClientsList();
        }

        ApplyPairedServerBanner(cfg, App.Instance?.StatsPoller?.LatestConnectionHealth);

        if (ClusterHostEthernetBanner != null && ClusterHostEthernetText != null)
        {
            ClusterHostEthernetBanner.Visibility = (!isServer && (isEth || isWifi)) ? Visibility.Visible : Visibility.Collapsed;
            if (!isServer && isEth)
            {
                if (discoveryIfaces.Count > 0)
                {
                    string summary = string.Join(" · ", discoveryIfaces.Select(i =>
                    {
                        string spd = i.SpeedMbps >= 1000 ? $"{i.SpeedMbps / 1000.0:0.#} Gbps" : (i.SpeedMbps > 0 ? $"{i.SpeedMbps} Mbps" : "Wired");
                        return $"{i.NicName} ({spd}) {i.Address}{(i.IsLinkLocal ? " Direct Cable" : "")}";
                    }));
                    ClusterHostEthernetText.Text = $"ETHERNET READY · {summary}";
                    ClusterHostEthernetText.SetResourceReference(TextBlock.ForegroundProperty, "SignalLocal");
                    ClusterHostEthernetBanner.SetResourceReference(Border.BorderBrushProperty, "SignalLocal");
                }
                else
                {
                    ClusterHostEthernetText.Text = "NO ACTIVE ETHERNET NIC DETECTED — Plug in an Ethernet cable (direct PC-to-PC or wired switch) to scan and pair over Ethernet.";
                    ClusterHostEthernetText.SetResourceReference(TextBlock.ForegroundProperty, "SignalWarning");
                    ClusterHostEthernetBanner.SetResourceReference(Border.BorderBrushProperty, "SignalWarning");
                }
            }
            else if (!isServer && isWifi)
            {
                if (discoveryIfaces.Count > 0)
                {
                    string summary = string.Join(" · ", discoveryIfaces.Select(i =>
                    {
                        string spd = i.SpeedMbps >= 1000 ? $"{i.SpeedMbps / 1000.0:0.#} Gbps" : (i.SpeedMbps > 0 ? $"{i.SpeedMbps} Mbps" : "Wi-Fi");
                        return $"{i.NicName} ({spd}) {i.Address}";
                    }));
                    ClusterHostEthernetText.Text = $"WI-FI READY (25s LEASE · ZSTD ASYNC) · {summary}";
                    ClusterHostEthernetText.SetResourceReference(TextBlock.ForegroundProperty, "SignalLocal");
                    ClusterHostEthernetBanner.SetResourceReference(Border.BorderBrushProperty, "SignalLocal");
                }
                else
                {
                    ClusterHostEthernetText.Text = "NO ACTIVE WI-FI NIC DETECTED — Connect to your private Wi-Fi LAN router to scan and pair over Wi-Fi.";
                    ClusterHostEthernetText.SetResourceReference(TextBlock.ForegroundProperty, "SignalWarning");
                    ClusterHostEthernetBanner.SetResourceReference(Border.BorderBrushProperty, "SignalWarning");
                }
            }
        }

        if (ClusterScanBtn != null)
            ClusterScanBtn.Content = isEth
                ? "Scan Ethernet for Main Server"
                : (isWifi ? "Scan Wi-Fi for Main Server" : "Scan LAN for Main Server");
        if (ClusterScanHeaderText != null)
            ClusterScanHeaderText.Text = isEth
                ? "Discover Main Server over Ethernet (direct cable 169.254.x.x or switch · UDP 11437)"
                : (isWifi
                    ? "Discover Main Server over private Wi-Fi LAN (UDP 11437)"
                    : "Discover Main Server on Private LAN (UDP 11437)");
        if (ClusterManualIpLabel != null)
            ClusterManualIpLabel.Text = isEth
                ? "Main Server Ethernet IP (169.254.x.x or wired IP)"
                : (isWifi
                    ? "Main Server Wi-Fi LAN IP (e.g. 192.168.1.29)"
                    : "Main Server LAN IP (e.g. 192.168.1.50)");
    }

    private void RefreshClusterActivePin()
    {
        if (_pairingManager == null || ClusterPinValueBox == null) return;
        var info = _pairingManager.GetActivePinInfo();
        if (info.Active && info.ExpiresAtUtc != null && !string.IsNullOrWhiteSpace(info.Pin))
        {
            string digits = info.Pin.Trim();
            ClusterPinValueBox.Text = digits.Length == 6
                ? $"{digits.Substring(0, 3)} {digits.Substring(3, 3)}"
                : digits;
            _activePinExpiresUtc = info.ExpiresAtUtc;
            _pinTimer.Start();
            UpdateClusterPinCountdown();
        }
        else
        {
            _activePinExpiresUtc = null;
            _pinTimer.Stop();
            ClusterPinValueBox.Text = "--- ---";
            if (ClusterPinCountdownText != null)
            {
                bool hasPaired = (_pairingManager.GetPairedClients().Count) > 0;
                ClusterPinCountdownText.Text = hasPaired
                    ? "Previous PIN claimed (single-use). Click Generate 6-Digit PIN to pair another PC."
                    : "Click Generate 6-Digit PIN to open a 5-minute single-use pairing window.";
            }
        }
    }

    private void UpdateClusterPinCountdown()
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
            if (ClusterPinValueBox != null) ClusterPinValueBox.Text = "Expired";
            if (ClusterPinCountdownText != null)
                ClusterPinCountdownText.Text = "PIN expired. Click Generate 6-Digit PIN to issue a new code.";
            return;
        }
        if (ClusterPinCountdownText != null)
            ClusterPinCountdownText.Text = $"Expires in {(int)rem.TotalMinutes:00}:{rem.Seconds:00} · Single-use · Max 5 attempts";
    }

    private void RefreshClusterPairedClientsList()
    {
        if (ClusterPairedClientsPanel == null) return;
        ClusterPairedClientsPanel.Children.Clear();
        var clients = _pairingManager?.GetPairedClients() ?? Array.Empty<PairedClientRecord>();
        if (clients.Count == 0)
        {
            var empty = new TextBlock
            {
                Text = "No paired PCs recorded yet.",
                FontSize = 11
            };
            empty.SetResourceReference(StyleProperty, "TypeCallout");
            ClusterPairedClientsPanel.Children.Add(empty);
            return;
        }

        foreach (var c in clients)
        {
            var clientCopy = c;
            var row = new DockPanel { Margin = new Thickness(0, 2, 0, 2) };

            var unpairBtn = new Button
            {
                Content = "Unpair",
                Padding = new Thickness(9, 2, 9, 2),
                MinHeight = 22,
                FontSize = 10.5,
                Margin = new Thickness(8, 0, 0, 0),
                VerticalAlignment = VerticalAlignment.Center
            };
            unpairBtn.SetResourceReference(StyleProperty, "AppleSecondaryButton");
            unpairBtn.Click += (_, _) => UnpairSingleClusterClient(clientCopy);
            DockPanel.SetDock(unpairBtn, Dock.Right);
            row.Children.Add(unpairBtn);

            var stamp = new TextBlock
            {
                Text = c.PairedAtUtc.ToLocalTime().ToString("MMM d HH:mm"),
                FontSize = 10,
                VerticalAlignment = VerticalAlignment.Center
            };
            stamp.SetResourceReference(StyleProperty, "TypeCaption");
            DockPanel.SetDock(stamp, Dock.Right);
            row.Children.Add(stamp);

            var label = new TextBlock
            {
                Text = $"{c.ClientName}  ·  {c.RemoteIp}",
                FontSize = 11,
                VerticalAlignment = VerticalAlignment.Center
            };
            label.SetResourceReference(StyleProperty, "TypeBody");
            row.Children.Add(label);
            ClusterPairedClientsPanel.Children.Add(row);
        }
    }

    private void UnpairSingleClusterClient(PairedClientRecord client)
    {
        if (_pairingManager != null)
        {
            _pairingManager.RemovePairedClient(client.RemoteIp, client.ClientName, client.Id, markIpRevoked: true);
        }
        System.Net.IPAddress.TryParse(client.RemoteIp, out var ipAddr);
        App.Instance?.StatsPoller?.HostServer?.RemoveHostContribution(ipAddr, null, client.ClientName);
        App.Instance?.StatsPoller?.RequestSync(forceRefresh: true);
        RefreshClusterPairedClientsList();
        SetFeedback($"Unpaired {client.ClientName} ({client.RemoteIp}). It will disconnect automatically within seconds.", isError: false);
    }

    private async void ClusterGeneratePin_Click(object sender, RoutedEventArgs e)
    {
        if (ClusterGeneratePinBtn == null) return;
        ClusterGeneratePinBtn.IsEnabled = false;
        SetFeedback("Generating 6-digit single-use pairing PIN for this Main Server PC...", isError: false);
        try
        {
            PairStartResponse resp;
            if (_pairingManager != null)
            {
                resp = _pairingManager.StartPairing();
            }
            else
            {
                using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(5) };
                using var httpResp = await http.PostAsync("http://127.0.0.1:11435/pair/start", new StringContent(""), CancellationToken.None);
                string body = await httpResp.Content.ReadAsStringAsync();
                if (!httpResp.IsSuccessStatusCode)
                    throw new InvalidOperationException($"HTTP {(int)httpResp.StatusCode}: {body}");
                resp = JsonSerializer.Deserialize<PairStartResponse>(body, PairJsonOpts)
                    ?? throw new InvalidOperationException("Main Server returned an empty pairing response.");
            }

            string pinDigits = (resp.Pin ?? "").Trim();
            string formattedPin = pinDigits.Length == 6
                ? $"{pinDigits.Substring(0, 3)} {pinDigits.Substring(3, 3)}"
                : pinDigits;
            if (ClusterPinValueBox != null) ClusterPinValueBox.Text = formattedPin;
            _activePinExpiresUtc = resp.ExpiresAtUtc;
            _pinTimer.Start();
            UpdateClusterPinCountdown();

            var cfg = _configStore?.Load() ?? OfloConfig.Default;
            var (_, isEth, _) = LanDiscoveryService.ResolveLinkPolicy(cfg);
            RefreshClusterPairCard(cfg, cfg.Cluster ?? ClusterConfigDto.Default);
            SetFeedback(
                isEth
                    ? $"Pairing PIN {formattedPin} open over physical Ethernet (5 min TTL). Enter Ethernet IP + PIN on your Host PC."
                    : $"Pairing PIN {formattedPin} open on private LAN (5 min TTL). Enter IP + PIN on your Host PC.",
                isError: false);
        }
        catch (Exception ex)
        {
            SetFeedback($"Failed to generate pairing PIN: {ex.Message}", isError: true);
        }
        finally
        {
            ClusterGeneratePinBtn.IsEnabled = true;
        }
    }

    private async void ClusterRevokeClients_Click(object sender, RoutedEventArgs e)
    {
        if (ClusterRevokeClientsBtn == null) return;
        ClusterRevokeClientsBtn.IsEnabled = false;
        try
        {
            string message;
            if (_pairingManager != null)
            {
                int count = _pairingManager.RevokeAllClients();
                App.Instance?.StatsPoller?.HostServer?.ClearAllHostContributions();
                App.Instance?.StatsPoller?.RequestSync(forceRefresh: true);
                message = $"Revoked {count} paired Cluster PC(s) and rotated 256-bit Bearer token.";
            }
            else
            {
                try
                {
                    using var http = new HttpClient { Timeout = TimeSpan.FromSeconds(4) };
                    await http.PostAsync("http://127.0.0.1:11435/oflo/pair/revoke", new StringContent(""), CancellationToken.None);
                }
                catch { }
                _configStore?.RotateHostAuthToken();
                message = "Revoked paired Cluster PCs and rotated 256-bit Bearer token.";
            }

            _activePinExpiresUtc = null;
            _pinTimer.Stop();
            if (ClusterPinValueBox != null) ClusterPinValueBox.Text = "--- ---";
            if (ClusterPinCountdownText != null)
                ClusterPinCountdownText.Text = "All paired Cluster PCs revoked. Generate a new PIN to re-pair.";
            RefreshClusterPairedClientsList();
            SetFeedback(message, isError: false);
        }
        catch (Exception ex)
        {
            SetFeedback($"Revoke failed: {ex.Message}", isError: true);
        }
        finally
        {
            ClusterRevokeClientsBtn.IsEnabled = true;
        }
    }

    private async void ClusterScan_Click(object sender, RoutedEventArgs e)
    {
        if (ClusterScanBtn == null) return;
        var cfg = _configStore?.Load() ?? OfloConfig.Default;
        var (allowLl, isEth, isWifi) = LanDiscoveryService.ResolveLinkPolicy(cfg);

        var hintIps = new List<string>();
        if (cfg.LanHost != null && !string.IsNullOrWhiteSpace(cfg.LanHost.Ip)) hintIps.Add(cfg.LanHost.Ip);
        if (cfg.LastKnownLanHost != null && !string.IsNullOrWhiteSpace(cfg.LastKnownLanHost.Ip)) hintIps.Add(cfg.LastKnownLanHost.Ip);
        if (cfg.Cluster?.ManualPeerIps is { Count: > 0 })
        {
            foreach (var mip in cfg.Cluster.ManualPeerIps)
            {
                if (!string.IsNullOrWhiteSpace(mip)) hintIps.Add(mip);
            }
        }
        if (ClusterCoordIpBox != null && !string.IsNullOrWhiteSpace(ClusterCoordIpBox.Text)) hintIps.Add(ClusterCoordIpBox.Text);

        ClusterScanBtn.IsEnabled = false;
        SetPairFeedback(
            isWifi
                ? "Scanning Wi-Fi LAN (UDP :11437 + ARP/HTTP :11435) for Main Server PCs..."
                : (isEth
                    ? "Scanning physical wired Ethernet (ARP neighbors, direct cable & switch) for Main Server PC..."
                    : "Scanning private LAN (UDP :11437 + ARP/HTTP :11435) for Main Server PCs..."),
            isError: false);
        try
        {
            IReadOnlyList<DiscoveredLanHost> hosts;
            if (_discoveryService != null)
            {
                hosts = await _discoveryService.ScanAsync(
                    TimeSpan.FromMilliseconds(2200),
                    CancellationToken.None,
                    allowWiredLinkLocal: allowLl,
                    ethernetOnly: isEth,
                    hintIps: hintIps,
                    wifiOnly: isWifi);
            }
            else
            {
                using var ephemeral = new LanDiscoveryService();
                hosts = await ephemeral.ScanAsync(
                    TimeSpan.FromMilliseconds(2200),
                    CancellationToken.None,
                    allowWiredLinkLocal: allowLl,
                    ethernetOnly: isEth,
                    hintIps: hintIps,
                    wifiOnly: isWifi);
            }

            RenderClusterDiscoveredServers(hosts);
            SetPairFeedback(
                hosts.Count > 0
                    ? $"Found {hosts.Count} Main Server PC(s) over {(isEth ? "Ethernet" : "LAN")}. Click one to fill its IP, enter the 6-digit PIN, and click Connect."
                    : (isEth
                        ? "No Main Server PC responded over Ethernet. Verify Oflo is running on the Main Server in Main Server mode and enter its Ethernet IP below."
                        : "No Main Server PC responded on LAN. Enter your Main Server LAN IP manually below."),
                isError: hosts.Count == 0);
        }
        catch (Exception ex)
        {
            SetPairFeedback($"{(isEth ? "Ethernet" : "LAN")} scan error: {ex.Message}", isError: true);
        }
        finally
        {
            ClusterScanBtn.IsEnabled = true;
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
                if (ClusterCoordIpBox != null) ClusterCoordIpBox.Text = h.LanIp;
                if (ClusterCoordPinBox != null)
                {
                    ClusterCoordPinBox.Focus();
                    ClusterCoordPinBox.SelectAll();
                }
                SetFeedback($"Selected Main Server {h.HostName} ({h.LanIp}). Enter its 6-digit PIN and click Connect.", isError: false);
            };

            var card = new Border
            {
                BorderThickness = new Thickness(1),
                CornerRadius = new CornerRadius(10),
                Padding = new Thickness(10, 7, 10, 7),
                Margin = new Thickness(0, 0, 0, 5),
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
                Content = "Select",
                Padding = new Thickness(10, 3, 10, 3),
                MinHeight = 24,
                FontSize = 11,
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

    private async void UnpairClusterHost_Click(object sender, RoutedEventArgs e)
    {
        if (_configStore == null) return;
        var cur = _configStore.Load();
        var oldHost = cur.LanHost;
        var sec = _configStore.LoadSecrets();
        string oldToken = (sec.PairedHostToken ?? "").Trim();
        var (allowDirect, _, _) = LanDiscoveryService.ResolveLinkPolicy(cur);

        // Notify the Main Server PC BEFORE clearing local credentials so it removes this PC
        // from its paired list and pooled GPU metrics immediately.
        if (oldHost != null && !string.IsNullOrWhiteSpace(oldHost.Ip) && !string.IsNullOrWhiteSpace(oldToken))
        {
            OfloControlClient? owned = null;
            try
            {
                var client = _controlClient ?? (owned = new OfloControlClient(_configStore));
                string machine = !string.IsNullOrWhiteSpace(cur.MachineName) ? cur.MachineName.Trim() : Environment.MachineName;
                string nodeId = $"host-{machine.ToLowerInvariant()}";
                var unpairRes = await client.NotifyUnpairAsync(
                    oldHost.Ip,
                    oldHost.MonitorPort,
                    oldToken,
                    machine,
                    nodeId,
                    allowDirect,
                    CancellationToken.None);
                if (!unpairRes.Ok && unpairRes.StatusCode == 404)
                {
                    // Fallback for older Server PCs without /oflo/pair/unpair
                    await client.ReportHostContributionAsync(
                        new HostContributionReportDto
                        {
                            NodeId = nodeId,
                            MachineName = machine,
                            ContributeHostHardware = false
                        },
                        oldHost.Ip,
                        oldHost.MonitorPort,
                        oldToken,
                        CancellationToken.None);
                }
            }
            catch { }
            finally
            {
                owned?.Dispose();
            }
        }

        var updated = _configStore.UnpairClient(projectCompatFiles: true);
        if (oldHost != null && !string.IsNullOrWhiteSpace(oldHost.Ip))
        {
            var cleaned = RemoveManualPeerIp(updated, oldHost.Ip);
            if (!ReferenceEquals(cleaned, updated))
                (updated, _) = _configStore.SaveConfig(cleaned, projectCompatFiles: true);
        }
        ClearStaleTransientUiState(updated);
        if (_daemonService != null)
            _ = Task.Run(() => _daemonService.PushLocalConfigAsync(updated));
        var poller = App.Instance?.StatsPoller;
        poller?.RequestSync(forceRefresh: false);
        RefreshView();
        SetPairFeedback("Unpaired from Main Server PC. Scan or enter a Server IP + 6-digit PIN to reconnect.", isError: false);
        ConfigUpdated?.Invoke(updated);
    }

    private async void ClusterJoinNow_Click(object sender, RoutedEventArgs e)
    {
        if (_configStore == null || ClusterJoinNowBtn == null || ClusterCoordIpBox == null || ClusterCoordPinBox == null) return;
        var cur = _configStore.Load();
        var (allowDirect, isEth, _) = LanDiscoveryService.ResolveLinkPolicy(cur);

        LanAddressPolicy.ExtractIpAndOptionalPort(ClusterCoordIpBox.Text, out _, out int? parsedPort);
        int[] candidatePorts = ResolveRemotePairingPorts(parsedPort);
        if (!LanAddressPolicy.TryValidateClusterLanIp(ClusterCoordIpBox.Text, allowDirect, out string normIp, out string err))
        {
            SetPairFeedback(err, isError: true);
            return;
        }

        string pin = new string((ClusterCoordPinBox.Text ?? "").Where(char.IsDigit).ToArray());
        if (pin.Length != 6)
        {
            SetPairFeedback("Enter the exact 6-digit pairing PIN displayed on your Main Server PC.", isError: true);
            return;
        }

        ClusterCoordIpBox.Text = normIp;
        ClusterJoinNowBtn.IsEnabled = false;
        int targetPort = candidatePorts[0];
        SetPairFeedback($"Connecting to Main Server PC {normIp}:{targetPort}{(isEth ? " over Ethernet" : "")}...", isError: false);
        try
        {
            OfloControlClient? owned = null;
            try
            {
                var client = _controlClient ?? (owned = new OfloControlClient(_configStore));
                OfloApiResult<PairClaimResponse>? apiRes = null;
                foreach (int port in candidatePorts)
                {
                    targetPort = port;
                    SetPairFeedback($"Connecting to Main Server PC {normIp}:{targetPort}{(isEth ? " over Ethernet" : "")}...", isError: false);
                    apiRes = await client.ClaimPairAsync(
                        normIp,
                        pin,
                        Environment.MachineName,
                        targetPort,
                        persistToStore: true,
                        ct: CancellationToken.None,
                        allowEthernetDirectLinkLocal: allowDirect,
                        preserveClusterRole: cur.Role == OfloRole.Cluster);
                    if (apiRes.Ok)
                        break;
                }
                if (apiRes == null || !apiRes.Ok)
                {
                    SetPairFeedback($"Connect failed ({normIp}:{targetPort}): {apiRes?.Error}", isError: true);
                    return;
                }

                ClusterCoordPinBox.Text = "";
                var updated = _configStore.Load();
                if (updated.Role == OfloRole.Host || updated.Role == OfloRole.Cluster)
                    _ = FirewallHelper.EnsureClusterFirewallOnceAsync();
                if (_daemonService != null)
                {
                    try { await _daemonService.EnsureDaemonForRoleAsync(updated); } catch { }
                    try { await _daemonService.PushLocalConfigAsync(updated); } catch { }
                }
                var poller = App.Instance?.StatsPoller;
                if (poller != null)
                {
                    try { await poller.NotifyHostContributionChangedAsync(updated); } catch { }
                    try { await poller.RequestSyncAsync(forceRefresh: false); } catch { }
                }

                RefreshView();
                ConfigUpdated?.Invoke(updated);
                SetPairFeedback(
                    $"Connected to Main Server PC {apiRes.Data?.HostName ?? normIp} ({normIp}:{targetPort}) — unified models, metrics, and cluster pool synced automatically.",
                    isError: false);
            }
            finally
            {
                owned?.Dispose();
            }
        }
        catch (Exception ex)
        {
            SetPairFeedback($"Cluster connect failed: {ex.Message}", isError: true);
        }
        finally
        {
            ClusterJoinNowBtn.IsEnabled = true;
        }
    }

    /// <summary>
    /// Pairing ports for Join: explicit <c>IP:port</c> wins; otherwise try rust <c>:11438</c>
    /// then WPF <c>:11435</c> so post-unification coordinators still accept PIN claims.
    /// </summary>
    public static int[] ResolveRemotePairingPorts(int? parsedPort)
    {
        if (parsedPort is >= 1 and <= 65535)
            return new[] { parsedPort.Value };
        int daemon = ClusterConfigDto.DefaultCoordinatorPort;
        int wpf = LanStatsServer.DefaultPort;
        return daemon == wpf ? new[] { daemon } : new[] { daemon, wpf };
    }

    private void SetPairFeedback(string message, bool isError)
    {
        if (ClusterPairFeedbackBanner != null && ClusterPairFeedbackText != null)
        {
            if (string.IsNullOrWhiteSpace(message))
            {
                ClusterPairFeedbackBanner.Visibility = Visibility.Collapsed;
            }
            else
            {
                ClusterPairFeedbackBanner.Visibility = Visibility.Visible;
                ClusterPairFeedbackText.Text = message;
                ClusterPairFeedbackText.SetResourceReference(TextBlock.ForegroundProperty, isError ? "SignalDanger" : "SignalLocal");
                ClusterPairFeedbackBanner.SetResourceReference(Border.BorderBrushProperty, isError ? "SignalDanger" : "SignalLocal");
            }
        }
        SetFeedback(message, isError);
    }

}
