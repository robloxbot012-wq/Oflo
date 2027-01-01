using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Net.Http;
using System.Net.Http.Headers;
using System.Net.NetworkInformation;
using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using System.Threading;
using System.Threading.Tasks;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Services;

public sealed partial class StatsPoller
{
    internal List<string> ResolveServerCandidateIps(OfloConfig cfg)
    {
        var list = new List<string>();
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var (allowLinkLocal, ethernetOnly, wifiOnly) = LanDiscoveryService.ResolveLinkPolicy(cfg);

        void TryAdd(string? raw)
        {
            if (string.IsNullOrWhiteSpace(raw)) return;
            if (Domain.LanAddressPolicy.TryValidateClusterLanIp(raw.Trim(), allowEthernetDirectLinkLocal: allowLinkLocal, out var norm, out _)
                && !Domain.LanAddressPolicy.IsLocalSelfIp(norm)
                && seen.Add(norm))
            {
                list.Add(norm);
            }
        }

        // Active failover fast path: prefer last working IP during failover, probing primary LanHost.Ip every 20s for failback.
        string configuredPrimary = (cfg.LanHost?.Ip ?? "").Trim();
        string lastWorking = (_lastRemoteHostIp ?? "").Trim();
        bool inFailover = !string.IsNullOrEmpty(lastWorking)
            && !string.IsNullOrEmpty(configuredPrimary)
            && !string.Equals(lastWorking, configuredPrimary, StringComparison.OrdinalIgnoreCase);
        bool dueForPrimaryProbe = (DateTime.UtcNow - _lastPrimaryFailbackProbeUtc).TotalSeconds >= 20.0;
        if (inFailover && !dueForPrimaryProbe)
        {
            TryAdd(lastWorking);
            TryAdd(configuredPrimary);
        }
        else
        {
            if (inFailover)
                _lastPrimaryFailbackProbeUtc = DateTime.UtcNow;
            TryAdd(configuredPrimary);
            TryAdd(lastWorking);
        }
        TryAdd(_activeServerHost);

        // Alternate Server PC endpoints reported by Rust cluster daemon: enforce strict
        // TransportMode filtering (EthernetOnly blocks Wi-Fi; WifiOnly blocks Ethernet/169.254)
        // and never inject local worker self-IPs from LatestLocalClusterStatus.BoundCoordinatorEndpoints.
        var extraCandidates = new List<(string Ip, int Rank)>();
        void CollectExtra(string? raw, string? linkHint = null)
        {
            if (string.IsNullOrWhiteSpace(raw)) return;
            if (!Domain.LanAddressPolicy.TryValidateClusterLanIp(raw.Trim(), allowEthernetDirectLinkLocal: allowLinkLocal, out var norm, out _))
                return;
            if (Domain.LanAddressPolicy.IsLocalSelfIp(norm))
                return;
            string lh = (linkHint ?? "").Trim().ToLowerInvariant();
            bool hintWired = lh.Contains("ethernet") || lh.Contains("wired");
            bool hintWifi = lh.Contains("wifi");
            if (wifiOnly && hintWired && !hintWifi) return;
            if (ethernetOnly && hintWifi && !hintWired) return;

            int rank = 1;
            if (System.Net.IPAddress.TryParse(norm, out var parsedIp))
            {
                if (Domain.LanAddressPolicy.IsApipaLinkLocal(parsedIp) || Domain.LanAddressPolicy.IsIcsDirectEthernet(parsedIp))
                {
                    if (wifiOnly) return;
                    rank = 3;
                }
            }
            if (hintWired)
                rank = Math.Max(rank, 2);
            else if (hintWifi)
                rank = wifiOnly ? 3 : Math.Min(rank, 1);
            extraCandidates.Add((norm, rank));
        }

        if (LatestClusterStatus?.BoundCoordinatorEndpoints is { Count: > 0 })
        {
            foreach (var ep in LatestClusterStatus.BoundCoordinatorEndpoints)
            {
                if (ep == null) continue;
                CollectExtra(ep.LocalIp, ep.WireLinkClass ?? ep.LinkClass);
            }
        }

        foreach (var st in new[] { LatestClusterStatus, LatestLocalClusterStatus })
        {
            if (st?.Peers is { Count: > 0 })
            {
                foreach (var p in st.Peers)
                {
                    if (p == null) continue;
                    bool isServerPeer = p.IsCoordinator
                        || string.Equals(p.Role, "server", StringComparison.OrdinalIgnoreCase)
                        || string.Equals(p.NodeMode, "server", StringComparison.OrdinalIgnoreCase);
                    if (!isServerPeer) continue;
                    CollectExtra(p.LanIp, p.LinkClass.ToString());
                    CollectExtra(p.CoordinatorRouteIp, p.LinkClass.ToString());
                    CollectExtra(p.ObservedPeerIp, p.LinkClass.ToString());
                }
            }
            if (st?.Leases is { Count: > 0 })
            {
                foreach (var l in st.Leases)
                {
                    var cap = l?.Capability;
                    if (cap == null || !string.Equals(cap.Role, "server", StringComparison.OrdinalIgnoreCase)) continue;
                    CollectExtra(cap.PreferredIp, cap.LinkClass.ToString());
                }
            }
        }
        if (cfg.Cluster?.ManualPeerIps is { Count: > 0 })
        {
            foreach (var mip in cfg.Cluster.ManualPeerIps)
                CollectExtra(mip);
        }
        lock (_discoveredServerIpsLock)
        {
            foreach (var dip in _discoveredServerLanIps)
                CollectExtra(dip);
        }
        foreach (var c in extraCandidates.OrderByDescending(x => x.Rank))
            TryAdd(c.Ip);

        foreach (var h in _remoteHosts)
            TryAdd(h);

        return list;
    }

    private void IngestDiscoveredServerLanIps(IEnumerable<string>? ips, OfloConfig cfg)
    {
        if (ips == null) return;
        bool addedAny = false;
        string signature = "";
        bool allowLl = LanDiscoveryService.ResolveLinkPolicy(cfg).AllowWiredLinkLocal;
        lock (_discoveredServerIpsLock)
        {
            foreach (var raw in ips)
            {
                if (string.IsNullOrWhiteSpace(raw)) continue;
                if (Domain.LanAddressPolicy.TryValidateClusterLanIp(raw.Trim(), allowEthernetDirectLinkLocal: allowLl, out var norm, out _)
                    && _discoveredServerLanIps.Add(norm))
                {
                    addedAny = true;
                }
            }
            if (addedAny)
            {
                signature = string.Join(",", _discoveredServerLanIps.OrderBy(x => x, StringComparer.OrdinalIgnoreCase));
            }
        }
        if (addedAny
            && OfloConfigStore.IsClusterConsumerHost(cfg)
            && !string.Equals(signature, _lastPushedServerIpsSignature, StringComparison.OrdinalIgnoreCase))
        {
            _lastPushedServerIpsSignature = signature;
            var daemon = ResolveClusterDaemon();
            if (daemon != null)
            {
                var allIps = ResolveServerCandidateIps(cfg);
                _ = Task.Run(async () =>
                {
                    try { await daemon.PushLocalConfigAsync(cfg, _cts.Token, extraCoordinatorIps: allIps).ConfigureAwait(false); }
                    catch { }
                });
            }
        }
    }

    private async Task RefreshLiveClusterStatusForPollAsync(StatsSnapshot snap, OfloConfig cfg)
    {
        bool clusterRelevant = cfg.Role == OfloRole.Cluster || cfg.Cluster?.Enabled == true;
        if (!clusterRelevant) return;

        bool isClusterHost = OfloConfigStore.IsClusterConsumerHost(cfg);
        if (isClusterHost && RemoteStatsFetcherOverride != null)
            return;
        var now = DateTime.UtcNow;
        bool shouldFetch = LatestClusterStatus == null
            || (isClusterHost && LatestLocalClusterStatus == null)
            || (now - _lastClusterStatusFetchUtc).TotalSeconds >= 2.0;
        if (shouldFetch)
        {
            _lastClusterStatusFetchUtc = now;
            try
            {
                var daemon = ResolveClusterDaemon();
                if (isClusterHost
                    && cfg.LanHost != null
                    && !string.IsNullOrWhiteSpace(cfg.LanHost.Ip))
                {
                    var candidates = ResolveServerCandidateIps(cfg);
                    if (candidates.Count == 0)
                        candidates.Add(cfg.LanHost.Ip.Trim());

                    if (daemon != null)
                    {
                        try
                        {
                            using var localCts = CancellationTokenSource.CreateLinkedTokenSource(_cts.Token);
                            localCts.CancelAfter(TimeSpan.FromMilliseconds(2500));
                            var (localStatus, _) = await daemon.GetLocalStatusAsync(localCts.Token).ConfigureAwait(false);
                            if (localStatus != null)
                                LatestLocalClusterStatus = localStatus;
                        }
                        catch (Exception ex)
                        {
                            if (!_cts.IsCancellationRequested) _log.Log("RefreshLiveClusterStatus.LocalDaemon", ex);
                        }
                    }

                    OfloApiResult<ClusterStatusSnapshot>? res = null;
                    string? lastErr = null;
                    string bearer = ResolveFreshRemoteToken() ?? "";
                    int clusterMonitorPort = cfg.LanHost.MonitorPort is >= 1 and <= 65535
                        ? cfg.LanHost.MonitorPort
                        : LanStatsServer.DefaultPort;
                    var (planned, allOpen) = SelectPeersWithCircuitBreaker(candidates, _ => clusterMonitorPort);
                    foreach (var (ip, port) in planned)
                    {
                        bool isProbe = false;
                        if (!allOpen && !_peerBreaker.TryEnter(ip, port, out isProbe))
                            continue;
                        bool outcomeRecorded = false;
                        try
                        {
                            using var statusCts = CancellationTokenSource.CreateLinkedTokenSource(_cts.Token);
                            statusCts.CancelAfter(TimeSpan.FromMilliseconds(3500));
                            var attempt = await _controlClient.GetClusterStatusAsync(
                                hostIp: ip,
                                monitorPort: port,
                                bearerToken: bearer,
                                ct: statusCts.Token).ConfigureAwait(false);
                            res = attempt;
                            lastErr = attempt.Error;
                            if (attempt.Ok && attempt.Data != null)
                            {
                                _peerBreaker.RecordSuccess(ip, port);
                                outcomeRecorded = true;
                                break;
                            }
                            _peerBreaker.RecordFailure(ip, port, attempt.StatusCode);
                            outcomeRecorded = true;
                        }
                        catch (OperationCanceledException) when (_cts.IsCancellationRequested)
                        {
                            break;
                        }
                        catch (Exception ex)
                        {
                            _peerBreaker.RecordFailure(ip, port, null);
                            outcomeRecorded = true;
                            lastErr = ex.Message;
                            _log.Log("RefreshLiveClusterStatus.Remote", ex, ip);
                        }
                        finally
                        {
                            if (isProbe && !outcomeRecorded)
                                _peerBreaker.ReleaseHalfOpenProbe(ip, port);
                        }
                    }

                    if (res != null && res.Ok && res.Data != null)
                    {
                        _clusterStatusMissStreak = 0;
                        LatestClusterStatus = res.Data;
                        var errs = new List<string>();
                        if (!string.IsNullOrWhiteSpace(res.Data.ClusterError))
                            errs.Add(res.Data.ClusterError!.Trim());
                        if (!string.IsNullOrWhiteSpace(res.Data.Training?.ClusterError))
                            errs.Add(res.Data.Training!.ClusterError!.Trim());
                        else if (!string.IsNullOrWhiteSpace(res.Data.Training?.LastError))
                            errs.Add(res.Data.Training!.LastError!.Trim());
                        if (res.Data.ClusterErrors is { Count: > 0 })
                            errs.AddRange(res.Data.ClusterErrors);
                        if (!string.IsNullOrWhiteSpace(LatestLocalClusterStatus?.LocalWorkerError))
                            errs.Add(LatestLocalClusterStatus!.LocalWorkerError!.Trim());
                        string? coordErr = ClusterConnectionErrors.FormatFromSnapshot(LatestLocalClusterStatus)
                            ?? ClusterConnectionErrors.FormatFromSnapshot(res.Data);
                        if (!string.IsNullOrWhiteSpace(coordErr)
                            && errs.TrueForAll(e => e.IndexOf(coordErr, StringComparison.OrdinalIgnoreCase) < 0))
                            errs.Add(coordErr);
                        LastClusterDaemonError = errs.Count > 0 ? string.Join(" | ", errs) : "";
                    }
                    else if (!string.IsNullOrWhiteSpace(lastErr))
                    {
                        if (++_clusterStatusMissStreak >= 3)
                            LatestClusterStatus = null;
                        LastClusterDaemonError = lastErr;
                    }
                }
                else if (daemon != null)
                {
                    using var statusCts = CancellationTokenSource.CreateLinkedTokenSource(_cts.Token);
                    statusCts.CancelAfter(TimeSpan.FromMilliseconds(2500));
                    var (status, err) = await daemon.GetLocalStatusAsync(statusCts.Token).ConfigureAwait(false);
                    if (status != null)
                    {
                        _clusterStatusMissStreak = 0;
                        LatestClusterStatus = status;
                        LatestLocalClusterStatus = status;
                    }
                    else if (++_clusterStatusMissStreak >= 3)
                    {
                        LatestClusterStatus = null;
                    }
                    LastClusterDaemonError = err;
                }
            }
            catch (Exception ex)
            {
                LastClusterDaemonError = ex.Message;
            }
        }

        GpuInfo? liveLocalGpu = isClusterHost && (cfg.Cluster ?? ClusterConfigDto.Default).ContributeHostHardware
            ? ProbeLocalGpuForContribution()
            : null;

        if (LatestClusterStatus != null || LatestLocalClusterStatus != null || liveLocalGpu != null)
        {
            EnrichContributingNodesFromStatus(
                snap,
                LatestClusterStatus,
                cfg,
                localStatus: isClusterHost ? LatestLocalClusterStatus : null,
                liveLocalGpu: liveLocalGpu);
        }
        else if (snap.ContributingNodes is { Count: > 1 })
        {
            snap.ContributingNodes = ClusterTelemetryFormatter.DeduplicateContributingNodes(snap.ContributingNodes);
        }

        if (LatestClusterStatus?.ConfiguredPendingNodes is { Count: > 0 } pending)
        {
            var marked = new List<ContributingGpuNodeDto>(pending.Count);
            foreach (var n in pending)
            {
                if (n == null) continue;
                marked.Add(n with { IsPendingLease = true, LeaseState = "pending" });
            }
            snap.ConfiguredPendingNodes = marked;
        }
    }

    internal static bool IsLocalMachineConfirmedInCluster(
        OfloConfig cfg,
        ClusterStatusSnapshot? remoteClusterStatus,
        IReadOnlyList<ContributingGpuNodeDto>? rawRemoteContributingNodes)
    {
        string localNodeId = BuildLocalHostNodeId(cfg);
        string localMachine = (cfg.MachineName ?? Environment.MachineName).Trim();
        string localCanon = ClusterTelemetryFormatter.StripNodeIdentityPrefix(localMachine);
        var localIps = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        try
        {
            foreach (var iface in Domain.LanAddressPolicy.GetLocalClusterInterfaces())
                localIps.Add(iface.Address.ToString());
        }
        catch { }

        bool MatchesNode(string? nodeId, string? hostName, string? ip)
        {
            if (!string.IsNullOrWhiteSpace(nodeId)
                && string.Equals(nodeId.Trim(), localNodeId, StringComparison.OrdinalIgnoreCase))
                return true;
            if (!string.IsNullOrWhiteSpace(hostName) && !string.IsNullOrWhiteSpace(localCanon))
            {
                string candCanon = ClusterTelemetryFormatter.StripNodeIdentityPrefix(hostName);
                if (string.Equals(candCanon, localCanon, StringComparison.OrdinalIgnoreCase))
                    return true;
            }
            if (!string.IsNullOrWhiteSpace(ip) && localIps.Contains(ip.Trim()))
                return true;
            return false;
        }

        if (remoteClusterStatus?.Leases is { Count: > 0 } leases)
        {
            foreach (var lease in leases)
            {
                if (lease == null) continue;
                if (lease.LeaseState is ClusterLeaseState.Expired or ClusterLeaseState.OptedOut) continue;
                if (lease.Capability != null && !lease.Capability.Online) continue;
                if (MatchesNode(lease.NodeId, lease.Capability?.HostName, lease.ObservedPeerIp ?? lease.Capability?.PreferredIp))
                    return true;
            }
        }
        if (rawRemoteContributingNodes is { Count: > 0 } nodes)
        {
            foreach (var node in nodes)
            {
                if (node == null || !node.Online || node.IsPendingLease) continue;
                if (string.Equals(node.Role, "server", StringComparison.OrdinalIgnoreCase)) continue;
                if (MatchesNode(node.NodeId, node.MachineName, node.PreferredIp))
                    return true;
            }
        }
        return false;
    }

    private static string ClassifyLinkLabelForIp(string? serverIp)
    {
        if (string.IsNullOrWhiteSpace(serverIp) || !System.Net.IPAddress.TryParse(serverIp.Trim(), out var ip))
            return "";
        if (Domain.LanAddressPolicy.IsLoopback(ip)) return "Local";
        if (Domain.LanAddressPolicy.IsApipaLinkLocal(ip) || Domain.LanAddressPolicy.IsIcsDirectEthernet(ip))
            return "Direct Ethernet";
        try
        {
            var ifaces = Domain.LanAddressPolicy.GetLocalClusterInterfaces();
            var tb = ip.GetAddressBytes();
            foreach (var iface in ifaces)
            {
                var ab = iface.Address.GetAddressBytes();
                if (ab.Length == 4 && tb.Length == 4 && ab[0] == tb[0] && ab[1] == tb[1] && ab[2] == tb[2])
                {
                    return iface.LinkClass == ClusterLinkClass.WiredEthernet ? "Ethernet" : "Wi-Fi";
                }
            }
        }
        catch { }
        return "LAN";
    }

    private async Task EvaluateConnectionHealthAndSelfHealAsync(StatsSnapshot snap, OfloConfig cfg)
    {
        var now = DateTimeOffset.UtcNow;
        if (IsServerHostMode)
        {
            PublishConnectionHealth(new ConnectionHealthSnapshot
            {
                State = ClusterConnectionState.Connected,
                MonitorReachable = true,
                ClusterLeaseConfirmed = true,
                RequiresClusterLease = false,
                HostName = string.IsNullOrWhiteSpace(cfg.MachineName) ? Environment.MachineName : cfg.MachineName,
                ActiveServerIp = "127.0.0.1",
                ActiveMonitorPort = HostServer?.BoundPort ?? LanStatsServer.DefaultPort,
                ActiveLinkClass = "Local",
                LastSuccessUtc = now,
                LastSelfHealAction = _lastSelfHealAction
            });
            return;
        }

        bool usesRemote = OfloConfigStore.UsesRemoteServerEngine(cfg);
        if (!usesRemote)
        {
            PublishConnectionHealth(new ConnectionHealthSnapshot
            {
                State = ClusterConnectionState.Connected,
                MonitorReachable = true,
                ClusterLeaseConfirmed = true,
                RequiresClusterLease = false,
                HostName = string.IsNullOrWhiteSpace(cfg.MachineName) ? Environment.MachineName : cfg.MachineName,
                ActiveServerIp = "127.0.0.1",
                ActiveLinkClass = "Local",
                LastSuccessUtc = now
            });
            return;
        }

        if (cfg.LanHost == null || string.IsNullOrWhiteSpace(cfg.LanHost.Ip))
        {
            PublishConnectionHealth(new ConnectionHealthSnapshot
            {
                State = _lastAuthRejected ? ClusterConnectionState.AuthRejected : ClusterConnectionState.Unpaired,
                MonitorReachable = false,
                ClusterLeaseConfirmed = false,
                RequiresClusterLease = OfloConfigStore.IsClusterConsumerHost(cfg),
                HostName = cfg.LastKnownLanHost?.HostName ?? "",
                ActiveServerIp = cfg.LastKnownLanHost?.Ip ?? "",
                LastError = _lastRemoteError,
                LastSelfHealAction = _lastSelfHealAction
            });
            return;
        }

        bool isClusterHost = OfloConfigStore.IsClusterConsumerHost(cfg);
        bool contributeOn = (cfg.Cluster ?? ClusterConfigDto.Default).ContributeHostHardware;
        bool requiresLease = isClusterHost && contributeOn;
        bool monitorReachable = IsRemoteHostSnapshot(snap) && _consecutiveRemoteFailures == 0;
        var candidates = ResolveServerCandidateIps(cfg);
        string activeIp = !string.IsNullOrWhiteSpace(_activeServerHost)
            ? _activeServerHost
            : (candidates.Count > 0 ? candidates[0] : cfg.LanHost.Ip);
        int activeMonitorPort = ResolveMonitorPortForHost(activeIp);
        int activeRouterPort = cfg.LanHost.RouterPort is >= 1 and <= 65535 ? cfg.LanHost.RouterPort : 11434;

        bool routerReachable = false;
        if (monitorReachable)
        {
            if (RemoteRouterHealthProbeOverride != null)
            {
                try
                {
                    using var routerCts = CancellationTokenSource.CreateLinkedTokenSource(_cts.Token);
                    routerCts.CancelAfter(TimeSpan.FromMilliseconds(2500));
                    routerReachable = await RemoteRouterHealthProbeOverride(activeIp, activeRouterPort, routerCts.Token).ConfigureAwait(false);
                }
                catch { routerReachable = false; }
            }
            else if (RemoteStatsFetcherOverride != null)
            {
                // Synthetic test mock for :11435 without a router override: preserve existing mock behavior.
                routerReachable = true;
            }
            else
            {
                routerReachable = await OfloControlClient.ProbeInferenceRouterHealthAsync(activeIp, activeRouterPort, _cts.Token).ConfigureAwait(false);
            }

            if (!routerReachable && (DateTime.UtcNow - _lastRouterEnsureHealUtc).TotalSeconds >= 15.0)
            {
                _lastRouterEnsureHealUtc = DateTime.UtcNow;
                await TrySelfHealRemoteRouterAsync(activeIp, activeMonitorPort, activeRouterPort).ConfigureAwait(false);
            }
        }

        bool leaseConfirmed = !requiresLease || (monitorReachable && IsLocalMachineConfirmedInCluster(cfg, LatestClusterStatus, _lastRawRemoteContributingNodes));
        if (monitorReachable && requiresLease && !leaseConfirmed)
        {
            _splitBrainMissStreak++;
            if (_splitBrainMissStreak >= 2 && (DateTime.UtcNow - _lastSplitBrainHealUtc).TotalSeconds >= 10.0)
            {
                _lastSplitBrainHealUtc = DateTime.UtcNow;
                await TrySelfHealSplitBrainAsync(cfg, activeIp, candidates).ConfigureAwait(false);
            }
        }
        else if (leaseConfirmed)
        {
            _splitBrainMissStreak = 0;
        }

        ClusterConnectionState state;
        if (_lastAuthRejected)
        {
            state = ClusterConnectionState.AuthRejected;
        }
        else if (monitorReachable)
        {
            if (!routerReachable)
                state = ClusterConnectionState.Degraded;
            else if (!requiresLease || leaseConfirmed)
                state = ClusterConnectionState.Connected;
            else
                state = _splitBrainMissStreak >= 2 ? ClusterConnectionState.Degraded : ClusterConnectionState.Connecting;
        }
        else if (_consecutiveRemoteFailures > 0 && _consecutiveRemoteFailures < 3
                 && _lastRemoteSnapUtc != DateTime.MinValue
                 && (DateTime.UtcNow - _lastRemoteSnapUtc).TotalSeconds < 35.0)
        {
            state = ClusterConnectionState.Reconnecting;
        }
        else
        {
            state = ClusterConnectionState.Disconnected;
        }

        var localStatus = LatestLocalClusterStatus;
        var wireKind = localStatus?.ConnectionErrorKind ?? ClusterConnectionErrorKind.None;
        state = ClusterConnectionErrors.OverlayCoordinatorState(
            state,
            monitorReachable,
            localStatus?.ConnectionState,
            wireKind);
        if (!string.IsNullOrWhiteSpace(localStatus?.LastSelfHealAction)
            && string.IsNullOrWhiteSpace(_lastSelfHealAction))
            _lastSelfHealAction = localStatus!.LastSelfHealAction!.Trim();

        var displayKind = wireKind;
        if (!displayKind.IsFault())
        {
            var classified = ClusterConnectionErrors.ClassifyFromMessage(localStatus?.LocalWorkerError);
            if (classified.IsFault() && classified != ClusterConnectionErrorKind.Unknown)
                displayKind = classified;
        }
        if (!displayKind.IsFault() || displayKind == ClusterConnectionErrorKind.Unknown)
        {
            var fromRemote = ClusterConnectionErrors.ClassifyFromMessage(_lastRemoteError);
            if (fromRemote.IsFault() && fromRemote != ClusterConnectionErrorKind.Unknown)
                displayKind = fromRemote;
        }

        string errMsg;
        if (wireKind.IsFault())
            errMsg = ClusterConnectionErrors.FormatUserMessage(wireKind, activeIp);
        else if (displayKind.IsFault() && displayKind != ClusterConnectionErrorKind.Unknown)
            errMsg = ClusterConnectionErrors.FormatUserMessage(displayKind, activeIp);
        else
        {
            errMsg = state switch
            {
                ClusterConnectionState.Connected => "",
                ClusterConnectionState.Degraded when !routerReachable =>
                    $"Control reachable ({activeIp}:{activeMonitorPort}), inference port :{activeRouterPort} unreachable — check firewall or router",
                ClusterConnectionState.Degraded => !string.IsNullOrWhiteSpace(localStatus?.LocalWorkerError)
                    ? localStatus!.LocalWorkerError!
                    : $"Monitor connected ({activeIp}:11435), syncing cluster worker lease (:11438)...",
                _ => !string.IsNullOrWhiteSpace(_lastRemoteError)
                    ? _lastRemoteError
                    : $"Main Server PC unreachable ({activeIp})"
            };
        }

        PublishConnectionHealth(new ConnectionHealthSnapshot
        {
            State = state,
            MonitorReachable = monitorReachable,
            RouterReachable = routerReachable,
            ClusterLeaseConfirmed = leaseConfirmed,
            RequiresClusterLease = requiresLease,
            HostName = string.IsNullOrWhiteSpace(cfg.LanHost.HostName) ? activeIp : cfg.LanHost.HostName,
            ActiveServerIp = activeIp,
            ActiveMonitorPort = activeMonitorPort,
            ActiveRouterPort = activeRouterPort,
            ActiveLinkClass = ClassifyLinkLabelForIp(activeIp),
            LastRttMs = _lastRemoteRttMs,
            CandidateEndpoints = candidates,
            ConsecutiveFailures = _consecutiveRemoteFailures,
            LastSuccessUtc = _lastRemoteSnapUtc == DateTime.MinValue ? null : new DateTimeOffset(_lastRemoteSnapUtc, TimeSpan.Zero),
            LastError = errMsg,
            LastSelfHealAction = _lastSelfHealAction,
            ErrorKind = displayKind
        });
    }

    private async Task TrySelfHealRemoteRouterAsync(string activeIp, int monitorPort, int routerPort)
    {
        try
        {
            string? bearer = _ofloStore.LoadSecrets().PairedHostToken;
            using var healCts = CancellationTokenSource.CreateLinkedTokenSource(_cts.Token);
            healCts.CancelAfter(TimeSpan.FromSeconds(10));
            bool ok;
            if (RemoteRouterEnsureOverride != null)
            {
                ok = await RemoteRouterEnsureOverride(activeIp, monitorPort, bearer, healCts.Token).ConfigureAwait(false);
            }
            else
            {
                var res = await _controlClient.EnsureEngineAsync(activeIp, monitorPort, bearer, healCts.Token).ConfigureAwait(false);
                ok = res.Ok;
            }
            _lastSelfHealAction = ok
                ? $"Requested router self-heal on {activeIp}:{monitorPort} for inference :{routerPort}"
                : $"Router self-heal on {activeIp}:{monitorPort} did not restore :{routerPort} — check firewall";
        }
        catch (Exception ex)
        {
            _lastSelfHealAction = $"Router self-heal request failed ({ex.Message})";
        }
    }

    private void PublishConnectionHealth(ConnectionHealthSnapshot health)
    {
        LatestConnectionHealth = health;
        try { ConnectionHealthChanged?.Invoke(health); } catch { }
    }

    private async Task TrySelfHealSplitBrainAsync(OfloConfig cfg, string activeServerIp, IReadOnlyList<string> candidates)
    {
        try
        {
            var orderedIps = new List<string>();
            if (!string.IsNullOrWhiteSpace(activeServerIp))
                orderedIps.Add(activeServerIp.Trim());
            foreach (var c in candidates)
            {
                if (!string.IsNullOrWhiteSpace(c)
                    && !orderedIps.Any(x => string.Equals(x, c.Trim(), StringComparison.OrdinalIgnoreCase)))
                {
                    orderedIps.Add(c.Trim());
                }
            }

            if (SplitBrainSelfHealOverride != null)
            {
                bool healed = await SplitBrainSelfHealOverride(activeServerIp, orderedIps, _cts.Token).ConfigureAwait(false);
                if (healed)
                    _lastSelfHealAction = $"Resynced cluster worker to {activeServerIp} ({orderedIps.Count} routes)";
                return;
            }

            var daemon = ResolveClusterDaemon();
            if (daemon == null) return;
            await daemon.EnsureClusterActiveAsync(cfg, _cts.Token).ConfigureAwait(false);
            var (pushed, _) = await daemon.PushLocalConfigAsync(cfg, _cts.Token, extraCoordinatorIps: orderedIps).ConfigureAwait(false);
            await daemon.NotifyNetworkRefreshAsync(_cts.Token).ConfigureAwait(false);
            if (pushed)
            {
                _lastSelfHealAction = $"Self-healed cluster worker route to {activeServerIp} ({orderedIps.Count} routes)";
            }
        }
        catch (Exception ex)
        {
            _log.Log("TrySelfHealSplitBrain", ex, activeServerIp);
        }
    }

    private async Task<string?> TrySelfHealRediscoverServerAsync(OfloConfig cfg)
    {
        if (cfg.LanHost == null) return null;
        if (RemoteStatsFetcherOverride != null && LanDiscoveryScanOverride == null) return null;
        if ((DateTime.UtcNow - _lastServerRediscoveryUtc).TotalSeconds < 12.0) return null;
        string? token = ResolveFreshRemoteToken();
        if (string.IsNullOrWhiteSpace(token)) return null;
        _lastServerRediscoveryUtc = DateTime.UtcNow;

        try
        {
            IReadOnlyList<DiscoveredLanHost> found;
            if (LanDiscoveryScanOverride != null)
            {
                found = await LanDiscoveryScanOverride(_cts.Token).ConfigureAwait(false);
            }
            else
            {
                using var disc = new LanDiscoveryService();
                var (allowLl, ethOnly, wifiOnly) = LanDiscoveryService.ResolveLinkPolicy(cfg);
                var hints = ResolveServerCandidateIps(cfg);
                found = await disc.ScanAsync(
                    timeout: TimeSpan.FromMilliseconds(1600),
                    ct: _cts.Token,
                    allowWiredLinkLocal: allowLl,
                    ethernetOnly: ethOnly,
                    wifiOnly: wifiOnly,
                    hintIps: hints).ConfigureAwait(false);
            }

            foreach (var host in found)
            {
                string candIp = (host.LanIp ?? "").Trim();
                int candPort = host.MonitorPort is >= 1 and <= 65535 ? host.MonitorPort : LanStatsServer.DefaultPort;
                if (string.IsNullOrEmpty(candIp)) continue;
                try
                {
                    using var probeCts = CancellationTokenSource.CreateLinkedTokenSource(_cts.Token);
                    probeCts.CancelAfter(TimeSpan.FromMilliseconds(2000));
                    using var req = new HttpRequestMessage(HttpMethod.Get, $"http://{candIp}:{candPort}/oflo/pair/status");
                    req.Headers.Authorization = new AuthenticationHeaderValue("Bearer", token);
                    using var resp = await _http.SendAsync(req, probeCts.Token).ConfigureAwait(false);
                    if (!resp.IsSuccessStatusCode) continue;

                    var discoveredIps = new List<string> { candIp };
                    try
                    {
                        string raw = await resp.Content.ReadAsStringAsync(probeCts.Token).ConfigureAwait(false);
                        var st = JsonSerializer.Deserialize<PairStatusResponse>(raw);
                        if (st?.LanIps is { Length: > 0 })
                            discoveredIps.AddRange(st.LanIps);
                    }
                    catch { }

                    IngestDiscoveredServerLanIps(discoveredIps, cfg);
                    _peerBreaker.ResetAll();
                    _activeServerHost = candIp;
                    _lastRemoteHostIp = candIp;
                    _lastSelfHealAction = $"Auto-rediscovered Main Server PC at {candIp}:{candPort}";

                    // Persist healed IP cleanly when Server PC's IP changed (e.g. DHCP or Ethernet plug-in)
                    if (!string.Equals(cfg.LanHost.Ip, candIp, StringComparison.OrdinalIgnoreCase))
                    {
                        var updatedHost = cfg.LanHost with { Ip = candIp, MonitorPort = candPort };
                        var existingPeers = (cfg.Cluster?.ManualPeerIps ?? new List<string>())
                            .Where(p => !string.Equals(p, candIp, StringComparison.OrdinalIgnoreCase))
                            .ToList();
                        existingPeers.Insert(0, candIp);
                        foreach (var dip in discoveredIps)
                        {
                            if (!existingPeers.Any(p => string.Equals(p, dip, StringComparison.OrdinalIgnoreCase)))
                                existingPeers.Add(dip);
                        }
                        var healedCfg = cfg with
                        {
                            LanHost = updatedHost,
                            LastKnownLanHost = updatedHost,
                            Cluster = (cfg.Cluster ?? ClusterConfigDto.Default) with { ManualPeerIps = existingPeers }
                        };
                        _ofloStore.SaveConfig(healedCfg, projectCompatFiles: true, origin: ConfigSaveOrigin.SelfHeal);
                        var daemon = ResolveClusterDaemon();
                        if (daemon != null)
                        {
                            _ = Task.Run(async () =>
                            {
                                try
                                {
                                    await daemon.PushLocalConfigAsync(healedCfg, _cts.Token, extraCoordinatorIps: existingPeers).ConfigureAwait(false);
                                    await daemon.NotifyNetworkRefreshAsync(_cts.Token).ConfigureAwait(false);
                                }
                                catch { }
                            });
                        }
                    }
                    return candIp;
                }
                catch { }
            }
        }
        catch (Exception ex)
        {
            _log.Log("TrySelfHealRediscoverServer", ex);
        }
        return null;
    }

}
