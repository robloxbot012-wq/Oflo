using LocalAideMonitor.Models;

namespace LocalAideMonitor.Domain;

/// <summary>
/// Pure UI copy for coordinator connection health so sidebar, banners, overview,
/// and the network pill stay honest during reconnect / unpair without touching engine logic.
/// </summary>
public static class CoordinatorConnectionUi
{
    public static bool IsCoordinatorLinkDown(ClusterConnectionState state)
        => state is ClusterConnectionState.Reconnecting
            or ClusterConnectionState.Disconnected
            or ClusterConnectionState.AuthRejected
            or ClusterConnectionState.Unpaired;

    public static bool IsUninitialized(ConnectionHealthSnapshot? health)
        => health == null
            || (health.State == ClusterConnectionState.Unpaired
                && !health.MonitorReachable
                && string.IsNullOrWhiteSpace(health.ActiveServerIp)
                && health.LastSuccessUtc == null
                && string.IsNullOrWhiteSpace(health.LastError));

    public static ClusterConnectionState ResolveDisplayState(
        bool paired,
        ConnectionHealthSnapshot? health)
    {
        if (IsUninitialized(health))
            return paired ? ClusterConnectionState.Connecting : ClusterConnectionState.Unpaired;
        var state = health!.State;
        if (!paired && state != ClusterConnectionState.AuthRejected)
            return ClusterConnectionState.Unpaired;
        if (paired && state == ClusterConnectionState.Unpaired)
            return ClusterConnectionState.Connecting;
        return state;
    }

    public static (string Text, string ToneResourceKey) FormatPairedServerBanner(
        OfloConfig cfg,
        ConnectionHealthSnapshot? health)
    {
        bool hasBinding = cfg.LanHost != null && !string.IsNullOrWhiteSpace(cfg.LanHost.Ip);
        bool hasLast = cfg.LastKnownLanHost != null && !string.IsNullOrWhiteSpace(cfg.LastKnownLanHost.Ip);
        bool hasHealthIp = !string.IsNullOrWhiteSpace(health?.ActiveServerIp);
        if (!hasBinding && !hasLast && !hasHealthIp)
            return ("", "TextSecondary");

        var binding = cfg.LanHost ?? cfg.LastKnownLanHost;
        string hostName = !string.IsNullOrWhiteSpace(health?.HostName)
            ? health!.HostName
            : (!string.IsNullOrWhiteSpace(binding?.HostName) ? binding!.HostName : (binding?.Ip ?? ""));
        string activeIp = !string.IsNullOrWhiteSpace(health?.ActiveServerIp)
            ? health!.ActiveServerIp
            : (binding?.Ip ?? "");
        int port = health is { ActiveMonitorPort: > 0 }
            ? health.ActiveMonitorPort
            : (binding is { MonitorPort: > 0 } ? binding.MonitorPort : 11435);
        string linkPart = !string.IsNullOrWhiteSpace(health?.ActiveLinkClass) ? $" · {health!.ActiveLinkClass}" : "";
        string rttPart = health?.LastRttMs is double rtt && double.IsFinite(rtt) ? $" · {rtt:0.#} ms" : "";
        string backupPart = health?.CandidateEndpoints is { Count: > 1 }
            ? $" · {health.CandidateEndpoints.Count} redundant links"
            : "";

        int routerPort = health is { ActiveRouterPort: > 0 }
            ? health.ActiveRouterPort
            : (binding is { RouterPort: > 0 } ? binding.RouterPort : 11434);
        var state = IsUninitialized(health)
            ? (hasBinding ? ClusterConnectionState.Connecting : ClusterConnectionState.Unpaired)
            : health!.State;
        return state switch
        {
            ClusterConnectionState.Connected => (
                $"CONNECTED TO MAIN SERVER PC: {hostName} ({activeIp}:{port}{linkPart}{rttPart}{backupPart})",
                "SignalLocal"),
            ClusterConnectionState.Degraded when health?.RouterReachable == false => (
                $"CONTROL REACHABLE, INFERENCE PORT :{routerPort} UNREACHABLE: {hostName} ({activeIp}:{port}{linkPart}) — check firewall or router",
                "SignalWarning"),
            ClusterConnectionState.Degraded => (
                $"SYNCING CLUSTER WORKER: {hostName} ({activeIp}:{port}{linkPart}) — Monitor online, self-healing worker lease...",
                "SignalWarning"),
            ClusterConnectionState.Reconnecting => (
                $"RECONNECTING TO MAIN SERVER PC: {hostName} ({activeIp}:{port}) — {(string.IsNullOrWhiteSpace(health?.LastError) ? "trying backup routes..." : health!.LastError)}",
                "SignalWarning"),
            ClusterConnectionState.AuthRejected => (
                $"PAIRING TOKEN REJECTED: {hostName} ({activeIp}:{port}) — Re-pair with a fresh 6-digit PIN",
                "SignalDanger"),
            ClusterConnectionState.Disconnected => (
                $"OFFLINE — MAIN SERVER PC UNREACHABLE: {hostName} ({activeIp}:{port}) — auto-reconnecting...",
                "SignalDanger"),
            ClusterConnectionState.Unpaired => (
                $"UNPAIRED FROM MAIN SERVER PC: {hostName} ({activeIp}:{port}) — enter a 6-digit PIN to reconnect",
                "SignalWarning"),
            _ => (
                $"CONNECTING TO MAIN SERVER PC: {hostName} ({activeIp}:{port})...",
                "SignalWarning")
        };
    }

    public static string FormatInferenceConnectionBanner(
        ConnectionHealthSnapshot? connHealth,
        string selfHealHint = "check firewall or trigger Self-Heal")
    {
        if (connHealth == null) return "";
        return connHealth.State switch
        {
            ClusterConnectionState.AuthRejected =>
                "[OFLO_ERR_AUTH_INVALID] Pairing token rejected by Main Server — re-pair in Settings → Network & Cluster.",
            ClusterConnectionState.Degraded when !connHealth.RouterReachable =>
                $"[OFLO_ERR_ENGINE_UNAVAILABLE] Control reachable ({connHealth.ActiveServerIp}), but inference port :{connHealth.ActiveRouterPort} is unreachable — {selfHealHint}.",
            ClusterConnectionState.Reconnecting when !string.IsNullOrWhiteSpace(connHealth.ActiveServerIp) =>
                $"[OFLO_ERR_RPC_RECONNECTING] Reconnecting to Main Server {connHealth.ActiveServerIp} — trying backup routes...",
            ClusterConnectionState.Disconnected when !string.IsNullOrWhiteSpace(connHealth.ActiveServerIp) =>
                $"[OFLO_ERR_RPC_DISCONNECTED] Main Server {connHealth.ActiveServerIp} unreachable — check LAN/Ethernet link.",
            ClusterConnectionState.Connecting when !string.IsNullOrWhiteSpace(connHealth.ActiveServerIp) =>
                $"[OFLO_ERR_RPC_CONNECTING] Connecting to Main Server {connHealth.ActiveServerIp} — confirming cluster worker lease...",
            ClusterConnectionState.Unpaired when !string.IsNullOrWhiteSpace(connHealth.ActiveServerIp) || connHealth.RequiresClusterLease =>
                "[OFLO_ERR_UNPAIRED] Not paired to Main Server — pair in Settings → Network & Cluster.",
            _ => ""
        };
    }

    public static (string Label, string ToneResourceKey, string Tooltip) FormatSidebarRoleBadge(
        OfloRole role,
        bool isClusterServer,
        bool paired,
        bool contributeHostHardware,
        ConnectionHealthSnapshot? health)
    {
        if (role == OfloRole.Cluster && isClusterServer)
        {
            return ("Cluster Server", "SignalLocal", "Main Server for Multi-Node GPU Pool (:11438).");
        }

        if (role == OfloRole.Host)
        {
            return ("Main Server", "SignalLocal", "Main Server (:11435). Click to manage network & pairing.");
        }

        if (role is not (OfloRole.Cluster or OfloRole.Client))
        {
            return ("Standalone", "TextSecondary", "Standalone on 127.0.0.1. Click to configure network mode.");
        }

        string activeIp = !string.IsNullOrWhiteSpace(health?.ActiveServerIp) ? health!.ActiveServerIp : "";
        var connState = ResolveDisplayState(paired, health);
        string tone = connState switch
        {
            ClusterConnectionState.Connected => "SignalLocal",
            ClusterConnectionState.Degraded or ClusterConnectionState.Reconnecting or ClusterConnectionState.Connecting => "SignalWarning",
            ClusterConnectionState.Disconnected or ClusterConnectionState.AuthRejected => "SignalDanger",
            _ => "SignalWarning"
        };

        if (role == OfloRole.Client)
        {
            string label = connState switch
            {
                ClusterConnectionState.Disconnected => "Client PC · Offline",
                ClusterConnectionState.Reconnecting => "Client PC · Reconnecting",
                ClusterConnectionState.Connecting => "Client PC · Connecting",
                ClusterConnectionState.Unpaired => "Client PC · Unpaired",
                ClusterConnectionState.Degraded when health?.RouterReachable == false => $"Client PC · :{health.ActiveRouterPort} Unreachable",
                ClusterConnectionState.Degraded => "Client PC · Degraded",
                ClusterConnectionState.AuthRejected => "Client PC · Re-pair",
                _ => "Client PC"
            };
            string tooltip = connState switch
            {
                ClusterConnectionState.Connected => $"Client PC connected to {activeIp}",
                ClusterConnectionState.Degraded when health?.RouterReachable == false =>
                    !string.IsNullOrWhiteSpace(health.LastError)
                        ? health.LastError
                        : $"Control reachable, inference port :{health.ActiveRouterPort} unreachable — check firewall or router",
                ClusterConnectionState.Degraded => !string.IsNullOrWhiteSpace(health?.LastError) ? health!.LastError : $"Client PC degraded ({activeIp})",
                ClusterConnectionState.Reconnecting => $"Client PC reconnecting to {activeIp}...",
                ClusterConnectionState.Disconnected => $"Client PC offline — {activeIp} unreachable",
                ClusterConnectionState.AuthRejected => $"Pairing revoked by {activeIp} — re-pair required",
                ClusterConnectionState.Unpaired => "Client PC (unpaired)",
                _ => paired ? $"Client PC connecting to {activeIp}..." : "Client PC (unpaired)"
            };
            return (label, tone, tooltip);
        }

        string baseLabel = contributeHostHardware ? "Cluster Host (Pool)" : "Cluster Host";
        string hostLabel = connState switch
        {
            ClusterConnectionState.Connected => baseLabel,
            ClusterConnectionState.Degraded when health?.RouterReachable == false => $"{baseLabel} · :{health.ActiveRouterPort} Unreachable",
            ClusterConnectionState.Degraded => $"{baseLabel} · Syncing",
            ClusterConnectionState.Reconnecting => $"{baseLabel} · Reconnecting",
            ClusterConnectionState.Disconnected => $"{baseLabel} · Offline",
            ClusterConnectionState.AuthRejected => $"{baseLabel} · Re-pair",
            ClusterConnectionState.Unpaired => $"{baseLabel} · Unpaired",
            ClusterConnectionState.Connecting => $"{baseLabel} · Connecting",
            _ => baseLabel
        };
        string hostTip = connState switch
        {
            ClusterConnectionState.Connected => $"Connected to Main Server {activeIp} ({health?.ActiveLinkClass ?? "LAN"})",
            ClusterConnectionState.Degraded when health?.RouterReachable == false =>
                !string.IsNullOrWhiteSpace(health.LastError)
                    ? health.LastError
                    : $"Control reachable, inference port :{health.ActiveRouterPort} unreachable — check firewall or router",
            ClusterConnectionState.Degraded => $"Monitor connected ({activeIp}) — syncing cluster worker lease...",
            ClusterConnectionState.Reconnecting => $"Reconnecting to Main Server {activeIp}...",
            ClusterConnectionState.Disconnected => $"Main Server {activeIp} unreachable — auto-reconnecting",
            ClusterConnectionState.AuthRejected => $"Pairing token rejected by {activeIp} — re-pair required",
            ClusterConnectionState.Unpaired => "Not paired to Main Server",
            _ => paired ? $"Connecting to Main Server {activeIp}..." : "Not paired to Main Server"
        };
        return (hostLabel, tone, hostTip);
    }

    public static (string Text, string ToneResourceKey) FormatSideServerStatus(
        StatsSnapshot s,
        ConnectionHealthSnapshot? health)
    {
        var trainState = (s.TrainingStatus?.State ?? "idle").Trim().ToLowerInvariant();
        bool isTraining = trainState == "running" || trainState == "evaluating";
        if (isTraining || s.ActiveLocked)
            return ("GPU Training", "SignalCloud");
        if (s.PausedForQuery && s.ServerOnline)
            return ("Training Paused (Query)", "SignalWarning");

        if (IsUninitialized(health))
        {
            if (s.ServerOnline)
                return ("GPU Online", "SignalLocal");
            if (s.SourceKind == SnapshotSourceKind.RemoteLanHost)
                return ("Engine Paused", "SignalWarning");
            if (s.Gpu.Available && (s.Source ?? "").StartsWith("cluster-server-offline", System.StringComparison.OrdinalIgnoreCase))
                return ("Cluster Reconnecting", "SignalWarning");
            return ("GPU Offline", "SignalDanger");
        }

        var state = health!.State;
        if (IsCoordinatorLinkDown(state)
            || (state == ClusterConnectionState.Degraded && health.RouterReachable == false))
        {
            return state switch
            {
                ClusterConnectionState.Reconnecting => ("Cluster Reconnecting", "SignalWarning"),
                ClusterConnectionState.Disconnected => ("Main Server Offline", "SignalDanger"),
                ClusterConnectionState.AuthRejected => ("Re-pair Required", "SignalDanger"),
                ClusterConnectionState.Unpaired => ("Not Paired", "SignalWarning"),
                ClusterConnectionState.Degraded => ("Inference Unreachable", "SignalWarning"),
                _ => ("GPU Offline", "SignalDanger")
            };
        }

        if (s.ServerOnline)
            return ("GPU Online", "SignalLocal");
        if (s.SourceKind == SnapshotSourceKind.RemoteLanHost)
            return ("Engine Paused", "SignalWarning");
        if (s.Gpu.Available && (s.Source ?? "").StartsWith("cluster-server-offline", System.StringComparison.OrdinalIgnoreCase))
            return ("Cluster Reconnecting", "SignalWarning");
        return ("GPU Offline", "SignalDanger");
    }

    public static (string Headline, string Badge, string ToneResourceKey) FormatOverviewClusterWaiting(
        ConnectionHealthSnapshot? health)
    {
        if (IsUninitialized(health))
            return ("Cluster Host · Waiting for Main Server", "WAITING", "SignalWarning");
        var state = health!.State;
        string ip = health.ActiveServerIp ?? "";
        return state switch
        {
            ClusterConnectionState.Reconnecting => (
                string.IsNullOrWhiteSpace(ip) ? "Cluster Host · Reconnecting to Main Server" : $"Cluster Host · Reconnecting to {ip}",
                "RECONNECTING",
                "SignalWarning"),
            ClusterConnectionState.Disconnected => (
                string.IsNullOrWhiteSpace(ip) ? "Cluster Host · Main Server Offline" : $"Cluster Host · {ip} Unreachable",
                "OFFLINE",
                "SignalDanger"),
            ClusterConnectionState.AuthRejected => (
                "Cluster Host · Re-pair Required",
                "RE-PAIR",
                "SignalDanger"),
            ClusterConnectionState.Unpaired => (
                "Cluster Host · Not Paired",
                "UNPAIRED",
                "SignalWarning"),
            _ => (
                "Cluster Host · Waiting for Main Server",
                "WAITING",
                "SignalWarning")
        };
    }

    public static (string PillText, string ToneResourceKey) FormatDaemonOfflinePill(bool hadLiveStatus)
        => hadLiveStatus
            ? ("Reconnecting...", "SignalWarning")
            : ("Starting...", "AccentPrimary");

    public static (string PillText, string ToneResourceKey) OverlayWorkerCoordinatorPill(
        string localPillText,
        string localToneKey,
        bool isCoordinator,
        ConnectionHealthSnapshot? health)
    {
        if (isCoordinator || IsUninitialized(health))
            return (localPillText, localToneKey);

        return health!.State switch
        {
            ClusterConnectionState.Reconnecting => ("Reconnecting", "SignalWarning"),
            ClusterConnectionState.Disconnected => ("Offline", "SignalDanger"),
            ClusterConnectionState.AuthRejected => ("Re-pair", "SignalDanger"),
            ClusterConnectionState.Connecting => ("Connecting", "SignalWarning"),
            ClusterConnectionState.Unpaired => ("Unpaired", "SignalWarning"),
            ClusterConnectionState.Degraded when health.RouterReachable == false => ("Inference Down", "SignalWarning"),
            ClusterConnectionState.Degraded => ("Syncing", "SignalWarning"),
            _ => (localPillText, localToneKey)
        };
    }

    public static (string PillText, string ToneResourceKey) FormatClientStatusPill(
        bool paired,
        ConnectionHealthSnapshot? health)
    {
        if (IsUninitialized(health) && !paired)
            return ("Unpaired", "TextTertiary");
        var state = ResolveDisplayState(paired, health);
        return state switch
        {
            ClusterConnectionState.Connected => ("Paired Client", "SignalLocal"),
            ClusterConnectionState.Reconnecting => ("Reconnecting", "SignalWarning"),
            ClusterConnectionState.Disconnected => ("Offline", "SignalDanger"),
            ClusterConnectionState.AuthRejected => ("Re-pair", "SignalDanger"),
            ClusterConnectionState.Connecting => ("Connecting", "SignalWarning"),
            ClusterConnectionState.Degraded when health?.RouterReachable == false => ("Inference Down", "SignalWarning"),
            ClusterConnectionState.Degraded => ("Degraded", "SignalWarning"),
            _ => ("Unpaired", "TextTertiary")
        };
    }
}
