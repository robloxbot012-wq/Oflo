using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Net.Http;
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

public sealed record WifiBackboneDecision(
    bool Allowed,
    bool ManualWifiOverride,
    string AdvisoryMessage
);

public enum WorkerIssueSeverity
{
    None,
    Transitional,
    Error
}

public sealed record ClusterBannerPresentation(
    bool Visible,
    WorkerIssueSeverity Severity,
    string Prefix,
    string Text,
    string ToneResourceKey,
    string BackgroundResourceKey
);

public partial class ClusterSettingsPanel : UserControl
{
    private static readonly JsonSerializerOptions PairJsonOpts = new()
    {
        PropertyNameCaseInsensitive = true
    };

    private OfloConfigStore? _configStore;
    private OfloControlClient? _controlClient;
    private ClusterDaemonService? _daemonService;
    private LanDiscoveryService? _discoveryService;
    private LanPairingManager? _pairingManager;
    private LanPairingManager? _subscribedPairingManager;
    private OfloConfigStore? _subscribedConfigStore;
    private StatsPoller? _subscribedPoller;
    private readonly DispatcherTimer _pinTimer;
    private DateTimeOffset? _activePinExpiresUtc;
    private bool _suppressUiEvents = true;
    private bool _hasPendingLocalEdits;
    private ClusterMachineRole _nodeMode = ClusterMachineRole.Server;
    private bool _contributeHostHardware = true;
    private ClusterStatusSnapshot? _lastStatus;
    private List<StorageDriveProfileDto> _knownDrives = new();

    /// <summary>
    /// Optional test hook overriding the interactive modal when promoting a Wi-Fi peer to Backbone.
    /// </summary>
    public Func<ClusterPeerDto, bool>? WifiBackboneConfirmationOverride { get; set; }

    public event Action<OfloConfig>? ConfigUpdated;

    public ClusterSettingsPanel()
    {
        _suppressUiEvents = true;
        InitializeComponent();
        SelectTransportModeInCombo(ClusterTransportMode.Auto);
        _pinTimer = new DispatcherTimer { Interval = TimeSpan.FromSeconds(1) };
        _pinTimer.Tick += (_, _) => UpdateClusterPinCountdown();
        Unloaded += (_, _) => StopTimers();
        _suppressUiEvents = false;
    }

    public void Configure(
        OfloConfigStore configStore,
        OfloControlClient? controlClient = null,
        ClusterDaemonService? daemonService = null,
        LanDiscoveryService? discoveryService = null,
        LanPairingManager? pairingManager = null)
    {
        UnsubscribeLiveEvents();
        _configStore = configStore;
        _controlClient = controlClient;
        _daemonService = daemonService;
        _discoveryService = discoveryService;
        _pairingManager = pairingManager ?? App.Instance?.PairingManager ?? App.Instance?.StatsPoller?.PairingManager;
        SubscribeLiveEvents();
        RefreshView();
    }

    private void SubscribeLiveEvents()
    {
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
            RefreshClusterActivePin();
            RefreshClusterPairedClientsList();
            try { App.Instance?.StatsPoller?.RequestSync(forceRefresh: true); } catch { }
        });
    }

    private void OnExternalConfigChanged(OfloConfig cfg)
    {
        Dispatcher.BeginInvoke(() =>
        {
            if (_suppressUiEvents) return;
            RefreshClusterPairCard(cfg, cfg.Cluster ?? ClusterConfigDto.Default);
        });
    }

    private void OnRemotePairingRevoked(string serverIp, string reason)
    {
        Dispatcher.BeginInvoke(() =>
        {
            RefreshView();
            SetPairFeedback(
                $"Unpaired by Main Server PC ({serverIp}). Generate a new 6-digit PIN on the Main Server PC to reconnect.",
                isError: true);
        });
    }

    /// <summary>
    /// Enforces Hard Invariant I1 (No Silent Wi-Fi Backbone) in the WPF UI layer:
    /// wired/loopback peers promote cleanly; Wi-Fi peers require explicit user confirmation
    /// and record an explicit advisory warning.
    /// </summary>
    public static WifiBackboneDecision EvaluateWifiBackboneOverride(
        ClusterPeerDto peer,
        string requestedRole,
        Func<ClusterPeerDto, bool> confirmPrompt)
    {
        if (!string.Equals(requestedRole, "backbone", StringComparison.OrdinalIgnoreCase))
            return new WifiBackboneDecision(true, false, "");

        if (peer.LinkClass != ClusterLinkClass.Wifi)
            return new WifiBackboneDecision(true, false, "");

        bool confirmed = confirmPrompt(peer);
        if (!confirmed)
        {
            return new WifiBackboneDecision(
                false,
                false,
                $"Kept Wi-Fi peer '{peer.HostName}' ({peer.LanIp}) as Elastic Helper to protect Backbone RTT and disconnect stability.");
        }

        return new WifiBackboneDecision(
            true,
            true,
            $"Wi-Fi Backbone override confirmed for '{peer.HostName}' ({peer.LanIp}). Halda will widen k* to amortize Wi-Fi RTT; sleeping this peer triggers Backbone fail-open.");
    }

    /// <summary>
    /// Selects the fastest eligible fixed drive on the main Server PC under <see cref="FastestDrivePolicyDto"/>,
    /// returning an explicit low-space advisory if the fastest drive lacks capacity rather than silently using a slower drive.
    /// </summary>
    public static DriveSelectionResultDto EvaluateLocalFastestDrive(
        IReadOnlyList<StorageDriveProfileDto> drives,
        FastestDrivePolicyDto policy,
        long requiredBytes = 0)
    {
        if (drives == null || drives.Count == 0)
        {
            return new DriveSelectionResultDto
            {
                SelectedDriveRoot = null,
                PolicyUsed = policy ?? FastestDrivePolicyDto.AutoPolicy,
                RequiredBytes = requiredBytes,
                AvailableBytes = 0,
                IsFastestDrive = false,
                LowSpaceAdvisory = "No fixed storage volumes detected on main Server PC."
            };
        }

        var ranked = drives
            .OrderByDescending(d => d.BusType switch
            {
                StorageBusType.Nvme => 3,
                StorageBusType.SataSsd => 2,
                StorageBusType.Unknown => 1,
                _ => 0
            })
            .ThenByDescending(d => d.SeqReadMbps)
            .ThenByDescending(d => d.FreeBytes)
            .ToList();

        var fastest = ranked[0];
        var effPolicy = policy ?? FastestDrivePolicyDto.AutoPolicy;

        if (!effPolicy.IsAuto && !string.IsNullOrWhiteSpace(effPolicy.DriveRoot))
        {
            var chosen = ranked.FirstOrDefault(d =>
                string.Equals(d.DriveRoot.TrimEnd('\\'), effPolicy.DriveRoot.TrimEnd('\\'), StringComparison.OrdinalIgnoreCase))
                ?? fastest;
            string? advisory = requiredBytes > 0 && chosen.FreeBytes < requiredBytes
                ? $"Selected drive {chosen.DriveRoot} has {chosen.FreeGb:0.0} GB free (needs {requiredBytes / (1024.0 * 1024.0 * 1024.0):0.0} GB)."
                : null;
            return new DriveSelectionResultDto
            {
                SelectedDriveRoot = chosen.DriveRoot,
                PolicyUsed = effPolicy,
                RequiredBytes = requiredBytes,
                AvailableBytes = chosen.FreeBytes,
                IsFastestDrive = string.Equals(chosen.DriveRoot, fastest.DriveRoot, StringComparison.OrdinalIgnoreCase),
                LowSpaceAdvisory = advisory
            };
        }

        if (requiredBytes > 0 && fastest.FreeBytes < requiredBytes)
        {
            var nextFit = ranked.Skip(1).FirstOrDefault(d => d.FreeBytes >= requiredBytes);
            string suggestion = nextFit != null
                ? $" Fast alternative {nextFit.DriveRoot} ({nextFit.BusBadge}, {nextFit.FreeGb:0.0} GB free) is available via manual override."
                : " Free space on the fastest drive before launching this model.";
            return new DriveSelectionResultDto
            {
                SelectedDriveRoot = fastest.DriveRoot,
                PolicyUsed = FastestDrivePolicyDto.AutoPolicy,
                RequiredBytes = requiredBytes,
                AvailableBytes = fastest.FreeBytes,
                IsFastestDrive = true,
                LowSpaceAdvisory = $"Fastest drive {fastest.DriveRoot} ({fastest.BusBadge}) has only {fastest.FreeGb:0.0} GB free (model needs {requiredBytes / (1024.0 * 1024.0 * 1024.0):0.0} GB).{suggestion}"
            };
        }

        return new DriveSelectionResultDto
        {
            SelectedDriveRoot = fastest.DriveRoot,
            PolicyUsed = FastestDrivePolicyDto.AutoPolicy,
            RequiredBytes = requiredBytes,
            AvailableBytes = fastest.FreeBytes,
            IsFastestDrive = true,
            LowSpaceAdvisory = null
        };
    }

    public void RefreshView()
    {
        if (_configStore == null) return;
        var cfg = _configStore.Load();
        var cluster = cfg.Cluster ?? ClusterConfigDto.Default;

        _suppressUiEvents = true;
        try
        {
            _nodeMode = cluster.NodeMode;
            _contributeHostHardware = cluster.ContributeHostHardware;
            SelectTransportModeInCombo(cluster.TransportMode);
            UpdateRoleAndLinkToggleVisuals(cluster);
            UpdateClusterTrainingSummaryPill(cfg, cluster);
            AutoRolesBox.IsChecked = cluster.AutoRoleAssignment;
            AutoHaldaBox.IsChecked = cluster.AutoHaldaPlacement;
            AutoNetcodeBox.IsChecked = cluster.AutoSpeculativeNetcode;
            AutoBinaryRelayBox.IsChecked = cluster.AutoBinaryRelay;
            if (ForcePipelinePoolBox != null)
                ForcePipelinePoolBox.IsChecked = cluster.ForcePipelinePool;
            AutoFastestDriveBox.IsChecked = cluster.FastestDriveAuto;
            ManualDriveCombo.IsEnabled = !cluster.FastestDriveAuto;
            if (ModelCacheCapBox != null)
                ModelCacheCapBox.Text = cluster.ModelCacheCapGb.HasValue
                    ? cluster.ModelCacheCapGb.Value.ToString("0.#", CultureInfo.InvariantCulture)
                    : "";
            if (LeaseTtlSecBox != null)
                LeaseTtlSecBox.Text = ClusterConfigDto.ClampLeaseTtlSec(cluster.LeaseTtlSec).ToString(CultureInfo.InvariantCulture);
            WifiOverrideAdvisoryBanner.Visibility = cluster.AllowWifiBackboneOverride
                || cluster.PeerOverrides.Any(p => p.ManualWifiOverride)
                ? Visibility.Visible
                : Visibility.Collapsed;
        }
        finally
        {
            _suppressUiEvents = false;
        }

        RefreshLocalNicReadout(cluster.TransportMode);
        RefreshClusterPairCard(cfg, cluster);
        PopulateLocalDrivesFallback(cluster, cfg.ActiveModel?.SizeBytes ?? 0);
        _ = EnsureActiveAndPollStatusAsync();
    }

    public void StopTimers()
    {
        _pinTimer.Stop();
        UnsubscribeLiveEvents();
    }

    public void TriggerReconnectLastHost()
    {
        if (_configStore == null) return;
        var cfg = _configStore.Load();
        var last = cfg.LastKnownLanHost;
        if (last != null && !string.IsNullOrWhiteSpace(last.Ip) && ClusterCoordIpBox != null)
        {
            ClusterCoordIpBox.Text = last.Ip;
            ClusterCoordPinBox?.Focus();
            SetFeedback($"Pre-filled last Main Server PC ({last.Ip}). Enter a 6-digit PIN from the Main Server and click [ CONNECT ].", isError: false);
        }
    }

    /// <summary>
    /// Flushes any pending local Cluster settings edits synchronously when [ DONE ] or scrim closes
    /// (preserving commit 33cf0e6 settings-flush guarantees).
    /// </summary>
    public bool TryCommitPendingLocalChanges()
    {
        if (_configStore == null || !_hasPendingLocalEdits)
            return false;

        var saved = PersistCurrentClusterInputs();
        _hasPendingLocalEdits = false;
        if (saved != null)
        {
            ConfigUpdated?.Invoke(saved);
            return true;
        }
        return false;
    }

    private OfloConfig? PersistCurrentClusterInputs()
    {
        if (_configStore == null) return null;
        var cur = _configStore.Load();
        var curCluster = cur.Cluster ?? ClusterConfigDto.Default;

        var mode = ReadSelectedTransportMode();
        bool autoDrive = AutoFastestDriveBox.IsChecked != false;
        FastestDrivePolicyDto drivePolicy = autoDrive
            ? FastestDrivePolicyDto.AutoPolicy
            : FastestDrivePolicyDto.ManualPolicy(ReadSelectedDriveRoot());

        double? parsedCacheCapGb = null;
        if (ModelCacheCapBox != null && !string.IsNullOrWhiteSpace(ModelCacheCapBox.Text))
        {
            if (double.TryParse(ModelCacheCapBox.Text.Trim(), NumberStyles.Float, CultureInfo.InvariantCulture, out double capVal)
                && double.IsFinite(capVal) && capVal > 0)
            {
                parsedCacheCapGb = Math.Round(Math.Clamp(capVal, 1.0, 100_000.0), 1);
            }
        }
        int parsedLeaseTtlSec = curCluster.LeaseTtlSec;
        if (LeaseTtlSecBox != null && !string.IsNullOrWhiteSpace(LeaseTtlSecBox.Text)
            && int.TryParse(LeaseTtlSecBox.Text.Trim(), NumberStyles.Integer, CultureInfo.InvariantCulture, out int ttlVal))
        {
            parsedLeaseTtlSec = ClusterConfigDto.ClampLeaseTtlSec(ttlVal);
        }

        var nextCluster = curCluster with
        {
            NodeMode = _nodeMode,
            ContributeHostHardware = _contributeHostHardware,
            TransportMode = mode,
            NetworkLinkMode = mode.ToNetworkLinkMode(),
            FastestDrivePolicy = drivePolicy,
            AutoRoleAssignment = AutoRolesBox.IsChecked != false,
            AutoHaldaPlacement = AutoHaldaBox.IsChecked != false,
            AutoSpeculativeNetcode = AutoNetcodeBox.IsChecked != false,
            AutoBinaryRelay = AutoBinaryRelayBox.IsChecked != false,
            ForcePipelinePool = ForcePipelinePoolBox?.IsChecked == true,
            ModelCacheCapGb = parsedCacheCapGb,
            LeaseTtlSec = ClusterConfigDto.ClampLeaseTtlSec(parsedLeaseTtlSec)
        };

        var (saved, changed) = _configStore.SaveConfig(cur with { Cluster = nextCluster }, projectCompatFiles: true);
        if (_daemonService != null)
        {
            var cfgToPush = changed ? saved : cur;
            _ = Task.Run(async () =>
            {
                var (ok, errMsg) = await _daemonService.PushLocalConfigAsync(cfgToPush).ConfigureAwait(false);
                if (!ok && !string.IsNullOrWhiteSpace(errMsg))
                {
                    _ = Dispatcher.BeginInvoke(() => UpdateClusterErrorsBanner(_lastStatus, errMsg));
                }
            });
        }
        return changed ? saved : cur;
    }

    private void CacheOrLeaseInput_LostFocus(object sender, RoutedEventArgs e)
    {
        if (_suppressUiEvents || _configStore == null) return;
        _hasPendingLocalEdits = true;
        var saved = PersistCurrentClusterInputs();
        _hasPendingLocalEdits = false;
        if (saved != null)
        {
            _suppressUiEvents = true;
            try
            {
                if (ModelCacheCapBox != null)
                    ModelCacheCapBox.Text = saved.Cluster.ModelCacheCapGb.HasValue
                        ? saved.Cluster.ModelCacheCapGb.Value.ToString("0.#", CultureInfo.InvariantCulture)
                        : "";
                if (LeaseTtlSecBox != null)
                    LeaseTtlSecBox.Text = saved.Cluster.LeaseTtlSec.ToString(CultureInfo.InvariantCulture);
            }
            finally { _suppressUiEvents = false; }
            ConfigUpdated?.Invoke(saved);
            string capLabel = saved.Cluster.ModelCacheCapGb.HasValue
                ? $"{saved.Cluster.ModelCacheCapGb.Value:0.#} GB"
                : "Auto";
            SetFeedback($"Cluster storage & lease settings saved (Model Cache Cap: {capLabel}, Lease TTL: {saved.Cluster.LeaseTtlSec}s).", isError: false);
        }
    }

    private static readonly string[] NodeIdPrefixes = { "node-", "server-", "host-", "local-" };

    private static readonly string[] GenuineErrorMarkers =
    {
        "failed", "failure", "error", "refusing", "rejected", "corrupt",
        "mismatch", "checksum", "not found", "missing", "denied",
        "unauthorized", "forbidden", "timed out", "timeout", "crashed",
        "exception", "exit code", "killed", "unreachable", "cannot ",
        "could not", "unable to", "invalid ", "out of memory", "oom",
        "connection refused"
    };

    private static readonly string[] TransitionalWaitKeywords =
    {
        "relay", "llama.cpp", "rpc binary", "binary", "model", "coordinator",
        "shard", "sync", "artifact", "daemon", "connection", "peer", "server"
    };

    private static readonly string[] TransitionalRelayPhrases =
    {
        "binary relay", "model relay", "artifact relay", "relaying ",
        "awaiting relay", "relay pending", "syncing binary", "staging binary",
        "downloading binary", "fetching binary", "provisioning"
    };

    public static string CanonicalizeMachineName(string? raw)
    {
        if (string.IsNullOrWhiteSpace(raw)) return "";
        string cur = raw.Trim();
        bool stripped = true;
        while (stripped && cur.Length > 0)
        {
            stripped = false;
            foreach (var prefix in NodeIdPrefixes)
            {
                if (cur.Length > prefix.Length && cur.StartsWith(prefix, StringComparison.OrdinalIgnoreCase))
                {
                    cur = cur[prefix.Length..].Trim();
                    stripped = true;
                    break;
                }
            }
        }
        return cur;
    }

    private static bool LooksLikeIpAddress(string? value) =>
        !string.IsNullOrWhiteSpace(value) && System.Net.IPAddress.TryParse(value.Trim(), out _);

    private static string NormalizeNonLoopbackIp(string? ip)
    {
        if (string.IsNullOrWhiteSpace(ip)) return "";
        string trimmed = ip.Trim();
        if (string.Equals(trimmed, "localhost", StringComparison.OrdinalIgnoreCase)
            || string.Equals(trimmed, "127.0.0.1", StringComparison.Ordinal)
            || string.Equals(trimmed, "::1", StringComparison.Ordinal)
            || string.Equals(trimmed, "0.0.0.0", StringComparison.Ordinal)
            || string.Equals(trimmed, "::", StringComparison.Ordinal)
            || trimmed.StartsWith("127.", StringComparison.Ordinal))
        {
            return "";
        }
        return trimmed;
    }

    public static bool IsBenignTransitionalRelayMessage(string? message)
    {
        if (string.IsNullOrWhiteSpace(message)) return false;
        string s = message.Trim();

        foreach (var marker in GenuineErrorMarkers)
        {
            if (s.Contains(marker, StringComparison.OrdinalIgnoreCase))
                return false;
        }

        if (s.Contains("waiting for", StringComparison.OrdinalIgnoreCase))
        {
            foreach (var kw in TransitionalWaitKeywords)
            {
                if (s.Contains(kw, StringComparison.OrdinalIgnoreCase))
                    return true;
            }
        }

        foreach (var phrase in TransitionalRelayPhrases)
        {
            if (s.Contains(phrase, StringComparison.OrdinalIgnoreCase))
                return true;
        }

        return false;
    }

    public static WorkerIssueSeverity ClassifyWorkerIssue(string? workerPhase, string? workerError)
    {
        if (!string.IsNullOrWhiteSpace(workerError))
        {
            return IsBenignTransitionalRelayMessage(workerError)
                ? WorkerIssueSeverity.Transitional
                : WorkerIssueSeverity.Error;
        }
        return string.Equals(workerPhase?.Trim(), "error", StringComparison.OrdinalIgnoreCase)
            ? WorkerIssueSeverity.Error
            : WorkerIssueSeverity.None;
    }

    private static string ExtractCanonicalNodeName(ContributingGpuNodeDto node)
    {
        string fromMachine = CanonicalizeMachineName(node.MachineName);
        string fromId = CanonicalizeMachineName(node.NodeId);
        if (!string.IsNullOrEmpty(fromMachine) && !LooksLikeIpAddress(fromMachine))
            return fromMachine;
        if (!string.IsNullOrEmpty(fromId) && !LooksLikeIpAddress(fromId))
            return fromId;
        return !string.IsNullOrEmpty(fromMachine) ? fromMachine : fromId;
    }

    private static string ExtractCanonicalNodeIp(ContributingGpuNodeDto node)
    {
        string ip = NormalizeNonLoopbackIp(node.PreferredIp);
        if (!string.IsNullOrEmpty(ip)) return ip;
        string fromMachine = CanonicalizeMachineName(node.MachineName);
        if (LooksLikeIpAddress(fromMachine))
            return NormalizeNonLoopbackIp(fromMachine);
        string fromId = CanonicalizeMachineName(node.NodeId);
        if (LooksLikeIpAddress(fromId))
            return NormalizeNonLoopbackIp(fromId);
        return "";
    }

    private static bool HasPrefix(string? raw)
    {
        if (string.IsNullOrWhiteSpace(raw)) return false;
        string trimmed = raw.Trim();
        foreach (var p in NodeIdPrefixes)
        {
            if (trimmed.StartsWith(p, StringComparison.OrdinalIgnoreCase))
                return true;
        }
        return false;
    }

    private static int ScoreWorkerNode(ContributingGpuNodeDto n)
    {
        int score = 0;
        if (n.Online) score += 100;
        string phase = ClusterTelemetryFormatter.NormalizeWorkerPhaseKey(n.WorkerPhase);
        if (!string.IsNullOrEmpty(phase) && phase != "idle" && phase != "offline_solo")
            score += phase == "error" ? 10 : 40;
        if (n.VramTotalMb > 0) score += 20;
        if (n.UtilPct > 0 || n.VramUsedMb > 0) score += 15;
        if (n.ThroughputMetric > 0) score += 10;
        if (n.IsLocalMachine) score += 10;
        if (!string.IsNullOrWhiteSpace(n.MachineName) && !HasPrefix(n.MachineName) && !LooksLikeIpAddress(n.MachineName))
            score += 8;
        if (!string.IsNullOrEmpty(NormalizeNonLoopbackIp(n.PreferredIp)))
            score += 5;
        return score;
    }

    private static string ChooseBetterDisplayName(ContributingGpuNodeDto primary, ContributingGpuNodeDto secondary)
    {
        string pCanon = ExtractCanonicalNodeName(primary);
        string sCanon = ExtractCanonicalNodeName(secondary);
        if (string.IsNullOrEmpty(pCanon)) return sCanon;
        if (string.IsNullOrEmpty(sCanon)) return pCanon;

        bool pRealHost = !LooksLikeIpAddress(pCanon);
        bool sRealHost = !LooksLikeIpAddress(sCanon);
        if (pRealHost != sRealHost) return pRealHost ? pCanon : sCanon;

        bool pUnprefixed = !HasPrefix(primary.MachineName) && !string.IsNullOrWhiteSpace(primary.MachineName);
        bool sUnprefixed = !HasPrefix(secondary.MachineName) && !string.IsNullOrWhiteSpace(secondary.MachineName);
        if (pUnprefixed != sUnprefixed) return pUnprefixed ? pCanon : sCanon;

        bool pHasUpper = pCanon.Any(char.IsUpper);
        bool sHasUpper = sCanon.Any(char.IsUpper);
        if (pHasUpper != sHasUpper) return pHasUpper ? pCanon : sCanon;

        return pCanon;
    }

    private static bool IsGenericGpuName(string? gpu) =>
        string.IsNullOrWhiteSpace(gpu)
        || string.Equals(gpu.Trim(), "Cluster GPU", StringComparison.OrdinalIgnoreCase)
        || string.Equals(gpu.Trim(), "Unavailable", StringComparison.OrdinalIgnoreCase);

    private static ContributingGpuNodeDto MergeDuplicateWorkerNode(
        ContributingGpuNodeDto existing,
        ContributingGpuNodeDto incoming,
        string canonLocalMachine)
    {
        var (primary, secondary) = ScoreWorkerNode(incoming) > ScoreWorkerNode(existing)
            ? (incoming, existing)
            : (existing, incoming);

        string displayName = ChooseBetterDisplayName(primary, secondary);
        string canonIp = ExtractCanonicalNodeIp(primary);
        if (string.IsNullOrEmpty(canonIp)) canonIp = ExtractCanonicalNodeIp(secondary);

        bool isLocal = primary.IsLocalMachine
            || secondary.IsLocalMachine
            || (!string.IsNullOrEmpty(canonLocalMachine)
                && string.Equals(displayName, canonLocalMachine, StringComparison.OrdinalIgnoreCase));

        string pPhase = ClusterTelemetryFormatter.NormalizeWorkerPhaseKey(primary.WorkerPhase);
        string sPhase = ClusterTelemetryFormatter.NormalizeWorkerPhaseKey(secondary.WorkerPhase);
        string mergedPhase = !string.IsNullOrEmpty(pPhase) && pPhase != "idle"
            ? primary.WorkerPhase
            : (!string.IsNullOrEmpty(sPhase) ? secondary.WorkerPhase : primary.WorkerPhase);

        string? mergedErr = !string.IsNullOrWhiteSpace(primary.WorkerError)
            ? primary.WorkerError
            : ((string.IsNullOrEmpty(pPhase) || pPhase == "idle" || pPhase == "error")
                ? secondary.WorkerError
                : null);

        string mergedGpu = !IsGenericGpuName(primary.GpuName)
            ? primary.GpuName
            : (!IsGenericGpuName(secondary.GpuName) ? secondary.GpuName : primary.GpuName);

        string mergedTier = !string.IsNullOrWhiteSpace(primary.AssignedTrainingTier)
            && !string.Equals(primary.AssignedTrainingTier, "solo_excluded", StringComparison.OrdinalIgnoreCase)
            ? primary.AssignedTrainingTier
            : (!string.IsNullOrWhiteSpace(secondary.AssignedTrainingTier) ? secondary.AssignedTrainingTier : primary.AssignedTrainingTier);

        string mergedInfRole = !string.IsNullOrWhiteSpace(primary.AssignedInferenceRole)
            && !string.Equals(primary.AssignedInferenceRole, "offline", StringComparison.OrdinalIgnoreCase)
            ? primary.AssignedInferenceRole
            : (!string.IsNullOrWhiteSpace(secondary.AssignedInferenceRole) ? secondary.AssignedInferenceRole : primary.AssignedInferenceRole);

        return primary with
        {
            MachineName = string.IsNullOrWhiteSpace(displayName) ? primary.MachineName : displayName,
            GpuName = mergedGpu,
            VramTotalMb = Math.Max(primary.VramTotalMb, secondary.VramTotalMb),
            VramUsedMb = Math.Max(primary.VramUsedMb, secondary.VramUsedMb),
            RamTotalMb = Math.Max(primary.RamTotalMb, secondary.RamTotalMb),
            UtilPct = Math.Max(primary.UtilPct, secondary.UtilPct),
            Online = primary.Online || secondary.Online,
            IsLocalMachine = isLocal,
            WorkerPhase = mergedPhase,
            WorkerError = mergedErr,
            AssignedTrainingTier = mergedTier,
            AssignedInferenceRole = mergedInfRole,
            ThroughputMetric = Math.Max(primary.ThroughputMetric, secondary.ThroughputMetric),
            PreferredIp = !string.IsNullOrEmpty(canonIp) ? canonIp : primary.PreferredIp,
            ObservedPeerIp = !string.IsNullOrWhiteSpace(primary.ObservedPeerIp) ? primary.ObservedPeerIp : secondary.ObservedPeerIp,
            CoordinatorRouteIp = !string.IsNullOrWhiteSpace(primary.CoordinatorRouteIp) ? primary.CoordinatorRouteIp : secondary.CoordinatorRouteIp,
            LastRttMs = primary.LastRttMs ?? secondary.LastRttMs,
            GoodputMbps = primary.GoodputMbps ?? secondary.GoodputMbps,
            EstimatedBandwidthMbps = Math.Max(primary.EstimatedBandwidthMbps, secondary.EstimatedBandwidthMbps),
            FreeDiskGb = Math.Max(primary.FreeDiskGb, secondary.FreeDiskGb),
            ParallelismMode = !string.IsNullOrWhiteSpace(primary.ParallelismMode) ? primary.ParallelismMode : secondary.ParallelismMode,
            SyncCoupling = !string.IsNullOrWhiteSpace(primary.SyncCoupling) ? primary.SyncCoupling : secondary.SyncCoupling,
            AsyncReplica = primary.AsyncReplica ?? secondary.AsyncReplica,
            LeaseTtlSec = primary.LeaseTtlSec ?? secondary.LeaseTtlSec,
            LastStalenessTau = primary.LastStalenessTau ?? secondary.LastStalenessTau,
            DeltaCompressionRatio = primary.DeltaCompressionRatio ?? secondary.DeltaCompressionRatio,
            AutoReroutedReason = !string.IsNullOrWhiteSpace(primary.AutoReroutedReason) ? primary.AutoReroutedReason : secondary.AutoReroutedReason
        };
    }

    public static List<ContributingGpuNodeDto> DeduplicateWorkerNodes(
        IEnumerable<ContributingGpuNodeDto>? nodes,
        string? localMachineName = null)
    {
        var result = new List<ContributingGpuNodeDto>();
        if (nodes == null) return result;

        string canonLocal = CanonicalizeMachineName(localMachineName);
        var keys = new List<(string CanonName, string CanonIp, bool IsLocal)>();

        foreach (var rawNode in nodes)
        {
            if (rawNode == null) continue;
            string canonName = ExtractCanonicalNodeName(rawNode);
            string canonIp = ExtractCanonicalNodeIp(rawNode);
            bool isLocal = rawNode.IsLocalMachine
                || (!string.IsNullOrEmpty(canonLocal)
                    && !string.IsNullOrEmpty(canonName)
                    && string.Equals(canonName, canonLocal, StringComparison.OrdinalIgnoreCase));

            var normalized = string.IsNullOrEmpty(canonName)
                ? rawNode with { IsLocalMachine = isLocal }
                : rawNode with { MachineName = canonName, IsLocalMachine = isLocal };

            int matchIdx = -1;
            for (int i = 0; i < result.Count; i++)
            {
                var k = keys[i];
                bool nameMatch = !string.IsNullOrEmpty(canonName)
                    && !string.IsNullOrEmpty(k.CanonName)
                    && string.Equals(canonName, k.CanonName, StringComparison.OrdinalIgnoreCase);
                bool ipMatch = !string.IsNullOrEmpty(canonIp)
                    && !string.IsNullOrEmpty(k.CanonIp)
                    && string.Equals(canonIp, k.CanonIp, StringComparison.OrdinalIgnoreCase);
                bool localMatch = isLocal && k.IsLocal;

                if (nameMatch || ipMatch || localMatch)
                {
                    matchIdx = i;
                    break;
                }
            }

            if (matchIdx >= 0)
            {
                var merged = MergeDuplicateWorkerNode(result[matchIdx], normalized, canonLocal);
                result[matchIdx] = merged;
                keys[matchIdx] = (
                    ExtractCanonicalNodeName(merged),
                    ExtractCanonicalNodeIp(merged),
                    merged.IsLocalMachine
                );
            }
            else
            {
                result.Add(normalized);
                keys.Add((canonName, canonIp, isLocal));
            }
        }

        return result;
    }

    public static ClusterBannerPresentation BuildClusterBannerPresentation(
        IEnumerable<ContributingGpuNodeDto>? nodes,
        IEnumerable<string>? clusterErrors = null,
        string? daemonLastError = null,
        string? localMachineName = null)
    {
        var genuineErrors = new List<string>();
        var transitional = new List<string>();
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        void AddItem(string displayText, string rawReason)
        {
            if (string.IsNullOrWhiteSpace(displayText)) return;
            string trimmed = displayText.Trim();
            if (!seen.Add(trimmed)) return;
            if (IsBenignTransitionalRelayMessage(rawReason))
                transitional.Add(trimmed);
            else
                genuineErrors.Add(trimmed);
        }

        if (!string.IsNullOrWhiteSpace(daemonLastError))
        {
            string trimmed = daemonLastError.Trim();
            AddItem($"Daemon: {trimmed}", trimmed);
        }

        if (clusterErrors != null)
        {
            foreach (var err in clusterErrors)
            {
                if (!string.IsNullOrWhiteSpace(err))
                {
                    string trimmed = err.Trim();
                    AddItem(trimmed, trimmed);
                }
            }
        }

        var dedupedNodes = DeduplicateWorkerNodes(nodes, localMachineName);
        foreach (var node in dedupedNodes)
        {
            var sev = ClassifyWorkerIssue(node.WorkerPhase, node.WorkerError);
            if (sev == WorkerIssueSeverity.None) continue;
            string name = !string.IsNullOrWhiteSpace(node.MachineName)
                ? node.MachineName.Trim()
                : CanonicalizeMachineName(node.NodeId);
            string reason = !string.IsNullOrWhiteSpace(node.WorkerError)
                ? node.WorkerError!.Trim()
                : "Worker reported error phase";
            AddItem($"{name}: {reason}", reason);
        }

        if (genuineErrors.Count > 0)
        {
            var all = new List<string>(genuineErrors.Count + transitional.Count);
            all.AddRange(genuineErrors);
            all.AddRange(transitional);
            string combined = string.Join("  |  ", all);
            return new ClusterBannerPresentation(
                Visible: true,
                Severity: WorkerIssueSeverity.Error,
                Prefix: "[ CLUSTER ERROR ]",
                Text: $"[ CLUSTER ERROR ] {combined}",
                ToneResourceKey: "SignalDanger",
                BackgroundResourceKey: "SurfaceControl");
        }

        if (transitional.Count > 0)
        {
            string combined = string.Join("  |  ", transitional);
            return new ClusterBannerPresentation(
                Visible: true,
                Severity: WorkerIssueSeverity.Transitional,
                Prefix: "[ CLUSTER STATUS ]",
                Text: $"[ CLUSTER STATUS ] {combined}",
                ToneResourceKey: "SignalWarning",
                BackgroundResourceKey: "TintWarningBg");
        }

        return new ClusterBannerPresentation(
            Visible: false,
            Severity: WorkerIssueSeverity.None,
            Prefix: "",
            Text: "",
            ToneResourceKey: "SignalDanger",
            BackgroundResourceKey: "SurfaceControl");
    }

    private void UpdateClusterErrorsBanner(ClusterStatusSnapshot? status, string? extraError = null)
    {
        if (ClusterErrorsBanner == null || ClusterErrorsBannerText == null) return;
        var cfg = _configStore?.Load();
        string localMachine = !string.IsNullOrWhiteSpace(cfg?.MachineName)
            ? cfg!.MachineName.Trim()
            : Environment.MachineName;
        string localNodeId = cfg != null ? StatsPoller.BuildLocalHostNodeId(cfg) : "";

        var nodes = new List<ContributingGpuNodeDto>();
        if (status?.Leases is { Count: > 0 } leases)
        {
            foreach (var l in leases)
                nodes.Add(ClusterTelemetryFormatter.FromLease(l, localMachine, localNodeId));
        }
        else if (status?.ContributingNodes is { Count: > 0 } cn)
        {
            nodes.AddRange(cn);
        }
        string daemonErr = !string.IsNullOrWhiteSpace(extraError) ? extraError! : (_daemonService?.LastError ?? "");
        var extraErrors = new List<string>();
        if (status?.ClusterErrors is { Count: > 0 })
            extraErrors.AddRange(status.ClusterErrors);
        if (!string.IsNullOrWhiteSpace(status?.LocalWorkerError))
            extraErrors.Add(status!.LocalWorkerError!.Trim());

        var pres = BuildClusterBannerPresentation(nodes, extraErrors, daemonErr, localMachine);
        if (pres.Visible)
        {
            ClusterErrorsBanner.SetResourceReference(Border.BorderBrushProperty, pres.ToneResourceKey);
            ClusterErrorsBanner.SetResourceReference(Border.BackgroundProperty, pres.BackgroundResourceKey);
            ClusterErrorsBannerText.SetResourceReference(TextBlock.ForegroundProperty, pres.ToneResourceKey);
            ClusterErrorsBannerText.Text = pres.Text;
            ClusterErrorsBanner.Visibility = Visibility.Visible;
        }
        else
        {
            ClusterErrorsBannerText.Text = "";
            ClusterErrorsBanner.Visibility = Visibility.Collapsed;
        }
    }

    private void RenderWorkerLeasesPanel(ClusterStatusSnapshot status)
    {
        if (ClusterWorkerLeasesPanel == null) return;
        ClusterWorkerLeasesPanel.Children.Clear();

        var cfg = _configStore?.Load();
        string localMachine = !string.IsNullOrWhiteSpace(cfg?.MachineName)
            ? cfg!.MachineName.Trim()
            : Environment.MachineName;
        string localNodeId = cfg != null ? StatsPoller.BuildLocalHostNodeId(cfg) : "";
        string canonLocalMachine = CanonicalizeMachineName(localMachine);

        var rawNodes = new List<ContributingGpuNodeDto>();
        if (status.Leases is { Count: > 0 } leases)
        {
            foreach (var l in leases)
                rawNodes.Add(ClusterTelemetryFormatter.FromLease(l, localMachine, localNodeId));
        }
        else if (status.ContributingNodes is { Count: > 0 } cn && cn.Any(n => !string.IsNullOrWhiteSpace(n.WorkerPhase) || !string.IsNullOrWhiteSpace(n.WorkerError)))
        {
            rawNodes.AddRange(cn);
        }

        // Deduplicate by canonical machine name / IP (+ deviceSlotId for multi-PCIe GPUs)
        var nodes = DeduplicateWorkerNodes(rawNodes, localMachine);
        if (status.ConfiguredPendingNodes is { Count: > 0 } pendingNodes)
        {
            foreach (var p in pendingNodes)
            {
                if (p == null) continue;
                nodes.Add(p with { IsPendingLease = true, LeaseState = "pending" });
            }
        }

        // Overlay local daemon worker phase/error/throughput if present on this status snapshot
        string normLocalPhase = ClusterTelemetryFormatter.NormalizeWorkerPhaseKey(status.LocalWorkerPhase);
        bool localPhaseAuthoritative = !status.IsCoordinator;
        string? localWorkerErr = string.IsNullOrWhiteSpace(status.LocalWorkerError) ? null : status.LocalWorkerError.Trim();
        if (!string.IsNullOrEmpty(normLocalPhase) || localWorkerErr != null || status.LocalWorkerThroughput is > 0)
        {
            for (int i = 0; i < nodes.Count; i++)
            {
                var n = nodes[i];
                bool isLocalNode = n.IsLocalMachine
                    || (!string.IsNullOrEmpty(canonLocalMachine)
                        && string.Equals(CanonicalizeMachineName(n.MachineName), canonLocalMachine, StringComparison.OrdinalIgnoreCase));
                if (!isLocalNode)
                    continue;
                bool applyLocalPhase = !string.IsNullOrEmpty(normLocalPhase)
                    && (localPhaseAuthoritative
                        || !string.Equals(normLocalPhase, "idle", StringComparison.OrdinalIgnoreCase)
                        || string.IsNullOrWhiteSpace(n.WorkerPhase));
                nodes[i] = n with
                {
                    IsLocalMachine = true,
                    WorkerPhase = applyLocalPhase ? normLocalPhase : n.WorkerPhase,
                    WorkerError = localWorkerErr ?? (applyLocalPhase && normLocalPhase != "error" ? null : n.WorkerError),
                    ThroughputMetric = status.LocalWorkerThroughput is double lt && double.IsFinite(lt) && lt > 0 ? lt : n.ThroughputMetric
                };
            }
        }

        if (nodes.Count == 0)
        {
            ClusterWorkerLeasesPanel.Visibility = Visibility.Collapsed;
            return;
        }

        ClusterWorkerLeasesPanel.Visibility = Visibility.Visible;
        foreach (var node in nodes)
        {
            var severity = ClassifyWorkerIssue(node.WorkerPhase, node.WorkerError);
            bool isPending = node.IsPendingLease || string.Equals(node.LeaseState, "pending", StringComparison.OrdinalIgnoreCase);
            bool isFatalErr = !isPending && severity == WorkerIssueSeverity.Error;
            bool isTransitional = isPending || severity == WorkerIssueSeverity.Transitional;
            string conciseMsg = isPending
                ? "Waiting for active :11438 worker lease heartbeat"
                : (!string.IsNullOrWhiteSpace(node.WorkerError)
                    ? node.WorkerError!.Trim()
                    : "Worker entered error state");

            string borderTone = isFatalErr
                ? "SignalDanger"
                : (isTransitional ? "SignalWarning" : (node.IsLocalMachine ? "SignalLocal" : "BorderHairline"));
            string accentTone = isFatalErr
                ? "SignalDanger"
                : (isTransitional ? "SignalWarning" : "SignalLocal");

            var card = new Border
            {
                BorderThickness = new Thickness(1),
                CornerRadius = new CornerRadius(0),
                Padding = new Thickness(8, 5, 8, 5),
                Margin = new Thickness(0, 0, 0, 4)
            };
            card.SetResourceReference(Border.BackgroundProperty, isTransitional ? "TintWarningBg" : "SurfaceWindow");
            card.SetResourceReference(Border.BorderBrushProperty, borderTone);

            var stack = new StackPanel();
            var topGrid = new Grid();
            topGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            topGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

            string displayPhase = isPending
                ? "waiting_for_lease"
                : (isTransitional && string.Equals(node.WorkerPhase?.Trim(), "error", StringComparison.OrdinalIgnoreCase)
                    ? "relay_pending"
                    : (node.WorkerPhase ?? ""));
            string badgeLine = isPending
                ? "WAITING FOR LEASE"
                : (node.PipelineStageIndex.HasValue
                    ? ClusterTelemetryFormatter.FormatPipelineStageOrTierBadge(node)
                    : ClusterTelemetryFormatter.FormatNodePhaseAndRoleBadges(
                        displayPhase,
                        node.AssignedTrainingTier,
                        node.AssignedInferenceRole,
                        node.LinkClass,
                        node.EstimatedBandwidthMbps,
                        0,
                        node.LastRttMs,
                        node.GoodputMbps,
                        node.SyncCoupling,
                        node.AsyncReplica,
                        node.LastStalenessTau,
                        node.LeaseTtlSec,
                        node.DeltaCompressionRatio));
            card.ToolTip = isFatalErr
                ? $"{node.MachineName} · {node.GpuName}\nERROR: {conciseMsg}"
                : (isTransitional
                    ? $"{node.MachineName} · {node.GpuName}\nSTATUS: {conciseMsg}"
                    : $"{node.MachineName} · {node.GpuName}{(string.IsNullOrEmpty(badgeLine) ? "" : $"\n{badgeLine}")}");

            var rightBadges = new TextBlock
            {
                Text = badgeLine,
                FontFamily = (FontFamily)FindResource("MonoFontFamily"),
                FontSize = 9.5,
                FontWeight = FontWeights.SemiBold,
                MaxWidth = 290,
                TextTrimming = TextTrimming.CharacterEllipsis,
                VerticalAlignment = VerticalAlignment.Center
            };
            rightBadges.SetResourceReference(TextBlock.ForegroundProperty, accentTone);
            Grid.SetColumn(rightBadges, 1);
            topGrid.Children.Add(rightBadges);

            string vramLabel = node.VramTotalMb > 0
                ? string.Create(CultureInfo.InvariantCulture, $"{node.VramUsedMb / 1024.0:0.1}/{node.VramTotalMb / 1024.0:0.1} GB")
                : "0 GB";
            string tpsLabel = node.ThroughputMetric > 0.05
                ? string.Create(CultureInfo.InvariantCulture, $" · {node.ThroughputMetric:0.0} samp/s")
                : "";
            string rttLabel = node.LastRttMs is double rtt && double.IsFinite(rtt) && rtt >= 0
                ? string.Create(CultureInfo.InvariantCulture, $" · {rtt:0.#}ms")
                : "";
            string routeLabel = !string.IsNullOrWhiteSpace(node.CoordinatorRouteIp)
                ? $" · Route {node.CoordinatorRouteIp.Trim()}"
                : "";
            string slotLabel = !string.IsNullOrWhiteSpace(node.DeviceSlotId) ? $" ({node.DeviceSlotId.Trim()})" : "";
            var title = new TextBlock
            {
                Text = isPending
                    ? $"{node.MachineName}{slotLabel} [WAITING FOR LEASE] · {node.GpuName} · VRAM {vramLabel}"
                    : $"{node.MachineName}{slotLabel} [{node.Role.ToUpperInvariant()}] · {node.GpuName} · GPU {node.UtilPct}% · VRAM {vramLabel}{routeLabel}{rttLabel}{tpsLabel}",
                FontFamily = (FontFamily)FindResource("MonoFontFamily"),
                FontSize = 10,
                TextTrimming = TextTrimming.CharacterEllipsis,
                VerticalAlignment = VerticalAlignment.Center,
                Margin = new Thickness(0, 0, 8, 0)
            };
            title.SetResourceReference(TextBlock.ForegroundProperty, "TextPrimary");
            Grid.SetColumn(title, 0);
            topGrid.Children.Add(title);
            stack.Children.Add(topGrid);

            double vramPct = node.VramTotalMb > 0 ? Math.Clamp(node.VramUsedMb * 100.0 / node.VramTotalMb, 0, 100) : 0;
            var bar = new ProgressBar
            {
                Minimum = 0,
                Maximum = 100,
                Value = vramPct,
                Height = 4,
                Margin = new Thickness(0, 4, 0, 0),
                BorderThickness = new Thickness(0)
            };
            bar.SetResourceReference(ProgressBar.BackgroundProperty, "SurfaceControl");
            bar.SetResourceReference(ProgressBar.ForegroundProperty, accentTone);
            stack.Children.Add(bar);

            if (isFatalErr || isTransitional)
            {
                var statusTxt = new TextBlock
                {
                    Text = isFatalErr ? $"ERROR: {conciseMsg}" : $"STATUS: {conciseMsg}",
                    FontFamily = (FontFamily)FindResource("MonoFontFamily"),
                    FontSize = 9.5,
                    TextWrapping = TextWrapping.Wrap,
                    Margin = new Thickness(0, 3, 0, 0)
                };
                statusTxt.SetResourceReference(TextBlock.ForegroundProperty, accentTone);
                stack.Children.Add(statusTxt);
            }

            card.Child = stack;
            ClusterWorkerLeasesPanel.Children.Add(card);
        }
    }

    private static void StyleChoiceCard(
        Button cardBtn,
        Border badge,
        TextBlock badgeText,
        TextBlock title,
        TextBlock tagline,
        bool selected)
    {
        if (selected)
        {
            cardBtn.SetResourceReference(Control.BackgroundProperty, "SurfaceControl");
            cardBtn.SetResourceReference(Control.BorderBrushProperty, "BorderActive");
            cardBtn.BorderThickness = new Thickness(2);
            cardBtn.Padding = new Thickness(9, 7, 9, 7);
            badge.SetResourceReference(Border.BackgroundProperty, "TerminalInvertBg");
            badge.SetResourceReference(Border.BorderBrushProperty, "BorderActive");
            badgeText.Text = "[ SELECTED ]";
            badgeText.SetResourceReference(TextBlock.ForegroundProperty, "TerminalInvertFg");
            title.SetResourceReference(TextBlock.ForegroundProperty, "TextPrimary");
            tagline.SetResourceReference(TextBlock.ForegroundProperty, "TextSecondary");
        }
        else
        {
            cardBtn.SetResourceReference(Control.BackgroundProperty, "SurfaceWindow");
            cardBtn.SetResourceReference(Control.BorderBrushProperty, "BorderHairline");
            cardBtn.BorderThickness = new Thickness(1);
            cardBtn.Padding = new Thickness(10, 8, 10, 8);
            badge.SetResourceReference(Border.BackgroundProperty, "SurfaceCard");
            badge.SetResourceReference(Border.BorderBrushProperty, "BorderHairline");
            badgeText.Text = "[ SELECT ]";
            badgeText.SetResourceReference(TextBlock.ForegroundProperty, "TextTertiary");
            title.SetResourceReference(TextBlock.ForegroundProperty, "TextSecondary");
            tagline.SetResourceReference(TextBlock.ForegroundProperty, "TextTertiary");
        }
    }

    private void UpdateRoleAndLinkToggleVisuals(ClusterConfigDto cluster)
    {
        bool isServer = cluster.EffectiveIsServer();
        if (ClusterRoleServerBtn != null && ClusterRoleHostBtn != null)
        {
            StyleChoiceCard(ClusterRoleServerBtn, ClusterRoleServerBadge, ClusterRoleServerBadgeText, ClusterRoleServerTitle, ClusterRoleServerTagline, isServer);
            StyleChoiceCard(ClusterRoleHostBtn, ClusterRoleHostBadge, ClusterRoleHostBadgeText, ClusterRoleHostTitle, ClusterRoleHostTagline, !isServer);
        }

        if (ClusterContributeHostPanel != null)
            ClusterContributeHostPanel.Visibility = isServer ? Visibility.Collapsed : Visibility.Visible;
        if (ClusterServerPrimaryNote != null)
            ClusterServerPrimaryNote.Visibility = isServer ? Visibility.Visible : Visibility.Collapsed;

        if (ClusterRoleSummaryText != null)
        {
            ClusterRoleSummaryText.Text = isServer
                ? "MACHINE ROLE: SERVER (Main AI Server) — Always contributes primary GPU & RAM and dictates the unified model catalog for all paired Host PCs."
                : (cluster.ContributeHostHardware
                    ? "MACHINE ROLE: HOST (Contributing GPU & RAM)"
                    : "MACHINE ROLE: HOST (Consume Only — GPU Excluded)");
        }

        if (ClusterContributeHostBox != null)
        {
            ClusterContributeHostBox.IsChecked = cluster.ContributeHostHardware;
        }
        if (ClusterContributeStatusBadge != null && ClusterContributeStatusText != null)
        {
            bool contrib = cluster.ContributeHostHardware;
            ClusterContributeStatusText.Text = contrib ? "POOL ON" : "EXCLUDED";
            ClusterContributeStatusBadge.SetResourceReference(Border.BackgroundProperty, contrib ? "TintLocalBg" : "TintWarningBg");
            ClusterContributeStatusBadge.SetResourceReference(Border.BorderBrushProperty, contrib ? "SignalLocal" : "SignalWarning");
            ClusterContributeStatusText.SetResourceReference(TextBlock.ForegroundProperty, contrib ? "SignalLocal" : "SignalWarning");
        }
        if (ClusterContributeHintText != null)
        {
            ClusterContributeHintText.Text = cluster.ContributeHostHardware
                ? "ON — Pools THIS PC's GPU & RAM alongside the Main Server PC + contributing PCs with combined VRAM. Changes take effect immediately."
                : "OFF — Dashboard, Local Inference, and pool show ONLY the Main Server PC + dedicated cluster-only PCs (OfloNode). Your local Host PC GPU & RAM are strictly excluded.";
        }

        bool isEth = cluster.NetworkLinkMode == ClusterNetworkLinkMode.Ethernet;
        bool isWifi = cluster.NetworkLinkMode == ClusterNetworkLinkMode.Wifi;
        bool isLan = !isEth && !isWifi;
        if (ClusterLinkLanBtn != null && ClusterLinkEthBtn != null)
        {
            StyleChoiceCard(ClusterLinkLanBtn, ClusterLinkLanBadge, ClusterLinkLanBadgeText, ClusterLinkLanTitle, ClusterLinkLanTagline, isLan);
            StyleChoiceCard(ClusterLinkEthBtn, ClusterLinkEthBadge, ClusterLinkEthBadgeText, ClusterLinkEthTitle, ClusterLinkEthTagline, isEth);
        }
        if (ClusterLinkWifiBtn != null)
        {
            StyleChoiceCard(ClusterLinkWifiBtn, ClusterLinkWifiBadge, ClusterLinkWifiBadgeText, ClusterLinkWifiTitle, ClusterLinkWifiTagline, isWifi);
        }
    }

    private void RefreshClusterPairCard(OfloConfig cfg, ClusterConfigDto cluster)
    {
        bool isServer = cluster.EffectiveIsServer();
        bool isEth = cluster.NetworkLinkMode == ClusterNetworkLinkMode.Ethernet;
        bool isWifi = cluster.NetworkLinkMode == ClusterNetworkLinkMode.Wifi;

        if (ClusterPairHeaderText != null)
            ClusterPairHeaderText.Text = isEth
                ? "[ 3. CONNECT & PAIR — ETHERNET ]"
                : (isWifi ? "[ 3. CONNECT & PAIR — WI-FI ]" : "[ 3. CONNECT & PAIR — LAN ]");
        if (ClusterPairSubtitleText != null)
            ClusterPairSubtitleText.Text = isEth
                ? "Direct Ethernet-to-Ethernet cable (169.254.0.0/16) or wired Ethernet switch pairing. Keeps Wi-Fi free for internet."
                : (isWifi
                    ? "Wireless private RFC1918 Wi-Fi LAN pairing with 25s jitter-tolerant lease, lossless zstd deltas & bounded-async training."
                    : "Private RFC1918 LAN pairing across wired Ethernet & Wi-Fi (Hybrid wired 1F1B/DiLoCo + Wi-Fi async/offload).");
        if (ClusterPairModeBadgeText != null)
            ClusterPairModeBadgeText.Text = isEth ? "ETHERNET MODE" : (isWifi ? "WI-FI MODE" : "LAN MODE");

        if (ClusterServerPairPanel != null)
            ClusterServerPairPanel.Visibility = isServer ? Visibility.Visible : Visibility.Collapsed;
        if (ClusterHostPairPanel != null)
            ClusterHostPairPanel.Visibility = isServer ? Visibility.Collapsed : Visibility.Visible;

        if (ClusterLocalIpsLabel != null)
            ClusterLocalIpsLabel.Text = isEth
                ? "MAIN SERVER ETHERNET IPS"
                : (isWifi ? "MAIN SERVER WI-FI IPS" : "MAIN SERVER LAN IPS");

        var discoveryIfaces = LanAddressPolicy.GetDiscoveryInterfaces(
            ethernetOnly: isEth,
            includeWiredLinkLocal: isEth || cluster.TransportMode.AllowsWiredLinkLocal(),
            wifiOnly: isWifi);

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
                    ? "No active wired Ethernet NIC detected — plug in an Ethernet cable (direct PC-to-PC or switch)"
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
                if (!isServer
                    && ClusterCoordIpBox != null
                    && string.IsNullOrWhiteSpace(ClusterCoordIpBox.Text)
                    && cfg.LastKnownLanHost != null
                    && !string.IsNullOrWhiteSpace(cfg.LastKnownLanHost.Ip))
                {
                    ClusterCoordIpBox.Text = cfg.LastKnownLanHost.Ip;
                }
            }
        }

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
                ? "[ SCAN ETHERNET FOR MAIN SERVER ]"
                : (isWifi ? "[ SCAN WI-FI FOR MAIN SERVER ]" : "[ SCAN LAN FOR MAIN SERVER ]");
        if (ClusterScanHeaderText != null)
            ClusterScanHeaderText.Text = isEth
                ? "DISCOVER MAIN SERVER PC OVER ETHERNET (DIRECT CABLE 169.254.X.X OR SWITCH · UDP :11437)"
                : (isWifi
                    ? "DISCOVER MAIN SERVER PC OVER WI-FI LAN (PRIVATE RFC1918 · UDP :11437)"
                    : "DISCOVER MAIN SERVER PC ON LAN (UDP :11437)");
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
                    ? "Previous PIN claimed (single-use). Click [ GENERATE 6-DIGIT PIN ] to pair another PC."
                    : "Click [ GENERATE 6-DIGIT PIN ] to open a 5-minute single-use pairing window.";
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
            if (ClusterPinValueBox != null) ClusterPinValueBox.Text = "EXPIRED";
            if (ClusterPinCountdownText != null)
                ClusterPinCountdownText.Text = "PIN expired. Click [ GENERATE 6-DIGIT PIN ] to issue a new code.";
            return;
        }
        if (ClusterPinCountdownText != null)
            ClusterPinCountdownText.Text = $"EXPIRES IN {(int)rem.TotalMinutes:00}:{rem.Seconds:00} · SINGLE-USE · MAX 5 ATTEMPTS";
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
                Text = "No paired Cluster Host PCs recorded yet.",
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
                Content = "[ UNPAIR ]",
                Padding = new Thickness(7, 1, 7, 1),
                MinHeight = 20,
                FontSize = 9.5,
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
            bool isEth = (cfg.Cluster ?? ClusterConfigDto.Default).NetworkLinkMode == ClusterNetworkLinkMode.Ethernet;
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
        var cluster = cfg.Cluster ?? ClusterConfigDto.Default;
        bool isEth = cluster.NetworkLinkMode == ClusterNetworkLinkMode.Ethernet;
        bool allowLl = isEth || cluster.TransportMode.AllowsWiredLinkLocal();

        var hintIps = new List<string>();
        if (cfg.LanHost != null && !string.IsNullOrWhiteSpace(cfg.LanHost.Ip)) hintIps.Add(cfg.LanHost.Ip);
        if (cfg.LastKnownLanHost != null && !string.IsNullOrWhiteSpace(cfg.LastKnownLanHost.Ip)) hintIps.Add(cfg.LastKnownLanHost.Ip);
        if (ClusterCoordIpBox != null && !string.IsNullOrWhiteSpace(ClusterCoordIpBox.Text)) hintIps.Add(ClusterCoordIpBox.Text);

        ClusterScanBtn.IsEnabled = false;
        SetPairFeedback(
            isEth
                ? "Scanning physical wired Ethernet (ARP neighbors, direct cable & switch) for Main Server PC..."
                : "Scanning private LAN (UDP :11437 + ARP/HTTP :11435) for Main Server PCs...",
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
                    hintIps: hintIps);
            }
            else
            {
                using var ephemeral = new LanDiscoveryService();
                hosts = await ephemeral.ScanAsync(
                    TimeSpan.FromMilliseconds(2200),
                    CancellationToken.None,
                    allowWiredLinkLocal: allowLl,
                    ethernetOnly: isEth,
                    hintIps: hintIps);
            }

            RenderClusterDiscoveredServers(hosts);
            SetPairFeedback(
                hosts.Count > 0
                    ? $"Found {hosts.Count} Main Server PC(s) over {(isEth ? "Ethernet" : "LAN")}. Click one to fill its IP, enter the 6-digit PIN, and click [ CONNECT ]."
                    : (isEth
                        ? "No Main Server PC responded over Ethernet. Verify Oflo is running on the Main Server PC (CLUSTER -> SERVER -> ETHERNET) and enter its Ethernet IP below."
                        : "No Main Server PC responded on LAN. Enter your Main Server PC LAN IP manually below."),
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
                ClusterCoordIpBox.Text = h.LanIp;
                ClusterCoordPinBox.Focus();
                ClusterCoordPinBox.SelectAll();
                SetFeedback($"Selected Main Server PC {h.HostName} ({h.LanIp}). Enter its 6-digit PIN and click [ CONNECT ].", isError: false);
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

    private async void UnpairClusterHost_Click(object sender, RoutedEventArgs e)
    {
        if (_configStore == null) return;
        var cur = _configStore.Load();
        var oldHost = cur.LanHost;
        var sec = _configStore.LoadSecrets();
        string oldToken = (sec.PairedHostToken ?? "").Trim();
        var cluster = cur.Cluster ?? ClusterConfigDto.Default;
        bool allowDirect = cluster.NetworkLinkMode == ClusterNetworkLinkMode.Ethernet
            || cluster.TransportMode.AllowsWiredLinkLocal();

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
        var poller = App.Instance?.StatsPoller;
        if (poller != null)
        {
            poller.ReloadOfloConfig();
            poller.RequestSync(forceRefresh: true);
        }
        RefreshView();
        SetPairFeedback("Unpaired from Main Server PC. Scan or enter a Server IP + 6-digit PIN to reconnect.", isError: false);
        ConfigUpdated?.Invoke(updated);
    }

    private async void ClusterJoinNow_Click(object sender, RoutedEventArgs e)
    {
        if (_configStore == null || ClusterJoinNowBtn == null) return;
        var cur = _configStore.Load();
        var cluster = cur.Cluster ?? ClusterConfigDto.Default;
        bool isEth = cluster.NetworkLinkMode == ClusterNetworkLinkMode.Ethernet;
        bool allowDirect = isEth || cluster.TransportMode.AllowsWiredLinkLocal();

        LanAddressPolicy.ExtractIpAndOptionalPort(ClusterCoordIpBox.Text, out _, out int? parsedPort);
        int targetPort = parsedPort ?? 11435;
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
        SetPairFeedback($"Connecting to Main Server PC {normIp}:{targetPort}{(isEth ? " over Ethernet" : "")}...", isError: false);
        try
        {
            OfloControlClient? owned = null;
            try
            {
                var client = _controlClient ?? (owned = new OfloControlClient(_configStore));
                var apiRes = await client.ClaimPairAsync(
                    normIp,
                    pin,
                    Environment.MachineName,
                    targetPort,
                    persistToStore: true,
                    ct: CancellationToken.None,
                    allowEthernetDirectLinkLocal: allowDirect,
                    preserveClusterRole: true);
                if (!apiRes.Ok)
                {
                    SetPairFeedback($"Connect failed ({normIp}:{targetPort}): {apiRes.Error}", isError: true);
                    return;
                }

                ClusterCoordPinBox.Text = "";
                var updated = _configStore.Load();
                if (_daemonService != null)
                {
                    _ = Task.Run(() => _daemonService.EnsureClusterActiveAsync(updated));
                }

                var poller = App.Instance?.StatsPoller;
                if (poller != null)
                {
                    poller.ReloadOfloConfig();
                    try { await poller.NotifyHostContributionChangedAsync(updated); } catch { }
                    try { await poller.RequestSyncAsync(forceRefresh: true); } catch { }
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

    private void UpdateClusterTrainingSummaryPill(OfloConfig cfg, ClusterConfigDto cluster)
    {
        if (ClusterTrainingSummaryPill == null || ClusterTrainingSummaryPillText == null) return;
        var train = cluster.Training ?? ClusterTrainingConfigDto.Default;
        bool active = cfg.Role == OfloRole.Cluster && train.Enabled;
        ClusterTrainingSummaryPill.Visibility = active ? Visibility.Visible : Visibility.Collapsed;
        if (active)
        {
            string strat = train.ParallelismMode != ClusterParallelismMode.Auto
                ? train.ParallelismMode.ToDisplayLabel()
                : (train.SyncStrategy == ClusterTrainSyncStrategy.SyncDdpGloo ? "Sync DDP" : "DiLoCo");
            string strictNote = train.RequireCluster ? " · STRICT" : "";
            string hostNote = !cluster.EffectiveIsServer() && !cluster.ContributeHostHardware
                ? " · Host excl."
                : "";
            ClusterTrainingSummaryPillText.Text = $"TRAIN POOL: {strat} ({train.SyncEverySteps}st){strictNote}{hostNote}";
        }
    }

    private static void PushHostContributionAndRefreshPoller(OfloConfig saved)
    {
        var poller = App.Instance?.StatsPoller;
        if (poller == null) return;
        poller.ReloadOfloConfig();
        _ = Task.Run(async () =>
        {
            try
            {
                if (OfloConfigStore.IsClusterConsumerHost(saved))
                    await poller.NotifyHostContributionChangedAsync(saved).ConfigureAwait(false);
            }
            catch { }
            try
            {
                poller.RequestSync(forceRefresh: true);
            }
            catch { }
        });
    }

    private void ClusterRoleBtn_Click(object sender, RoutedEventArgs e)
    {
        if (_suppressUiEvents || _configStore == null || sender is not FrameworkElement fe || fe.Tag is not string tag) return;
        _nodeMode = string.Equals(tag, "Host", StringComparison.OrdinalIgnoreCase)
            ? ClusterMachineRole.Host
            : ClusterMachineRole.Server;
        _hasPendingLocalEdits = true;
        var saved = PersistCurrentClusterInputs();
        _hasPendingLocalEdits = false;
        if (saved != null)
        {
            _suppressUiEvents = true;
            try
            {
                UpdateRoleAndLinkToggleVisuals(saved.Cluster);
                UpdateClusterTrainingSummaryPill(saved, saved.Cluster);
                RefreshClusterPairCard(saved, saved.Cluster);
            }
            finally { _suppressUiEvents = false; }
            PushHostContributionAndRefreshPoller(saved);
            if (_daemonService != null)
                _ = Task.Run(() => _daemonService.EnsureClusterActiveAsync(saved));
            ConfigUpdated?.Invoke(saved);
            SetFeedback(
                _nodeMode == ClusterMachineRole.Server
                    ? "Cluster role set to SERVER (Main AI Server — dictates unified models & coordinates pool)."
                    : "Cluster role set to HOST (Workstation Host — syncs unified models & metrics from Main Server PC).",
                isError: false);
        }
    }

    private void ClusterContributeHost_Changed(object sender, RoutedEventArgs e)
    {
        if (_suppressUiEvents || _configStore == null || ClusterContributeHostBox == null) return;
        _contributeHostHardware = ClusterContributeHostBox.IsChecked != false;
        _hasPendingLocalEdits = true;
        var saved = PersistCurrentClusterInputs();
        _hasPendingLocalEdits = false;
        if (saved != null)
        {
            _suppressUiEvents = true;
            try
            {
                UpdateRoleAndLinkToggleVisuals(saved.Cluster);
                UpdateClusterTrainingSummaryPill(saved, saved.Cluster);
            }
            finally { _suppressUiEvents = false; }
            PushHostContributionAndRefreshPoller(saved);
            ConfigUpdated?.Invoke(saved);
            SetFeedback(
                _contributeHostHardware
                    ? "Host GPU & RAM contribution ON — pooling this PC with Main Server PC + contributing nodes immediately."
                    : "Host GPU & RAM contribution OFF — showing ONLY Main Server PC + cluster-only PCs immediately.",
                isError: false);
        }
    }

    private void ClusterNetworkLinkBtn_Click(object sender, RoutedEventArgs e)
    {
        if (_suppressUiEvents || _configStore == null || sender is not FrameworkElement fe || fe.Tag is not string tag) return;
        var targetLink = string.Equals(tag, "Ethernet", StringComparison.OrdinalIgnoreCase)
            ? ClusterNetworkLinkMode.Ethernet
            : (string.Equals(tag, "Wifi", StringComparison.OrdinalIgnoreCase)
                ? ClusterNetworkLinkMode.Wifi
                : ClusterNetworkLinkMode.Lan);
        var nextTransport = targetLink.ToTransportMode(ReadSelectedTransportMode());
        _suppressUiEvents = true;
        try
        {
            SelectTransportModeInCombo(nextTransport);
        }
        finally
        {
            _suppressUiEvents = false;
        }
        _hasPendingLocalEdits = true;
        RefreshLocalNicReadout(nextTransport);
        var saved = PersistCurrentClusterInputs();
        _hasPendingLocalEdits = false;
        if (saved != null)
        {
            _suppressUiEvents = true;
            try
            {
                UpdateRoleAndLinkToggleVisuals(saved.Cluster);
                RefreshClusterPairCard(saved, saved.Cluster);
            }
            finally { _suppressUiEvents = false; }
            ConfigUpdated?.Invoke(saved);
            SetFeedback($"Cluster link mode set to {targetLink.ToDisplayLabel()}.", isError: false);
        }
    }

    private void SelectTransportModeInCombo(ClusterTransportMode mode)
    {
        string targetTag = mode.ToString();
        for (int i = 0; i < TransportModeCombo.Items.Count; i++)
        {
            if (TransportModeCombo.Items[i] is ComboBoxItem item
                && string.Equals(item.Tag?.ToString(), targetTag, StringComparison.OrdinalIgnoreCase))
            {
                TransportModeCombo.SelectedIndex = i;
                return;
            }
        }
        if (TransportModeCombo.Items.Count > 0)
            TransportModeCombo.SelectedIndex = 0;
    }

    private ClusterTransportMode ReadSelectedTransportMode()
    {
        if (TransportModeCombo.SelectedItem is ComboBoxItem item
            && Enum.TryParse<ClusterTransportMode>(item.Tag?.ToString(), ignoreCase: true, out var parsed))
        {
            return parsed;
        }
        return ClusterTransportMode.Auto;
    }

    private string ReadSelectedDriveRoot()
    {
        if (ManualDriveCombo.SelectedItem is ComboBoxItem item && item.Tag is string root && !string.IsNullOrWhiteSpace(root))
            return root;
        return _knownDrives.FirstOrDefault()?.DriveRoot ?? "";
    }

    private void RefreshLocalNicReadout(ClusterTransportMode mode)
    {
        var ifaces = LanAddressPolicy.GetLocalClusterInterfaces();
        if (ifaces.Count == 0)
        {
            NicReadoutText.Text = "LOOPBACK ONLY (127.0.0.1)";
            NicReadoutText.SetResourceReference(TextBlock.ForegroundProperty, "SignalWarning");
            return;
        }

        var preferred = mode == ClusterTransportMode.WifiLan
            ? (ifaces.FirstOrDefault(i => i.LinkClass == ClusterLinkClass.Wifi && !i.IsLinkLocal) ?? ifaces[0])
            : ifaces[0];
        string linkTag = preferred.LinkClass == ClusterLinkClass.WiredEthernet
            ? (preferred.IsLinkLocal ? "DIRECT ETH" : "WIRED ETH")
            : "WI-FI";
        string speed = preferred.SpeedMbps >= 1000
            ? $"{preferred.SpeedMbps / 1000.0:0.#} Gbps"
            : (preferred.SpeedMbps > 0 ? $"{preferred.SpeedMbps} Mbps" : "LAN");
        NicReadoutText.Text = $"{linkTag} · {speed} · {preferred.Address}";
        NicReadoutText.ToolTip = $"{linkTag} · {preferred.NicName} ({speed}) · {preferred.Address}";
        NicReadoutText.SetResourceReference(
            TextBlock.ForegroundProperty,
            (preferred.LinkClass == ClusterLinkClass.WiredEthernet || mode == ClusterTransportMode.WifiLan) ? "SignalLocal" : "SignalWarning");

        TransportHintText.Text = mode switch
        {
            ClusterTransportMode.EthernetDirect =>
                "Direct Ethernet cable mode: permits RFC 3927 169.254.0.0/16 strictly on physical wired Ethernet NICs while Wi-Fi continues serving internet.",
            ClusterTransportMode.EthernetSwitch =>
                "Wired switch mode: binds cluster traffic exclusively to RFC1918 physical wired Ethernet interfaces (link-local 169.254.x.x disabled).",
            ClusterTransportMode.WifiLan =>
                "Wi-Fi LAN mode: pairs and trains over private RFC1918 Wi-Fi with 25s jitter-tolerant leases, lossless zstd delta compression, overlapped uploads & bounded-async (tau<=2). Public IPs & Tailscale are blocked.",
            ClusterTransportMode.MixedLan =>
                "Mixed LAN mode: wired PCs hold stationary 1F1B/DiLoCo core; Wi-Fi laptops join as bounded-async replicas & Tier-3 offload helpers without stalling wired GPUs.",
            _ =>
                "Auto binds both wired Ethernet (incl. 169.254.x.x Direct Cable) and Wi-Fi LAN simultaneously for Hierarchical Hybrid training. Tailscale & public IPs always return 403."
        };
    }

    private void PopulateLocalDrivesFallback(ClusterConfigDto cluster, long requiredModelBytes)
    {
        var drives = new List<StorageDriveProfileDto>();
        try
        {
            foreach (var d in DriveInfo.GetDrives())
            {
                if (!d.IsReady || d.DriveType != DriveType.Fixed) continue;
                drives.Add(new StorageDriveProfileDto
                {
                    DriveRoot = d.RootDirectory.FullName,
                    VolumeLabel = string.IsNullOrWhiteSpace(d.VolumeLabel) ? "Local Disk" : d.VolumeLabel,
                    BusType = StorageBusType.Unknown,
                    SeqReadMbps = 0,
                    TotalBytes = d.TotalSize,
                    FreeBytes = d.AvailableFreeSpace,
                    Provenance = "local-driveinfo"
                });
            }
        }
        catch { }

        if (_lastStatus?.LocalDrives is { Count: > 0 } daemonDrives)
            drives = daemonDrives;

        RenderDrives(drives, cluster.FastestDrivePolicy, _lastStatus?.DriveSelection, requiredModelBytes);
    }

    private void RenderDrives(
        List<StorageDriveProfileDto> drives,
        FastestDrivePolicyDto policy,
        DriveSelectionResultDto? daemonSelection,
        long requiredBytes)
    {
        _knownDrives = drives;
        var selection = daemonSelection ?? EvaluateLocalFastestDrive(drives, policy, requiredBytes);

        _suppressUiEvents = true;
        try
        {
            ManualDriveCombo.Items.Clear();
            int selectedIdx = 0;
            for (int i = 0; i < drives.Count; i++)
            {
                var d = drives[i];
                string speedStr = d.SeqReadMbps > 0 ? $" · {d.SeqReadMbps:0} MB/s" : "";
                string fastTag = d.IsSelectedFastest || string.Equals(d.DriveRoot, selection.SelectedDriveRoot, StringComparison.OrdinalIgnoreCase)
                    ? " [SELECTED]"
                    : "";
                var item = new ComboBoxItem
                {
                    Tag = d.DriveRoot,
                    Content = $"{d.DriveRoot} [{d.BusBadge}] {d.VolumeLabel}{speedStr} · {d.FreeGb:0.0} GB free{fastTag}"
                };
                ManualDriveCombo.Items.Add(item);
                if (!policy.IsAuto && string.Equals(d.DriveRoot, policy.DriveRoot, StringComparison.OrdinalIgnoreCase))
                    selectedIdx = i;
                else if (policy.IsAuto && string.Equals(d.DriveRoot, selection.SelectedDriveRoot, StringComparison.OrdinalIgnoreCase))
                    selectedIdx = i;
            }
            if (ManualDriveCombo.Items.Count > 0)
                ManualDriveCombo.SelectedIndex = selectedIdx;
        }
        finally
        {
            _suppressUiEvents = false;
        }

        if (!string.IsNullOrWhiteSpace(selection.SelectedDriveRoot))
        {
            DriveRoutingSummaryText.Text = policy.IsAuto
                ? $"Auto selected fastest eligible drive: {selection.SelectedDriveRoot} ({selection.AvailableBytes / (1024.0 * 1024.0 * 1024.0):0.0} GB free)."
                : $"Manual override pinned to drive: {selection.SelectedDriveRoot} ({selection.AvailableBytes / (1024.0 * 1024.0 * 1024.0):0.0} GB free).";
        }

        if (!string.IsNullOrWhiteSpace(selection.LowSpaceAdvisory))
        {
            DriveLowSpaceText.Text = selection.LowSpaceAdvisory;
            DriveLowSpaceBanner.Visibility = Visibility.Visible;
        }
        else
        {
            DriveLowSpaceBanner.Visibility = Visibility.Collapsed;
        }
    }

    private async Task EnsureActiveAndPollStatusAsync()
    {
        if (_configStore == null) return;
        var cfg = _configStore.Load();
        if (_daemonService != null && (cfg.Role == OfloRole.Cluster || cfg.Cluster?.Enabled == true))
        {
            try { await _daemonService.EnsureClusterActiveAsync(cfg); } catch { }
        }
        await PollLiveClusterStatusAsync();
    }

    private async Task PollLiveClusterStatusAsync()
    {
        if (_configStore == null) return;
        OfloControlClient? owned = null;
        try
        {
            var client = _controlClient ?? (owned = new OfloControlClient(_configStore));
            var res = await client.GetClusterStatusAsync(ct: CancellationToken.None);
            if (res.Ok && res.Data != null)
            {
                _lastStatus = res.Data;
                RenderLiveStatus(res.Data);
            }
            else
            {
                RenderOfflineStatus(res.Error);
            }
        }
        catch (Exception ex)
        {
            RenderOfflineStatus(ex.Message);
        }
        finally
        {
            owned?.Dispose();
        }
    }

    private void RenderOfflineStatus(string detail)
    {
        ClusterStatusPillText.Text = "STARTING...";
        ClusterStatusDot.SetResourceReference(System.Windows.Shapes.Shape.FillProperty, "AccentPrimary");
        ClusterStatusPill.SetResourceReference(Border.BorderBrushProperty, "AccentPrimary");
        RooflineBottleneckText.Text = string.IsNullOrWhiteSpace(detail)
            ? "Cluster daemon (:11438) starting automatically..."
            : $"Cluster daemon (:11438) reconnecting automatically ({detail}).";
        UpdateClusterErrorsBanner(null, !string.IsNullOrWhiteSpace(_daemonService?.LastError) ? _daemonService!.LastError : detail);
    }

    public void RenderLiveStatus(ClusterStatusSnapshot status)
    {
        _lastStatus = status;
        if (status.Active)
        {
            ClusterStatusPillText.Text = $"ACTIVE · EPOCH {status.ClusterEpoch}";
            ClusterStatusDot.SetResourceReference(System.Windows.Shapes.Shape.FillProperty, "SignalLocal");
            ClusterStatusPill.SetResourceReference(Border.BorderBrushProperty, "SignalLocal");
        }
        else if (status.DaemonOnline)
        {
            ClusterStatusPillText.Text = "READY";
            ClusterStatusDot.SetResourceReference(System.Windows.Shapes.Shape.FillProperty, "AccentPrimary");
            ClusterStatusPill.SetResourceReference(Border.BorderBrushProperty, "AccentPrimary");
        }
        else
        {
            ClusterStatusPillText.Text = "STANDBY";
            ClusterStatusDot.SetResourceReference(System.Windows.Shapes.Shape.FillProperty, "TextTertiary");
            ClusterStatusPill.SetResourceReference(Border.BorderBrushProperty, "BorderStrong");
        }

        string endpointsSummary = FormatBoundCoordinatorEndpoints(status.BoundCoordinatorEndpoints);
        string compactNic = ClusterTelemetryFormatter.FormatCompactNicBadge(status.BoundCoordinatorEndpoints);
        if (!string.IsNullOrEmpty(endpointsSummary))
        {
            NicReadoutText.Text = !string.IsNullOrEmpty(compactNic) ? compactNic : endpointsSummary;
            NicReadoutText.ToolTip = $"Bound Coordinator Endpoints ({status.BoundCoordinatorEndpoints!.Count}):\n{endpointsSummary}";
            if (BoundEndpointsBanner != null && BoundEndpointsText != null)
            {
                BoundEndpointsText.Text = $"BOUND COORDINATOR ENDPOINTS ({status.BoundCoordinatorEndpoints.Count}): {endpointsSummary}";
                BoundEndpointsBanner.Visibility = Visibility.Visible;
            }
        }
        else
        {
            if (BoundEndpointsBanner != null && BoundEndpointsText != null)
            {
                BoundEndpointsText.Text = "";
                BoundEndpointsBanner.Visibility = Visibility.Collapsed;
            }
            if (!string.IsNullOrWhiteSpace(status.ActiveNicIp))
            {
                string spd = status.ActiveLinkSpeedMbps >= 1000
                    ? $"{status.ActiveLinkSpeedMbps / 1000.0:0.#} Gbps"
                    : $"{status.ActiveLinkSpeedMbps} Mbps";
                NicReadoutText.Text = $"{status.ActiveNicName} ({spd}) · {status.ActiveNicIp}";
            }
        }

        var cfg = _configStore?.Load() ?? OfloConfig.Default;
        if (status.LocalDrives is { Count: > 0 })
            RenderDrives(status.LocalDrives, cfg.Cluster.FastestDrivePolicy, status.DriveSelection, cfg.ActiveModel?.SizeBytes ?? 0);

        RenderPeers(status.Peers ?? new List<ClusterPeerDto>());
        RenderWorkerLeasesPanel(status);
        RenderContributingPoolSummary(status.ContributingNodes, status.Peers);
        UpdateClusterErrorsBanner(status);

        var roof = status.ActivePlan?.Roofline;
        var tel = status.Telemetry;
        double predTps = tel?.PredictedTps > 0 ? tel.PredictedTps : (roof?.NetcodeAsyncTps ?? 0);
        double liveTps = tel?.LiveTps ?? 0;
        double alpha = tel?.EmaAcceptanceAlpha > 0 ? tel.EmaAcceptanceAlpha : (roof?.AcceptanceAlpha ?? 0);
        int dynK = tel?.CurrentK > 0 ? tel.CurrentK : (roof?.OptimalK ?? 0);
        double hitRate = tel?.PrespecHitRate > 0 ? tel.PrespecHitRate : (roof?.PrespecHitRateEst ?? 0);

        RooflinePredTpsText.Text = predTps > 0 ? $"{predTps:0.0} tok/s" : "-- tok/s";
        RooflineLiveTpsText.Text = liveTps > 0 ? $"{liveTps:0.0} tok/s" : "-- tok/s";
        RooflineAlphaKText.Text = alpha > 0 ? $"{alpha * 100:0}% / k={dynK}" : $"-- / k={dynK}";
        RooflineHitRateText.Text = hitRate > 0 ? $"{hitRate * 100:0}%" : "--%";

        if (!string.IsNullOrWhiteSpace(tel?.DegradedReason))
        {
            RooflineBottleneckText.Text = $"DEGRADED: {tel.DegradedReason}";
            RooflineBottleneckText.SetResourceReference(TextBlock.ForegroundProperty, "SignalDanger");
        }
        else if (!string.IsNullOrWhiteSpace(roof?.PrimaryBottleneck))
        {
            RooflineBottleneckText.Text = $"Bottleneck: {roof.PrimaryBottleneck} · 1-Tok Sync {roof.Sync1tokRpcTps:0.0} -> Netcode Async {roof.NetcodeAsyncTps:0.0} tok/s";
            RooflineBottleneckText.SetResourceReference(TextBlock.ForegroundProperty, "TextSecondary");
        }
    }

    public static string FormatBoundCoordinatorEndpoints(IReadOnlyList<BoundEndpointDto>? endpoints)
    {
        return ClusterTelemetryFormatter.FormatBoundEndpointsSummary(endpoints);
    }

    private static string ResolvePeerEffectiveLinkClass(ClusterPeerDto peer)
    {
        if (!string.IsNullOrWhiteSpace(peer.EffectiveLinkClass))
            return peer.EffectiveLinkClass!.Trim();
        return peer.LinkClass switch
        {
            ClusterLinkClass.WiredEthernet =>
                (peer.LanIp.StartsWith("169.254.", StringComparison.Ordinal)
                    || peer.LanIp.StartsWith("192.168.137.", StringComparison.Ordinal))
                    ? "ethernetDirect"
                    : "ethernetSwitch",
            ClusterLinkClass.Wifi => "lanWifi",
            ClusterLinkClass.Loopback => "loopback",
            _ => ""
        };
    }

    public static string FormatPeerCardHeadline(ClusterPeerDto peer)
    {
        if (peer == null) return "";
        string effLink = ResolvePeerEffectiveLinkClass(peer);
        string linkLabel = ClusterTelemetryFormatter.FormatLinkClassBadge(effLink);
        string linkBadge = !string.IsNullOrEmpty(linkLabel) ? $"[{linkLabel}]" : "[LAN]";
        string coordTag = peer.IsEffectiveCoordinator
            ? " [SERVER]"
            : (peer.IsHostNode
                ? (peer.ContributeHostHardware ? " [HOST · POOL ON]" : " [HOST · EXCLUDED]")
                : " [OFLONODE]");
        string coupling = ClusterTelemetryFormatter.FormatSyncCouplingBadge(peer.SyncCoupling, peer.AsyncReplica, peer.LastStalenessTau);
        string couplingTag = !string.IsNullOrEmpty(coupling) ? $" [{coupling}]" : "";
        return $"{linkBadge} {peer.HostName} ({peer.LanIp}){coordTag}{couplingTag}";
    }

    public static string FormatPeerCardDetail(ClusterPeerDto peer)
    {
        if (peer == null) return "";
        string effLink = ResolvePeerEffectiveLinkClass(peer);
        bool isWifi = ClusterTelemetryFormatter.IsWifiLinkClass(effLink) || peer.LinkClass == ClusterLinkClass.Wifi;
        int leaseTtl = peer.LeaseTtlSec is int explicitTtl && explicitTtl > 0
            ? explicitTtl
            : ClusterConfigDto.ResolveLeaseTtlForLink(effLink);
        string ttlClassLabel = isWifi ? "Wi-Fi" : "Wired";

        double effRtt = peer.LastRttMs is double rtt && double.IsFinite(rtt) && rtt >= 0
            ? rtt
            : (double.IsFinite(peer.RttMsP50) && peer.RttMsP50 >= 0 ? peer.RttMsP50 : 0);

        var parts = new List<string>(9)
        {
            string.Create(CultureInfo.InvariantCulture, $"VRAM {peer.EffectiveVramTotalMb / 1024.0:0.#} GB"),
            string.Create(CultureInfo.InvariantCulture, $"RAM {peer.RamTotalMb / 1024.0:0.#} GB")
        };
        if (!string.IsNullOrWhiteSpace(peer.CoordinatorRouteIp))
            parts.Add($"Route {peer.CoordinatorRouteIp.Trim()}");
        parts.Add(string.Create(CultureInfo.InvariantCulture, $"RTT {effRtt:0.#} ms"));
        parts.Add(string.Create(CultureInfo.InvariantCulture, $"{peer.GoodputMbps:0.#} Mbps"));
        parts.Add(peer.LeaseRemainingSec > 0
            ? $"Lease TTL {leaseTtl}s ({ttlClassLabel}, {peer.LeaseRemainingSec}s rem)"
            : $"Lease TTL {leaseTtl}s ({ttlClassLabel})");
        if (peer.DeltaCompressionRatio is double zstd && double.IsFinite(zstd) && zstd > 1.005)
            parts.Add(string.Create(CultureInfo.InvariantCulture, $"zstd {zstd:0.0}x"));
        if (!string.IsNullOrWhiteSpace(peer.SelectedModelDrive))
            parts.Add($"Drive {peer.SelectedModelDrive}");
        if (!string.IsNullOrWhiteSpace(peer.AutoReroutedReason))
            parts.Add($"Rerouted: {peer.AutoReroutedReason.Trim()}");

        return string.Join(" · ", parts);
    }

    private void RenderPeers(List<ClusterPeerDto> peers)
    {
        PeerListPanel.Children.Clear();
        PeerSummaryCountText.Text = $"{peers.Count} peer(s)";
        if (peers.Count == 0)
        {
            var empty = new TextBlock
            {
                Text = "No remote cluster peers joined yet. Pair a Worker PC or dedicated OfloNode PC on your private LAN.",
                TextWrapping = TextWrapping.Wrap,
                FontSize = 11
            };
            empty.SetResourceReference(StyleProperty, "TypeCallout");
            PeerListPanel.Children.Add(empty);
            return;
        }

        bool anyWifiBackbone = false;
        foreach (var peer in peers)
        {
            if (peer.ManualWifiOverride) anyWifiBackbone = true;

            var row = new Border
            {
                BorderThickness = new Thickness(1),
                CornerRadius = new CornerRadius(0),
                Padding = new Thickness(8, 6, 8, 6),
                Margin = new Thickness(0, 0, 0, 5)
            };
            row.SetResourceReference(Border.BackgroundProperty, "SurfaceCard");
            row.SetResourceReference(Border.BorderBrushProperty, peer.Healthy ? "BorderHairline" : "SignalDanger");

            var dock = new DockPanel();

            // Custom inline 3-way pixel-terminal role selector: [ AUTO | BACKBONE | ELASTIC ]
            string activeRoleKey = (peer.Role ?? "auto").Trim().ToLowerInvariant() switch
            {
                "backbone" => "backbone",
                "helper" or "elastichelper" => "helper",
                _ => "auto"
            };
            var capturedPeer = peer;
            var roleSelectorBorder = new Border
            {
                BorderThickness = new Thickness(1),
                CornerRadius = new CornerRadius(0),
                VerticalAlignment = VerticalAlignment.Center,
                Padding = new Thickness(1),
                IsEnabled = !peer.IsCoordinator,
                Opacity = peer.IsCoordinator ? 0.55 : 1.0
            };
            roleSelectorBorder.SetResourceReference(Border.BackgroundProperty, "SurfaceWindow");
            roleSelectorBorder.SetResourceReference(Border.BorderBrushProperty, "BorderStrong");

            var roleStack = new StackPanel { Orientation = Orientation.Horizontal };
            var roleSpecs = new (string Key, string Label)[]
            {
                ("auto", "AUTO"),
                ("backbone", "BACKBONE"),
                ("helper", "ELASTIC")
            };
            var roleButtons = new List<(string Key, Button Btn)>();

            void StyleRoleSegments(string selectedKey)
            {
                foreach (var (k, b) in roleButtons)
                {
                    bool isSel = string.Equals(k, selectedKey, StringComparison.OrdinalIgnoreCase);
                    b.SetResourceReference(Control.BackgroundProperty, isSel ? "TerminalInvertBg" : "SurfaceWindow");
                    b.SetResourceReference(Control.ForegroundProperty, isSel ? "TerminalInvertFg" : "TextSecondary");
                    b.FontWeight = isSel ? FontWeights.Bold : FontWeights.SemiBold;
                }
            }

            foreach (var (roleKey, roleLabel) in roleSpecs)
            {
                string capturedRoleKey = roleKey;
                var segBtn = new Button
                {
                    Content = roleLabel,
                    Padding = new Thickness(7, 3, 7, 3),
                    MinHeight = 22,
                    MinWidth = 0,
                    BorderThickness = new Thickness(0),
                    FontSize = 9.5,
                    Cursor = peer.IsCoordinator ? Cursors.Arrow : Cursors.Hand
                };
                segBtn.SetResourceReference(StyleProperty, "AppleSecondaryButton");
                segBtn.BorderThickness = new Thickness(0);
                segBtn.Padding = new Thickness(7, 3, 7, 3);
                segBtn.MinHeight = 22;
                segBtn.MinWidth = 0;
                segBtn.FontSize = 9.5;
                segBtn.Click += async (_, _) =>
                {
                    if (_suppressUiEvents || string.Equals(activeRoleKey, capturedRoleKey, StringComparison.OrdinalIgnoreCase))
                        return;
                    var decision = EvaluateWifiBackboneOverride(capturedPeer, capturedRoleKey, PromptWifiBackboneConfirm);
                    if (!decision.Allowed)
                    {
                        activeRoleKey = "helper";
                        StyleRoleSegments(activeRoleKey);
                        SetFeedback(decision.AdvisoryMessage, isError: false);
                        return;
                    }
                    activeRoleKey = capturedRoleKey;
                    StyleRoleSegments(activeRoleKey);
                    if (!string.IsNullOrWhiteSpace(decision.AdvisoryMessage))
                    {
                        WifiOverrideAdvisoryText.Text = decision.AdvisoryMessage;
                        WifiOverrideAdvisoryBanner.Visibility = Visibility.Visible;
                    }
                    await ApplyPeerRoleOverrideAsync(capturedPeer, capturedRoleKey, decision.ManualWifiOverride);
                };
                roleButtons.Add((capturedRoleKey, segBtn));
                roleStack.Children.Add(segBtn);
            }
            StyleRoleSegments(activeRoleKey);
            roleSelectorBorder.Child = roleStack;
            DockPanel.SetDock(roleSelectorBorder, Dock.Right);
            dock.Children.Add(roleSelectorBorder);

            var left = new StackPanel { Margin = new Thickness(0, 0, 10, 0) };
            bool isWifiPeer = peer.LinkClass == ClusterLinkClass.Wifi
                || ClusterTelemetryFormatter.IsWifiLinkClass(peer.EffectiveLinkClass);
            var headline = new TextBlock
            {
                Text = FormatPeerCardHeadline(peer),
                FontSize = 11.5,
                TextWrapping = TextWrapping.Wrap
            };
            headline.SetResourceReference(StyleProperty, "TypeHeadline");
            headline.SetResourceReference(
                TextBlock.ForegroundProperty,
                isWifiPeer ? "SignalWarning" : "TextPrimary");
            left.Children.Add(headline);

            var detail = new TextBlock
            {
                Text = FormatPeerCardDetail(peer),
                FontSize = 10,
                TextWrapping = TextWrapping.Wrap
            };
            detail.SetResourceReference(StyleProperty, "TypeCaption");
            left.Children.Add(detail);

            dock.Children.Add(left);
            row.Child = dock;
            PeerListPanel.Children.Add(row);
        }

        WifiOverrideAdvisoryBanner.Visibility = anyWifiBackbone ? Visibility.Visible : Visibility.Collapsed;
    }

    private void RenderContributingPoolSummary(
        List<ContributingGpuNodeDto>? contributingNodes,
        List<ClusterPeerDto>? peers)
    {
        if (ContributingPoolSummaryBanner == null || ContributingPoolSummaryText == null) return;
        if (contributingNodes is { Count: > 0 })
        {
            ContributingPoolSummaryBanner.Visibility = Visibility.Visible;
            ContributingPoolSummaryText.Text = $"CONTRIBUTING POOL: {LocalInferenceView.FormatContributingNodesSummary(contributingNodes, null)}";
            return;
        }
        if (peers is { Count: > 0 })
        {
            var active = peers.Where(p => p.IsContributingToPool).ToList();
            long totalVramMb = active.Sum(p => p.EffectiveVramTotalMb);
            int excludedCount = peers.Count - active.Count;
            string exclSuffix = excludedCount > 0 ? $" · {excludedCount} Host excluded" : "";
            ContributingPoolSummaryBanner.Visibility = Visibility.Visible;
            ContributingPoolSummaryText.Text = $"CONTRIBUTING POOL: {active.Count} active node(s) · {totalVramMb / 1024.0:0.0} GB VRAM{exclSuffix}";
            return;
        }
        ContributingPoolSummaryBanner.Visibility = Visibility.Collapsed;
    }

    private bool PromptWifiBackboneConfirm(ClusterPeerDto peer)
    {
        if (WifiBackboneConfirmationOverride != null)
            return WifiBackboneConfirmationOverride(peer);

        var result = MessageBox.Show(
            $"'{peer.HostName}' ({peer.LanIp}) is connected over WI-FI ({peer.RttMsP50:0.0} ms RTT).\n\n"
            + "Placing a Wi-Fi peer into the stationary Backbone adds Wi-Fi round-trip latency to every verification step and will trigger Backbone fail-open if this laptop sleeps or disconnects.\n\n"
            + "Promote this Wi-Fi peer to Backbone anyway (Halda will widen k* automatically)?",
            "Confirm Wi-Fi Backbone Override",
            MessageBoxButton.YesNo,
            MessageBoxImage.Warning);
        return result == MessageBoxResult.Yes;
    }

    private async Task ApplyPeerRoleOverrideAsync(ClusterPeerDto peer, string preferredRole, bool manualWifiOverride)
    {
        if (_configStore == null) return;
        var cur = _configStore.Load();
        var cluster = cur.Cluster ?? ClusterConfigDto.Default;
        var list = (cluster.PeerOverrides ?? new List<ClusterPeerOverrideDto>())
            .Where(o => !string.Equals(o.NodeId, peer.NodeId, StringComparison.OrdinalIgnoreCase))
            .ToList();
        list.Add(new ClusterPeerOverrideDto
        {
            NodeId = peer.NodeId,
            LanIp = peer.LanIp,
            PreferredRole = preferredRole,
            ManualWifiOverride = manualWifiOverride
        });
        var saved = _configStore.Save(cur with
        {
            Cluster = cluster with
            {
                AllowWifiBackboneOverride = cluster.AllowWifiBackboneOverride || manualWifiOverride,
                PeerOverrides = list
            }
        }, projectCompatFiles: false);
        ConfigUpdated?.Invoke(saved);

        if (_controlClient != null)
        {
            var res = await _controlClient.UpdateClusterPeerRoleAsync(
                new ClusterRoleUpdateRequest(peer.NodeId, peer.LanIp, preferredRole, manualWifiOverride));
            SetFeedback(
                res.Ok ? $"Updated peer '{peer.HostName}' role -> {preferredRole}." : $"Saved locally (daemon sync: {res.Error}).",
                isError: false);
        }
    }

    private void TransportModeCombo_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_suppressUiEvents || TransportModeCombo == null || NicReadoutText == null) return;
        _hasPendingLocalEdits = true;
        var mode = ReadSelectedTransportMode();
        RefreshLocalNicReadout(mode);
        var saved = PersistCurrentClusterInputs();
        _hasPendingLocalEdits = false;
        if (saved != null)
        {
            _suppressUiEvents = true;
            try
            {
                UpdateRoleAndLinkToggleVisuals(saved.Cluster);
                RefreshClusterPairCard(saved, saved.Cluster);
            }
            finally { _suppressUiEvents = false; }
            ConfigUpdated?.Invoke(saved);
        }
        SetFeedback($"Cluster transport mode set to {mode.ToDisplayLabel()}.", isError: false);
    }

    private void AutoToggle_Changed(object sender, RoutedEventArgs e)
    {
        if (_suppressUiEvents || AutoRolesBox == null) return;
        _hasPendingLocalEdits = true;
        var saved = PersistCurrentClusterInputs();
        _hasPendingLocalEdits = false;
        if (saved != null) ConfigUpdated?.Invoke(saved);
    }

    private void FastestDriveMode_Changed(object sender, RoutedEventArgs e)
    {
        if (_suppressUiEvents || AutoFastestDriveBox == null || ManualDriveCombo == null) return;
        bool isAuto = AutoFastestDriveBox.IsChecked != false;
        ManualDriveCombo.IsEnabled = !isAuto;
        _hasPendingLocalEdits = true;
        var saved = PersistCurrentClusterInputs();
        _hasPendingLocalEdits = false;
        if (saved != null)
        {
            RenderDrives(_knownDrives, saved.Cluster.FastestDrivePolicy, null, saved.ActiveModel?.SizeBytes ?? 0);
            ConfigUpdated?.Invoke(saved);
        }
    }

    private void ManualDriveCombo_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_suppressUiEvents || AutoFastestDriveBox == null || ManualDriveCombo == null || AutoFastestDriveBox.IsChecked != false) return;
        _hasPendingLocalEdits = true;
        var saved = PersistCurrentClusterInputs();
        _hasPendingLocalEdits = false;
        if (saved != null)
        {
            RenderDrives(_knownDrives, saved.Cluster.FastestDrivePolicy, null, saved.ActiveModel?.SizeBytes ?? 0);
            ConfigUpdated?.Invoke(saved);
        }
    }

    private async void RefreshCluster_Click(object sender, RoutedEventArgs e)
    {
        RefreshClusterBtn.IsEnabled = false;
        try
        {
            RefreshView();
            await EnsureActiveAndPollStatusAsync();
            SetFeedback("Refreshed LAN Cluster status, NICs, pairing state, and fastest-drive telemetry.", isError: false);
        }
        catch (Exception ex)
        {
            SetFeedback($"Refresh failed: {ex.Message}", isError: true);
        }
        finally
        {
            RefreshClusterBtn.IsEnabled = true;
        }
    }

    private async void RebalanceCluster_Click(object sender, RoutedEventArgs e)
    {
        if (_configStore == null) return;
        RebalanceClusterBtn.IsEnabled = false;
        SetFeedback("Recomputing Halda contiguous layer placement and rebalancing cluster pool...", isError: false);
        try
        {
            TryCommitPendingLocalChanges();
            var cfg = _configStore.Load();
            if (OfloConfigStore.IsClusterConsumerHost(cfg))
            {
                string pairedTok = (_configStore.LoadSecrets().PairedHostToken ?? "").Trim();
                if (cfg.LanHost == null || string.IsNullOrWhiteSpace(cfg.LanHost.Ip) || string.IsNullOrWhiteSpace(pairedTok))
                {
                    SetFeedback("Pair with your Main Server PC above first to rebalance the cluster pool.", isError: true);
                    return;
                }
            }

            if (_daemonService != null)
                await _daemonService.EnsureClusterActiveAsync(cfg);

            OfloControlClient? owned = null;
            try
            {
                var client = _controlClient ?? (owned = new OfloControlClient(_configStore));
                var res = await client.RebalanceClusterAsync();
                if (res.Ok && res.Data != null)
                {
                    if (res.Data.Status != null) RenderLiveStatus(res.Data.Status);
                    SetFeedback(string.IsNullOrWhiteSpace(res.Data.Message) ? "Cluster pool rebalanced." : res.Data.Message, isError: false);
                }
                else
                {
                    SetFeedback($"Rebalance failed: {res.Error}", isError: true);
                }
            }
            finally
            {
                owned?.Dispose();
            }
        }
        catch (Exception ex)
        {
            SetFeedback($"Rebalance failed: {ex.Message}", isError: true);
        }
        finally
        {
            RebalanceClusterBtn.IsEnabled = true;
        }
    }

    private void SetFeedback(string message, bool isError)
    {
        ClusterFeedbackText.Text = message;
        ClusterFeedbackText.SetResourceReference(TextBlock.ForegroundProperty, isError ? "SignalDanger" : "SignalLocal");
    }
}
