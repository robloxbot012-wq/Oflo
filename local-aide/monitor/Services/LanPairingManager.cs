using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Net;
using System.Net.Sockets;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Services;

public sealed record PairedClientRecord(
    [property: JsonPropertyName("id")] string Id,
    [property: JsonPropertyName("clientName")] string ClientName,
    [property: JsonPropertyName("remoteIp")] string RemoteIp,
    [property: JsonPropertyName("pairedAtUtc")] DateTimeOffset PairedAtUtc,
    [property: JsonPropertyName("lastSeenUtc")] DateTimeOffset LastSeenUtc
);

public sealed record ActivePinInfo(
    [property: JsonPropertyName("active")] bool Active,
    [property: JsonPropertyName("pin")] string Pin,
    [property: JsonPropertyName("expiresAtUtc")] DateTimeOffset? ExpiresAtUtc,
    [property: JsonPropertyName("remainingAttempts")] int RemainingAttempts,
    [property: JsonPropertyName("lanIps")] string[] LanIps
);

public enum PairClaimOutcome
{
    Success,
    ForbiddenIp,
    RateLimited,
    NoActivePin,
    PinExpired,
    InvalidPin,
    PinRevoked
}

public sealed record PairClaimResult(
    PairClaimOutcome Outcome,
    int HttpStatusCode,
    string HttpStatusText,
    string Error,
    PairClaimResponse? Response = null,
    PairedClientRecord? PairedClient = null,
    int? RetryAfterSeconds = null
);

/// <summary>
/// Manages Host-side LAN pairing PIN lifecycle, rate limiting, constant-time PIN and token validation,
/// DPAPI-backed 256-bit Bearer token issuance/rotation, and paired client inventory.
/// </summary>
public sealed class LanPairingManager
{
    public static readonly TimeSpan PinTtl = TimeSpan.FromMinutes(5);
    public const int MaxAttemptsPerIpPerWindow = 5;
    public static readonly TimeSpan RateLimitWindow = TimeSpan.FromSeconds(60);
    public const int MaxTotalFailedClaims = 5;

    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        WriteIndented = true,
        PropertyNameCaseInsensitive = true
    };

    private readonly object _gate = new();
    private readonly OfloConfigStore _configStore;
    private readonly string _pairedClientsPath;
    private readonly string _revokedClientsPath;
    private readonly Dictionary<string, Queue<DateTimeOffset>> _ipAttemptWindows = new(StringComparer.OrdinalIgnoreCase);
    private readonly HashSet<string> _revokedClientIps = new(StringComparer.OrdinalIgnoreCase);
    private List<PairedClientRecord> _pairedClients = new();

    private string? _activePin;
    private DateTimeOffset _pinExpiresAtUtc = DateTimeOffset.MinValue;
    private int _failedClaimCount;

    internal Func<DateTimeOffset>? UtcNowOverride { get; set; }

    public event Action? PairingStateChanged;

    public LanPairingManager(OfloConfigStore configStore)
    {
        _configStore = configStore ?? throw new ArgumentNullException(nameof(configStore));
        _pairedClientsPath = Path.Combine(configStore.StateDir, "paired-clients.json");
        _revokedClientsPath = Path.Combine(configStore.StateDir, "revoked-clients.json");
        _pairedClients = LoadPairedClientsFromDisk();
        foreach (var ip in LoadRevokedClientIpsFromDisk())
            _revokedClientIps.Add(ip);
    }

    private DateTimeOffset UtcNow() => UtcNowOverride?.Invoke() ?? DateTimeOffset.UtcNow;

    public bool IsPairingOpen
    {
        get
        {
            lock (_gate)
            {
                ExpirePinIfNeededUnsafe(UtcNow());
                return _activePin != null;
            }
        }
    }

    public ActivePinInfo GetActivePinInfo()
    {
        lock (_gate)
        {
            ExpirePinIfNeededUnsafe(UtcNow());
            string[] lanIps = GetLocalLanIps();
            if (_activePin == null)
            {
                return new ActivePinInfo(false, "", null, 0, lanIps);
            }
            return new ActivePinInfo(
                Active: true,
                Pin: _activePin,
                ExpiresAtUtc: _pinExpiresAtUtc,
                RemainingAttempts: Math.Max(0, MaxTotalFailedClaims - _failedClaimCount),
                LanIps: lanIps);
        }
    }

    public PairStartResponse StartPairing(int routerPort = 11434, int monitorPort = LanStatsServer.DefaultPort)
    {
        PairStartResponse response;
        lock (_gate)
        {
            int pinNumber = RandomNumberGenerator.GetInt32(0, 1_000_000);
            string pin = pinNumber.ToString("D6", CultureInfo.InvariantCulture);
            var expiresAt = UtcNow().Add(PinTtl);

            _activePin = pin;
            _pinExpiresAtUtc = expiresAt;
            _failedClaimCount = 0;

            var cfg = _configStore.Load();
            string hostName = !string.IsNullOrWhiteSpace(cfg.MachineName)
                ? cfg.MachineName.Trim()
                : Environment.MachineName;

            response = new PairStartResponse(
                Pin: pin,
                ExpiresAtUtc: expiresAt,
                LanIps: GetLocalLanIps(),
                HostName: hostName,
                MonitorPort: monitorPort > 0 ? monitorPort : LanStatsServer.DefaultPort,
                RouterPort: routerPort > 0 ? routerPort : 11434);
        }

        PairingStateChanged?.Invoke();
        return response;
    }

    public void CancelPairing()
    {
        bool changed;
        lock (_gate)
        {
            changed = _activePin != null;
            _activePin = null;
            _pinExpiresAtUtc = DateTimeOffset.MinValue;
            _failedClaimCount = 0;
        }
        if (changed)
            PairingStateChanged?.Invoke();
    }

    public PairClaimResult ClaimPin(
        IPAddress? remoteIp,
        string? submittedPin,
        string? clientName,
        int routerPort = 11434,
        int monitorPort = LanStatsServer.DefaultPort,
        bool allowEthernetDirectLinkLocal = false,
        bool peerOnPhysicalWiredNic = true)
    {
        if (remoteIp != null && remoteIp.IsIPv4MappedToIPv6)
            remoteIp = remoteIp.MapToIPv4();

        if (!LanAddressPolicy.IsTrustedClusterLanOrLoopback(remoteIp, allowEthernetDirectLinkLocal, peerOnPhysicalWiredNic))
        {
            return new PairClaimResult(
                PairClaimOutcome.ForbiddenIp,
                403,
                "403 Forbidden",
                allowEthernetDirectLinkLocal
                    ? "LAN-only pairing policy: remote address is outside private RFC1918 and physical wired Ethernet link-local (169.254.0.0/16) subnets."
                    : "LAN-only pairing policy: remote address is outside private RFC1918 subnets.");
        }

        string ipKey = remoteIp!.ToString();
        bool stateChanged = false;
        PairClaimResult result;

        lock (_gate)
        {
            var now = UtcNow();

            // Per-IP sliding window: max 5 attempts per 60 seconds -> HTTP 429
            if (!_ipAttemptWindows.TryGetValue(ipKey, out var attempts))
            {
                attempts = new Queue<DateTimeOffset>();
                _ipAttemptWindows[ipKey] = attempts;
            }
            var windowCutoff = now - RateLimitWindow;
            while (attempts.Count > 0 && attempts.Peek() <= windowCutoff)
            {
                attempts.Dequeue();
            }
            if (attempts.Count >= MaxAttemptsPerIpPerWindow)
            {
                int retryAfter = Math.Max(1, (int)Math.Ceiling((attempts.Peek().Add(RateLimitWindow) - now).TotalSeconds));
                return new PairClaimResult(
                    PairClaimOutcome.RateLimited,
                    429,
                    "429 Too Many Requests",
                    $"Too many pairing attempts from {ipKey}. Try again in {retryAfter}s.",
                    RetryAfterSeconds: retryAfter);
            }

            if (_activePin == null)
            {
                attempts.Enqueue(now);
                return new PairClaimResult(
                    PairClaimOutcome.NoActivePin,
                    401,
                    "401 Unauthorized",
                    "No active pairing PIN. Start pairing on the Host PC first.");
            }

            if (now >= _pinExpiresAtUtc)
            {
                attempts.Enqueue(now);
                _activePin = null;
                _pinExpiresAtUtc = DateTimeOffset.MinValue;
                _failedClaimCount = 0;
                stateChanged = true;
                result = new PairClaimResult(
                    PairClaimOutcome.PinExpired,
                    401,
                    "401 Unauthorized",
                    "Pairing PIN expired. Generate a new 6-digit PIN on the Host PC.");
            }
            else
            {
                string candidate = new string((submittedPin ?? "").Where(c => !char.IsWhiteSpace(c) && c != '-').ToArray());
                bool pinMatch = FixedTimeStringEquals(_activePin, candidate);
                if (!pinMatch)
                {
                    attempts.Enqueue(now);
                    _failedClaimCount++;
                    if (_failedClaimCount >= MaxTotalFailedClaims)
                    {
                        _activePin = null;
                        _pinExpiresAtUtc = DateTimeOffset.MinValue;
                        _failedClaimCount = 0;
                        stateChanged = true;
                        result = new PairClaimResult(
                            PairClaimOutcome.PinRevoked,
                            401,
                            "401 Unauthorized",
                            "Active pairing PIN revoked after 5 failed attempts.");
                    }
                    else
                    {
                        int remaining = MaxTotalFailedClaims - _failedClaimCount;
                        result = new PairClaimResult(
                            PairClaimOutcome.InvalidPin,
                            401,
                            "401 Unauthorized",
                            $"Invalid pairing PIN ({remaining} attempts remaining).");
                    }
                }
                else
                {
                    // Single-use burn immediately inside lock; valid claims clear rate-limit & revocation state for this IP
                    _activePin = null;
                    _pinExpiresAtUtc = DateTimeOffset.MinValue;
                    _failedClaimCount = 0;
                    _ipAttemptWindows.Remove(ipKey);
                    _revokedClientIps.Remove(ipKey);
                    SaveRevokedClientIpsUnsafe();
                    stateChanged = true;

                    // Issue 256-bit Bearer token via DPAPI-backed OfloConfigStore
                    string token = _configStore.EnsureHostAuthToken();
                    if (token.Length < 64)
                    {
                        token = _configStore.RotateHostAuthToken();
                    }

                    string normalizedClientName = string.IsNullOrWhiteSpace(clientName)
                        ? ipKey
                        : clientName.Trim();
                    if (normalizedClientName.Length > 80)
                        normalizedClientName = normalizedClientName[..80];

                    var record = UpsertPairedClientUnsafe(normalizedClientName, ipKey, now);
                    string hostLanIp = ResolveHostLanIpForClient(remoteIp);
                    var advertisedIps = GetLocalLanIps().ToList();
                    if (!string.IsNullOrWhiteSpace(hostLanIp)
                        && !advertisedIps.Any(ip => string.Equals(ip, hostLanIp, StringComparison.OrdinalIgnoreCase)))
                    {
                        advertisedIps.Insert(0, hostLanIp);
                    }
                    var cfg = _configStore.Load();

                    var claimResp = new PairClaimResponse(
                        Token: token,
                        HostName: string.IsNullOrWhiteSpace(cfg.MachineName) ? Environment.MachineName : cfg.MachineName,
                        LanIp: hostLanIp,
                        RouterPort: routerPort > 0 ? routerPort : 11434,
                        MonitorPort: monitorPort > 0 ? monitorPort : LanStatsServer.DefaultPort,
                        PairedAtUtc: now,
                        Config: cfg,
                        LanIps: advertisedIps.Count > 0 ? advertisedIps.ToArray() : null);

                    result = new PairClaimResult(
                        PairClaimOutcome.Success,
                        200,
                        "200 OK",
                        "",
                        Response: claimResp,
                        PairedClient: record);
                }
            }
        }

        if (stateChanged)
            PairingStateChanged?.Invoke();

        return result;
    }

    public string? GetExpectedHostToken()
    {
        var sec = _configStore.LoadSecrets();
        string tok = (sec.HostAuthToken ?? "").Trim();
        if (tok.Length >= 24) return tok;

        try
        {
            string gwPath = Path.Combine(_configStore.StateDir, "gateway-token.txt");
            if (File.Exists(gwPath))
            {
                string fileTok = File.ReadAllText(gwPath, Encoding.UTF8).Trim();
                if (fileTok.Length >= 24) return fileTok;
            }
        }
        catch { }
        return null;
    }

    public bool ValidateBearerToken(string? providedToken)
    {
        if (string.IsNullOrWhiteSpace(providedToken)) return false;
        string? expected = GetExpectedHostToken();
        if (string.IsNullOrWhiteSpace(expected)) return false;
        return FixedTimeStringEquals(providedToken.Trim(), expected);
    }

    public IReadOnlyList<PairedClientRecord> GetPairedClients()
    {
        lock (_gate)
        {
            return _pairedClients
                .OrderByDescending(c => c.LastSeenUtc)
                .ToList();
        }
    }

    public void TouchClientLastSeen(IPAddress? remoteIp)
    {
        if (remoteIp == null) return;
        if (remoteIp.IsIPv4MappedToIPv6) remoteIp = remoteIp.MapToIPv4();
        string ipStr = remoteIp.ToString();
        lock (_gate)
        {
            var now = UtcNow();
            bool updated = false;
            for (int i = 0; i < _pairedClients.Count; i++)
            {
                if (string.Equals(_pairedClients[i].RemoteIp, ipStr, StringComparison.OrdinalIgnoreCase))
                {
                    if ((now - _pairedClients[i].LastSeenUtc).TotalSeconds >= 30)
                    {
                        _pairedClients[i] = _pairedClients[i] with { LastSeenUtc = now };
                        updated = true;
                    }
                }
            }
            if (updated)
                SavePairedClientsUnsafe();
        }
    }

    public bool IsRemoteIpRevoked(IPAddress? remoteIp)
    {
        if (remoteIp == null) return false;
        if (remoteIp.IsIPv4MappedToIPv6) remoteIp = remoteIp.MapToIPv4();
        string ipStr = remoteIp.ToString();
        lock (_gate)
        {
            return _revokedClientIps.Contains(ipStr);
        }
    }

    public bool IsRemoteIpPaired(IPAddress? remoteIp)
    {
        if (remoteIp == null) return false;
        if (remoteIp.IsIPv4MappedToIPv6) remoteIp = remoteIp.MapToIPv4();
        string ipStr = remoteIp.ToString();
        lock (_gate)
        {
            return _pairedClients.Any(c => string.Equals(c.RemoteIp, ipStr, StringComparison.OrdinalIgnoreCase));
        }
    }

    /// <summary>
    /// Removes a specific paired client (called either when the remote Host/Client notifies
    /// POST /oflo/pair/unpair, or when the Server owner clicks [ UNPAIR ] on that client row).
    /// Marks the removed IP as revoked until that client completes a fresh PIN pairing.
    /// </summary>
    public int RemovePairedClient(string? remoteIp, string? clientName = null, string? clientId = null, bool markIpRevoked = true)
    {
        string cleanIp = (remoteIp ?? "").Trim();
        if (IPAddress.TryParse(cleanIp, out var parsedIp))
        {
            if (parsedIp.IsIPv4MappedToIPv6) parsedIp = parsedIp.MapToIPv4();
            cleanIp = parsedIp.ToString();
        }
        string cleanName = (clientName ?? "").Trim();
        string cleanId = (clientId ?? "").Trim();

        int removed;
        lock (_gate)
        {
            var matched = _pairedClients.Where(c =>
                (!string.IsNullOrEmpty(cleanId) && string.Equals(c.Id, cleanId, StringComparison.OrdinalIgnoreCase))
                || (!string.IsNullOrEmpty(cleanIp) && string.Equals(c.RemoteIp, cleanIp, StringComparison.OrdinalIgnoreCase))
                || (!string.IsNullOrEmpty(cleanName) && string.Equals(c.ClientName, cleanName, StringComparison.OrdinalIgnoreCase))
            ).ToList();

            removed = matched.Count;
            if (removed > 0)
            {
                foreach (var m in matched)
                {
                    _pairedClients.Remove(m);
                    if (markIpRevoked && !string.IsNullOrWhiteSpace(m.RemoteIp))
                        _revokedClientIps.Add(m.RemoteIp.Trim());
                }
                SavePairedClientsUnsafe();
            }
            if (markIpRevoked && !string.IsNullOrEmpty(cleanIp) && !string.Equals(cleanIp, "127.0.0.1", StringComparison.Ordinal))
            {
                _revokedClientIps.Add(cleanIp);
            }
            if (markIpRevoked)
                SaveRevokedClientIpsUnsafe();
        }

        if (removed > 0)
            PairingStateChanged?.Invoke();

        return removed;
    }

    /// <summary>
    /// Rotates the Host 256-bit Bearer token via DPAPI OfloConfigStore, revokes any active PIN,
    /// and clears all paired client records.
    /// </summary>
    public int RevokeAllClients()
    {
        int revokedCount;
        lock (_gate)
        {
            revokedCount = _pairedClients.Count;
            foreach (var c in _pairedClients)
            {
                if (!string.IsNullOrWhiteSpace(c.RemoteIp))
                    _revokedClientIps.Add(c.RemoteIp.Trim());
            }
            _pairedClients.Clear();
            _activePin = null;
            _pinExpiresAtUtc = DateTimeOffset.MinValue;
            _failedClaimCount = 0;
            _configStore.RotateHostAuthToken();
            SavePairedClientsUnsafe();
            SaveRevokedClientIpsUnsafe();
        }

        PairingStateChanged?.Invoke();
        return revokedCount;
    }

    private void ExpirePinIfNeededUnsafe(DateTimeOffset now)
    {
        if (_activePin != null && now >= _pinExpiresAtUtc)
        {
            _activePin = null;
            _pinExpiresAtUtc = DateTimeOffset.MinValue;
            _failedClaimCount = 0;
        }
    }

    private PairedClientRecord UpsertPairedClientUnsafe(string clientName, string remoteIp, DateTimeOffset now)
    {
        int existingIdx = _pairedClients.FindIndex(c =>
            string.Equals(c.RemoteIp, remoteIp, StringComparison.OrdinalIgnoreCase) &&
            string.Equals(c.ClientName, clientName, StringComparison.OrdinalIgnoreCase));

        PairedClientRecord record;
        if (existingIdx >= 0)
        {
            record = _pairedClients[existingIdx] with
            {
                PairedAtUtc = now,
                LastSeenUtc = now
            };
            _pairedClients[existingIdx] = record;
        }
        else
        {
            record = new PairedClientRecord(
                Id: Guid.NewGuid().ToString("N")[..12],
                ClientName: clientName,
                RemoteIp: remoteIp,
                PairedAtUtc: now,
                LastSeenUtc: now);
            _pairedClients.Add(record);
        }

        SavePairedClientsUnsafe();
        return record;
    }

    private static bool IsValidPairedClientsJson(string raw)
    {
        if (string.IsNullOrWhiteSpace(raw)) return false;
        try
        {
            return JsonSerializer.Deserialize<List<PairedClientRecord>>(raw, JsonOpts) != null;
        }
        catch
        {
            return false;
        }
    }

    private List<PairedClientRecord> LoadPairedClientsFromDisk()
    {
        try
        {
            if (AtomicFileStore.TryReadTextWithRecovery(
                    _pairedClientsPath,
                    IsValidPairedClientsJson,
                    out string? raw,
                    out bool recoveredFromBackup,
                    out string? err)
                && !string.IsNullOrWhiteSpace(raw))
            {
                if (recoveredFromBackup)
                    Trace.WriteLine($"[LanPairingManager] Recovered paired-clients.json from .bak ({_pairedClientsPath}).");

                var parsed = JsonSerializer.Deserialize<List<PairedClientRecord>>(raw, JsonOpts);
                if (parsed != null) return parsed;
            }
            else if (!string.IsNullOrWhiteSpace(err))
            {
                Trace.WriteLine($"[LanPairingManager] LoadPairedClients failed ({_pairedClientsPath}): {err}");
            }
        }
        catch (Exception ex)
        {
            Trace.WriteLine($"[LanPairingManager] LoadPairedClients unexpected error: {ex.GetType().Name}: {ex.Message}");
        }
        return new List<PairedClientRecord>();
    }

    private void SavePairedClientsUnsafe()
    {
        try
        {
            string json = JsonSerializer.Serialize(_pairedClients, JsonOpts);
            AtomicFileStore.WriteTextAtomic(_pairedClientsPath, json, IsValidPairedClientsJson);
        }
        catch (Exception ex)
        {
            Trace.WriteLine($"[LanPairingManager] SavePairedClients failed ({_pairedClientsPath}): {ex.GetType().Name}: {ex.Message}");
        }
    }

    private static bool IsValidRevokedClientsJson(string raw)
    {
        if (string.IsNullOrWhiteSpace(raw)) return false;
        try
        {
            return JsonSerializer.Deserialize<List<string>>(raw, JsonOpts) != null;
        }
        catch
        {
            return false;
        }
    }

    private List<string> LoadRevokedClientIpsFromDisk()
    {
        try
        {
            if (AtomicFileStore.TryReadTextWithRecovery(
                    _revokedClientsPath,
                    IsValidRevokedClientsJson,
                    out string? raw,
                    out _,
                    out _)
                && !string.IsNullOrWhiteSpace(raw))
            {
                var parsed = JsonSerializer.Deserialize<List<string>>(raw, JsonOpts);
                if (parsed != null)
                {
                    return parsed
                        .Where(ip => !string.IsNullOrWhiteSpace(ip))
                        .Select(ip => ip.Trim())
                        .Distinct(StringComparer.OrdinalIgnoreCase)
                        .ToList();
                }
            }
        }
        catch (Exception ex)
        {
            Trace.WriteLine($"[LanPairingManager] LoadRevokedClients failed ({_revokedClientsPath}): {ex.GetType().Name}: {ex.Message}");
        }
        return new List<string>();
    }

    private void SaveRevokedClientIpsUnsafe()
    {
        try
        {
            var list = _revokedClientIps.OrderBy(ip => ip, StringComparer.OrdinalIgnoreCase).ToList();
            string json = JsonSerializer.Serialize(list, JsonOpts);
            AtomicFileStore.WriteTextAtomic(_revokedClientsPath, json, IsValidRevokedClientsJson);
        }
        catch (Exception ex)
        {
            Trace.WriteLine($"[LanPairingManager] SaveRevokedClients failed ({_revokedClientsPath}): {ex.GetType().Name}: {ex.Message}");
        }
    }

    private static bool FixedTimeStringEquals(string a, string b)
    {
        byte[] aBytes = Encoding.UTF8.GetBytes(a);
        byte[] bBytes = Encoding.UTF8.GetBytes(b);
        return aBytes.Length == bBytes.Length && CryptographicOperations.FixedTimeEquals(aBytes, bBytes);
    }

    private string[] GetLocalLanIps()
    {
        var cfg = _configStore.Load();
        var (allowLl, ethOnly, wifiOnly) = LanDiscoveryService.ResolveLinkPolicy(cfg);
        var ifaces = LanAddressPolicy.GetDiscoveryInterfaces(ethOnly, allowLl, wifiOnly);
        if (ifaces.Count == 0 && !ethOnly && !wifiOnly)
        {
            return LanAddressPolicy.GetLocalRfc1918Interfaces()
                .Select(x => x.Address.ToString())
                .Distinct(StringComparer.OrdinalIgnoreCase)
                .ToArray();
        }
        return ifaces
            .Select(x => x.Address.ToString())
            .Distinct(StringComparer.OrdinalIgnoreCase)
            .ToArray();
    }

    private string ResolveHostLanIpForClient(IPAddress clientIp)
    {
        if (LanAddressPolicy.IsLoopback(clientIp))
        {
            var lanIps = GetLocalLanIps();
            return lanIps.Length > 0 ? lanIps[0] : "127.0.0.1";
        }

        var cfg = _configStore.Load();
        var (cfgAllowLl, ethOnly, wifiOnly) = LanDiscoveryService.ResolveLinkPolicy(cfg);
        bool allowLl = !wifiOnly && (LanAddressPolicy.IsApipaLinkLocal(clientIp) || cfgAllowLl);
        string matched = LanDiscoveryService.SelectMatchingLocalLanIp(
            clientIp,
            allowWiredLinkLocal: allowLl,
            ethernetOnly: ethOnly,
            wifiOnly: wifiOnly);
        return string.IsNullOrWhiteSpace(matched) ? "127.0.0.1" : matched;
    }
}
