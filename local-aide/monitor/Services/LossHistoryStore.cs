using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Threading;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Services;

public sealed class SavedLossSession
{
    [JsonPropertyName("sessionId")] public string SessionId { get; set; } = "";
    [JsonPropertyName("baseModelDigest")] public string BaseModelDigest { get; set; } = "";
    [JsonPropertyName("startedUtc")] public string StartedUtc { get; set; } = "";
    [JsonPropertyName("updatedUtc")] public string UpdatedUtc { get; set; } = "";
    [JsonPropertyName("version")] public string Version { get; set; } = "";
    [JsonPropertyName("loraConfig")] public string LoraConfig { get; set; } = "";
    [JsonPropertyName("round")] public int Round { get; set; }
    [JsonPropertyName("elapsedSec")] public int ElapsedSec { get; set; }
    [JsonPropertyName("promoted")] public bool Promoted { get; set; }
    [JsonPropertyName("aaScore")] public double? AaScore { get; set; }
    [JsonPropertyName("evalSchemaVersion")] public int EvalSchemaVersion { get; set; }
    [JsonPropertyName("aaBaseScore")] public double? AaBaseScore { get; set; }
    [JsonPropertyName("trainLosses")] public List<double> TrainLosses { get; set; } = new();
    [JsonPropertyName("testLosses")] public List<double> TestLosses { get; set; } = new();
    [JsonPropertyName("testStepIndices")] public List<int> TestStepIndices { get; set; } = new();
    [JsonPropertyName("fitTimeline")] public List<FitTimelinePointModel> FitTimeline { get; set; } = new();
}

public sealed class SavedLossHistory
{
    [JsonPropertyName("schemaVersion")] public int SchemaVersion { get; set; } = 1;
    [JsonPropertyName("updatedUtc")] public string UpdatedUtc { get; set; } = "";
    [JsonPropertyName("resetUtc")] public string ResetUtc { get; set; } = "";
    [JsonPropertyName("sessions")] public List<SavedLossSession> Sessions { get; set; } = new();
}

public sealed class CombinedTestPoint
{
    public int GlobalIndex { get; init; }
    public double Loss { get; init; }
    public string SessionLabel { get; init; } = "";
    public int SessionIndex { get; init; }
    public int EvalIndexInSession { get; init; }
}

public sealed class SessionBoundaryMarker
{
    public int GlobalIndex { get; init; }
    public string Label { get; init; } = "";
    public bool Promoted { get; init; }
    public double? AaScore { get; init; }
    public int EvalSchemaVersion { get; init; }
    public double? AaBaseScore { get; init; }
    public bool IsLegacyAaScale => AaScore.HasValue && EvalSchemaVersion < LossHistoryStore.CurrentAaSchemaVersion;
    public double? UnifiedAaScore => (!IsLegacyAaScale) ? AaScore : null;
    public int Round { get; init; }
    public int ElapsedSec { get; init; }
    public string DurationText { get; init; } = "—";
    public int TrainSteps { get; init; }
    public double? StartTrainLoss { get; init; }
    public double? EndTrainLoss { get; init; }
    public int TestEvals { get; init; }
    public double? StartTestLoss { get; init; }
    public double? BestTestLoss { get; init; }
    public double? EndTestLoss { get; init; }
}

public sealed class FitRegionSegment
{
    public int GlobalStartStep { get; init; }
    public int GlobalEndStep { get; init; }
    public string State { get; init; } = "warming_up";
    public string? Subtype { get; init; }
    public double Confidence { get; init; }
    public bool IsPartial { get; init; }
    public int Round { get; init; }
}

public sealed class CorrectionMarker
{
    public int GlobalIndex { get; init; }
    public int Round { get; init; }
    public string Label { get; init; } = "";
    public string Kind { get; init; } = "";
}

public sealed class FitDiagnosis
{
    public string Status { get; init; } = "Waiting for data";
    public string Severity { get; init; } = "neutral"; // healthy | warn | danger | info | neutral
    public string Explanation { get; init; } = "Run training to collect training and testing loss curves.";
    public string StateKey { get; init; } = "warming_up";
    public double? Confidence { get; init; }
    public bool IsAuthoritative { get; init; }
    public double? LatestTrainRaw { get; init; }
    public double? LatestTrainSmoothed { get; init; }
    public double? StartTrainSmoothed { get; init; }
    public double? LatestTestLoss { get; init; }
    public double? StartTestLoss { get; init; }
    public double? BestTestLoss { get; init; }
    public int BestTestGlobalStep { get; init; }
    public double? GapTestMinusTrain { get; init; }
    public int TotalTrainSteps { get; init; }
    public int TotalTestEvals { get; init; }
    public int SessionCount { get; init; }
}

public sealed class CombinedLossSeries
{
    public List<double> RawTrainLosses { get; init; } = new();
    public List<double> SmoothedTrainLosses { get; init; } = new();
    public List<CombinedTestPoint> TestPoints { get; init; } = new();
    public List<SessionBoundaryMarker> SessionBoundaries { get; init; } = new();
    public List<string> StepSessionLabels { get; init; } = new();
    public List<FitRegionSegment> FitRegions { get; init; } = new();
    public List<CorrectionMarker> CorrectionMarkers { get; init; } = new();
    public FitDiagnosis Diagnosis { get; init; } = new();
}

public sealed class LossHistoryStore
{
    public const int CurrentAaSchemaVersion = 2;
    private static readonly DateTimeOffset AaV2CutoffUtc = new(2026, 12, 19, 7, 30, 0, TimeSpan.Zero);
    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        WriteIndented = true,
        PropertyNameCaseInsensitive = true
    };
    private static readonly UTF8Encoding Utf8NoBom = new(encoderShouldEmitUTF8Identifier: false);

    private readonly object _lock = new();
    private readonly string _storagePath;
    private SavedLossHistory _history = new();

    public string StoragePath => _storagePath;

    internal LossHistoryStore(string storagePath)
    {
        _storagePath = storagePath;
        LoadFromDisk();
    }

    public LossHistoryStore(bool isServerHost, string? trainingDirOverride = null)
    {
        if (isServerHost)
        {
            string resolvedTrainingDir = ResolveLossHistoryTrainingDir(trainingDirOverride);
            if (!string.IsNullOrWhiteSpace(resolvedTrainingDir) && Directory.Exists(resolvedTrainingDir))
            {
                _storagePath = Path.Combine(resolvedTrainingDir, "state", "loss-history.json");
            }
            else if (Directory.Exists(@"A:\qwen4-lora"))
            {
                _storagePath = @"A:\qwen4-lora\state\loss-history.json";
            }
            else
            {
                _storagePath = Path.Combine(
                    Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
                    "local-aide", "state", "loss-history.json");
            }
        }
        else
        {
            _storagePath = Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
                "local-aide", "state", "loss-history.json");
        }
        LoadFromDisk();
    }

    private static string ResolveLossHistoryTrainingDir(string? trainingDirOverride)
    {
        if (!string.IsNullOrWhiteSpace(trainingDirOverride))
            return trainingDirOverride.Trim();
        try
        {
            string stateDir = Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
                "local-aide", "state");
            var store = new OfloConfigStore(stateDir);
            string cfgTrainingDir = store.ResolveTrainingDir(store.Load());
            if (!string.IsNullOrWhiteSpace(cfgTrainingDir) && Directory.Exists(cfgTrainingDir))
                return cfgTrainingDir;
        }
        catch { }
        string? env = Environment.GetEnvironmentVariable("OFLO_TRAINING_DIR")
                   ?? Environment.GetEnvironmentVariable("LOCAL_AIDE_TRAINING_DIR");
        return !string.IsNullOrWhiteSpace(env) ? env.Trim() : "";
    }

    public SavedLossHistory GetSnapshot()
    {
        lock (_lock)
        {
            var json = JsonSerializer.Serialize(_history);
            return JsonSerializer.Deserialize<SavedLossHistory>(json) ?? new SavedLossHistory();
        }
    }

    private static bool TryParseUtc(string? raw, out DateTimeOffset dto)
    {
        dto = default;
        if (string.IsNullOrWhiteSpace(raw)) return false;
        return DateTimeOffset.TryParse(
            raw.Trim(),
            System.Globalization.CultureInfo.InvariantCulture,
            System.Globalization.DateTimeStyles.AssumeUniversal | System.Globalization.DateTimeStyles.AdjustToUniversal,
            out dto);
    }

    private static bool IsAtOrBeforeReset(string? primaryUtc, string? fallbackUtc, string? resetUtc)
    {
        if (!TryParseUtc(resetUtc, out var resetDto)) return false;
        if (TryParseUtc(primaryUtc, out var pDto)) return pDto <= resetDto;
        if (TryParseUtc(fallbackUtc, out var fDto)) return fDto <= resetDto;
        return false;
    }

    public SavedLossHistory Reset(DateTimeOffset? resetAtUtc = null)
    {
        lock (_lock)
        {
            var ts = (resetAtUtc ?? DateTimeOffset.UtcNow).ToUniversalTime().ToString("o");
            _history.Sessions.Clear();
            _history.ResetUtc = ts;
            _history.UpdatedUtc = ts;
            SaveToDisk();
            var json = JsonSerializer.Serialize(_history);
            return JsonSerializer.Deserialize<SavedLossHistory>(json) ?? new SavedLossHistory { ResetUtc = ts, UpdatedUtc = ts };
        }
    }

    public static int ParseVersionNumber(string? ver)
    {
        if (string.IsNullOrWhiteSpace(ver)) return -1;
        string s = ver.Trim();
        if (s.Length < 2 || (s[0] != 'v' && s[0] != 'V')) return -1;
        int end = 1;
        while (end < s.Length && char.IsDigit(s[end])) end++;
        if (end == 1) return -1;
        if (end < s.Length && s[end] != '-' && s[end] != '_' && s[end] != ' ')
            return -1;
        return int.TryParse(
            s.AsSpan(1, end - 1),
            System.Globalization.NumberStyles.None,
            System.Globalization.CultureInfo.InvariantCulture,
            out int num) && num >= 0
            ? num
            : -1;
    }

    public static string ChooseMonotonicVersion(string? existingVer, string? incomingVer)
    {
        string ex = (existingVer ?? "").Trim();
        string inc = (incomingVer ?? "").Trim();
        int exNum = ParseVersionNumber(ex);
        int incNum = ParseVersionNumber(inc);

        if (exNum >= 0)
        {
            if (incNum > exNum) return inc;
            return ex;
        }

        if (incNum >= 0) return inc;

        bool incIsPlaceholder = string.IsNullOrWhiteSpace(inc)
            || string.Equals(inc, "run", StringComparison.OrdinalIgnoreCase);
        bool exIsPlaceholder = string.IsNullOrWhiteSpace(ex)
            || string.Equals(ex, "run", StringComparison.OrdinalIgnoreCase);

        if (!incIsPlaceholder) return inc;
        if (!exIsPlaceholder) return ex;
        return !string.IsNullOrWhiteSpace(ex) ? ex : (!string.IsNullOrWhiteSpace(inc) ? inc : "run");
    }

    private static string ResolveIncomingVersion(TrainingStatus ts)
    {
        string best = "";
        void Consider(string? candidate)
        {
            if (string.IsNullOrWhiteSpace(candidate)) return;
            string trimmed = candidate.Trim();
            best = string.IsNullOrEmpty(best) ? trimmed : ChooseMonotonicVersion(best, trimmed);
        }

        Consider(ts.CandidateVersion);
        Consider(ts.AdapterVersion);
        if (ts.HighestVersionNum > 0)
            Consider($"v{ts.HighestVersionNum}");
        Consider(ts.ActiveVersion);

        return string.IsNullOrWhiteSpace(best) ? "run" : best;
    }

    internal static int CompareSessionsChronologically(SavedLossSession? a, SavedLossSession? b)
    {
        if (ReferenceEquals(a, b)) return 0;
        if (a == null) return -1;
        if (b == null) return 1;

        bool hasA = TryParseUtc(a.StartedUtc, out var dtoA);
        bool hasB = TryParseUtc(b.StartedUtc, out var dtoB);
        int cmp;
        if (hasA && hasB)
            cmp = dtoA.CompareTo(dtoB);
        else
            cmp = string.CompareOrdinal(a.StartedUtc ?? "", b.StartedUtc ?? "");

        if (cmp != 0) return cmp;

        int verA = ParseVersionNumber(a.Version);
        int verB = ParseVersionNumber(b.Version);
        cmp = verA.CompareTo(verB);
        if (cmp != 0) return cmp;

        cmp = a.Round.CompareTo(b.Round);
        if (cmp != 0) return cmp;

        return string.CompareOrdinal(a.SessionId ?? "", b.SessionId ?? "");
    }

    public bool IngestTrainingStatus(TrainingStatus? ts)
    {
        if (ts == null) return false;
        var train = SanitizeDoubles(ts.LossHistory);
        var test = SanitizeDoubles(ts.TestingLossHistory);
        if (test.Count == 0 && ts.EvalLossHistory != null && ts.EvalLossHistory.Count > 0)
            test = SanitizeDoubles(ts.EvalLossHistory);
        if (test.Count == 0)
        {
            double? scalarEval = (ts.EvalLoss.HasValue && double.IsFinite(ts.EvalLoss.Value) && ts.EvalLoss.Value > 0 && ts.EvalLoss.Value < 1000)
                ? ts.EvalLoss.Value
                : ((ts.TestingLoss.HasValue && double.IsFinite(ts.TestingLoss.Value) && ts.TestingLoss.Value > 0 && ts.TestingLoss.Value < 1000)
                    ? ts.TestingLoss.Value
                    : null);
            if (scalarEval.HasValue)
                test = new List<double> { Math.Round(scalarEval.Value, 5) };
        }

        // Drop ghost snapshots (round 0 with zero recorded train losses)
        if (ts.Round == 0 && train.Count == 0) return false;
        if (train.Count == 0 && test.Count == 0) return false;

        var testSteps = NormalizeStepIndices(ts.TestingLossStepIndices, test.Count, train.Count);
        string started = (ts.StartedUtc ?? "").Trim();
        string updated = (ts.UpdatedUtc ?? "").Trim();
        string explicitSessionId = (ts.TrainingSessionId ?? "").Trim();
        string baseModelDigest = (ts.BaseModelDigest ?? "").Trim();
        string version = ResolveIncomingVersion(ts);
        string sessionId = !string.IsNullOrEmpty(explicitSessionId)
            ? explicitSessionId
            : (!string.IsNullOrWhiteSpace(started)
                ? started
                : $"session-{version}-{train.Count}-{test.Count}");

        lock (_lock)
        {
            if (IsAtOrBeforeReset(updated, started, _history.ResetUtc))
                return false;

            // Strict SessionId match; only fall back to exact StartedUtc for legacy records without explicit TrainingSessionId.
            var existing = _history.Sessions.FirstOrDefault(s =>
                string.Equals(s.SessionId, sessionId, StringComparison.OrdinalIgnoreCase));

            if (existing == null && string.IsNullOrEmpty(explicitSessionId) && !string.IsNullOrWhiteSpace(started))
            {
                existing = _history.Sessions.FirstOrDefault(s =>
                    string.Equals((s.StartedUtc ?? "").Trim(), started, StringComparison.OrdinalIgnoreCase));
            }

            bool changed = false;
            if (existing == null)
            {
                existing = new SavedLossSession
                {
                    SessionId = sessionId,
                    BaseModelDigest = baseModelDigest,
                    StartedUtc = string.IsNullOrWhiteSpace(started) ? DateTimeOffset.UtcNow.ToString("o") : started,
                    UpdatedUtc = TryParseUtc(updated, out _) ? updated : DateTimeOffset.UtcNow.ToString("o"),
                    Version = version,
                    LoraConfig = (ts.LoraConfigSummary ?? "").Trim(),
                    Round = ts.Round,
                    ElapsedSec = Math.Max(0, ts.ElapsedSec),
                    Promoted = string.Equals(ts.State, "promoted", StringComparison.OrdinalIgnoreCase),
                    AaScore = ts.CurrentIntelligenceScore,
                    EvalSchemaVersion = ResolveEffectiveSchemaVersion(ts.EvalSchemaVersion, started),
                    AaBaseScore = ts.BaseIntelligenceScore,
                    TrainLosses = train,
                    TestLosses = test,
                    TestStepIndices = testSteps,
                    FitTimeline = MergeFitTimelines(null, ts.FitTimeline)
                };
                _history.Sessions.Add(existing);
                changed = true;
            }
            else
            {
                if (train.Count > existing.TrainLosses.Count ||
                    (train.Count == existing.TrainLosses.Count && train.Count > 0 && Math.Abs(train[^1] - existing.TrainLosses[^1]) > 1e-6))
                {
                    existing.TrainLosses = train;
                    changed = true;
                }
                if (test.Count > 0 && test.Count >= existing.TestLosses.Count &&
                    (test.Count > existing.TestLosses.Count ||
                     Math.Abs(test[^1] - existing.TestLosses[^1]) > 1e-6 ||
                     !testSteps.SequenceEqual(existing.TestStepIndices)))
                {
                    existing.TestLosses = test;
                    existing.TestStepIndices = testSteps;
                    changed = true;
                }
                if (ts.FitTimeline != null && ts.FitTimeline.Count > 0)
                {
                    var mergedTl = MergeFitTimelines(existing.FitTimeline, ts.FitTimeline);
                    if (mergedTl.Count != (existing.FitTimeline?.Count ?? 0) ||
                        (mergedTl.Count > 0 && (existing.FitTimeline == null || existing.FitTimeline.Count == 0 ||
                         mergedTl[^1].Round != existing.FitTimeline[^1].Round ||
                         !string.Equals(mergedTl[^1].State, existing.FitTimeline[^1].State, StringComparison.Ordinal))))
                    {
                        existing.FitTimeline = mergedTl;
                        changed = true;
                    }
                }
                if (ts.Round > existing.Round)
                {
                    existing.Round = ts.Round;
                    changed = true;
                }
                if (ts.ElapsedSec > existing.ElapsedSec)
                {
                    existing.ElapsedSec = ts.ElapsedSec;
                    changed = true;
                }
                bool isPromoted = string.Equals(ts.State, "promoted", StringComparison.OrdinalIgnoreCase);
                if (isPromoted && !existing.Promoted)
                {
                    existing.Promoted = true;
                    changed = true;
                }
                string mergedVersion = ChooseMonotonicVersion(existing.Version, version);
                if (!string.Equals(existing.Version, mergedVersion, StringComparison.Ordinal))
                {
                    existing.Version = mergedVersion;
                    changed = true;
                }
                if (ts.CurrentIntelligenceScore.HasValue && existing.AaScore != ts.CurrentIntelligenceScore)
                {
                    existing.AaScore = ts.CurrentIntelligenceScore;
                    changed = true;
                }
                int effSchema = ResolveEffectiveSchemaVersion(ts.EvalSchemaVersion, existing.StartedUtc);
                if (effSchema > existing.EvalSchemaVersion)
                {
                    existing.EvalSchemaVersion = effSchema;
                    changed = true;
                }
                if (ts.BaseIntelligenceScore.HasValue && existing.AaBaseScore != ts.BaseIntelligenceScore)
                {
                    existing.AaBaseScore = ts.BaseIntelligenceScore;
                    changed = true;
                }
                if (!string.IsNullOrEmpty(baseModelDigest) && string.IsNullOrWhiteSpace(existing.BaseModelDigest))
                {
                    existing.BaseModelDigest = baseModelDigest;
                    changed = true;
                }
                if (changed)
                {
                    existing.UpdatedUtc = TryParseUtc(updated, out _) ? updated : DateTimeOffset.UtcNow.ToString("o");
                }
            }

            if (changed)
            {
                _history.Sessions.Sort(CompareSessionsChronologically);
                _history.UpdatedUtc = DateTimeOffset.UtcNow.ToString("o");
                SaveToDisk();
            }
            return changed;
        }
    }

    public bool MergeFromRemote(SavedLossHistory? remote)
    {
        if (remote == null) return false;
        lock (_lock)
        {
            bool changed = false;

            if (TryParseUtc(remote.ResetUtc, out var remoteReset))
            {
                bool localHasReset = TryParseUtc(_history.ResetUtc, out var localReset);
                if (!localHasReset || remoteReset > localReset)
                {
                    _history.ResetUtc = remote.ResetUtc;
                    int removed = _history.Sessions.RemoveAll(s =>
                        s == null || IsAtOrBeforeReset(s.UpdatedUtc, s.StartedUtc, remote.ResetUtc));
                    if (removed > 0 || !localHasReset || remoteReset > localReset)
                        changed = true;
                }
            }

            if (remote.Sessions != null)
            {
                foreach (var rs in remote.Sessions)
                {
                    if (rs == null || string.IsNullOrWhiteSpace(rs.SessionId)) continue;
                    if (IsAtOrBeforeReset(rs.UpdatedUtc, rs.StartedUtc, _history.ResetUtc)) continue;
                    var rsTrain = SanitizeDoubles(rs.TrainLosses);
                    var rsTest = SanitizeDoubles(rs.TestLosses);
                    if (rs.Round == 0 && rsTrain.Count == 0) continue;
                    var rsSteps = NormalizeStepIndices(rs.TestStepIndices, rsTest.Count, rsTrain.Count);

                    var local = _history.Sessions.FirstOrDefault(s =>
                        string.Equals(s.SessionId, rs.SessionId, StringComparison.OrdinalIgnoreCase));
                    if (local == null)
                    {
                        _history.Sessions.Add(new SavedLossSession
                        {
                            SessionId = rs.SessionId,
                            BaseModelDigest = (rs.BaseModelDigest ?? "").Trim(),
                            StartedUtc = rs.StartedUtc ?? "",
                            UpdatedUtc = rs.UpdatedUtc ?? "",
                            Version = string.IsNullOrWhiteSpace(rs.Version) ? "run" : rs.Version.Trim(),
                            LoraConfig = rs.LoraConfig ?? "",
                            Round = rs.Round,
                            ElapsedSec = Math.Max(0, rs.ElapsedSec),
                            Promoted = rs.Promoted,
                            AaScore = rs.AaScore,
                            EvalSchemaVersion = rs.EvalSchemaVersion,
                            AaBaseScore = rs.AaBaseScore,
                            TrainLosses = rsTrain,
                            TestLosses = rsTest,
                            TestStepIndices = rsSteps,
                            FitTimeline = MergeFitTimelines(null, rs.FitTimeline)
                        });
                        changed = true;
                    }
                    else
                    {
                        if (rsTrain.Count > local.TrainLosses.Count)
                        {
                            local.TrainLosses = rsTrain;
                            changed = true;
                        }
                        if (rsTest.Count > 0 && rsTest.Count >= local.TestLosses.Count)
                        {
                            var normalizedSteps = NormalizeStepIndices(rs.TestStepIndices, rsTest.Count, Math.Max(local.TrainLosses.Count, rsTrain.Count));
                            bool shouldUpdateTest = rsTest.Count > local.TestLosses.Count
                                || (TryParseUtc(rs.UpdatedUtc, out var rsUpd)
                                    && (!TryParseUtc(local.UpdatedUtc, out var locUpd) || rsUpd > locUpd)
                                    && (Math.Abs(rsTest[^1] - local.TestLosses[^1]) > 1e-6
                                        || !normalizedSteps.SequenceEqual(local.TestStepIndices)));
                            if (shouldUpdateTest)
                            {
                                local.TestLosses = rsTest;
                                local.TestStepIndices = normalizedSteps;
                                changed = true;
                            }
                        }
                        if (rs.Round > local.Round) { local.Round = rs.Round; changed = true; }
                        if (rs.ElapsedSec > local.ElapsedSec) { local.ElapsedSec = rs.ElapsedSec; changed = true; }
                        if (rs.Promoted && !local.Promoted) { local.Promoted = true; changed = true; }
                        if (rs.FitTimeline != null && rs.FitTimeline.Count > 0)
                        {
                            var mergedTl = MergeFitTimelines(local.FitTimeline, rs.FitTimeline);
                            if (mergedTl.Count != (local.FitTimeline?.Count ?? 0))
                            {
                                local.FitTimeline = mergedTl;
                                changed = true;
                            }
                        }
                        string mergedVer = ChooseMonotonicVersion(local.Version, rs.Version);
                        if (!string.Equals(local.Version, mergedVer, StringComparison.Ordinal))
                        {
                            local.Version = mergedVer;
                            changed = true;
                        }
                        if (rs.AaScore.HasValue && !local.AaScore.HasValue) { local.AaScore = rs.AaScore; changed = true; }
                        if (rs.EvalSchemaVersion > local.EvalSchemaVersion) { local.EvalSchemaVersion = rs.EvalSchemaVersion; changed = true; }
                        if (rs.AaBaseScore.HasValue && !local.AaBaseScore.HasValue) { local.AaBaseScore = rs.AaBaseScore; changed = true; }
                        if (!string.IsNullOrWhiteSpace(rs.BaseModelDigest) && string.IsNullOrWhiteSpace(local.BaseModelDigest))
                        {
                            local.BaseModelDigest = rs.BaseModelDigest.Trim();
                            changed = true;
                        }
                    }
                }
            }
            if (changed)
            {
                _history.Sessions.Sort(CompareSessionsChronologically);
                _history.UpdatedUtc = DateTimeOffset.UtcNow.ToString("o");
                SaveToDisk();
            }
            return changed;
        }
    }

    public static List<FitTimelinePointModel> MergeFitTimelines(
        List<FitTimelinePointModel>? existing,
        List<FitTimelinePointModel>? incoming)
    {
        var byRound = new SortedDictionary<int, FitTimelinePointModel>();
        if (existing != null)
        {
            foreach (var p in existing)
            {
                if (p != null && p.Round >= 0) byRound[p.Round] = p;
            }
        }
        if (incoming != null)
        {
            foreach (var p in incoming)
            {
                if (p != null && p.Round >= 0) byRound[p.Round] = p;
            }
        }
        return byRound.Values.ToList();
    }

    public static int ResolveEffectiveSchemaVersion(int storedSchemaVersion, string? startedUtc)
    {
        if (storedSchemaVersion >= CurrentAaSchemaVersion) return storedSchemaVersion;
        if (!string.IsNullOrWhiteSpace(startedUtc) &&
            DateTimeOffset.TryParse(startedUtc, System.Globalization.CultureInfo.InvariantCulture,
                System.Globalization.DateTimeStyles.AssumeUniversal | System.Globalization.DateTimeStyles.AdjustToUniversal, out var dto) &&
            dto >= AaV2CutoffUtc)
        {
            return CurrentAaSchemaVersion;
        }
        return storedSchemaVersion > 0 ? storedSchemaVersion : 1;
    }

    public static CombinedLossSeries BuildCombinedSeries(
        SavedLossHistory history,
        bool latestOnly,
        bool promotedOnly = false,
        int movingAvgWindow = 5,
        FitStatusModel? liveFit = null,
        bool aaV2Only = false)
    {
        var sessions = (history.Sessions ?? new List<SavedLossSession>())
            .Where(s => s != null
                        && !(s.Round == 0 && (s.TrainLosses?.Count ?? 0) == 0)
                        && ((s.TrainLosses?.Count ?? 0) > 0 || (s.TestLosses?.Count ?? 0) > 0))
            .Where(s => !promotedOnly || s.Promoted)
            .Where(s => !aaV2Only || ResolveEffectiveSchemaVersion(s.EvalSchemaVersion, s.StartedUtc) >= CurrentAaSchemaVersion)
            .ToList();
        sessions.Sort(CompareSessionsChronologically);

        if (latestOnly && sessions.Count > 1)
            sessions = new List<SavedLossSession> { sessions[^1] };

        var versionTotals = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);
        foreach (var s in sessions)
        {
            string key = (s.Version ?? "").Trim();
            if (!string.IsNullOrEmpty(key))
                versionTotals[key] = versionTotals.TryGetValue(key, out int c) ? c + 1 : 1;
        }
        var versionSeen = new Dictionary<string, int>(StringComparer.OrdinalIgnoreCase);

        var rawTrain = new List<double>();
        var stepLabels = new List<string>();
        var testPts = new List<CombinedTestPoint>();
        var boundaries = new List<SessionBoundaryMarker>();
        var fitRegions = new List<FitRegionSegment>();
        var correctionMarkers = new List<CorrectionMarker>();

        int offset = 0;
        for (int si = 0; si < sessions.Count; si++)
        {
            var sess = sessions[si];
            string rawVer = (sess.Version ?? "").Trim();
            string shortVer;
            if (string.IsNullOrEmpty(rawVer))
            {
                shortVer = $"Run {si + 1}";
            }
            else if (versionTotals.TryGetValue(rawVer, out int totalCount) && totalCount > 1)
            {
                int occ = versionSeen.TryGetValue(rawVer, out int prevOcc) ? prevOcc + 1 : 1;
                versionSeen[rawVer] = occ;
                shortVer = $"{rawVer} #{occ}";
            }
            else
            {
                shortVer = rawVer;
            }
            string dateTag = FormatShortDate(sess.StartedUtc);
            string label = string.IsNullOrWhiteSpace(dateTag) ? shortVer : $"{shortVer} ({dateTag})";
            int elapsedSec = GetEffectiveElapsedSec(sess);
            string durationText = FormatDuration(elapsedSec);
            string stepLabel = elapsedSec > 0 ? $"{label} • {durationText}" : label;

            var sTrain = sess.TrainLosses ?? new List<double>();
            var sTest = sess.TestLosses ?? new List<double>();
            var sTestIdx = NormalizeStepIndices(sess.TestStepIndices, sTest.Count, sTrain.Count);

            int effSchema = ResolveEffectiveSchemaVersion(sess.EvalSchemaVersion, sess.StartedUtc);
            boundaries.Add(new SessionBoundaryMarker
            {
                GlobalIndex = offset,
                Label = label,
                Promoted = sess.Promoted,
                AaScore = sess.AaScore,
                EvalSchemaVersion = effSchema,
                AaBaseScore = sess.AaBaseScore,
                Round = sess.Round,
                ElapsedSec = elapsedSec,
                DurationText = durationText,
                TrainSteps = sTrain.Count,
                StartTrainLoss = sTrain.Count > 0 ? sTrain[0] : null,
                EndTrainLoss = sTrain.Count > 0 ? sTrain[^1] : null,
                TestEvals = sTest.Count,
                StartTestLoss = sTest.Count > 0 ? sTest[0] : null,
                BestTestLoss = sTest.Count > 0 ? sTest.Min() : null,
                EndTestLoss = sTest.Count > 0 ? sTest[^1] : null
            });

            for (int i = 0; i < sTrain.Count; i++)
            {
                rawTrain.Add(sTrain[i]);
                stepLabels.Add(stepLabel);
            }

            int span = Math.Max(1, sTrain.Count);
            for (int ti = 0; ti < sTest.Count; ti++)
            {
                int localStep = ti < sTestIdx.Count ? sTestIdx[ti] : Math.Min(span - 1, ti);
                testPts.Add(new CombinedTestPoint
                {
                    GlobalIndex = offset + Math.Max(0, localStep),
                    Loss = sTest[ti],
                    SessionLabel = label,
                    SessionIndex = si,
                    EvalIndexInSession = ti
                });
            }

            if (sess.FitTimeline != null && sess.FitTimeline.Count > 0)
            {
                foreach (var pt in sess.FitTimeline.OrderBy(p => p.Round))
                {
                    int gStart = offset + Math.Max(0, pt.StepStart);
                    int gEnd = offset + Math.Max(Math.Max(0, pt.StepStart), pt.StepEnd);
                    if (fitRegions.Count > 0 &&
                        !pt.IsPartial &&
                        !fitRegions[^1].IsPartial &&
                        string.Equals(fitRegions[^1].State, pt.State, StringComparison.OrdinalIgnoreCase) &&
                        gStart <= fitRegions[^1].GlobalEndStep + 1)
                    {
                        var prev = fitRegions[^1];
                        fitRegions[^1] = new FitRegionSegment
                        {
                            GlobalStartStep = prev.GlobalStartStep,
                            GlobalEndStep = Math.Max(prev.GlobalEndStep, gEnd),
                            State = prev.State,
                            Subtype = pt.Subtype ?? prev.Subtype,
                            Confidence = pt.Confidence,
                            IsPartial = false,
                            Round = pt.Round
                        };
                    }
                    else
                    {
                        fitRegions.Add(new FitRegionSegment
                        {
                            GlobalStartStep = gStart,
                            GlobalEndStep = gEnd,
                            State = string.IsNullOrWhiteSpace(pt.State) ? "warming_up" : pt.State,
                            Subtype = pt.Subtype,
                            Confidence = Math.Clamp(pt.Confidence, 0.0, 1.0),
                            IsPartial = pt.IsPartial,
                            Round = pt.Round
                        });
                    }

                    if (!string.IsNullOrWhiteSpace(pt.CorrectionLabel))
                    {
                        correctionMarkers.Add(new CorrectionMarker
                        {
                            GlobalIndex = gEnd,
                            Round = pt.Round,
                            Label = pt.CorrectionLabel!,
                            Kind = pt.CorrectionKind ?? ""
                        });
                    }
                }
            }

            offset += Math.Max(sTrain.Count, sTest.Count);
        }

        var smoothed = ComputeMovingAverage(rawTrain, Math.Max(1, movingAvgWindow));
        var diag = DescribeSeries(rawTrain, smoothed, testPts, sessions, liveFit);

        return new CombinedLossSeries
        {
            RawTrainLosses = rawTrain,
            SmoothedTrainLosses = smoothed,
            TestPoints = testPts,
            SessionBoundaries = boundaries,
            StepSessionLabels = stepLabels,
            FitRegions = fitRegions,
            CorrectionMarkers = correctionMarkers,
            Diagnosis = diag
        };
    }

    public static int GetEffectiveElapsedSec(SavedLossSession sess)
    {
        if (sess.ElapsedSec > 0) return sess.ElapsedSec;
        if (!string.IsNullOrWhiteSpace(sess.StartedUtc) &&
            !string.IsNullOrWhiteSpace(sess.UpdatedUtc) &&
            DateTimeOffset.TryParse(sess.StartedUtc, System.Globalization.CultureInfo.InvariantCulture,
                System.Globalization.DateTimeStyles.AssumeUniversal | System.Globalization.DateTimeStyles.AdjustToUniversal, out var startDto) &&
            DateTimeOffset.TryParse(sess.UpdatedUtc, System.Globalization.CultureInfo.InvariantCulture,
                System.Globalization.DateTimeStyles.AssumeUniversal | System.Globalization.DateTimeStyles.AdjustToUniversal, out var endDto))
        {
            double secs = (endDto - startDto).TotalSeconds;
            if (secs > 0 && secs < 7 * 86400)
                return (int)Math.Round(secs);
        }
        return 0;
    }

    public static string FormatDuration(int elapsedSec)
    {
        if (elapsedSec <= 0) return "—";
        if (elapsedSec < 60) return $"{elapsedSec}s";
        if (elapsedSec < 3600) return $"{elapsedSec / 60}m {elapsedSec % 60:00}s";
        return $"{elapsedSec / 3600}h {(elapsedSec % 3600) / 60:00}m";
    }

    public static string FormatFitLabel(string? state, string? subtype)
    {
        string baseLbl = (state ?? "").Trim().ToLowerInvariant() switch
        {
            "healthy" => "Healthy",
            "overfitting" => "Overfitting",
            "underfitting" => "Underfitting",
            "plateau" => "Plateau",
            "warming_up" => "Warming Up",
            _ => "No Fit Verdict"
        };
        return string.IsNullOrWhiteSpace(subtype) ? baseLbl : $"{baseLbl} ({subtype})";
    }

    public static string SeverityForState(string? state) => (state ?? "").Trim().ToLowerInvariant() switch
    {
        "healthy" => "healthy",
        "overfitting" => "danger",
        "underfitting" => "warn",
        "plateau" => "info",
        _ => "neutral"
    };

    private static FitDiagnosis DescribeSeries(
        List<double> rawTrain,
        List<double> smoothedTrain,
        List<CombinedTestPoint> testPts,
        List<SavedLossSession> sessions,
        FitStatusModel? liveFit)
    {
        if (rawTrain.Count == 0 && testPts.Count == 0)
        {
            return new FitDiagnosis
            {
                Status = "No Saved Loss Data",
                Severity = "neutral",
                Explanation = "Start training to record cumulative training & testing loss curves.",
                SessionCount = sessions.Count
            };
        }

        double? latestRaw = rawTrain.Count > 0 ? rawTrain[^1] : null;
        double? latestSmooth = smoothedTrain.Count > 0 ? smoothedTrain[^1] : null;
        double? startSmooth = smoothedTrain.Count > 0 ? smoothedTrain[0] : null;

        double? latestTest = testPts.Count > 0 ? testPts[^1].Loss : null;
        double? startTest = testPts.Count > 0 ? testPts[0].Loss : null;
        double? bestTest = null;
        int bestStep = 0;
        foreach (var tp in testPts)
        {
            if (!bestTest.HasValue || tp.Loss < bestTest.Value)
            {
                bestTest = tp.Loss;
                bestStep = tp.GlobalIndex;
            }
        }

        double? gap = (latestTest.HasValue && latestSmooth.HasValue)
            ? latestTest.Value - latestSmooth.Value
            : null;

        // Single source of truth: Python fit_control verdict only (never compute divergent C# heuristics)
        string status;
        string severity;
        string explanation;
        string stateKey = "warming_up";
        double? confidence = null;
        bool authoritative = false;

        var lastTimelinePt = sessions.Count > 0 && sessions[^1].FitTimeline != null && sessions[^1].FitTimeline.Count > 0
            ? sessions[^1].FitTimeline[^1]
            : null;

        if (liveFit != null && !string.IsNullOrWhiteSpace(liveFit.State))
        {
            stateKey = liveFit.State;
            confidence = Math.Clamp(liveFit.Confidence, 0.0, 1.0);
            status = $"{FormatFitLabel(liveFit.State, liveFit.Subtype)} • {(int)Math.Round(confidence.Value * 100)}%";
            severity = string.IsNullOrWhiteSpace(liveFit.Severity) ? SeverityForState(liveFit.State) : liveFit.Severity;
            explanation = string.IsNullOrWhiteSpace(liveFit.Explanation)
                ? "Authoritative verdict from ServerPC fit detector."
                : liveFit.Explanation;
            authoritative = true;
        }
        else if (lastTimelinePt != null)
        {
            stateKey = lastTimelinePt.State;
            confidence = Math.Clamp(lastTimelinePt.Confidence, 0.0, 1.0);
            status = $"{FormatFitLabel(lastTimelinePt.State, lastTimelinePt.Subtype)} • {(int)Math.Round(confidence.Value * 100)}%";
            severity = SeverityForState(lastTimelinePt.State);
            explanation = string.IsNullOrWhiteSpace(lastTimelinePt.Explanation)
                ? $"Recorded at Round {lastTimelinePt.Round} by ServerPC fit detector."
                : lastTimelinePt.Explanation;
            authoritative = true;
        }
        else
        {
            status = "No Fit Verdict (Pre-Detector)";
            severity = "neutral";
            explanation = "This saved session predates the ServerPC fit detector. Run a new session to collect authoritative fit verdicts.";
        }

        return new FitDiagnosis
        {
            Status = status,
            Severity = severity,
            Explanation = explanation,
            StateKey = stateKey,
            Confidence = confidence,
            IsAuthoritative = authoritative,
            LatestTrainRaw = latestRaw,
            LatestTrainSmoothed = latestSmooth,
            StartTrainSmoothed = startSmooth,
            LatestTestLoss = latestTest,
            StartTestLoss = startTest,
            BestTestLoss = bestTest,
            BestTestGlobalStep = bestStep,
            GapTestMinusTrain = gap,
            TotalTrainSteps = rawTrain.Count,
            TotalTestEvals = testPts.Count,
            SessionCount = sessions.Count
        };
    }

    private static List<double> ComputeMovingAverage(List<double> values, int window)
    {
        var result = new List<double>(values.Count);
        if (values.Count == 0) return result;
        double sum = 0;
        for (int i = 0; i < values.Count; i++)
        {
            sum += values[i];
            if (i >= window) sum -= values[i - window];
            int count = Math.Min(i + 1, window);
            result.Add(sum / count);
        }
        return result;
    }

    private static List<double> SanitizeDoubles(List<double>? src)
    {
        var list = new List<double>();
        if (src == null) return list;
        foreach (var v in src)
        {
            if (double.IsFinite(v) && v >= 0 && v < 1000) list.Add(Math.Round(v, 5));
        }
        return list;
    }

    private static List<int> NormalizeStepIndices(List<int>? indices, int testCount, int trainCount)
    {
        var res = new List<int>(testCount);
        if (testCount == 0) return res;
        if (indices != null && indices.Count == testCount)
        {
            foreach (var idx in indices) res.Add(Math.Max(0, idx));
            return res;
        }
        int maxIdx = Math.Max(0, trainCount - 1);
        for (int i = 0; i < testCount; i++)
        {
            int mapped = testCount == 1 ? maxIdx : (int)Math.Round(i * (maxIdx / (double)(testCount - 1)));
            res.Add(mapped);
        }
        return res;
    }

    private static string FormatShortDate(string utc)
    {
        if (DateTimeOffset.TryParse(utc, out var dto))
            return dto.ToLocalTime().ToString("MM-dd HH:mm");
        return "";
    }

    private static string ReadTextSharedWithRetry(string path)
    {
        for (int attempt = 0; attempt < 4; attempt++)
        {
            try
            {
                using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
                using var sr = new StreamReader(fs, Encoding.UTF8);
                return sr.ReadToEnd();
            }
            catch (IOException) when (attempt < 3)
            {
                Thread.Sleep(25 * (attempt + 1));
            }
        }
        using var finalFs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
        using var finalSr = new StreamReader(finalFs, Encoding.UTF8);
        return finalSr.ReadToEnd();
    }

    private static void WriteAtomicBytes(string targetPath, byte[] bytes)
    {
        string? dir = Path.GetDirectoryName(targetPath);
        if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
        string tmp = $"{targetPath}.{Guid.NewGuid():N}.tmp";
        try
        {
            using (var fs = new FileStream(tmp, FileMode.CreateNew, FileAccess.Write, FileShare.None))
            {
                fs.Write(bytes, 0, bytes.Length);
                fs.Flush(flushToDisk: true);
            }
            for (int attempt = 0; attempt < 4; attempt++)
            {
                try
                {
                    File.Move(tmp, targetPath, overwrite: true);
                    return;
                }
                catch (IOException) when (attempt < 3)
                {
                    Thread.Sleep(25 * (attempt + 1));
                }
            }
        }
        finally
        {
            try { if (File.Exists(tmp)) File.Delete(tmp); } catch { }
        }
    }

    private static void QuarantineCorruptFile(string path, string reason)
    {
        try
        {
            Trace.WriteLine($"[LossHistoryStore] Quarantining corrupt file '{path}': {reason}");
            if (!File.Exists(path)) return;
            string? dir = Path.GetDirectoryName(path);
            string fileName = Path.GetFileName(path);
            string quarantinePath = $"{path}.corrupt.{DateTime.UtcNow:yyyyMMddHHmmssfff}.{Guid.NewGuid():N}";
            try
            {
                File.Move(path, quarantinePath);
            }
            catch
            {
                try { File.Copy(path, quarantinePath, overwrite: true); } catch { }
            }

            if (!string.IsNullOrEmpty(dir) && Directory.Exists(dir))
            {
                var obsolete = Directory.GetFiles(dir, $"{fileName}.corrupt.*")
                    .Select(p => new FileInfo(p))
                    .OrderByDescending(f => f.LastWriteTimeUtc)
                    .ThenByDescending(f => f.Name, StringComparer.Ordinal)
                    .Skip(3)
                    .ToList();
                foreach (var old in obsolete)
                {
                    try { old.Delete(); } catch { }
                }
            }
        }
        catch { }
    }

    private bool TryRecoverFromBackup(string reason, bool quarantinePrimary, bool restorePrimary)
    {
        if (quarantinePrimary && File.Exists(_storagePath))
        {
            QuarantineCorruptFile(_storagePath, reason);
        }

        string bakPath = _storagePath + ".bak";
        if (!File.Exists(bakPath))
        {
            Trace.WriteLine($"[LossHistoryStore] Primary loss history invalid ({reason}) and no backup found at '{bakPath}'.");
            return false;
        }

        try
        {
            string bakRaw = ReadTextSharedWithRetry(bakPath).TrimStart('\uFEFF');
            if (string.IsNullOrWhiteSpace(bakRaw))
            {
                Trace.WriteLine($"[LossHistoryStore] Backup loss history '{bakPath}' is empty; cannot recover ({reason}).");
                return false;
            }

            var recovered = JsonSerializer.Deserialize<SavedLossHistory>(bakRaw, JsonOpts);
            if (recovered == null || recovered.Sessions == null)
            {
                Trace.WriteLine($"[LossHistoryStore] Backup loss history '{bakPath}' deserialized to null; cannot recover ({reason}).");
                return false;
            }

            recovered.Sessions.Sort(CompareSessionsChronologically);
            _history = recovered;

            if (restorePrimary)
            {
                try
                {
                    byte[] restoredBytes = Utf8NoBom.GetBytes(JsonSerializer.Serialize(recovered, JsonOpts));
                    WriteAtomicBytes(_storagePath, restoredBytes);
                }
                catch (Exception restoreEx)
                {
                    Trace.WriteLine($"[LossHistoryStore] Failed to restore primary '{_storagePath}' from backup: {restoreEx.Message}");
                }
            }

            Trace.WriteLine($"[LossHistoryStore] Recovered {recovered.Sessions.Count} session(s) from '{bakPath}' ({reason}).");
            return true;
        }
        catch (Exception ex)
        {
            Trace.WriteLine($"[LossHistoryStore] Backup loss history recovery failed ({reason}): {ex.Message}");
            return false;
        }
    }

    private void LoadFromDisk()
    {
        if (!File.Exists(_storagePath))
        {
            if (File.Exists(_storagePath + ".bak"))
            {
                TryRecoverFromBackup("primary missing", quarantinePrimary: false, restorePrimary: true);
            }
            return;
        }

        try
        {
            var fi = new FileInfo(_storagePath);
            if (fi.Length == 0)
            {
                TryRecoverFromBackup("primary is 0 bytes", quarantinePrimary: true, restorePrimary: true);
                return;
            }

            string raw = ReadTextSharedWithRetry(_storagePath).TrimStart('\uFEFF');
            if (string.IsNullOrWhiteSpace(raw))
            {
                TryRecoverFromBackup("primary is empty/whitespace", quarantinePrimary: true, restorePrimary: true);
                return;
            }

            var loaded = JsonSerializer.Deserialize<SavedLossHistory>(raw, JsonOpts);
            if (loaded != null && loaded.Sessions != null)
            {
                loaded.Sessions.Sort(CompareSessionsChronologically);
                _history = loaded;
                return;
            }

            TryRecoverFromBackup("primary deserialized to null or missing sessions", quarantinePrimary: true, restorePrimary: true);
        }
        catch (JsonException ex)
        {
            TryRecoverFromBackup($"JsonException: {ex.Message}", quarantinePrimary: true, restorePrimary: true);
        }
        catch (NotSupportedException ex)
        {
            TryRecoverFromBackup($"NotSupportedException: {ex.Message}", quarantinePrimary: true, restorePrimary: true);
        }
        catch (IOException ex)
        {
            Trace.WriteLine($"[LossHistoryStore] Transient I/O error reading '{_storagePath}': {ex.Message}");
            if (File.Exists(_storagePath + ".bak"))
            {
                TryRecoverFromBackup($"IOException: {ex.Message}", quarantinePrimary: false, restorePrimary: false);
            }
        }
        catch (Exception ex)
        {
            Trace.WriteLine($"[LossHistoryStore] Unexpected error reading '{_storagePath}': {ex.Message}");
        }
    }

    private void SaveToDisk()
    {
        try
        {
            string json = JsonSerializer.Serialize(_history, JsonOpts);
            byte[] bytes = Utf8NoBom.GetBytes(json);
            WriteAtomicBytes(_storagePath, bytes);
            try
            {
                WriteAtomicBytes(_storagePath + ".bak", bytes);
            }
            catch (Exception bakEx)
            {
                Trace.WriteLine($"[LossHistoryStore] Failed to update backup '{_storagePath}.bak': {bakEx.Message}");
            }
        }
        catch (Exception ex)
        {
            Trace.WriteLine($"[LossHistoryStore] Failed to save '{_storagePath}': {ex.Message}");
        }
    }
}
