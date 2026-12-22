using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Services;

public sealed class SavedLossSession
{
    [JsonPropertyName("sessionId")] public string SessionId { get; set; } = "";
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

    public bool IngestTrainingStatus(TrainingStatus? ts)
    {
        if (ts == null) return false;
        var train = SanitizeDoubles(ts.LossHistory);
        var test = SanitizeDoubles(ts.TestingLossHistory);
        if (test.Count == 0 && ts.EvalLossHistory != null && ts.EvalLossHistory.Count > 0)
            test = SanitizeDoubles(ts.EvalLossHistory);

        if (train.Count == 0 && test.Count == 0) return false;

        var testSteps = NormalizeStepIndices(ts.TestingLossStepIndices, test.Count, train.Count);
        string started = (ts.StartedUtc ?? "").Trim();
        string updated = (ts.UpdatedUtc ?? "").Trim();
        string version = !string.IsNullOrWhiteSpace(ts.AdapterVersion)
            ? ts.AdapterVersion.Trim()
            : (!string.IsNullOrWhiteSpace(ts.ActiveVersion) ? ts.ActiveVersion.Trim() : "run");
        string sessionId = !string.IsNullOrWhiteSpace(started)
            ? started
            : $"session-{version}-{train.Count}-{test.Count}";

        lock (_lock)
        {
            if (IsAtOrBeforeReset(updated, started, _history.ResetUtc))
                return false;
            var existing = _history.Sessions.FirstOrDefault(s =>
                string.Equals(s.SessionId, sessionId, StringComparison.OrdinalIgnoreCase));

            // If startedUtc matches nothing, check if the latest session has the exact same prefix
            // (handles status restarts that kept the same curves without changing StartedUtc)
            if (existing == null && _history.Sessions.Count > 0)
            {
                var last = _history.Sessions[^1];
                if (IsSameOrContinuation(last, train, test))
                    existing = last;
            }

            bool changed = false;
            if (existing == null)
            {
                existing = new SavedLossSession
                {
                    SessionId = sessionId,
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
                if (test.Count != existing.TestLosses.Count ||
                    (test.Count > 0 && Math.Abs(test[^1] - existing.TestLosses[^1]) > 1e-6) ||
                    !testSteps.SequenceEqual(existing.TestStepIndices))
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
                if (!string.IsNullOrWhiteSpace(version) && !string.Equals(existing.Version, version, StringComparison.Ordinal))
                {
                    existing.Version = version;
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
                if (changed)
                {
                    existing.UpdatedUtc = TryParseUtc(updated, out _) ? updated : DateTimeOffset.UtcNow.ToString("o");
                }
            }

            if (changed)
            {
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
                    var local = _history.Sessions.FirstOrDefault(s =>
                        string.Equals(s.SessionId, rs.SessionId, StringComparison.OrdinalIgnoreCase));
                    if (local == null)
                    {
                        _history.Sessions.Add(rs);
                        changed = true;
                    }
                    else
                    {
                        if ((rs.TrainLosses?.Count ?? 0) > local.TrainLosses.Count)
                        {
                            local.TrainLosses = rs.TrainLosses ?? new List<double>();
                            changed = true;
                        }
                        if ((rs.TestLosses?.Count ?? 0) > local.TestLosses.Count)
                        {
                            local.TestLosses = rs.TestLosses ?? new List<double>();
                            local.TestStepIndices = rs.TestStepIndices ?? new List<int>();
                            changed = true;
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
                        if (!string.IsNullOrWhiteSpace(rs.Version) && string.IsNullOrWhiteSpace(local.Version)) { local.Version = rs.Version; changed = true; }
                        if (rs.AaScore.HasValue && !local.AaScore.HasValue) { local.AaScore = rs.AaScore; changed = true; }
                        if (rs.EvalSchemaVersion > local.EvalSchemaVersion) { local.EvalSchemaVersion = rs.EvalSchemaVersion; changed = true; }
                        if (rs.AaBaseScore.HasValue && !local.AaBaseScore.HasValue) { local.AaBaseScore = rs.AaBaseScore; changed = true; }
                    }
                }
            }
            if (changed)
            {
                _history.Sessions.Sort((a, b) => string.CompareOrdinal(a.StartedUtc, b.StartedUtc));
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
            .Where(s => (s.TrainLosses?.Count ?? 0) > 0 || (s.TestLosses?.Count ?? 0) > 0)
            .Where(s => !promotedOnly || s.Promoted)
            .Where(s => !aaV2Only || ResolveEffectiveSchemaVersion(s.EvalSchemaVersion, s.StartedUtc) >= CurrentAaSchemaVersion)
            .OrderBy(s => s.StartedUtc, StringComparer.Ordinal)
            .ToList();

        if (latestOnly && sessions.Count > 1)
            sessions = new List<SavedLossSession> { sessions[^1] };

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
            string shortVer = string.IsNullOrWhiteSpace(sess.Version) ? $"Run {si + 1}" : sess.Version;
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

    private static bool IsSameOrContinuation(SavedLossSession last, List<double> train, List<double> test)
    {
        if (train.Count > 0 && last.TrainLosses.Count > 0)
        {
            int check = Math.Min(3, Math.Min(train.Count, last.TrainLosses.Count));
            bool match = true;
            for (int i = 0; i < check; i++)
            {
                if (Math.Abs(train[i] - last.TrainLosses[i]) > 1e-4) { match = false; break; }
            }
            if (match) return true;
        }
        if (test.Count > 0 && last.TestLosses.Count > 0 && train.Count == 0 && last.TrainLosses.Count == 0)
        {
            return Math.Abs(test[0] - last.TestLosses[0]) < 1e-4;
        }
        return false;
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

    private void LoadFromDisk()
    {
        try
        {
            if (!File.Exists(_storagePath)) return;
            var raw = File.ReadAllText(_storagePath, Encoding.UTF8);
            if (string.IsNullOrWhiteSpace(raw)) return;
            var loaded = JsonSerializer.Deserialize<SavedLossHistory>(raw);
            if (loaded != null && loaded.Sessions != null)
                _history = loaded;
        }
        catch { }
    }

    private void SaveToDisk()
    {
        try
        {
            var dir = Path.GetDirectoryName(_storagePath);
            if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
            var json = JsonSerializer.Serialize(_history, new JsonSerializerOptions { WriteIndented = true });
            var tmp = _storagePath + ".tmp";
            File.WriteAllText(tmp, json, new UTF8Encoding(false));
            File.Move(tmp, _storagePath, overwrite: true);
        }
        catch { }
    }
}
