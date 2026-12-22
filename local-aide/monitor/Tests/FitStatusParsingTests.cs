using System.Collections.Generic;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;
using Xunit;

namespace LocalAideMonitor.Tests;

public sealed class FitStatusParsingTests
{
    [Fact]
    public void ParseTrainingStatusTolerant_ParsesFullFitAndTimeline_AndClampsConfidence()
    {
        string raw = @"
        {
          ""state"": ""running"",
          ""round"": 6,
          ""weightDecay"": 0.03,
          ""roundSteps"": 20,
          ""reuseFraction"": 0.5,
          ""fit"": {
            ""round"": 6,
            ""state"": ""overfitting"",
            ""subtype"": ""memorization"",
            ""severity"": ""danger"",
            ""confidence"": 1.42,
            ""nValid"": 6,
            ""warmupTarget"": 3,
            ""isPartial"": false,
            ""actionable"": true,
            ""explanation"": ""Testing Loss rose above window best."",
            ""signals"": { ""gap"": -0.41, ""gapRef"": -0.55, ""gapDelta"": 0.14, ""testSlope"": 0.008, ""testZ"": 2.8, ""generalizationRatio"": 0.72 },
            ""controller"": {
              ""mode"": ""act"",
              ""phase"": ""trial"",
              ""trialProgress"": ""1/3"",
              ""cooldownLeft"": 0,
              ""levers"": { ""lr"": 2e-5, ""wd"": 0.01, ""roundSteps"": 20, ""reuseFraction"": 0.5 },
              ""lastEvent"": { ""round"": 6, ""kind"": ""apply"", ""lever"": ""reuse"", ""label"": ""R6: reuse 1->0.5 (overfitting/memorization)"" }
            }
          },
          ""fitTimeline"": [
            { ""round"": 1, ""stepStart"": 0, ""stepEnd"": 19, ""state"": ""warming_up"", ""confidence"": 0.33, ""isPartial"": false },
            { ""round"": 6, ""stepStart"": 100, ""stepEnd"": 119, ""state"": ""overfitting"", ""subtype"": ""memorization"", ""confidence"": 1.25, ""correctionLabel"": ""R6: reuse 1->0.5"", ""correctionKind"": ""apply"" },
            ""malformed_entry""
          ]
        }
        ";

        var ts = LanStatsServer.ParseTrainingStatusTolerant(raw);
        LanStatsServer.NormalizeTrainingStatus(ts);

        Assert.NotNull(ts.Fit);
        Assert.Equal("overfitting", ts.Fit!.State);
        Assert.Equal("memorization", ts.Fit.Subtype);
        Assert.Equal(1.0, ts.Fit.Confidence); // clamped
        Assert.Equal(0.14, ts.Fit.Signals?.GapDelta);
        Assert.Equal("trial", ts.Fit.Controller?.Phase);
        Assert.Equal("1/3", ts.Fit.Controller?.TrialProgress);
        Assert.Equal(0.5, ts.ReuseFraction);
        Assert.Equal(2, ts.FitTimeline.Count);
        Assert.Equal(1.0, ts.FitTimeline[1].Confidence);
        Assert.Equal("R6: reuse 1->0.5", ts.FitTimeline[1].CorrectionLabel);
    }

    [Fact]
    public void ParseTrainingStatusTolerant_HandlesMissingOrMalformedFitGracefully()
    {
        var tsMissing = LanStatsServer.ParseTrainingStatusTolerant(@"{""state"":""idle""}");
        LanStatsServer.NormalizeTrainingStatus(tsMissing);
        Assert.Null(tsMissing.Fit);
        Assert.Empty(tsMissing.FitTimeline);

        var tsBad = LanStatsServer.ParseTrainingStatusTolerant(@"{""state"":""running"",""fit"":""not-an-object"",""fitTimeline"":123}");
        LanStatsServer.NormalizeTrainingStatus(tsBad);
        Assert.Null(tsBad.Fit);
        Assert.Empty(tsBad.FitTimeline);
    }

    [Fact]
    public void BuildCombinedSeries_UsesAuthoritativePythonVerdict_AndMergesRegionsCleanly()
    {
        var history = new SavedLossHistory
        {
            Sessions = new List<SavedLossSession>
            {
                // Legacy session with 1-step Stop bump: must NOT invent an "Overfitting Signal" in C#
                new SavedLossSession
                {
                    SessionId = "2026-12-16T15:13:11Z",
                    StartedUtc = "2026-12-16T15:13:11Z",
                    Version = "v4",
                    TrainLosses = new List<double> { 1.3, 1.2, 1.1, 1.0, 0.95, 1.54 },
                    TestLosses = new List<double> { 0.6346, 0.6333, 0.6652 },
                    TestStepIndices = new List<int> { 1, 4, 5 }
                }
            }
        };

        var preDet = LossHistoryStore.BuildCombinedSeries(history, latestOnly: true);
        Assert.False(preDet.Diagnosis.IsAuthoritative);
        Assert.Equal("neutral", preDet.Diagnosis.Severity);
        Assert.Contains("Pre-Detector", preDet.Diagnosis.Status);

        // Session with authoritative Python FitTimeline: adjacent same-state spans merge, partial stays distinct
        history.Sessions.Add(new SavedLossSession
        {
            SessionId = "2026-12-17T02:00:00Z",
            StartedUtc = "2026-12-17T02:00:00Z",
            Version = "v10",
            TrainLosses = new List<double>(new double[60]),
            TestLosses = new List<double> { 0.64, 0.63, 0.625 },
            TestStepIndices = new List<int> { 19, 39, 59 },
            FitTimeline = new List<FitTimelinePointModel>
            {
                new() { Round = 1, StepStart = 0, StepEnd = 19, State = "healthy", Confidence = 0.72, Explanation = "Improving" },
                new() { Round = 2, StepStart = 20, StepEnd = 39, State = "healthy", Confidence = 0.85, Explanation = "Still improving" },
                new() { Round = 3, StepStart = 40, StepEnd = 42, State = "healthy", Confidence = 0.64, IsPartial = true, CorrectionLabel = "R3: test", CorrectionKind = "apply", Explanation = "Ended early" }
            }
        });

        var series = LossHistoryStore.BuildCombinedSeries(history, latestOnly: true);
        Assert.True(series.Diagnosis.IsAuthoritative);
        Assert.Equal("healthy", series.Diagnosis.Severity);
        Assert.Equal(2, series.FitRegions.Count); // R1+R2 merged into [0..39], partial R3 kept distinct [40..42]
        Assert.Equal(0, series.FitRegions[0].GlobalStartStep);
        Assert.Equal(39, series.FitRegions[0].GlobalEndStep);
        Assert.True(series.FitRegions[1].IsPartial);
        Assert.Single(series.CorrectionMarkers);
        Assert.Equal(42, series.CorrectionMarkers[0].GlobalIndex);
    }

    [Fact]
    public void ParseTrainingStatusTolerant_ParsesEvalV2MetricsAndCategories()
    {
        string raw = @"
        {
          ""state"": ""evaluating"",
          ""evalSchemaVersion"": 2,
          ""testingLoss"": 0.5812,
          ""freshTestingLoss"": 0.5944,
          ""microTestingLoss"": 0.6120,
          ""testingLossCi95"": 0.0052,
          ""testingLossPairedSe"": 0.00265,
          ""testingLossPairedZ"": -2.84,
          ""anchorFreshDrift"": 0.0132,
          ""anchorFreshDriftEma"": 0.0110,
          ""auditTestingLoss"": 0.5780,
          ""liveAuditTestingLoss"": 0.5920,
          ""auditPairedSe"": 0.0024,
          ""auditPairedZ"": -5.83,
          ""testingLossCategories"": {
            ""coding"": { ""category"": ""coding"", ""count"": 16, ""macroLoss"": 0.541, ""microLoss"": 0.552, ""weight"": 0.25 },
            ""local_aide"": { ""count"": 8, ""macroLoss"": 0.492, ""microLoss"": 0.498, ""weight"": 0.20 },
            ""bad_entry"": ""not-an-object""
          }
        }";

        var ts = LanStatsServer.ParseTrainingStatusTolerant(raw);
        Assert.Equal(2, ts.EvalSchemaVersion);
        Assert.Equal(0.5812, ts.TestingLoss);
        Assert.Equal(0.5944, ts.FreshTestingLoss);
        Assert.Equal(0.6120, ts.MicroTestingLoss);
        Assert.Equal(0.0052, ts.TestingLossCi95);
        Assert.Equal(0.00265, ts.TestingLossPairedSe);
        Assert.Equal(-2.84, ts.TestingLossPairedZ);
        Assert.Equal(0.0132, ts.AnchorFreshDrift);
        Assert.Equal(0.5780, ts.AuditTestingLoss);
        Assert.Equal(0.5920, ts.LiveAuditTestingLoss);
        Assert.Equal(0.0024, ts.AuditPairedSe);
        Assert.Equal(-5.83, ts.AuditPairedZ);
        Assert.Equal(2, ts.TestingLossCategories.Count);
        Assert.Equal(0.541, ts.TestingLossCategories["coding"].MacroLoss);
        Assert.Equal("local_aide", ts.TestingLossCategories["local_aide"].Category);
        Assert.Equal(0.492, ts.TestingLossCategories["local_aide"].MacroLoss);
    }

    [Fact]
    public void ParseTrainingStatusTolerant_ParsesRejectionLoopAndAaDeltaFields()
    {
        string raw = @"
        {
          ""state"": ""paused_rejections"",
          ""candidateVersion"": ""v16"",
          ""consecutiveRejections"": 3,
          ""maxConsecutiveRejections"": 3,
          ""loopHealth"": ""paused_rejections"",
          ""lossHistoryStartStep"": 42,
          ""globalStep"": 320,
          ""completedRounds"": 16,
          ""highestVersionNum"": 14,
          ""lossStepIndices"": [42, 43, 44],
          ""diskWarnings"": [""LOW_DISK (C:\\): 29.2 GB free < 40.0 GB threshold""],
          ""aaProbeDelta"": { ""suiteHash"": ""sha256:abc"", ""probeCount"": 88, ""liveRaw"": 40.0, ""candRaw"": 39.5, ""rawDelta"": -0.5, ""wins"": 2, ""losses"": 3, ""ties"": 83 }
        }";
        var ts = LanStatsServer.ParseTrainingStatusTolerant(raw);
        Assert.Equal("paused_rejections", ts.LoopHealth);
        Assert.Equal("v16", ts.CandidateVersion);
        Assert.Equal(3, ts.ConsecutiveRejections);
        Assert.Equal(42, ts.LossHistoryStartStep);
        Assert.Equal(320, ts.GlobalStep);
        Assert.Equal(16, ts.CompletedRounds);
        Assert.Equal(14, ts.HighestVersionNum);
        Assert.Equal(new[] { 42, 43, 44 }, ts.LossStepIndices);
        Assert.Single(ts.DiskWarnings);
        Assert.NotNull(ts.AaProbeDelta);
        Assert.Equal(88, ts.AaProbeDelta!.ProbeCount);
        Assert.Equal(2, ts.AaProbeDelta.Wins);
        Assert.Equal(3, ts.AaProbeDelta.Losses);
    }
}
