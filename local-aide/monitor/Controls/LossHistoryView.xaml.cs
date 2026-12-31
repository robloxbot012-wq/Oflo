using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Media.Imaging;
using System.Windows.Shapes;
using LocalAideMonitor.Services;
using LocalAideMonitor.Theming;

namespace LocalAideMonitor.Controls;

public partial class LossHistoryView : UserControl
{
    private StatsPoller? _poller;
    private bool _latestRunOnly;
    private CombinedLossSeries _currentSeries = new();

    private const double PadL = 52;
    private const double PadR = 16;
    private const double PadT = 40;
    private const double PadB = 26;
    private double _plotW;
    private double _plotH;
    private double _yMin;
    private double _yMax = 2.5;
    private int _xSpan = 1;
    private Line? _hoverLine;
    private Ellipse? _hoverTrainDot;
    private Ellipse? _hoverTestDot;

    public event Action? PopOutRequested;
    public event Action? ResetCompleted;

    public bool ShowPopOutButton
    {
        get => PopOutButton != null && PopOutButton.Visibility == Visibility.Visible;
        set
        {
            if (PopOutButton != null)
                PopOutButton.Visibility = value ? Visibility.Visible : Visibility.Collapsed;
        }
    }

    public LossHistoryView()
    {
        InitializeComponent();
        Loaded += async (_, _) =>
        {
            ThemeManager.Instance.ThemeChanged += OnThemeChanged;
            if (_poller != null)
                await RefreshFromServerAsync();
        };
        Unloaded += (_, _) => ThemeManager.Instance.ThemeChanged -= OnThemeChanged;
    }

    private void OnThemeChanged(AppAppearance _)
    {
        if (IsLoaded) RenderFromStore();
    }

    private SolidColorBrush ResBrush(string key, Color fallback)
        => TryFindResource(key) as SolidColorBrush ?? new SolidColorBrush(fallback);

    private static SolidColorBrush AlphaBrush(SolidColorBrush src, byte alpha)
        => new(Color.FromArgb(alpha, src.Color.R, src.Color.G, src.Color.B));

    public void AttachPoller(StatsPoller poller)
    {
        _poller = poller;
        if (IsLoaded)
            RenderFromStore();
    }

    private string _lastRenderedHistoryFingerprint = "";

    public void NotifyLiveUpdate()
    {
        if (!IsLoaded || !IsVisible || _poller == null) return;
        var history = _poller.LossHistory.GetSnapshot();
        var latestSession = history.Sessions.Count > 0 ? history.Sessions[^1] : null;
        string fp = $"{history.Sessions.Count}:{latestSession?.SessionId}:{latestSession?.TrainLosses.Count}:{latestSession?.TestLosses.Count}:{latestSession?.UpdatedUtc}:{_latestRunOnly}:{PromotedOnlyCheck?.IsChecked}:{AaV2OnlyCheck?.IsChecked}";
        if (fp == _lastRenderedHistoryFingerprint) return;
        _lastRenderedHistoryFingerprint = fp;
        Dispatcher.BeginInvoke(System.Windows.Threading.DispatcherPriority.Background, new Action(RenderFromStore));
    }

    public async Task RefreshFromServerAsync()
    {
        if (_poller == null || !IsLoaded) return;
        if (RefreshButton != null) RefreshButton.IsEnabled = false;
        try
        {
            await _poller.SyncLossHistoryAsync();
        }
        catch { }
        finally
        {
            if (RefreshButton != null) RefreshButton.IsEnabled = true;
        }
        RenderFromStore();
    }

    public void RenderFromStore()
    {
        if (!IsLoaded || _poller == null || BigLossCanvas == null) return;
        UpdateScopeButtonBrushes();

        bool promotedOnly = PromotedOnlyCheck?.IsChecked == true;
        bool aaV2Only = AaV2OnlyCheck?.IsChecked == true;
        var history = _poller.LossHistory.GetSnapshot();
        _currentSeries = LossHistoryStore.BuildCombinedSeries(
            history,
            latestOnly: _latestRunOnly,
            promotedOnly: promotedOnly,
            movingAvgWindow: 5,
            liveFit: _poller.Latest?.TrainingStatus?.Fit,
            aaV2Only: aaV2Only);
        var d = _currentSeries.Diagnosis;

        string scopeTag = _latestRunOnly
            ? "latest saved run"
            : $"all {d.SessionCount} {(promotedOnly ? "promoted " : "")}{(aaV2Only ? "AA v2 " : "")}saved run(s)";
        SubtitleText.Text = $"Showing {scopeTag} • {d.TotalTrainSteps} cumulative train steps • {d.TotalTestEvals} testing loss evals";
        FooterStatusText.Text = $"Saved JSON: {_poller.LossHistory.StoragePath}";

        // Diagnosis banner
        DiagnosisBadgeText.Text = d.Status.ToUpperInvariant();
        DiagnosisExplanationText.Text = d.Explanation;
        (Color badgeBg, Color borderCol) = d.Severity switch
        {
            "healthy" => (Color.FromRgb(35, 134, 54), Color.FromRgb(46, 160, 67)),
            "danger" => (Color.FromRgb(218, 54, 51), Color.FromRgb(248, 81, 73)),
            "warn" => (Color.FromRgb(158, 106, 3), Color.FromRgb(210, 153, 34)),
            "info" => (Color.FromRgb(31, 111, 235), Color.FromRgb(88, 166, 255)),
            _ => (Color.FromRgb(48, 54, 61), Color.FromRgb(48, 54, 61))
        };
        DiagnosisBadge.Background = new SolidColorBrush(badgeBg);
        DiagnosisBadgeText.Foreground = Brushes.White;
        DiagnosisBanner.BorderBrush = new SolidColorBrush(borderCol);

        // KPI cards
        KpiTrainLoss.Text = d.LatestTrainSmoothed.HasValue ? d.LatestTrainSmoothed.Value.ToString("F4") : "—";
        KpiTrainSub.Text = d.StartTrainSmoothed.HasValue && d.LatestTrainRaw.HasValue
            ? $"Start {d.StartTrainSmoothed.Value:F4} • Raw {d.LatestTrainRaw.Value:F4}"
            : "Waiting for train steps";

        KpiTestLoss.Text = d.LatestTestLoss.HasValue ? d.LatestTestLoss.Value.ToString("F4") : "—";
        if (d.StartTestLoss.HasValue && d.LatestTestLoss.HasValue)
        {
            double delta = d.LatestTestLoss.Value - d.StartTestLoss.Value;
            KpiTestSub.Text = $"Start {d.StartTestLoss.Value:F4} • {delta:+0.0000;-0.0000}";
        }
        else
        {
            KpiTestSub.Text = "Waiting for test evals";
        }

        KpiBestTest.Text = d.BestTestLoss.HasValue ? d.BestTestLoss.Value.ToString("F4") : "—";
        if (d.BestTestLoss.HasValue && d.LatestTestLoss.HasValue)
        {
            double rise = d.LatestTestLoss.Value - d.BestTestLoss.Value;
            KpiBestSub.Text = $"Step {d.BestTestGlobalStep} • +{Math.Max(0, rise):F4} vs latest";
        }
        else
        {
            KpiBestSub.Text = "No test evals yet";
        }

        KpiGap.Text = d.GapTestMinusTrain.HasValue ? $"{d.GapTestMinusTrain.Value:+0.0000;-0.0000}" : "—";
        KpiGapSub.Text = d.GapTestMinusTrain.HasValue
            ? (d.GapTestMinusTrain.Value > 0.25 ? "Test > Train (check overfit)" : "Test <= Train (healthy/tight)")
            : "Need both train & test";

        KpiHistory.Text = $"{d.TotalTrainSteps} steps";
        KpiHistorySub.Text = $"{d.SessionCount} run(s) • {d.TotalTestEvals} test eval(s)";

        DrawBigChart();
        RenderRunsList();
    }

    private void RenderRunsList()
    {
        if (RunsListPanel == null || RunsListCountText == null) return;
        RunsListPanel.Children.Clear();

        var runs = _currentSeries.SessionBoundaries;
        RunsListCountText.Text = runs.Count == 1 ? "1 model" : $"{runs.Count} models";

        if (runs.Count == 0)
        {
            RunsListPanel.Children.Add(new TextBlock
            {
                Text = "No saved model runs yet.",
                FontSize = 11,
                Foreground = ResBrush("TextSecondary", Color.FromRgb(139, 148, 158)),
                Margin = new Thickness(4, 4, 0, 4)
            });
            return;
        }

        var textPrimary = ResBrush("TextPrimary", Color.FromRgb(230, 237, 243));
        var textSecondary = ResBrush("TextSecondary", Color.FromRgb(139, 148, 158));
        var localBrush = ResBrush("SignalLocal", Color.FromRgb(63, 185, 80));
        var tintLocal = ResBrush("TintLocalBg", Color.FromRgb(22, 54, 32));
        var trainBrush = ResBrush("SignalGitHub", Color.FromRgb(188, 140, 255));
        var testBrush = ResBrush("SignalCursor", Color.FromRgb(57, 208, 216));
        var cardElev = ResBrush("SurfaceCardElevated", Color.FromRgb(28, 33, 40));
        var hairline = ResBrush("BorderHairline", Color.FromRgb(48, 54, 61));

        // Show newest trained model/run at top
        for (int i = runs.Count - 1; i >= 0; i--)
        {
            var b = runs[i];
            var rowGrid = new Grid { Margin = new Thickness(4, 3, 4, 3) };
            rowGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1.4, GridUnitType.Star) });
            rowGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(0.75, GridUnitType.Star) });
            rowGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(0.85, GridUnitType.Star) });
            rowGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1.5, GridUnitType.Star) });
            rowGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1.7, GridUnitType.Star) });
            rowGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(0.55, GridUnitType.Star) });

            var nameTb = new TextBlock
            {
                Text = b.Label,
                FontFamily = new FontFamily("Cascadia Mono, Consolas"),
                FontSize = 11,
                FontWeight = FontWeights.SemiBold,
                Foreground = textPrimary,
                VerticalAlignment = VerticalAlignment.Center,
                TextTrimming = TextTrimming.CharacterEllipsis
            };
            Grid.SetColumn(nameTb, 0);
            rowGrid.Children.Add(nameTb);

            var statusRow = new StackPanel { Orientation = Orientation.Horizontal, VerticalAlignment = VerticalAlignment.Center };
            statusRow.Children.Add(new Ellipse
            {
                Width = 6,
                Height = 6,
                Fill = b.Promoted ? localBrush : textSecondary,
                Opacity = b.Promoted ? 1.0 : 0.55,
                Margin = new Thickness(0, 0, 6, 0),
                VerticalAlignment = VerticalAlignment.Center
            });
            statusRow.Children.Add(new TextBlock
            {
                Text = b.Promoted ? "Promoted" : "Run",
                FontSize = 11,
                FontWeight = b.Promoted ? FontWeights.SemiBold : FontWeights.Normal,
                Foreground = b.Promoted ? localBrush : textSecondary
            });
            Grid.SetColumn(statusRow, 1);
            rowGrid.Children.Add(statusRow);

            var timeTb = new TextBlock
            {
                Text = b.DurationText,
                FontFamily = new FontFamily("Cascadia Mono, Consolas"),
                FontSize = 11,
                Foreground = b.ElapsedSec > 0 ? textPrimary : textSecondary,
                VerticalAlignment = VerticalAlignment.Center
            };
            Grid.SetColumn(timeTb, 2);
            rowGrid.Children.Add(timeTb);

            string trainText = b.TrainSteps > 0 && b.StartTrainLoss.HasValue && b.EndTrainLoss.HasValue
                ? $"{b.StartTrainLoss.Value:F3} → {b.EndTrainLoss.Value:F3} ({b.TrainSteps}st)"
                : "—";
            var trainTb = new TextBlock
            {
                Text = trainText,
                FontFamily = new FontFamily("Cascadia Mono, Consolas"),
                FontSize = 11,
                Foreground = b.TrainSteps > 0 ? trainBrush : textSecondary,
                VerticalAlignment = VerticalAlignment.Center,
                TextTrimming = TextTrimming.CharacterEllipsis
            };
            Grid.SetColumn(trainTb, 3);
            rowGrid.Children.Add(trainTb);

            string testText = b.TestEvals > 0 && b.StartTestLoss.HasValue && b.EndTestLoss.HasValue && b.BestTestLoss.HasValue
                ? $"{b.StartTestLoss.Value:F3} → {b.EndTestLoss.Value:F3} (best {b.BestTestLoss.Value:F3})"
                : "—";
            var testTb = new TextBlock
            {
                Text = testText,
                FontFamily = new FontFamily("Cascadia Mono, Consolas"),
                FontSize = 11,
                Foreground = b.TestEvals > 0 ? testBrush : textSecondary,
                VerticalAlignment = VerticalAlignment.Center,
                TextTrimming = TextTrimming.CharacterEllipsis
            };
            Grid.SetColumn(testTb, 4);
            rowGrid.Children.Add(testTb);

            string aaDisplay = b.UnifiedAaScore.HasValue
                ? $"{b.UnifiedAaScore.Value:0.0}"
                : (b.IsLegacyAaScale ? "legacy" : "—");
            string? aaTooltip = b.UnifiedAaScore.HasValue
                ? $"Unified 88-probe AA v2: {b.UnifiedAaScore.Value:0.0}/100" + (b.AaBaseScore.HasValue ? $" (base {b.AaBaseScore.Value:0.0})" : "")
                : (b.IsLegacyAaScale ? $"Legacy pre-v2 suite (not comparable to 88-probe AA v2): raw {b.AaScore!.Value:0.0}" : null);
            var aaTb = new TextBlock
            {
                Text = aaDisplay,
                FontFamily = new FontFamily("Cascadia Mono, Consolas"),
                FontSize = 11,
                Foreground = b.UnifiedAaScore.HasValue ? localBrush : textSecondary,
                HorizontalAlignment = HorizontalAlignment.Right,
                VerticalAlignment = VerticalAlignment.Center,
                ToolTip = aaTooltip
            };
            Grid.SetColumn(aaTb, 5);
            rowGrid.Children.Add(aaTb);

            var rowBorder = new Border
            {
                BorderBrush = AlphaBrush(hairline, 110),
                BorderThickness = new Thickness(0, 0, 0, i > 0 ? 1 : 0),
                Padding = new Thickness(0, 2, 0, 2),
                Child = rowGrid
            };
            RunsListPanel.Children.Add(rowBorder);
        }
    }

    private void DrawBigChart()
    {
        if (!IsLoaded || BigLossCanvas == null) return;

        RenderOptions.SetEdgeMode(BigLossCanvas, EdgeMode.Unspecified);
        BigLossCanvas.Children.Clear();
        _hoverLine = null;
        _hoverTrainDot = null;
        _hoverTestDot = null;

        double totalW = BigLossCanvas.ActualWidth;
        double totalH = BigLossCanvas.ActualHeight;
        if (totalW < 100 || totalH < 80) return;

        _plotW = totalW - PadL - PadR;
        _plotH = totalH - PadT - PadB;
        if (_plotW < 40 || _plotH < 40) return;

        var rawTrain = _currentSeries.RawTrainLosses;
        var smoothTrain = _currentSeries.SmoothedTrainLosses;
        var testPts = _currentSeries.TestPoints;

        var trainBrush = ResBrush("SignalGitHub", Color.FromRgb(188, 140, 255));
        var testBrush = ResBrush("SignalCursor", Color.FromRgb(57, 208, 216));
        var localBrush = ResBrush("SignalLocal", Color.FromRgb(63, 185, 80));
        var labelBrush = ResBrush("TextSecondary", Color.FromRgb(139, 148, 158));
        var gridBrush = ResBrush("ChartGridStroke", Color.FromArgb(45, 139, 148, 158));
        var cardBg = ResBrush("SurfaceCard", Color.FromRgb(22, 27, 34));
        var cardElev = ResBrush("SurfaceCardElevated", Color.FromRgb(28, 33, 40));
        var hairline = ResBrush("BorderHairline", Color.FromRgb(48, 54, 61));
        var tintLocal = ResBrush("TintLocalBg", Color.FromRgb(22, 54, 32));
        var crosshairBrush = ResBrush("ChartCrosshairStroke", Color.FromArgb(140, 240, 246, 252));

        if (rawTrain.Count == 0 && testPts.Count == 0)
        {
            var empty = new TextBlock
            {
                Text = "No saved training or testing loss data matching this filter yet.",
                FontSize = 13,
                Foreground = labelBrush
            };
            Canvas.SetLeft(empty, PadL + 20);
            Canvas.SetTop(empty, PadT + _plotH / 2 - 10);
            BigLossCanvas.Children.Add(empty);
            return;
        }

        // Compute shared Y range across both curves
        var allVals = new List<double>(rawTrain.Count + testPts.Count);
        allVals.AddRange(rawTrain);
        allVals.AddRange(testPts.Select(t => t.Loss));
        double minVal = allVals.Min();
        double maxVal = allVals.Max();
        double spanY = Math.Max(0.2, maxVal - minVal);
        _yMin = Math.Max(0.0, Math.Floor((minVal - spanY * 0.12) * 10.0) / 10.0);
        _yMax = Math.Ceiling((maxVal + spanY * 0.12) * 10.0) / 10.0;
        if (_yMax - _yMin < 0.2) _yMax = _yMin + 0.5;

        int maxTestStep = testPts.Count > 0 ? testPts.Max(t => t.GlobalIndex) : 0;
        _xSpan = Math.Max(1, Math.Max(rawTrain.Count - 1, maxTestStep));

        // 1. Horizontal gridlines & Y-axis labels
        for (int i = 0; i <= 5; i++)
        {
            double frac = i / 5.0;
            double y = PadT + frac * _plotH;
            double val = _yMax - frac * (_yMax - _yMin);
            BigLossCanvas.Children.Add(new Line
            {
                X1 = PadL,
                Y1 = y,
                X2 = PadL + _plotW,
                Y2 = y,
                Stroke = gridBrush,
                StrokeThickness = 1,
                Opacity = i == 5 ? 0.65 : 0.30
            });
            var lbl = new TextBlock
            {
                Text = val.ToString("F2"),
                FontFamily = new FontFamily("Cascadia Mono, Consolas"),
                FontSize = 10.5,
                Foreground = labelBrush
            };
            Canvas.SetLeft(lbl, 4);
            Canvas.SetTop(lbl, y - 7);
            BigLossCanvas.Children.Add(lbl);
        }

        // 1b. Shaded fit-state regions (behind loss curves, skipping warming_up)
        if (_currentSeries.FitRegions != null && _currentSeries.FitRegions.Count > 0)
        {
            var fitHealthyB = ResBrush("FitHealthy", Color.FromRgb(52, 208, 88));
            var fitOverfitB = ResBrush("FitOverfit", Color.FromRgb(255, 105, 97));
            var fitUnderfitB = ResBrush("FitUnderfit", Color.FromRgb(240, 160, 48));
            var fitPlateauB = ResBrush("FitPlateau", Color.FromRgb(71, 163, 255));

            foreach (var reg in _currentSeries.FitRegions)
            {
                if (string.Equals(reg.State, "warming_up", StringComparison.OrdinalIgnoreCase)) continue;
                var baseBrush = reg.State.ToLowerInvariant() switch
                {
                    "healthy" => fitHealthyB,
                    "overfitting" => fitOverfitB,
                    "underfitting" => fitUnderfitB,
                    "plateau" => fitPlateauB,
                    _ => labelBrush
                };
                double x0 = MapX(Math.Max(0, reg.GlobalStartStep));
                double x1 = MapX(Math.Max(reg.GlobalStartStep, reg.GlobalEndStep));
                double w = Math.Max(4.0, x1 - x0);
                var rect = new Rectangle
                {
                    Width = w,
                    Height = _plotH,
                    Fill = AlphaBrush(baseBrush, reg.IsPartial ? (byte)16 : (byte)32),
                    Stroke = reg.IsPartial ? AlphaBrush(baseBrush, 80) : null,
                    StrokeThickness = reg.IsPartial ? 1 : 0,
                    StrokeDashArray = reg.IsPartial ? new DoubleCollection { 3, 2 } : null,
                    IsHitTestVisible = false
                };
                Canvas.SetLeft(rect, x0);
                Canvas.SetTop(rect, PadT);
                BigLossCanvas.Children.Add(rect);
            }
        }

        // 1c. Auto-correction / revert markers at top of chart
        if (_currentSeries.CorrectionMarkers != null && _currentSeries.CorrectionMarkers.Count > 0)
        {
            var warnB = ResBrush("FitUnderfit", Color.FromRgb(240, 160, 48));
            var errB = ResBrush("FitOverfit", Color.FromRgb(255, 105, 97));
            foreach (var cm in _currentSeries.CorrectionMarkers)
            {
                double cx = MapX(Math.Max(0, cm.GlobalIndex));
                bool isRevert = string.Equals(cm.Kind, "revert", StringComparison.OrdinalIgnoreCase);
                var strokeB = isRevert ? errB : warnB;
                BigLossCanvas.Children.Add(new Line
                {
                    X1 = cx, Y1 = PadT, X2 = cx, Y2 = PadT + _plotH,
                    Stroke = AlphaBrush(strokeB, 110),
                    StrokeThickness = 1,
                    StrokeDashArray = new DoubleCollection { 2, 3 },
                    IsHitTestVisible = false
                });
                var pill = new Border
                {
                    Background = cardElev,
                    BorderBrush = strokeB,
                    BorderThickness = new Thickness(1),
                    CornerRadius = new CornerRadius(6),
                    Padding = new Thickness(5, 1, 5, 1),
                    ToolTip = cm.Label,
                    Child = new TextBlock
                    {
                        Text = isRevert ? $"↺ R{cm.Round}" : $"⚡ R{cm.Round}",
                        FontSize = 9.5,
                        FontWeight = FontWeights.SemiBold,
                        Foreground = strokeB
                    }
                };
                Canvas.SetLeft(pill, Math.Min(PadL + _plotW - 44, cx + 3));
                Canvas.SetTop(pill, PadT + 2);
                BigLossCanvas.Children.Add(pill);
            }
        }

        // 2. Session/version dividers + training time & AA badges (capped at 2 rows to protect plot area)
        var boundBrush = AlphaBrush(labelBrush, 95);
        var promoBrush = AlphaBrush(localBrush, 160);
        double[] rowRightEdge = { -1, -1 };
        foreach (var b in _currentSeries.SessionBoundaries)
        {
            double x = MapX(b.GlobalIndex);
            if (b.GlobalIndex > 0)
            {
                BigLossCanvas.Children.Add(new Line
                {
                    X1 = x,
                    Y1 = PadT,
                    X2 = x,
                    Y2 = PadT + _plotH,
                    Stroke = b.Promoted ? promoBrush : boundBrush,
                    StrokeThickness = 1.15,
                    StrokeDashArray = new DoubleCollection { 4, 4 }
                });
            }

            var badgeParts = new List<string> { b.Label };
            if (b.ElapsedSec > 0) badgeParts.Add(b.DurationText);
            if (b.UnifiedAaScore.HasValue) badgeParts.Add($"AAv2 {b.UnifiedAaScore.Value:0.#}");
            string badgeText = string.Join(" • ", badgeParts);

            string trainTip = b.TrainSteps > 0 && b.StartTrainLoss.HasValue && b.EndTrainLoss.HasValue
                ? $"{b.StartTrainLoss.Value:F4} → {b.EndTrainLoss.Value:F4} ({b.TrainSteps} steps)"
                : "No train steps";
            string testTip = b.TestEvals > 0 && b.StartTestLoss.HasValue && b.EndTestLoss.HasValue && b.BestTestLoss.HasValue
                ? $"{b.StartTestLoss.Value:F4} → {b.EndTestLoss.Value:F4} (best {b.BestTestLoss.Value:F4}, {b.TestEvals} evals)"
                : "No test evals";
            string statusTip = b.Promoted ? "Promoted" : "Not promoted";
            string aaTip = b.UnifiedAaScore.HasValue
                ? $"\nAA Score (v2 88-probe): {b.UnifiedAaScore.Value:0.0}/100"
                : (b.IsLegacyAaScale ? $"\nAA Score: legacy pre-v2 suite ({b.AaScore!.Value:0.0} — different scale)" : "");
            string fullTip = $"{b.Label} ({statusTip})\nTrain Time: {b.DurationText}\nTrain Loss: {trainTip}\nTesting Loss: {testTip}{aaTip}";

            var tagBorder = new Border
            {
                Background = b.Promoted ? tintLocal : cardElev,
                BorderBrush = b.Promoted ? localBrush : hairline,
                BorderThickness = new Thickness(1),
                CornerRadius = new CornerRadius(6),
                Padding = new Thickness(6, 1, 6, 1),
                ToolTip = fullTip,
                Child = new TextBlock
                {
                    Text = badgeText,
                    FontFamily = new FontFamily("Cascadia Mono, Consolas"),
                    FontSize = 10.0,
                    Foreground = b.Promoted ? localBrush : labelBrush
                }
            };
            double estW = Math.Max(78, badgeText.Length * 6.3 + 12);
            double left = Math.Clamp(x + 4, PadL + 2, Math.Max(PadL + 2, PadL + _plotW - estW));
            int chosenRow = 0;
            for (int r = 0; r < rowRightEdge.Length; r++)
            {
                if (left >= rowRightEdge[r] + 4)
                {
                    chosenRow = r;
                    break;
                }
                if (r == rowRightEdge.Length - 1)
                {
                    chosenRow = Array.IndexOf(rowRightEdge, rowRightEdge.Min());
                }
            }
            rowRightEdge[chosenRow] = left + estW;
            Canvas.SetLeft(tagBorder, left);
            Canvas.SetTop(tagBorder, 2 + chosenRow * 18);
            BigLossCanvas.Children.Add(tagBorder);
        }

        // 3. Best testing loss reference line
        if (_currentSeries.Diagnosis.BestTestLoss.HasValue)
        {
            double bestY = MapY(_currentSeries.Diagnosis.BestTestLoss.Value);
            BigLossCanvas.Children.Add(new Line
            {
                X1 = PadL,
                Y1 = bestY,
                X2 = PadL + _plotW,
                Y2 = bestY,
                Stroke = AlphaBrush(localBrush, 160),
                StrokeThickness = 1.2,
                StrokeDashArray = new DoubleCollection { 6, 4 }
            });
            var bestTag = new TextBlock
            {
                Text = $"best test {_currentSeries.Diagnosis.BestTestLoss.Value:F4}",
                FontFamily = new FontFamily("Cascadia Mono, Consolas"),
                FontSize = 10.5,
                Foreground = localBrush
            };
            Canvas.SetLeft(bestTag, PadL + _plotW - 130);
            Canvas.SetTop(bestTag, Math.Max(PadT + 2, bestY - 15));
            BigLossCanvas.Children.Add(bestTag);
        }

        // 4. Shaded generalization gap polygon (monotonically sorted by GlobalIndex to prevent bowtie artifacts)
        var orderedTestPts = testPts
            .OrderBy(tp => tp.GlobalIndex)
            .GroupBy(tp => tp.GlobalIndex)
            .Select(g => g.Last())
            .ToList();
        if (smoothTrain.Count >= 2 && orderedTestPts.Count >= 2)
        {
            var upperPts = new List<Point>(orderedTestPts.Count);
            var lowerPts = new List<Point>(orderedTestPts.Count);
            foreach (var tp in orderedTestPts)
            {
                int idx = Math.Clamp(tp.GlobalIndex, 0, smoothTrain.Count - 1);
                double x = MapX(tp.GlobalIndex);
                upperPts.Add(new Point(x, MapY(smoothTrain[idx])));
                lowerPts.Add(new Point(x, MapY(tp.Loss)));
            }
            var poly = new Polygon
            {
                Fill = AlphaBrush(testBrush, 28),
                StrokeThickness = 0
            };
            foreach (var p in upperPts) poly.Points.Add(p);
            for (int i = lowerPts.Count - 1; i >= 0; i--) poly.Points.Add(lowerPts[i]);
            BigLossCanvas.Children.Add(poly);
        }

        // 5. Raw per-step Training Loss trace (or single-step dot on step 1)
        if (ShowRawCheck?.IsChecked == true && rawTrain.Count == 1)
        {
            var p = new Point(MapX(0), MapY(rawTrain[0]));
            var dot = new Ellipse { Width = 7.5, Height = 7.5, Fill = trainBrush, Stroke = cardBg, StrokeThickness = 1.4 };
            Canvas.SetLeft(dot, p.X - 3.75);
            Canvas.SetTop(dot, p.Y - 3.75);
            BigLossCanvas.Children.Add(dot);
        }
        else if (ShowRawCheck?.IsChecked == true && rawTrain.Count >= 2)
        {
            var pts = new List<Point>(rawTrain.Count);
            for (int i = 0; i < rawTrain.Count; i++)
                pts.Add(new Point(MapX(i), MapY(rawTrain[i])));

            BigLossCanvas.Children.Add(new Polyline
            {
                Points = new PointCollection(pts),
                Stroke = AlphaBrush(trainBrush, 80),
                StrokeThickness = 1.2,
                StrokeLineJoin = PenLineJoin.Round,
                StrokeStartLineCap = PenLineCap.Round,
                StrokeEndLineCap = PenLineCap.Round
            });
        }

        // 6. Smoothed Training Loss curve + soft vertical gradient area
        if (ShowSmoothCheck?.IsChecked == true && smoothTrain.Count >= 2)
        {
            var pts = new List<Point>(smoothTrain.Count);
            for (int i = 0; i < smoothTrain.Count; i++)
                pts.Add(new Point(MapX(i), MapY(smoothTrain[i])));

            var areaGrad = new LinearGradientBrush { StartPoint = new Point(0, 0), EndPoint = new Point(0, 1) };
            areaGrad.GradientStops.Add(new GradientStop(Color.FromArgb(46, trainBrush.Color.R, trainBrush.Color.G, trainBrush.Color.B), 0.0));
            areaGrad.GradientStops.Add(new GradientStop(Color.FromArgb(0, trainBrush.Color.R, trainBrush.Color.G, trainBrush.Color.B), 1.0));
            BigLossCanvas.Children.Add(new System.Windows.Shapes.Path
            {
                Data = Views.LocalChartRenderer.BuildMonotoneBezierPath(pts, true, PadT + _plotH),
                Fill = areaGrad
            });

            BigLossCanvas.Children.Add(new System.Windows.Shapes.Path
            {
                Data = BuildSmoothPath(pts),
                Stroke = trainBrush,
                StrokeThickness = 2.4,
                StrokeLineJoin = PenLineJoin.Round,
                StrokeStartLineCap = PenLineCap.Round,
                StrokeEndLineCap = PenLineCap.Round
            });
        }

        // 7. Testing Loss curve + circular markers (ordered monotonically by X to prevent backtrack zigzags)
        if (testPts.Count > 0)
        {
            var tScreen = testPts
                .OrderBy(tp => tp.GlobalIndex)
                .GroupBy(tp => tp.GlobalIndex)
                .Select(g => g.Last())
                .Select(tp => new Point(MapX(tp.GlobalIndex), MapY(tp.Loss)))
                .ToList();
            if (tScreen.Count >= 2)
            {
                BigLossCanvas.Children.Add(new System.Windows.Shapes.Path
                {
                    Data = BuildSmoothPath(tScreen),
                    Stroke = testBrush,
                    StrokeThickness = 2.5,
                    StrokeLineJoin = PenLineJoin.Round,
                    StrokeStartLineCap = PenLineCap.Round,
                    StrokeEndLineCap = PenLineCap.Round
                });
            }

            foreach (var p in tScreen)
            {
                var dot = new Ellipse
                {
                    Width = 8.5,
                    Height = 8.5,
                    Fill = testBrush,
                    Stroke = cardBg,
                    StrokeThickness = 1.6
                };
                Canvas.SetLeft(dot, p.X - 4.25);
                Canvas.SetTop(dot, p.Y - 4.25);
                BigLossCanvas.Children.Add(dot);
            }
        }

        // 8. X-axis step ticks
        int tickCount = Math.Min(6, Math.Max(2, _xSpan));
        for (int i = 0; i <= tickCount; i++)
        {
            double frac = i / (double)tickCount;
            int stepVal = (int)Math.Round(frac * _xSpan);
            double x = PadL + frac * _plotW;
            var lbl = new TextBlock
            {
                Text = $"step {stepVal}",
                FontFamily = new FontFamily("Cascadia Mono, Consolas"),
                FontSize = 10.5,
                Foreground = labelBrush
            };
            Canvas.SetLeft(lbl, Math.Clamp(x - 18, PadL, PadL + _plotW - 44));
            Canvas.SetTop(lbl, PadT + _plotH + 6);
            BigLossCanvas.Children.Add(lbl);
        }

        // 9. Interactive crosshair elements
        _hoverLine = new Line
        {
            Y1 = PadT,
            Y2 = PadT + _plotH,
            Stroke = crosshairBrush,
            StrokeThickness = 1,
            StrokeDashArray = new DoubleCollection { 3, 3 },
            Visibility = Visibility.Collapsed
        };
        _hoverTrainDot = new Ellipse
        {
            Width = 9,
            Height = 9,
            Fill = trainBrush,
            Stroke = cardBg,
            StrokeThickness = 1.6,
            Visibility = Visibility.Collapsed
        };
        _hoverTestDot = new Ellipse
        {
            Width = 10,
            Height = 10,
            Fill = testBrush,
            Stroke = cardBg,
            StrokeThickness = 1.5,
            Visibility = Visibility.Collapsed
        };
        BigLossCanvas.Children.Add(_hoverLine);
        BigLossCanvas.Children.Add(_hoverTrainDot);
        BigLossCanvas.Children.Add(_hoverTestDot);
    }

    private double MapX(int step)
    {
        double frac = _xSpan > 0 ? Math.Clamp(step / (double)_xSpan, 0.0, 1.0) : 0.0;
        return PadL + frac * _plotW;
    }

    private double MapY(double val)
    {
        double frac = (_yMax > _yMin) ? Math.Clamp((val - _yMin) / (_yMax - _yMin), 0.0, 1.0) : 0.0;
        return PadT + (1.0 - frac) * _plotH;
    }

    private static PathGeometry BuildSmoothPath(List<Point> pts)
        => Views.LocalChartRenderer.BuildMonotoneBezierPath(pts, false, 0);

    public string? ExportPngToFile(string? tag = null)
    {
        try
        {
            if (ChartExportContainer == null || ChartExportContainer.ActualWidth < 50 || ChartExportContainer.ActualHeight < 50)
                return null;

            HideHover();
            ChartExportContainer.UpdateLayout();
            double dpi = 192.0;
            double scale = dpi / 96.0;
            int w = Math.Max(1, (int)Math.Ceiling(ChartExportContainer.ActualWidth * scale));
            int h = Math.Max(1, (int)Math.Ceiling(ChartExportContainer.ActualHeight * scale));
            var rtb = new RenderTargetBitmap(w, h, dpi, dpi, PixelFormats.Pbgra32);
            rtb.Render(ChartExportContainer);

            var dir = System.IO.Path.Combine(
                Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
                "local-aide", "state", "graphs");
            Directory.CreateDirectory(dir);
            string prefix = string.IsNullOrWhiteSpace(tag) ? "loss-graph" : $"loss-graph-{tag}";
            var outPath = System.IO.Path.Combine(dir, $"{prefix}-{DateTime.Now:yyyyMMdd-HHmmss}.png");
            var enc = new PngBitmapEncoder();
            enc.Frames.Add(BitmapFrame.Create(rtb));
            using (var fs = File.Create(outPath))
            {
                enc.Save(fs);
            }
            if (FooterStatusText != null)
                FooterStatusText.Text = $"Saved PNG -> {outPath}";
            return outPath;
        }
        catch (Exception ex)
        {
            if (FooterStatusText != null)
                FooterStatusText.Text = $"PNG export failed: {ex.Message}";
            return null;
        }
    }

    private void BigLossCanvas_MouseMove(object sender, MouseEventArgs e)
    {
        if (_hoverLine == null || _plotW < 20) return;
        var pos = e.GetPosition(BigLossCanvas);
        if (pos.X < PadL || pos.X > PadL + _plotW || pos.Y < PadT || pos.Y > PadT + _plotH)
        {
            HideHover();
            return;
        }

        double frac = (pos.X - PadL) / _plotW;
        int step = (int)Math.Round(frac * _xSpan);
        double snapX = MapX(step);

        _hoverLine.X1 = snapX;
        _hoverLine.X2 = snapX;
        _hoverLine.Visibility = Visibility.Visible;

        string sessLbl = (step >= 0 && step < _currentSeries.StepSessionLabels.Count)
            ? _currentSeries.StepSessionLabels[step]
            : "";

        string trainStr = "—";
        if (_currentSeries.SmoothedTrainLosses.Count > 0)
        {
            int ti = Math.Clamp(step, 0, _currentSeries.SmoothedTrainLosses.Count - 1);
            double sm = _currentSeries.SmoothedTrainLosses[ti];
            double rw = _currentSeries.RawTrainLosses[ti];
            trainStr = $"{sm:F4} (raw {rw:F4})";
            if (_hoverTrainDot != null)
            {
                Canvas.SetLeft(_hoverTrainDot, MapX(ti) - 4);
                Canvas.SetTop(_hoverTrainDot, MapY(sm) - 4);
                _hoverTrainDot.Visibility = Visibility.Visible;
            }
        }

        string testStr = "—";
        if (_currentSeries.TestPoints.Count > 0)
        {
            var nearest = _currentSeries.TestPoints.OrderBy(tp => Math.Abs(tp.GlobalIndex - step)).First();
            testStr = $"{nearest.Loss:F4} (@step {nearest.GlobalIndex})";
            if (_hoverTestDot != null)
            {
                Canvas.SetLeft(_hoverTestDot, MapX(nearest.GlobalIndex) - 5);
                Canvas.SetTop(_hoverTestDot, MapY(nearest.Loss) - 5);
                _hoverTestDot.Visibility = Visibility.Visible;
            }
        }

        string fitHover = "";
        if (_currentSeries.FitRegions != null)
        {
            var reg = _currentSeries.FitRegions.LastOrDefault(r => step >= r.GlobalStartStep && step <= r.GlobalEndStep);
            if (reg != null)
            {
                fitHover = $"  •  Fit: {LossHistoryStore.FormatFitLabel(reg.State, reg.Subtype)} ({(int)Math.Round(reg.Confidence * 100)}%{(reg.IsPartial ? ", partial" : "")})";
            }
        }

        HoverReadoutText.Text = $"Step {step}{(string.IsNullOrEmpty(sessLbl) ? "" : $" [{sessLbl}]")}  •  Train {trainStr}  •  Test {testStr}{fitHover}";
    }

    private void BigLossCanvas_MouseLeave(object sender, MouseEventArgs e) => HideHover();

    private void HideHover()
    {
        if (_hoverLine != null) _hoverLine.Visibility = Visibility.Collapsed;
        if (_hoverTrainDot != null) _hoverTrainDot.Visibility = Visibility.Collapsed;
        if (_hoverTestDot != null) _hoverTestDot.Visibility = Visibility.Collapsed;
        if (HoverReadoutText != null)
            HoverReadoutText.Text = "Hover over graph to inspect exact step & testing loss";
    }

    private void BigLossCanvas_SizeChanged(object sender, SizeChangedEventArgs e)
    {
        if (!IsLoaded) return;
        DrawBigChart();
    }

    private void PlotOption_Changed(object sender, RoutedEventArgs e)
    {
        if (!IsLoaded) return;
        DrawBigChart();
    }

    private void FilterOption_Changed(object sender, RoutedEventArgs e)
    {
        if (!IsLoaded) return;
        RenderFromStore();
    }

    private void UpdateScopeButtonBrushes()
    {
        var activeBrush = ResBrush("SurfaceControlHover", Color.FromRgb(55, 55, 63));
        if (AllRunsButton != null)
            AllRunsButton.Background = _latestRunOnly ? Brushes.Transparent : activeBrush;
        if (LatestRunButton != null)
            LatestRunButton.Background = _latestRunOnly ? activeBrush : Brushes.Transparent;
    }

    private void AllRunsButton_Click(object sender, RoutedEventArgs e)
    {
        _latestRunOnly = false;
        UpdateScopeButtonBrushes();
        RenderFromStore();
    }

    private void LatestRunButton_Click(object sender, RoutedEventArgs e)
    {
        _latestRunOnly = true;
        UpdateScopeButtonBrushes();
        RenderFromStore();
    }

    public async Task<bool> PromptAndResetAsync()
    {
        if (_poller == null) return false;
        var owner = Window.GetWindow(this);
        var confirm = owner != null
            ? MessageBox.Show(
                owner,
                "Reset all saved Training & Testing Loss history?\n\nThis clears the loss graph locally and on Host PC. Trained LoRA adapters and models are NOT deleted.",
                "Reset Training & Testing Loss Graph",
                MessageBoxButton.YesNo,
                MessageBoxImage.Warning)
            : MessageBox.Show(
                "Reset all saved Training & Testing Loss history?\n\nThis clears the loss graph locally and on Host PC. Trained LoRA adapters and models are NOT deleted.",
                "Reset Training & Testing Loss Graph",
                MessageBoxButton.YesNo,
                MessageBoxImage.Warning);
        if (confirm != MessageBoxResult.Yes) return false;

        if (ResetButton != null) ResetButton.IsEnabled = false;
        if (RefreshButton != null) RefreshButton.IsEnabled = false;
        try
        {
            var (remoteOk, err) = await _poller.ResetLossHistoryAsync();
            HideHover();
            if (IsLoaded) RenderFromStore();
            if (FooterStatusText != null)
            {
                FooterStatusText.Text = remoteOk
                    ? "Loss graph reset (local & Host PC cleared)."
                    : $"Loss graph reset locally (Host PC sync note: {err ?? "offline"}).";
            }
            ResetCompleted?.Invoke();
            return true;
        }
        finally
        {
            if (ResetButton != null) ResetButton.IsEnabled = true;
            if (RefreshButton != null) RefreshButton.IsEnabled = true;
        }
    }

    private async void RefreshButton_Click(object sender, RoutedEventArgs e)
    {
        try { await RefreshFromServerAsync(); }
        catch (Exception ex) { System.Diagnostics.Trace.WriteLine($"[LossHistoryView] RefreshButton_Click error: {ex.Message}"); }
    }

    private async void ResetButton_Click(object sender, RoutedEventArgs e)
    {
        try { await PromptAndResetAsync(); }
        catch (Exception ex) { System.Diagnostics.Trace.WriteLine($"[LossHistoryView] ResetButton_Click error: {ex.Message}"); }
    }
    private void SavePngButton_Click(object sender, RoutedEventArgs e) => ExportPngToFile();
    private void PopOutButton_Click(object sender, RoutedEventArgs e) => PopOutRequested?.Invoke();
}
