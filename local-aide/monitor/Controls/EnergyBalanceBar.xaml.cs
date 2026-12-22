using System;
using System.Globalization;
using System.Linq;
using System.Windows;
using System.Windows.Controls;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;
using LocalAideMonitor.Motion;

namespace LocalAideMonitor.Controls;

public partial class EnergyBalanceBar : UserControl
{
    private enum ShareLens { All, Output, Uncached }

    private readonly ProvenanceBadge _badge = new();
    private readonly SpringChannel _localFracSpring;
    private readonly SpringChannel _gemFracSpring;

    private ShareLens _lens = ShareLens.All;
    private WindowAggregate? _lastAgg;
    private string _lastWindowLabel = "7D";
    private double _targetLocal;
    private double _targetGem;
    private double _targetOther;
    private bool _hasAnimatedOnce;

    public EnergyBalanceBar()
    {
        InitializeComponent();
        ProvenanceSlot.Content = _badge;

        _localFracSpring = new SpringChannel(0.0, _ => ApplySegmentWidths(), SpringSpec.UiDefault, 0.0005, 0.005);
        _gemFracSpring = new SpringChannel(0.0, _ => ApplySegmentWidths(), SpringSpec.UiDefault, 0.0005, 0.005);
        HighlightLensButtons();
    }

    public void Update(WindowAggregate agg, string windowLabel)
    {
        _lastAgg = agg;
        _lastWindowLabel = windowLabel;
        RenderLens();
    }

    private void RenderLens()
    {
        if (_lastAgg == null) return;
        var agg = _lastAgg;
        string win = _lastWindowLabel.ToUpperInvariant();

        TitleLabel.Text = _lens switch
        {
            ShareLens.All => $"LOCAL VS. CLOUD ALL PROCESSED TOKENS ({win})",
            ShareLens.Output => $"LOCAL VS. CLOUD GENERATED OUTPUT TOKENS ({win})",
            _ => $"LOCAL VS. CLOUD UNCACHED MAIN TOKENS ({win})"
        };
        _badge.SetProvenance(agg.OverallCloudProvenance);

        long loc = _lens switch
        {
            ShareLens.All => agg.LocalTotals.TotalTokens,
            ShareLens.Output => agg.LocalTotals.OutputTokens,
            _ => agg.LocalTotals.MainTokens
        };
        long cld = _lens switch
        {
            ShareLens.All => agg.CloudTotals.TotalTokens,
            ShareLens.Output => agg.CloudTotals.OutputTokens,
            _ => agg.CloudTotals.MainTokens
        };
        long grand = loc + cld;

        double locPct = grand > 0 ? Math.Clamp((loc * 100.0) / grand, 0.0, 100.0) : 0.0;
        double cldPct = grand > 0 ? Math.Clamp(100.0 - locPct, 0.0, 100.0) : 0.0;

        LocalShareBig.Text = locPct.ToString("0.0", CultureInfo.InvariantCulture) + "%";
        LocalTokensSubtitle.Text = $" Local ({Formatters.FormatCount(loc)})";
        CloudShareBig.Text = cldPct.ToString("0.0", CultureInfo.InvariantCulture) + "%";
        CloudTokensSubtitle.Text = $" Cloud ({Formatters.FormatCount(cld)})";

        long totalCache = agg.LocalTotals.CacheReadTokens + agg.CloudTotals.CacheReadTokens;
        SavingsText.Text = $"Cache Read: {Formatters.FormatCount(totalCache)} · Saved ~{Formatters.FormatCost(agg.EstimatedCloudSavingsUsd)}";

        var agSum = agg.ToolSummaries.FirstOrDefault(t => t.Tool == AiTool.Antigravity);
        var gemSum = agg.ToolSummaries.FirstOrDefault(t => t.Tool == AiTool.GeminiCli);

        long PickTool(ProviderSummary? s) => s == null ? 0 : _lens switch
        {
            ShareLens.All => s.Totals.TotalTokens,
            ShareLens.Output => s.Totals.OutputTokens,
            _ => s.Totals.MainTokens
        };

        long geminiTotal = PickTool(agSum) + PickTool(gemSum);
        long otherTok = Math.Max(0, cld - geminiTotal);

        string cloudCostStr = Formatters.FormatCost(agg.CloudTotals.EffectiveCostUsd, agg.CloudTotals.HasEstimatedCost);
        LegendLocal.Text = $"Local-Aide {Formatters.FormatCount(loc)} ($0 API · ~{Formatters.FormatCost(agg.EstimatedCloudSavingsUsd)} cloud eq)";
        LegendGemini.Text = $"Antigravity / Gemini {Formatters.FormatCount(geminiTotal)} ({cloudCostStr} API eq)";
        LensNoteText.Text = _lens switch
        {
            ShareLens.All => "Includes prompt cache reads on both sides (apples-to-apples)",
            ShareLens.Output => "Pure newly generated output tokens only (apples-to-apples)",
            _ => "Excludes cloud cache reads; local multi-step agents include KV prompt replay"
        };

        if (grand <= 0)
        {
            _targetLocal = _targetGem = _targetOther = 0.0;
        }
        else
        {
            _targetLocal = loc / (double)grand;
            _targetGem = geminiTotal / (double)grand;
            _targetOther = otherTok / (double)grand;
        }

        if (!_hasAnimatedOnce)
        {
            _localFracSpring.SetImmediate(_targetLocal);
            _gemFracSpring.SetImmediate(_targetGem);
            _hasAnimatedOnce = true;
            ApplySegmentWidths();
        }
        else
        {
            _localFracSpring.SetTarget(_targetLocal);
            _gemFracSpring.SetTarget(_targetGem);
        }
    }

    private void LensBtn_Click(object sender, RoutedEventArgs e)
    {
        if (sender is Button b && b.Tag is string tag && Enum.TryParse<ShareLens>(tag, out var next))
        {
            _lens = next;
            HighlightLensButtons();
            RenderLens();
        }
    }

    private void HighlightLensButtons()
    {
        SetBtnActive(LensAllBtn, _lens == ShareLens.All);
        SetBtnActive(LensOutputBtn, _lens == ShareLens.Output);
        SetBtnActive(LensUncachedBtn, _lens == ShareLens.Uncached);
    }

    private static void SetBtnActive(Button? btn, bool active)
    {
        if (btn == null) return;
        btn.SetResourceReference(Button.BackgroundProperty, active ? "TerminalInvertBg" : "SurfaceControl");
        btn.SetResourceReference(Button.ForegroundProperty, active ? "TerminalInvertFg" : "TextPrimary");
        btn.SetResourceReference(Button.BorderBrushProperty, active ? "BorderActive" : "BorderHairline");
    }

    private void BarHostGrid_SizeChanged(object sender, SizeChangedEventArgs e)
    {
        double w = BarHostGrid.ActualWidth;
        if (w > 0)
        {
            Canvas.SetLeft(Tick25, w * 0.25);
            Canvas.SetLeft(Tick50, w * 0.50);
            Canvas.SetLeft(Tick75, w * 0.75);
        }
        ApplySegmentWidths();
    }

    private void ApplySegmentWidths()
    {
        double w = BarHostGrid.ActualWidth;
        if (w <= 0) return;

        double lW = Math.Clamp(_localFracSpring.Value, 0, 1) * w;
        double gW = Math.Clamp(_gemFracSpring.Value, 0, 1) * w;
        double oW = Math.Max(0.0, w - (lW + gW)) * (_targetOther > 0.001 ? 1.0 : 0.0);

        LocalSegment.Width = lW;
        GeminiSegment.Width = gW;
        OtherCloudSegment.Width = oW;
    }
}
