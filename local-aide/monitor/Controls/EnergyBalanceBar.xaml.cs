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

        LensSegmented.SetItems("All", "Output", "Uncached");
        LensSegmented.SelectIndex(0, raiseEvent: false);
        LensSegmented.SelectionChanged += idx =>
        {
            _lens = idx switch
            {
                1 => ShareLens.Output,
                2 => ShareLens.Uncached,
                _ => ShareLens.All
            };
            RenderLens();
        };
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
            ShareLens.All => $"Local vs. Cloud Tokens ({win})",
            ShareLens.Output => $"Local vs. Cloud Output ({win})",
            _ => $"Local vs. Cloud Uncached ({win})"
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
            ShareLens.All => "Includes prompt cache reads",
            ShareLens.Output => "Newly generated output only",
            _ => "Excludes cloud cache reads"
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
