using System.Windows;
using System.Windows.Automation;
using System.Windows.Controls;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Controls;

public partial class ProvenanceBadge : UserControl
{
    public ProvenanceBadge()
    {
        InitializeComponent();
        SetProvenance(DataProvenance.Unavailable);
    }

    public void SetProvenance(DataProvenance provenance, string? tooltipDetail = null)
    {
        var (glyph, label, fgKey, bgKey, defaultTip) = provenance switch
        {
            DataProvenance.Exact => ("✓", "Exact", "SignalLocal", "TintLocalBg", "Measured directly from local token logs or imported CSV."),
            DataProvenance.Estimated => ("~", "Est.", "SignalWarning", "TintWarningBg", "Estimated conservatively from local tracking database because provider does not store billing tokens locally."),
            DataProvenance.Hybrid => ("◐", "Hybrid", "SignalCloud", "TintBlueBg", "Mix of measured local token logs and estimated entries."),
            _ => ("○", "None", "TextTertiary", "SurfaceControl", "No local data detected for this source.")
        };

        GlyphText.Text = glyph;
        LabelText.Text = label;

        PillBorder.SetResourceReference(Border.BackgroundProperty, bgKey);
        PillBorder.SetResourceReference(Border.BorderBrushProperty, "BorderHairline");
        GlyphText.SetResourceReference(TextBlock.ForegroundProperty, fgKey);
        LabelText.SetResourceReference(TextBlock.ForegroundProperty, fgKey);

        string tip = string.IsNullOrWhiteSpace(tooltipDetail) ? defaultTip : tooltipDetail;
        ToolTip = tip;
        AutomationProperties.SetName(this, $"{label} provenance: {tip}");
    }
}
