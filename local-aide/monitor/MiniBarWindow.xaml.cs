using System;
using System.Windows;
using System.Windows.Input;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;
using LocalAideMonitor.Motion;
using LocalAideMonitor.Services;
using LocalAideMonitor.Theming;

namespace LocalAideMonitor;

public partial class MiniBarWindow : Window
{
    private const double CollapsedHeight = 64.0;
    private const double ExpandedHeight = 118.0;

    private readonly Action _openDashboard;
    private readonly MiniBarDragController _dragController;
    private readonly SpringChannel _heightSpring;

    private StatsSnapshot _lastStats = new();
    private CloudDashboardSnapshot _lastCloud = CloudDashboardSnapshot.Empty;
    private bool _expanded;
    private double _lastAnchorTop;

    public MiniBarWindow(StatsPoller poller, Action openDashboard, CloudTelemetryCoordinator? cloudCoord = null)
    {
        InitializeComponent();
        _openDashboard = openDashboard;

        Left = SystemParameters.WorkArea.Right - Width - 20;
        Top = SystemParameters.WorkArea.Bottom - Height - 20;
        _lastAnchorTop = Top;

        ThemeManager.Instance.RegisterWindow(this, BackdropKind.None);
        _dragController = new MiniBarDragController(this, onClickWithoutDrag: null);
        _heightSpring = new SpringChannel(CollapsedHeight, OnHeightSpringStep, SpringSpec.UiDefault, 0.25, 0.5);

        poller.SnapshotUpdated += snap => Dispatcher.BeginInvoke(new Action(() =>
        {
            _lastStats = snap;
            Render();
        }));

        if (cloudCoord != null)
        {
            _lastCloud = cloudCoord.Latest;
            cloudCoord.SnapshotUpdated += snap => Dispatcher.BeginInvoke(new Action(() =>
            {
                _lastCloud = snap;
                Render();
            }));
        }
        Render();
    }

    private void OnHeightSpringStep(double h)
    {
        double oldH = Height;
        Height = Math.Max(CollapsedHeight, h);
        if (_dragController.IsSnappedToBottomHalf)
        {
            Top -= (Height - oldH);
            _dragController.SyncPositionImmediate(Left, Top);
        }
    }

    private void ToggleExpanded()
    {
        _expanded = !_expanded;
        ExpandButton.Content = _expanded ? "▴" : "▾";
        DetailsDrawer.Visibility = _expanded ? Visibility.Visible : Visibility.Collapsed;
        _lastAnchorTop = Top;
        _heightSpring.SetTarget(_expanded ? ExpandedHeight : CollapsedHeight, SpringSpec.UiDefault);
    }

    private void ExpandButton_Click(object sender, RoutedEventArgs e) => ToggleExpanded();
    private void OpenDashboard_Click(object sender, RoutedEventArgs e) => _openDashboard();
    private void HideMiniBar_Click(object sender, RoutedEventArgs e) => Hide();
    private void Window_MouseDoubleClick(object sender, MouseButtonEventArgs e) => _openDashboard();
    private void MicroTrack_SizeChanged(object sender, SizeChangedEventArgs e) => UpdateMicroBar();

    private void Render()
    {
        var trainState = (_lastStats.TrainingStatus?.State ?? "idle").Trim().ToLowerInvariant();
        bool isTraining = trainState == "running" || trainState == "evaluating";
        bool hostReachable = (_lastStats.Source ?? "").StartsWith("serverpc", StringComparison.OrdinalIgnoreCase);
        string dotKey = (isTraining || _lastStats.ActiveLocked) ? "AccentPrimary"
            : (_lastStats.PausedForQuery && _lastStats.ServerOnline ? "SignalWarning"
            : (_lastStats.ServerOnline ? "SignalLocal"
            : (hostReachable ? "SignalWarning" : "SignalDanger")));
        MiniDot.SetResourceReference(System.Windows.Shapes.Shape.FillProperty, dotKey);

        var today = _lastCloud.ByWindow[TimeWindow.Today];
        long loc = today.LocalTotals.MainTokens;
        long cld = today.CloudTotals.MainTokens;

        MiniText.Text = $"{_lastStats.ActiveSlots}/{_lastStats.MaxSlots} · {_lastStats.CurrentTps:0.0} t/s  |  Today {Formatters.FormatCount(loc)} Loc · {Formatters.FormatCount(cld)} Cld";

        string gpuStr = _lastStats.Gpu.Available
            ? $"GPU {_lastStats.Gpu.UtilizationPct}% · {_lastStats.Gpu.TempC:0.#}°C · {_lastStats.Gpu.VramUsedMb / 1024.0:0.0}/{_lastStats.Gpu.VramTotalMb / 1024.0:0.0}GB"
            : "GPU offline";
        string costStr = Formatters.FormatCost(today.CloudTotals.EffectiveCostUsd, today.CloudTotals.HasEstimatedCost);
        DrawerGpuText.Text = $"{gpuStr}  |  Today {costStr}";

        DrawerJobText.Text = _lastStats.ActiveJobs.Count > 0
            ? $"Active: {_lastStats.ActiveJobs[0].Summary}"
            : $"Local saved total: {Formatters.FormatCount(_lastStats.TotalTokensSaved)}";

        UpdateMicroBar();
    }

    private void UpdateMicroBar()
    {
        double w = MicroTrack.ActualWidth;
        if (w <= 0) return;

        var today = _lastCloud.ByWindow[TimeWindow.Today];
        long loc = today.LocalTotals.MainTokens;
        long cld = today.CloudTotals.MainTokens;
        long total = loc + cld;
        if (total <= 0)
        {
            MicroLocalBar.Width = 0;
            MicroCloudBar.Width = 0;
            return;
        }
        MicroLocalBar.Width = w * (loc / (double)total);
        MicroCloudBar.Width = w * (cld / (double)total);
    }

    protected override void OnClosed(EventArgs e)
    {
        _dragController.Dispose();
        base.OnClosed(e);
    }
}
