using System;
using System.Collections.Generic;
using System.Linq;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Documents;
using System.Windows.Input;
using System.Windows.Media;
using System.Windows.Shapes;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;
using LocalAideMonitor.Theming;

namespace LocalAideMonitor.Controls;

public partial class WorkflowTreeControl : UserControl
{
    private readonly List<(LocalSlotCardState Slot, Border Border)> _slotEntries = new(8);
    private readonly List<(ActiveCloudLeadCard Lead, Border Border)> _splitLeadEntries = new(4);
    private WorkflowChatSnapshot? _lastSnap;
    private IReadOnlyList<WorkflowClusterGpuCard> _liveClusterGpus = Array.Empty<WorkflowClusterGpuCard>();
    private string _liveClusterModeBadge = "SOLO";
    private string _liveClusterSummary = "";
    private int? _selectedSlotNumber;
    private bool _expandIdleSlots;

    public event Action? OpenGraphifyRequested;
    public event Action<string, int>? StopSlotRequested;
    public event Action? StopAllSlotsRequested;

    private sealed record SubagentRowVm(string StatusBadge, string AgentName, string Summary);

    public WorkflowTreeControl()
    {
        InitializeComponent();
        Loaded += (_, _) =>
        {
            ThemeManager.Instance.ThemeChanged -= OnThemeChanged;
            ThemeManager.Instance.ThemeChanged += OnThemeChanged;
            RedrawConnectors();
        };
        Unloaded += (_, _) => ThemeManager.Instance.ThemeChanged -= OnThemeChanged;
    }

    private void OnThemeChanged(AppAppearance _)
    {
        void Refresh()
        {
            if (_lastSnap != null)
                Render(_lastSnap);
            else
                RedrawConnectors();
        }

        if (Dispatcher.CheckAccess())
            Refresh();
        else
            Dispatcher.BeginInvoke(new Action(Refresh));
    }

    public void SetExpandIdleSlots(bool expand)
    {
        if (_expandIdleSlots == expand) return;
        _expandIdleSlots = expand;
        if (_lastSnap != null) Render(_lastSnap);
    }

    public void UpdateClusterGpus(
        IReadOnlyList<WorkflowClusterGpuCard> nodes,
        string? modeBadge = null,
        string? summaryText = null)
    {
        _liveClusterGpus = nodes ?? Array.Empty<WorkflowClusterGpuCard>();
        if (!string.IsNullOrWhiteSpace(modeBadge))
            _liveClusterModeBadge = modeBadge;
        _liveClusterSummary = summaryText ?? "";
        RenderClusterGpuFleetStrip(_liveClusterGpus);
        Dispatcher.BeginInvoke(new Action(RedrawConnectors), System.Windows.Threading.DispatcherPriority.Loaded);
    }

    public void Render(WorkflowChatSnapshot snap)
    {
        _lastSnap = snap;

        var gpusToRender = snap.GpuNodes.Count > 0 ? snap.GpuNodes : _liveClusterGpus;
        RenderClusterGpuFleetStrip(gpusToRender);

        var leads = snap.Leads;
        bool isMultiLead = leads.Count >= 2;

        // Tier 1: Single Cloud Lead Card (Leads.Count <= 1) vs Multi-Chat Split Cards (Leads.Count >= 2)
        if (isMultiLead)
        {
            Tier1Card.Visibility = Visibility.Collapsed;
            SplitLeadsGrid.Visibility = Visibility.Visible;
            RenderSplitLeadCards(leads);
            double vPad = Math.Round((OrthogonalConnectorRouter.DynamicTier1GapPx(Math.Min(4, leads.Count)) - 4.0) * 0.5);
            DelegateCaptionPanel.Margin = new Thickness(4, vPad, 4, vPad);
        }
        else
        {
            SplitLeadsGrid.Visibility = Visibility.Collapsed;
            SplitLeadsGrid.Children.Clear();
            SplitLeadsGrid.ColumnDefinitions.Clear();
            _splitLeadEntries.Clear();
            Tier1Card.Visibility = Visibility.Visible;
            DelegateCaptionPanel.Margin = new Thickness(4, 6, 4, 8);
            RenderSingleCloudLeadCard(snap);
        }

        // Build slot -> owning harness map when multi-chat split is active
        var slotOwnerByNum = new Dictionary<int, ActiveCloudLeadCard>();
        if (isMultiLead)
        {
            foreach (var lead in leads.Take(4))
            {
                if (lead.AssignedSlotNumbers == null) continue;
                foreach (int slotNum in lead.AssignedSlotNumbers)
                {
                    if (!slotOwnerByNum.ContainsKey(slotNum))
                        slotOwnerByNum[slotNum] = lead;
                }
            }
        }

        // Tier 2: Dynamic Host Local-Aide Slots (1..8)
        int slotCount = Math.Max(1, snap.LocalSlots.Count);
        string hostLabel = string.IsNullOrWhiteSpace(snap.Supervisor.ServerHost) ? "local" : snap.Supervisor.ServerHost;
        DelegateCaptionText.Text = $"delegate to subagents · local-aide ({slotCount} {(slotCount == 1 ? "slot" : "slots")} · {hostLabel})";
        bool anyLocked = snap.LocalSlots.Any(s => s.IsLocked);
        if (anyLocked)
        {
            string reason = snap.LocalSlots.First(s => s.IsLocked).LockReason;
            SlotLockoutBanner.Visibility = Visibility.Visible;
            SlotLockoutText.Text = $"[ PAUSED: {reason} · Local AI inference paused until ready ]";
        }
        else
        {
            SlotLockoutBanner.Visibility = Visibility.Collapsed;
        }

        RenderSlotCards(snap.LocalSlots, slotOwnerByNum);

        // Tier 3: 0-LLM Local Tools
        var z = snap.ZeroLlmTools;
        ZeroParserText.Text = $"{z.ParserCalls:N0} calls";
        ZeroParserSub.Text = $"skel {z.SkeletonCalls} · map {z.RepomapCalls}";
        ZeroDirectText.Text = $"{z.FastDirectCalls + z.TriageDirectCalls:N0} calls";
        ZeroDirectSub.Text = $"fast {z.FastDirectCalls} · tri {z.TriageDirectCalls}";
        ZeroDistillText.Text = $"{z.CacheHitPct:0.#}% hit";
        ZeroDistillSub.Text = $"{z.ToolCacheFiles} cached · {z.PostCompressCalls} comp";
        ZeroGraphifyText.Text = $"{z.GraphifyQueriedSessions} queried";
        ZeroGraphifySub.Text = $"{z.GraphifyFullReads} full reads";
        ZeroHooksText.Text = $"{z.HookOffloads:N0} blocks";

        // Tier 4: Return to Cloud Verify
        var vf = snap.VerifyFooter;
        VerifyFooterText.Text = $"state: {vf.StatusText} · {vf.FilesTouchedCount} files touched · {Formatters.FormatCount(vf.LocalTokensSaved)} tok saved locally";
        OpenGraphifyBtn.Content = vf.HasGraphifyGraph ? "[ OPEN GRAPHIFY ▸ ]" : "[ GRAPHIFY (BUILD) ▸ ]";

        Dispatcher.BeginInvoke(new Action(RedrawConnectors), System.Windows.Threading.DispatcherPriority.Loaded);
    }

    private void RenderClusterGpuFleetStrip(IReadOnlyList<WorkflowClusterGpuCard> nodes)
    {
        if (ClusterGpuFleetCard == null || ClusterGpuRowsPanel == null) return;
        ClusterGpuRowsPanel.Children.Clear();
        if (nodes == null || nodes.Count == 0)
        {
            ClusterGpuFleetCard.Visibility = Visibility.Collapsed;
            return;
        }

        ClusterGpuFleetCard.Visibility = Visibility.Visible;
        ClusterGpuModeText.Text = string.IsNullOrWhiteSpace(_liveClusterModeBadge) ? "CLUSTER" : _liveClusterModeBadge;
        long totalVramMb = nodes.Where(n => n.IsContributing).Sum(n => Math.Max(0, n.VramTotalMb));
        string vramLabel = totalVramMb > 0 ? $"{totalVramMb / 1024.0:0.#} GB pooled" : "";
        ClusterGpuSummaryText.Text = string.IsNullOrWhiteSpace(_liveClusterSummary)
            ? $"{nodes.Count} {(nodes.Count == 1 ? "GPU" : "GPUs")}{(string.IsNullOrEmpty(vramLabel) ? "" : " · " + vramLabel)}"
            : _liveClusterSummary;

        foreach (var node in nodes)
        {
            var rowBorder = new Border
            {
                Margin = new Thickness(0, 1, 0, 1),
                Padding = new Thickness(7, 3, 7, 3),
                BorderThickness = new Thickness(1),
                SnapsToDevicePixels = true
            };
            rowBorder.SetResourceReference(Border.BackgroundProperty, "SurfaceWindow");
            rowBorder.SetResourceReference(Border.BorderBrushProperty,
                node.IsContributing ? "BorderHairline" : "SignalWarning");

            var grid = new Grid();
            grid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(2.2, GridUnitType.Star), MinWidth = 150 });
            grid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(3.2, GridUnitType.Star), MinWidth = 180 });
            grid.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

            string vramGb = node.VramTotalMb > 0 ? $" ({node.VramTotalMb / 1024.0:0.#} GB)" : "";
            var leftPanel = new StackPanel { Orientation = Orientation.Horizontal, VerticalAlignment = VerticalAlignment.Center };
            var dot = new Rectangle
            {
                Width = 6,
                Height = 6,
                Margin = new Thickness(0, 0, 5, 0),
                VerticalAlignment = VerticalAlignment.Center
            };
            dot.SetResourceReference(Shape.FillProperty, node.IsContributing ? "SignalLocal" : "TextTertiary");
            leftPanel.Children.Add(dot);

            var gpuTitle = new TextBlock
            {
                Text = $"{node.ComputerName} · {node.GpuName}{vramGb} [{node.LinkBadge}]",
                FontWeight = FontWeights.SemiBold,
                TextTrimming = TextTrimming.CharacterEllipsis,
                VerticalAlignment = VerticalAlignment.Center
            };
            gpuTitle.SetResourceReference(TextBlock.StyleProperty, "TypeCaption");
            gpuTitle.SetResourceReference(TextBlock.ForegroundProperty, "TextPrimary");
            leftPanel.Children.Add(gpuTitle);
            Grid.SetColumn(leftPanel, 0);
            grid.Children.Add(leftPanel);

            var activityText = new TextBlock
            {
                Text = node.PreciseActivity,
                Margin = new Thickness(8, 0, 8, 0),
                TextTrimming = TextTrimming.CharacterEllipsis,
                VerticalAlignment = VerticalAlignment.Center,
                ToolTip = node.PreciseActivity
            };
            activityText.SetResourceReference(TextBlock.StyleProperty, "TypeCaption");
            activityText.SetResourceReference(TextBlock.ForegroundProperty,
                node.IsContributing ? "TextSecondary" : "SignalWarning");
            Grid.SetColumn(activityText, 1);
            grid.Children.Add(activityText);

            var loadPanel = new StackPanel { Orientation = Orientation.Horizontal, VerticalAlignment = VerticalAlignment.Center };
            string liveSuffix = node.LiveGpuUtilPct.HasValue ? $" (live {node.LiveGpuUtilPct.Value:0}%)" : "";
            var loadText = new TextBlock
            {
                Text = $"Exp: {node.ExpectedVramLoadPct:0}% VRAM · ~{node.ExpectedComputeLoadPct:0}% GPU{liveSuffix}",
                Margin = new Thickness(0, 0, 6, 0),
                VerticalAlignment = VerticalAlignment.Center
            };
            loadText.SetResourceReference(TextBlock.StyleProperty, "TypeCaption");
            loadText.SetResourceReference(TextBlock.ForegroundProperty, "TextSecondary");
            loadPanel.Children.Add(loadText);

            var bar = new PixelProgressBar
            {
                Width = 54,
                BarHeight = 6,
                VerticalAlignment = VerticalAlignment.Center
            };
            bar.SetProgress(Math.Clamp(node.ExpectedComputeLoadPct / 100.0, 0.0, 1.0),
                node.IsContributing ? "SignalLocal" : "PixelBlockFilled");
            loadPanel.Children.Add(bar);

            Grid.SetColumn(loadPanel, 2);
            grid.Children.Add(loadPanel);

            rowBorder.Child = grid;
            ClusterGpuRowsPanel.Children.Add(rowBorder);
        }
    }

    private void RenderSingleCloudLeadCard(WorkflowChatSnapshot snap)
    {
        var cl = snap.CloudLead;
        CloudModelText.Text = cl.ModelDisplay;
        CloudFocusText.Text = string.IsNullOrWhiteSpace(cl.CurrentFocus) ? "Idle" : cl.CurrentFocus;
        CloudStatusText.Text = cl.IsRunning ? "RUNNING" : "IDLE";
        CloudStatusSquare.SetResourceReference(Shape.FillProperty, cl.IsRunning ? "SignalLocal" : "TextTertiary");
        CloudStatusText.SetResourceReference(TextBlock.ForegroundProperty, cl.IsRunning ? "SignalLocal" : "TextTertiary");
        Tier1Card.SetResourceReference(Border.BorderBrushProperty, cl.IsRunning ? "SignalCloud" : "BorderStrong");

        CloudStepsLabel.Text = cl.StepsTotal > 0 ? $"steps {cl.StepsDone}/{cl.StepsTotal}" : $"turns {cl.Turns}";
        double stepRatio = cl.StepsTotal > 0 ? (double)cl.StepsDone / cl.StepsTotal : (cl.IsRunning ? 0.5 : 0.0);
        CloudStepsBar.SetProgress(stepRatio, cl.IsRunning ? "SignalCloud" : "PixelBlockFilled");
        CloudTokensText.Text = $"{Formatters.FormatCount(cl.InputTokens)} in · {Formatters.FormatCount(cl.CacheReadTokens)} cache · {Formatters.FormatCount(cl.OutputTokens)} out";

        string repoLeaf = ResolveSingleLeadRepoLeaf(snap);
        CloudMetaText.Text = string.IsNullOrWhiteSpace(repoLeaf)
            ? cl.HostSummary
            : $"{cl.HostSummary} · repo:{repoLeaf}";

        if (cl.ChildSubagents.Count > 0)
        {
            SubagentsToggleBtn.Visibility = Visibility.Visible;
            int activeSub = cl.ChildSubagents.Count(s => s.IsActive);
            SubagentsToggleBtn.Content = activeSub > 0
                ? $"+{cl.ChildSubagents.Count} subagents ({activeSub} live)"
                : $"+{cl.ChildSubagents.Count} subagents";
            SubagentsList.ItemsSource = cl.ChildSubagents
                .Select(s => new SubagentRowVm(
                    s.IsActive ? "[●]" : "[○]",
                    s.AgentName,
                    string.IsNullOrWhiteSpace(s.Focus) ? s.Title : s.Focus))
                .ToList();
        }
        else
        {
            SubagentsToggleBtn.Visibility = Visibility.Collapsed;
            SubagentsDrawer.Visibility = Visibility.Collapsed;
        }
    }

    private void RenderSplitLeadCards(IReadOnlyList<ActiveCloudLeadCard> leads)
    {
        SplitLeadsGrid.Children.Clear();
        SplitLeadsGrid.ColumnDefinitions.Clear();
        _splitLeadEntries.Clear();

        var activeLeads = leads.Take(4).ToList();
        int count = activeLeads.Count;

        for (int i = 0; i < count; i++)
        {
            var lead = activeLeads[i];
            SplitLeadsGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });

            var accentBrush = ResolveAccentBrush(lead.AccentColorDark, lead.AccentColorLight, "SignalCloud");
            var border = new Border
            {
                Margin = new Thickness(i == 0 ? 0 : 3, 0, i == count - 1 ? 0 : 3, 0),
                Padding = new Thickness(10, 6, 10, 6),
                BorderThickness = new Thickness(1),
                BorderBrush = accentBrush,
                CornerRadius = new CornerRadius(0),
                SnapsToDevicePixels = true
            };
            border.SetResourceReference(Border.BackgroundProperty, "SurfaceCard");

            var sp = new StackPanel();

            // Header row: [01] CLOUD LEAD · <HarnessDisplayName> (<ShortBadge>)  +  ■ RUNNING
            var header = new Grid { Margin = new Thickness(0, 0, 0, 2) };
            header.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });
            header.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });

            string harnessTitle = string.IsNullOrWhiteSpace(lead.ShortBadge)
                ? lead.HarnessDisplayName
                : $"{lead.HarnessDisplayName} ({lead.ShortBadge})";
            var titleBlock = new TextBlock
            {
                TextTrimming = TextTrimming.CharacterEllipsis,
                VerticalAlignment = VerticalAlignment.Center
            };
            titleBlock.SetResourceReference(TextBlock.StyleProperty, "TypeHeadline");
            titleBlock.Inlines.Add(new Run("[01] CLOUD LEAD · ")
            {
                FontSize = 10.5,
                FontWeight = FontWeights.SemiBold,
                Foreground = accentBrush
            });
            titleBlock.Inlines.Add(new Run(harnessTitle));
            Grid.SetColumn(titleBlock, 0);
            header.Children.Add(titleBlock);

            var statusPanel = new StackPanel
            {
                Orientation = Orientation.Horizontal,
                VerticalAlignment = VerticalAlignment.Center,
                Margin = new Thickness(6, 0, 0, 0)
            };
            var statusSq = new Rectangle
            {
                Width = 7,
                Height = 7,
                Margin = new Thickness(0, 0, 4, 0),
                VerticalAlignment = VerticalAlignment.Center
            };
            statusSq.SetResourceReference(Shape.FillProperty, lead.IsRunning ? "SignalLocal" : "TextTertiary");
            var statusTxt = new TextBlock
            {
                Text = lead.IsRunning ? "RUNNING" : "IDLE",
                VerticalAlignment = VerticalAlignment.Center
            };
            statusTxt.SetResourceReference(TextBlock.StyleProperty, "TypeCaption");
            statusTxt.SetResourceReference(TextBlock.ForegroundProperty, lead.IsRunning ? "SignalLocal" : "TextTertiary");
            statusPanel.Children.Add(statusSq);
            statusPanel.Children.Add(statusTxt);
            Grid.SetColumn(statusPanel, 1);
            header.Children.Add(statusPanel);
            sp.Children.Add(header);

            // Focus row
            var focusTxt = new TextBlock
            {
                Text = string.IsNullOrWhiteSpace(lead.CurrentFocus) ? "Idle" : lead.CurrentFocus,
                TextTrimming = TextTrimming.CharacterEllipsis,
                Margin = new Thickness(0, 1, 0, 3)
            };
            focusTxt.SetResourceReference(TextBlock.StyleProperty, "TypeBody");
            sp.Children.Add(focusTxt);

            // Progress bar + tokens row
            var progRow = new Grid { Margin = new Thickness(0, 0, 0, 3) };
            progRow.ColumnDefinitions.Add(new ColumnDefinition { Width = GridLength.Auto });
            progRow.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(count <= 2 ? 84 : 56) });
            progRow.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(1, GridUnitType.Star) });

            var stepsLbl = new TextBlock
            {
                Text = lead.StepsTotal > 0 ? $"steps {lead.StepsDone}/{lead.StepsTotal}" : $"turns {lead.Turns}",
                Margin = new Thickness(0, 0, 6, 0),
                VerticalAlignment = VerticalAlignment.Center
            };
            stepsLbl.SetResourceReference(TextBlock.StyleProperty, "TypeCaption");
            Grid.SetColumn(stepsLbl, 0);
            progRow.Children.Add(stepsLbl);

            double stepRatio = lead.StepsTotal > 0 ? (double)lead.StepsDone / lead.StepsTotal : (lead.IsRunning ? 0.5 : 0.0);
            var bar = new PixelProgressBar
            {
                BarHeight = 6,
                VerticalAlignment = VerticalAlignment.Center
            };
            bar.SetProgress(stepRatio, lead.IsRunning ? "SignalCloud" : "PixelBlockFilled");
            Grid.SetColumn(bar, 1);
            progRow.Children.Add(bar);

            string tokText = count <= 2 && lead.CacheReadTokens > 0
                ? $"{Formatters.FormatCount(lead.InputTokens)} in · {Formatters.FormatCount(lead.CacheReadTokens)} cache · {Formatters.FormatCount(lead.OutputTokens)} out"
                : $"{Formatters.FormatCount(lead.InputTokens)} in · {Formatters.FormatCount(lead.OutputTokens)} out";
            var tokLbl = new TextBlock
            {
                Text = tokText,
                HorizontalAlignment = HorizontalAlignment.Right,
                TextTrimming = TextTrimming.CharacterEllipsis,
                Margin = new Thickness(6, 0, 0, 0),
                VerticalAlignment = VerticalAlignment.Center
            };
            tokLbl.SetResourceReference(TextBlock.StyleProperty, "TypeCaption");
            Grid.SetColumn(tokLbl, 2);
            progRow.Children.Add(tokLbl);
            sp.Children.Add(progRow);

            // Footer row: ModelDisplay · repo:<leaf> · -> S1 (never prints empty repo:)
            var footerParts = new List<string>(3);
            if (!string.IsNullOrWhiteSpace(lead.ModelDisplay))
                footerParts.Add(lead.ModelDisplay);
            string repoLeaf = ExtractRepoLeaf(lead.WorkspaceRoot);
            if (!string.IsNullOrWhiteSpace(repoLeaf))
                footerParts.Add($"repo:{repoLeaf}");
            if (lead.AssignedSlotNumbers is { Count: > 0 })
                footerParts.Add("-> " + string.Join(",", lead.AssignedSlotNumbers.Select(n => $"S{n}")));

            var footerTxt = new TextBlock
            {
                Text = string.Join(" · ", footerParts),
                TextTrimming = TextTrimming.CharacterEllipsis,
                VerticalAlignment = VerticalAlignment.Center
            };
            footerTxt.SetResourceReference(TextBlock.StyleProperty, "TypeCaption");
            footerTxt.SetResourceReference(TextBlock.ForegroundProperty, "TextTertiary");
            sp.Children.Add(footerTxt);

            border.Child = sp;
            Grid.SetColumn(border, i);
            SplitLeadsGrid.Children.Add(border);
            _splitLeadEntries.Add((lead, border));
        }
    }

    private void RenderSlotCards(
        IReadOnlyList<LocalSlotCardState> slots,
        IReadOnlyDictionary<int, ActiveCloudLeadCard> slotOwnerByNum)
    {
        Tier3SlotsGrid.Children.Clear();
        Tier3SlotsGrid.ColumnDefinitions.Clear();
        _slotEntries.Clear();

        int count = Math.Clamp(slots.Count, 1, 8);
        bool anyActive = slots.Any(s => s.IsActive);
        StopAllSlotsBtn.Visibility = anyActive ? Visibility.Visible : Visibility.Collapsed;
        StopAllSlotsBtn.IsEnabled = anyActive;

        for (int i = 0; i < count; i++)
        {
            var s = slots[i];
            double weight = (_expandIdleSlots || !anyActive)
                ? 1.0
                : (s.IsActive ? 2.4 : 0.85);
            Tier3SlotsGrid.ColumnDefinitions.Add(new ColumnDefinition { Width = new GridLength(weight, GridUnitType.Star) });

            ActiveCloudLeadCard? ownerLead = null;
            bool hasOwnerAccent = s.IsActive && slotOwnerByNum.TryGetValue(s.SlotNumber, out ownerLead);
            Brush? ownerBrush = hasOwnerAccent && ownerLead != null
                ? ResolveAccentBrush(ownerLead.AccentColorDark, ownerLead.AccentColorLight, "SignalLocal")
                : null;

            var border = new Border
            {
                Margin = new Thickness(i == 0 ? 0 : 3, 0, i == count - 1 ? 0 : 3, 0),
                Padding = new Thickness(6, 3, 6, 3),
                BorderThickness = new Thickness(s.IsActive ? 1.5 : 1),
                CornerRadius = new CornerRadius(0),
                Cursor = Cursors.Hand,
                SnapsToDevicePixels = true
            };
            border.SetResourceReference(Border.BackgroundProperty, s.IsActive ? "SurfaceCardElevated" : "SurfaceCard");
            if (ownerBrush != null)
            {
                border.BorderBrush = ownerBrush;
            }
            else
            {
                border.SetResourceReference(Border.BorderBrushProperty,
                    s.IsActive ? "SignalLocal" : (s.IsLocked ? "SignalWarning" : "BorderHairline"));
            }

            int capturedSlot = s.SlotNumber;
            border.MouseLeftButtonDown += (_, _) => SelectSlot(capturedSlot);

            var sp = new StackPanel();
            var header = new DockPanel();
            var statusSq = new Rectangle
            {
                Width = 6,
                Height = 6,
                VerticalAlignment = VerticalAlignment.Center,
                Margin = new Thickness(4, 0, 0, 0)
            };
            statusSq.SetResourceReference(Shape.FillProperty,
                s.IsActive ? "SignalLocal" : (s.IsLocked ? "SignalWarning" : (s.Status == "offline" ? "SignalDanger" : "TextTertiary")));
            DockPanel.SetDock(statusSq, Dock.Right);
            header.Children.Add(statusSq);

            if (s.IsActive)
            {
                string capturedJobId = s.JobId ?? "";
                var stopBtn = new Button
                {
                    Content = "STOP",
                    Padding = new Thickness(4, 0, 4, 0),
                    MinHeight = 16,
                    FontSize = 8.5,
                    FontWeight = FontWeights.Bold,
                    Margin = new Thickness(4, 0, 0, 0),
                    VerticalAlignment = VerticalAlignment.Center,
                    ToolTip = $"Stop local agent on {s.Label}"
                };
                stopBtn.SetResourceReference(Button.StyleProperty, "AppleSecondaryButton");
                stopBtn.SetResourceReference(Button.BorderBrushProperty, "SignalDanger");
                stopBtn.SetResourceReference(Button.ForegroundProperty, "SignalDanger");
                stopBtn.Click += (_, ev) =>
                {
                    ev.Handled = true;
                    stopBtn.IsEnabled = false;
                    stopBtn.Content = "...";
                    StopSlotRequested?.Invoke(capturedJobId, capturedSlot);
                };
                DockPanel.SetDock(stopBtn, Dock.Right);
                header.Children.Add(stopBtn);
            }

            if (s.HasPrefixCache)
            {
                var kvTag = new TextBlock
                {
                    Text = "[KV]",
                    FontSize = 9.5,
                    Margin = new Thickness(4, 0, 0, 0),
                    VerticalAlignment = VerticalAlignment.Center
                };
                kvTag.SetResourceReference(TextBlock.StyleProperty, "TypeCaption");
                kvTag.SetResourceReference(TextBlock.ForegroundProperty, "SignalCloud");
                DockPanel.SetDock(kvTag, Dock.Right);
                header.Children.Add(kvTag);
            }

            if (ownerBrush != null && ownerLead != null)
            {
                var ownerTick = new Rectangle
                {
                    Width = 3,
                    Height = 11,
                    Fill = ownerBrush,
                    VerticalAlignment = VerticalAlignment.Center,
                    Margin = new Thickness(0, 0, 5, 0),
                    SnapsToDevicePixels = true
                };
                DockPanel.SetDock(ownerTick, Dock.Left);
                header.Children.Add(ownerTick);

                if (!string.IsNullOrWhiteSpace(ownerLead.ShortBadge))
                {
                    var ownerTag = new TextBlock
                    {
                        Text = $"[{ownerLead.ShortBadge}]",
                        FontSize = 9.5,
                        Foreground = ownerBrush,
                        VerticalAlignment = VerticalAlignment.Center,
                        Margin = new Thickness(0, 0, 4, 0)
                    };
                    ownerTag.SetResourceReference(TextBlock.StyleProperty, "TypeCaption");
                    DockPanel.SetDock(ownerTag, Dock.Left);
                    header.Children.Add(ownerTag);
                }
            }

            var title = new TextBlock
            {
                Text = s.IsActive ? $"{s.Label} · {s.AgentOrModeName}" : s.Label,
                TextTrimming = TextTrimming.CharacterEllipsis
            };
            title.SetResourceReference(TextBlock.StyleProperty, "TypeHeadline");
            header.Children.Add(title);
            sp.Children.Add(header);

            if (s.IsActive || _expandIdleSlots || !anyActive)
            {
                var bar = new PixelProgressBar { BarHeight = 6, Margin = new Thickness(0, 5, 0, 4) };
                bar.SetProgress(s.ProgressPct / 100.0, s.IsActive ? "SignalLocal" : "PixelBlockEmpty");
                sp.Children.Add(bar);

                var act = new TextBlock
                {
                    Text = s.ActionSummary,
                    TextTrimming = TextTrimming.CharacterEllipsis
                };
                act.SetResourceReference(TextBlock.StyleProperty, "TypeCaption");
                act.SetResourceReference(TextBlock.ForegroundProperty, s.IsActive ? "TextPrimary" : "TextTertiary");
                sp.Children.Add(act);

                var meta = new DockPanel { Margin = new Thickness(0, 3, 0, 0) };
                var conf = new TextBlock { Text = s.IsActive ? $"[{s.ConfidenceBadge}]" : s.Status.ToUpperInvariant() };
                conf.SetResourceReference(TextBlock.StyleProperty, "TypeCaption");
                conf.SetResourceReference(TextBlock.ForegroundProperty,
                    s.Confidence == CorrelationConfidence.ExactId ? "SignalLocal" : "TextTertiary");
                DockPanel.SetDock(conf, Dock.Right);
                meta.Children.Add(conf);

                var speed = new TextBlock
                {
                    Text = s.LiveTps > 0 ? $"{s.LiveTps:0.0} t/s" : (s.MaxSteps > 0 ? $"{s.Step}/{s.MaxSteps}" : (s.IsActive ? "active" : "—"))
                };
                speed.SetResourceReference(TextBlock.StyleProperty, "TypeCaption");
                speed.SetResourceReference(TextBlock.ForegroundProperty, s.IsActive ? "SignalLocal" : "TextTertiary");
                meta.Children.Add(speed);
                sp.Children.Add(meta);
            }
            else
            {
                var idleTxt = new TextBlock
                {
                    Text = s.IsLocked ? "LOCKED" : (s.Status == "offline" ? "OFF" : "IDLE"),
                    Margin = new Thickness(0, 8, 0, 0),
                    HorizontalAlignment = HorizontalAlignment.Center
                };
                idleTxt.SetResourceReference(TextBlock.StyleProperty, "TypeCaption");
                idleTxt.SetResourceReference(TextBlock.ForegroundProperty, s.IsLocked ? "SignalWarning" : "TextTertiary");
                sp.Children.Add(idleTxt);
            }

            border.Child = sp;
            Grid.SetColumn(border, i);
            Tier3SlotsGrid.Children.Add(border);
            _slotEntries.Add((s, border));
        }

        if (_selectedSlotNumber.HasValue)
            UpdateSlotDetailDrawer(_selectedSlotNumber.Value, slots);
    }

    private void SelectSlot(int slotNum)
    {
        if (_selectedSlotNumber == slotNum)
        {
            _selectedSlotNumber = null;
            SlotDetailDrawer.Visibility = Visibility.Collapsed;
            Dispatcher.BeginInvoke(new Action(RedrawConnectors), System.Windows.Threading.DispatcherPriority.Loaded);
            return;
        }
        _selectedSlotNumber = slotNum;
        if (_lastSnap != null)
            UpdateSlotDetailDrawer(slotNum, _lastSnap.LocalSlots);
        Dispatcher.BeginInvoke(new Action(RedrawConnectors), System.Windows.Threading.DispatcherPriority.Loaded);
    }

    private void UpdateSlotDetailDrawer(int slotNum, IReadOnlyList<LocalSlotCardState> slots)
    {
        var s = slots.FirstOrDefault(x => x.SlotNumber == slotNum);
        if (s == null)
        {
            SlotDetailDrawer.Visibility = Visibility.Collapsed;
            return;
        }
        SlotDetailDrawer.Visibility = Visibility.Visible;
        SlotDetailStopBtn.Visibility = s.IsActive ? Visibility.Visible : Visibility.Collapsed;
        SlotDetailStopBtn.IsEnabled = s.IsActive;
        SlotDetailStopBtn.Content = "[ ■ STOP ]";
        SlotDetailHeader.Text = $"SLOT {s.Label} · {s.Status.ToUpperInvariant()} · {s.AgentOrModeName} [{s.ConfidenceBadge}]";
        var lines = new List<string> { $"Action: {s.ActionSummary}" };
        if (s.RecentActions.Count > 0)
            lines.Add("Recent: " + string.Join("  |  ", s.RecentActions.TakeLast(3)));
        if (s.FilesChanged.Count > 0)
            lines.Add("Files: " + string.Join(", ", s.FilesChanged.Take(6)));
        SlotDetailBody.Text = string.Join("\n", lines);
    }

    private void RedrawConnectors()
    {
        ConnectorCanvas.Children.Clear();
        if (TreeRootGrid.ActualWidth <= 20 || TreeRootGrid.ActualHeight <= 20) return;

        var r1 = GetCardRect(Tier1Card);
        var r4 = GetCardRect(Tier4Card);
        var r5 = GetCardRect(Tier5Card);
        if (r4.Height <= 0 || r5.Height <= 0) return;

        // Build Tier-1 lead anchors (1 single card or 2..4 split lead cards)
        var leadAnchors = new List<LeadAnchor>();
        bool isMultiLead = SplitLeadsGrid.Visibility == Visibility.Visible && _splitLeadEntries.Count >= 2;
        if (isMultiLead)
        {
            foreach (var (lead, border) in _splitLeadEntries)
            {
                var lr = GetCardRect(border);
                if (lr.Height <= 0 || lr.Width <= 0) continue;
                leadAnchors.Add(new LeadAnchor(
                    ChatId: lead.ChatId,
                    HarnessId: lead.HarnessId,
                    AccentDark: lead.AccentColorDark,
                    AccentLight: lead.AccentColorLight,
                    Rect: ToRect2D(lr),
                    AssignedSlots: lead.AssignedSlotNumbers ?? Array.Empty<int>()));
            }
        }
        else if (r1.Height > 0 && r1.Width > 0)
        {
            var singleLead = _lastSnap?.Leads.FirstOrDefault();
            IReadOnlyList<int> assigned = singleLead?.AssignedSlotNumbers is { Count: > 0 }
                ? singleLead.AssignedSlotNumbers
                : (_lastSnap?.LocalSlots.Where(s => s.IsActive).Select(s => s.SlotNumber).ToList()
                   ?? (IReadOnlyList<int>)Array.Empty<int>());
            string dark = !string.IsNullOrWhiteSpace(singleLead?.AccentColorDark) ? singleLead!.AccentColorDark : "#58B8FF";
            string light = !string.IsNullOrWhiteSpace(singleLead?.AccentColorLight) ? singleLead!.AccentColorLight : "#0055B3";
            leadAnchors.Add(new LeadAnchor(
                ChatId: singleLead?.ChatId ?? "lead-0",
                HarnessId: singleLead?.HarnessId ?? "fleet",
                AccentDark: dark,
                AccentLight: light,
                Rect: ToRect2D(r1),
                AssignedSlots: assigned));
        }

        // Build Tier-2 slot anchors
        var slotAnchors = new List<SlotAnchor>(_slotEntries.Count);
        var slotRects = new List<Rect>(_slotEntries.Count);
        foreach (var (slot, border) in _slotEntries)
        {
            var sr = GetCardRect(border);
            if (sr.Height <= 0 || sr.Width <= 0) continue;
            slotRects.Add(sr);
            slotAnchors.Add(new SlotAnchor(slot.SlotNumber, ToRect2D(sr), slot.IsActive));
        }

        // Route all orthogonal bus-lane connectors via pure OrthogonalConnectorRouter
        var plan = OrthogonalConnectorRouter.RouteWorkflowConnectors(
            leadAnchors,
            slotAnchors,
            ToRect2D(r4),
            ToRect2D(r5));

        var mutedBrush = TryFindResource("TreeConnectorStroke") as Brush ?? Brushes.Gray;
        var activeBrush = TryFindResource("TreeConnectorActive") as Brush ?? Brushes.White;

        // Draw dashed standby lines first so solid active harness lanes always render crisply on top
        foreach (var poly in plan.Polylines.OrderByDescending(p => p.Dashed))
        {
            Brush strokeBrush;
            double thickness;

            if (poly.Id.StartsWith("standby-", StringComparison.Ordinal))
            {
                strokeBrush = mutedBrush;
                thickness = 1.0;
            }
            else if (poly.Id.StartsWith("lead-", StringComparison.Ordinal))
            {
                if (isMultiLead)
                {
                    strokeBrush = ResolveAccentBrush(poly.AccentDark, poly.AccentLight, "SignalCloud");
                    thickness = poly.Dashed ? 1.0 : 1.5;
                }
                else
                {
                    strokeBrush = poly.Dashed ? mutedBrush : activeBrush;
                    thickness = poly.Dashed ? 1.0 : 1.25;
                }
            }
            else if (poly.Id.StartsWith("slot-", StringComparison.Ordinal))
            {
                if (poly.Dashed)
                {
                    strokeBrush = mutedBrush;
                    thickness = 1.0;
                }
                else
                {
                    strokeBrush = isMultiLead
                        ? ResolveAccentBrush(poly.AccentDark, poly.AccentLight, "TreeConnectorActive")
                        : activeBrush;
                    thickness = 1.25;
                }
            }
            else
            {
                // tools-return (Tier 3 -> Tier 4)
                strokeBrush = mutedBrush;
                thickness = 1.0;
            }

            DrawRoutedPolyline(poly, strokeBrush, thickness);
        }

        // Active Supervisor Alert horizontal trigger beam entering from Left Rail into affected tier
        var alert = _lastSnap?.Supervisor.ActiveAlert;
        if (alert != null)
        {
            Rect tier1Rect = isMultiLead ? GetCardRect(SplitLeadsGrid) : r1;
            Rect targetRect = alert.TargetTier switch
            {
                1 => tier1Rect,
                4 => r4,
                _ => slotRects.Count > 0 ? slotRects[0] : tier1Rect
            };
            if (targetRect.Height > 0 && targetRect.Left > 8)
            {
                double ay = Math.Round(targetRect.Top + targetRect.Height / 2.0);
                string alertKey = alert.Severity == "danger" ? "SignalDanger" : "SignalWarning";
                var beam = new Line
                {
                    X1 = 0,
                    Y1 = ay,
                    X2 = Math.Max(4, targetRect.Left - 5),
                    Y2 = ay,
                    Stroke = TryFindResource(alertKey) as Brush ?? Brushes.Orange,
                    StrokeThickness = 1.5,
                    StrokeDashArray = new DoubleCollection { 3, 2 },
                    SnapsToDevicePixels = true
                };
                if (TryFindResource(alertKey) != null)
                    beam.SetResourceReference(Shape.StrokeProperty, alertKey);
                ConnectorCanvas.Children.Add(beam);
                DrawRightArrowHead(targetRect.Left - 1, ay, alertKey);
            }
        }
    }

    private void DrawRoutedPolyline(ConnectorPolyline poly, Brush strokeBrush, double thickness)
    {
        if (poly.Points == null || poly.Points.Count < 2) return;

        var pts = new PointCollection(poly.Points.Count);
        int lastIdx = poly.Points.Count - 1;
        var last = poly.Points[lastIdx];
        var prev = poly.Points[lastIdx - 1];
        bool hasDownArrow = Math.Abs(last.X - prev.X) < 0.5 && last.Y > prev.Y + 4.0;

        for (int i = 0; i < poly.Points.Count; i++)
        {
            double px = Math.Round(poly.Points[i].X) + 0.5;
            double py = Math.Round(poly.Points[i].Y) + 0.5;
            if (i == lastIdx && hasDownArrow)
                py = Math.Round(last.Y - 4.0) + 0.5;
            pts.Add(new Point(px, py));
        }

        var line = new Polyline
        {
            Points = pts,
            Stroke = strokeBrush,
            StrokeThickness = thickness,
            StrokeLineJoin = PenLineJoin.Miter,
            SnapsToDevicePixels = true
        };
        if (poly.Dashed)
            line.StrokeDashArray = new DoubleCollection { 3, 3 };

        ConnectorCanvas.Children.Add(line);

        if (hasDownArrow)
        {
            double ax = Math.Round(last.X);
            double ay = Math.Round(last.Y);
            var arrow = new Polygon
            {
                Fill = strokeBrush,
                Points = new PointCollection
                {
                    new Point(ax, ay),
                    new Point(ax - 3.5, ay - 5),
                    new Point(ax + 3.5, ay - 5)
                }
            };
            ConnectorCanvas.Children.Add(arrow);
        }
    }

    private Brush ResolveAccentBrush(string? darkHex, string? lightHex, string fallbackResourceKey)
    {
        var appearance = ThemeManager.Instance.CurrentAppearance;
        if (appearance == AppAppearance.HighContrast)
            return TryFindResource(fallbackResourceKey) as Brush ?? Brushes.Gray;

        string? hex = appearance == AppAppearance.Light ? lightHex : darkHex;
        if (!string.IsNullOrWhiteSpace(hex))
        {
            try
            {
                if (ColorConverter.ConvertFromString(hex.Trim()) is Color color)
                {
                    var brush = new SolidColorBrush(color);
                    brush.Freeze();
                    return brush;
                }
            }
            catch { }
        }
        return TryFindResource(fallbackResourceKey) as Brush ?? Brushes.Gray;
    }

    private static string ResolveSingleLeadRepoLeaf(WorkflowChatSnapshot snap)
    {
        if (snap.Leads.Count == 1)
            return ExtractRepoLeaf(snap.Leads[0].WorkspaceRoot);

        if (!snap.Tab.IsFleet)
            return ExtractRepoLeaf(snap.Tab.WorkspaceRoot);

        string verifyLeaf = ExtractRepoLeaf(snap.VerifyFooter.RepoRoot);
        if (!string.IsNullOrWhiteSpace(verifyLeaf))
            return verifyLeaf;

        string rawLabel = (snap.CloudLead.RepoLabel ?? "").Trim();
        if (string.IsNullOrWhiteSpace(rawLabel)
            || string.Equals(rawLabel, "no workspace", StringComparison.OrdinalIgnoreCase)
            || string.Equals(rawLabel, "multi-repo", StringComparison.OrdinalIgnoreCase))
        {
            return "";
        }
        return rawLabel;
    }

    private static string ExtractRepoLeaf(string? workspaceRoot)
    {
        if (string.IsNullOrWhiteSpace(workspaceRoot)) return "";
        string trimmed = workspaceRoot.Trim().TrimEnd('\\', '/');
        if (trimmed.Length <= 2) return "";
        try
        {
            string leaf = System.IO.Path.GetFileName(trimmed);
            return string.IsNullOrWhiteSpace(leaf) ? "" : leaf;
        }
        catch
        {
            return "";
        }
    }

    private static Rect2D ToRect2D(Rect r) => new(r.X, r.Y, r.Width, r.Height);

    private Rect GetCardRect(FrameworkElement el)
    {
        if (el == null || !el.IsVisible || el.ActualWidth <= 0 || el.ActualHeight <= 0)
            return Rect.Empty;
        try
        {
            var pt = el.TransformToVisual(TreeRootGrid).Transform(new Point(0, 0));
            return new Rect(pt.X, pt.Y, el.ActualWidth, el.ActualHeight);
        }
        catch
        {
            return Rect.Empty;
        }
    }

    private void DrawRightArrowHead(double x, double y, string brushKey)
    {
        var poly = new Polygon
        {
            Fill = TryFindResource(brushKey) as Brush ?? Brushes.Orange,
            Points = new PointCollection
            {
                new Point(Math.Round(x), Math.Round(y)),
                new Point(Math.Round(x) - 5, Math.Round(y) - 3.5),
                new Point(Math.Round(x) - 5, Math.Round(y) + 3.5)
            }
        };
        if (TryFindResource(brushKey) != null)
            poly.SetResourceReference(Shape.FillProperty, brushKey);
        ConnectorCanvas.Children.Add(poly);
    }

    private void OnTreeLayoutChanged(object sender, SizeChangedEventArgs e) => RedrawConnectors();

    private void SubagentsToggle_Click(object sender, RoutedEventArgs e)
    {
        SubagentsDrawer.Visibility = SubagentsDrawer.Visibility == Visibility.Visible
            ? Visibility.Collapsed
            : Visibility.Visible;
        Dispatcher.BeginInvoke(new Action(RedrawConnectors), System.Windows.Threading.DispatcherPriority.Loaded);
    }

    private void CloseSlotDetail_Click(object sender, RoutedEventArgs e)
    {
        _selectedSlotNumber = null;
        SlotDetailDrawer.Visibility = Visibility.Collapsed;
        Dispatcher.BeginInvoke(new Action(RedrawConnectors), System.Windows.Threading.DispatcherPriority.Loaded);
    }

    private void StopSelectedSlot_Click(object sender, RoutedEventArgs e)
    {
        if (!_selectedSlotNumber.HasValue || _lastSnap == null) return;
        var s = _lastSnap.LocalSlots.FirstOrDefault(x => x.SlotNumber == _selectedSlotNumber.Value);
        if (s == null || !s.IsActive) return;
        SlotDetailStopBtn.IsEnabled = false;
        SlotDetailStopBtn.Content = "[ ... ]";
        StopSlotRequested?.Invoke(s.JobId ?? "", s.SlotNumber);
    }

    private void StopAllSlots_Click(object sender, RoutedEventArgs e)
    {
        StopAllSlotsBtn.IsEnabled = false;
        StopAllSlotsRequested?.Invoke();
    }

    private void GraphifyTile_Click(object sender, MouseButtonEventArgs e) => OpenGraphifyRequested?.Invoke();
    private void OpenGraphify_Click(object sender, RoutedEventArgs e) => OpenGraphifyRequested?.Invoke();
}
