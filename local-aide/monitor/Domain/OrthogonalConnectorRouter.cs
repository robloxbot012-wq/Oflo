using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;

namespace LocalAideMonitor.Domain;

public readonly record struct Point2D(double X, double Y);

public readonly record struct Rect2D(double X, double Y, double W, double H)
{
    public double CenterX => X + W * 0.5;
    public double Top => Y;
    public double Bottom => Y + H;
    public double Left => X;
    public double Right => X + W;
}

public sealed record LeadAnchor(
    string ChatId,
    string HarnessId,
    string AccentDark,
    string AccentLight,
    Rect2D Rect,
    IReadOnlyList<int> AssignedSlots
);

public sealed record SlotAnchor(
    int SlotNumber,
    Rect2D Rect,
    bool Active
);

public sealed record ConnectorPolyline(
    string Id,
    string FromId,
    string ToId,
    IReadOnlyList<Point2D> Points,
    bool Dashed,
    string AccentDark,
    string AccentLight,
    double BusLaneY
);

public sealed record ConnectorRoutePlan(
    double Tier1ToTier2GapPx,
    IReadOnlyList<ConnectorPolyline> Polylines
);

/// <summary>
/// Pure WPF-free orthogonal connector router for 1..4 concurrent split Tier-1 Cloud Leads
/// routed to 1..8 local GPU slots -> [03] 0-LLM Local Tools -> [04] Back to Cloud Lead.
///
/// Guarantees:
/// - Every segment is strictly axis-aligned (dx == 0 || dy == 0).
/// - Each Tier-1 lead receives a distinct staggered horizontal bus Y (BusLaneY) so horizontal
///   bus segments NEVER overlap.
/// - Unassigned / idle slots receive standby dashed drop connectors.
/// </summary>
public static class OrthogonalConnectorRouter
{
    private const string StandbyDark = "#64748B";
    private const string StandbyLight = "#64748B";
    private const string ToolsDark = "#38BDF8";
    private const string ToolsLight = "#0369A1";

    public static double DynamicTier1GapPx(int activeLeadCount)
        => 14.0 + 6.0 * Math.Max(1, activeLeadCount);

    public static ConnectorRoutePlan RouteWorkflowConnectors(
        IReadOnlyList<LeadAnchor> leads,
        IReadOnlyList<SlotAnchor> slots,
        Rect2D tier3ToolsRect,
        Rect2D tier4ReturnRect)
    {
        leads ??= Array.Empty<LeadAnchor>();
        slots ??= Array.Empty<SlotAnchor>();

        int leadCount = Math.Max(1, leads.Count);
        double gapPx = DynamicTier1GapPx(leadCount);
        var polylines = new List<ConnectorPolyline>();

        if (slots.Count > 0)
        {
            double tier1Bottom = leads.Count > 0 ? leads.Max(l => l.Rect.Bottom) : 0.0;
            double tier2Top = slots.Min(s => s.Rect.Top);
            double span = Math.Max(gapPx, tier2Top - tier1Bottom);
            double step = span / (leadCount + 1.0);

            var slotLookup = slots.ToDictionary(s => s.SlotNumber);
            var assignedSlots = new HashSet<int>();

            for (int idx = 0; idx < leads.Count; idx++)
            {
                var lead = leads[idx];
                // Distinct staggered horizontal bus lane Y for every lead
                double busY = tier1Bottom + step * (idx + 1);
                double startX = lead.Rect.CenterX;
                double startY = lead.Rect.Bottom;

                var validTargets = (lead.AssignedSlots ?? Array.Empty<int>())
                    .Where(slotLookup.ContainsKey)
                    .Distinct()
                    .OrderBy(n => n)
                    .ToList();

                if (validTargets.Count == 0)
                {
                    double midX = slots.Count == 1
                        ? slots[0].Rect.CenterX
                        : (slots[0].Rect.CenterX + slots[^1].Rect.CenterX) * 0.5;
                    polylines.Add(new ConnectorPolyline(
                        Id: $"lead-{idx}-standby",
                        FromId: lead.ChatId,
                        ToId: "slot-bus",
                        Points: BuildOrthogonalDrop(startX, startY, busY, midX, tier2Top),
                        Dashed: true,
                        AccentDark: lead.AccentDark,
                        AccentLight: lead.AccentLight,
                        BusLaneY: busY));
                }
                else
                {
                    foreach (int slotNum in validTargets)
                    {
                        assignedSlots.Add(slotNum);
                        var slot = slotLookup[slotNum];
                        polylines.Add(new ConnectorPolyline(
                            Id: $"lead-{idx}-slot-{slotNum}",
                            FromId: lead.ChatId,
                            ToId: $"slot-{slotNum}",
                            Points: BuildOrthogonalDrop(startX, startY, busY, slot.Rect.CenterX, slot.Rect.Top),
                            Dashed: !slot.Active,
                            AccentDark: lead.AccentDark,
                            AccentLight: lead.AccentLight,
                            BusLaneY: busY));
                    }
                }
            }

            // Standby dashed drops for unassigned / idle slots from the bottommost bus rail
            double standbyBusY = tier1Bottom + step * leadCount;
            double standbyOriginX = leads.Count > 0
                ? leads.Average(l => l.Rect.CenterX)
                : (slots[0].Rect.CenterX + slots[^1].Rect.CenterX) * 0.5;
            foreach (var slot in slots)
            {
                if (assignedSlots.Contains(slot.SlotNumber)) continue;
                polylines.Add(new ConnectorPolyline(
                    Id: $"standby-slot-{slot.SlotNumber}",
                    FromId: "lead-bus",
                    ToId: $"slot-{slot.SlotNumber}",
                    Points: BuildOrthogonalDrop(standbyOriginX, tier1Bottom, standbyBusY, slot.Rect.CenterX, slot.Rect.Top),
                    Dashed: true,
                    AccentDark: StandbyDark,
                    AccentLight: StandbyLight,
                    BusLaneY: standbyBusY));
            }

            // Tier-2 -> Tier-3 (0-LLM Local Tools)
            double tier2Bottom = slots.Max(s => s.Rect.Bottom);
            double t23BusY = tier2Bottom + Math.Max(8.0, (tier3ToolsRect.Top - tier2Bottom) * 0.5);
            double toolsMidX = tier3ToolsRect.CenterX;
            var activeSlots = slots.Where(s => s.Active).ToList();
            var feeders = activeSlots.Count > 0 ? activeSlots : slots.Take(1).ToList();
            foreach (var slot in feeders)
            {
                polylines.Add(new ConnectorPolyline(
                    Id: $"slot-{slot.SlotNumber}-tools",
                    FromId: $"slot-{slot.SlotNumber}",
                    ToId: "tier3-tools",
                    Points: BuildOrthogonalDrop(slot.Rect.CenterX, slot.Rect.Bottom, t23BusY, toolsMidX, tier3ToolsRect.Top),
                    Dashed: !slot.Active,
                    AccentDark: ToolsDark,
                    AccentLight: ToolsLight,
                    BusLaneY: t23BusY));
            }
        }

        // Tier-3 -> Tier-4 (Return / Verify Footer)
        double t34BusY = tier3ToolsRect.Bottom + Math.Max(8.0, (tier4ReturnRect.Top - tier3ToolsRect.Bottom) * 0.5);
        polylines.Add(new ConnectorPolyline(
            Id: "tools-return",
            FromId: "tier3-tools",
            ToId: "tier4-return",
            Points: BuildOrthogonalDrop(tier3ToolsRect.CenterX, tier3ToolsRect.Bottom, t34BusY, tier4ReturnRect.CenterX, tier4ReturnRect.Top),
            Dashed: false,
            AccentDark: ToolsDark,
            AccentLight: ToolsLight,
            BusLaneY: t34BusY));

        return new ConnectorRoutePlan(gapPx, polylines);
    }

    private static IReadOnlyList<Point2D> BuildOrthogonalDrop(
        double x0,
        double y0,
        double busY,
        double x1,
        double y1)
    {
        if (Math.Abs(x0 - x1) < 0.01)
        {
            return new[]
            {
                new Point2D(x0, y0),
                new Point2D(x0, y1)
            };
        }

        return new[]
        {
            new Point2D(x0, y0),
            new Point2D(x0, busY),
            new Point2D(x1, busY),
            new Point2D(x1, y1)
        };
    }

    /// <summary>
    /// Computes WCAG 2.1 contrast ratio between two #RRGGBB hex colors (range 1.0..21.0).
    /// </summary>
    public static double ComputeContrastRatio(string hexA, string hexB)
    {
        double l1 = RelativeLuminance(ParseHexRgb(hexA));
        double l2 = RelativeLuminance(ParseHexRgb(hexB));
        double lighter = Math.Max(l1, l2);
        double darker = Math.Min(l1, l2);
        return (lighter + 0.05) / (darker + 0.05);
    }

    private static (byte R, byte G, byte B) ParseHexRgb(string hex)
    {
        string clean = (hex ?? "").Trim().TrimStart('#');
        if (clean.Length == 8) clean = clean[2..]; // strip alpha
        if (clean.Length != 6) return (0, 0, 0);
        byte r = byte.Parse(clean[0..2], NumberStyles.HexNumber, CultureInfo.InvariantCulture);
        byte g = byte.Parse(clean[2..4], NumberStyles.HexNumber, CultureInfo.InvariantCulture);
        byte b = byte.Parse(clean[4..6], NumberStyles.HexNumber, CultureInfo.InvariantCulture);
        return (r, g, b);
    }

    private static double SrgbToLinear(byte channel)
    {
        double c = channel / 255.0;
        return c <= 0.03928 ? c / 12.92 : Math.Pow((c + 0.055) / 1.055, 2.4);
    }

    private static double RelativeLuminance((byte R, byte G, byte B) rgb)
        => 0.2126 * SrgbToLinear(rgb.R) + 0.7152 * SrgbToLinear(rgb.G) + 0.0722 * SrgbToLinear(rgb.B);
}
