use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Point2D {
    pub x: f32,
    pub y: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Rect2D {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl Rect2D {
    pub fn center_x(&self) -> f32 {
        self.x + self.w * 0.5
    }
    pub fn bottom(&self) -> f32 {
        self.y + self.h
    }
    pub fn top(&self) -> f32 {
        self.y
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LeadAnchor {
    pub chat_id: String,
    pub harness_id: String,
    pub accent_dark: String,
    pub accent_light: String,
    pub rect: Rect2D,
    pub assigned_slots: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SlotAnchor {
    pub slot_number: usize,
    pub rect: Rect2D,
    pub active: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ConnectorPolyline {
    pub id: String,
    pub from_id: String,
    pub to_id: String,
    pub points: Vec<Point2D>,
    pub dashed: bool,
    pub accent_dark: String,
    pub accent_light: String,
    pub bus_lane_y: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ConnectorRoutePlan {
    pub tier1_to_tier2_gap_px: f32,
    pub polylines: Vec<ConnectorPolyline>,
}

/// Computes dynamic vertical bus gap `14 + 6 * active_leads` px so 1..4 concurrent Tier-1 leads
/// always have staggered non-overlapping horizontal bus lanes.
pub fn dynamic_tier1_gap_px(active_lead_count: usize) -> f32 {
    14.0 + 6.0 * (active_lead_count.max(1) as f32)
}

/// Pure `OrthogonalConnectorRouter` for `1..4` split Tier-1 Cloud Leads -> `1..8` local GPU slots
/// -> `[03]` 0-LLM Local Tools -> `[04]` Back to Cloud Lead.
///
/// Guarantees:
/// - Every segment is strictly axis-aligned (horizontal or vertical: `dx == 0 || dy == 0`).
/// - Each Tier-1 lead receives a distinct staggered horizontal bus Y (`bus_y`) so horizontal
///   bus segments NEVER overlap!
/// - Unassigned / idle slots receive standby dashed drop connectors.
pub fn route_workflow_connectors(
    leads: &[LeadAnchor],
    slots: &[SlotAnchor],
    tier3_tools_rect: Rect2D,
    tier4_return_rect: Rect2D,
) -> ConnectorRoutePlan {
    let lead_count = leads.len().max(1);
    let gap_px = dynamic_tier1_gap_px(lead_count);
    let mut polylines = Vec::new();

    if !slots.is_empty() {
        let tier1_bottom = leads
            .iter()
            .map(|l| l.rect.bottom())
            .fold(0.0f32, f32::max);
        let tier2_top = slots
            .iter()
            .map(|s| s.rect.top())
            .fold(f32::INFINITY, f32::min);
        let span = (tier2_top - tier1_bottom).max(gap_px);
        let step = span / ((lead_count + 1) as f32);

        let mut assigned_slots: Vec<usize> = Vec::new();

        for (idx, lead) in leads.iter().enumerate() {
            // Distinct staggered Y lane for each Tier-1 lead!
            let bus_y = tier1_bottom + step * ((idx + 1) as f32);
            let start_x = lead.rect.center_x();
            let start_y = lead.rect.bottom();

            if lead.assigned_slots.is_empty() {
                // Standby dashed drop to midpoint of slot bank
                let mid_x = if slots.len() == 1 {
                    slots[0].rect.center_x()
                } else {
                    (slots.first().unwrap().rect.center_x()
                        + slots.last().unwrap().rect.center_x())
                        * 0.5
                };
                polylines.push(ConnectorPolyline {
                    id: format!("standby-lead-{}", lead.chat_id),
                    from_id: lead.chat_id.clone(),
                    to_id: "standby-bus".to_string(),
                    points: vec![
                        Point2D { x: start_x, y: start_y },
                        Point2D { x: start_x, y: bus_y },
                        Point2D { x: mid_x, y: bus_y },
                        Point2D { x: mid_x, y: tier2_top },
                    ],
                    dashed: true,
                    accent_dark: lead.accent_dark.clone(),
                    accent_light: lead.accent_light.clone(),
                    bus_lane_y: bus_y,
                });
            } else {
                for &slot_num in &lead.assigned_slots {
                    let Some(slot) = slots.iter().find(|s| s.slot_number == slot_num) else {
                        continue;
                    };
                    assigned_slots.push(slot_num);
                    let end_x = slot.rect.center_x();
                    let end_y = slot.rect.top();
                    polylines.push(ConnectorPolyline {
                        id: format!("lead-{}-slot-{}", lead.chat_id, slot_num),
                        from_id: lead.chat_id.clone(),
                        to_id: format!("slot-{slot_num}"),
                        points: vec![
                            Point2D { x: start_x, y: start_y },
                            Point2D { x: start_x, y: bus_y },
                            Point2D { x: end_x, y: bus_y },
                            Point2D { x: end_x, y: end_y },
                        ],
                        dashed: !slot.active,
                        accent_dark: lead.accent_dark.clone(),
                        accent_light: lead.accent_light.clone(),
                        bus_lane_y: bus_y,
                    });
                }
            }
        }

        // Standby dashed drops for idle unassigned slots
        let standby_bus_y = tier1_bottom + span * 0.5;
        for slot in slots {
            if !assigned_slots.contains(&slot.slot_number) {
                let x = slot.rect.center_x();
                polylines.push(ConnectorPolyline {
                    id: format!("standby-slot-{}", slot.slot_number),
                    from_id: "standby-bus".to_string(),
                    to_id: format!("slot-{}", slot.slot_number),
                    points: vec![
                        Point2D { x, y: standby_bus_y },
                        Point2D { x, y: slot.rect.top() },
                    ],
                    dashed: true,
                    accent_dark: "#666670".to_string(),
                    accent_light: "#888894".to_string(),
                    bus_lane_y: standby_bus_y,
                });
            }
        }

        // Tier-2 slots -> [03] 0-LLM Local Tools
        let tier2_bottom = slots.iter().map(|s| s.rect.bottom()).fold(0.0f32, f32::max);
        let t2_t3_bus_y = (tier2_bottom + tier3_tools_rect.top()) * 0.5;
        let t3_cx = tier3_tools_rect.center_x();
        for slot in slots {
            let sx = slot.rect.center_x();
            polylines.push(ConnectorPolyline {
                id: format!("slot-{}-to-tools", slot.slot_number),
                from_id: format!("slot-{}", slot.slot_number),
                to_id: "tier3-tools".to_string(),
                points: vec![
                    Point2D { x: sx, y: slot.rect.bottom() },
                    Point2D { x: sx, y: t2_t3_bus_y },
                    Point2D { x: t3_cx, y: t2_t3_bus_y },
                    Point2D { x: t3_cx, y: tier3_tools_rect.top() },
                ],
                dashed: !slot.active,
                accent_dark: "#888894".to_string(),
                accent_light: "#555560".to_string(),
                bus_lane_y: t2_t3_bus_y,
            });
        }
    }

    // [03] 0-LLM Local Tools -> [04] Back to Cloud Lead
    let t3_cx = tier3_tools_rect.center_x();
    let t4_cx = tier4_return_rect.center_x();
    let t3_t4_mid_y = (tier3_tools_rect.bottom() + tier4_return_rect.top()) * 0.5;
    polylines.push(ConnectorPolyline {
        id: "tools-to-return".to_string(),
        from_id: "tier3-tools".to_string(),
        to_id: "tier4-return".to_string(),
        points: vec![
            Point2D { x: t3_cx, y: tier3_tools_rect.bottom() },
            Point2D { x: t3_cx, y: t3_t4_mid_y },
            Point2D { x: t4_cx, y: t3_t4_mid_y },
            Point2D { x: t4_cx, y: tier4_return_rect.top() },
        ],
        dashed: false,
        accent_dark: "#E4E4E7".to_string(),
        accent_light: "#18181B".to_string(),
        bus_lane_y: t3_t4_mid_y,
    });

    ConnectorRoutePlan {
        tier1_to_tier2_gap_px: gap_px,
        polylines,
    }
}

// ============================================================================
// WCAG 2.1 Color Contrast Utilities
// ============================================================================

pub fn parse_hex_rgb(hex: &str) -> Option<(u8, u8, u8)> {
    let clean = hex.trim().trim_start_matches('#');
    if clean.len() != 6 {
        return None;
    }
    let r = u8::from_str_radix(&clean[0..2], 16).ok()?;
    let g = u8::from_str_radix(&clean[2..4], 16).ok()?;
    let b = u8::from_str_radix(&clean[4..6], 16).ok()?;
    Some((r, g, b))
}

fn srgb_channel_to_linear(c: u8) -> f64 {
    let v = (c as f64) / 255.0;
    if v <= 0.03928 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

pub fn relative_luminance(r: u8, g: u8, b: u8) -> f64 {
    0.2126 * srgb_channel_to_linear(r)
        + 0.7152 * srgb_channel_to_linear(g)
        + 0.0722 * srgb_channel_to_linear(b)
}

/// Computes WCAG 2.1 contrast ratio between two `#RRGGBB` hex colors (`1.0`..`21.0`).
pub fn contrast_ratio(fg_hex: &str, bg_hex: &str) -> Option<f64> {
    let (fr, fg, fb) = parse_hex_rgb(fg_hex)?;
    let (br, bg, bb) = parse_hex_rgb(bg_hex)?;
    let l1 = relative_luminance(fr, fg, fb);
    let l2 = relative_luminance(br, bg, bb);
    let (hi, lo) = if l1 >= l2 { (l1, l2) } else { (l2, l1) };
    Some((hi + 0.05) / (lo + 0.05))
}
