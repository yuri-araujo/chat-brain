//! Desktop wallpaper integration. All undocumented Explorer behaviour stays in `windows`;
//! this module decides which part of the desktop each map copy covers.

pub mod startup;
#[cfg(windows)]
pub mod tray;
#[cfg(windows)]
pub mod windows;

use crate::settings::Display;

#[derive(Clone, Debug, PartialEq)]
pub struct Monitor {
    /// System name, e.g. `\\.\DISPLAY1`; identifies the monitor across sessions.
    pub name: String,
    /// `[x, y, width, height]` in physical virtual-desktop pixels.
    pub rect: [i32; 4],
    pub scale: f32,
    pub primary: bool,
}

/// Part of the wallpaper window drawn as one map.
#[derive(Clone, Debug, PartialEq)]
pub struct Region {
    /// Physical pixels from the window's top-left corner.
    pub offset: [f32; 2],
    pub size: [f32; 2],
    pub scale: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Layout {
    /// Window rectangle `[x, y, width, height]` in virtual-desktop pixels.
    pub bounds: [i32; 4],
    pub regions: Vec<Region>,
}

/// Where the wallpaper window goes and how it is split for `display`. Single-monitor
/// choices cover only that monitor, so the others keep the normal Windows wallpaper.
pub fn layout(monitors: &[Monitor], display: &Display) -> Option<Layout> {
    let primary = monitors.iter().find(|m| m.primary).or(monitors.first())?;
    let chosen: Vec<&Monitor> = match display {
        Display::Primary => vec![primary],
        Display::Monitor(name) => vec![monitors.iter().find(|m| &m.name == name).unwrap_or(primary)],
        Display::Each | Display::Span => monitors.iter().collect(),
    };
    let left = chosen.iter().map(|m| m.rect[0]).min()?;
    let top = chosen.iter().map(|m| m.rect[1]).min()?;
    let right = chosen.iter().map(|m| m.rect[0] + m.rect[2]).max()?;
    let bottom = chosen.iter().map(|m| m.rect[1] + m.rect[3]).max()?;
    let bounds = [left, top, right - left, bottom - top];
    let regions = if *display == Display::Span {
        vec![Region { offset: [0.0; 2], size: [bounds[2] as f32, bounds[3] as f32], scale: primary.scale }]
    } else {
        chosen
            .iter()
            .map(|m| Region {
                offset: [(m.rect[0] - left) as f32, (m.rect[1] - top) as f32],
                size: [m.rect[2] as f32, m.rect[3] as f32],
                scale: m.scale,
            })
            .collect()
    };
    Some(Layout { bounds, regions })
}

/// Monitors ordered left to right, then top to bottom, with a user-facing name each.
pub fn labelled(monitors: &[Monitor]) -> Vec<(&Monitor, String)> {
    let mut sorted: Vec<&Monitor> = monitors.iter().collect();
    sorted.sort_by_key(|m| (m.rect[0], m.rect[1]));
    sorted
        .into_iter()
        .enumerate()
        .map(|(i, m)| {
            let primary = if m.primary { ", primary" } else { "" };
            (m, format!("Display {}, {} × {}{primary}", i + 1, m.rect[2], m.rect[3]))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn monitors() -> Vec<Monitor> {
        vec![
            Monitor { name: "A".into(), rect: [0, 0, 1920, 1080], scale: 1.0, primary: true },
            Monitor { name: "B".into(), rect: [1920, -200, 2560, 1440], scale: 1.5, primary: false },
        ]
    }

    #[test]
    fn primary_and_named_monitor_cover_only_that_monitor() {
        let primary = layout(&monitors(), &Display::Primary).unwrap();
        assert_eq!(primary.bounds, [0, 0, 1920, 1080]);
        assert_eq!(primary.regions, [Region { offset: [0.0, 0.0], size: [1920.0, 1080.0], scale: 1.0 }]);

        let second = layout(&monitors(), &Display::Monitor("B".into())).unwrap();
        assert_eq!(second.bounds, [1920, -200, 2560, 1440]);
        assert_eq!(second.regions[0].scale, 1.5);

        let unplugged = layout(&monitors(), &Display::Monitor("gone".into())).unwrap();
        assert_eq!(unplugged, primary, "a missing monitor falls back to the primary");
    }

    #[test]
    fn each_monitor_gets_its_own_region_inside_the_union() {
        let each = layout(&monitors(), &Display::Each).unwrap();
        assert_eq!(each.bounds, [0, -200, 4480, 1440]);
        assert_eq!(each.regions[0].offset, [0.0, 200.0]);
        assert_eq!(each.regions[1].offset, [1920.0, 0.0]);
        assert_eq!(each.regions[1].size, [2560.0, 1440.0]);

        let span = layout(&monitors(), &Display::Span).unwrap();
        assert_eq!(span.bounds, each.bounds);
        assert_eq!(span.regions, [Region { offset: [0.0, 0.0], size: [4480.0, 1440.0], scale: 1.0 }]);
    }

    #[test]
    fn labels_follow_screen_order() {
        let mut swapped = monitors();
        swapped.reverse();
        let labels: Vec<String> = labelled(&swapped).into_iter().map(|(_, l)| l).collect();
        assert_eq!(labels, ["Display 1, 1920 × 1080, primary", "Display 2, 2560 × 1440"]);
    }
}
