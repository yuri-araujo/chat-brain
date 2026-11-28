//! Editorial creative-computing aesthetic with 27 curated dark & light palettes,
//! 15 bundled + system typography options, razor-thin hairlines, and crisp pixel-snapped text.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use egui::epaint::Shadow;
use egui::epaint::text::{FontTweak, VariationCoords};
use egui::{Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Frame, Margin, Stroke, TextStyle, Theme};

use crate::settings::{AccentPreset, FontPreset, ThemePreset};

/// Complete design token palette shared by the WGSL renderer and egui interface.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Palette {
    pub is_light: bool,
    /// Base canvas background.
    pub bg: [u8; 3],
    /// Primary accent tint (cool / teal / cyan / sage / iris).
    pub teal_rgb: [u8; 3],
    /// Secondary warm accent tint (amber / gold / peach / rose / terracotta).
    pub amber_rgb: [u8; 3],
    /// Translucent card surface.
    pub surface: Color32,
    /// Airier semi-transparent glass surface for floating corner widgets.
    pub glass_surface: Color32,
    /// Elevated pill / toolbar surface.
    pub surface_elevated: Color32,
    /// Near-opaque popup / dropdown / tooltip surface so underlying text never bleeds through.
    pub popup_bg: Color32,
    /// Interactive control fill.
    pub subtle: Color32,
    pub hovered: Color32,
    pub active: Color32,
    /// Ultra-delicate 1px architectural hairline.
    pub line: Color32,
    pub line_strong: Color32,
    /// Recessed input / code / section-card background.
    pub extreme_bg: Color32,
    /// Primary ink.
    pub ink: Color32,
    /// Muted body/secondary ink.
    pub ink_muted: Color32,
    /// Faint captions / metadata.
    pub ink_faint: Color32,
    /// Primary accent color.
    pub teal: Color32,
    /// Secondary warm accent color.
    pub amber: Color32,
    /// Text color rendered on top of solid accents.
    pub on_accent: Color32,
    /// Transcript card fills.
    pub user_bubble: Color32,
    pub assistant_bubble: Color32,
}

/// Linearly interpolates two premultiplied `Color32` values for smooth UI micro-transitions.
pub fn lerp_color(a: Color32, b: Color32, t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    let mix = |x: u8, y: u8| (f32::from(x) + (f32::from(y) - f32::from(x)) * t).round().clamp(0.0, 255.0) as u8;
    Color32::from_rgba_premultiplied(mix(a.r(), b.r()), mix(a.g(), b.g()), mix(a.b(), b.b()), mix(a.a(), b.a()))
}

/// Correctly premultiplies `(r, g, b)` by `a` at compile time so translucent colors and
/// hairlines blend accurately without overbright additive artifacts.
const fn rgba(r: u8, g: u8, b: u8, a: u8) -> Color32 {
    let r = ((r as u16 * a as u16 + 127) / 255) as u8;
    let g = ((g as u16 * a as u16 + 127) / 255) as u8;
    let b = ((b as u16 * a as u16 + 127) / 255) as u8;
    Color32::from_rgba_premultiplied(r, g, b, a)
}

const fn mix_u8(a: u8, b: u8, num: u16, den: u16) -> u8 {
    (((a as u16 * (den - num)) + (b as u16 * num) + den / 2) / den) as u8
}

const fn mix_rgb(a: [u8; 3], b: [u8; 3], num: u16, den: u16) -> [u8; 3] {
    [mix_u8(a[0], b[0], num, den), mix_u8(a[1], b[1], num, den), mix_u8(a[2], b[2], num, den)]
}

/// Constructs a balanced dark smoked-glass studio palette from core swatches.
const fn dark_palette(
    bg: [u8; 3],
    surface_rgb: [u8; 3],
    ink: [u8; 3],
    ink_muted: [u8; 3],
    ink_faint: [u8; 3],
    teal_rgb: [u8; 3],
    amber_rgb: [u8; 3],
) -> Palette {
    let elev = mix_rgb(surface_rgb, ink, 4, 100);
    let pop = mix_rgb(surface_rgb, bg, 12, 100);
    let user_b = mix_rgb(surface_rgb, teal_rgb, 11, 100);
    let asst_b = mix_rgb(surface_rgb, bg, 35, 100);
    let ext = mix_rgb(bg, surface_rgb, 24, 100);
    Palette {
        is_light: false,
        bg,
        teal_rgb,
        amber_rgb,
        surface: rgba(surface_rgb[0], surface_rgb[1], surface_rgb[2], 148),
        glass_surface: rgba(surface_rgb[0], surface_rgb[1], surface_rgb[2], 112),
        surface_elevated: rgba(elev[0], elev[1], elev[2], 156),
        popup_bg: rgba(pop[0], pop[1], pop[2], 218),
        subtle: rgba(ink[0], ink[1], ink[2], 20),
        hovered: rgba(ink[0], ink[1], ink[2], 34),
        active: rgba(ink[0], ink[1], ink[2], 48),
        line: rgba(ink[0], ink[1], ink[2], 38),
        line_strong: rgba(ink[0], ink[1], ink[2], 76),
        extreme_bg: rgba(ext[0], ext[1], ext[2], 118),
        ink: Color32::from_rgb(ink[0], ink[1], ink[2]),
        ink_muted: Color32::from_rgb(ink_muted[0], ink_muted[1], ink_muted[2]),
        ink_faint: Color32::from_rgb(ink_faint[0], ink_faint[1], ink_faint[2]),
        teal: Color32::from_rgb(teal_rgb[0], teal_rgb[1], teal_rgb[2]),
        amber: Color32::from_rgb(amber_rgb[0], amber_rgb[1], amber_rgb[2]),
        on_accent: Color32::from_rgb(bg[0], bg[1], bg[2]),
        user_bubble: rgba(user_b[0], user_b[1], user_b[2], 136),
        assistant_bubble: rgba(asst_b[0], asst_b[1], asst_b[2], 116),
    }
}

/// Constructs a balanced light editorial-paper studio palette from core swatches.
const fn light_palette(
    bg: [u8; 3],
    surface_rgb: [u8; 3],
    ink: [u8; 3],
    ink_muted: [u8; 3],
    ink_faint: [u8; 3],
    teal_rgb: [u8; 3],
    amber_rgb: [u8; 3],
) -> Palette {
    let elev = mix_rgb(surface_rgb, [255, 255, 255], 45, 100);
    let ext = mix_rgb(bg, ink, 7, 100);
    let user_b = mix_rgb(bg, teal_rgb, 8, 100);
    Palette {
        is_light: true,
        bg,
        teal_rgb,
        amber_rgb,
        surface: rgba(surface_rgb[0], surface_rgb[1], surface_rgb[2], 168),
        glass_surface: rgba(surface_rgb[0], surface_rgb[1], surface_rgb[2], 132),
        surface_elevated: rgba(elev[0], elev[1], elev[2], 178),
        popup_bg: rgba(surface_rgb[0], surface_rgb[1], surface_rgb[2], 228),
        subtle: rgba(ink[0], ink[1], ink[2], 15),
        hovered: rgba(ink[0], ink[1], ink[2], 28),
        active: rgba(ink[0], ink[1], ink[2], 42),
        line: rgba(ink[0], ink[1], ink[2], 38),
        line_strong: rgba(ink[0], ink[1], ink[2], 78),
        extreme_bg: rgba(ext[0], ext[1], ext[2], 136),
        ink: Color32::from_rgb(ink[0], ink[1], ink[2]),
        ink_muted: Color32::from_rgb(ink_muted[0], ink_muted[1], ink_muted[2]),
        ink_faint: Color32::from_rgb(ink_faint[0], ink_faint[1], ink_faint[2]),
        teal: Color32::from_rgb(teal_rgb[0], teal_rgb[1], teal_rgb[2]),
        amber: Color32::from_rgb(amber_rgb[0], amber_rgb[1], amber_rgb[2]),
        on_accent: Color32::from_rgb(252, 251, 249),
        user_bubble: rgba(user_b[0], user_b[1], user_b[2], 154),
        assistant_bubble: rgba(255, 255, 255, 150),
    }
}

impl Palette {
    pub const fn of(preset: ThemePreset) -> Self {
        match preset {
            // ---------- Dark Themes ----------
            ThemePreset::Obsidian => dark_palette(
                [8, 10, 15],
                [17, 22, 34],
                [242, 239, 233],
                [168, 176, 192],
                [118, 128, 148],
                [90, 209, 200],
                [242, 184, 114],
            ),
            ThemePreset::CatppuccinMocha => dark_palette(
                [17, 17, 27],     // Crust #11111b
                [30, 30, 46],     // Base #1e1e2e
                [205, 214, 244],  // Text #cdd6f4
                [166, 173, 200],  // Subtext0 #a6adc8
                [127, 132, 156],  // Overlay1 #7f849c
                [203, 166, 247],  // Mauve #cba6f7
                [243, 139, 168],  // Rose/Pink #f38ba8
            ),
            ThemePreset::TokyoNight => dark_palette(
                [22, 22, 30],     // #16161e
                [26, 27, 38],     // #1a1b26
                [192, 202, 245],  // #c0caf5
                [169, 177, 214],  // #a9b1d6
                [115, 122, 162],  // #737aa2
                [122, 162, 247],  // Blue #7aa2f7
                [187, 154, 247],  // Violet #bb9af7
            ),
            ThemePreset::RosePine => dark_palette(
                [19, 17, 29],     // #13111d
                [31, 29, 46],     // #1f1d2e
                [224, 222, 244],  // #e0def4
                [170, 166, 198],  // #aaa6c6
                [128, 123, 158],  // #807b9e
                [156, 207, 216],  // Foam #9ccfd8
                [235, 111, 146],  // Love #eb6f92
            ),
            ThemePreset::Nord => dark_palette(
                [28, 33, 43],     // Deep Polar #1c212b
                [46, 52, 64],     // Nord0 #2e3440
                [236, 239, 244],  // Snow Storm #eceff4
                [186, 196, 212],  // #bac4d4
                [132, 144, 168],  // #8490a8
                [136, 192, 208],  // Frost #88c0d0
                [180, 142, 173],  // Aurora Lavender #b48ead
            ),
            ThemePreset::GruvboxDark => dark_palette(
                [29, 32, 33],     // bg0_h #1d2021
                [40, 40, 40],     // bg0 #282828
                [235, 219, 178],  // fg1 #ebdbb2
                [189, 174, 147],  // fg3 #bdae93
                [146, 131, 116],  // gray #928374
                [142, 192, 124],  // aqua #8ec07c
                [250, 189, 47],   // yellow #fabd2f
            ),
            ThemePreset::EverforestDark => dark_palette(
                [30, 35, 38],     // bg_dim #1e2326
                [45, 53, 59],     // bg0 #2d353b
                [211, 198, 170],  // fg #d3c6aa
                [167, 176, 158],  // #a7b09e
                [133, 146, 137],  // grey1 #859289
                [131, 192, 146],  // aqua #83c092
                [214, 153, 182],  // blossom plum #d699b6
            ),
            ThemePreset::Kanagawa => dark_palette(
                [22, 22, 29],     // sumiInk0 #16161d
                [31, 31, 40],     // sumiInk3 #1f1f28
                [220, 215, 186],  // fujiWhite #dcd7ba
                [178, 174, 152],  // #b2ae98
                [132, 130, 116],  // #848274
                [126, 156, 216],  // crystalBlue #7e9cd8
                [210, 126, 153],  // sakuraPink #d27e99
            ),
            ThemePreset::Dracula => dark_palette(
                [30, 31, 41],     // #1e1f29
                [40, 42, 54],     // #282a36
                [248, 248, 242],  // #f8f8f2
                [186, 191, 214],  // #babfd6
                [130, 140, 178],  // #828cb2
                [189, 147, 249],  // Purple #bd93f9
                [255, 121, 198],  // Pink #ff79c6
            ),
            ThemePreset::OneDarkPro => dark_palette(
                [28, 31, 38],     // #1c1f26
                [40, 44, 52],     // #282c34
                [215, 220, 230],  // #d7dce6
                [171, 178, 191],  // #abb2bf
                [122, 130, 148],  // #7a8294
                [97, 175, 239],   // Blue #61afef
                [198, 120, 221],  // Purple #c678dd
            ),
            ThemePreset::MidnightBlue => dark_palette(
                [11, 19, 43],     // #0b132b
                [22, 34, 66],     // #162242
                [235, 241, 252],  // #ebf1fc
                [162, 178, 210],  // #a2b2d2
                [114, 132, 168],  // #7284a8
                [104, 184, 252],  // Electric Sky
                [168, 146, 250],  // Periwinkle Iris
            ),
            ThemePreset::Abyss => dark_palette(
                [6, 10, 20],
                [14, 22, 38],
                [232, 238, 248],
                [154, 170, 196],
                [110, 126, 154],
                [86, 212, 236],   // Abyssal Cyan
                [242, 118, 152],  // Deep Coral Pink
            ),
            ThemePreset::Bioluminescent => dark_palette(
                [4, 12, 15],
                [11, 25, 31],
                [228, 244, 242],
                [146, 182, 186],
                [102, 138, 144],
                [76, 232, 196],   // Biolume Mint
                [242, 116, 212],  // Electric Magenta
            ),
            ThemePreset::Forest => dark_palette(
                [9, 16, 13],
                [17, 29, 23],
                [234, 242, 236],
                [160, 184, 170],
                [114, 140, 126],
                [96, 218, 156],   // Emerald
                [108, 204, 224],  // Creek Cyan
            ),
            ThemePreset::Crimson => dark_palette(
                [17, 10, 14],
                [31, 18, 25],
                [245, 236, 239],
                [192, 164, 174],
                [144, 118, 128],
                [244, 118, 148],  // Velvet Rose
                [204, 138, 242],  // Orchid Lavender
            ),

            // ---------- Light Themes ----------
            ThemePreset::Paper => light_palette(
                [246, 244, 238],
                [255, 254, 250],
                [20, 23, 31],
                [70, 78, 94],
                [98, 106, 122],
                [14, 138, 128],   // Ink Teal
                [42, 102, 198],   // Cobalt Ink
            ),
            ThemePreset::CatppuccinLatte => light_palette(
                [239, 241, 245],  // Base #eff1f5
                [249, 250, 252],
                [76, 79, 105],    // Text #4c4f69
                [108, 111, 133],  // Subtext0 #6c6f85
                [132, 136, 156],
                [136, 57, 239],   // Mauve #8839ef
                [210, 15, 57],    // Red/Rose #d20f39
            ),
            ThemePreset::RosePineDawn => light_palette(
                [250, 244, 237],  // Base #faf4ed
                [255, 250, 243],  // Surface #fffaf3
                [87, 82, 121],    // Text #575279
                [121, 117, 147],  // Subtle #797593
                [148, 143, 168],
                [40, 105, 131],   // Pine #286983
                [180, 99, 122],   // Love #b4637a
            ),
            ThemePreset::EverforestLight => light_palette(
                [253, 246, 227],  // bg0 #fdf6e3
                [255, 251, 240],
                [92, 106, 114],   // fg #5c6a72
                [122, 132, 120],  // grey2 #7a8478
                [147, 159, 145],
                [53, 167, 124],   // aqua #35a77c
                [175, 100, 145],  // wild plum
            ),
            ThemePreset::SolarizedLight => light_palette(
                [253, 246, 227],  // base3 #fdf6e3
                [245, 238, 218],  // base2 soft
                [7, 54, 66],      // base02 #073642
                [88, 110, 117],   // base01 #586e75
                [116, 134, 140],
                [42, 161, 152],   // cyan #2aa198
                [211, 54, 130],   // magenta #d33682
            ),
            ThemePreset::GruvboxLight => light_palette(
                [251, 241, 199],  // bg0 #fbf1c7
                [253, 246, 216],
                [60, 56, 54],     // fg1 #3c3836
                [102, 92, 84],    // fg3 #665c54
                [136, 124, 112],
                [66, 123, 88],    // aqua #427b58
                [175, 58, 3],     // terracotta orange #af3a03
            ),
            ThemePreset::SageGreen => light_palette(
                [238, 243, 237],  // soft botanical sage
                [249, 252, 248],
                [30, 44, 36],
                [74, 94, 82],
                [106, 126, 114],
                [52, 128, 102],   // sage emerald
                [124, 92, 168],   // wild lavender
            ),
            ThemePreset::WarmMinimalism => light_palette(
                [247, 242, 235],  // warm linen #f7f2eb
                [254, 251, 247],
                [44, 38, 34],
                [102, 92, 84],
                [136, 124, 114],
                [74, 122, 114],   // muted slate-sage
                [192, 106, 68],   // warm clay
            ),
            ThemePreset::LavenderMist => light_palette(
                [244, 241, 250],  // #f4f1fa
                [252, 251, 255],
                [44, 38, 66],
                [96, 88, 126],
                [128, 120, 158],
                [108, 86, 214],   // soft iris
                [196, 86, 132],   // dusty rose
            ),
            ThemePreset::MutedTerracotta => light_palette(
                [246, 238, 232],  // warm plaster #f6eee8
                [253, 249, 246],
                [52, 36, 32],
                [112, 86, 78],
                [144, 118, 108],
                [64, 126, 116],   // muted eucalyptus
                [196, 92, 62],    // muted terracotta
            ),
            ThemePreset::DustyPastels => light_palette(
                [245, 241, 244],  // soft blush stone
                [253, 251, 252],
                [48, 44, 56],
                [104, 96, 114],
                [136, 128, 146],
                [78, 124, 186],   // powder cobalt
                [196, 98, 136],   // dusty rose
            ),
            ThemePreset::Mist => light_palette(
                [240, 244, 249],
                [252, 253, 255],
                [20, 28, 44],
                [74, 88, 112],
                [104, 118, 142],
                [42, 108, 216],   // mist cobalt
                [126, 82, 204],   // indigo violet
            ),
        }
    }

    /// Returns the resolved palette for `preset` with an optional user `AccentPreset` override.
    pub const fn resolved(preset: ThemePreset, accent: AccentPreset) -> Self {
        Self::of(preset).with_accent(accent)
    }

    /// Applies an `AccentPreset` override to primary (`teal`) and heading/eyebrow (`amber`) accents,
    /// tuned cleanly for dark vs. light themes.
    pub const fn with_accent(mut self, accent: AccentPreset) -> Self {
        let pair: Option<([u8; 3], [u8; 3])> = match (accent, self.is_light) {
            (AccentPreset::ThemeDefault, _) => None,
            (AccentPreset::IceBlue, false) => Some(([106, 184, 254], [156, 174, 255])),
            (AccentPreset::IceBlue, true) => Some(([34, 108, 212], [68, 92, 204])),
            (AccentPreset::Cyan, false) => Some(([76, 220, 232], [116, 198, 252])),
            (AccentPreset::Cyan, true) => Some(([14, 142, 158], [32, 116, 196])),
            (AccentPreset::Violet, false) => Some(([178, 142, 252], [214, 146, 248])),
            (AccentPreset::Violet, true) => Some(([118, 66, 212], [154, 68, 198])),
            (AccentPreset::Rose, false) => Some(([238, 128, 172], [248, 114, 152])),
            (AccentPreset::Rose, true) => Some(([196, 62, 118], [210, 48, 92])),
            (AccentPreset::Coral, false) => Some(([246, 144, 120], [250, 126, 134])),
            (AccentPreset::Coral, true) => Some(([204, 84, 58], [210, 68, 86])),
            (AccentPreset::Emerald, false) => Some(([88, 220, 166], [104, 210, 208])),
            (AccentPreset::Emerald, true) => Some(([26, 146, 104], [24, 134, 144])),
            (AccentPreset::Amber, false) => Some(([90, 209, 200], [242, 184, 114])),
            (AccentPreset::Amber, true) => Some(([14, 138, 128], [194, 120, 36])),
            (AccentPreset::Monochrome, false) => Some(([176, 188, 206], [228, 234, 244])),
            (AccentPreset::Monochrome, true) => Some(([78, 88, 106], [36, 42, 54])),
        };
        if let Some((primary, heading)) = pair {
            self.teal_rgb = primary;
            self.amber_rgb = heading;
            self.teal = Color32::from_rgb(primary[0], primary[1], primary[2]);
            self.amber = Color32::from_rgb(heading[0], heading[1], heading[2]);
            let user_b = if self.is_light {
                mix_rgb(self.bg, primary, 8, 100)
            } else {
                mix_rgb(self.bg, primary, 13, 100)
            };
            self.user_bubble = rgba(user_b[0], user_b[1], user_b[2], if self.is_light { 154 } else { 136 });
        }
        self
    }

    pub fn bg_f32(&self) -> [f32; 3] {
        self.bg.map(|c| f32::from(c) / 255.0)
    }

    pub fn teal_f32(&self) -> [f32; 3] {
        self.teal_rgb.map(|c| f32::from(c) / 255.0)
    }

    pub fn amber_f32(&self) -> [f32; 3] {
        self.amber_rgb.map(|c| f32::from(c) / 255.0)
    }

    /// Quiet borderless translucent card frame.
    pub fn card(&self) -> Frame {
        let shadow_alpha = if self.is_light { 16 } else { 76 };
        Frame::new()
            .fill(self.surface)
            .stroke(Stroke::NONE)
            .corner_radius(14)
            .inner_margin(14)
            .shadow(Shadow { offset: [0, 10], blur: 26, spread: 0, color: Color32::from_black_alpha(shadow_alpha) })
    }

    /// Airier borderless semi-transparent smoked-glass frame for unobtrusive corner HUD widgets.
    pub fn glass_card(&self) -> Frame {
        let shadow_alpha = if self.is_light { 12 } else { 62 };
        Frame::new()
            .fill(self.glass_surface)
            .stroke(Stroke::NONE)
            .corner_radius(13)
            .inner_margin(Margin::symmetric(12, 10))
            .shadow(Shadow { offset: [0, 8], blur: 22, spread: 0, color: Color32::from_black_alpha(shadow_alpha) })
    }

    /// Compact borderless rounded-full floating bar / pill.
    pub fn pill(&self) -> Frame {
        let shadow_alpha = if self.is_light { 14 } else { 68 };
        Frame::new()
            .fill(self.surface_elevated)
            .stroke(Stroke::NONE)
            .corner_radius(20)
            .inner_margin(Margin::symmetric(12, 6))
            .shadow(Shadow { offset: [0, 8], blur: 20, spread: 0, color: Color32::from_black_alpha(shadow_alpha) })
    }

    /// Transient borderless hover card / popover.
    pub fn tip(&self) -> Frame {
        let shadow_alpha = if self.is_light { 18 } else { 80 };
        Frame::new()
            .fill(self.popup_bg)
            .stroke(Stroke::NONE)
            .corner_radius(12)
            .inner_margin(Margin::symmetric(12, 9))
            .shadow(Shadow { offset: [0, 8], blur: 22, spread: 0, color: Color32::from_black_alpha(shadow_alpha) })
    }
}

/// Curated 5-stop authentic multi-accent palette tailored to each dark and light theme preset,
/// used by `ColorPalette::ThemeMulti` so every theme expresses its full chromatic identity.
pub const fn theme_multi_accents(preset: ThemePreset) -> [[u8; 3]; 5] {
    match preset {
        // ---------- Dark Themes ----------
        ThemePreset::Obsidian => [
            [88, 214, 202],   // electric teal
            [114, 174, 248],  // cerulean
            [182, 146, 248],  // amethyst
            [244, 134, 168],  // coral rose
            [244, 192, 114],  // warm gold
        ],
        ThemePreset::CatppuccinMocha => [
            [148, 226, 213],  // Teal #94e2d5
            [137, 180, 250],  // Blue #89b4fa
            [203, 166, 247],  // Mauve #cba6f7
            [243, 139, 168],  // Red/Pink #f38ba8
            [250, 179, 135],  // Peach #fab387
        ],
        ThemePreset::TokyoNight => [
            [115, 218, 202],  // Teal #73daca
            [122, 162, 247],  // Blue #7aa2f7
            [187, 154, 247],  // Purple #bb9af7
            [247, 118, 142],  // Magenta/Red #f7768e
            [224, 175, 104],  // Amber #e0af68
        ],
        ThemePreset::RosePine => [
            [156, 207, 216],  // Foam #9ccfd8
            [102, 168, 202],  // Pine light
            [196, 167, 231],  // Iris #c4a7e7
            [235, 111, 146],  // Love #eb6f92
            [246, 193, 119],  // Gold #f6c177
        ],
        ThemePreset::Nord => [
            [143, 188, 187],  // Frost Mint #8fbcbb
            [129, 161, 193],  // Frost Blue #81a1c1
            [180, 142, 173],  // Aurora Purple #b48ead
            [191, 97, 106],   // Aurora Red #bf616a
            [235, 203, 139],  // Aurora Yellow #ebcb8b
        ],
        ThemePreset::GruvboxDark => [
            [142, 192, 124],  // Aqua #8ec07c
            [131, 165, 152],  // Blue #83a598
            [211, 134, 155],  // Purple #d3869b
            [251, 73, 52],    // Red #fb4934
            [250, 189, 47],   // Yellow #fabd2f
        ],
        ThemePreset::EverforestDark => [
            [131, 192, 146],  // Aqua #83c092
            [127, 187, 179],  // Blue #7fbbb3
            [214, 153, 182],  // Purple #d699b6
            [230, 126, 128],  // Red #e67e80
            [219, 188, 127],  // Yellow #dbbc7f
        ],
        ThemePreset::Kanagawa => [
            [122, 168, 159],  // Wave Aqua
            [126, 156, 216],  // Crystal Blue
            [149, 127, 184],  // Oni Violet
            [228, 104, 118],  // Wave Red
            [230, 195, 132],  // Carp Yellow
        ],
        ThemePreset::Dracula => [
            [80, 250, 123],   // Green #50fa7b
            [139, 233, 253],  // Cyan #8be9fd
            [189, 147, 249],  // Purple #bd93f9
            [255, 121, 198],  // Pink #ff79c6
            [255, 184, 108],  // Orange #ffb86c
        ],
        ThemePreset::OneDarkPro => [
            [86, 182, 194],   // Cyan #56b6c2
            [97, 175, 239],   // Blue #61afef
            [198, 120, 221],  // Purple #c678dd
            [224, 108, 117],  // Red #e06c75
            [229, 192, 123],  // Chalky #e5c07b
        ],
        ThemePreset::MidnightBlue => [
            [91, 192, 190],   // Seafoam
            [110, 168, 254],  // Sky Blue
            [168, 139, 250],  // Violet
            [244, 114, 182],  // Rose Pink
            [244, 192, 120],  // Warm Gold
        ],
        ThemePreset::Abyss => [
            [96, 210, 228],   // Abyssal Cyan
            [94, 156, 246],   // Deep Sapphire
            [166, 130, 248],  // Biolume Violet
            [240, 116, 156],  // Coral Pink
            [244, 182, 108],  // Amber Glow
        ],
        ThemePreset::Bioluminescent => [
            [76, 224, 196],   // Biolume Teal
            [84, 200, 245],   // Lagoon Blue
            [164, 146, 252],  // Jellyfish Lavender
            [250, 122, 174],  // Reef Magenta
            [248, 186, 110],  // Phosphor Gold
        ],
        ThemePreset::Forest => [
            [104, 214, 164],  // Emerald
            [108, 196, 214],  // Creek Cyan
            [164, 158, 232],  // Twilight Iris
            [232, 138, 134],  // Wild Berry
            [236, 186, 108],  // Sunbeam Ochre
        ],
        ThemePreset::Crimson => [
            [240, 124, 146],  // Velvet Rose
            [202, 136, 234],  // Orchid Plum
            [126, 178, 236],  // Steel Sapphire
            [118, 212, 196],  // Jade Mint
            [242, 198, 126],  // Gilded Gold
        ],

        // ---------- Light Themes ----------
        ThemePreset::Paper => [
            [14, 138, 128],   // Ink Teal
            [38, 102, 196],   // Cobalt Ink
            [128, 72, 196],   // Plum Ink
            [196, 68, 98],    // Carmine
            [194, 120, 36],   // Warm Ochre
        ],
        ThemePreset::CatppuccinLatte => [
            [23, 146, 153],   // Teal #179299
            [30, 102, 245],   // Blue #1e66f5
            [136, 57, 239],   // Mauve #8839ef
            [210, 15, 57],    // Red #d20f39
            [224, 112, 42],   // Peach
        ],
        ThemePreset::RosePineDawn => [
            [40, 105, 131],   // Pine #286983
            [86, 148, 159],   // Foam #56949f
            [144, 122, 169],  // Iris #907aa9
            [180, 99, 122],   // Love #b4637a
            [234, 157, 52],   // Gold #ea9d34
        ],
        ThemePreset::EverforestLight => [
            [53, 167, 124],   // Aqua
            [58, 148, 197],   // Blue
            [175, 100, 145],  // Purple
            [216, 85, 82],    // Red
            [210, 148, 20],   // Ochre
        ],
        ThemePreset::SolarizedLight => [
            [42, 161, 152],   // Cyan
            [38, 139, 210],   // Blue
            [108, 113, 196],  // Violet
            [211, 54, 130],   // Magenta
            [181, 137, 0],    // Yellow
        ],
        ThemePreset::GruvboxLight => [
            [66, 123, 88],    // Aqua
            [7, 102, 120],    // Blue
            [143, 63, 113],   // Purple
            [157, 0, 6],      // Red
            [181, 118, 20],   // Yellow
        ],
        ThemePreset::SageGreen => [
            [56, 126, 102],   // Sage Emerald
            [52, 118, 152],   // Slate Blue
            [126, 94, 164],   // Wild Lavender
            [188, 86, 98],    // Rosehip
            [186, 124, 58],   // Honey Ochre
        ],
        ThemePreset::WarmMinimalism => [
            [72, 122, 114],   // Slate Sage
            [70, 108, 156],   // Denim Ink
            [138, 92, 142],   // Muted Plum
            [186, 86, 82],    // Sienna Rose
            [192, 116, 70],   // Warm Clay
        ],
        ThemePreset::LavenderMist => [
            [62, 138, 152],   // Mist Teal
            [86, 106, 204],   // Periwinkle
            [128, 86, 198],   // Soft Iris
            [196, 88, 132],   // Dusty Rose
            [202, 124, 68],   // Apricot
        ],
        ThemePreset::MutedTerracotta => [
            [68, 128, 118],   // Eucalyptus
            [68, 112, 158],   // Mineral Blue
            [138, 86, 138],   // Fig
            [196, 98, 66],    // Terracotta
            [194, 138, 48],   // Ochre Gold
        ],
        ThemePreset::DustyPastels => [
            [72, 138, 152],   // Sea Glass
            [86, 116, 184],   // Powder Cobalt
            [146, 102, 178],  // Dusty Lilac
            [196, 104, 128],  // Rose Clay
            [204, 128, 88],   // Dusty Peach
        ],
        ThemePreset::Mist => [
            [24, 138, 146],   // Harbor Teal
            [46, 108, 212],   // Mist Cobalt
            [124, 86, 198],   // Indigo Violet
            [196, 76, 112],   // Berry
            [198, 102, 58],   // Copper
        ],
    }
}

pub fn semibold() -> FontFamily {
    FontFamily::Name("semibold".into())
}

/// Editorial italic serif family for expressive brand title accents.
pub fn serif_italic() -> FontFamily {
    FontFamily::Name("serif-italic".into())
}

pub fn install(ctx: &egui::Context, preset: ThemePreset, accent: AccentPreset, font: FontPreset) {
    apply_font(ctx, font);
    // Keep egui's default `round_text_to_pixels = true`: epaint packs glyph quads tightly to
    // their bitmap bounds, so disabling pixel snapping lets fractional layout coordinates
    // blur rows via bilinear filtering and clip ~1px off the top or bottom edge of glyphs.
    ctx.options_mut(|o| {
        o.tessellation_options.round_text_to_pixels = true;
    });
    apply_preset(ctx, preset, accent);
    for theme in [Theme::Dark, Theme::Light] {
        ctx.style_mut_of(theme, |style| {
            style.animation_time = 0.16;
            style.text_styles = BTreeMap::from([
                (TextStyle::Small, FontId::proportional(11.5)),
                (TextStyle::Body, FontId::proportional(13.5)),
                (TextStyle::Button, FontId::proportional(12.5)),
                (TextStyle::Heading, FontId::new(19.0, semibold())),
                (TextStyle::Monospace, FontId::monospace(11.5)),
            ]);
            let spacing = &mut style.spacing;
            spacing.item_spacing = egui::vec2(8.0, 7.0);
            spacing.button_padding = egui::vec2(10.0, 5.0);
            spacing.interact_size.y = 25.0;
            spacing.slider_width = 165.0;
            spacing.combo_width = 215.0;
            spacing.window_margin = Margin::same(16);
            // Solid, spaced scrollbar so it never floats over list numbers, sliders, or text.
            let mut scroll = egui::style::ScrollStyle::solid();
            scroll.bar_width = 5.5;
            scroll.bar_inner_margin = 8.0;
            scroll.bar_outer_margin = 2.0;
            scroll.handle_min_length = 28.0;
            scroll.dormant_background_opacity = 0.0;
            scroll.active_background_opacity = 0.14;
            scroll.interact_background_opacity = 0.24;
            scroll.dormant_handle_opacity = 0.34;
            scroll.active_handle_opacity = 0.65;
            scroll.interact_handle_opacity = 0.92;
            spacing.scroll = scroll;
        });
    }
}

pub fn apply_font(ctx: &egui::Context, font: FontPreset) {
    ctx.set_fonts(fonts(font));
}

pub fn apply_preset(ctx: &egui::Context, preset: ThemePreset, accent: AccentPreset) {
    let p = Palette::resolved(preset, accent);
    let egui_theme = if p.is_light { Theme::Light } else { Theme::Dark };
    ctx.set_theme(egui_theme);
    ctx.set_visuals_of(egui_theme, visuals(p));
}

/// Switches egui's built-in and custom transition durations off in Performance Mode so the app
/// renders pure still frames with zero idle repaint loops.
pub fn apply_performance_mode(ctx: &egui::Context, enabled: bool) {
    let anim = if enabled { 0.0 } else { 0.16 };
    for theme in [Theme::Dark, Theme::Light] {
        ctx.style_mut_of(theme, |style| {
            style.animation_time = anim;
        });
    }
}

/// Candidate directories for bundled `assets/fonts/` and system/user fonts.
fn font_search_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        dirs.push(dir.join("assets").join("fonts"));
        if let Some(root) = dir.parent().and_then(|p| p.parent()) {
            dirs.push(root.join("assets").join("fonts"));
        }
    }
    dirs.push(PathBuf::from("assets").join("fonts"));
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        dirs.push(PathBuf::from(local).join("Microsoft").join("Windows").join("Fonts"));
    }
    if let Some(win) = std::env::var_os("WINDIR") {
        dirs.push(PathBuf::from(win).join("Fonts"));
    }
    dirs
}

fn load_font_bytes(dirs: &[PathBuf], candidates: &[&str]) -> Option<Vec<u8>> {
    for &name in candidates {
        for dir in dirs {
            let path = dir.join(name);
            if let Ok(bytes) = std::fs::read(&path) {
                return Some(bytes);
            }
        }
    }
    None
}

struct FontSpec {
    regular: &'static [&'static str],
    /// Separate static semibold file; when empty, `regular` is loaded again with `wght = semibold_wght`.
    bold: &'static [&'static str],
    italic: &'static [&'static str],
    mono: &'static [&'static str],
    regular_wght: Option<f32>,
    semibold_wght: Option<f32>,
    scale: f32,
    /// When true (monospace presets), apply the font to both Proportional and Monospace families.
    is_mono_ui: bool,
}

fn font_spec(preset: FontPreset) -> FontSpec {
    match preset {
        FontPreset::Inter => FontSpec {
            regular: &["Inter.ttf", "segoeui.ttf"],
            bold: &[],
            italic: &["georgiai.ttf", "Lora-Italic.ttf"],
            mono: &["JetBrainsMono.ttf", "CascadiaMono.ttf", "consola.ttf"],
            regular_wght: Some(400.0),
            semibold_wght: Some(600.0),
            scale: 1.0,
            is_mono_ui: false,
        },
        FontPreset::Geist => FontSpec {
            regular: &["Geist.ttf", "Inter.ttf", "segoeui.ttf"],
            bold: &[],
            italic: &["georgiai.ttf", "Lora-Italic.ttf"],
            mono: &["JetBrainsMono.ttf", "CascadiaMono.ttf", "consola.ttf"],
            regular_wght: Some(400.0),
            semibold_wght: Some(600.0),
            scale: 1.0,
            is_mono_ui: false,
        },
        FontPreset::Manrope => FontSpec {
            regular: &["Manrope.ttf", "Inter.ttf", "segoeui.ttf"],
            bold: &[],
            italic: &["georgiai.ttf", "Lora-Italic.ttf"],
            mono: &["JetBrainsMono.ttf", "CascadiaMono.ttf", "consola.ttf"],
            regular_wght: Some(450.0),
            semibold_wght: Some(650.0),
            scale: 1.0,
            is_mono_ui: false,
        },
        FontPreset::Nunito => FontSpec {
            regular: &["Nunito.ttf", "Inter.ttf", "segoeui.ttf"],
            bold: &[],
            italic: &["georgiai.ttf", "Lora-Italic.ttf"],
            mono: &["MapleMono.ttf", "JetBrainsMono.ttf", "CascadiaMono.ttf"],
            regular_wght: Some(450.0),
            semibold_wght: Some(700.0),
            scale: 1.02,
            is_mono_ui: false,
        },
        FontPreset::DmSans => FontSpec {
            regular: &["DMSans.ttf", "Inter.ttf", "segoeui.ttf"],
            bold: &[],
            italic: &["georgiai.ttf", "Lora-Italic.ttf"],
            mono: &["JetBrainsMono.ttf", "CascadiaMono.ttf", "consola.ttf"],
            regular_wght: Some(400.0),
            semibold_wght: Some(600.0),
            scale: 1.0,
            is_mono_ui: false,
        },
        FontPreset::Satoshi => FontSpec {
            regular: &["Satoshi.ttf", "Inter.ttf", "segoeui.ttf"],
            bold: &[],
            italic: &["Satoshi-Italic.ttf", "georgiai.ttf"],
            mono: &["JetBrainsMono.ttf", "CascadiaMono.ttf", "consola.ttf"],
            regular_wght: Some(450.0),
            semibold_wght: Some(650.0),
            scale: 1.0,
            is_mono_ui: false,
        },
        FontPreset::Fraunces => FontSpec {
            regular: &["Fraunces.ttf", "Lora.ttf", "georgia.ttf"],
            bold: &[],
            italic: &["Lora-Italic.ttf", "georgiai.ttf"],
            mono: &["IBMPlexMono-Regular.ttf", "CascadiaMono.ttf", "consola.ttf"],
            regular_wght: Some(400.0),
            semibold_wght: Some(620.0),
            scale: 1.0,
            is_mono_ui: false,
        },
        FontPreset::Lora => FontSpec {
            regular: &["Lora.ttf", "georgia.ttf"],
            bold: &[],
            italic: &["Lora-Italic.ttf", "georgiai.ttf"],
            mono: &["IBMPlexMono-Regular.ttf", "CascadiaMono.ttf", "consola.ttf"],
            regular_wght: Some(420.0),
            semibold_wght: Some(650.0),
            scale: 1.02,
            is_mono_ui: false,
        },
        FontPreset::CormorantGaramond => FontSpec {
            regular: &["CormorantGaramond.ttf", "Lora.ttf", "georgia.ttf"],
            bold: &[],
            italic: &["CormorantGaramond-Italic.ttf", "georgiai.ttf"],
            mono: &["IBMPlexMono-Regular.ttf", "CascadiaMono.ttf", "consola.ttf"],
            regular_wght: Some(500.0),
            semibold_wght: Some(700.0),
            scale: 1.16,
            is_mono_ui: false,
        },
        FontPreset::JetBrainsMono => FontSpec {
            regular: &["JetBrainsMono.ttf", "CascadiaMono.ttf", "consola.ttf"],
            bold: &[],
            italic: &["georgiai.ttf"],
            mono: &["JetBrainsMono.ttf", "CascadiaMono.ttf", "consola.ttf"],
            regular_wght: Some(400.0),
            semibold_wght: Some(600.0),
            scale: 0.96,
            is_mono_ui: true,
        },
        FontPreset::MapleMono => FontSpec {
            regular: &["MapleMono.ttf", "JetBrainsMono.ttf", "CascadiaMono.ttf"],
            bold: &[],
            italic: &["MapleMono-Italic.ttf", "georgiai.ttf"],
            mono: &["MapleMono.ttf", "JetBrainsMono.ttf", "CascadiaMono.ttf"],
            regular_wght: Some(400.0),
            semibold_wght: Some(600.0),
            scale: 0.96,
            is_mono_ui: true,
        },
        FontPreset::IbmPlexMono => FontSpec {
            regular: &["IBMPlexMono-Regular.ttf", "CascadiaMono.ttf", "consola.ttf"],
            bold: &["IBMPlexMono-SemiBold.ttf"],
            italic: &["georgiai.ttf"],
            mono: &["IBMPlexMono-Regular.ttf", "CascadiaMono.ttf", "consola.ttf"],
            regular_wght: None,
            semibold_wght: None,
            scale: 0.96,
            is_mono_ui: true,
        },
        FontPreset::Modern => FontSpec {
            regular: &["segoeui.ttf"],
            bold: &["seguisb.ttf", "segoeuib.ttf"],
            italic: &["georgiai.ttf", "segoeuii.ttf"],
            mono: &["CascadiaMono.ttf", "consola.ttf"],
            regular_wght: None,
            semibold_wght: None,
            scale: 1.0,
            is_mono_ui: false,
        },
        FontPreset::Humanist => FontSpec {
            regular: &["calibri.ttf", "Candara.ttf", "segoeui.ttf"],
            bold: &["calibrib.ttf", "Candarab.ttf", "seguisb.ttf"],
            italic: &["georgiai.ttf", "calibrii.ttf"],
            mono: &["CascadiaMono.ttf", "consola.ttf"],
            regular_wght: None,
            semibold_wght: None,
            scale: 1.0,
            is_mono_ui: false,
        },
        FontPreset::Editorial => FontSpec {
            regular: &["georgia.ttf", "SitkaVF.ttf", "segoeui.ttf"],
            bold: &["georgiab.ttf", "seguisb.ttf"],
            italic: &["georgiai.ttf", "SitkaVF-Italic.ttf"],
            mono: &["consola.ttf", "CascadiaMono.ttf"],
            regular_wght: None,
            semibold_wght: None,
            scale: 1.0,
            is_mono_ui: false,
        },
    }
}

/// Loads bundled & system fonts according to the chosen `FontPreset`, with graceful fallbacks.
fn fonts(preset: FontPreset) -> FontDefinitions {
    let mut fonts = FontDefinitions::default();
    let prop_defaults = fonts.families.get(&FontFamily::Proportional).cloned().unwrap_or_default();
    let mono_defaults = fonts.families.get(&FontFamily::Monospace).cloned().unwrap_or_default();
    let mut prop_family = prop_defaults.clone();
    let mut semibold_family = prop_defaults.clone();
    let mut serif_family = prop_defaults;
    let mut mono_family = mono_defaults;

    let dirs = font_search_dirs();
    let spec = font_spec(preset);

    let make_data = |bytes: Vec<u8>, wght: Option<f32>, scale: f32| -> Arc<FontData> {
        let mut tweak = FontTweak { scale, ..Default::default() };
        if let Some(w) = wght {
            tweak.coords = VariationCoords::new([(b"wght", w)]);
        }
        Arc::new(FontData::from_owned(bytes).tweak(tweak))
    };

    if let Some(regular_bytes) = load_font_bytes(&dirs, spec.regular) {
        let reg_data = make_data(regular_bytes.clone(), spec.regular_wght, spec.scale);
        fonts.font_data.insert("ui-regular".into(), reg_data);
        prop_family.insert(0, "ui-regular".into());
        semibold_family.insert(0, "ui-regular".into());
        serif_family.insert(0, "ui-regular".into());
        if spec.is_mono_ui {
            mono_family.insert(0, "ui-regular".into());
        }

        if !spec.bold.is_empty()
            && let Some(bold_bytes) = load_font_bytes(&dirs, spec.bold)
        {
            fonts.font_data.insert("ui-semibold".into(), make_data(bold_bytes, None, spec.scale));
            semibold_family.insert(0, "ui-semibold".into());
        } else if let Some(sb_w) = spec.semibold_wght {
            fonts.font_data.insert("ui-semibold".into(), make_data(regular_bytes, Some(sb_w), spec.scale));
            semibold_family.insert(0, "ui-semibold".into());
        }
    }

    if let Some(italic_bytes) = load_font_bytes(&dirs, spec.italic) {
        let it_scale = if spec.scale > 1.05 { spec.scale } else { 1.0 };
        fonts.font_data.insert("ui-italic".into(), make_data(italic_bytes, None, it_scale));
        serif_family.insert(0, "ui-italic".into());
    }

    if !spec.is_mono_ui
        && let Some(mono_bytes) = load_font_bytes(&dirs, spec.mono)
    {
        fonts.font_data.insert("sys-mono".into(), make_data(mono_bytes, Some(400.0), 1.0));
        mono_family.insert(0, "sys-mono".into());
    }

    fonts.families.insert(FontFamily::Proportional, prop_family);
    fonts.families.insert(semibold(), semibold_family);
    fonts.families.insert(serif_italic(), serif_family);
    fonts.families.insert(FontFamily::Monospace, mono_family);
    fonts
}

fn visuals(p: Palette) -> egui::Visuals {
    let mut v = if p.is_light { egui::Visuals::light() } else { egui::Visuals::dark() };
    let radius = CornerRadius::same(9);
    v.override_text_color = None;
    v.weak_text_color = Some(p.ink_muted);
    v.hyperlink_color = p.teal;
    // Near-opaque fill for default popups & ComboBox dropdowns; cards supply `palette.card()`.
    v.window_fill = p.popup_bg;
    v.panel_fill = p.surface;
    v.window_stroke = Stroke::NONE;
    v.window_corner_radius = CornerRadius::same(14);
    v.menu_corner_radius = CornerRadius::same(11);
    let shadow_alpha = if p.is_light { 24 } else { 125 };
    v.window_shadow = Shadow { offset: [0, 12], blur: 30, spread: 0, color: Color32::from_black_alpha(shadow_alpha) };
    v.popup_shadow = Shadow { offset: [0, 8], blur: 20, spread: 0, color: Color32::from_black_alpha(shadow_alpha) };
    v.extreme_bg_color = p.extreme_bg;
    v.faint_bg_color = p.subtle;
    // Translucent text-selection highlight so selected text in search remains crisp and legible.
    v.selection.bg_fill = Color32::from_rgba_unmultiplied(p.teal.r(), p.teal.g(), p.teal.b(), if p.is_light { 72 } else { 88 });
    v.selection.stroke = Stroke::new(1.0, p.teal);
    v.slider_trailing_fill = true;
    v.window_highlight_topmost = false;

    let w = &mut v.widgets;
    w.noninteractive.fg_stroke = Stroke::new(1.0, p.ink);
    w.noninteractive.bg_stroke = Stroke::new(1.0, p.line);
    w.noninteractive.corner_radius = radius;
    for (state, fill, stroke) in [
        (&mut w.inactive, p.extreme_bg, p.line_strong),
        (&mut w.hovered, p.hovered, p.line_strong),
        (&mut w.active, p.active, p.teal),
        (&mut w.open, p.hovered, p.teal),
    ] {
        state.bg_fill = fill;
        state.weak_bg_fill = fill;
        state.bg_stroke = Stroke::new(1.0, stroke);
        state.fg_stroke = Stroke::new(1.0, p.ink);
        state.corner_radius = radius;
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn install_enables_pixel_snapped_text_and_spaced_scrollbars() {
        let ctx = egui::Context::default();
        install(&ctx, ThemePreset::Obsidian, AccentPreset::ThemeDefault, FontPreset::Inter);
        assert!(ctx.options(|o| o.tessellation_options.round_text_to_pixels));
        let scroll = ctx.global_style().spacing.scroll;
        assert!(!scroll.floating);
        assert!(scroll.bar_inner_margin >= 6.0);
    }

    #[test]
    fn all_themes_and_fonts_apply_cleanly() {
        let ctx = egui::Context::default();
        for font in FontPreset::ALL {
            apply_font(&ctx, font);
        }
        for preset in ThemePreset::ALL {
            for accent in AccentPreset::ALL {
                apply_preset(&ctx, preset, accent);
                let p = Palette::resolved(preset, accent);
                assert_eq!(p.is_light, preset.is_light());
            }
        }
    }
}
