//! User preferences, stored as one JSON value in the database's `meta` table.

use anyhow::Result;
use rusqlite::Connection;
use serde::{Deserialize, Serialize};

use crate::database::sqlite;

/// A slightly raised viewpoint shows the structure's depth better than a level one.
pub const DEFAULT_PITCH: f32 = 0.35;
/// Stops short of straight up or down, where turning around the vertical axis degenerates.
pub const MAX_PITCH: f32 = 1.45;
/// Default loopback TCP port for the companion browser extension sync listener.
pub const DEFAULT_SYNC_PORT: u16 = 47832;
const KEY: &str = "settings";

#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// Fraction (`0.001..=1`) of candidate links shown, strongest first.
    pub link_share: f32,
    pub node_scale: f32,
    pub link_brightness: f32,
    pub color_mode: ColorMode,
    /// Multi-stop color palette applied across Spectrum, Topics, Age, Hubs, and Time-of-Day modes.
    #[serde(default)]
    pub color_palette: ColorPalette,
    /// Live-morphable 3D geometric arrangement of the brain structure.
    #[serde(default)]
    pub structure: BrainStructure,
    /// Underlying physics / embedding algorithm used when recomputing base 3D coordinates.
    #[serde(default)]
    pub layout_engine: LayoutEngine,
    pub theme: ThemePreset,
    /// Optional UI accent & heading text color override (`ThemeDefault` uses the theme's own accents).
    #[serde(default)]
    pub accent: AccentPreset,
    /// Most recently chosen dark theme, restored when toggling back from a light theme.
    #[serde(default = "default_dark_theme")]
    pub last_dark_theme: ThemePreset,
    /// Most recently chosen light theme, restored when toggling back from a dark theme.
    #[serde(default = "default_light_theme")]
    pub last_light_theme: ThemePreset,
    /// Interface typography family.
    #[serde(default)]
    pub font: FontPreset,
    /// Date display format across lists, timeline, hover cards, and conversation headers.
    #[serde(default)]
    pub date_format: DateFormat,
    /// Visual shape and shading style of conversation nodes.
    pub node_style: NodeStyle,
    /// Ambient backdrop style behind the 3D structure.
    pub backdrop: BackdropStyle,
    /// Draw conversation titles next to nodes once few enough are on screen.
    pub labels: bool,
    /// Draw floating topic labels over semantic clusters when zoomed out.
    pub cluster_labels: bool,
    /// Render translucent metaball "jelly pools" around semantic clusters of related nodes.
    #[serde(default)]
    pub cluster_jelly: bool,
    /// Controls which pools render (all merged concepts, hovered/selected only, active Map Links, or zoom-in).
    #[serde(default)]
    pub jelly_filter_mode: JellyFilterMode,
    /// Target number of merged concept groups (`1..=max_concepts`); `1` merges everything into one pool.
    #[serde(default = "default_merge_count")]
    pub concept_merge_count: u32,
    /// How merged concept groups are named (Auto blend, Broad umbrella concepts, or TF-IDF keywords).
    #[serde(default)]
    pub merge_label_style: MergeLabelStyle,
    /// Whether the concept merge slider affects Jelly Pools + Topics + badges, or Jelly Pools only.
    #[serde(default)]
    pub merge_scope: MergeScope,
    /// Opacity multiplier (`0.25..=2.0`) for cluster jelly pools.
    #[serde(default = "default_one")]
    pub jelly_opacity: f32,
    /// Show the semi-transparent bottom-right Insights statistics card.
    #[serde(default = "default_true")]
    pub show_stats: bool,
    /// Show the semi-transparent top-right System Monitor (CPU / GPU / RAM / Storage) card.
    #[serde(default = "default_true")]
    pub show_telemetry: bool,
    /// Make conversations created on the current local day glow brighter on the 3D map.
    #[serde(default)]
    pub highlight_today: bool,
    /// Shift the 3D map framing aside when the left panel or conversation card is open.
    #[serde(default)]
    pub shift_for_panels: bool,
    /// Per-metric visibility toggles for the bottom-right Insights widget.
    #[serde(default)]
    pub insights: InsightsConfig,
    /// Delicate traveling sparks along semantic filaments.
    pub pulses: bool,
    /// Animate connection highlights traveling smoothly along edges on hover/unhover.
    #[serde(default = "default_true")]
    pub hover_highlight_anim: bool,
    /// Freeze all background animations and transitions to render a zero-CPU/GPU still frame.
    #[serde(default)]
    pub performance_mode: bool,
    /// Viewing angle of the map in radians, shared by the explorer and the wallpaper:
    /// turn around the vertical axis, and elevation above the horizon.
    pub yaw: f32,
    pub pitch: f32,
    pub display: Display,
    /// Turn the wallpaper slowly.
    pub spin: bool,
    /// Degrees per second.
    pub spin_speed: f32,
    /// Target frame rate for animated wallpaper (`15..=60`).
    pub wallpaper_fps: u32,
    /// Hide the wallpaper window, release its GPU swapchain, and defer background sync while a fullscreen game or app is active.
    pub pause_on_fullscreen: bool,
    /// Pause wallpaper animations while running on battery power.
    pub pause_on_battery: bool,
    /// With desktop icons hidden, the wallpaper itself takes the mouse.
    pub desktop_interaction: bool,
    /// Automatically launch Chat Brain in wallpaper mode when signing in to Windows.
    #[serde(default)]
    pub launch_at_startup: bool,
    /// Listen on `127.0.0.1` for the companion browser extension to sync new chats automatically.
    #[serde(default = "default_true")]
    pub browser_sync_enabled: bool,
    /// Automatically capture new/edited chats from ChatGPT (turn off to sync only via Refresh).
    #[serde(default = "default_true")]
    pub browser_sync_auto_capture: bool,
    /// Loopback TCP port for the browser extension sync server.
    #[serde(default = "default_sync_port")]
    pub browser_sync_port: u16,
    /// Local bearer token shared between Chat Brain and the browser extension.
    #[serde(default)]
    pub browser_sync_token: String,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            link_share: 0.25,
            node_scale: 1.0,
            link_brightness: 1.0,
            color_mode: ColorMode::Spectrum,
            color_palette: ColorPalette::default(),
            structure: BrainStructure::default(),
            layout_engine: LayoutEngine::default(),
            theme: ThemePreset::Obsidian,
            accent: AccentPreset::default(),
            last_dark_theme: ThemePreset::Obsidian,
            last_light_theme: ThemePreset::Paper,
            font: FontPreset::default(),
            date_format: DateFormat::default(),
            node_style: NodeStyle::Starlight,
            backdrop: BackdropStyle::Orbs,
            labels: true,
            cluster_labels: true,
            cluster_jelly: false,
            jelly_filter_mode: JellyFilterMode::default(),
            concept_merge_count: default_merge_count(),
            merge_label_style: MergeLabelStyle::default(),
            merge_scope: MergeScope::default(),
            jelly_opacity: 1.0,
            show_stats: true,
            show_telemetry: true,
            highlight_today: false,
            shift_for_panels: false,
            insights: InsightsConfig::default(),
            pulses: true,
            hover_highlight_anim: true,
            performance_mode: false,
            yaw: 0.0,
            pitch: DEFAULT_PITCH,
            display: Display::Primary,
            spin: false,
            spin_speed: 2.0,
            wallpaper_fps: 30,
            pause_on_fullscreen: true,
            pause_on_battery: true,
            desktop_interaction: true,
            launch_at_startup: false,
            browser_sync_enabled: true,
            browser_sync_auto_capture: true,
            browser_sync_port: DEFAULT_SYNC_PORT,
            browser_sync_token: String::new(),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Debug)]
#[serde(default)]
pub struct InsightsConfig {
    pub avg_chats_per_day: bool,
    pub active_days: bool,
    pub busiest_day: bool,
    pub peak_hour: bool,
    pub peak_weekday: bool,
    pub messages: bool,
    pub first_chat: bool,
    pub longest_streak: bool,
    pub est_words: bool,
    pub longest_chat: bool,
    pub most_connected: bool,
}

impl Default for InsightsConfig {
    fn default() -> Self {
        Self {
            avg_chats_per_day: true,
            active_days: true,
            busiest_day: true,
            peak_hour: true,
            peak_weekday: true,
            messages: true,
            first_chat: true,
            longest_streak: false,
            est_words: false,
            longest_chat: false,
            most_connected: false,
        }
    }
}

impl InsightsConfig {
    pub fn all_enabled() -> Self {
        Self {
            avg_chats_per_day: true,
            active_days: true,
            busiest_day: true,
            peak_hour: true,
            peak_weekday: true,
            messages: true,
            first_chat: true,
            longest_streak: true,
            est_words: true,
            longest_chat: true,
            most_connected: true,
        }
    }

    pub fn is_all_enabled(&self) -> bool {
        *self == Self::all_enabled()
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Debug, Default)]
pub enum DateFormat {
    /// `DD/MM/YYYY` (e.g. `27/11/2026`).
    DmySlash,
    /// `YYYY-MM-DD` ISO-8601 (e.g. `2026-11-27`).
    #[default]
    Iso,
    /// `MM/DD/YYYY` (e.g. `11/27/2026`).
    MdySlash,
    /// `DD.MM.YYYY` (e.g. `27.11.2026`).
    DmyDot,
    /// `27 Nov 2026`.
    ShortMonth,
}

impl DateFormat {
    pub const ALL: [Self; 5] = [Self::DmySlash, Self::Iso, Self::MdySlash, Self::DmyDot, Self::ShortMonth];

    pub fn label(self) -> &'static str {
        match self {
            Self::DmySlash => "DD/MM/YYYY",
            Self::Iso => "YYYY-MM-DD",
            Self::MdySlash => "MM/DD/YYYY",
            Self::DmyDot => "DD.MM.YYYY",
            Self::ShortMonth => "DD MMM YYYY",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Debug)]
pub enum NodeStyle {
    /// Incandescent star-points with crisp optical diffraction flares on hubs & focus.
    Starlight,
    /// Sharp faceted crystalline diamonds with beveled edges.
    Diamond,
    /// Precision hollow glass aperture rings with pinpoint inner spark.
    Rings,
    /// Luminous 3D-shaded glass orbs with specular glint and soft rim.
    Orb,
    /// Crisp 6-sided faceted hexagonal crystals.
    Hexagon,
    /// Sharp 4-pointed astroid pulsar stars with radiant heart.
    Pulsar,
    /// Architectural rounded superellipse tiles with crisp bevel.
    Squircle,
    /// Solid jewel core surrounded by a crisp floating orbit ring.
    Halo,
}

impl NodeStyle {
    pub const ALL: [Self; 8] = [
        Self::Starlight,
        Self::Diamond,
        Self::Rings,
        Self::Orb,
        Self::Hexagon,
        Self::Pulsar,
        Self::Squircle,
        Self::Halo,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Starlight => "Starlight",
            Self::Diamond => "Crystals",
            Self::Rings => "Aperture Rings",
            Self::Orb => "Glass Orbs",
            Self::Hexagon => "Hexagons",
            Self::Pulsar => "Pulsar Stars",
            Self::Squircle => "Squircles",
            Self::Halo => "Orbital Halos",
        }
    }

    pub fn shader_id(self) -> f32 {
        match self {
            Self::Starlight => 0.0,
            Self::Diamond => 1.0,
            Self::Rings => 2.0,
            Self::Orb => 3.0,
            Self::Hexagon => 4.0,
            Self::Pulsar => 5.0,
            Self::Squircle => 6.0,
            Self::Halo => 7.0,
        }
    }

    pub fn next(self) -> Self {
        let idx = Self::ALL.iter().position(|&s| s == self).unwrap_or(0);
        Self::ALL[(idx + 1) % Self::ALL.len()]
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Debug)]
pub enum BackdropStyle {
    /// Stationary two-layer twinkling pinpoint starfield with subtle camera-orbit parallax.
    Orbs,
    /// Subtle analytical harmonic ribbons.
    Ribbons,
    /// Both the stationary starfield and faint harmonic ribbons.
    Both,
    /// Pure quiet studio gradient with dithering.
    Minimal,
}

impl BackdropStyle {
    pub const ALL: [Self; 4] = [Self::Orbs, Self::Ribbons, Self::Both, Self::Minimal];

    pub fn label(self) -> &'static str {
        match self {
            Self::Orbs => "Starfield",
            Self::Ribbons => "Harmonic Lines",
            Self::Both => "Stars & Lines",
            Self::Minimal => "Minimal",
        }
    }

    pub fn shader_id(self) -> f32 {
        match self {
            Self::Minimal => 0.0,
            Self::Orbs => 1.0,
            Self::Ribbons => 2.0,
            Self::Both => 3.0,
        }
    }

    pub fn animates(self) -> bool {
        !matches!(self, Self::Minimal)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Debug, Default)]
pub enum ColorMode {
    /// True 3D angular + radial multi-stop spectrum across the brain manifold.
    #[default]
    #[serde(alias = "Region")]
    Spectrum,
    /// Distinct perceptual colors per detected semantic topic cluster.
    Cluster,
    /// Multi-stop chronological gradient from earliest to newest conversations.
    Age,
    /// Connectivity heat map highlighting dense knowledge hubs vs. quiet outer explorations.
    HubHeat,
    /// Cyclic 24-hour local-time gradient (midnight → dawn → midday → evening).
    TimeOfDay,
}

impl ColorMode {
    pub const ALL: [Self; 5] = [Self::Spectrum, Self::Cluster, Self::Age, Self::HubHeat, Self::TimeOfDay];

    pub fn label(self) -> &'static str {
        match self {
            Self::Spectrum => "3D Spectrum",
            Self::Cluster => "Semantic Topics",
            Self::Age => "Conversation Age",
            Self::HubHeat => "Activity & Hubs",
            Self::TimeOfDay => "Time of Day",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Debug, Default)]
pub enum ColorPalette {
    /// 5 bespoke accents tailored to the active dark or light UI theme.
    #[default]
    ThemeMulti,
    /// Full luminous jewel spectrum (teal → cerulean → violet → magenta → coral → gold).
    Prismatic,
    /// Polar northern-lights ramp (emerald → cyan → indigo → orchid → rose).
    Aurora,
    /// Cosmic heat ramp (deep indigo → plum → crimson → tangerine → warm gold).
    Nebula,
    /// Natural mineral & botanical ramp (moss → jade → turquoise → ochre → terracotta).
    Botanical,
    /// High-energy iridescent ramp (electric cyan → cobalt → ultraviolet → hot pink → amber).
    Cyber,
    /// Classic minimalist 2-tone accent gradient from the active theme.
    ThemeDual,
}

impl ColorPalette {
    pub const ALL: [Self; 7] = [
        Self::ThemeMulti,
        Self::Prismatic,
        Self::Aurora,
        Self::Nebula,
        Self::Botanical,
        Self::Cyber,
        Self::ThemeDual,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::ThemeMulti => "Theme Multi",
            Self::Prismatic => "Prismatic",
            Self::Aurora => "Aurora",
            Self::Nebula => "Ember Nebula",
            Self::Botanical => "Botanical",
            Self::Cyber => "Iridescent",
            Self::ThemeDual => "Theme Dual",
        }
    }

    pub fn next(self) -> Self {
        let idx = Self::ALL.iter().position(|&p| p == self).unwrap_or(0);
        Self::ALL[(idx + 1) % Self::ALL.len()]
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Debug, Default)]
pub enum BrainStructure {
    /// Organic 3D semantic cloud from the active base layout engine.
    #[default]
    Nebula,
    /// Sculpted dual-hemisphere cerebral cortex with lobes, fissure, and gyri folds.
    Cortex,
    /// Hollow 3D semantic sphere with cross-topic bridges arcing through the interior.
    Globe,
    /// Rotating spiral galaxy with topic clusters forming luminous spiral arms.
    Galaxy,
    /// Chronological 3D spiral unwinding conversations from oldest to newest.
    TimeHelix,
    /// Floating 3D topic islands separated with clean negative space and bridge filaments.
    Archipelago,
    /// Continuous 3D neural torus wrapping clusters around a sculpted ring.
    Torus,
}

impl BrainStructure {
    pub const ALL: [Self; 7] = [
        Self::Nebula,
        Self::Cortex,
        Self::Globe,
        Self::Galaxy,
        Self::TimeHelix,
        Self::Archipelago,
        Self::Torus,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Nebula => "Nebula (Force Cloud)",
            Self::Cortex => "Anatomical Cortex",
            Self::Globe => "Semantic Globe",
            Self::Galaxy => "Spiral Galaxy",
            Self::TimeHelix => "Time Helix",
            Self::Archipelago => "Topic Islands",
            Self::Torus => "Neural Torus",
        }
    }

    pub fn next(self) -> Self {
        let idx = Self::ALL.iter().position(|&s| s == self).unwrap_or(0);
        Self::ALL[(idx + 1) % Self::ALL.len()]
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Debug, Default)]
pub enum LayoutEngine {
    /// Balanced 3D ForceAtlas2 spring-repulsion cloud.
    #[default]
    ForceAtlas2,
    /// High-tension LinLog force layout pulling clusters into dense knots with long axonal filaments.
    LinLogWeb,
    /// Direct 3D Principal Component projection of the 384-dim conversation embeddings.
    EmbeddingPca,
}

impl LayoutEngine {
    pub const ALL: [Self; 3] = [Self::ForceAtlas2, Self::LinLogWeb, Self::EmbeddingPca];

    pub fn label(self) -> &'static str {
        match self {
            Self::ForceAtlas2 => "ForceAtlas2 (Balanced)",
            Self::LinLogWeb => "Neural Web (High-Tension)",
            Self::EmbeddingPca => "Embedding PCA (3D)",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Debug, Default)]
pub enum FontPreset {
    /// Inter — crisp, neutral geometric UI sans.
    #[default]
    Inter,
    /// Geist — Vercel's precision modern sans-serif.
    Geist,
    /// Manrope — refined semi-geometric sans.
    Manrope,
    /// Nunito — soft, friendly rounded sans.
    Nunito,
    /// DM Sans — clean low-contrast geometric sans.
    DmSans,
    /// Satoshi — contemporary modernist grotesque.
    Satoshi,
    /// Fraunces — expressive soft-serif editorial face.
    Fraunces,
    /// Lora — contemporary calligraphic reading serif.
    Lora,
    /// Cormorant Garamond — classic high-contrast editorial serif.
    CormorantGaramond,
    /// JetBrains Mono — crisp developer monospace across the whole UI.
    JetBrainsMono,
    /// Maple Mono — rounded humanist coding monospace across the whole UI.
    MapleMono,
    /// IBM Plex Mono — crisp Swiss technical monospace across the whole UI.
    IbmPlexMono,
    /// Segoe UI — Windows native modern sans.
    Modern,
    /// Calibri — Windows soft humanist sans.
    Humanist,
    /// Georgia — Windows classic reading serif.
    Editorial,
}

impl FontPreset {
    pub const ALL: [Self; 15] = [
        Self::Inter,
        Self::Geist,
        Self::Manrope,
        Self::Nunito,
        Self::DmSans,
        Self::Satoshi,
        Self::Fraunces,
        Self::Lora,
        Self::CormorantGaramond,
        Self::JetBrainsMono,
        Self::MapleMono,
        Self::IbmPlexMono,
        Self::Modern,
        Self::Humanist,
        Self::Editorial,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Inter => "Inter",
            Self::Geist => "Geist",
            Self::Manrope => "Manrope",
            Self::Nunito => "Nunito",
            Self::DmSans => "DM Sans",
            Self::Satoshi => "Satoshi",
            Self::Fraunces => "Fraunces",
            Self::Lora => "Lora",
            Self::CormorantGaramond => "Cormorant Garamond",
            Self::JetBrainsMono => "JetBrains Mono",
            Self::MapleMono => "Maple Mono",
            Self::IbmPlexMono => "IBM Plex Mono",
            Self::Modern => "Segoe UI (System)",
            Self::Humanist => "Calibri (System)",
            Self::Editorial => "Georgia (System)",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Debug, Default)]
pub enum AccentPreset {
    /// Use the active theme's own signature accent & heading colors.
    #[default]
    ThemeDefault,
    /// Cool ice-blue interactive accent + crisp periwinkle headings.
    IceBlue,
    /// Electric cyan interactive accent + sky-blue headings.
    Cyan,
    /// Luminous violet interactive accent + orchid headings.
    Violet,
    /// Rose-pink interactive accent + vivid rose headings.
    Rose,
    /// Vivid coral interactive accent + warm blush headings.
    Coral,
    /// Fresh emerald interactive accent + mint-teal headings.
    Emerald,
    /// Classic studio teal interactive accent + warm gold headings.
    Amber,
    /// Minimalist neutral ink & silver monochrome headings.
    Monochrome,
}

impl AccentPreset {
    pub const ALL: [Self; 9] = [
        Self::ThemeDefault,
        Self::IceBlue,
        Self::Cyan,
        Self::Violet,
        Self::Rose,
        Self::Coral,
        Self::Emerald,
        Self::Amber,
        Self::Monochrome,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::ThemeDefault => "Theme default",
            Self::IceBlue => "Ice Blue",
            Self::Cyan => "Electric Cyan",
            Self::Violet => "Violet",
            Self::Rose => "Rose",
            Self::Coral => "Coral",
            Self::Emerald => "Emerald",
            Self::Amber => "Warm Gold",
            Self::Monochrome => "Monochrome",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Debug)]
pub enum ThemePreset {
    // --- Dark themes ---
    #[serde(alias = "Nebula")]
    Obsidian,
    CatppuccinMocha,
    TokyoNight,
    RosePine,
    Nord,
    GruvboxDark,
    EverforestDark,
    Kanagawa,
    Dracula,
    OneDarkPro,
    MidnightBlue,
    Abyss,
    Bioluminescent,
    Forest,
    Crimson,
    // --- Light themes ---
    Paper,
    CatppuccinLatte,
    RosePineDawn,
    EverforestLight,
    SolarizedLight,
    GruvboxLight,
    SageGreen,
    WarmMinimalism,
    LavenderMist,
    MutedTerracotta,
    DustyPastels,
    Mist,
}

impl ThemePreset {
    pub const ALL: [Self; 27] = [
        // Dark
        Self::Obsidian,
        Self::CatppuccinMocha,
        Self::TokyoNight,
        Self::RosePine,
        Self::Nord,
        Self::GruvboxDark,
        Self::EverforestDark,
        Self::Kanagawa,
        Self::Dracula,
        Self::OneDarkPro,
        Self::MidnightBlue,
        Self::Abyss,
        Self::Bioluminescent,
        Self::Forest,
        Self::Crimson,
        // Light
        Self::Paper,
        Self::CatppuccinLatte,
        Self::RosePineDawn,
        Self::EverforestLight,
        Self::SolarizedLight,
        Self::GruvboxLight,
        Self::SageGreen,
        Self::WarmMinimalism,
        Self::LavenderMist,
        Self::MutedTerracotta,
        Self::DustyPastels,
        Self::Mist,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::Obsidian => "Obsidian",
            Self::CatppuccinMocha => "Catppuccin Mocha",
            Self::TokyoNight => "Tokyo Night",
            Self::RosePine => "Rosé Pine",
            Self::Nord => "Nord",
            Self::GruvboxDark => "Gruvbox Dark",
            Self::EverforestDark => "Everforest Dark",
            Self::Kanagawa => "Kanagawa",
            Self::Dracula => "Dracula",
            Self::OneDarkPro => "One Dark Pro",
            Self::MidnightBlue => "Midnight Blue",
            Self::Abyss => "Abyss",
            Self::Bioluminescent => "Bioluminescent",
            Self::Forest => "Emerald Moss",
            Self::Crimson => "Velvet Crimson",
            Self::Paper => "Paper",
            Self::CatppuccinLatte => "Catppuccin Latte",
            Self::RosePineDawn => "Rosé Pine Dawn",
            Self::EverforestLight => "Everforest Light",
            Self::SolarizedLight => "Solarized Light",
            Self::GruvboxLight => "Gruvbox Light",
            Self::SageGreen => "Sage Green",
            Self::WarmMinimalism => "Warm Minimalism",
            Self::LavenderMist => "Lavender Mist",
            Self::MutedTerracotta => "Muted Terracotta",
            Self::DustyPastels => "Dusty Pastels",
            Self::Mist => "Mist",
        }
    }

    pub fn is_light(self) -> bool {
        matches!(
            self,
            Self::Paper
                | Self::CatppuccinLatte
                | Self::RosePineDawn
                | Self::EverforestLight
                | Self::SolarizedLight
                | Self::GruvboxLight
                | Self::SageGreen
                | Self::WarmMinimalism
                | Self::LavenderMist
                | Self::MutedTerracotta
                | Self::DustyPastels
                | Self::Mist
        )
    }
}

/// Which monitors show the wallpaper.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Display {
    Primary,
    /// A full copy of the map on every monitor.
    Each,
    /// One map stretched across the bounding box of all monitors.
    Span,
    /// One monitor, by its system name; falls back to the primary when it is unplugged.
    Monitor(String),
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Debug, Default)]
pub enum JellyFilterMode {
    /// Show all `concept_merge_count` merged concept pools across the map.
    #[default]
    AllMerged,
    /// Keep the full map clean and bloom a jelly pool only for the hovered, selected, or filtered group.
    FocusOnly,
    /// Wrap communities connected strictly by the Map tab's current Links slider.
    ActiveLinks,
    /// Stay subtle/hidden when zoomed out and smoothly bloom pools as you zoom into a neighborhood.
    ZoomAdaptive,
}

impl JellyFilterMode {
    pub const ALL: [Self; 4] = [Self::AllMerged, Self::FocusOnly, Self::ActiveLinks, Self::ZoomAdaptive];

    pub fn label(self) -> &'static str {
        match self {
            Self::AllMerged => "All merged pools",
            Self::FocusOnly => "Hovered / Selected only",
            Self::ActiveLinks => "Current Map Links",
            Self::ZoomAdaptive => "Zoom-in reveal",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Debug, Default)]
pub enum MergeLabelStyle {
    /// Broad umbrella concept names when heavily merged (`<= 8`), sharpening into TF-IDF keywords as you split finer.
    #[default]
    Blend,
    /// Broad semantic umbrella category names matched via local multilingual embeddings.
    Umbrella,
    /// Specific keywords synthesized directly from conversation titles via TF-IDF.
    TfIdf,
}

impl MergeLabelStyle {
    pub const ALL: [Self; 3] = [Self::Blend, Self::Umbrella, Self::TfIdf];

    pub fn label(self) -> &'static str {
        match self {
            Self::Blend => "Auto (Umbrella + Keywords)",
            Self::Umbrella => "Broad Concepts",
            Self::TfIdf => "Keywords (TF-IDF)",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Debug, Default)]
pub enum MergeScope {
    /// Concept merge slider updates Jelly Pools, Topics tab, floating topic badges, and Topic coloring together.
    #[default]
    PoolsAndTopics,
    /// Concept merge slider controls only the Jelly Pools, leaving Topics tab and badges on base topics.
    PoolsOnly,
}

impl MergeScope {
    pub const ALL: [Self; 2] = [Self::PoolsAndTopics, Self::PoolsOnly];

    pub fn label(self) -> &'static str {
        match self {
            Self::PoolsAndTopics => "Pools, Topics & Badges",
            Self::PoolsOnly => "Jelly Pools only",
        }
    }
}

fn default_true() -> bool {
    true
}

fn default_one() -> f32 {
    1.0
}

fn default_merge_count() -> u32 {
    8
}

fn default_sync_port() -> u16 {
    DEFAULT_SYNC_PORT
}

/// Generates a 32-character lowercase hex bearer token (128 bits of entropy) using OS-seeded
/// `RandomState` instances mixed through `blake3`.
pub fn generate_sync_token() -> String {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    use std::time::{SystemTime, UNIX_EPOCH};

    let mut hasher = blake3::Hasher::new();
    let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos();
    hasher.update(&nanos.to_le_bytes());
    hasher.update(&std::process::id().to_le_bytes());
    for i in 0u64..8 {
        let mut s = RandomState::new().build_hasher();
        s.write_u64(i);
        hasher.update(&s.finish().to_le_bytes());
    }
    let digest = hasher.finalize();
    let hex = digest.to_hex();
    hex[..32].to_owned()
}

fn default_dark_theme() -> ThemePreset {
    ThemePreset::Obsidian
}

fn default_light_theme() -> ThemePreset {
    ThemePreset::Paper
}

impl Settings {
    pub fn toggle_light_dark(&mut self) {
        if self.theme.is_light() {
            self.last_light_theme = self.theme;
            self.theme = if self.last_dark_theme.is_light() { ThemePreset::Obsidian } else { self.last_dark_theme };
        } else {
            self.last_dark_theme = self.theme;
            self.theme = if self.last_light_theme.is_light() { self.last_light_theme } else { ThemePreset::Paper };
        }
    }

    /// Smart default `link_share` so huge exports (100k+ candidate edges) open crisp and responsive.
    pub fn default_link_share_for(edge_count: usize) -> f32 {
        if edge_count > 24_000 {
            (6_000.0 / edge_count as f32).clamp(0.005, 0.25)
        } else {
            0.25
        }
    }

    pub fn default_for_edges(edge_count: usize) -> Self {
        Self { link_share: Self::default_link_share_for(edge_count), ..Self::default() }
    }

    /// Saved settings, or smart defaults for a graph with `edge_count` candidate edges.
    /// Ensures a persistent random `browser_sync_token` exists and is saved on first run.
    pub fn load(conn: &Connection, edge_count: usize) -> Result<Self> {
        let mut settings = match sqlite::ui_setting(conn, KEY)? {
            Some(json) => serde_json::from_str::<Self>(&json).unwrap_or_else(|error| {
                eprintln!("ignoring unreadable saved settings: {error}");
                Self::default_for_edges(edge_count)
            }),
            None => Self::default_for_edges(edge_count),
        };
        let needs_token = settings.browser_sync_token.trim().len() < 16;
        if needs_token {
            settings.browser_sync_token = generate_sync_token();
        }
        settings = settings.sanitized();
        settings.launch_at_startup = crate::wallpaper::startup::is_enabled();
        if needs_token {
            settings.save(conn)?;
        }
        Ok(settings)
    }

    pub fn save(&self, conn: &Connection) -> Result<()> {
        sqlite::set_ui_setting(conn, KEY, &serde_json::to_string(self)?)
    }

    fn sanitized(mut self) -> Self {
        let finite_or = |v: f32, default: f32| if v.is_finite() { v } else { default };
        self.link_share = finite_or(self.link_share, 0.25).clamp(0.001, 1.0);
        self.node_scale = finite_or(self.node_scale, 1.0).clamp(0.5, 2.5);
        self.link_brightness = finite_or(self.link_brightness, 1.0).clamp(0.2, 2.5);
        self.yaw = finite_or(self.yaw, 0.0);
        self.pitch = finite_or(self.pitch, DEFAULT_PITCH).clamp(-MAX_PITCH, MAX_PITCH);
        self.spin_speed = finite_or(self.spin_speed, 2.0).clamp(0.2, 20.0);
        self.wallpaper_fps = self.wallpaper_fps.clamp(15, 60);
        if self.browser_sync_port < 1024 {
            self.browser_sync_port = DEFAULT_SYNC_PORT;
        }
        if self.browser_sync_token.trim().len() < 16 {
            self.browser_sync_token = generate_sync_token();
        }
        if !self.theme.is_light() {
            self.last_dark_theme = self.theme;
        } else {
            self.last_light_theme = self.theme;
            if self.last_dark_theme.is_light() {
                self.last_dark_theme = ThemePreset::Obsidian;
            }
        }
        if !self.last_light_theme.is_light() {
            self.last_light_theme = ThemePreset::Paper;
        }
        self
    }
}
