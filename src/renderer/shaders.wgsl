// Creative-computing visual renderer:
// - Backdrop: stationary two-layer twinkling pinpoint starfield (3x3 artifact-free parallax),
//   optional exact analytical harmonic ribbons, dual Teal/Amber studio wash, and 1-LSB dithering.
// - Nodes: 3 switchable sculptural styles — Starlight (incandescent star-points with optical
//   diffraction flares), Crystals (faceted diamonds), and Aperture Rings (hollow optical lenses).
// - Edges: filigree per-endpoint blended links with directional comet sparks.

struct Globals {
    view_proj: mat4x4<f32>,
    // [viewport.x, viewport.y, pixel_ratio, focal_px]
    screen: vec4<f32>,
    // [min_node_px, max_node_px, fog_start, fog_end]
    params: vec4<f32>,
    // [bg.r, bg.g, bg.b, time_secs]
    bg_time: vec4<f32>,
    // [teal.r, teal.g, teal.b, pulse_strength]
    teal_pulse: vec4<f32>,
    // [amber.r, amber.g, amber.b, is_light (0.0 or 1.0)]
    amber_light: vec4<f32>,
    // [yaw, pitch, backdrop_mode (0=Min,1=Orbs,2=Ribbons,3=Both), node_style (0..7)]
    atmosphere: vec4<f32>,
    // [wave_front (0..1), wave_dir (-1/0/+1), dim_blend (0..1), perf_mode (0/1)]
    focus_anim: vec4<f32>,
};

@group(0) @binding(0) var<uniform> globals: Globals;
@group(1) @binding(0) var<storage, read> jelly_lobes: array<vec4<f32>>;

const HALO: f32 = 3.2;
const CULLED: vec4<f32> = vec4<f32>(0.0, 0.0, 2.0, 1.0);

fn quad_corner(index: u32) -> vec2<f32> {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0),
    );
    return corners[index];
}

fn nudge(clip: vec4<f32>, pixels: vec2<f32>) -> vec4<f32> {
    let ndc = pixels * 2.0 / globals.screen.xy * vec2<f32>(1.0, -1.0);
    return vec4<f32>(clip.xy + ndc * clip.w, clip.z, clip.w);
}

fn fog_factor(depth: f32) -> f32 {
    return clamp((depth - globals.params.z) / max(globals.params.w - globals.params.z, 1e-3), 0.0, 1.0);
}

fn fogged(color: vec3<f32>, depth: f32) -> vec3<f32> {
    let strength = select(0.72, 0.60, globals.amber_light.w > 0.5);
    return mix(color, globals.bg_time.rgb, strength * fog_factor(depth));
}

fn hash21(p: vec2<f32>) -> f32 {
    let q = fract(p * vec2<f32>(123.34, 456.21));
    let r = q + dot(q, q + 45.32);
    return fract(r.x * r.y);
}

// ---------- Backdrop: Dual Studio Wash + Stationary Starfield + Optional Harmonic Ribbons ----------

fn star_layer(
    p: vec2<f32>,
    scale: f32,
    wrap_x: f32,
    seed_offset: f32,
    sparsity: f32,
    time: f32,
    px_size: f32,
    teal: vec3<f32>,
    amber: vec3<f32>,
    is_light: bool,
) -> vec4<f32> {
    let g = p * scale;
    let id = floor(g);
    let f = fract(g);
    let sapphire = select(vec3<f32>(0.52, 0.80, 1.0), vec3<f32>(0.24, 0.44, 0.66), is_light);

    var acc_rgb = vec3<f32>(0.0);
    var acc_a = 0.0;

    for (var oy = -1; oy <= 1; oy = oy + 1) {
        for (var ox = -1; ox <= 1; ox = ox + 1) {
            let raw_cell = id + vec2<f32>(f32(ox), f32(oy));
            // Wrap horizontal cell index on an integer period so 360-degree yaw orbits are seamless.
            let wrapped_x = raw_cell.x - wrap_x * floor(raw_cell.x / wrap_x);
            let cell = vec2<f32>(wrapped_x, raw_cell.y);
            let h1 = hash21(cell + vec2<f32>(seed_offset, seed_offset * 1.37));
            if h1 < sparsity {
                continue;
            }
            let h2 = hash21(cell + vec2<f32>(seed_offset * 2.13 + 17.1, 31.7));
            let h3 = hash21(cell + vec2<f32>(53.9, seed_offset * 0.79 + 11.3));
            let h4 = hash21(cell + vec2<f32>(91.3, 47.2 + seed_offset));

            let pos = vec2<f32>(f32(ox), f32(oy)) + vec2<f32>(0.15 + 0.70 * h2, 0.15 + 0.70 * h3);
            let d = length(f - pos);

            let mag = pow(h4, 2.2);
            let sz = max(mix(0.0028, 0.0076, mag), 2.2 * px_size) * scale;
            let u = d / sz;
            if u > 2.6 {
                continue;
            }
            let u2 = u * u;
            let core = exp(-u2 * 24.0);
            let rim = exp(-u2 * 4.4) * 0.36;

            // Slow, calm brightness twinkle while keeping every star completely stationary.
            let twinkle = 0.68 + 0.32 * sin(time * (0.45 + h3 * 0.80) + h2 * 6.2831853);
            let intensity = (core + rim) * mix(0.32, 1.0, mag) * twinkle;

            let hue_t = (h1 - sparsity) / max(1.0 - sparsity, 1e-4);
            var tint = sapphire;
            if hue_t > 0.64 {
                tint = teal;
            } else if hue_t < 0.28 {
                tint = amber;
            }

            if is_light {
                acc_rgb = acc_rgb + tint * intensity;
                acc_a = acc_a + intensity;
            } else {
                let star_col = mix(tint, vec3<f32>(0.99, 0.99, 1.0), clamp(core * 0.88, 0.0, 0.90));
                acc_rgb = acc_rgb + star_col * intensity;
                acc_a = acc_a + intensity;
            }
        }
    }
    return vec4<f32>(acc_rgb, acc_a);
}

struct BgOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_bg(@builtin(vertex_index) vertex: u32) -> BgOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var out: BgOut;
    let p = pos[vertex];
    out.clip = vec4<f32>(p, 1.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

@fragment
fn fs_bg(in: BgOut) -> @location(0) vec4<f32> {
    let is_light = globals.amber_light.w > 0.5;
    let aspect = globals.screen.x / max(globals.screen.y, 1.0);
    let p = vec2<f32>((in.uv.x - 0.5) * aspect, in.uv.y - 0.5);

    let d_teal = length(p - vec2<f32>(0.20 * aspect, -0.22));
    let d_amber = length(p - vec2<f32>(-0.22 * aspect, 0.24));
    let wash_teal = exp(-d_teal * d_teal * 2.2);
    let wash_amber = exp(-d_amber * d_amber * 2.5);

    let base = globals.bg_time.rgb;
    let teal = globals.teal_pulse.rgb;
    let amber = globals.amber_light.rgb;

    var col = base;
    if is_light {
        col = mix(col, teal, wash_teal * 0.036);
        col = mix(col, amber, wash_amber * 0.030);
    } else {
        let vig = clamp(1.0 - length(p) * 0.20, 0.80, 1.0);
        col = base * vig + teal * (wash_teal * 0.045) + amber * (wash_amber * 0.026);
    }

    let mode = globals.atmosphere.z;
    let show_stars = (mode > 0.5 && mode < 1.5) || mode > 2.5;
    let show_ribbons = mode > 1.5;
    let px_size = 1.0 / max(globals.screen.y, 1.0);

    // Stationary two-layer twinkling pinpoint starfield with seamless 360-degree orbit parallax.
    if show_stars {
        let yaw_turns = globals.atmosphere.x / 6.2831853;
        let par_y = globals.atmosphere.y * 0.06;
        let far_stars = star_layer(
            p + vec2<f32>(yaw_turns * (24.0 / 11.0), par_y * 0.45),
            11.0,
            24.0,
            13.7,
            0.36,
            globals.bg_time.w,
            px_size,
            teal,
            amber,
            is_light,
        );
        let near_stars = star_layer(
            p + vec2<f32>(yaw_turns * (18.0 / 6.5), par_y),
            6.5,
            18.0,
            41.3,
            0.52,
            globals.bg_time.w,
            px_size,
            teal,
            amber,
            is_light,
        );
        let star_rgb = far_stars.rgb * 0.62 + near_stars.rgb * 0.95;
        let star_a = far_stars.a * 0.62 + near_stars.a * 0.95;
        if is_light {
            let tint = star_rgb / max(star_a, 1e-4);
            col = mix(col, tint, clamp(star_a * 0.28, 0.0, 0.42));
        } else {
            col = col + star_rgb * 0.85;
        }
    }

    // Optional exact analytical harmonic ribbons (integer yaw harmonics wrap seamlessly at +-pi).
    if show_ribbons {
        let t = globals.bg_time.w * 0.14;
        let yaw = globals.atmosphere.x;
        let drift_y = globals.atmosphere.y * 0.16;
        let edge_fade = exp(-dot(p * vec2<f32>(0.68, 1.0), p * vec2<f32>(0.68, 1.0)) * 1.4);

        var ribbon = 0.0;
        var tint_acc = 0.5;
        for (var i = 0; i < 5; i = i + 1) {
            let fi = f32(i);
            let f1 = 1.45 + fi * 0.28;
            let f2 = 0.85 + fi * 0.19;
            let base_ph = fi * 1.38 + t * (0.40 + fi * 0.07);
            let yaw_ph = yaw * (1.0 + fi);
            let ph1 = base_ph + yaw_ph;
            let ph2 = base_ph * 0.65 + yaw_ph;
            let y0 = (fi - 2.0) * 0.125 + drift_y * (0.28 + fi * 0.07);
            let y_curve = y0 + 0.095 * sin(p.x * f1 + ph1) + 0.045 * cos(p.x * f2 * 1.85 - ph2 + fi);
            let dydx = 0.095 * f1 * cos(p.x * f1 + ph1) - 0.045 * (f2 * 1.85) * sin(p.x * f2 * 1.85 - ph2 + fi);
            let perp_px = abs(p.y - y_curve) / (sqrt(1.0 + dydx * dydx) * px_size);
            let line = (1.0 - smoothstep(0.35, 1.35, perp_px)) * edge_fade;
            if line > ribbon {
                ribbon = line;
                tint_acc = fi / 4.0;
            }
        }
        let curve_col = mix(teal, amber, clamp(0.5 + p.x * 0.55 + (tint_acc - 0.5) * 0.30, 0.0, 1.0));
        let line_strength = select(0.082, 0.075, is_light);
        col = mix(col, curve_col, ribbon * line_strength);
    }

    // 1-LSB triangular dithering eliminates banding.
    let n1 = hash21(in.clip.xy);
    let n2 = hash21(in.clip.xy + 19.7);
    let dither = (n1 + n2 - 1.0) / 255.0;
    return vec4<f32>(clamp(col + dither, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}

// ---------- Organic Translucent Cluster "Jelly Pools" (Screen-Space Metaballs) ----------

struct JellyOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) pixel_pos: vec2<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) color: vec4<f32>,
    @location(3) pool_info: vec4<f32>,
    @location(4) style: vec4<f32>,
};

@vertex
fn vs_jelly(
    @builtin(vertex_index) vertex: u32,
    @location(0) bounds_px: vec4<f32>,
    @location(1) color: vec4<f32>,
    @location(2) pool_info: vec4<f32>,
    @location(3) style: vec4<f32>,
) -> JellyOut {
    var out: JellyOut;
    let u = quad_corner(vertex) * 0.5 + vec2<f32>(0.5, 0.5);
    let pixel_pos = mix(bounds_px.xy, bounds_px.zw, u);
    let ndc = vec2<f32>(
        (pixel_pos.x / max(globals.screen.x, 1.0)) * 2.0 - 1.0,
        1.0 - (pixel_pos.y / max(globals.screen.y, 1.0)) * 2.0,
    );
    out.clip = vec4<f32>(ndc, 0.999, 1.0);
    out.pixel_pos = pixel_pos;
    out.uv = u;
    out.color = color;
    out.pool_info = pool_info;
    out.style = style;
    return out;
}

@fragment
fn fs_jelly(in: JellyOut) -> @location(0) vec4<f32> {
    let start = u32(in.pool_info.x);
    let count = u32(in.pool_info.y);
    var field = 0.0;
    var grad = vec2<f32>(0.0);

    for (var i = 0u; i < count; i = i + 1u) {
        let lobe = jelly_lobes[start + i];
        let diff = (in.pixel_pos - lobe.xy) * lobe.z;
        let u2 = dot(diff, diff);
        if u2 < 1.0 {
            let k = 1.0 - u2;
            let k2 = k * k;
            let w = lobe.w;
            field = field + k2 * k * w;
            grad = grad + diff * (-6.0 * k2 * w * lobe.z);
        }
    }

    if field <= 0.0005 {
        discard;
    }

    let perf_mode = globals.focus_anim.w > 0.5;
    let t = globals.bg_time.w;
    let phase = in.style.x;
    let wobble = select(
        (sin(in.uv.x * 5.4 + t * 0.85 + phase) * cos(in.uv.y * 4.8 - t * 0.65 + phase * 1.63)
            + 0.42 * sin((in.uv.x - in.uv.y) * 7.1 - t * 0.50 + phase * 2.31))
            * 0.015,
        0.0,
        perf_mode,
    );
    let thresh = 0.28 + wobble;

    let avg_r_px = max(in.pool_info.w, 12.0);
    let grad_len = length(grad);
    let safe_grad = max(grad_len, 0.14 / avg_r_px);
    let sdf_px = (thresh - field) / safe_grad;
    let px_scale = max(globals.screen.z, 1.0);
    let sdf_pt = sdf_px / px_scale;
    if sdf_pt > 16.0 {
        discard;
    }

    // Smoothly dim unrelated jelly pools & lift the focused node's pool in lockstep with FocusAnim.
    let dim_blend = globals.focus_anim.z;
    let focus_mode = in.style.y;
    var focus_mul = 1.0;
    if focus_mode < -0.5 {
        focus_mul = mix(1.0, 0.04, dim_blend);
    } else if focus_mode > 0.5 {
        focus_mul = mix(1.0, 1.35, dim_blend);
    }

    let is_light = globals.amber_light.w > 0.5;
    let avg_depth = in.pool_info.z;
    let fog = fog_factor(avg_depth);
    let depth_fade = 1.0 - select(0.45, 0.36, is_light) * fog;
    let base_rgb = fogged(in.color.rgb, avg_depth);

    // Resolution-independent liquid membrane shading: translucent interior, Fresnel meniscus
    // thickening toward the rim, crisp glowing edge, upper-left wet specular sheen, and soft aura.
    // Note: keep smoothstep edges ascending and square via `x * x` (never `pow(neg, 2.0)` in HLSL/DX12).
    let inside = 1.0 - smoothstep(-0.95, 0.95, sdf_pt);
    let depth_in = max(-sdf_pt, 0.0);
    let n2d = -grad / max(grad_len, 1e-5);
    let rim_w = clamp(avg_r_px / px_scale * 0.26, 7.0, 24.0);
    let edge_band = exp(-depth_in / rim_w) * inside;
    let rim_u = sdf_pt / 1.55;
    let crisp_rim = exp(-(rim_u * rim_u));
    let density = (1.0 - exp(-max(field - thresh, 0.0) * 1.15)) * inside;

    let light_dir = normalize(vec2<f32>(-0.58, -0.81));
    let spec_align = clamp(dot(n2d, light_dir), 0.0, 1.0);
    let gloss_u = (depth_in - 2.6) / 3.4;
    let gloss_band = exp(-(gloss_u * gloss_u)) * inside;
    let spec = pow(spec_align, 2.8) * gloss_band;
    let bounce_align = clamp(dot(n2d, -light_dir), 0.0, 1.0);
    let bounce = (bounce_align * bounce_align) * exp(-depth_in / (rim_w * 0.72)) * inside;
    let outer_aura = exp(-max(sdf_pt, 0.0) / 8.0) * (1.0 - inside);

    let gain = in.color.a * focus_mul * depth_fade;
    var out_rgb: vec3<f32>;
    var out_a: f32;
    if is_light {
        let body_a = (0.095 + 0.115 * edge_band + 0.045 * density) * inside;
        let rim_a = crisp_rim * 0.46;
        let aura_a = outer_aura * 0.062;
        let spec_a = spec * 0.30;
        out_a = clamp((body_a + rim_a + aura_a + spec_a) * gain, 0.0, 0.88);
        let rim_col = base_rgb * 0.70;
        let body_col = mix(base_rgb, base_rgb * 0.88, edge_band * 0.45);
        let blended = mix(body_col, rim_col, clamp(crisp_rim * 0.76, 0.0, 0.86));
        out_rgb = mix(blended, vec3<f32>(1.0, 0.995, 0.99), clamp(spec * 0.72, 0.0, 0.78));
    } else {
        let body_a = (0.105 + 0.130 * edge_band + 0.048 * density) * inside;
        let rim_a = crisp_rim * 0.50;
        let aura_a = outer_aura * 0.090;
        let spec_a = spec * 0.34;
        out_a = clamp((body_a + rim_a + aura_a + spec_a) * gain, 0.0, 0.88);
        let rim_col = mix(base_rgb, vec3<f32>(0.97, 0.99, 1.0), 0.38);
        let body_col = base_rgb * (0.96 + 0.20 * edge_band + 0.16 * bounce);
        let blended = mix(body_col, rim_col, clamp(crisp_rim * 0.74, 0.0, 0.84));
        out_rgb = mix(blended, vec3<f32>(0.98, 0.99, 1.0), clamp(spec * 0.70, 0.0, 0.76));
    }
    return vec4<f32>(min(out_rgb, vec3<f32>(1.0)) * out_a, out_a);
}

// ---------- Sculptural Nodes (8 Switchable SDF Styles) ----------
// 0=Starlight, 1=Crystals, 2=Aperture Rings, 3=Glass Orbs, 4=Hexagons, 5=Pulsar Stars, 6=Squircles, 7=Orbital Halos

fn sd_hexagon(p: vec2<f32>, r: f32) -> f32 {
    let k = vec3<f32>(-0.8660254, 0.5, 0.57735027);
    var q = abs(p);
    q = q - 2.0 * min(dot(k.xy, q), 0.0) * k.xy;
    q = q - vec2<f32>(clamp(q.x, -k.z * r, k.z * r), r);
    return length(q) * sign(q.y);
}

fn sd_squircle(p: vec2<f32>, r: f32) -> f32 {
    let q = abs(p) / max(r, 1e-4);
    let q4 = q * q * q * q;
    return (pow(q4.x + q4.y, 0.25) - 1.0) * r;
}

fn sd_pulsar(p: vec2<f32>, r: f32) -> f32 {
    let q = abs(p) / max(r, 1e-4);
    let s = pow(q.x + 1e-5, 0.62) + pow(q.y + 1e-5, 0.62);
    return (pow(s, 1.0 / 0.62) - 1.0) * r * 0.65;
}

struct NodeOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) offset: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) radius: f32,
    @location(3) emphasis: f32,
    @location(4) fog: f32,
};

fn build_node_out(
    vertex: u32,
    position: vec3<f32>,
    radius: f32,
    color: vec4<f32>,
    emphasis: f32,
    is_halo: bool,
) -> NodeOut {
    var out: NodeOut;
    let clip = globals.view_proj * vec4<f32>(position, 1.0);
    if clip.w <= 1e-4 {
        out.clip = CULLED;
        return out;
    }
    let ndc = clip.xy / clip.w;
    if abs(ndc.x) > 1.25 || abs(ndc.y) > 1.25 {
        out.clip = CULLED;
        return out;
    }
    let radius_px = clamp(radius * globals.screen.w / clip.w, globals.params.x, globals.params.y);
    let is_today_beacon = emphasis > 1.25;
    let is_focus_node = emphasis > 0.75;
    let is_neighbor_node = emphasis > 0.35 && emphasis <= 0.75;
    let is_focus_dimmed = emphasis < -0.5;
    let wave_front = globals.focus_anim.x;
    let dim_blend = globals.focus_anim.z;
    // Neighbor nodes subtly swell & brighten right as the traveling connection highlight reaches them!
    let arrival = smoothstep(0.60, 0.98, wave_front);
    let node_boost = select(1.0, 1.0 + 0.16 * arrival, is_neighbor_node);
    var eff_radius = radius_px * node_boost;
    if is_today_beacon {
        eff_radius = max(eff_radius, 3.8 * globals.screen.z);
    }

    var quad_scale: f32;
    if is_halo {
        // Keep full cinematic halo on hubs, focus, and nearby nodes; tighten quads on tiny distant
        // stars so large graphs (7k+ nodes) cut additive fragment overdraw by ~3x with zero popping.
        let base_halo = select(
            mix(1.8, HALO, clamp((eff_radius - 2.2) / 4.5, 0.0, 1.0)),
            HALO,
            emphasis > 0.15,
        );
        quad_scale = select(base_halo, HALO * 1.45, is_focus_node);
        if is_today_beacon {
            quad_scale = HALO * 2.4;
        }
    } else {
        // Tight core bounding quad (covers all 8 SDF shapes including Pulsar's 1.48x tips + AA)
        // cuts core fragment invocations by ~4x vs the full halo quad.
        quad_scale = 1.58;
    }

    let offset = quad_corner(vertex) * (eff_radius * quad_scale + 2.0);
    out.clip = nudge(clip, offset);
    if is_today_beacon {
        // Pull today beacons gently forward in depth so dense 7k+ node clouds never occlude them,
        // while preserving relative depth order among multiple today beacons.
        out.clip.z = out.clip.z * 0.08;
    }
    out.offset = offset;
    out.fog = select(fog_factor(clip.w), 0.0, is_today_beacon);
    // Only focus-dimmed nodes (`emphasis < -0.5`) animate with `dim_blend`; static-filter-dimmed
    // nodes (Topic / Search / Timeline) keep their dimmed alpha stably even when unhovering.
    var alpha = color.a;
    if is_focus_dimmed {
        alpha = mix(1.0, color.a, dim_blend);
    }
    var rgb = select(fogged(color.rgb, clip.w), color.rgb, is_today_beacon);
    if is_neighbor_node {
        // Gentle luminous arrival flash derived from the neighbor node's own hue.
        let pulse = sin(arrival * 3.14159265) * abs(globals.focus_anim.y);
        let flash_col = select(vec3<f32>(0.99, 0.99, 1.0), rgb * 0.62, globals.amber_light.w > 0.5);
        rgb = mix(rgb, flash_col, clamp(0.14 * arrival + 0.34 * pulse, 0.0, 0.52));
    }
    out.color = vec4<f32>(rgb, alpha);
    out.radius = eff_radius;
    out.emphasis = max(emphasis, 0.0);
    return out;
}

@vertex
fn vs_node_core(
    @builtin(vertex_index) vertex: u32,
    @location(0) position: vec3<f32>,
    @location(1) radius: f32,
    @location(2) color: vec4<f32>,
    @location(3) emphasis: f32,
) -> NodeOut {
    return build_node_out(vertex, position, radius, color, emphasis, false);
}

@vertex
fn vs_node_halo(
    @builtin(vertex_index) vertex: u32,
    @location(0) position: vec3<f32>,
    @location(1) radius: f32,
    @location(2) color: vec4<f32>,
    @location(3) emphasis: f32,
) -> NodeOut {
    return build_node_out(vertex, position, radius, color, emphasis, true);
}

fn boost_today_core(rgb: vec3<f32>, emphasis: f32, is_light: bool) -> vec3<f32> {
    if emphasis <= 1.25 {
        return rgb;
    }
    if is_light {
        return rgb * 0.90;
    }
    return mix(rgb, vec3<f32>(1.0, 0.995, 0.97), 0.25);
}

@fragment
fn fs_core(in: NodeOut) -> @location(0) vec4<f32> {
    let is_light = globals.amber_light.w > 0.5;
    let style = globals.atmosphere.w;
    let d = length(in.offset);
    let aa = mix(0.65, 1.05, in.fog);

    if style >= 0.5 && style < 1.5 {
        // Style 1: Crystalline Faceted Diamonds (rotated 45 deg octahedron silhouette)
        let r_dia = in.radius * 1.24;
        let m = abs(in.offset.x) + abs(in.offset.y);
        let coverage = clamp((r_dia + 0.5 * aa - m) / aa, 0.0, 1.0);
        if coverage < 0.5 {
            discard;
        }
        let u = in.offset / max(r_dia, 1.0);
        // 4 distinct planar crystal facets with subtle specular edge bevel.
        let fx = select(-0.14, 0.16, u.x < 0.0);
        let fy = select(-0.12, 0.18, u.y < 0.0);
        let bevel = smoothstep(0.68, 0.98, m / max(r_dia, 1.0));
        let core = exp(-dot(u, u) * 7.0);
        var rgb = in.color.rgb * (0.90 + fx + fy);
        if is_light {
            rgb = mix(rgb, rgb * 0.72, bevel * 0.6) + vec3<f32>(0.22 * core);
        } else {
            rgb = rgb + vec3<f32>(0.28 * bevel + 0.55 * core);
        }
        if in.emphasis > 0.5 {
            rgb = mix(rgb, vec3<f32>(0.99, 0.99, 1.0), 0.38 * core + 0.18 * bevel);
        }
        rgb = boost_today_core(rgb, in.emphasis, is_light);
        let alpha = in.color.a * coverage;
        return vec4<f32>(min(rgb, vec3<f32>(1.0)) * alpha, alpha);
    }

    if style >= 1.5 && style < 2.5 {
        // Style 2: True Hollow Aperture Rings with pinpoint inner spark (hollow interior discards
        // depth so background edges & stars shine cleanly through the lens).
        let r_outer = in.radius * 1.12;
        let r_inner = r_outer * 0.66;
        let r_spark = max(r_outer * 0.24, 1.35 * globals.screen.z);
        let outer_cov = clamp((r_outer + 0.5 * aa - d) / aa, 0.0, 1.0);
        let inner_hole = clamp((d - (r_inner - 0.5 * aa)) / aa, 0.0, 1.0);
        let ring_cov = outer_cov * inner_hole;
        let spark_cov = clamp((r_spark + 0.5 * aa - d) / aa, 0.0, 1.0);
        let coverage = max(ring_cov, spark_cov);
        if coverage < 0.5 {
            discard;
        }
        let ring_col = select(min(in.color.rgb * 1.22, vec3<f32>(1.0)), in.color.rgb * 0.88, is_light);
        let spark_col = select(vec3<f32>(0.99, 0.98, 0.94), in.color.rgb * 0.82, is_light);
        let rgb = boost_today_core(mix(ring_col, spark_col, spark_cov), in.emphasis, is_light);
        let alpha = in.color.a * coverage;
        return vec4<f32>(min(rgb, vec3<f32>(1.0)) * alpha, alpha);
    }

    if style >= 2.5 && style < 3.5 {
        // Style 3: Glass Orbs — luminous 3D-shaded sphere with upper-left specular glint & rim bounce
        let r_orb = in.radius * 1.04;
        let coverage = clamp((r_orb + 0.5 * aa - d) / aa, 0.0, 1.0);
        if coverage < 0.5 {
            discard;
        }
        let u = in.offset / max(r_orb, 1.0);
        let z = sqrt(max(1.0 - dot(u, u), 0.0));
        let n = vec3<f32>(u.x, -u.y, z);
        let light_dir = normalize(vec3<f32>(-0.48, 0.56, 0.68));
        let diff = clamp(dot(n, light_dir), 0.0, 1.0);
        let spec = pow(clamp(dot(n, normalize(light_dir + vec3<f32>(0.0, 0.0, 1.0))), 0.0, 1.0), 18.0);
        let fresnel = pow(1.0 - z, 2.6);
        var rgb = in.color.rgb * (0.64 + 0.48 * diff);
        if is_light {
            rgb = mix(rgb, vec3<f32>(1.0, 0.99, 0.97), spec * 0.62) - vec3<f32>(0.10 * fresnel);
        } else {
            rgb = rgb + in.color.rgb * (fresnel * 0.42) + vec3<f32>(0.85 * spec);
        }
        if in.emphasis > 0.5 {
            rgb = mix(rgb, vec3<f32>(0.99, 0.99, 1.0), 0.22);
        }
        rgb = boost_today_core(rgb, in.emphasis, is_light);
        let alpha = in.color.a * coverage;
        return vec4<f32>(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)) * alpha, alpha);
    }

    if style >= 3.5 && style < 4.5 {
        // Style 4: Hexagons — crisp 6-sided flat-top geometric crystal with facet bevel
        let r_hex = in.radius * 1.06;
        let sd = sd_hexagon(in.offset, r_hex);
        let coverage = clamp((0.5 * aa - sd) / aa, 0.0, 1.0);
        if coverage < 0.5 {
            discard;
        }
        let u = in.offset / max(r_hex, 1.0);
        let facet = clamp(0.14 * (-u.x * 0.6 - u.y * 0.8), -0.16, 0.18);
        let bevel = smoothstep(-r_hex * 0.30, 0.0, sd);
        let core = exp(-dot(u, u) * 5.2);
        var rgb = in.color.rgb * (0.92 + facet);
        if is_light {
            rgb = mix(rgb, rgb * 0.72, bevel * 0.55) + vec3<f32>(0.24 * core);
        } else {
            rgb = rgb + vec3<f32>(0.24 * bevel + 0.48 * core);
        }
        if in.emphasis > 0.5 {
            rgb = mix(rgb, vec3<f32>(0.99, 0.99, 1.0), 0.30 * core + 0.18 * bevel);
        }
        rgb = boost_today_core(rgb, in.emphasis, is_light);
        let alpha = in.color.a * coverage;
        return vec4<f32>(min(rgb, vec3<f32>(1.0)) * alpha, alpha);
    }

    if style >= 4.5 && style < 5.5 {
        // Style 5: Pulsar Stars — sharp 4-pointed astroid compass star with white-hot core
        let r_pul = in.radius * 1.48;
        let sd = sd_pulsar(in.offset, r_pul);
        let coverage = clamp((0.5 * aa - sd) / aa, 0.0, 1.0);
        if coverage < 0.5 {
            discard;
        }
        let u = in.offset / max(r_pul, 1.0);
        let core = exp(-dot(u, u) * 14.0);
        var rgb = in.color.rgb;
        if is_light {
            rgb = mix(rgb * 0.86, vec3<f32>(1.0, 0.99, 0.96), 0.45 * core);
        } else {
            rgb = mix(rgb * 1.06, vec3<f32>(1.0, 0.99, 0.96), 0.82 * core);
        }
        rgb = boost_today_core(rgb, in.emphasis, is_light);
        let alpha = in.color.a * coverage;
        return vec4<f32>(min(rgb, vec3<f32>(1.0)) * alpha, alpha);
    }

    if style >= 5.5 && style < 6.5 {
        // Style 6: Squircles — smooth architectural rounded square tile with inner rim highlight
        let r_sq = in.radius * 0.96;
        let sd = sd_squircle(in.offset, r_sq);
        let coverage = clamp((0.5 * aa - sd) / aa, 0.0, 1.0);
        if coverage < 0.5 {
            discard;
        }
        let u = in.offset / max(r_sq, 1.0);
        let rim = smoothstep(-r_sq * 0.32, 0.0, sd);
        let glint = clamp(-u.y * 0.16 - u.x * 0.08, -0.12, 0.18);
        var rgb = in.color.rgb * (0.94 + glint);
        if is_light {
            rgb = mix(rgb, rgb * 0.76, rim * 0.52);
        } else {
            rgb = rgb + vec3<f32>(0.24 * rim + 0.22 * exp(-dot(u, u) * 4.0));
        }
        rgb = boost_today_core(rgb, in.emphasis, is_light);
        let alpha = in.color.a * coverage;
        return vec4<f32>(min(rgb, vec3<f32>(1.0)) * alpha, alpha);
    }

    if style >= 6.5 {
        // Style 7: Orbital Halos — solid luminous jewel core with detached outer concentric ring
        let r_core = in.radius * 0.64;
        let r_ring = in.radius * 1.24;
        let ring_half = max(0.75 * globals.screen.z, in.radius * 0.12);
        let core_cov = clamp((r_core + 0.5 * aa - d) / aa, 0.0, 1.0);
        let ring_cov = clamp((ring_half + 0.5 * aa - abs(d - r_ring)) / aa, 0.0, 1.0);
        let coverage = max(core_cov, ring_cov);
        if coverage < 0.5 {
            discard;
        }
        let core_hot = exp(-pow(d / max(r_core, 1.0), 2.0) * 4.0);
        let core_col = select(
            mix(in.color.rgb, vec3<f32>(1.0, 0.99, 0.96), 0.55 * core_hot),
            mix(in.color.rgb * 0.88, vec3<f32>(1.0, 0.99, 0.96), 0.30 * core_hot),
            is_light,
        );
        let ring_col = select(min(in.color.rgb * 1.18, vec3<f32>(1.0)), in.color.rgb * 0.86, is_light);
        let rgb = boost_today_core(mix(ring_col, core_col, core_cov), in.emphasis, is_light);
        let alpha = in.color.a * coverage;
        return vec4<f32>(min(rgb, vec3<f32>(1.0)) * alpha, alpha);
    }

    // Style 0 (Default): Starlight — incandescent celestial star-point with chromatic corona
    let r_star = in.radius * 0.92;
    let coverage = clamp((r_star + 0.5 * aa - d) / aa, 0.0, 1.0);
    if coverage < 0.5 {
        discard;
    }
    let r_norm = clamp(d / max(r_star, 1.0), 0.0, 1.0);
    let r2 = r_norm * r_norm;
    let hot_core = exp(-r2 * 4.8);
    let inner_ring = exp(-pow(r_norm - 0.78, 2.0) * 28.0);

    var rgb = in.color.rgb;
    if is_light {
        // Archival ink star-point: crisp chromatic center with bright glint and crisp edge.
        rgb = mix(rgb * 0.88, vec3<f32>(1.0, 0.99, 0.96), 0.42 * hot_core);
    } else {
        // Radiant starlight: white-hot incandescent heart transitioning cleanly into pure jewel hue.
        let white_hot = vec3<f32>(0.99, 0.98, 0.96);
        rgb = mix(in.color.rgb * (0.95 + 0.35 * inner_ring), white_hot, 0.78 * hot_core);
        if in.emphasis > 0.5 {
            rgb = mix(rgb, vec3<f32>(0.99, 0.99, 1.0), 0.24);
        }
    }
    rgb = boost_today_core(rgb, in.emphasis, is_light);
    let alpha = in.color.a * coverage;
    return vec4<f32>(min(rgb, vec3<f32>(1.0)) * alpha, alpha);
}

@fragment
fn fs_halo(in: NodeOut) -> @location(0) vec4<f32> {
    let is_light = globals.amber_light.w > 0.5;
    let style = globals.atmosphere.w;
    let d = length(in.offset);

    // Refined Today Beacon: luminous circular bloom + delicate 4-point optical diffraction spikes.
    // Smoothly tapers to exact 0.0 inside the inscribed circle so quad corners can never appear.
    if in.emphasis > 1.25 {
        let beacon_scale = HALO * 2.4;
        let quad_half = in.radius * beacon_scale;
        if d >= quad_half {
            discard;
        }
        let r_base = max(in.radius * 0.85, 1.0);
        let span = max(quad_half - r_base * 0.6, 1.0);
        let t = clamp((d - r_base * 0.6) / span, 0.0, 1.0);
        let radial_fade = 1.0 - smoothstep(0.55, 1.0, t);
        let perf_mode = globals.focus_anim.w > 0.5;
        let pulse = select(0.92 + 0.08 * sin(globals.bg_time.w * 2.4), 1.0, perf_mode);

        let inv_t = 1.0 - t;
        let inner_bloom = exp(-t * 5.8) * 0.72;
        let outer_bloom = exp(-t * 2.6) * 0.22 + (inv_t * inv_t * inv_t) * 0.14;
        let corona = (inner_bloom + outer_bloom) * radial_fade;

        let ax = abs(in.offset.x);
        let ay = abs(in.offset.y);
        let spike_len = in.radius * 3.8;
        let spike_w = max(0.85 * globals.screen.z, in.radius * 0.14);
        let h_spike = exp(-ay / spike_w) * exp(-ax / max(spike_len, 1.0));
        let v_spike = exp(-ax / spike_w) * exp(-ay / max(spike_len, 1.0));
        let spikes = (h_spike + v_spike) * select(0.62, 0.38, is_light) * radial_fade;

        let base_gain = select(0.46, 0.34, is_light);
        let glow = clamp(in.color.a * pulse * (base_gain * corona + spikes), 0.0, 1.0);
        let hot_tint = mix(
            in.color.rgb,
            vec3<f32>(1.0, 0.99, 0.95),
            clamp(inner_bloom * 0.38 + spikes * 0.40, 0.0, 0.55),
        );
        let final_rgb = select(hot_tint, in.color.rgb, is_light);
        return vec4<f32>(final_rgb * glow, glow);
    }
    let base_halo = select(
        mix(1.8, HALO, clamp((in.radius - 2.2) / 4.5, 0.0, 1.0)),
        HALO,
        in.emphasis > 0.15,
    );
    let halo_scale = select(base_halo, HALO * 1.45, in.emphasis > 0.5);
    let depth_fade = 1.0 - 0.58 * in.fog;

    if style >= 0.5 && style < 1.5 {
        // Diamond halo + crisp outer crystal wireframe echo on hubs & focus
        let r_dia = in.radius * 1.24;
        let m = abs(in.offset.x) + abs(in.offset.y);
        if m < r_dia * 0.88 {
            discard;
        }
        let span = max(r_dia * (halo_scale - 0.88), 1.0);
        let t = clamp((m - r_dia * 0.88) / span, 0.0, 1.0);
        let glow_base = exp(-t * 4.6) * select(0.14, 0.13, is_light);
        var echo = 0.0;
        if in.emphasis > 0.15 && in.radius > 3.6 {
            let ring_m = r_dia + 3.2 * globals.screen.z;
            echo = clamp(0.9 - abs(m - ring_m), 0.0, 1.0) * select(0.32, 0.45, in.emphasis > 0.5);
        }
        let g = in.color.a * depth_fade * (glow_base + echo);
        return vec4<f32>(in.color.rgb * g, g);
    }

    if style >= 1.5 && style < 2.5 {
        // Aperture ring tight outer aura + whisper-soft translucent glass sheen inside the hollow aperture
        let r_outer = in.radius * 1.12;
        let r_inner = r_outer * 0.66;
        if d < r_inner {
            let u = d / max(r_inner, 1.0);
            let sheen = (0.04 + 0.08 * u * u) * select(0.9, 0.45, is_light);
            let g = in.color.a * depth_fade * sheen;
            return vec4<f32>(in.color.rgb * g, g);
        }
        if d < r_outer * 0.95 {
            discard;
        }
        let span = max(r_outer * (halo_scale - 0.95), 1.0);
        let t = clamp((d - r_outer * 0.95) / span, 0.0, 1.0);
        let aura = exp(-t * 5.8) * select(0.12, 0.10, is_light);
        var hub_ring = 0.0;
        if in.emphasis > 0.15 && in.radius > 3.8 {
            let rr = r_outer + 3.0 * globals.screen.z;
            hub_ring = clamp(0.85 - abs(d - rr), 0.0, 1.0) * 0.30;
        }
        let g = in.color.a * depth_fade * (aura + hub_ring);
        return vec4<f32>(in.color.rgb * g, g);
    }

    if style >= 2.5 && style < 3.5 {
        // Glass Orb soft atmospheric bloom
        let r_orb = in.radius * 1.04;
        if d < r_orb * 0.92 {
            discard;
        }
        let span = max(r_orb * (halo_scale - 0.92), 1.0);
        let t = clamp((d - r_orb * 0.92) / span, 0.0, 1.0);
        let aura = exp(-t * 4.8) * select(select(0.15, 0.32, in.emphasis > 0.5), 0.12, is_light);
        let g = in.color.a * depth_fade * aura;
        return vec4<f32>(in.color.rgb * g, g);
    }

    if style >= 3.5 && style < 4.5 {
        // Hexagon halo + crisp hexagonal wireframe echo on hubs & focus
        let r_hex = in.radius * 1.06;
        let sd = sd_hexagon(in.offset, r_hex);
        if sd < -0.1 * r_hex {
            discard;
        }
        let span = max(r_hex * (halo_scale - 1.0), 1.0);
        let t = clamp(max(sd, 0.0) / span, 0.0, 1.0);
        let aura = exp(-t * 4.8) * select(0.14, 0.12, is_light);
        var echo = 0.0;
        if in.emphasis > 0.15 && in.radius > 3.6 {
            let ring_sd = abs(sd - 3.2 * globals.screen.z);
            echo = clamp(0.9 - ring_sd, 0.0, 1.0) * select(0.32, 0.45, in.emphasis > 0.5);
        }
        let g = in.color.a * depth_fade * (aura + echo);
        return vec4<f32>(in.color.rgb * g, g);
    }

    if style >= 4.5 && style < 5.5 {
        // Pulsar Star soft axial glow
        let r_pul = in.radius * 1.48;
        let sd = sd_pulsar(in.offset, r_pul);
        if sd < -0.1 * in.radius {
            discard;
        }
        let span = max(in.radius * halo_scale, 1.0);
        let t = clamp(max(sd, 0.0) / span, 0.0, 1.0);
        let aura = exp(-t * 5.2) * select(select(0.20, 0.38, in.emphasis > 0.5), 0.14, is_light);
        let g = in.color.a * depth_fade * aura;
        return vec4<f32>(in.color.rgb * g, g);
    }

    if style >= 5.5 && style < 6.5 {
        // Squircle subtle perimeter aura + rounded square echo on hubs & focus
        let r_sq = in.radius * 0.96;
        let sd = sd_squircle(in.offset, r_sq);
        if sd < -0.1 * r_sq {
            discard;
        }
        let span = max(r_sq * (halo_scale - 1.0), 1.0);
        let t = clamp(max(sd, 0.0) / span, 0.0, 1.0);
        let aura = exp(-t * 5.0) * select(0.14, 0.11, is_light);
        var echo = 0.0;
        if in.emphasis > 0.15 && in.radius > 3.6 {
            echo = clamp(0.9 - abs(sd - 3.0 * globals.screen.z), 0.0, 1.0) * select(0.30, 0.42, in.emphasis > 0.5);
        }
        let g = in.color.a * depth_fade * (aura + echo);
        return vec4<f32>(in.color.rgb * g, g);
    }

    if style >= 6.5 {
        // Orbital Halo soft glow around core and ring
        let r_ring = in.radius * 1.24;
        let t = clamp(abs(d - r_ring) / max(in.radius * 1.4, 1.0), 0.0, 1.0);
        let ring_glow = exp(-t * 5.2) * select(0.14, 0.10, is_light);
        let core_glow = exp(-d / max(in.radius * 0.9, 1.0)) * select(0.16, 0.10, is_light);
        let g = in.color.a * depth_fade * (ring_glow + core_glow);
        return vec4<f32>(in.color.rgb * g, g);
    }

    // Starlight halo: soft chromatic corona + subtle 4-point optical diffraction spikes!
    let r_star = in.radius * 0.92;
    if d < r_star * 0.92 {
        discard;
    }
    let span = max(r_star * (halo_scale - 0.92), 1.0);
    let t = clamp((d - r_star * 0.92) / span, 0.0, 1.0);
    let corona = exp(-t * 4.4) * 0.65 + pow(1.0 - t, 2.8) * 0.35;

    // 4-point optical star spikes with smooth radial taper before quad bounds so spikes never clip squarely.
    let spike_len = r_star * select(select(1.9, 2.5, in.emphasis > 0.15), 3.4, in.emphasis > 0.5);
    let spike_w = max(0.85 * globals.screen.z, r_star * 0.16);
    let ax = abs(in.offset.x);
    let ay = abs(in.offset.y);
    let quad_half = in.radius * halo_scale;
    let edge_fade = 1.0 - smoothstep(quad_half * 0.62, quad_half * 0.98, max(ax, ay));
    let h_spike = exp(-ay / spike_w) * exp(-ax / max(spike_len, 1.0));
    let v_spike = exp(-ax / spike_w) * exp(-ay / max(spike_len, 1.0));
    let size_gate = clamp((in.radius - 2.6) / 4.0, 0.0, 1.0);
    let spike_gain = select(
        select(0.16 * size_gate, 0.32 * size_gate, in.emphasis > 0.15),
        0.58,
        in.emphasis > 0.5,
    );
    let spikes = (h_spike + v_spike) * spike_gain * edge_fade;

    let base_gain = select(select(0.16, 0.36, in.emphasis > 0.5), select(0.15, 0.30, in.emphasis > 0.5), is_light);
    let glow = in.color.a * depth_fade * (base_gain * corona + spikes);
    let spike_tint = mix(in.color.rgb, vec3<f32>(1.0, 0.98, 0.94), clamp(spikes * 0.75, 0.0, 0.55));
    let final_rgb = select(spike_tint, in.color.rgb, is_light);
    return vec4<f32>(final_rgb * glow, glow);
}

// ---------- Filigree Edges (Per-Endpoint Blend + Precision Luminous Tracers) ----------

struct EdgeOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) across: f32,
    @location(1) color: vec4<f32>,
    @location(2) half_width: f32,
    @location(3) along: f32,
    @location(4) pulse_seed: f32,
};

@vertex
fn vs_edge(
    @builtin(vertex_index) vertex: u32,
    @location(0) a: vec3<f32>,
    @location(1) b: vec3<f32>,
    @location(2) color_a: vec4<f32>,
    @location(3) color_b: vec4<f32>,
    @location(4) width: f32,
    @location(5) pulse_seed: f32,
) -> EdgeOut {
    var out: EdgeOut;
    let focused_edge = pulse_seed >= 10.0;
    if !focused_edge && max(color_a.a, color_b.a) < 0.008 {
        out.clip = CULLED;
        return out;
    }
    var clip_a = globals.view_proj * vec4<f32>(a, 1.0);
    var clip_b = globals.view_proj * vec4<f32>(b, 1.0);
    let near_w = 1e-3;
    if clip_a.w <= near_w && clip_b.w <= near_w {
        out.clip = CULLED;
        return out;
    }
    var col_a = color_a;
    var col_b = color_b;
    var along_a = 0.0;
    var along_b = 1.0;
    // Clip segments crossing the camera near plane instead of dropping the whole edge.
    if clip_a.w < near_w {
        let t = clamp((near_w - clip_a.w) / max(clip_b.w - clip_a.w, 1e-6), 0.0, 1.0);
        clip_a = mix(clip_a, clip_b, t);
        col_a = mix(col_a, col_b, t);
        along_a = t;
    } else if clip_b.w < near_w {
        let t = clamp((near_w - clip_b.w) / max(clip_a.w - clip_b.w, 1e-6), 0.0, 1.0);
        clip_b = mix(clip_b, clip_a, t);
        col_b = mix(col_b, col_a, t);
        along_b = 1.0 - t;
    }
    let ndc_a = clip_a.xy / clip_a.w;
    let ndc_b = clip_b.xy / clip_b.w;
    // Fast viewport frustum rejection skips rasterizing off-screen filaments on huge graphs.
    if max(ndc_a.x, ndc_b.x) < -1.06
        || min(ndc_a.x, ndc_b.x) > 1.06
        || max(ndc_a.y, ndc_b.y) < -1.06
        || min(ndc_a.y, ndc_b.y) > 1.06
    {
        out.clip = CULLED;
        return out;
    }
    let to_screen = vec2<f32>(0.5, -0.5) * globals.screen.xy;
    let direction = (ndc_b - ndc_a) * to_screen;
    let dir_len = length(direction);
    if dir_len < select(1.0, 1e-3, focused_edge) {
        out.clip = CULLED;
        return out;
    }
    let normal = vec2<f32>(-direction.y, direction.x) / dir_len;
    let corner = quad_corner(vertex);
    let at_b = corner.x > 0.0;
    let half_width = 0.5 * width * globals.screen.z;
    let extent = half_width + 1.0;
    let base = select(clip_a, clip_b, at_b);
    var clip = nudge(base, normal * corner.y * extent);
    clip.z = min(clip.z + 2e-4 * clip.w, clip.w);

    let endpoint_color = select(col_a, col_b, at_b);
    let endpoint_depth = select(clip_a.w, clip_b.w, at_b);
    out.clip = clip;
    out.across = corner.y * extent;
    out.color = vec4<f32>(fogged(endpoint_color.rgb, endpoint_depth), endpoint_color.a);
    out.half_width = half_width;
    out.along = select(along_a, along_b, at_b);
    out.pulse_seed = pulse_seed;
    return out;
}

@fragment
fn fs_edge(in: EdgeOut) -> @location(0) vec4<f32> {
    let is_light = globals.amber_light.w > 0.5;
    let coverage = clamp(in.half_width + 0.5 - abs(in.across), 0.0, 1.0) * min(in.half_width * 2.0, 1.0);
    let focused = in.pulse_seed >= 10.0;
    let end_bias = pow(abs(in.along * 2.0 - 1.0), 1.6);
    let taper = select(0.62 + 0.38 * end_bias, 0.88 + 0.12 * end_bias, focused);

    let wave_front = globals.focus_anim.x;
    let wave_dir = globals.focus_anim.y;
    let dim_blend = globals.focus_anim.z;
    let perf_mode = globals.focus_anim.w > 0.5;

    var rgb = in.color.rgb;
    var alpha = in.color.a * coverage * taper;

    if focused {
        // Traveling connection highlight wave along the edge trajectory (`along = 0` at focused node -> `1` at neighbor).
        // Connecting: wave_front sweeps 0 -> 1 outward to neighbors.
        // Disconnecting: wave_front sweeps 1 -> 0 back along the trajectory toward the node.
        let lit = 1.0 - smoothstep(wave_front - 0.13, wave_front + 0.03, in.along);
        let base_a = select(0.14, 0.18, is_light) * coverage * taper;
        let full_a = in.color.a * coverage * taper;
        alpha = mix(base_a, full_a, lit);

        // Luminous leading/trailing energy crest riding right at the moving wave front.
        let moving = abs(wave_dir);
        if moving > 0.01 && !perf_mode {
            let envelope = sin(clamp(wave_front, 0.0, 1.0) * 3.14159265);
            let crest = exp(-pow((in.along - wave_front) / 0.085, 2.0)) * envelope * moving;
            let crest_col = select(mix(rgb, vec3<f32>(1.0), 0.72), rgb * 0.55, is_light);
            rgb = mix(rgb, crest_col, clamp(crest * 0.82, 0.0, 0.88));
            alpha = min(alpha + crest * coverage * select(0.55, 0.65, is_light), 1.0);
        }
    } else if in.pulse_seed < 1.5 {
        // Normal/matching base filaments smoothly dim in sync with focus hover/selection
        // directly on the GPU — zero CPU edge rebuilds or GPU buffer re-uploads!
        alpha = alpha * mix(1.0, 0.22, dim_blend);
    }

    let pulse_global = globals.teal_pulse.w;
    if pulse_global > 0.01 && !perf_mode {
        let seed = fract(in.pulse_seed);
        let speed = select(0.10 + 0.13 * seed, 0.28 + 0.14 * seed, focused);
        // Travel smoothly from -0.15 past 1.25 so comet tails exit cleanly without wrapping B->A.
        let head = -0.15 + fract(globals.bg_time.w * speed + seed * 7.31) * 1.40;
        let behind = head - in.along;
        let in_tail = select(0.0, 1.0, behind >= 0.0);
        let comet = in_tail * exp(-max(behind, 0.0) * select(16.0, 10.0, focused)) * smoothstep(0.0, 0.012, max(behind, 0.0));
        let tip = exp(-abs(in.along - head) * 85.0);
        let wave = max(comet * 0.72, tip);
        let gate = select(step(0.62, fract(seed * 17.3)) * pulse_global * 0.55, 0.85 * pulse_global * smoothstep(0.75, 1.0, wave_front), focused);
        let boost = wave * gate;
        let spark_col = select(mix(rgb, vec3<f32>(1.0), 0.70), rgb * 0.55, is_light);
        rgb = mix(rgb, spark_col, boost * 0.65);
        alpha = min(alpha + boost * coverage * select(0.32, 0.48, focused), 1.0);
    }

    return vec4<f32>(rgb * alpha, alpha);
}
