//! wgpu device, surface, depth buffer and pipelines for the creative-computing backdrop,
//! sculptural nodes, dark-additive / light-premultiplied halos, and filigree edges.
//! In debug builds, editing `src/renderer/shaders.wgsl` hot-reloads the GPU pipelines live.

#[cfg(debug_assertions)]
use std::path::PathBuf;
use std::sync::Arc;
#[cfg(debug_assertions)]
use std::time::{Duration, Instant, SystemTime};

use anyhow::{Context, Result};
use bytemuck::{Pod, Zeroable};
use winit::window::Window;

pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

pub struct Gpu {
    /// Lets near nodes hide what lies behind them; sized like the surface.
    /// Dropped before `surface`, `queue`, `device`, and `instance` for clean DX12 teardown.
    pub depth: wgpu::TextureView,
    pub surface: wgpu::Surface<'static>,
    pub queue: wgpu::Queue,
    pub device: wgpu::Device,
    instance: wgpu::Instance,
    pub config: wgpu::SurfaceConfiguration,
    /// Human-readable GPU adapter name reported by wgpu.
    pub adapter_name: String,
}

impl Gpu {
    /// Creates the wgpu device and surface. Standalone explorer windows prefer a discrete GPU
    /// (`high_performance = true`) for fluid large-graph rendering; wallpapers stay `LowPower`.
    pub fn new(window: Arc<Window>, high_performance: bool) -> Result<Self> {
        let size = window.inner_size();
        let instance = wgpu::Instance::default();
        let surface = instance.create_surface(window).context("creating surface")?;
        let power_preference = if high_performance {
            wgpu::PowerPreference::HighPerformance
        } else {
            wgpu::PowerPreference::LowPower
        };
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))
        .context("no compatible GPU adapter")?;
        let adapter_name = adapter.get_info().name;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("chat-brain"),
            required_limits: wgpu::Limits {
                max_texture_dimension_2d: adapter.limits().max_texture_dimension_2d,
                ..Default::default()
            },
            ..Default::default()
        }))
        .context("creating GPU device")?;

        let capabilities = surface.get_capabilities(&adapter);
        // egui expects a non-sRGB target; our colors are authored in gamma space too.
        let format = capabilities
            .formats
            .iter()
            .copied()
            .find(|f| !f.is_srgb())
            .unwrap_or(capabilities.formats[0]);
        let mut config = surface
            .get_default_config(&adapter, size.width.max(1), size.height.max(1))
            .context("surface not supported by adapter")?;
        config.format = format;
        config.view_formats = vec![format];
        config.present_mode = wgpu::PresentMode::AutoVsync;
        config.desired_maximum_frame_latency = 2;
        check_size(&device, config.width, config.height)?;
        surface.configure(&device, &config);
        let depth = depth_view(&device, config.width, config.height);
        Ok(Self { depth, surface, queue, device, instance, config, adapter_name })
    }

    /// Waits until all submitted GPU work has finished (called before full View/DX12 teardown).
    #[cfg(windows)]
    pub fn wait_idle(&self) {
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
    }

    pub fn resize(&mut self, width: u32, height: u32) -> Result<bool> {
        if width == 0 || height == 0 || (width == self.config.width && height == self.config.height) {
            return Ok(false);
        }
        check_size(&self.device, width, height)?;
        self.config.width = width;
        self.config.height = height;
        self.depth = depth_view(&self.device, width, height);
        self.reconfigure();
        Ok(true)
    }

    pub fn reconfigure(&self) {
        self.surface.configure(&self.device, &self.config);
    }

    pub fn recreate_surface(&mut self, window: Arc<Window>) -> Result<()> {
        self.surface = self.instance.create_surface(window).context("recreating the window surface")?;
        self.reconfigure();
        Ok(())
    }
}

fn depth_view(device: &wgpu::Device, width: u32, height: u32) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("depth"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        })
        .create_view(&wgpu::TextureViewDescriptor::default())
}

fn check_size(device: &wgpu::Device, width: u32, height: u32) -> Result<()> {
    let limit = device.limits().max_texture_dimension_2d;
    anyhow::ensure!(width.max(height) <= limit, "surface {width}×{height} exceeds the GPU's {limit}px dimension limit");
    Ok(())
}

/// Per-view camera and atmosphere uniform; 176 bytes, strictly 16-byte aligned.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Globals {
    /// World to clip space, column-major.
    pub view_proj: [[f32; 4]; 4],
    /// `[viewport.x, viewport.y, pixel_ratio, focal_px]`.
    pub screen: [f32; 4],
    /// `[min_node_px, max_node_px, fog_start, fog_end]`.
    pub params: [f32; 4],
    /// `[bg.r, g, b, time_secs]`.
    pub bg_time: [f32; 4],
    /// `[teal.r, g, b, pulse_strength]`.
    pub teal_pulse: [f32; 4],
    /// `[amber.r, g, b, is_light (0.0 or 1.0)]`.
    pub amber_light: [f32; 4],
    /// `[yaw, pitch, backdrop_mode, node_style]`.
    pub atmosphere: [f32; 4],
    /// `[wave_front (0..1), wave_dir (-1/0/+1), dim_blend (0..1), perf_mode (0/1)]`.
    pub focus_anim: [f32; 4],
}

/// Most regions drawn in one frame: one per monitor.
pub const MAX_VIEWS: usize = 8;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct NodeInstance {
    pub position: [f32; 3],
    /// World units; the shader clamps the on-screen size.
    pub radius: f32,
    /// sRGB-encoded RGBA, straight alpha.
    pub color: [u8; 4],
    /// `0.0` normal, `0.3` hub with concentric hairline ring, `1.0` focused node.
    pub emphasis: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct EdgeInstance {
    pub a: [f32; 3],
    pub b: [f32; 3],
    pub color_a: [u8; 4],
    pub color_b: [u8; 4],
    /// Logical pixels.
    pub width: f32,
    /// Deterministic pulse seed in `0..1`, or `10.0 + seed` when touching the focused node.
    pub pulse_seed: f32,
}

/// One projected screen-space metaball lobe packed in a read-only GPU storage buffer.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct JellyLobeGpu {
    /// `[screen_x_px, screen_y_px, inv_radius_px, weight]`.
    pub data: [f32; 4],
}

/// One cluster's screen-space metaball jelly pool quad instance.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct JellyClusterInstance {
    /// Clamped screen-space bounding quad `[min_x, min_y, max_x, max_y]` in physical pixels.
    pub bounds_px: [f32; 4],
    /// Straight-alpha sRGB color `[r, g, b, alpha]` (in `0..=1`, alpha scales intensity).
    pub color: [f32; 4],
    /// `[lobe_start, lobe_count, avg_depth, avg_radius_px]`.
    pub meta: [f32; 4],
    /// `[phase, focus_mode (-1 focus-dimmed, 0 static, +1 focused cluster), 0, 0]`.
    pub style: [f32; 4],
}

/// A growable instance buffer.
struct Instances {
    buffer: wgpu::Buffer,
    capacity: u64,
    count: u32,
}

impl Instances {
    fn new(device: &wgpu::Device, label: &str) -> Self {
        Self { buffer: Self::allocate(device, label, 1024), capacity: 1024, count: 0 }
    }

    fn allocate(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn upload<T: Pod>(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, label: &str, items: &[T]) {
        let bytes: &[u8] = bytemuck::cast_slice(items);
        if bytes.len() as u64 > self.capacity {
            self.capacity = (bytes.len() as u64).next_power_of_two();
            self.buffer = Self::allocate(device, label, self.capacity);
        }
        if !bytes.is_empty() {
            queue.write_buffer(&self.buffer, 0, bytes);
        }
        self.count = items.len() as u32;
    }
}

/// A growable read-only GPU storage buffer (for projected cluster metaball lobes).
struct StorageBuffer {
    buffer: wgpu::Buffer,
    capacity: u64,
}

impl StorageBuffer {
    fn new(device: &wgpu::Device, label: &str) -> Self {
        Self { buffer: Self::allocate(device, label, 1024), capacity: 1024 }
    }

    fn allocate(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: size.max(64),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// Uploads `items`; returns `true` if the backing buffer was reallocated (bind group must refresh).
    fn upload<T: Pod>(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, label: &str, items: &[T]) -> bool {
        let bytes: &[u8] = bytemuck::cast_slice(items);
        let mut reallocated = false;
        if bytes.len() as u64 > self.capacity {
            self.capacity = (bytes.len() as u64).next_power_of_two();
            self.buffer = Self::allocate(device, label, self.capacity);
            reallocated = true;
        }
        if !bytes.is_empty() {
            queue.write_buffer(&self.buffer, 0, bytes);
        }
        reallocated
    }
}

const ADDITIVE_BLEND: wgpu::BlendState = wgpu::BlendState {
    color: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    },
    alpha: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
        operation: wgpu::BlendOperation::Add,
    },
};

struct Pipelines {
    bg: wgpu::RenderPipeline,
    jelly: wgpu::RenderPipeline,
    core: wgpu::RenderPipeline,
    ghost: wgpu::RenderPipeline,
    halo_dark: wgpu::RenderPipeline,
    halo_light: wgpu::RenderPipeline,
    edge: wgpu::RenderPipeline,
}

impl Pipelines {
    fn build(
        device: &wgpu::Device,
        layout: &wgpu::PipelineLayout,
        jelly_layout: &wgpu::PipelineLayout,
        format: wgpu::TextureFormat,
        wgsl: &str,
    ) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("graph"),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });

        let bg = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("background"),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_bg"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_bg"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            multiview_mask: None,
            cache: None,
        });

        let node_attributes = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32, 2 => Unorm8x4, 3 => Float32];
        let edge_attributes = wgpu::vertex_attr_array![
            0 => Float32x3, 1 => Float32x3, 2 => Unorm8x4, 3 => Unorm8x4, 4 => Float32, 5 => Float32
        ];
        let jelly_attributes = wgpu::vertex_attr_array![
            0 => Float32x4, 1 => Float32x4, 2 => Float32x4, 3 => Float32x4
        ];
        let pipeline = |label: &str,
                        pipe_layout: &wgpu::PipelineLayout,
                        vs: &str,
                        fs: &str,
                        stride: usize,
                        attributes: &[wgpu::VertexAttribute],
                        depth_write: bool,
                        compare: wgpu::CompareFunction,
                        blend: wgpu::BlendState| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(pipe_layout),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some(vs),
                    buffers: &[wgpu::VertexBufferLayout {
                        array_stride: stride as u64,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes,
                    }],
                    compilation_options: Default::default(),
                },
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: DEPTH_FORMAT,
                    depth_write_enabled: Some(depth_write),
                    depth_compare: Some(compare),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some(fs),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(blend),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let premul = wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING;
        use wgpu::CompareFunction::{Always, Less, LessEqual};
        let node_stride = size_of::<NodeInstance>();
        let jelly = pipeline(
            "cluster jelly pools",
            jelly_layout,
            "vs_jelly",
            "fs_jelly",
            size_of::<JellyClusterInstance>(),
            &jelly_attributes,
            false,
            Always,
            premul,
        );
        let core = pipeline("node cores", layout, "vs_node_core", "fs_core", node_stride, &node_attributes, true, Less, premul);
        let ghost = pipeline("dim nodes", layout, "vs_node_core", "fs_core", node_stride, &node_attributes, false, Less, premul);
        let halo_dark = pipeline(
            "node halos dark",
            layout,
            "vs_node_halo",
            "fs_halo",
            node_stride,
            &node_attributes,
            false,
            LessEqual,
            ADDITIVE_BLEND,
        );
        let halo_light = pipeline(
            "node halos light",
            layout,
            "vs_node_halo",
            "fs_halo",
            node_stride,
            &node_attributes,
            false,
            LessEqual,
            premul,
        );
        let edge = pipeline(
            "edges",
            layout,
            "vs_edge",
            "fs_edge",
            size_of::<EdgeInstance>(),
            &edge_attributes,
            false,
            Less,
            premul,
        );

        Self { bg, jelly, core, ghost, halo_dark, halo_light, edge }
    }
}

#[cfg(debug_assertions)]
struct ShaderWatch {
    path: PathBuf,
    modified: Option<SystemTime>,
    next_check: Instant,
}

#[cfg(debug_assertions)]
impl ShaderWatch {
    const INTERVAL: Duration = Duration::from_millis(250);

    fn new() -> Self {
        let path = PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/src/renderer/shaders.wgsl"));
        let modified = std::fs::metadata(&path).and_then(|m| m.modified()).ok();
        Self { path, modified, next_check: Instant::now() + Self::INTERVAL }
    }
}

pub struct GraphRenderer {
    pipelines: Pipelines,
    #[cfg(debug_assertions)]
    pipeline_layout: wgpu::PipelineLayout,
    #[cfg(debug_assertions)]
    jelly_pipeline_layout: wgpu::PipelineLayout,
    #[cfg(debug_assertions)]
    format: wgpu::TextureFormat,
    #[cfg(debug_assertions)]
    shader_watch: ShaderWatch,
    globals: wgpu::Buffer,
    /// Byte distance between view slots, respecting the uniform offset alignment.
    globals_stride: u64,
    bind_group: wgpu::BindGroup,
    jelly_bind_group_layout: wgpu::BindGroupLayout,
    jelly_bind_group: wgpu::BindGroup,
    jelly_clusters: Instances,
    jelly_lobes: StorageBuffer,
    jelly_view_ranges: [std::ops::Range<u32>; MAX_VIEWS],
    nodes: Instances,
    /// Leading lit nodes in `nodes`.
    solid: u32,
    /// Static/filtered background edges; untouched during hover/selection so huge graphs never re-upload MBs.
    base_edges: Instances,
    /// Tiny set of edges radiating from the currently focused node (typically 0..30).
    focus_edges: Instances,
}

impl GraphRenderer {
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let globals_stride = (size_of::<Globals>() as u64)
            .next_multiple_of(u64::from(device.limits().min_uniform_buffer_offset_alignment));
        let globals = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("graph globals"),
            size: globals_stride * MAX_VIEWS as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let globals_size = std::num::NonZeroU64::new(size_of::<Globals>() as u64);
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("graph globals"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: globals_size,
                },
                count: None,
            }],
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("graph globals"),
            layout: &bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &globals,
                    offset: 0,
                    size: globals_size,
                }),
            }],
        });
        let jelly_bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("jelly lobes"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: std::num::NonZeroU64::new(size_of::<JellyLobeGpu>() as u64),
                },
                count: None,
            }],
        });
        let jelly_lobes = StorageBuffer::new(device, "jelly lobe storage");
        let jelly_bind_group = Self::make_jelly_bind_group(device, &jelly_bind_group_layout, &jelly_lobes.buffer);
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("graph"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let jelly_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("jelly pools"),
            bind_group_layouts: &[Some(&bind_group_layout), Some(&jelly_bind_group_layout)],
            immediate_size: 0,
        });
        let pipelines =
            Pipelines::build(device, &pipeline_layout, &jelly_pipeline_layout, format, include_str!("shaders.wgsl"));

        Self {
            pipelines,
            #[cfg(debug_assertions)]
            pipeline_layout,
            #[cfg(debug_assertions)]
            jelly_pipeline_layout,
            #[cfg(debug_assertions)]
            format,
            #[cfg(debug_assertions)]
            shader_watch: ShaderWatch::new(),
            globals,
            globals_stride,
            bind_group,
            jelly_bind_group_layout,
            jelly_bind_group,
            jelly_clusters: Instances::new(device, "jelly cluster instances"),
            jelly_lobes,
            jelly_view_ranges: std::array::from_fn(|_| 0..0),
            nodes: Instances::new(device, "node instances"),
            solid: 0,
            base_edges: Instances::new(device, "base edge instances"),
            focus_edges: Instances::new(device, "focus edge instances"),
        }
    }

    fn make_jelly_bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        buffer: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("jelly lobes"),
            layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: buffer.as_entire_binding() }],
        })
    }

    /// In debug builds, polls `src/renderer/shaders.wgsl` and hot-reloads the GPU pipelines
    /// live when saved. Returns `true` if the pipelines were swapped.
    #[cfg(debug_assertions)]
    pub fn check_hot_reload(&mut self, device: &wgpu::Device) -> bool {
        let now = Instant::now();
        if now < self.shader_watch.next_check {
            return false;
        }
        self.shader_watch.next_check = now + ShaderWatch::INTERVAL;
        let Ok(modified) = std::fs::metadata(&self.shader_watch.path).and_then(|m| m.modified()) else {
            return false;
        };
        if self.shader_watch.modified == Some(modified) {
            return false;
        }
        let Ok(source) = std::fs::read_to_string(&self.shader_watch.path) else {
            return false;
        };
        self.shader_watch.modified = Some(modified);

        // Compile under a validation error scope so a WGSL typo logs cleanly without crashing.
        let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let next = Pipelines::build(device, &self.pipeline_layout, &self.jelly_pipeline_layout, self.format, &source);
        match pollster::block_on(guard.pop()) {
            None => {
                self.pipelines = next;
                eprintln!("[hot-reload] reloaded shaders.wgsl");
                true
            }
            Some(err) => {
                eprintln!("[hot-reload] shader error (keeping previous pipeline): {err}");
                false
            }
        }
    }

    #[cfg(debug_assertions)]
    pub fn next_reload_check(&self) -> Instant {
        self.shader_watch.next_check
    }

    /// Uploads projected per-view cluster jelly pools and their packed metaball lobes.
    pub fn set_jelly_views(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        clusters: &[JellyClusterInstance],
        lobes: &[JellyLobeGpu],
        view_ranges: &[std::ops::Range<u32>],
    ) {
        self.jelly_clusters.upload(device, queue, "jelly cluster instances", clusters);
        if self.jelly_lobes.upload(device, queue, "jelly lobe storage", lobes) {
            self.jelly_bind_group =
                Self::make_jelly_bind_group(device, &self.jelly_bind_group_layout, &self.jelly_lobes.buffer);
        }
        for (i, slot) in self.jelly_view_ranges.iter_mut().enumerate() {
            *slot = view_ranges.get(i).cloned().unwrap_or(0..0);
        }
    }

    /// Disables jelly pool drawing for the current frame with zero GPU buffer uploads.
    pub fn clear_jelly(&mut self) {
        for slot in &mut self.jelly_view_ranges {
            *slot = 0..0;
        }
    }

    /// Uploads the base edge buffer (only when links, colors, or static filters change).
    pub fn set_base_edges(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, edges: &[EdgeInstance]) {
        self.base_edges.upload(device, queue, "base edge instances", edges);
    }

    /// Uploads the interactive scene layers: `nodes` (leading `solid` lit) and the tiny `focus_edges` overlay.
    pub fn set_interactive(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        nodes: &[NodeInstance],
        solid: u32,
        focus_edges: &[EdgeInstance],
    ) {
        self.nodes.upload(device, queue, "node instances", nodes);
        self.solid = solid.min(self.nodes.count);
        self.focus_edges.upload(device, queue, "focus edge instances", focus_edges);
    }

    /// Uploads one camera per view; views past [`MAX_VIEWS`] are dropped.
    pub fn set_views(&self, queue: &wgpu::Queue, views: &[Globals]) {
        for (i, globals) in views.iter().take(MAX_VIEWS).enumerate() {
            queue.write_buffer(&self.globals, i as u64 * self.globals_stride, bytemuck::bytes_of(globals));
        }
    }

    /// Draws the backdrop, optional translucent cluster jelly pools, then the 3D brain cleanly on top.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, view: usize, is_light: bool) {
        let view_idx = view.min(MAX_VIEWS - 1);
        let offset = (view_idx as u64 * self.globals_stride) as u32;
        pass.set_bind_group(0, &self.bind_group, &[offset]);

        pass.set_pipeline(&self.pipelines.bg);
        pass.draw(0..3, 0..1);

        let jelly_range = self.jelly_view_ranges[view_idx].clone();
        if !jelly_range.is_empty() {
            pass.set_pipeline(&self.pipelines.jelly);
            pass.set_bind_group(1, &self.jelly_bind_group, &[]);
            pass.set_vertex_buffer(0, self.jelly_clusters.buffer.slice(..));
            pass.draw(0..6, jelly_range);
        }

        let halo = if is_light { &self.pipelines.halo_light } else { &self.pipelines.halo_dark };
        let nodes = (&self.nodes.buffer, 0..self.solid, self.solid..self.nodes.count);
        let steps = [
            (&self.pipelines.core, nodes.0, nodes.1.clone()),
            (&self.pipelines.edge, &self.base_edges.buffer, 0..self.base_edges.count),
            (&self.pipelines.edge, &self.focus_edges.buffer, 0..self.focus_edges.count),
            (&self.pipelines.ghost, nodes.0, nodes.2),
            (halo, nodes.0, nodes.1),
        ];
        for (pipeline, buffer, instances) in steps {
            if !instances.is_empty() {
                pass.set_pipeline(pipeline);
                pass.set_vertex_buffer(0, buffer.slice(..));
                pass.draw(0..6, instances);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wgsl_shaders_and_pipelines_compile() {
        let instance = wgpu::Instance::default();
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())) else {
            return;
        };
        let (device, _queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).unwrap();
        let _renderer = GraphRenderer::new(&device, wgpu::TextureFormat::Bgra8Unorm);
    }

    #[test]
    fn jelly_pipeline_renders_visible_finite_pixels_on_gpu() {
        let instance = wgpu::Instance::default();
        let Ok(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default())) else {
            return;
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).unwrap();
        let format = wgpu::TextureFormat::Rgba8Unorm;
        let mut renderer = GraphRenderer::new(&device, format);

        let size = 64u32;
        let color_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("jelly test target"),
            size: wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let color_view = color_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let depth = depth_view(&device, size, size);

        let globals = Globals {
            view_proj: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
            screen: [size as f32, size as f32, 1.0, 64.0],
            params: [2.0, 26.0, 10.0, 100.0],
            bg_time: [0.04, 0.05, 0.08, 1.2],
            teal_pulse: [0.3, 0.85, 0.8, 0.0],
            amber_light: [0.9, 0.7, 0.3, 0.0],
            atmosphere: [0.0, 0.0, 0.0, 0.0],
            focus_anim: [1.0, 0.0, 0.0, 0.0],
        };
        renderer.set_views(&queue, &[globals]);

        let lobes = [
            JellyLobeGpu { data: [28.0, 32.0, 1.0 / 20.0, 1.0] },
            JellyLobeGpu { data: [36.0, 32.0, 1.0 / 20.0, 1.0] },
        ];
        let clusters = [JellyClusterInstance {
            bounds_px: [0.0, 0.0, size as f32, size as f32],
            color: [0.20, 0.88, 0.84, 1.0],
            meta: [0.0, 2.0, 12.0, 20.0],
            style: [0.0, 0.0, 0.0, 0.0],
        }];
        renderer.set_jelly_views(&device, &queue, &clusters, &lobes, std::slice::from_ref(&(0..1)));

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("jelly test") });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("jelly test pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &color_view,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                    depth_slice: None,
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Discard }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            renderer.draw(&mut pass, 0, false);
        }

        let bytes_per_row = 256u32; // aligned to COPY_BYTES_PER_ROW_ALIGNMENT
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("jelly readback"),
            size: u64::from(bytes_per_row * size),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            color_tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bytes_per_row), rows_per_image: Some(size) },
            },
            wgpu::Extent3d { width: size, height: size, depth_or_array_layers: 1 },
        );
        queue.submit([encoder.finish()]);

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv().unwrap().unwrap();
        let data = slice.get_mapped_range();
        let px = |x: u32, y: u32| -> [u8; 4] {
            let off = (y * bytes_per_row + x * 4) as usize;
            [data[off], data[off + 1], data[off + 2], data[off + 3]]
        };
        let corner = px(2, 2);
        let center = px(32, 32);
        let rim = (12..32).map(|x| px(x, 32)[1]).max().unwrap();
        assert!(center[1] > corner[1] + 10, "jelly interior must tint visibly: center={center:?} corner={corner:?}");
        assert!(rim > center[1] + 20, "jelly meniscus rim must glow brighter than center: rim={rim} center={center:?}");
    }

    #[cfg(windows)]
    #[test]
    fn dxgi_surface_can_suspend_and_resume_on_layered_child_hwnd() {
        use std::ffi::c_void;
        use std::num::NonZeroIsize;
        use winit::raw_window_handle::{
            RawDisplayHandle, RawWindowHandle, Win32WindowHandle, WindowsDisplayHandle,
        };
        use windows::Win32::Foundation::{COLORREF, HWND};
        use windows::Win32::System::LibraryLoader::GetModuleHandleW;
        use windows::Win32::UI::WindowsAndMessaging::{
            CreateWindowExW, DestroyWindow, GWL_EXSTYLE, GWL_STYLE, LWA_ALPHA,
            SetLayeredWindowAttributes, SetParent, SetWindowLongPtrW, WS_CHILD, WS_CLIPSIBLINGS,
            WS_EX_LAYERED, WS_EX_NOACTIVATE, WS_EX_TOOLWINDOW, WS_OVERLAPPEDWINDOW,
        };
        use windows::core::w;

        let hinst = unsafe { GetModuleHandleW(None) }.expect("module handle");
        let parent = unsafe {
            CreateWindowExW(
                WS_EX_TOOLWINDOW,
                w!("STATIC"),
                w!("chat-brain-parent"),
                WS_OVERLAPPEDWINDOW,
                0,
                0,
                256,
                256,
                None,
                None,
                Some(hinst.into()),
                None,
            )
        }
        .expect("create parent");
        let child = unsafe {
            CreateWindowExW(
                WS_EX_TOOLWINDOW,
                w!("STATIC"),
                w!("chat-brain-child"),
                WS_OVERLAPPEDWINDOW,
                0,
                0,
                256,
                256,
                None,
                None,
                Some(hinst.into()),
                None,
            )
        }
        .expect("create child");
        // Mirror `wallpaper::windows::Wallpaper::attach` (reparent + WS_EX_LAYERED).
        unsafe {
            SetWindowLongPtrW(child, GWL_STYLE, (WS_CHILD | WS_CLIPSIBLINGS).0 as i32 as isize);
            SetWindowLongPtrW(
                child,
                GWL_EXSTYLE,
                (WS_EX_LAYERED | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW).0 as i32 as isize,
            );
            let _ = SetParent(child, Some(parent));
            let _ = SetLayeredWindowAttributes(child, COLORREF(0), 255, LWA_ALPHA);
        }

        struct Guard(HWND, HWND);
        impl Drop for Guard {
            fn drop(&mut self) {
                unsafe {
                    let _ = DestroyWindow(self.0);
                    let _ = DestroyWindow(self.1);
                }
            }
        }
        let _guard = Guard(child, parent);

        let mut win_handle = Win32WindowHandle::new(NonZeroIsize::new(child.0 as isize).unwrap());
        win_handle.hinstance = NonZeroIsize::new(hinst.0 as *const c_void as isize);
        let raw_window = RawWindowHandle::Win32(win_handle);
        let raw_display = RawDisplayHandle::Windows(WindowsDisplayHandle::new());

        let instance = wgpu::Instance::default();
        let make_surface = || unsafe {
            instance
                .create_surface_unsafe(wgpu::SurfaceTargetUnsafe::RawHandle {
                    raw_display_handle: Some(raw_display),
                    raw_window_handle: raw_window,
                })
                .expect("create surface on layered child hwnd")
        };

        let surface = make_surface();
        let Some(adapter) = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))
        .ok() else {
            return;
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).unwrap();
        let Some(mut config) = surface.get_default_config(&adapter, 256, 256) else {
            return;
        };
        config.present_mode = wgpu::PresentMode::AutoVsync;
        surface.configure(&device, &config);

        // Present initial frame, then drop surface + depth (suspend).
        if let wgpu::CurrentSurfaceTexture::Success(frame) | wgpu::CurrentSurfaceTexture::Suboptimal(frame) =
            surface.get_current_texture()
        {
            let view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());
            let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            let _ = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                    depth_slice: None,
                })],
                ..Default::default()
            });
            queue.submit([enc.finish()]);
            frame.present();
        }
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        drop(surface);
        let _ = device.poll(wgpu::PollType::wait_indefinitely());

        // Resume: recreate swapchain on the exact same layered child HWND and present again.
        let resumed = make_surface();
        resumed.configure(&device, &config);
        match resumed.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame) | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => {
                frame.present();
            }
            // Headless CI runners without a physical monitor can legitimately return Occluded/Timeout.
            wgpu::CurrentSurfaceTexture::Occluded | wgpu::CurrentSurfaceTexture::Timeout => {}
            other => panic!("unexpected surface state after resume: {other:?}"),
        }
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
    }
}
