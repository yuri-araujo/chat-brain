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
    instance: wgpu::Instance,
    pub surface: wgpu::Surface<'static>,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub config: wgpu::SurfaceConfiguration,
    /// Lets near nodes hide what lies behind them; sized like the surface.
    pub depth: wgpu::TextureView,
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
        Ok(Self { instance, surface, device, queue, config, depth, adapter_name })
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
    core: wgpu::RenderPipeline,
    ghost: wgpu::RenderPipeline,
    halo_dark: wgpu::RenderPipeline,
    halo_light: wgpu::RenderPipeline,
    edge: wgpu::RenderPipeline,
}

impl Pipelines {
    fn build(device: &wgpu::Device, layout: &wgpu::PipelineLayout, format: wgpu::TextureFormat, wgsl: &str) -> Self {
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
        let pipeline = |label: &str,
                        vs: &str,
                        fs: &str,
                        stride: usize,
                        attributes: &[wgpu::VertexAttribute],
                        depth_write: bool,
                        compare: wgpu::CompareFunction,
                        blend: wgpu::BlendState| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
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
        use wgpu::CompareFunction::{Less, LessEqual};
        let node_stride = size_of::<NodeInstance>();
        let core = pipeline("node cores", "vs_node_core", "fs_core", node_stride, &node_attributes, true, Less, premul);
        let ghost = pipeline("dim nodes", "vs_node_core", "fs_core", node_stride, &node_attributes, false, Less, premul);
        let halo_dark = pipeline(
            "node halos dark",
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
            "vs_node_halo",
            "fs_halo",
            node_stride,
            &node_attributes,
            false,
            LessEqual,
            premul,
        );
        let edge = pipeline("edges", "vs_edge", "fs_edge", size_of::<EdgeInstance>(), &edge_attributes, false, Less, premul);

        Self { bg, core, ghost, halo_dark, halo_light, edge }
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
    format: wgpu::TextureFormat,
    #[cfg(debug_assertions)]
    shader_watch: ShaderWatch,
    globals: wgpu::Buffer,
    /// Byte distance between view slots, respecting the uniform offset alignment.
    globals_stride: u64,
    bind_group: wgpu::BindGroup,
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
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("graph"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let pipelines = Pipelines::build(device, &pipeline_layout, format, include_str!("shaders.wgsl"));

        Self {
            pipelines,
            #[cfg(debug_assertions)]
            pipeline_layout,
            #[cfg(debug_assertions)]
            format,
            #[cfg(debug_assertions)]
            shader_watch: ShaderWatch::new(),
            globals,
            globals_stride,
            bind_group,
            nodes: Instances::new(device, "node instances"),
            solid: 0,
            base_edges: Instances::new(device, "base edge instances"),
            focus_edges: Instances::new(device, "focus edge instances"),
        }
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
        let next = Pipelines::build(device, &self.pipeline_layout, self.format, &source);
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

    /// Draws the backdrop, then the 3D brain cleanly on top.
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, view: usize, is_light: bool) {
        let offset = (view.min(MAX_VIEWS - 1) as u64 * self.globals_stride) as u32;
        pass.set_bind_group(0, &self.bind_group, &[offset]);

        pass.set_pipeline(&self.pipelines.bg);
        pass.draw(0..3, 0..1);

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
}
