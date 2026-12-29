use crate::metal_atlas::MetalAtlas;
use anyhow::{Context as _, Result};
use block::ConcreteBlock;
use cocoa::{
    base::{NO, YES},
    foundation::{NSSize, NSUInteger},
    quartzcore::AutoresizingMask,
};
use gpui::{
    AtlasTextureId, Bounds, ContentMask, DevicePixels, GpuBackground, PaintSurface, Path, Point,
    PrimitiveBatch, PrimitiveList, ScaledPixels, Scene, Size, SpatialId, point, size,
};
#[cfg(any(test, feature = "bench-support", feature = "test-support"))]
use image::RgbaImage;

use core_foundation::base::TCFType;
use core_video::{
    metal_texture::CVMetalTextureGetTexture, metal_texture_cache::CVMetalTextureCache,
    pixel_buffer::kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
};
use foreign_types::{ForeignType, ForeignTypeRef};
use metal::{
    CAMetalLayer, CommandQueue, MTLGPUFamily, MTLPixelFormat, MTLResourceOptions, NSRange,
};
use objc::{self, msg_send, sel, sel_impl};
use parking_lot::Mutex;

use std::{cell::Cell, ffi::c_void, mem, mem::MaybeUninit, ops::Range, ptr, slice, sync::Arc};

// Exported to metal
pub(crate) type PointF = gpui::Point<f32>;

#[cfg(not(feature = "runtime_shaders"))]
const SHADERS_METALLIB: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/shaders.metallib"));
#[cfg(feature = "runtime_shaders")]
const SHADERS_SOURCE_FILE: &str = include_str!(concat!(env!("OUT_DIR"), "/stitched_shaders.metal"));
// Use 4x MSAA, all devices support it.
// https://developer.apple.com/documentation/metal/mtldevice/1433355-supportstexturesamplecount
const PATH_SAMPLE_COUNT: u32 = 4;
/// Metal requires the offset a buffer is bound at to be 256-byte aligned.
const INSTANCE_BUFFER_ALIGNMENT: usize = 256;
const MAX_INSTANCE_BUFFER_SIZE: usize = 256 * 1024 * 1024;

pub type Context = Arc<Mutex<InstanceBufferPool>>;
pub type Renderer = MetalRenderer;

pub unsafe fn new_renderer(
    context: self::Context,
    _native_window: *mut c_void,
    _native_view: *mut c_void,
    _bounds: gpui::Size<f32>,
    transparent: bool,
) -> Renderer {
    MetalRenderer::new(context, transparent)
}

pub struct InstanceBufferPool {
    buffer_size: usize,
    buffers: Vec<metal::Buffer>,
}

impl Default for InstanceBufferPool {
    fn default() -> Self {
        Self {
            buffer_size: 2 * 1024 * 1024,
            buffers: Vec::new(),
        }
    }
}

pub(crate) struct InstanceBuffer {
    metal_buffer: metal::Buffer,
    size: usize,
}

impl InstanceBufferPool {
    pub(crate) fn reset(&mut self, buffer_size: usize) {
        self.buffer_size = buffer_size;
        self.buffers.clear();
    }

    pub(crate) fn acquire(
        &mut self,
        device: &metal::Device,
        unified_memory: bool,
    ) -> InstanceBuffer {
        let buffer = self.buffers.pop().unwrap_or_else(|| {
            let options = if unified_memory {
                MTLResourceOptions::StorageModeShared
                    // Buffers are write only which can benefit from the combined cache
                    // https://developer.apple.com/documentation/metal/mtlresourceoptions/cpucachemodewritecombined
                    | MTLResourceOptions::CPUCacheModeWriteCombined
            } else {
                MTLResourceOptions::StorageModeManaged
            };

            device.new_buffer(self.buffer_size as u64, options)
        });
        InstanceBuffer {
            metal_buffer: buffer,
            size: self.buffer_size,
        }
    }

    pub(crate) fn release(&mut self, buffer: InstanceBuffer) {
        if buffer.size == self.buffer_size {
            self.buffers.push(buffer.metal_buffer)
        }
    }
}

pub struct MetalRenderer {
    device: metal::Device,
    layer: Option<metal::MetalLayer>,
    is_apple_gpu: bool,
    is_unified_memory: bool,
    presents_with_transaction: bool,
    /// For headless rendering, tracks whether output should be opaque
    opaque: bool,
    command_queue: CommandQueue,
    paths_rasterization_pipeline_state: metal::RenderPipelineState,
    paths_rasterization_transformed_pipeline_state: metal::RenderPipelineState,
    path_sprites_pipeline_state: metal::RenderPipelineState,
    shadows_pipeline_state: metal::RenderPipelineState,
    shadows_transformed_pipeline_state: metal::RenderPipelineState,
    quads_pipeline_state: metal::RenderPipelineState,
    quads_transformed_pipeline_state: metal::RenderPipelineState,
    underlines_pipeline_state: metal::RenderPipelineState,
    underlines_transformed_pipeline_state: metal::RenderPipelineState,
    monochrome_sprites_pipeline_state: metal::RenderPipelineState,
    monochrome_sprites_transformed_pipeline_state: metal::RenderPipelineState,
    polychrome_sprites_pipeline_state: metal::RenderPipelineState,
    polychrome_sprites_transformed_pipeline_state: metal::RenderPipelineState,
    surfaces_pipeline_state: metal::RenderPipelineState,
    surfaces_transformed_pipeline_state: metal::RenderPipelineState,
    masks_pipeline_state: metal::RenderPipelineState,
    masks_transformed_pipeline_state: metal::RenderPipelineState,
    unit_vertices: metal::Buffer,
    #[allow(clippy::arc_with_non_send_sync)]
    instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>,
    sprite_atlas: Arc<MetalAtlas>,
    core_video_texture_cache: core_video::metal_texture_cache::CVMetalTextureCache,
    path_intermediate_texture: Option<metal::Texture>,
    path_intermediate_msaa_texture: Option<metal::Texture>,
    path_sample_count: u32,
    /// One reused offscreen target per mask nesting depth.
    mask_textures: Vec<metal::Texture>,
    /// Offscreen render target reused across `render_scene` calls when
    /// rendering headlessly without reading pixels back.
    #[cfg(any(test, feature = "bench-support", feature = "test-support"))]
    headless_render_target: Option<metal::Texture>,
}

/// GPU records replace CPU-only draw order with the spatial id, preserving
/// the pre-transform instance stride for the ordinary rendering path.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct GpuQuad {
    pub spatial_id: SpatialId,
    pub border_style: gpui::BorderStyle,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub background: GpuBackground,
    pub border_color: gpui::Hsla,
    pub corner_radii: gpui::Corners<ScaledPixels>,
    pub border_widths: gpui::Edges<ScaledPixels>,
}

impl From<&gpui::Quad> for GpuQuad {
    fn from(value: &gpui::Quad) -> Self {
        Self {
            spatial_id: value.spatial_id,
            border_style: value.border_style,
            bounds: value.bounds,
            content_mask: value.content_mask,
            background: GpuBackground::from(&value.background),
            border_color: value.border_color,
            corner_radii: value.corner_radii,
            border_widths: value.border_widths,
        }
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct GpuShadow {
    pub spatial_id: SpatialId,
    pub blur_radius: ScaledPixels,
    pub bounds: Bounds<ScaledPixels>,
    pub corner_radii: gpui::Corners<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: gpui::Hsla,
    pub element_bounds: Bounds<ScaledPixels>,
    pub element_corner_radii: gpui::Corners<ScaledPixels>,
    pub mode: u32,
    pub pad: u32,
}

impl From<&gpui::Shadow> for GpuShadow {
    fn from(value: &gpui::Shadow) -> Self {
        Self {
            spatial_id: value.spatial_id,
            blur_radius: value.blur_radius,
            bounds: value.bounds,
            corner_radii: value.corner_radii,
            content_mask: value.content_mask,
            color: value.color,
            element_bounds: value.element_bounds,
            element_corner_radii: value.element_corner_radii,
            mode: value.mode as u32,
            pad: value.pad,
        }
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct GpuUnderline {
    pub spatial_id: SpatialId,
    pub pad: u32,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: gpui::Hsla,
    pub thickness: ScaledPixels,
    pub wavy: gpui::PaddedBool32,
}

impl From<&gpui::Underline> for GpuUnderline {
    fn from(value: &gpui::Underline) -> Self {
        Self {
            spatial_id: value.spatial_id,
            pad: value.pad,
            bounds: value.bounds,
            content_mask: value.content_mask,
            color: value.color,
            thickness: value.thickness,
            wavy: value.wavy,
        }
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct GpuMonochromeSprite {
    pub spatial_id: SpatialId,
    pub pad: u32,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: gpui::Hsla,
    pub tile: gpui::AtlasTile,
    pub transformation: gpui::TransformationMatrix,
}

impl From<&gpui::MonochromeSprite> for GpuMonochromeSprite {
    fn from(value: &gpui::MonochromeSprite) -> Self {
        Self {
            spatial_id: value.spatial_id,
            pad: value.pad,
            bounds: value.bounds,
            content_mask: value.content_mask,
            color: value.color,
            tile: value.tile,
            transformation: value.transformation,
        }
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct GpuPolychromeSprite {
    pub spatial_id: SpatialId,
    pub pad: u32,
    pub grayscale: gpui::PaddedBool32,
    pub opacity: f32,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub corner_radii: gpui::Corners<ScaledPixels>,
    pub tile: gpui::AtlasTile,
}

impl From<&gpui::PolychromeSprite> for GpuPolychromeSprite {
    fn from(value: &gpui::PolychromeSprite) -> Self {
        Self {
            spatial_id: value.spatial_id,
            pad: value.pad,
            grayscale: value.grayscale,
            opacity: value.opacity,
            bounds: value.bounds,
            content_mask: value.content_mask,
            corner_radii: value.corner_radii,
            tile: value.tile,
        }
    }
}

/// One mask group composite: a quad that samples the group's offscreen picture
/// and multiplies it by the mask gradient's alpha.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct GpuMask {
    pub spatial_id: SpatialId,
    pub pad: u32,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub background: GpuBackground,
}

impl From<&gpui::MaskMeta> for GpuMask {
    fn from(value: &gpui::MaskMeta) -> Self {
        Self {
            spatial_id: value.spatial_id,
            pad: 0,
            bounds: value.bounds,
            content_mask: value.content_mask,
            background: GpuBackground::from(&value.background),
        }
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct PathRasterizationVertex {
    pub xy_position: Point<ScaledPixels>,
    pub st_position: Point<f32>,
    pub color: GpuBackground,
    pub bounds: Bounds<ScaledPixels>,
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct TransformedPathRasterizationVertex {
    pub path_vertex: PathRasterizationVertex,
    pub spatial_id: SpatialId,
    pub pad: u32,
}

// Shader ABI: ordinary records retain upstream GPUI's original stride.
const _: [(); 160] = [(); mem::size_of::<GpuQuad>()];
const _: [(); 112] = [(); mem::size_of::<GpuShadow>()];
const _: [(); 104] = [(); mem::size_of::<PathRasterizationVertex>()];
const _: [(); 112] = [(); mem::size_of::<TransformedPathRasterizationVertex>()];
const _: [(); 64] = [(); mem::size_of::<GpuUnderline>()];
const _: [(); 112] = [(); mem::size_of::<GpuMonochromeSprite>()];
const _: [(); 96] = [(); mem::size_of::<GpuPolychromeSprite>()];
const _: [(); 112] = [(); mem::size_of::<GpuMask>()];

impl MetalRenderer {
    /// Creates a new MetalRenderer with a CAMetalLayer for window-based rendering.
    pub fn new(instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>, transparent: bool) -> Self {
        let device = Self::create_device();

        let layer = metal::MetalLayer::new();
        layer.set_device(&device);
        layer.set_pixel_format(MTLPixelFormat::BGRA8Unorm);
        // Support direct-to-display rendering if the window is not transparent
        // https://developer.apple.com/documentation/metal/managing-your-game-window-for-metal-in-macos
        layer.set_opaque(!transparent);
        layer.set_maximum_drawable_count(3);
        // Allow texture reading for visual tests (captures screenshots without ScreenCaptureKit)
        #[cfg(any(test, feature = "test-support"))]
        layer.set_framebuffer_only(false);
        unsafe {
            let _: () = msg_send![&*layer, setAllowsNextDrawableTimeout: NO];
            let _: () = msg_send![&*layer, setNeedsDisplayOnBoundsChange: YES];
            let _: () = msg_send![
                &*layer,
                setAutoresizingMask: AutoresizingMask::WIDTH_SIZABLE
                    | AutoresizingMask::HEIGHT_SIZABLE
            ];
        }

        Self::new_internal(device, Some(layer), !transparent, instance_buffer_pool)
    }

    /// Creates a new headless MetalRenderer for offscreen rendering without a window.
    ///
    /// This renderer can render scenes to images without requiring a CAMetalLayer,
    /// window, or AppKit. Use `render_scene_to_image()` to render scenes.
    #[cfg(any(test, feature = "bench-support", feature = "test-support"))]
    pub fn new_headless(instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>) -> Self {
        let device = Self::create_device();
        Self::new_internal(device, None, true, instance_buffer_pool)
    }

    fn create_device() -> metal::Device {
        // Prefer low‐power integrated GPUs on Intel Mac. On Apple
        // Silicon, there is only ever one GPU, so this is equivalent to
        // `metal::Device::system_default()`.
        if let Some(d) = metal::Device::all()
            .into_iter()
            .min_by_key(|d| (d.is_removable(), !d.is_low_power()))
        {
            d
        } else {
            // For some reason `all()` can return an empty list, see https://github.com/zed-industries/zed/issues/37689
            // In that case, we fall back to the system default device.
            log::error!(
                "Unable to enumerate Metal devices; attempting to use system default device"
            );
            metal::Device::system_default().unwrap_or_else(|| {
                log::error!("unable to access a compatible graphics device");
                std::process::exit(1);
            })
        }
    }

    fn new_internal(
        device: metal::Device,
        layer: Option<metal::MetalLayer>,
        opaque: bool,
        instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>,
    ) -> Self {
        #[cfg(feature = "runtime_shaders")]
        let library = device
            .new_library_with_source(&SHADERS_SOURCE_FILE, &metal::CompileOptions::new())
            .expect("error building metal library");
        #[cfg(not(feature = "runtime_shaders"))]
        let library = device
            .new_library_with_data(SHADERS_METALLIB)
            .expect("error building metal library");

        fn to_float2_bits(point: PointF) -> u64 {
            let mut output = point.y.to_bits() as u64;
            output <<= 32;
            output |= point.x.to_bits() as u64;
            output
        }

        // Shared memory can be used only if CPU and GPU share the same memory space.
        // https://developer.apple.com/documentation/metal/setting-resource-storage-modes
        let is_unified_memory = device.has_unified_memory();
        // Apple GPU families support memoryless textures, which can significantly reduce
        // memory usage by keeping render targets in on-chip tile memory instead of
        // allocating backing store in system memory.
        // https://developer.apple.com/documentation/metal/mtlgpufamily
        let is_apple_gpu = device.supports_family(MTLGPUFamily::Apple1);

        let unit_vertices = [
            to_float2_bits(point(0., 0.)),
            to_float2_bits(point(1., 0.)),
            to_float2_bits(point(0., 1.)),
            to_float2_bits(point(0., 1.)),
            to_float2_bits(point(1., 0.)),
            to_float2_bits(point(1., 1.)),
        ];
        let unit_vertices = device.new_buffer_with_data(
            unit_vertices.as_ptr() as *const c_void,
            mem::size_of_val(&unit_vertices) as u64,
            if is_unified_memory {
                MTLResourceOptions::StorageModeShared
                    | MTLResourceOptions::CPUCacheModeWriteCombined
            } else {
                MTLResourceOptions::StorageModeManaged
            },
        );

        let paths_rasterization_pipeline_state = build_path_rasterization_pipeline_state(
            &device,
            &library,
            "paths_rasterization",
            "path_rasterization_vertex",
            "path_rasterization_fragment",
            MTLPixelFormat::BGRA8Unorm,
            PATH_SAMPLE_COUNT,
        );
        let paths_rasterization_transformed_pipeline_state =
            build_path_rasterization_pipeline_state(
                &device,
                &library,
                "paths_rasterization_transformed",
                "path_rasterization_vertex_transformed",
                "path_rasterization_fragment_transformed",
                MTLPixelFormat::BGRA8Unorm,
                PATH_SAMPLE_COUNT,
            );
        let path_sprites_pipeline_state = build_premultiplied_pipeline_state(
            &device,
            &library,
            "path_sprites",
            "path_sprite_vertex",
            "path_sprite_fragment",
            MTLPixelFormat::BGRA8Unorm,
        );
        let shadows_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "shadows",
            "shadow_vertex",
            "shadow_fragment",
            MTLPixelFormat::BGRA8Unorm,
        );
        let shadows_transformed_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "shadows_transformed",
            "shadow_vertex_transformed",
            "shadow_fragment_transformed",
            MTLPixelFormat::BGRA8Unorm,
        );
        let quads_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "quads",
            "quad_vertex",
            "quad_fragment",
            MTLPixelFormat::BGRA8Unorm,
        );
        let quads_transformed_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "quads_transformed",
            "quad_vertex_transformed",
            "quad_fragment_transformed",
            MTLPixelFormat::BGRA8Unorm,
        );
        let underlines_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "underlines",
            "underline_vertex",
            "underline_fragment",
            MTLPixelFormat::BGRA8Unorm,
        );
        let underlines_transformed_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "underlines_transformed",
            "underline_vertex_transformed",
            "underline_fragment_transformed",
            MTLPixelFormat::BGRA8Unorm,
        );
        let monochrome_sprites_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "monochrome_sprites",
            "monochrome_sprite_vertex",
            "monochrome_sprite_fragment",
            MTLPixelFormat::BGRA8Unorm,
        );
        let monochrome_sprites_transformed_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "monochrome_sprites_transformed",
            "monochrome_sprite_vertex_transformed",
            "monochrome_sprite_fragment_transformed",
            MTLPixelFormat::BGRA8Unorm,
        );
        let polychrome_sprites_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "polychrome_sprites",
            "polychrome_sprite_vertex",
            "polychrome_sprite_fragment",
            MTLPixelFormat::BGRA8Unorm,
        );
        let polychrome_sprites_transformed_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "polychrome_sprites_transformed",
            "polychrome_sprite_vertex_transformed",
            "polychrome_sprite_fragment_transformed",
            MTLPixelFormat::BGRA8Unorm,
        );
        let surfaces_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "surfaces",
            "surface_vertex",
            "surface_fragment",
            MTLPixelFormat::BGRA8Unorm,
        );
        let surfaces_transformed_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "surfaces_transformed",
            "surface_vertex_transformed",
            "surface_fragment_transformed",
            MTLPixelFormat::BGRA8Unorm,
        );

        let masks_pipeline_state = build_premultiplied_pipeline_state(
            &device,
            &library,
            "masks",
            "mask_vertex",
            "mask_fragment",
            MTLPixelFormat::BGRA8Unorm,
        );
        let masks_transformed_pipeline_state = build_premultiplied_pipeline_state(
            &device,
            &library,
            "masks_transformed",
            "mask_vertex_transformed",
            "mask_fragment_transformed",
            MTLPixelFormat::BGRA8Unorm,
        );

        let command_queue = device.new_command_queue();
        let sprite_atlas = Arc::new(MetalAtlas::new(device.clone(), is_apple_gpu));
        let core_video_texture_cache =
            CVMetalTextureCache::new(None, device.clone(), None).unwrap();

        Self {
            device,
            layer,
            presents_with_transaction: false,
            is_apple_gpu,
            is_unified_memory,
            opaque,
            command_queue,
            paths_rasterization_pipeline_state,
            paths_rasterization_transformed_pipeline_state,
            path_sprites_pipeline_state,
            shadows_pipeline_state,
            shadows_transformed_pipeline_state,
            quads_pipeline_state,
            quads_transformed_pipeline_state,
            underlines_pipeline_state,
            underlines_transformed_pipeline_state,
            monochrome_sprites_pipeline_state,
            monochrome_sprites_transformed_pipeline_state,
            polychrome_sprites_pipeline_state,
            polychrome_sprites_transformed_pipeline_state,
            surfaces_pipeline_state,
            surfaces_transformed_pipeline_state,
            masks_pipeline_state,
            masks_transformed_pipeline_state,
            unit_vertices,
            instance_buffer_pool,
            sprite_atlas,
            core_video_texture_cache,
            path_intermediate_texture: None,
            path_intermediate_msaa_texture: None,
            path_sample_count: PATH_SAMPLE_COUNT,
            mask_textures: Vec::new(),
            #[cfg(any(test, feature = "bench-support", feature = "test-support"))]
            headless_render_target: None,
        }
    }

    pub fn layer(&self) -> Option<&metal::MetalLayerRef> {
        self.layer.as_ref().map(|l| l.as_ref())
    }

    pub fn layer_ptr(&self) -> *mut CAMetalLayer {
        self.layer
            .as_ref()
            .map(|l| l.as_ptr())
            .unwrap_or(ptr::null_mut())
    }

    pub fn sprite_atlas(&self) -> &Arc<MetalAtlas> {
        &self.sprite_atlas
    }

    pub fn set_presents_with_transaction(&mut self, presents_with_transaction: bool) {
        self.presents_with_transaction = presents_with_transaction;
        if let Some(layer) = &self.layer {
            layer.set_presents_with_transaction(presents_with_transaction);
        }
    }

    pub fn update_drawable_size(&mut self, size: Size<DevicePixels>) {
        if let Some(layer) = &self.layer {
            let ns_size = NSSize {
                width: size.width.0 as f64,
                height: size.height.0 as f64,
            };
            unsafe {
                let _: () = msg_send![
                    layer.as_ref(),
                    setDrawableSize: ns_size
                ];
            }
        }
        self.update_intermediate_textures(size);
    }

    fn ensure_mask_texture(&mut self, depth: usize, size: Size<DevicePixels>) -> metal::Texture {
        while self.mask_textures.len() <= depth {
            let descriptor = metal::TextureDescriptor::new();
            descriptor.set_width(size.width.0 as u64);
            descriptor.set_height(size.height.0 as u64);
            descriptor.set_pixel_format(MTLPixelFormat::BGRA8Unorm);
            descriptor.set_storage_mode(metal::MTLStorageMode::Private);
            descriptor.set_usage(
                metal::MTLTextureUsage::RenderTarget | metal::MTLTextureUsage::ShaderRead,
            );
            self.mask_textures
                .push(self.device.new_texture(&descriptor));
        }
        self.mask_textures[depth].clone()
    }

    fn update_intermediate_textures(&mut self, size: Size<DevicePixels>) {
        self.mask_textures.clear();
        // We are uncertain when this happens, but sometimes size can be 0 here. Most likely before
        // the layout pass on window creation. Zero-sized texture creation causes SIGABRT.
        // https://github.com/zed-industries/zed/issues/36229
        if size.width.0 <= 0 || size.height.0 <= 0 {
            self.path_intermediate_texture = None;
            self.path_intermediate_msaa_texture = None;
            return;
        }

        let texture_descriptor = metal::TextureDescriptor::new();
        texture_descriptor.set_width(size.width.0 as u64);
        texture_descriptor.set_height(size.height.0 as u64);
        texture_descriptor.set_pixel_format(metal::MTLPixelFormat::BGRA8Unorm);
        texture_descriptor.set_storage_mode(metal::MTLStorageMode::Private);
        texture_descriptor
            .set_usage(metal::MTLTextureUsage::RenderTarget | metal::MTLTextureUsage::ShaderRead);
        self.path_intermediate_texture = Some(self.device.new_texture(&texture_descriptor));

        if self.path_sample_count > 1 {
            // https://developer.apple.com/documentation/metal/choosing-a-resource-storage-mode-for-apple-gpus
            // Rendering MSAA textures are done in a single pass, so we can use memory-less storage on Apple Silicon
            let storage_mode = if self.is_apple_gpu {
                metal::MTLStorageMode::Memoryless
            } else {
                metal::MTLStorageMode::Private
            };

            let msaa_descriptor = texture_descriptor;
            msaa_descriptor.set_texture_type(metal::MTLTextureType::D2Multisample);
            msaa_descriptor.set_storage_mode(storage_mode);
            msaa_descriptor.set_sample_count(self.path_sample_count as _);
            self.path_intermediate_msaa_texture = Some(self.device.new_texture(&msaa_descriptor));
        } else {
            self.path_intermediate_msaa_texture = None;
        }
    }

    pub fn update_transparency(&mut self, transparent: bool) {
        self.opaque = !transparent;
        if let Some(layer) = &self.layer {
            layer.set_opaque(!transparent);
        }
    }

    pub fn destroy(&self) {
        // nothing to do
    }

    pub fn draw(&mut self, scene: &Scene) {
        let layer = match &self.layer {
            Some(l) => l.clone(),
            None => {
                log::error!(
                    "draw() called on headless renderer - use render_scene_to_image() instead"
                );
                return;
            }
        };
        let viewport_size = layer.drawable_size();
        let viewport_size: Size<DevicePixels> = size(
            (viewport_size.width.ceil() as i32).into(),
            (viewport_size.height.ceil() as i32).into(),
        );
        let drawable = if let Some(drawable) = layer.next_drawable() {
            drawable
        } else {
            log::error!(
                "failed to retrieve next drawable, drawable size: {:?}",
                viewport_size
            );
            return;
        };

        let command_buffer = match self.render_frame(scene, drawable.texture(), viewport_size) {
            Ok(command_buffer) => command_buffer,
            Err(error) => {
                log::error!("failed to render: {error:#}");
                return;
            }
        };

        if self.presents_with_transaction {
            command_buffer.commit();
            command_buffer.wait_until_scheduled();
            drawable.present();
        } else {
            command_buffer.present_drawable(drawable);
            command_buffer.commit();
        }
    }

    fn render_frame(
        &mut self,
        scene: &Scene,
        texture: &metal::TextureRef,
        viewport_size: Size<DevicePixels>,
    ) -> Result<metal::CommandBuffer> {
        let mut writer = InstanceBufferWriter::new(
            &self.device,
            &self.instance_buffer_pool,
            self.is_unified_memory,
        );
        let command_buffer =
            self.draw_primitives_to_texture(scene, &mut writer, texture, viewport_size)?;

        let instance_buffer_pool = self.instance_buffer_pool.clone();
        let instance_buffer = Cell::new(Some(writer.finish()));
        let block = ConcreteBlock::new(move |_| {
            if let Some(instance_buffer) = instance_buffer.take() {
                instance_buffer_pool.lock().release(instance_buffer);
            }
        });
        let block = block.copy();
        command_buffer.add_completed_handler(&block);

        Ok(command_buffer)
    }

    /// Renders the scene to a texture and returns the pixel data as an RGBA image.
    /// This does not present the frame to screen - useful for visual testing
    /// where we want to capture what would be rendered without displaying it.
    ///
    /// Note: This requires a layer-backed renderer. For headless rendering,
    /// use `render_scene_to_image()` instead.
    #[cfg(any(test, feature = "test-support"))]
    pub fn render_to_image(&mut self, scene: &Scene) -> Result<RgbaImage> {
        let layer = self
            .layer
            .clone()
            .ok_or_else(|| anyhow::anyhow!("render_to_image requires a layer-backed renderer"))?;
        let viewport_size = layer.drawable_size();
        let viewport_size: Size<DevicePixels> = size(
            (viewport_size.width.ceil() as i32).into(),
            (viewport_size.height.ceil() as i32).into(),
        );
        let drawable = layer
            .next_drawable()
            .ok_or_else(|| anyhow::anyhow!("Failed to get drawable for render_to_image"))?;

        let command_buffer = self.render_frame(scene, drawable.texture(), viewport_size)?;

        // Commit and wait for completion without presenting
        command_buffer.commit();
        command_buffer.wait_until_completed();

        read_texture_to_image(drawable.texture())
    }

    /// Renders a scene to an image without requiring a window or CAMetalLayer.
    ///
    /// This is the primary method for headless rendering. It creates an offscreen
    /// texture, renders the scene to it, and returns the pixel data as an RGBA image.
    #[cfg(any(test, feature = "bench-support", feature = "test-support"))]
    pub fn render_scene_to_image(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
    ) -> Result<RgbaImage> {
        if size.width.0 <= 0 || size.height.0 <= 0 {
            anyhow::bail!("Invalid size for render_scene_to_image: {:?}", size);
        }

        // Update path intermediate textures for this size
        self.update_intermediate_textures(size);

        // Create an offscreen texture as render target
        let texture_descriptor = metal::TextureDescriptor::new();
        texture_descriptor.set_width(size.width.0 as u64);
        texture_descriptor.set_height(size.height.0 as u64);
        texture_descriptor.set_pixel_format(MTLPixelFormat::BGRA8Unorm);
        texture_descriptor
            .set_usage(metal::MTLTextureUsage::RenderTarget | metal::MTLTextureUsage::ShaderRead);
        texture_descriptor.set_storage_mode(metal::MTLStorageMode::Managed);
        let target_texture = self.device.new_texture(&texture_descriptor);

        let command_buffer = self.render_frame(scene, &target_texture, size)?;

        // On discrete GPUs (non-unified memory), Managed textures require an
        // explicit blit synchronize before the CPU can read back the rendered
        // data. Without this, get_bytes returns stale zeros.
        if !self.is_unified_memory {
            let blit = command_buffer.new_blit_command_encoder();
            blit.synchronize_resource(&target_texture);
            blit.end_encoding();
        }

        // Commit and wait for completion
        command_buffer.commit();
        command_buffer.wait_until_completed();

        read_texture_to_image(&target_texture)
    }

    /// Renders a scene to a reused offscreen texture without reading pixels
    /// back or blocking on GPU completion.
    ///
    /// This mirrors the CPU cost of presenting a frame to a window (scene
    /// encoding, instance buffer writes, command submission) and is used by
    /// headless benchmark rendering, where the produced pixels are never
    /// inspected.
    #[cfg(any(test, feature = "bench-support", feature = "test-support"))]
    pub fn render_scene(&mut self, scene: &Scene, size: Size<DevicePixels>) -> Result<()> {
        if size.width.0 <= 0 || size.height.0 <= 0 {
            anyhow::bail!("Invalid size for render_scene: {:?}", size);
        }

        self.update_intermediate_textures(size);

        let needs_new_target = self.headless_render_target.as_ref().is_none_or(|texture| {
            texture.width() != size.width.0 as u64 || texture.height() != size.height.0 as u64
        });
        if needs_new_target {
            let texture_descriptor = metal::TextureDescriptor::new();
            texture_descriptor.set_width(size.width.0 as u64);
            texture_descriptor.set_height(size.height.0 as u64);
            texture_descriptor.set_pixel_format(MTLPixelFormat::BGRA8Unorm);
            texture_descriptor.set_usage(
                metal::MTLTextureUsage::RenderTarget | metal::MTLTextureUsage::ShaderRead,
            );
            texture_descriptor.set_storage_mode(metal::MTLStorageMode::Private);
            self.headless_render_target = Some(self.device.new_texture(&texture_descriptor));
        }
        let target_texture = self
            .headless_render_target
            .clone()
            .expect("just ensured the render target exists");

        let command_buffer = self.render_frame(scene, &target_texture, size)?;

        // Commit without waiting, mirroring presentation to a real window where
        // the CPU doesn't block on the GPU.
        command_buffer.commit();
        Ok(())
    }

    /// Draws a list, and before each of its masks the list inside that mask, into
    /// the offscreen picture for its `depth`.
    #[allow(clippy::too_many_arguments)]
    fn encode_list(
        &mut self,
        command_buffer: &metal::CommandBufferRef,
        scene: &Scene,
        list: &PrimitiveList,
        writer: &mut InstanceBufferWriter,
        target: &metal::TextureRef,
        viewport_size: Size<DevicePixels>,
        spatial: Option<&(InstanceBinding, InstanceBinding)>,
        depth: usize,
        clear_color: metal::MTLClearColor,
        scissor: Option<Bounds<DevicePixels>>,
    ) -> Result<()> {
        let instance_bindings = write_instances(list, writer).with_context(|| {
            format!(
                "scene too large: {} paths, {} shadows, {} quads, {} underlines, {} mono, {} poly, {} surfaces",
                list.paths.len(),
                list.shadows.len(),
                list.quads.len(),
                list.underlines.len(),
                list.monochrome_sprites.len(),
                list.polychrome_sprites.len(),
                list.surfaces.len(),
            )
        })?;
        let mut command_encoder = new_command_encoder_for_texture(
            command_buffer,
            target,
            viewport_size,
            Some(clear_color),
        );
        apply_scissor(command_encoder, scissor);
        for batch in list.batches() {
            let transformed = match &batch {
                PrimitiveBatch::Shadows(range) => {
                    !list.shadows[range.start].spatial_id.is_identity()
                }
                PrimitiveBatch::Quads(range) => !list.quads[range.start].spatial_id.is_identity(),
                PrimitiveBatch::Paths(range) => !list.paths[range.start].spatial_id.is_identity(),
                PrimitiveBatch::Underlines(range) => {
                    !list.underlines[range.start].spatial_id.is_identity()
                }
                PrimitiveBatch::MonochromeSprites { range, .. } => !list.monochrome_sprites
                    [range.start]
                    .spatial_id
                    .is_identity(),
                PrimitiveBatch::PolychromeSprites { range, .. } => !list.polychrome_sprites
                    [range.start]
                    .spatial_id
                    .is_identity(),
                PrimitiveBatch::Surfaces(range) => {
                    !list.surfaces[range.start].spatial_id.is_identity()
                }
                PrimitiveBatch::SubpixelSprites { .. } | PrimitiveBatch::Masks(_) => false,
            };
            if transformed {
                bind_spatial_buffers(
                    command_encoder,
                    spatial.expect("transformed batch requires spatial data"),
                );
            }
            match batch {
                PrimitiveBatch::Shadows(range) => self.draw_shadows(
                    range,
                    transformed,
                    &instance_bindings,
                    viewport_size,
                    command_encoder,
                ),
                PrimitiveBatch::Quads(range) => self.draw_quads(
                    range,
                    transformed,
                    &instance_bindings,
                    viewport_size,
                    command_encoder,
                ),
                PrimitiveBatch::Paths(range) => {
                    let paths = &list.paths[range];
                    command_encoder.end_encoding();

                    let did_draw = self.draw_paths_to_intermediate(
                        paths,
                        writer,
                        viewport_size,
                        command_buffer,
                        spatial,
                    )?;

                    command_encoder = new_command_encoder_for_texture(
                        command_buffer,
                        target,
                        viewport_size,
                        None,
                    );
                    apply_scissor(command_encoder, scissor);

                    if did_draw {
                        if let Err(error) = self.draw_paths_from_intermediate(
                            scene,
                            paths,
                            writer,
                            viewport_size,
                            command_encoder,
                        ) {
                            command_encoder.end_encoding();
                            return Err(error);
                        }
                    }
                }
                PrimitiveBatch::Underlines(range) => self.draw_underlines(
                    range,
                    transformed,
                    &instance_bindings,
                    viewport_size,
                    command_encoder,
                ),
                PrimitiveBatch::MonochromeSprites { texture_id, range } => self
                    .draw_monochrome_sprites(
                        texture_id,
                        range,
                        transformed,
                        &instance_bindings,
                        viewport_size,
                        command_encoder,
                    ),
                PrimitiveBatch::PolychromeSprites { texture_id, range } => self
                    .draw_polychrome_sprites(
                        texture_id,
                        range,
                        transformed,
                        &instance_bindings,
                        viewport_size,
                        command_encoder,
                    ),
                PrimitiveBatch::Surfaces(range) => self.draw_surfaces(
                    &list.surfaces[range.clone()],
                    range.start,
                    transformed,
                    &instance_bindings,
                    viewport_size,
                    command_encoder,
                ),
                PrimitiveBatch::SubpixelSprites { .. } => unreachable!(),
                PrimitiveBatch::Masks(range) => {
                    for group in &list.masks[range] {
                        let Some(group_scissor) = group
                            .meta
                            .scissor_bounds(scene.spatial_matrix(group.meta.spatial_id), viewport_size)
                        else {
                            continue;
                        };
                        let child_scissor = scissor
                            .map_or(group_scissor, |outer| outer.intersect(&group_scissor));
                        if child_scissor.is_empty() {
                            continue;
                        }
                        command_encoder.end_encoding();
                        let picture = self.ensure_mask_texture(depth, viewport_size);
                        self.encode_list(
                            command_buffer,
                            scene,
                            &group.primitives,
                            writer,
                            &picture,
                            viewport_size,
                            spatial,
                            depth + 1,
                            metal::MTLClearColor::new(0., 0., 0., 0.),
                            Some(child_scissor),
                        )?;
                        // Written before the encoder opens, which has to be closed on an error.
                        let mask = writer.write(&[GpuMask::from(&group.meta)])?;
                        command_encoder = new_command_encoder_for_texture(
                            command_buffer,
                            target,
                            viewport_size,
                            None,
                        );
                        apply_scissor(command_encoder, scissor);
                        let transformed = !group.meta.spatial_id.is_identity();
                        if transformed {
                            bind_spatial_buffers(
                                command_encoder,
                                spatial.expect("transformed mask requires spatial data"),
                            );
                        }
                        self.draw_mask(
                            &mask,
                            transformed,
                            &picture,
                            viewport_size,
                            command_encoder,
                        );
                    }
                }
            }
        }

        command_encoder.end_encoding();
        Ok(())
    }

    fn draw_mask(
        &self,
        mask: &InstanceBinding,
        transformed: bool,
        picture: &metal::TextureRef,
        viewport_size: Size<DevicePixels>,
        command_encoder: &metal::RenderCommandEncoderRef,
    ) {
        command_encoder.set_render_pipeline_state(if transformed {
            &self.masks_transformed_pipeline_state
        } else {
            &self.masks_pipeline_state
        });
        command_encoder.set_vertex_buffer(
            MaskInputIndex::Vertices as u64,
            Some(&self.unit_vertices),
            0,
        );
        command_encoder.set_vertex_buffer(
            MaskInputIndex::Masks as u64,
            Some(&mask.buffer),
            mask.offset as u64,
        );
        command_encoder.set_vertex_bytes(
            MaskInputIndex::ViewportSize as u64,
            mem::size_of_val(&viewport_size) as u64,
            &viewport_size as *const Size<DevicePixels> as *const _,
        );
        command_encoder.set_fragment_buffer(
            MaskInputIndex::Masks as u64,
            Some(&mask.buffer),
            mask.offset as u64,
        );
        command_encoder.set_fragment_bytes(
            MaskInputIndex::ViewportSize as u64,
            mem::size_of_val(&viewport_size) as u64,
            &viewport_size as *const Size<DevicePixels> as *const _,
        );
        command_encoder.set_fragment_texture(MaskInputIndex::MaskTexture as u64, Some(picture));
        command_encoder.draw_primitives(metal::MTLPrimitiveType::Triangle, 0, 6);
    }

    fn draw_primitives_to_texture(
        &mut self,
        scene: &Scene,
        writer: &mut InstanceBufferWriter,
        texture: &metal::TextureRef,
        viewport_size: Size<DevicePixels>,
    ) -> Result<metal::CommandBuffer> {
        let command_queue = self.command_queue.clone();
        let command_buffer = command_queue.new_command_buffer();
        let alpha = if self.opaque { 1. } else { 0. };
        let spatial = if scene.spatial_states.is_empty() {
            None
        } else {
            let states = writer.write(&scene.spatial_states)?;
            let fallback_clip = [gpui::TransformedClip::default()];
            let clips = writer.write(if scene.transform_clips.is_empty() {
                &fallback_clip
            } else {
                &scene.transform_clips
            })?;
            Some((states, clips))
        };
        self.encode_list(
            command_buffer,
            scene,
            scene,
            writer,
            texture,
            viewport_size,
            spatial.as_ref(),
            0,
            metal::MTLClearColor::new(0., 0., 0., alpha),
            None,
        )?;
        Ok(command_buffer.to_owned())
    }

    fn draw_paths_to_intermediate(
        &self,
        paths: &[Path<ScaledPixels>],
        writer: &mut InstanceBufferWriter,
        viewport_size: Size<DevicePixels>,
        command_buffer: &metal::CommandBufferRef,
        spatial: Option<&(InstanceBinding, InstanceBinding)>,
    ) -> Result<bool> {
        if paths.is_empty() {
            return Ok(false);
        }
        let intermediate_texture = self
            .path_intermediate_texture
            .as_ref()
            .context("missing path intermediate texture")?;

        let transformed = !paths[0].spatial_id.is_identity();
        let vertex_instance_bindings = if transformed {
            let count: usize = paths.iter().map(|path| path.vertices.len()).sum();
            writer.write_iter_count(
                paths.iter().flat_map(|path| {
                    let color = GpuBackground::from(&path.color);
                    path.vertices
                        .iter()
                        .map(move |v| TransformedPathRasterizationVertex {
                            path_vertex: PathRasterizationVertex {
                                xy_position: v.xy_position,
                                st_position: v.st_position,
                                color,
                                bounds: path.bounds.intersect(&path.content_mask.bounds),
                            },
                            spatial_id: path.spatial_id,
                            pad: 0,
                        })
                }),
                count,
            )?
        } else {
            let count: usize = paths.iter().map(|path| path.vertices.len()).sum();
            writer.write_iter_count(
                paths.iter().flat_map(|path| {
                    let color = GpuBackground::from(&path.color);
                    path.vertices.iter().map(move |v| PathRasterizationVertex {
                        xy_position: v.xy_position,
                        st_position: v.st_position,
                        color,
                        bounds: path.bounds.intersect(&path.content_mask.bounds),
                    })
                }),
                count,
            )?
        };
        let vertex_count: usize = paths.iter().map(|path| path.vertices.len()).sum();

        let render_pass_descriptor = metal::RenderPassDescriptor::new();
        let color_attachment = render_pass_descriptor
            .color_attachments()
            .object_at(0)
            .unwrap();
        color_attachment.set_load_action(metal::MTLLoadAction::Clear);
        color_attachment.set_clear_color(metal::MTLClearColor::new(0., 0., 0., 0.));

        if let Some(msaa_texture) = &self.path_intermediate_msaa_texture {
            color_attachment.set_texture(Some(msaa_texture));
            color_attachment.set_resolve_texture(Some(intermediate_texture));
            color_attachment.set_store_action(metal::MTLStoreAction::MultisampleResolve);
        } else {
            color_attachment.set_texture(Some(intermediate_texture));
            color_attachment.set_store_action(metal::MTLStoreAction::Store);
        }

        let command_encoder = command_buffer.new_render_command_encoder(render_pass_descriptor);
        if transformed {
            bind_spatial_buffers(
                command_encoder,
                spatial.expect("transformed path batch requires spatial data"),
            );
        }
        command_encoder.set_render_pipeline_state(if transformed {
            &self.paths_rasterization_transformed_pipeline_state
        } else {
            &self.paths_rasterization_pipeline_state
        });
        command_encoder.set_vertex_buffer(
            PathRasterizationInputIndex::Vertices as u64,
            Some(&vertex_instance_bindings.buffer),
            vertex_instance_bindings.offset as u64,
        );
        command_encoder.set_vertex_bytes(
            PathRasterizationInputIndex::ViewportSize as u64,
            mem::size_of_val(&viewport_size) as u64,
            &viewport_size as *const Size<DevicePixels> as *const _,
        );
        command_encoder.set_fragment_buffer(
            PathRasterizationInputIndex::Vertices as u64,
            Some(&vertex_instance_bindings.buffer),
            vertex_instance_bindings.offset as u64,
        );
        command_encoder.draw_primitives(metal::MTLPrimitiveType::Triangle, 0, vertex_count as u64);

        command_encoder.end_encoding();
        Ok(true)
    }

    fn draw_shadows(
        &self,
        shadows: Range<usize>,
        transformed: bool,
        instance_bindings: &InstanceBindings,
        viewport_size: Size<DevicePixels>,
        command_encoder: &metal::RenderCommandEncoderRef,
    ) {
        if shadows.is_empty() {
            return;
        }

        command_encoder.set_render_pipeline_state(if transformed {
            &self.shadows_transformed_pipeline_state
        } else {
            &self.shadows_pipeline_state
        });
        command_encoder.set_vertex_buffer(
            ShadowInputIndex::Vertices as u64,
            Some(&self.unit_vertices),
            0,
        );
        command_encoder.set_vertex_buffer(
            ShadowInputIndex::Shadows as u64,
            Some(&instance_bindings.shadows.buffer),
            instance_bindings.shadows.offset as u64,
        );
        command_encoder.set_fragment_buffer(
            ShadowInputIndex::Shadows as u64,
            Some(&instance_bindings.shadows.buffer),
            instance_bindings.shadows.offset as u64,
        );
        command_encoder.set_vertex_bytes(
            ShadowInputIndex::ViewportSize as u64,
            mem::size_of_val(&viewport_size) as u64,
            &viewport_size as *const Size<DevicePixels> as *const _,
        );

        command_encoder.draw_primitives_instanced_base_instance(
            metal::MTLPrimitiveType::Triangle,
            0,
            6,
            shadows.len() as u64,
            shadows.start as u64,
        );
    }

    fn draw_quads(
        &self,
        quads: Range<usize>,
        transformed: bool,
        instance_bindings: &InstanceBindings,
        viewport_size: Size<DevicePixels>,
        command_encoder: &metal::RenderCommandEncoderRef,
    ) {
        if quads.is_empty() {
            return;
        }

        command_encoder.set_render_pipeline_state(if transformed {
            &self.quads_transformed_pipeline_state
        } else {
            &self.quads_pipeline_state
        });
        command_encoder.set_vertex_buffer(
            QuadInputIndex::Vertices as u64,
            Some(&self.unit_vertices),
            0,
        );
        command_encoder.set_vertex_buffer(
            QuadInputIndex::Quads as u64,
            Some(&instance_bindings.quads.buffer),
            instance_bindings.quads.offset as u64,
        );
        command_encoder.set_fragment_buffer(
            QuadInputIndex::Quads as u64,
            Some(&instance_bindings.quads.buffer),
            instance_bindings.quads.offset as u64,
        );
        command_encoder.set_vertex_bytes(
            QuadInputIndex::ViewportSize as u64,
            mem::size_of_val(&viewport_size) as u64,
            &viewport_size as *const Size<DevicePixels> as *const _,
        );

        command_encoder.draw_primitives_instanced_base_instance(
            metal::MTLPrimitiveType::Triangle,
            0,
            6,
            quads.len() as u64,
            quads.start as u64,
        );
    }

    fn draw_paths_from_intermediate(
        &self,
        scene: &Scene,
        paths: &[Path<ScaledPixels>],
        writer: &mut InstanceBufferWriter,
        viewport_size: Size<DevicePixels>,
        command_encoder: &metal::RenderCommandEncoderRef,
    ) -> Result<()> {
        let Some(first_path) = paths.first() else {
            return Ok(());
        };
        let intermediate_texture = self
            .path_intermediate_texture
            .as_ref()
            .context("missing path intermediate texture")?;

        command_encoder.set_render_pipeline_state(&self.path_sprites_pipeline_state);
        command_encoder.set_vertex_buffer(
            SpriteInputIndex::Vertices as u64,
            Some(&self.unit_vertices),
            0,
        );
        command_encoder.set_vertex_bytes(
            SpriteInputIndex::ViewportSize as u64,
            mem::size_of_val(&viewport_size) as u64,
            &viewport_size as *const Size<DevicePixels> as *const _,
        );

        command_encoder.set_fragment_texture(
            SpriteInputIndex::AtlasTexture as u64,
            Some(intermediate_texture),
        );

        // When copying paths from the intermediate texture to the drawable,
        // each pixel must only be copied once, in case of transparent paths.
        //
        // If all paths have the same draw order, then their bounds are all
        // disjoint, so we can copy each path's bounds individually. If this
        // batch combines different draw orders, we perform a single copy
        // for a minimal spanning rect.
        let sprites;
        if paths.last().unwrap().order == first_path.order {
            sprites = paths
                .iter()
                .map(|path| PathSprite {
                    bounds: path.transformed_bounds(scene.spatial_matrix(path.spatial_id)),
                })
                .collect();
        } else {
            let mut bounds =
                first_path.transformed_bounds(scene.spatial_matrix(first_path.spatial_id));
            for path in paths.iter().skip(1) {
                bounds =
                    bounds.union(&path.transformed_bounds(scene.spatial_matrix(path.spatial_id)));
            }
            sprites = vec![PathSprite { bounds }];
        }

        let sprite_instance_bindings = writer.write(&sprites)?;
        command_encoder.set_vertex_buffer(
            SpriteInputIndex::Sprites as u64,
            Some(&sprite_instance_bindings.buffer),
            sprite_instance_bindings.offset as u64,
        );

        command_encoder.draw_primitives_instanced(
            metal::MTLPrimitiveType::Triangle,
            0,
            6,
            sprites.len() as u64,
        );
        Ok(())
    }

    fn draw_underlines(
        &self,
        underlines: Range<usize>,
        transformed: bool,
        instance_bindings: &InstanceBindings,
        viewport_size: Size<DevicePixels>,
        command_encoder: &metal::RenderCommandEncoderRef,
    ) {
        if underlines.is_empty() {
            return;
        }

        command_encoder.set_render_pipeline_state(if transformed {
            &self.underlines_transformed_pipeline_state
        } else {
            &self.underlines_pipeline_state
        });
        command_encoder.set_vertex_buffer(
            UnderlineInputIndex::Vertices as u64,
            Some(&self.unit_vertices),
            0,
        );
        command_encoder.set_vertex_buffer(
            UnderlineInputIndex::Underlines as u64,
            Some(&instance_bindings.underlines.buffer),
            instance_bindings.underlines.offset as u64,
        );
        command_encoder.set_fragment_buffer(
            UnderlineInputIndex::Underlines as u64,
            Some(&instance_bindings.underlines.buffer),
            instance_bindings.underlines.offset as u64,
        );
        command_encoder.set_vertex_bytes(
            UnderlineInputIndex::ViewportSize as u64,
            mem::size_of_val(&viewport_size) as u64,
            &viewport_size as *const Size<DevicePixels> as *const _,
        );

        command_encoder.draw_primitives_instanced_base_instance(
            metal::MTLPrimitiveType::Triangle,
            0,
            6,
            underlines.len() as u64,
            underlines.start as u64,
        );
    }

    fn draw_monochrome_sprites(
        &self,
        texture_id: AtlasTextureId,
        sprites: Range<usize>,
        transformed: bool,
        instance_bindings: &InstanceBindings,
        viewport_size: Size<DevicePixels>,
        command_encoder: &metal::RenderCommandEncoderRef,
    ) {
        if sprites.is_empty() {
            return;
        }

        let texture = self.sprite_atlas.metal_texture(texture_id);
        let texture_size = size(
            DevicePixels(texture.width() as i32),
            DevicePixels(texture.height() as i32),
        );
        command_encoder.set_render_pipeline_state(if transformed {
            &self.monochrome_sprites_transformed_pipeline_state
        } else {
            &self.monochrome_sprites_pipeline_state
        });
        command_encoder.set_vertex_buffer(
            SpriteInputIndex::Vertices as u64,
            Some(&self.unit_vertices),
            0,
        );
        command_encoder.set_vertex_buffer(
            SpriteInputIndex::Sprites as u64,
            Some(&instance_bindings.monochrome_sprites.buffer),
            instance_bindings.monochrome_sprites.offset as u64,
        );
        command_encoder.set_vertex_bytes(
            SpriteInputIndex::ViewportSize as u64,
            mem::size_of_val(&viewport_size) as u64,
            &viewport_size as *const Size<DevicePixels> as *const _,
        );
        command_encoder.set_vertex_bytes(
            SpriteInputIndex::AtlasTextureSize as u64,
            mem::size_of_val(&texture_size) as u64,
            &texture_size as *const Size<DevicePixels> as *const _,
        );
        command_encoder.set_fragment_buffer(
            SpriteInputIndex::Sprites as u64,
            Some(&instance_bindings.monochrome_sprites.buffer),
            instance_bindings.monochrome_sprites.offset as u64,
        );
        command_encoder.set_fragment_texture(SpriteInputIndex::AtlasTexture as u64, Some(&texture));

        command_encoder.draw_primitives_instanced_base_instance(
            metal::MTLPrimitiveType::Triangle,
            0,
            6,
            sprites.len() as u64,
            sprites.start as u64,
        );
    }

    fn draw_polychrome_sprites(
        &self,
        texture_id: AtlasTextureId,
        sprites: Range<usize>,
        transformed: bool,
        instance_bindings: &InstanceBindings,
        viewport_size: Size<DevicePixels>,
        command_encoder: &metal::RenderCommandEncoderRef,
    ) {
        if sprites.is_empty() {
            return;
        }

        let texture = self.sprite_atlas.metal_texture(texture_id);
        let texture_size = size(
            DevicePixels(texture.width() as i32),
            DevicePixels(texture.height() as i32),
        );
        command_encoder.set_render_pipeline_state(if transformed {
            &self.polychrome_sprites_transformed_pipeline_state
        } else {
            &self.polychrome_sprites_pipeline_state
        });
        command_encoder.set_vertex_buffer(
            SpriteInputIndex::Vertices as u64,
            Some(&self.unit_vertices),
            0,
        );
        command_encoder.set_vertex_buffer(
            SpriteInputIndex::Sprites as u64,
            Some(&instance_bindings.polychrome_sprites.buffer),
            instance_bindings.polychrome_sprites.offset as u64,
        );
        command_encoder.set_vertex_bytes(
            SpriteInputIndex::ViewportSize as u64,
            mem::size_of_val(&viewport_size) as u64,
            &viewport_size as *const Size<DevicePixels> as *const _,
        );
        command_encoder.set_vertex_bytes(
            SpriteInputIndex::AtlasTextureSize as u64,
            mem::size_of_val(&texture_size) as u64,
            &texture_size as *const Size<DevicePixels> as *const _,
        );
        command_encoder.set_fragment_buffer(
            SpriteInputIndex::Sprites as u64,
            Some(&instance_bindings.polychrome_sprites.buffer),
            instance_bindings.polychrome_sprites.offset as u64,
        );
        command_encoder.set_fragment_texture(SpriteInputIndex::AtlasTexture as u64, Some(&texture));

        command_encoder.draw_primitives_instanced_base_instance(
            metal::MTLPrimitiveType::Triangle,
            0,
            6,
            sprites.len() as u64,
            sprites.start as u64,
        );
    }

    fn draw_surfaces(
        &mut self,
        surfaces: &[PaintSurface],
        first_surface: usize,
        transformed: bool,
        instance_bindings: &InstanceBindings,
        viewport_size: Size<DevicePixels>,
        command_encoder: &metal::RenderCommandEncoderRef,
    ) {
        if surfaces.is_empty() {
            return;
        }

        command_encoder.set_render_pipeline_state(if transformed {
            &self.surfaces_transformed_pipeline_state
        } else {
            &self.surfaces_pipeline_state
        });
        command_encoder.set_vertex_buffer(
            SurfaceInputIndex::Vertices as u64,
            Some(&self.unit_vertices),
            0,
        );
        command_encoder.set_vertex_buffer(
            SurfaceInputIndex::Surfaces as u64,
            Some(&instance_bindings.surfaces.buffer),
            instance_bindings.surfaces.offset as u64,
        );
        command_encoder.set_vertex_bytes(
            SurfaceInputIndex::ViewportSize as u64,
            mem::size_of_val(&viewport_size) as u64,
            &viewport_size as *const Size<DevicePixels> as *const _,
        );

        for (index, surface) in surfaces.iter().enumerate() {
            let texture_size = size(
                DevicePixels::from(surface.image_buffer.get_width() as i32),
                DevicePixels::from(surface.image_buffer.get_height() as i32),
            );

            assert_eq!(
                surface.image_buffer.get_pixel_format(),
                kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
            );

            let y_texture = self
                .core_video_texture_cache
                .create_texture_from_image(
                    surface.image_buffer.as_concrete_TypeRef(),
                    None,
                    MTLPixelFormat::R8Unorm,
                    surface.image_buffer.get_width_of_plane(0),
                    surface.image_buffer.get_height_of_plane(0),
                    0,
                )
                .unwrap();
            let cb_cr_texture = self
                .core_video_texture_cache
                .create_texture_from_image(
                    surface.image_buffer.as_concrete_TypeRef(),
                    None,
                    MTLPixelFormat::RG8Unorm,
                    surface.image_buffer.get_width_of_plane(1),
                    surface.image_buffer.get_height_of_plane(1),
                    1,
                )
                .unwrap();

            command_encoder.set_vertex_bytes(
                SurfaceInputIndex::TextureSize as u64,
                mem::size_of_val(&texture_size) as u64,
                &texture_size as *const Size<DevicePixels> as *const _,
            );
            // let y_texture = y_texture.get_texture().unwrap().
            command_encoder.set_fragment_texture(SurfaceInputIndex::YTexture as u64, unsafe {
                let texture = CVMetalTextureGetTexture(y_texture.as_concrete_TypeRef());
                Some(metal::TextureRef::from_ptr(texture as *mut _))
            });
            command_encoder.set_fragment_texture(SurfaceInputIndex::CbCrTexture as u64, unsafe {
                let texture = CVMetalTextureGetTexture(cb_cr_texture.as_concrete_TypeRef());
                Some(metal::TextureRef::from_ptr(texture as *mut _))
            });

            command_encoder.draw_primitives_instanced_base_instance(
                metal::MTLPrimitiveType::Triangle,
                0,
                6,
                1,
                (first_surface + index) as u64,
            );
        }
    }
}

fn apply_scissor(
    encoder: &metal::RenderCommandEncoderRef,
    scissor: Option<Bounds<DevicePixels>>,
) {
    if let Some(scissor) = scissor {
        encoder.set_scissor_rect(metal::MTLScissorRect {
            x: scissor.origin.x.0 as u64,
            y: scissor.origin.y.0 as u64,
            width: scissor.size.width.0 as u64,
            height: scissor.size.height.0 as u64,
        });
    }
}

fn new_command_encoder_for_texture<'a>(
    command_buffer: &'a metal::CommandBufferRef,
    texture: &'a metal::TextureRef,
    viewport_size: Size<DevicePixels>,
    clear_color: Option<metal::MTLClearColor>,
) -> &'a metal::RenderCommandEncoderRef {
    let render_pass_descriptor = metal::RenderPassDescriptor::new();
    let color_attachment = render_pass_descriptor
        .color_attachments()
        .object_at(0)
        .unwrap();
    color_attachment.set_texture(Some(texture));
    color_attachment.set_store_action(metal::MTLStoreAction::Store);
    if let Some(clear_color) = clear_color {
        color_attachment.set_load_action(metal::MTLLoadAction::Clear);
        color_attachment.set_clear_color(clear_color);
    } else {
        color_attachment.set_load_action(metal::MTLLoadAction::Load);
    }

    let command_encoder = command_buffer.new_render_command_encoder(render_pass_descriptor);
    command_encoder.set_viewport(metal::MTLViewport {
        originX: 0.0,
        originY: 0.0,
        width: i32::from(viewport_size.width) as f64,
        height: i32::from(viewport_size.height) as f64,
        znear: 0.0,
        zfar: 1.0,
    });
    command_encoder
}

#[cfg(any(test, feature = "bench-support", feature = "test-support"))]
fn read_texture_to_image(texture: &metal::TextureRef) -> Result<RgbaImage> {
    let width = texture.width() as u32;
    let height = texture.height() as u32;
    let bytes_per_row = width as usize * 4;
    let mut pixels = vec![0u8; height as usize * bytes_per_row];

    let region = metal::MTLRegion {
        origin: metal::MTLOrigin { x: 0, y: 0, z: 0 },
        size: metal::MTLSize {
            width: width as u64,
            height: height as u64,
            depth: 1,
        },
    };
    texture.get_bytes(
        pixels.as_mut_ptr() as *mut std::ffi::c_void,
        bytes_per_row as u64,
        region,
        0,
    );

    // Convert BGRA to RGBA (swap B and R channels)
    for chunk in pixels.chunks_exact_mut(4) {
        chunk.swap(0, 2);
    }

    RgbaImage::from_raw(width, height, pixels).context("failed to create RgbaImage from pixel data")
}

fn build_pipeline_state(
    device: &metal::DeviceRef,
    library: &metal::LibraryRef,
    label: &str,
    vertex_fn_name: &str,
    fragment_fn_name: &str,
    pixel_format: metal::MTLPixelFormat,
) -> metal::RenderPipelineState {
    let vertex_fn = library
        .get_function(vertex_fn_name, None)
        .expect("error locating vertex function");
    let fragment_fn = library
        .get_function(fragment_fn_name, None)
        .expect("error locating fragment function");

    let descriptor = metal::RenderPipelineDescriptor::new();
    descriptor.set_label(label);
    descriptor.set_vertex_function(Some(vertex_fn.as_ref()));
    descriptor.set_fragment_function(Some(fragment_fn.as_ref()));
    let color_attachment = descriptor.color_attachments().object_at(0).unwrap();
    color_attachment.set_pixel_format(pixel_format);
    color_attachment.set_blending_enabled(true);
    color_attachment.set_rgb_blend_operation(metal::MTLBlendOperation::Add);
    color_attachment.set_alpha_blend_operation(metal::MTLBlendOperation::Add);
    color_attachment.set_source_rgb_blend_factor(metal::MTLBlendFactor::SourceAlpha);
    color_attachment.set_source_alpha_blend_factor(metal::MTLBlendFactor::One);
    color_attachment.set_destination_rgb_blend_factor(metal::MTLBlendFactor::OneMinusSourceAlpha);
    color_attachment.set_destination_alpha_blend_factor(metal::MTLBlendFactor::OneMinusSourceAlpha);

    device
        .new_render_pipeline_state(&descriptor)
        .expect("could not create render pipeline state")
}

fn build_premultiplied_pipeline_state(
    device: &metal::DeviceRef,
    library: &metal::LibraryRef,
    label: &str,
    vertex_fn_name: &str,
    fragment_fn_name: &str,
    pixel_format: metal::MTLPixelFormat,
) -> metal::RenderPipelineState {
    let vertex_fn = library
        .get_function(vertex_fn_name, None)
        .expect("error locating vertex function");
    let fragment_fn = library
        .get_function(fragment_fn_name, None)
        .expect("error locating fragment function");

    let descriptor = metal::RenderPipelineDescriptor::new();
    descriptor.set_label(label);
    descriptor.set_vertex_function(Some(vertex_fn.as_ref()));
    descriptor.set_fragment_function(Some(fragment_fn.as_ref()));
    let color_attachment = descriptor.color_attachments().object_at(0).unwrap();
    color_attachment.set_pixel_format(pixel_format);
    color_attachment.set_blending_enabled(true);
    color_attachment.set_rgb_blend_operation(metal::MTLBlendOperation::Add);
    color_attachment.set_alpha_blend_operation(metal::MTLBlendOperation::Add);
    // Premultiplied colors blend with One / OneMinusSourceAlpha.
    color_attachment.set_source_rgb_blend_factor(metal::MTLBlendFactor::One);
    color_attachment.set_source_alpha_blend_factor(metal::MTLBlendFactor::One);
    color_attachment.set_destination_rgb_blend_factor(metal::MTLBlendFactor::OneMinusSourceAlpha);
    color_attachment.set_destination_alpha_blend_factor(metal::MTLBlendFactor::OneMinusSourceAlpha);

    device
        .new_render_pipeline_state(&descriptor)
        .expect("could not create render pipeline state")
}

fn build_path_rasterization_pipeline_state(
    device: &metal::DeviceRef,
    library: &metal::LibraryRef,
    label: &str,
    vertex_fn_name: &str,
    fragment_fn_name: &str,
    pixel_format: metal::MTLPixelFormat,
    path_sample_count: u32,
) -> metal::RenderPipelineState {
    let vertex_fn = library
        .get_function(vertex_fn_name, None)
        .expect("error locating vertex function");
    let fragment_fn = library
        .get_function(fragment_fn_name, None)
        .expect("error locating fragment function");

    let descriptor = metal::RenderPipelineDescriptor::new();
    descriptor.set_label(label);
    descriptor.set_vertex_function(Some(vertex_fn.as_ref()));
    descriptor.set_fragment_function(Some(fragment_fn.as_ref()));
    if path_sample_count > 1 {
        descriptor.set_raster_sample_count(path_sample_count as _);
        descriptor.set_alpha_to_coverage_enabled(false);
    }
    let color_attachment = descriptor.color_attachments().object_at(0).unwrap();
    color_attachment.set_pixel_format(pixel_format);
    color_attachment.set_blending_enabled(true);
    color_attachment.set_rgb_blend_operation(metal::MTLBlendOperation::Add);
    color_attachment.set_alpha_blend_operation(metal::MTLBlendOperation::Add);
    color_attachment.set_source_rgb_blend_factor(metal::MTLBlendFactor::One);
    color_attachment.set_source_alpha_blend_factor(metal::MTLBlendFactor::One);
    color_attachment.set_destination_rgb_blend_factor(metal::MTLBlendFactor::OneMinusSourceAlpha);
    color_attachment.set_destination_alpha_blend_factor(metal::MTLBlendFactor::OneMinusSourceAlpha);

    device
        .new_render_pipeline_state(&descriptor)
        .expect("could not create render pipeline state")
}

#[derive(Clone)]
struct InstanceBinding {
    buffer: metal::Buffer,
    offset: usize,
}

fn bind_spatial_buffers(
    command_encoder: &metal::RenderCommandEncoderRef,
    spatial: &(InstanceBinding, InstanceBinding),
) {
    let (states, clips) = spatial;
    command_encoder.set_vertex_buffer(6, Some(&states.buffer), states.offset as u64);
    command_encoder.set_fragment_buffer(7, Some(&clips.buffer), clips.offset as u64);
}

struct InstanceBindings {
    quads: InstanceBinding,
    shadows: InstanceBinding,
    underlines: InstanceBinding,
    monochrome_sprites: InstanceBinding,
    polychrome_sprites: InstanceBinding,
    surfaces: InstanceBinding,
}

fn write_instances(list: &PrimitiveList, writer: &mut InstanceBufferWriter) -> Result<InstanceBindings> {
    Ok(InstanceBindings {
        quads: writer.write_iter(list.quads.iter().map(GpuQuad::from))?,
        shadows: writer.write_iter(list.shadows.iter().map(GpuShadow::from))?,
        underlines: writer.write_iter(list.underlines.iter().map(GpuUnderline::from))?,
        monochrome_sprites: writer.write_iter(
            list
                .monochrome_sprites
                .iter()
                .map(GpuMonochromeSprite::from),
        )?,
        polychrome_sprites: writer.write_iter(
            list
                .polychrome_sprites
                .iter()
                .map(GpuPolychromeSprite::from),
        )?,
        surfaces: writer.write_iter(list.surfaces.iter().map(|surface| SurfaceBounds {
            spatial_id: surface.spatial_id,
            bounds: surface.bounds,
            content_mask: surface.content_mask,
        }))?,
    })
}

struct InstanceBufferWriter {
    device: metal::Device,
    pool: Arc<Mutex<InstanceBufferPool>>,
    unified_memory: bool,
    filled: Vec<(InstanceBuffer, usize)>,
    current: InstanceBuffer,
    offset: usize,
}

impl InstanceBufferWriter {
    fn new(
        device: &metal::Device,
        pool: &Arc<Mutex<InstanceBufferPool>>,
        unified_memory: bool,
    ) -> Self {
        let current = pool.lock().acquire(device, unified_memory);
        Self {
            device: device.clone(),
            pool: pool.clone(),
            unified_memory,
            filled: Vec::new(),
            current,
            offset: 0,
        }
    }

    fn allocate<T>(&mut self, count: usize) -> Result<(InstanceBinding, &mut [MaybeUninit<T>])> {
        let size = mem::size_of::<T>() * count;
        let mut offset = self.offset.next_multiple_of(INSTANCE_BUFFER_ALIGNMENT);
        if offset + size > self.current.size {
            self.grow(size)?;
            offset = 0;
        }
        self.offset = offset + size;

        let binding = InstanceBinding {
            buffer: self.current.metal_buffer.clone(),
            offset,
        };
        // Safety: the reservation lies within a buffer this frame owns
        // exclusively, and never overlaps one handed out earlier.
        let values = unsafe {
            let start = (self.current.metal_buffer.contents() as *mut u8).add(offset);
            slice::from_raw_parts_mut(start.cast::<MaybeUninit<T>>(), count)
        };
        Ok((binding, values))
    }

    fn write<T>(&mut self, values: &[T]) -> Result<InstanceBinding> {
        let (binding, destination) = self.allocate::<T>(values.len())?;
        unsafe {
            ptr::copy_nonoverlapping(
                values.as_ptr(),
                destination.as_mut_ptr().cast::<T>(),
                values.len(),
            );
        }
        Ok(binding)
    }

    fn write_iter<T>(
        &mut self,
        values: impl ExactSizeIterator<Item = T>,
    ) -> Result<InstanceBinding> {
        let count = values.len();
        self.write_iter_count(values, count)
    }

    fn write_iter_count<T>(
        &mut self,
        values: impl Iterator<Item = T>,
        count: usize,
    ) -> Result<InstanceBinding> {
        let (binding, destination) = self.allocate::<T>(count)?;
        for (slot, value) in destination.iter_mut().zip(values) {
            slot.write(value);
        }
        Ok(binding)
    }

    fn grow(&mut self, required: usize) -> Result<()> {
        let mut pool = self.pool.lock();
        let buffer_size = (pool.buffer_size * 2)
            .max(required.next_power_of_two())
            .min(MAX_INSTANCE_BUFFER_SIZE);
        anyhow::ensure!(
            buffer_size >= required,
            "instance buffer needs {required} bytes, above the maximum of {MAX_INSTANCE_BUFFER_SIZE}"
        );
        anyhow::ensure!(
            buffer_size > self.current.size,
            "frame instance data exceeds the {MAX_INSTANCE_BUFFER_SIZE}-byte maximum"
        );
        if buffer_size != pool.buffer_size {
            log::info!("increased instance buffer size to {buffer_size}");
            pool.reset(buffer_size);
        }
        let buffer = pool.acquire(&self.device, self.unified_memory);
        drop(pool);

        let filled = mem::replace(&mut self.current, buffer);
        self.filled.push((filled, self.offset));
        self.offset = 0;
        Ok(())
    }

    fn finish(self) -> InstanceBuffer {
        let Self {
            unified_memory,
            filled,
            current,
            offset,
            ..
        } = self;

        if !unified_memory {
            for (buffer, written) in &filled {
                if *written == 0 {
                    continue;
                }
                buffer.metal_buffer.did_modify_range(NSRange {
                    location: 0,
                    length: *written as NSUInteger,
                });
            }
            if offset > 0 {
                current.metal_buffer.did_modify_range(NSRange {
                    location: 0,
                    length: offset as NSUInteger,
                });
            }
        }

        // Metal retains encoded resources until the command buffer completes.
        // Only the final, largest buffer is worth keeping in the pool.
        drop(filled);
        current
    }
}

#[repr(C)]
enum ShadowInputIndex {
    Vertices = 0,
    Shadows = 1,
    ViewportSize = 2,
}

#[repr(C)]
enum QuadInputIndex {
    Vertices = 0,
    Quads = 1,
    ViewportSize = 2,
}

#[repr(C)]
enum UnderlineInputIndex {
    Vertices = 0,
    Underlines = 1,
    ViewportSize = 2,
}

#[repr(C)]
enum SpriteInputIndex {
    Vertices = 0,
    Sprites = 1,
    ViewportSize = 2,
    AtlasTextureSize = 3,
    AtlasTexture = 4,
}

#[repr(C)]
enum SurfaceInputIndex {
    Vertices = 0,
    Surfaces = 1,
    ViewportSize = 2,
    TextureSize = 3,
    YTexture = 4,
    CbCrTexture = 5,
}

#[repr(C)]
enum MaskInputIndex {
    Vertices = 0,
    Masks = 1,
    ViewportSize = 2,
    MaskTexture = 3,
}

#[repr(C)]
enum PathRasterizationInputIndex {
    Vertices = 0,
    ViewportSize = 1,
}

#[derive(Clone, Debug, Eq, PartialEq)]
#[repr(C)]
pub struct PathSprite {
    pub bounds: Bounds<ScaledPixels>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
#[repr(C)]
pub struct SurfaceBounds {
    pub spatial_id: SpatialId,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
}

#[cfg(any(test, feature = "bench-support", feature = "test-support"))]
pub struct MetalHeadlessRenderer {
    renderer: MetalRenderer,
}

#[cfg(any(test, feature = "bench-support", feature = "test-support"))]
impl MetalHeadlessRenderer {
    pub fn new() -> Self {
        let instance_buffer_pool = Arc::new(Mutex::new(InstanceBufferPool::default()));
        let renderer = MetalRenderer::new_headless(instance_buffer_pool);
        Self { renderer }
    }
}

#[cfg(any(test, feature = "bench-support", feature = "test-support"))]
impl gpui::PlatformHeadlessRenderer for MetalHeadlessRenderer {
    fn render_scene_to_image(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
    ) -> anyhow::Result<image::RgbaImage> {
        self.renderer.render_scene_to_image(scene, size)
    }

    fn render_scene(&mut self, scene: &Scene, size: Size<DevicePixels>) -> anyhow::Result<()> {
        self.renderer.render_scene(scene, size)
    }

    fn sprite_atlas(&self) -> Arc<dyn gpui::PlatformAtlas> {
        self.renderer.sprite_atlas().clone()
    }
}

#[cfg(all(test, feature = "test-support"))]
mod mask_tests {
    use super::*;
    use gpui::{
        AnyElement, App, Bounds, Context, Element, ElementId, GlobalElementId, HeadlessAppContext,
        InspectorElementId, IntoElement, LayoutId, NoopTextSystem, Pixels, Render,
        TransformationMatrix, Window, canvas, div, linear_color_stop, linear_gradient,
        linear_gradient_stops, point, prelude::*, px, size,
    };
    use image::RgbaImage;

    struct Rotated {
        inner: AnyElement,
        degrees: f32,
    }

    impl IntoElement for Rotated {
        type Element = Self;
        fn into_element(self) -> Self::Element {
            self
        }
    }

    impl Element for Rotated {
        type RequestLayoutState = ();
        type PrepaintState = TransformationMatrix;

        fn id(&self) -> Option<ElementId> {
            None
        }

        fn source_location(&self) -> Option<&'static std::panic::Location<'static>> {
            None
        }

        fn request_layout(
            &mut self,
            _: Option<&GlobalElementId>,
            _: Option<&InspectorElementId>,
            window: &mut Window,
            cx: &mut App,
        ) -> (LayoutId, ()) {
            (self.inner.request_layout(window, cx), ())
        }

        fn prepaint(
            &mut self,
            _: Option<&GlobalElementId>,
            _: Option<&InspectorElementId>,
            bounds: Bounds<Pixels>,
            _: &mut (),
            window: &mut Window,
            cx: &mut App,
        ) -> TransformationMatrix {
            let angle = self.degrees.to_radians();
            let center = bounds.center();
            let center_x: f32 = center.x.into();
            let center_y: f32 = center.y.into();
            let (sin, cos) = angle.sin_cos();
            let matrix = TransformationMatrix {
                rotation_scale: [[cos, -sin], [sin, cos]],
                translation: [
                    center_x - (cos * center_x - sin * center_y),
                    center_y - (sin * center_x + cos * center_y),
                ],
            };
            window.with_element_transform(matrix, |window| self.inner.prepaint(window, cx));
            matrix
        }

        fn paint(
            &mut self,
            _: Option<&GlobalElementId>,
            _: Option<&InspectorElementId>,
            _: Bounds<Pixels>,
            _: &mut (),
            matrix: &mut TransformationMatrix,
            window: &mut Window,
            cx: &mut App,
        ) {
            window.with_element_transform(*matrix, |window| self.inner.paint(window, cx));
        }
    }

    struct MaskView;

    impl Render for MaskView {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let opaque_mask = linear_gradient(
                180.0,
                linear_color_stop(gpui::black(), 0.0),
                linear_color_stop(gpui::black(), 1.0),
            )
            .as_linear_gradient()
            .unwrap();
            let fade = |angle| {
                linear_gradient_stops(
                    angle,
                    &[
                        linear_color_stop(gpui::transparent_black(), 0.0),
                        linear_color_stop(gpui::black(), 1.0),
                    ],
                )
                .as_linear_gradient()
                .unwrap()
            };
            let path = canvas(
                |_, _, _| (),
                |bounds, _, window, _| {
                    let (cx, cy) = (
                        bounds.origin.x + bounds.size.width / 2.0,
                        bounds.origin.y + bounds.size.height / 2.0,
                    );
                    let mut path = gpui::Path::new(point(cx, bounds.origin.y));
                    path.line_to(point(bounds.origin.x + bounds.size.width, cy));
                    path.line_to(point(cx, bounds.origin.y + bounds.size.height));
                    path.line_to(point(bounds.origin.x, cy));
                    path.line_to(point(cx, bounds.origin.y));
                    window.paint_path(path, gpui::rgb(0x00c853));
                },
            )
            .size_full();

            div()
                .size_full()
                .relative()
                .bg(gpui::rgb(0x000000))
                .child(
                    div()
                        .absolute()
                        .top(px(4.0))
                        .left(px(4.0))
                        .w(px(32.0))
                        .h(px(32.0))
                        .bg(gpui::rgb(0xff0000))
                        .mask_image(fade(180.0)),
                )
                .child(
                    div()
                        .absolute()
                        .top(px(4.0))
                        .left(px(40.0))
                        .w(px(32.0))
                        .h(px(32.0))
                        .bg(gpui::rgb(0x0000ff))
                        .mask_image(fade(180.0))
                        .child(
                            div()
                                .absolute()
                                .top(px(0.0))
                                .left(px(0.0))
                                .w(px(32.0))
                                .h(px(32.0))
                                .bg(gpui::rgb(0x0000ff))
                                .mask_image(opaque_mask),
                        ),
                )
                .child(
                    div()
                        .absolute()
                        .top(px(4.0))
                        .left(px(80.0))
                        .w(px(60.0))
                        .h(px(60.0))
                        .child(Rotated {
                            degrees: 45.0,
                            inner: div()
                                .absolute()
                                .top(px(15.0))
                                .left(px(15.0))
                                .w(px(30.0))
                                .h(px(30.0))
                                .bg(gpui::rgb(0xffff00))
                                .mask_image(fade(180.0))
                                .into_any_element(),
                        }),
                )
                .child(
                    div()
                        .absolute()
                        .top(px(4.0))
                        .left(px(140.0))
                        .w(px(32.0))
                        .h(px(32.0))
                        .mask_image(fade(180.0))
                        .child(path),
                )
        }
    }

    fn channel(image: &RgbaImage, x: f32, y: f32, channel: usize) -> u8 {
        let scale = image.width() as f32 / 180.0;
        image
            .get_pixel((x * scale) as u32, (y * scale) as u32)
            .0[channel]
    }

    #[test]
    fn masks_render_fades_nested_layers_rotations_and_paths() {
        let mut cx = HeadlessAppContext::with_platform(
            Arc::new(NoopTextSystem),
            Arc::new(()),
            || Some(Box::new(MetalHeadlessRenderer::new()) as Box<dyn gpui::PlatformHeadlessRenderer>),
        );
        let handle = cx
            .open_window(size(px(180.0), px(70.0)), |_, cx| cx.new(|_| MaskView))
            .expect("open window");
        cx.update_window(handle.into(), |_, window, cx| {
            window.draw(cx).clear(cx);
        })
        .expect("draw");
        let image = cx.capture_screenshot(handle.into()).expect("render");

        // A vertical fade is transparent at the top and opaque at the bottom.
        assert!(channel(&image, 20.0, 6.0, 0) < 30, "fade top stays background");
        assert!(channel(&image, 20.0, 34.0, 0) > 220, "fade bottom shows red");
        // The nested mask still shows its opaque end.
        assert!(channel(&image, 56.0, 34.0, 2) > 220, "nested mask shows blue");
        // Rotating the element rotates its mask with it: the local top stays clear,
        // the local bottom shows yellow, and the wrapper's corner stays background.
        assert!(
            channel(&image, 119.0, 25.0, 1) < 60,
            "rotated mask top stays clear"
        );
        assert!(
            channel(&image, 102.0, 43.0, 1) > 200,
            "rotated mask bottom shows yellow"
        );
        assert!(channel(&image, 82.0, 6.0, 0) < 30, "rotated corner stays background");
        // A painted path fades with its mask too.
        assert!(
            channel(&image, 156.0, 7.0, 1) < 30,
            "masked path top stays clear"
        );
        assert!(
            channel(&image, 156.0, 34.0, 1) > 150,
            "masked path bottom shows green"
        );
    }
}
