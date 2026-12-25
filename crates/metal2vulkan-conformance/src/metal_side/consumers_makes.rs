//! Metal's side of the calls of [`crate::consumers_calls`] that make an object another way than the
//! suite's cases do: textures over a surface, a layer's drawables, command buffers of a descriptor,
//! and libraries made with a handler, of a file and of a bundle.

use super::consumers_calls::{made, refused, some, Library, BYTES};
use super::consumers_objects::{flat, graph, named, names, Other};
use super::{new_queue, require_selector, shared_bytes, MetalSide};
use crate::api_probes::{ramp, Facts, BOUND};
use crate::case::{Answer, Failure};
use crate::consumers_calls::{READS_BY_ADDRESS, REFUSED, STITCHABLE, WARNED, WORDS};
use crate::metal_surface::{PlaneLayout, Surface};
use crate::transcript::Value;
use objc2::rc::{autoreleasepool, Retained};
use objc2::runtime::{AnyClass, AnyObject, ProtocolObject};
use objc2::{msg_send, sel};
use objc2_foundation::{NSArray, NSBundle, NSError, NSRange, NSSize, NSString};
use objc2_metal::{
    MTLArgumentEncoder, MTLBinding, MTLBlitCommandEncoder, MTLBlitPassDescriptor, MTLBuffer,
    MTLBufferBinding, MTLClearColor, MTLCommandBuffer, MTLCommandBufferDescriptor,
    MTLCommandBufferErrorOption, MTLCommandEncoder, MTLCommandQueue, MTLComputePipelineDescriptor,
    MTLDevice, MTLDrawable, MTLFunction, MTLHeap, MTLHeapDescriptor, MTLLibrary, MTLLoadAction,
    MTLOrigin, MTLPipelineOption, MTLPixelFormat, MTLRenderPassDescriptor, MTLSize,
    MTLStitchedLibraryDescriptor, MTLStorageMode, MTLStoreAction, MTLTexture, MTLTextureUsage,
};
use std::sync::mpsc;
use std::time::Duration;

type Texture = Retained<ProtocolObject<dyn MTLTexture>>;
type Drawable = Retained<ProtocolObject<dyn MTLDrawable>>;

#[link(name = "QuartzCore", kind = "framework")]
extern "C" {}

/// IOSurface's own refusal.
fn surface(made: Result<Surface, String>) -> Answer<Surface> {
    made.map_err(|why| Failure::named("IOSurfaceCreate", why))
}

/// A 64 by 64 surface with no plane dictionary, of four bytes a texel.
fn one_plane() -> Answer<Surface> {
    surface(Surface::single_plane(Some(*b"BGRA"), [64; 2], 4, 256, 0))
}

/// A 64 by 64 `420v` surface: a plane of bytes, and one of 32 by 32 pairs behind it.
fn two_planes() -> Answer<Surface> {
    let plane = |side, offset, bytes_per_element| PlaneLayout {
        width: side,
        height: side,
        offset,
        bytes_per_row: 64,
        bytes_per_element,
    };
    let planes = [plane(64, 0, 1), plane(32, 4096, 2)];
    let held = surface(Surface::two_plane(*b"420v", [64; 2], &planes, 8192))?;
    held.planes_are_as_asked(&planes)
        .map_err(|why| Failure::named("SurfaceNotAsAsked", why))?;
    Ok(held)
}

/// Whether two references name one object.
fn one<T: ?Sized, U: ?Sized>(a: &T, b: &U) -> bool {
    std::ptr::addr_eq(std::ptr::from_ref(a), std::ptr::from_ref(b))
}

/// The library of a handler: its functions' names, and its error's domain and code.
type Handed = (Option<Value>, Option<(String, u64)>);

impl MetalSide {
    /// [`crate::consumers_calls::ConsumersCall::SurfaceCells`]. Each cell is one Metal is known to
    /// answer, with a texture or with nil: the ones left out end the process.
    pub(super) fn surface_cells(&self) -> Answer<Facts> {
        let read = MTLTextureUsage::ShaderRead;
        let target = read | MTLTextureUsage::RenderTarget;
        let written = read | MTLTextureUsage::ShaderWrite;
        let managed = MTLStorageMode::Managed;
        let one_plane = one_plane()?;
        let two_planes = two_planes()?;
        let device = &*self.device;
        require_selector(
            device,
            sel!(newTextureWithDescriptor:iosurface:plane:),
            "newTextureWithDescriptor:iosurface:plane:",
        )?;
        let private = MTLStorageMode::Private;
        let raw = MTLPixelFormat;
        let bc1 = MTLPixelFormat::BC1_RGBA;
        let (flat_surface, luma, chroma) = ((&one_plane, 0), (&two_planes, 0), (&two_planes, 1));
        #[rustfmt::skip]
        let cells = [
            ("one-plane/bgra8", flat_surface, MTLPixelFormat::BGRA8Unorm, [64, 64], read, managed),
            ("one-plane/bc1", flat_surface, bc1, [64, 64], read, managed),
            ("one-plane/bc1-128-wide", flat_surface, bc1, [128, 64], read, managed),
            ("one-plane/bc1-62-wide", flat_surface, bc1, [62, 64], read, managed),
            ("one-plane/bc1-private", flat_surface, bc1, [64, 64], read, private),
            ("one-plane/bc7", flat_surface, MTLPixelFormat::BC7_RGBAUnorm, [64, 64], read, managed),
            ("one-plane/astc", flat_surface, MTLPixelFormat::ASTC_4x4_LDR, [64, 64], read, managed),
            ("one-plane/etc2", flat_surface, MTLPixelFormat::ETC2_RGB8, [64, 64], read, managed),
            ("one-plane/eac", flat_surface, MTLPixelFormat::EAC_R11Unorm, [64, 64], read, managed),
            ("one-plane/pvrtc", flat_surface, raw(166), [64, 64], read, managed),
            ("one-plane/b5g6r5", flat_surface, MTLPixelFormat::B5G6R5Unorm, [64, 64], read, managed),
            ("one-plane/ycbcr-420", flat_surface, raw(500), [64, 64], read, managed),
            ("one-plane/ycbcr-420-odd", flat_surface, raw(500), [63, 63], read, managed),
            ("one-plane/ycbcr-420-odd-target", flat_surface, raw(500), [63, 63], target, managed),
            ("luma/bc1", luma, bc1, [64, 64], read, managed),
            ("luma/ycbcr-420-odd", luma, raw(500), [63, 63], read, managed),
            ("luma/ycbcr-420-odd-target", luma, raw(500), [63, 63], target, managed),
            ("luma/ycbcr-420-odd-high-target", luma, raw(500), [64, 63], target, managed),
            ("luma/ycbcr-420-odd-wide-target", luma, raw(500), [63, 64], target, managed),
            ("luma/ycbcr-420-odd-written", luma, raw(500), [63, 63], written, managed),
            ("luma/ycbcr-420-even-target", luma, raw(500), [62, 62], target, managed),
            ("luma/ycbcr-420-target", luma, raw(500), [64, 64], target, managed),
            ("luma/ycbcr-422-odd-high-target", luma, raw(502), [64, 63], target, managed),
            ("luma/ycbcr-444-odd-target", luma, raw(503), [63, 63], target, managed),
            ("luma/xr10-odd-target", luma, raw(550), [63, 63], target, managed),
            ("chroma/ycbcr-420-odd-target", chroma, raw(500), [31, 31], target, managed),
        ];
        let mut facts = Facts::new();
        for (name, (over, plane), format, size, usage, storage) in cells {
            let descriptor = flat(format, size);
            descriptor.setUsage(usage);
            descriptor.setStorageMode(storage);
            // SAFETY: the device answers it, of a descriptor, a surface and one of its planes, and
            // answers a texture the caller owns or nil.
            let texture: Option<Texture> = unsafe {
                msg_send![
                    device,
                    newTextureWithDescriptor: &*descriptor,
                    iosurface: over.as_ptr(),
                    plane: plane as usize,
                ]
            };
            facts = facts.truth(format!("{name}/made"), texture.is_some());
        }
        Ok(facts)
    }

    /// [`crate::consumers_calls::ConsumersCall::TwoPlaneTextures`].
    pub(super) fn two_plane_textures(&self) -> Answer<Facts> {
        /// The Y'CbCr formats of two planes, the extended-range ones and the unspecialized one,
        /// which is no format of a texture.
        const FORMATS: [usize; 28] = [
            500, 502, 503, 505, 506, 507, 508, 509, 510, 520, 522, 523, 525, 526, 527, 528, 529,
            530, 540, 541, 542, 543, 544, 545, 550, 551, 263, 80,
        ];
        let descriptor = MTLHeapDescriptor::new();
        descriptor.setStorageMode(MTLStorageMode::Private);
        descriptor.setSize(16 << 20);
        let heap = some(self.device.newHeapWithDescriptor(&descriptor), "NewHeap")?;
        let mut facts = Facts::new();
        for format in FORMATS {
            let descriptor = flat(MTLPixelFormat(format), [64, 64]);
            descriptor.setUsage(MTLTextureUsage::ShaderRead);
            descriptor.setStorageMode(MTLStorageMode::Private);
            let of_the_device = self.device.newTextureWithDescriptor(&descriptor);
            let of_a_heap = heap.newTextureWithDescriptor(&descriptor);
            facts = facts
                .truth(format!("{format}/made"), of_the_device.is_some())
                .truth(format!("{format}/made-in-a-heap"), of_a_heap.is_some());
        }
        Ok(facts)
    }

    /// [`crate::consumers_calls::ConsumersCall::TexturePlaces`].
    pub(super) fn texture_places(&self) -> Answer<Facts> {
        const OFFSET: usize = 512;
        const ROW: usize = 256;
        let compressed = |facts: Facts, name: &str, texture: &Texture| -> Answer<Facts> {
            let selector = sel!(isCompressed);
            require_selector(&**texture, selector, "MTLTexture isCompressed")?;
            // SAFETY: private: the texture answers it, of no argument and a BOOL.
            let compressed: bool = unsafe { msg_send![&**texture, isCompressed] };
            Ok(facts.truth(format!("{name}/compressed"), compressed))
        };
        let told = |facts: Facts, name: &str, texture: &Texture| -> Answer<Facts> {
            require_selector(&**texture, sel!(numFaces), "MTLTexture numFaces")?;
            // SAFETY: private: the texture answers it, of no argument and a count.
            let faces: usize = unsafe { msg_send![&**texture, numFaces] };
            Ok(facts
                .count(
                    format!("{name}/buffer-offset"),
                    texture.bufferOffset() as u64,
                )
                .count(
                    format!("{name}/buffer-bytes-per-row"),
                    texture.bufferBytesPerRow() as u64,
                )
                .count(
                    format!("{name}/surface-plane"),
                    texture.iosurfacePlane() as u64,
                )
                .count(format!("{name}/faces"), faces as u64))
        };
        let root = |texture: &Texture| -> Option<Retained<AnyObject>> {
            // Deprecated, so sent by name.
            // SAFETY: the texture answers it, of no argument, and an object or nil.
            unsafe { msg_send![&**texture, rootResource] }
        };
        let whole = NSRange::new(0, 1);
        let view = |texture: &Texture| {
            // SAFETY: the texture's one level and slice.
            some(
                unsafe {
                    texture.newTextureViewWithPixelFormat_textureType_levels_slices(
                        texture.pixelFormat(),
                        objc2_metal::MTLTextureType::Type2D,
                        whole,
                        whole,
                    )
                },
                "NewTextureView",
            )
        };
        let mut facts = Facts::new();
        let buffer = self.shared(OFFSET + ROW * 8)?;
        let descriptor = flat(MTLPixelFormat::R32Uint, [16, 8]);
        descriptor.setStorageMode(MTLStorageMode::Shared);
        let over = buffer.newTextureWithDescriptor_offset_bytesPerRow(&descriptor, OFFSET, ROW);
        let over = some(over, "NewTextureOverBuffer")?;
        let own = some(
            self.device.newTextureWithDescriptor(&descriptor),
            "NewTexture",
        )?;
        let surface = two_planes()?;
        let descriptor = flat(MTLPixelFormat::RG8Unorm, [32; 2]);
        descriptor.setStorageMode(MTLStorageMode::Shared);
        let plane = self.texture_of_surface(&descriptor, &surface, 1)?;
        for (name, texture) in [("over-a-buffer", &over), ("plane", &plane), ("own", &own)] {
            let through = view(texture)?;
            let viewed = format!("{name}/view");
            facts = told(facts, name, texture)?;
            facts = told(facts, &viewed, &through)?;
            // Memory of its own may hold its texels compressed or not, by the GPU.
            if name != "own" {
                facts = compressed(facts, name, texture)?;
                facts = compressed(facts, &viewed, &through)?;
            }
            let buffer_of =
                |texture: &Texture| texture.buffer().is_some_and(|held| one(&*held, &*buffer));
            let root_of = |texture: &Texture, of: *const AnyObject| {
                root(texture).is_some_and(|held| std::ptr::eq(Retained::as_ptr(&held), of))
            };
            let itself = Retained::as_ptr(texture).cast::<AnyObject>();
            let the_buffer = Retained::as_ptr(&buffer).cast::<AnyObject>();
            facts = facts
                .truth(format!("{name}/of-the-buffer"), buffer_of(texture))
                .truth(format!("{viewed}/of-the-buffer"), buffer_of(&through))
                .truth(format!("{name}/no-root"), root(texture).is_none())
                .truth(
                    format!("{name}/root-is-the-buffer"),
                    root_of(texture, the_buffer),
                )
                .truth(
                    format!("{viewed}/root-is-the-buffer"),
                    root_of(&through, the_buffer),
                )
                .truth(
                    format!("{viewed}/root-is-the-texture"),
                    root_of(&through, itself),
                );
        }
        for (name, kind) in [
            ("cube", objc2_metal::MTLTextureType::TypeCube),
            ("cubes", objc2_metal::MTLTextureType::TypeCubeArray),
            ("layers", objc2_metal::MTLTextureType::Type2DArray),
        ] {
            let descriptor = flat(MTLPixelFormat::R32Uint, [16; 2]);
            descriptor.setTextureType(kind);
            descriptor.setStorageMode(MTLStorageMode::Shared);
            if name != "cube" {
                // SAFETY: two cubes or two layers, which every device takes.
                unsafe { descriptor.setArrayLength(2) };
            }
            let texture = some(
                self.device.newTextureWithDescriptor(&descriptor),
                "NewTexture",
            )?;
            facts = told(facts, name, &texture)?;
        }
        Ok(facts)
    }

    /// [`crate::consumers_calls::ConsumersCall::DescribedCommandBuffers`].
    pub(super) fn described_command_buffers(&self) -> Answer<Facts> {
        let queue = new_queue(&self.device)?;
        let source = self.shared(BYTES)?;
        super::api_probes::write_words(&source, 0, &ramp(5, WORDS));
        let descriptor = MTLCommandBufferDescriptor::new();
        let mut facts = Facts::new()
            .truth("as-made/retains", descriptor.retainedReferences())
            .count("as-made/error-options", descriptor.errorOptions().0 as u64);
        let status = MTLCommandBufferErrorOption::EncoderExecutionStatus;
        for (name, retains, options) in [
            ("retained", true, MTLCommandBufferErrorOption::None),
            ("unretained", false, MTLCommandBufferErrorOption::None),
            ("told-of-its-encoders", true, status),
            ("both", false, status),
        ] {
            descriptor.setRetainedReferences(retains);
            descriptor.setErrorOptions(options);
            let command_buffer = some(
                queue.commandBufferWithDescriptor(&descriptor),
                "CommandBufferWithDescriptor",
            )?;
            // The descriptor is read as the buffer is made.
            descriptor.setRetainedReferences(!retains);
            let into = self.shared(BYTES)?;
            let blit = some(
                command_buffer
                    .blitCommandEncoderWithDescriptor(&MTLBlitPassDescriptor::blitPassDescriptor()),
                "BlitCommandEncoderWithDescriptor",
            )?;
            // SAFETY: both buffers hold the bytes, and live past the wait below.
            unsafe {
                blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    &source, 0, &into, 0, BYTES,
                );
            }
            blit.endEncoding();
            let ended = super::api_probes::run(&command_buffer);
            facts = facts
                .truth(
                    format!("{name}/retains"),
                    command_buffer.retainedReferences(),
                )
                .count(
                    format!("{name}/error-options"),
                    command_buffer.errorOptions().0 as u64,
                )
                .value(format!("{name}/status"), ended.value())
                .truth(format!("{name}/no-error"), command_buffer.error().is_none())
                .bytes(format!("{name}/words"), shared_bytes(&into, BYTES as u64));
        }
        let plain = some(queue.commandBuffer(), "CommandBuffer")?;
        let unretained = some(
            queue.commandBufferWithUnretainedReferences(),
            "CommandBufferWithUnretainedReferences",
        )?;
        for (name, command_buffer) in [("plain", &plain), ("plain-unretained", &unretained)] {
            facts = facts
                .truth(
                    format!("{name}/retains"),
                    command_buffer.retainedReferences(),
                )
                .count(
                    format!("{name}/error-options"),
                    command_buffer.errorOptions().0 as u64,
                );
        }
        Ok(facts)
    }

    /// [`crate::consumers_calls::ConsumersCall::LibrariesByHandler`].
    pub(super) fn libraries_by_handler(&self) -> Answer<Facts> {
        type Handler = dyn Fn(*mut ProtocolObject<dyn MTLLibrary>, *mut NSError);
        let handed =
            |facts: Facts, name: &str, make: &dyn Fn(&block2::RcBlock<Handler>)| -> Answer<Facts> {
                let (sender, calls) = mpsc::channel::<Handed>();
                let handler: block2::RcBlock<Handler> = block2::RcBlock::new(
                    move |library: *mut ProtocolObject<dyn MTLLibrary>, error: *mut NSError| {
                        // SAFETY: Metal hands the handler each object, alive for the call, or nil.
                        let (library, error) = unsafe { (library.as_ref(), error.as_ref()) };
                        let _ = sender.send((
                            library.map(names),
                            error.map(|error| (error.domain().to_string(), error.code() as u64)),
                        ));
                    },
                );
                make(&handler);
                let (library, error) = calls
                    .recv_timeout(BOUND)
                    .map_err(|_| Failure::named("CompletionHandler", "it never ran"))?;
                // A second call, if Metal made one, would follow the first at once.
                let again = calls.recv_timeout(Duration::from_millis(50)).is_ok();
                let mut facts = facts
                    .truth(format!("{name}/called-again"), again)
                    .value(
                        format!("{name}/functions"),
                        library.unwrap_or_else(|| Value::unit_variant("None")),
                    )
                    .truth(format!("{name}/an-error"), error.is_some());
                if let Some((domain, code)) = error {
                    facts = facts
                        .value(format!("{name}/domain"), Value::Lines(vec![domain]))
                        .count(format!("{name}/code"), code);
                }
                Ok(facts)
            };
        let mut facts = Facts::new();
        for (name, source) in [
            ("source", STITCHABLE),
            ("source-with-a-warning", WARNED),
            ("source-refused", REFUSED),
        ] {
            facts = handed(facts, name, &|handler| {
                // SAFETY: Metal copies the block, whose captures are the sender alone.
                unsafe {
                    self.device.newLibraryWithSource_options_completionHandler(
                        &NSString::from_str(source),
                        None,
                        block2::RcBlock::as_ptr(handler),
                    );
                }
            })?;
        }
        let library = made(self.compiled(STITCHABLE), "NewLibrary")?;
        let of = [
            some(named(&library, "cc_added"), "NewFunction")?,
            some(named(&library, "cc_scaled"), "NewFunction")?,
        ];
        let descriptor = MTLStitchedLibraryDescriptor::new();
        descriptor.setFunctionGraphs(&NSArray::from_retained_slice(&[graph(Other::Nothing)]));
        // SAFETY: each is a stitchable function of this device.
        unsafe { descriptor.setFunctions(&NSArray::from_retained_slice(&of)) };
        handed(facts, "stitched", &|handler| {
            // SAFETY: as above.
            unsafe {
                self.device
                    .newLibraryWithStitchedDescriptor_completionHandler(
                        &descriptor,
                        block2::RcBlock::as_ptr(handler),
                    );
            }
        })
    }

    /// [`crate::consumers_calls::ConsumersCall::LibraryPlaces`].
    pub(super) fn library_places(&self) -> Answer<Facts> {
        let written = |error: std::io::Error| Failure::named("Scratch", error.to_string());
        let dir = self.scratch.dir().join("cc places");
        let (bundle, empty) = (dir.join("held.bundle"), dir.join("empty.bundle"));
        let resources = bundle.join("Contents/Resources");
        std::fs::create_dir_all(&resources).map_err(written)?;
        std::fs::create_dir_all(empty.join("Contents/Resources")).map_err(written)?;
        let (source, library) = (dir.join("cc_read.metal"), dir.join("cc_read.metallib"));
        std::fs::write(&source, READS_BY_ADDRESS).map_err(written)?;
        super::xcrun(
            "metal",
            &["-o".as_ref(), library.as_os_str(), source.as_os_str()],
        )
        .map_err(|error| Failure::named("Metal", error))?;
        std::fs::copy(&library, resources.join("default.metallib")).map_err(written)?;
        let device = &*self.device;
        let of_file = |path: &std::path::Path| -> Result<Library, Retained<NSError>> {
            let path = NSString::from_str(&path.to_string_lossy());
            // Deprecated, so sent by name.
            // SAFETY: the device answers it, of a path and an error's place, and answers a library
            // the caller owns or nil with the error.
            unsafe { msg_send![device, newLibraryWithFile: &*path, error: _] }
        };
        let of_bundle = |path: &std::path::Path| -> Answer<_> {
            let path = NSString::from_str(&path.to_string_lossy());
            let bundle = some(NSBundle::bundleWithPath(&path), "NSBundle")?;
            Ok(device.newDefaultLibraryWithBundle_error(&bundle))
        };
        let of_the_file = made(of_file(&library), "NewLibraryWithFile")?;
        let of_the_bundle = made(of_bundle(&bundle)?, "NewDefaultLibraryWithBundle")?;
        let mut facts = Facts::new()
            .value("file/functions", names(&of_the_file))
            .value("bundle/functions", names(&of_the_bundle));
        facts = refused(facts, "no-file", of_file(&dir.join("none.metallib")));
        facts = refused(facts, "bundle-of-no-library", of_bundle(&empty)?);

        // An encoder of the binding the pipeline's reflection tells, beside the function's own.
        let function = some(named(&of_the_file, "cc_read"), "NewFunction")?;
        let descriptor = MTLComputePipelineDescriptor::new();
        descriptor.setComputeFunction(Some(&function));
        let mut reflection = None;
        made(
            device.newComputePipelineStateWithDescriptor_options_reflection_error(
                &descriptor,
                MTLPipelineOption::BindingInfo | MTLPipelineOption::BufferTypeInfo,
                Some(&mut reflection),
            ),
            "NewComputePipelineState",
        )?;
        let bindings = some(reflection, "ComputePipelineReflection")?.bindings();
        let binding = some(
            bindings.iter().find(|binding| binding.index() == 0),
            "BufferBinding",
        )?;
        let binding: &ProtocolObject<dyn MTLBufferBinding> =
            super::conforming(&binding, c"MTLBufferBinding")?;
        let of_binding = device.newArgumentEncoderWithBufferBinding(binding);
        // SAFETY: buffer index 0 is the kernel's argument buffer.
        let of_function = unsafe { function.newArgumentEncoderWithBufferIndex(0) };
        let words = self.shared(BYTES)?;
        let mut encoded = Vec::new();
        for encoder in [&of_binding, &of_function] {
            let held = self.shared(encoder.encodedLength().max(16))?;
            // SAFETY: `held` holds the encoder's length, and index 0 is the struct's one member.
            unsafe {
                encoder.setArgumentBuffer_offset(Some(&held), 0);
                encoder.setBuffer_offset_atIndex(Some(&words), 16, 0);
            }
            encoded.push(shared_bytes(&held, encoder.encodedLength() as u64));
        }
        Ok(facts
            .count(
                "encoder-of-a-binding/length",
                of_binding.encodedLength() as u64,
            )
            .count(
                "encoder-of-a-binding/alignment",
                of_binding.alignment() as u64,
            )
            .truth(
                "encoder-of-a-binding/encodes-as-the-function-s",
                encoded[0] == encoded[1],
            ))
    }

    /// [`crate::consumers_calls::ConsumersCall::LayerDrawables`]. The layer lies in no window: it
    /// shows nothing, and hands out drawables as one in a window does.
    pub(super) fn layer_drawables(&self) -> Answer<Facts> {
        const SIZE: [usize; 2] = [32, 16];
        const LENGTH: usize = 4 * SIZE[0] * SIZE[1];
        let class = some(AnyClass::get(c"CAMetalLayer"), "CAMetalLayer")?;
        // SAFETY: the class answers `layer`, of no argument and a layer; and a layer each setter
        // here, of the type given.
        let layer: Retained<AnyObject> = unsafe { msg_send![class, layer] };
        unsafe {
            let () = msg_send![&*layer, setDevice: &*self.device];
            let () = msg_send![&*layer, setPixelFormat: MTLPixelFormat::BGRA8Unorm];
            let () = msg_send![&*layer, setDrawableSize: NSSize::new(32.0, 16.0)];
            let () = msg_send![&*layer, setFramebufferOnly: false];
            let () = msg_send![&*layer, setMaximumDrawableCount: 3usize];
            let () = msg_send![&*layer, setAllowsNextDrawableTimeout: true];
        }
        // SAFETY: the layer answers it, of no argument, and a drawable or nil.
        let next = || -> Option<Drawable> { unsafe { msg_send![&*layer, nextDrawable] } };
        // SAFETY: a layer's drawable answers it, of no argument and its texture.
        let texture_of =
            |drawable: &Drawable| -> Texture { unsafe { msg_send![&**drawable, texture] } };
        let queue = new_queue(&self.device)?;
        let mut facts = Facts::new();
        let mut last = None;
        for (name, red, way) in [
            ("presented", 1.0, 0),
            ("presented-at-a-time", 0.6, 1),
            ("presented-after-a-duration", 0.2, 2),
            ("presented-by-itself", 0.0, 3),
        ] {
            facts = autoreleasepool(|_| -> Answer<Facts> {
                let drawable = some(next(), "NextDrawable")?;
                let texture = texture_of(&drawable);
                let id = drawable.drawableID();
                let rises = last.is_none_or(|last| id > last);
                last = Some(id);
                let command_buffer = some(queue.commandBuffer(), "CommandBuffer")?;
                let pass = MTLRenderPassDescriptor::renderPassDescriptor();
                // SAFETY: index 0 is an attachment every pass has.
                let color = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
                color.setTexture(Some(&texture));
                color.setLoadAction(MTLLoadAction::Clear);
                color.setStoreAction(MTLStoreAction::Store);
                color.setClearColor(MTLClearColor {
                    red,
                    green: 0.2,
                    blue: 1.0,
                    alpha: 1.0,
                });
                some(
                    command_buffer.renderCommandEncoderWithDescriptor(&pass),
                    "RenderCommandEncoder",
                )?
                .endEncoding();
                let into = self.shared(LENGTH)?;
                let blit = super::blit_encoder(&command_buffer)?;
                // SAFETY: the texture's one level, whole, into a buffer that holds its rows.
                unsafe {
                    blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
                        &texture,
                        0,
                        0,
                        MTLOrigin { x: 0, y: 0, z: 0 },
                        MTLSize { width: SIZE[0], height: SIZE[1], depth: 1 },
                        &into,
                        0,
                        4 * SIZE[0],
                        LENGTH,
                    );
                }
                blit.endEncoding();
                match way {
                    0 => command_buffer.presentDrawable(&drawable),
                    1 => command_buffer.presentDrawable_atTime(&drawable, 0.0),
                    2 => command_buffer.presentDrawable_afterMinimumDuration(&drawable, 0.0),
                    _ => {}
                }
                let status = super::api_probes::run(&command_buffer);
                if way == 3 {
                    drawable.present();
                }
                Ok(std::mem::take(&mut facts)
                    .value(format!("{name}/status"), status.value())
                    .truth(format!("{name}/a-later-number"), rises)
                    .value(
                        format!("{name}/size"),
                        Value::List(vec![
                            Value::Uint(texture.width() as u64),
                            Value::Uint(texture.height() as u64),
                        ]),
                    )
                    .count(format!("{name}/format"), texture.pixelFormat().0 as u64)
                    .truth(
                        format!("{name}/framebuffer-only"),
                        texture.isFramebufferOnly(),
                    )
                    .bytes(format!("{name}/texels"), shared_bytes(&into, LENGTH as u64)))
            })?;
        }
        // SAFETY: as the setters above.
        unsafe {
            let () = msg_send![&*layer, setDrawableSize: NSSize::new(24.0, 40.0)];
            let () = msg_send![&*layer, setFramebufferOnly: true];
        }
        autoreleasepool(|_| -> Answer<Facts> {
            let held: Vec<Drawable> = (0..3).filter_map(|_| next()).collect();
            let sizes = (held.iter())
                .map(|drawable| {
                    let texture = texture_of(drawable);
                    Value::List(vec![
                        Value::Uint(texture.width() as u64),
                        Value::Uint(texture.height() as u64),
                        Value::Bool(texture.isFramebufferOnly()),
                    ])
                })
                .collect();
            let apart = (held.iter().enumerate()).all(|(at, drawable)| {
                (held[..at].iter()).all(|other| !one(&*texture_of(other), &*texture_of(drawable)))
            });
            Ok(std::mem::take(&mut facts)
                .count("three-held/given", held.len() as u64)
                .value("three-held/sizes", Value::List(sizes))
                .truth("three-held/each-a-texture-of-its-own", apart))
        })
    }
}
