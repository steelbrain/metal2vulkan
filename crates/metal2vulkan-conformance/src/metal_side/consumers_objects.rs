//! Metal's side of the calls of [`crate::consumers_calls`] that answer of an object: a stitched
//! library in an archive, a compute descriptor's strategies, and the private ones of textures,
//! libraries, devices and surfaces.

use super::consumers_calls::{made, refused, some, Buffer, Function, Library};
use super::{
    command_buffer_of, file_url, new_queue, require_selector, shared_bytes, size, MetalSide,
};
use crate::api_probes::Facts;
use crate::case::{Answer, Failure};
use crate::consumers_calls::{REFUSABLE, STITCHABLE, WORDS};
use crate::transcript::Value;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2::{msg_send, sel, AnyThread};
use objc2_foundation::{NSArray, NSError, NSInteger, NSRange, NSString};
use objc2_metal::{
    MTLBinaryArchive, MTLBinaryArchiveDescriptor, MTLBlitCommandEncoder, MTLBuffer,
    MTLCommandBuffer, MTLCommandEncoder, MTLComputePipelineDescriptor, MTLDevice,
    MTLFunctionStitchingAttribute, MTLFunctionStitchingAttributeAlwaysInline,
    MTLFunctionStitchingFunctionNode, MTLFunctionStitchingGraph, MTLFunctionStitchingInputNode,
    MTLFunctionStitchingNode, MTLGPUFamily, MTLIndirectCommandBufferDescriptor,
    MTLIndirectCommandType, MTLLibrary, MTLLinkedFunctions, MTLOrigin, MTLPipelineOption,
    MTLPixelFormat, MTLPurgeableState, MTLRegion, MTLResource, MTLResourceOptions, MTLSize,
    MTLStitchedLibraryDescriptor, MTLStitchedLibraryOptions, MTLStorageMode, MTLTexture,
    MTLTextureDescriptor, MTLTextureType, MTLTextureUsage,
};
use std::ptr::NonNull;

type Graph = Retained<MTLFunctionStitchingGraph>;
type Texture = Retained<ProtocolObject<dyn MTLTexture>>;

/// How the graph of [`MetalSide::stitched_in_archive`] differs from the archived one.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Other {
    Nothing,
    Name,
    Arguments,
    Attribute,
}

/// The graph of a function of two words: `(a + b) * 3 + b`, or `b + (a + b) * 3` for
/// [`Other::Arguments`], which is the same number by another graph.
pub(super) fn graph(other: Other) -> Graph {
    let input = |at: usize| {
        // SAFETY: the graph's function takes two arguments.
        unsafe {
            MTLFunctionStitchingInputNode::initWithArgumentIndex(
                MTLFunctionStitchingInputNode::alloc(),
                at,
            )
        }
    };
    type Node = ProtocolObject<dyn MTLFunctionStitchingNode>;
    let node = |named: &str, arguments: &[&Node]| {
        MTLFunctionStitchingFunctionNode::initWithName_arguments_controlDependencies(
            MTLFunctionStitchingFunctionNode::alloc(),
            &NSString::from_str(named),
            &NSArray::from_slice(arguments),
            &NSArray::new(),
        )
    };
    let (a, b) = (input(0), input(1));
    let sum = node(
        "cc_added",
        &[ProtocolObject::from_ref(&*a), ProtocolObject::from_ref(&*b)],
    );
    let scaled = node("cc_scaled", &[ProtocolObject::from_ref(&*sum)]);
    let mut last: [&Node; 2] = [
        ProtocolObject::from_ref(&*scaled),
        ProtocolObject::from_ref(&*b),
    ];
    if other == Other::Arguments {
        last.reverse();
    }
    let whole = node("cc_added", &last);
    let inline = MTLFunctionStitchingAttributeAlwaysInline::new();
    let inline: &ProtocolObject<dyn MTLFunctionStitchingAttribute> =
        ProtocolObject::from_ref(&*inline);
    let attributes = match other {
        Other::Attribute => NSArray::from_slice(&[inline]),
        _ => NSArray::new(),
    };
    let name = match other {
        Other::Name => "cc_other_graph",
        _ => "cc_graph",
    };
    MTLFunctionStitchingGraph::initWithFunctionName_nodes_outputNode_attributes(
        MTLFunctionStitchingGraph::alloc(),
        &NSString::from_str(name),
        &NSArray::from_slice(&[&*sum, &*scaled]),
        Some(&whole),
        &attributes,
    )
}

/// What `function` answers for `name`.
pub(super) fn named(library: &ProtocolObject<dyn MTLLibrary>, name: &str) -> Option<Function> {
    library.newFunctionWithName(&NSString::from_str(name))
}

/// The names of a library's functions, in the order of their names: the order Metal lists them in
/// is its own.
pub(super) fn names(library: &ProtocolObject<dyn MTLLibrary>) -> Value {
    let mut names: Vec<String> = (library.functionNames().iter())
        .map(|name| name.to_string())
        .collect();
    names.sort();
    Value::Lines(names)
}

/// Whether two references name one object.
fn same(a: &Function, b: &Function) -> bool {
    std::ptr::addr_eq(Retained::as_ptr(a), Retained::as_ptr(b))
}

/// The descriptor of a 2D texture.
pub(super) fn flat(format: MTLPixelFormat, extent: [usize; 2]) -> Retained<MTLTextureDescriptor> {
    // SAFETY: the constructor reads only the format and the size it is given.
    unsafe {
        MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
            format, extent[0], extent[1], false,
        )
    }
}

impl MetalSide {
    /// [`crate::consumers_calls::ConsumersCall::PurgeableKinds`].
    pub(super) fn purgeable_kinds(&self) -> Answer<Facts> {
        const SIDE: usize = 512;
        const LENGTH: usize = 4 * SIDE * SIDE;
        /// The largest page of any Mac.
        const PAGE: usize = 16 << 10;
        let device = &self.device;
        let layout = std::alloc::Layout::from_size_align(LENGTH, PAGE)
            .map_err(|why| Failure::named("Layout", why.to_string()))?;
        // SAFETY: the layout is not empty. The pages are the process's to its end: the buffer over
        // them may outlive this call.
        let pages = NonNull::new(unsafe { std::alloc::alloc_zeroed(layout) });
        let pages = some(pages, "alloc_zeroed")?.cast();
        // SAFETY: whole pages the program keeps and nothing else uses.
        let over_pages = unsafe {
            device.newBufferWithBytesNoCopy_length_options_deallocator(
                pages,
                LENGTH,
                MTLResourceOptions::StorageModeShared,
                None,
            )
        };
        let over_pages = some(over_pages, "NewBufferWithBytesNoCopy")?;
        let descriptor = flat(MTLPixelFormat::R32Uint, [SIDE; 2]);
        descriptor.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::PixelFormatView);
        descriptor.setStorageMode(MTLStorageMode::Private);
        let whole = some(device.newTextureWithDescriptor(&descriptor), "NewTexture")?;
        let view = some(
            whole.newTextureViewWithPixelFormat(MTLPixelFormat::R32Float),
            "NewTextureView",
        )?;
        let under = self.shared(LENGTH)?;
        descriptor.setStorageMode(MTLStorageMode::Shared);
        let over = under.newTextureWithDescriptor_offset_bytesPerRow(&descriptor, 0, 4 * SIDE);
        let over = some(over, "NewTextureOverBuffer")?;
        let commands = MTLIndirectCommandBufferDescriptor::new();
        commands.setCommandTypes(MTLIndirectCommandType::Draw);
        // SAFETY: a count of commands every device takes.
        let commands = unsafe {
            device.newIndirectCommandBufferWithDescriptor_maxCommandCount_options(
                &commands,
                64,
                MTLResourceOptions::StorageModePrivate,
            )
        };
        let commands = some(commands, "NewIndirectCommandBuffer")?;
        let kinds: [(&str, &ProtocolObject<dyn MTLResource>); 4] = [
            ("buffer-over-pages", ProtocolObject::from_ref(&*over_pages)),
            ("view", ProtocolObject::from_ref(&*view)),
            ("texture-over-a-buffer", ProtocolObject::from_ref(&*over)),
            (
                "indirect-command-buffer",
                ProtocolObject::from_ref(&*commands),
            ),
        ];
        let mut facts = Facts::new();
        for (kind, resource) in kinds {
            for (step, state) in [
                ("asked-as-made", MTLPurgeableState::KeepCurrent),
                ("made-volatile", MTLPurgeableState::Volatile),
                ("asked-volatile", MTLPurgeableState::KeepCurrent),
                ("emptied", MTLPurgeableState::Empty),
                ("asked-emptied", MTLPurgeableState::KeepCurrent),
                ("taken-back", MTLPurgeableState::NonVolatile),
                ("asked-taken-back", MTLPurgeableState::KeepCurrent),
            ] {
                let answered = resource.setPurgeableState(state);
                facts = facts.count(format!("{kind}/{step}"), answered.0 as u64);
            }
        }
        Ok(facts)
    }

    /// [`crate::consumers_calls::ConsumersCall::StitchedInArchive`].
    pub(super) fn stitched_in_archive(&self) -> Answer<Facts> {
        let device = &self.device;
        let library = made(self.compiled(STITCHABLE), "NewLibrary")?;
        let function = |name: &str| some(named(&library, name), "NewFunction");
        let of = [function("cc_added")?, function("cc_scaled")?];
        let turned = [of[1].clone(), of[0].clone()];
        let archive = made(
            device.newBinaryArchiveWithDescriptor_error(&MTLBinaryArchiveDescriptor::new()),
            "NewBinaryArchive",
        )?;
        let descriptor = |other: Other, functions: &[Function], archived: bool| {
            let descriptor = MTLStitchedLibraryDescriptor::new();
            descriptor.setFunctionGraphs(&NSArray::from_retained_slice(&[graph(other)]));
            // SAFETY: each is a stitchable function of this device.
            unsafe { descriptor.setFunctions(&NSArray::from_retained_slice(functions)) };
            if archived {
                descriptor.setBinaryArchives(&NSArray::from_retained_slice(std::slice::from_ref(
                    &archive,
                )));
                descriptor.setOptions(MTLStitchedLibraryOptions::FailOnBinaryArchiveMiss);
            }
            descriptor
        };
        let find = |other: Other, functions: &[Function]| {
            device.newLibraryWithStitchedDescriptor_error(&descriptor(other, functions, true))
        };
        let mut facts = refused(Facts::new(), "before-the-add", find(Other::Nothing, &of));
        facts = facts.truth(
            "add/answered",
            (archive.addLibraryWithDescriptor_error(&descriptor(Other::Nothing, &of, false)))
                .is_ok(),
        );
        for (name, functions) in [("found", &of), ("found-functions-turned", &turned)] {
            let found = made(
                find(Other::Nothing, functions),
                "NewLibraryWithStitchedDescriptor",
            )?;
            let linked = MTLLinkedFunctions::new();
            linked.setFunctions(Some(&NSArray::from_retained_slice(&[some(
                named(&found, "cc_graph"),
                "NewFunction",
            )?])));
            let pipeline = MTLComputePipelineDescriptor::new();
            pipeline.setComputeFunction(Some(&*function("cc_through")?));
            pipeline.setLinkedFunctions(Some(&linked));
            let (status, words) = self.written_with(&pipeline, WORDS as u32)?;
            facts = facts
                .value(format!("{name}/functions"), names(&found))
                .value(format!("{name}/status"), status.value())
                .bytes(format!("{name}/words"), words);
        }
        for (name, other) in [
            ("another-name", Other::Name),
            ("other-arguments", Other::Arguments),
            ("another-attribute", Other::Attribute),
        ] {
            facts = refused(facts, name, find(other, &of));
        }
        Ok(facts)
    }

    /// [`crate::consumers_calls::ConsumersCall::ProgressAndRelief`].
    pub(super) fn progress_and_relief(&self) -> Answer<Facts> {
        let library = made(self.compiled(REFUSABLE), "NewLibrary")?;
        let kernel = some(named(&library, "cc_plain"), "NewFunction")?;
        let descriptor = MTLComputePipelineDescriptor::new();
        for (selector, name) in [
            (sel!(setForwardProgressUsage:), "setForwardProgressUsage:"),
            (sel!(setContentionRelief:), "setContentionRelief:"),
            (
                sel!(setOptimizeForPersistentKernel:),
                "setOptimizeForPersistentKernel:",
            ),
        ] {
            require_selector(&*descriptor, selector, name)?;
        }
        let told = |facts: Facts, name: &str| {
            // SAFETY: the descriptor answers the three, each of no argument: two enumerations of
            // `NSInteger` and a BOOL.
            let (progress, relief, persistent): (NSInteger, NSInteger, bool) = unsafe {
                (
                    msg_send![&*descriptor, forwardProgressUsage],
                    msg_send![&*descriptor, contentionRelief],
                    msg_send![&*descriptor, optimizeForPersistentKernel],
                )
            };
            facts
                .count(format!("{name}/progress"), progress as u64)
                .count(format!("{name}/relief"), relief as u64)
                .truth(format!("{name}/persistent"), persistent)
        };
        let mut facts = told(Facts::new(), "as-made");
        // Automatic, weak and SIMD-group-parallel progress; automatic relief and none.
        for (name, progress, relief, persistent) in [
            ("weak", 1isize, 0isize, false),
            ("simd-group-parallel", 2, 0, false),
            ("no-relief", 0, 1, false),
            ("persistent", 0, 0, true),
        ] {
            descriptor.setComputeFunction(Some(&*kernel));
            // SAFETY: the descriptor answers the three, each of the type its property has.
            unsafe {
                let () = msg_send![&*descriptor, setForwardProgressUsage: progress];
                let () = msg_send![&*descriptor, setContentionRelief: relief];
                let () = msg_send![&*descriptor, setOptimizeForPersistentKernel: persistent];
            }
            facts = told(facts, name);
            let state = made(
                (self.device).newComputePipelineStateWithDescriptor_options_reflection_error(
                    &descriptor,
                    MTLPipelineOption::None,
                    None,
                ),
                "NewComputePipelineState",
            )?;
            require_selector(
                &*state,
                sel!(forwardProgressUsage),
                "MTLComputePipelineState forwardProgressUsage",
            )?;
            // SAFETY: the state answers it, of no argument and an `NSInteger`.
            let answered: NSInteger = unsafe { msg_send![&*state, forwardProgressUsage] };
            facts = match progress {
                // Which one the framework chose is its own.
                0 => facts.truth(
                    format!("{name}/state-answers-a-strategy"),
                    (0..=2).contains(&answered),
                ),
                _ => facts.count(format!("{name}/state-progress"), answered as u64),
            };
            let (status, words) = self.written_with(&descriptor, WORDS as u32)?;
            facts = facts
                .value(format!("{name}/status"), status.value())
                .bytes(format!("{name}/words"), words);
        }
        descriptor.reset();
        Ok(told(facts, "reset"))
    }

    /// [`crate::consumers_calls::ConsumersCall::DrawableTextures`].
    pub(super) fn drawable_textures(&self) -> Answer<Facts> {
        let descriptor = flat(MTLPixelFormat::BGRA8Unorm, [16, 16]);
        descriptor.setUsage(MTLTextureUsage::RenderTarget);
        descriptor.setStorageMode(match self.device.supportsFamily(MTLGPUFamily::Apple1) {
            true => MTLStorageMode::Shared,
            false => MTLStorageMode::Managed,
        });
        // Over a surface, as a layer's are: an Apple GPU's driver ends the process at a
        // framebuffer-only texture of 16 by 16 texels in memory of its own (measured, M3 Max).
        let plane = crate::surface::PlaneSpec::new(0, [16; 2], 256, 4, 0);
        let surface =
            crate::metal_surface::Surface::single_plane(None, plane.plane, 4, plane.row_pitch, 0)
                .map_err(|why| Failure::named("IOSurfaceCreate", why))?;
        surface
            .is_as_asked(plane.plane, plane.row_pitch)
            .map_err(|why| Failure::named("SurfaceNotAsAsked", why))?;
        require_selector(
            &*descriptor,
            sel!(setFramebufferOnly:),
            "setFramebufferOnly:",
        )?;
        require_selector(&*descriptor, sel!(setIsDrawable:), "setIsDrawable:")?;
        let told = |facts: Facts, name: String, texture: &Texture| -> Answer<Facts> {
            require_selector(&**texture, sel!(isDrawable), "MTLTexture isDrawable")?;
            // SAFETY: the texture answers it, of no argument and a BOOL.
            let drawable: bool = unsafe { msg_send![&**texture, isDrawable] };
            Ok(facts
                .truth(
                    format!("{name}/framebuffer-only"),
                    texture.isFramebufferOnly(),
                )
                .truth(format!("{name}/drawable"), drawable))
        };
        let mut facts = Facts::new();
        for (name, only, drawable) in [
            ("neither", false, false),
            ("framebuffer-only", true, false),
            ("drawable", false, true),
            ("both", true, true),
        ] {
            // SAFETY: the descriptor answers both, each of a BOOL and nothing back.
            unsafe {
                let () = msg_send![&*descriptor, setFramebufferOnly: only];
                let () = msg_send![&*descriptor, setIsDrawable: drawable];
            }
            let texture = self.texture_of_surface(&descriptor, &surface, 0)?;
            facts = told(facts, name.to_string(), &texture)?;
            let view = some(
                texture.newTextureViewWithPixelFormat(MTLPixelFormat::BGRA8Unorm_sRGB),
                "NewTextureView",
            )?;
            facts = told(facts, format!("{name}/view-in-srgb"), &view)?;
            // SAFETY: the texture's one level and slice.
            let view = unsafe {
                texture.newTextureViewWithPixelFormat_textureType_levels_slices(
                    MTLPixelFormat::BGRA8Unorm,
                    MTLTextureType::Type2D,
                    NSRange::new(0, 1),
                    NSRange::new(0, 1),
                )
            };
            facts = told(
                facts,
                format!("{name}/view-of-a-range"),
                &some(view, "NewTextureView")?,
            )?;
        }
        Ok(facts)
    }

    /// [`crate::consumers_calls::ConsumersCall::LinearArray`].
    pub(super) fn linear_array(&self) -> Answer<Facts> {
        const EXTENT: [usize; 2] = [4, 3];
        const SLICES: usize = 3;
        const FIRST: usize = 128;
        const PITCH: usize = 32;
        const LENGTH: usize = 1024;
        /// The bytes of a slice's texels with nothing between its rows.
        const TIGHT: usize = 4 * EXTENT[0] * EXTENT[1];
        let shared = |length: usize| {
            let buffer = self.shared(length)?;
            // SAFETY: the buffer's own shared storage, whole, and no command uses it.
            unsafe { std::ptr::write_bytes(buffer.contents().as_ptr().cast::<u8>(), 0, length) };
            Ok::<Buffer, Failure>(buffer)
        };
        let whole = MTLRegion {
            origin: MTLOrigin { x: 0, y: 0, z: 0 },
            size: MTLSize {
                width: EXTENT[0],
                height: EXTENT[1],
                depth: 1,
            },
        };
        let texel = |slice: usize, at: usize| (0x20 * (slice + 1) + at) as u8;
        let mut facts = Facts::new();
        for per_image in [96usize, 128, 256] {
            let buffer = shared(LENGTH)?;
            let descriptor = flat(MTLPixelFormat::BGRA8Unorm, EXTENT);
            descriptor.setTextureType(MTLTextureType::Type2DArray);
            // SAFETY: a count of slices every device takes.
            unsafe { descriptor.setArrayLength(SLICES) };
            descriptor.setUsage(MTLTextureUsage::ShaderRead);
            descriptor.setStorageMode(MTLStorageMode::Shared);
            let selector = sel!(newLinearTextureWithDescriptor:offset:bytesPerRow:bytesPerImage:);
            require_selector(
                &*buffer,
                selector,
                "newLinearTextureWithDescriptor:offset:bytesPerRow:bytesPerImage:",
            )?;
            // SAFETY: the buffer answers it, of a descriptor and three unsigned words, and answers
            // a texture the caller owns; its slices end inside the buffer's 1,024 bytes.
            let texture: Option<Texture> = unsafe {
                msg_send![
                    &*buffer,
                    newLinearTextureWithDescriptor: &*descriptor,
                    offset: FIRST,
                    bytesPerRow: PITCH,
                    bytesPerImage: per_image,
                ]
            };
            let texture = some(texture, "NewLinearTexture")?;
            for slice in 0..SLICES {
                let mut texels: Vec<u8> = (0..TIGHT).map(|at| texel(slice, at % 32)).collect();
                let bytes = NonNull::from(texels.as_mut_slice()).cast();
                // SAFETY: `texels` holds the region's rows, and no command uses the texture.
                unsafe {
                    texture.replaceRegion_mipmapLevel_slice_withBytes_bytesPerRow_bytesPerImage(
                        whole,
                        0,
                        slice,
                        bytes,
                        4 * EXTENT[0],
                        TIGHT,
                    );
                }
            }
            // SAFETY: the texture's one level and its last slice.
            let last = unsafe {
                texture.newTextureViewWithPixelFormat_textureType_levels_slices(
                    MTLPixelFormat::BGRA8Unorm,
                    MTLTextureType::Type2D,
                    NSRange::new(0, 1),
                    NSRange::new(SLICES - 1, 1),
                )
            };
            let last = some(last, "NewTextureView")?;
            let into = shared(TIGHT * (SLICES + 1))?;
            let queue = new_queue(&self.device)?;
            let command_buffer = command_buffer_of(&queue)?;
            let blit = super::blit_encoder(&command_buffer)?;
            for at in 0..=SLICES {
                let (from, slice) = match at {
                    SLICES => (&last, 0),
                    _ => (&texture, at),
                };
                // SAFETY: a slice's texels, whole, into a buffer of one place for each copy.
                unsafe {
                    blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
                        from,
                        slice,
                        0,
                        whole.origin,
                        whole.size,
                        &into,
                        at * TIGHT,
                        4 * EXTENT[0],
                        TIGHT,
                    );
                }
            }
            blit.endEncoding();
            let status = super::api_probes::run(&command_buffer);
            let name = format!("{per_image}-bytes-an-image");
            facts = facts
                .count(format!("{name}/slices"), texture.arrayLength() as u64)
                .bytes(
                    format!("{name}/buffer"),
                    shared_bytes(&buffer, LENGTH as u64),
                )
                .value(format!("{name}/status"), status.value())
                .bytes(
                    format!("{name}/copied"),
                    shared_bytes(&into, (TIGHT * (SLICES + 1)) as u64),
                );
        }
        Ok(facts)
    }

    /// [`crate::consumers_calls::ConsumersCall::FunctionArray`].
    pub(super) fn function_array(&self) -> Answer<Facts> {
        let library = made(self.compiled(STITCHABLE), "NewLibrary")?;
        let added = some(named(&library, "cc_added"), "NewFunction")?;
        let scaled = some(named(&library, "cc_scaled"), "NewFunction")?;
        require_selector(
            &*self.device,
            sel!(newLibraryWithFunctionArray:error:),
            "newLibraryWithFunctionArray:error:",
        )?;
        let of = |functions: &[Function]| -> Result<Library, Retained<NSError>> {
            let functions = NSArray::from_retained_slice(functions);
            // SAFETY: the device answers it, of an array of functions and an error's place, and
            // answers a library the caller owns or nil with the error.
            unsafe { msg_send![&*self.device, newLibraryWithFunctionArray: &*functions, error: _] }
        };
        let held = made(
            of(&[added.clone(), scaled.clone()]),
            "NewLibraryWithFunctionArray",
        )?;
        let gives = |name: &str, function: &Function| {
            named(&held, name).is_some_and(|given| same(&given, function))
        };
        let mut facts = Facts::new()
            .value("library/functions", names(&held))
            .count("library/type", held.r#type().0 as u64)
            .truth("library/of-no-install-name", held.installName().is_none())
            .truth("library/gives-the-first", gives("cc_added", &added))
            .truth("library/gives-the-second", gives("cc_scaled", &scaled))
            .truth(
                "library/lacks-another",
                named(&held, "cc_through").is_none(),
            );
        facts = refused(
            facts,
            "another-by-constants",
            held.newFunctionWithName_constantValues_error(
                &NSString::from_str("cc_through"),
                &objc2_metal::MTLFunctionConstantValues::new(),
            ),
        );
        facts = refused(facts, "one-name-twice", of(&[added.clone(), added.clone()]));
        let file = std::env::temp_dir().join("cc-function-array.metallib");
        require_selector(&*held, sel!(serializeToURL:error:), "serializeToURL:error:")?;
        let url = file_url(&file)?;
        // SAFETY: the library answers it, of a URL and an error's place, and a BOOL.
        let written: Result<(), Retained<NSError>> =
            unsafe { msg_send![&*held, serializeToURL: &*url, error: _] };
        Ok(refused(facts, "serialized", written))
    }

    /// [`crate::consumers_calls::ConsumersCall::TargetArchitecture`].
    pub(super) fn target_architecture(&self) -> Answer<Facts> {
        let device = &*self.device;
        require_selector(
            device,
            sel!(targetDeviceArchitecture),
            "targetDeviceArchitecture",
        )?;
        let answered = || -> Option<Retained<AnyObject>> {
            // SAFETY: the device answers it, of no argument and an object.
            unsafe { msg_send![device, targetDeviceArchitecture] }
        };
        let architecture = some(answered(), "TargetDeviceArchitecture")?;
        // SAFETY: an object of this class, checked below by its name, answers each, of no
        // argument and a word of 32 bits.
        let of = |object: &AnyObject| -> Answer<[u32; 2]> {
            let class = object.class().name().to_string_lossy().into_owned();
            if class != "MTLTargetDeviceArchitecture" {
                return Err(Failure::named("AnotherClass", class));
            }
            unsafe { Ok([msg_send![object, cpuType], msg_send![object, subType]]) }
        };
        let first = of(&architecture)?;
        let again = of(&*some(answered(), "TargetDeviceArchitecture")?)?;
        Ok(Facts::new()
            .truth("architecture/of-a-cpu-type", first[0] != 0)
            .truth("architecture/the-same-again", first == again))
    }

    /// [`crate::consumers_calls::ConsumersCall::SurfaceOfTwoQueues`].
    pub(super) fn surface_of_two_queues(&self) -> Answer<Facts> {
        const SIDE: usize = 64;
        const PITCH: usize = 4 * SIDE;
        const LENGTH: usize = PITCH * SIDE;
        /// What the writer fills ahead of its write, so that it is at work when the reader comes.
        const BEFORE: usize = 64 << 20;
        const FILLS: u8 = 16;
        const ROUNDS: u8 = 4;
        let device = &self.device;
        let plane = crate::surface::PlaneSpec::new(0, [SIDE as u32; 2], PITCH as u32, 4, 0);
        let surface =
            crate::metal_surface::Surface::single_plane(None, plane.plane, 4, plane.row_pitch, 0)
                .map_err(|why| Failure::named("IOSurfaceCreate", why))?;
        surface
            .is_as_asked(plane.plane, plane.row_pitch)
            .map_err(|why| Failure::named("SurfaceNotAsAsked", why))?;
        let descriptor = flat(MTLPixelFormat::BGRA8Unorm, [SIDE; 2]);
        descriptor.setUsage(MTLTextureUsage::ShaderRead);
        descriptor.setStorageMode(match device.supportsFamily(MTLGPUFamily::Apple1) {
            true => MTLStorageMode::Shared,
            false => MTLStorageMode::Managed,
        });
        let written = self.texture_of_surface(&descriptor, &surface, 0)?;
        let read = self.texture_of_surface(&descriptor, &surface, 0)?;
        let ahead = some(
            device.newBufferWithLength_options(BEFORE, MTLResourceOptions::StorageModePrivate),
            "NewBuffer",
        )?;
        let (writer, reader) = (new_queue(device)?, new_queue(device)?);
        let (origin, extent) = (
            MTLOrigin { x: 0, y: 0, z: 0 },
            size([SIDE as u32, SIDE as u32, 1]),
        );
        let mut facts = Facts::new();
        for round in 1..=ROUNDS {
            let from = self.shared(LENGTH)?;
            // SAFETY: the buffer's own shared storage, whole, and no command uses it.
            unsafe {
                std::ptr::write_bytes(from.contents().as_ptr().cast::<u8>(), 0x11 * round, LENGTH);
            }
            let first = command_buffer_of(&writer)?;
            require_selector(
                &*first,
                sel!(commitAndWaitUntilSubmitted),
                "commitAndWaitUntilSubmitted",
            )?;
            let blit = super::blit_encoder(&first)?;
            for fill in 0..FILLS {
                blit.fillBuffer_range_value(&ahead, NSRange::new(0, BEFORE), fill);
            }
            // SAFETY: the texture's one level, whole, from a buffer of its bytes.
            unsafe {
                blit.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                    &from, 0, PITCH, LENGTH, extent, &written, 0, 0, origin,
                );
            }
            blit.endEncoding();
            // SAFETY: the buffer answers it, of no argument and a BOOL.
            let submitted: bool = unsafe { msg_send![&*first, commitAndWaitUntilSubmitted] };
            let into = self.shared(LENGTH)?;
            let second = command_buffer_of(&reader)?;
            let blit = super::blit_encoder(&second)?;
            // SAFETY: the same, into a buffer of its bytes.
            unsafe {
                blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
                    &read, 0, 0, origin, extent, &into, 0, PITCH, LENGTH,
                );
            }
            blit.endEncoding();
            let status = super::api_probes::run(&second);
            first.waitUntilCompleted();
            facts = facts
                .truth(format!("round-{round}/submitted"), submitted)
                .value(format!("round-{round}/reader"), status.value())
                .truth(
                    format!("round-{round}/read-what-was-written"),
                    shared_bytes(&into, LENGTH as u64) == vec![0x11 * round; LENGTH],
                );
        }
        Ok(facts)
    }
}
