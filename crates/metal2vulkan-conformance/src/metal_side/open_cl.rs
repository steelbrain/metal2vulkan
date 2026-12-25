//! Metal's side of [`crate::case::Side::open_cl_dispatch`]: a pipeline of OpenCL mode as Apple's
//! OpenCL makes one, and the kernel's arguments bound where its reflection puts them.
//!
//! The mode and the function variant it takes are Apple SPI, reached by selector after
//! `respondsToSelector:`: the function goes through `newFunctionWithPluginData:bitcodeType:` and
//! the descriptor's `setOpenCLModeEnabled:`, as the probe `opencl_arguments.m` does.
//!
//! The rule the reflection follows is that probe's: up to 25 arguments are plain buffers, each at
//! an index of its own, and from 26 on one argument buffer holds every pointer and one structure
//! every value. An argument is bound by that reflection alone, and a dispatch whose reflection
//! does not name every argument once is refused here, before the kernel could read an address
//! nothing wrote.

use super::{
    compute_encoder, file_url, keep, metal_binding, require_selector, size, xcrun, MetalSide,
};
use crate::case::{Answer, Failure, Handle, ShaderSource, Side};
use crate::function_bindings::{BindingFacts, StructFacts};
use crate::opencl_arguments::{OpenClArgument, OpenClDispatch, OpenClSlot, HIDDEN_BUFFERS};
use crate::transcript::Value;
use metal2vulkan::metal::{BindingType, DataType};
use metal2vulkan_devtools::metallib::{metallib, wrap, MtlbFunction};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2::{msg_send, sel};
use objc2_foundation::{NSData, NSInteger, NSString, NSUInteger};
use objc2_metal::{
    MTLBuffer, MTLCommandEncoder, MTLCompileOptions, MTLComputeCommandEncoder,
    MTLComputePipelineDescriptor, MTLComputePipelineReflection, MTLComputePipelineState, MTLDevice,
    MTLFunction, MTLPipelineOption, MTLResource, MTLResourceUsage,
};

/// The bytes each hidden buffer gets.
const HIDDEN_BYTES: usize = 1024;

/// The plugin data and the bitcode type Apple's OpenCL passes for the variant of a kernel's entry.
const PLUGIN_DATA: [u8; 32] = {
    let mut data = [0; 32];
    data[0] = 2;
    data
};
const BITCODE_TYPE: usize = 2;

/// What Apple's OpenCL and the GL renderer's compute path have a program compiled with: the language
/// version, the `sourceLanguage` that names OpenCL C, and the compiler's own arguments, as the probe
/// `opencl_image_reflection.m` passes them.
const LANGUAGE_VERSION: NSUInteger = 0x2_0002;
const OPENCL_C: NSInteger = 1;
const COMPILER_ARGUMENTS: &str = "-cl-single-precision-constant \
     -fapplecl-lax-vector-conversions -fapplecl-functional-casts -fapplecl-inline-definitions \
     -cl-std=CL1.2";

/// The type a library states of a kernel.
const KERNEL: u8 = 2;

/// A pipeline, and what its reflection says of each binding.
type Reflected = (
    Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    Vec<BindingFacts>,
);

/// Where a buffer the reflection names takes its bytes from.
enum Held {
    /// One argument's own buffer.
    Argument(usize),
    /// Every pointer's address, or every value's bytes, each at its member's offset.
    Packed(Vec<(usize, u64)>, u64),
}

/// The struct type of a buffer that holds several arguments.
fn packed(binding: &BindingFacts) -> Option<(&StructFacts, u64)> {
    let buffer = binding.buffer.as_ref()?;
    Some((buffer.struct_type.as_ref()?, buffer.data_size))
}

/// Which arguments each of `bindings`, the reflection's past the hidden buffers in index order,
/// holds: every argument once, or a failure.
fn placed(bindings: &[&BindingFacts], arguments: &[OpenClArgument]) -> Answer<Vec<(u32, Held)>> {
    let is_pointer = |k: &usize| matches!(arguments[*k], OpenClArgument::Pointer(_));
    let buffers: Vec<usize> = (0..arguments.len())
        .filter(|&k| arguments[k].slot() == OpenClSlot::Buffer)
        .collect();
    let mut out = Vec::new();
    let mut seen = 0;
    // A structure passed by value has a struct type of its own, of a buffer a pipeline packs none in.
    if bindings.len() == buffers.len() {
        for (&k, binding) in buffers.iter().zip(bindings) {
            out.push((binding.index, Held::Argument(k)));
        }
        seen = bindings.len();
    } else {
        for binding in bindings {
            let Some((members, bytes)) = packed(binding) else {
                return Err(Failure::named(
                    "UnplacedArguments",
                    format!(
                        "buffer {} holds one argument beside packed ones",
                        binding.index
                    ),
                ));
            };
            let mut kinds = (members.members.iter()).map(|m| m.data_type == DataType::Pointer);
            let of_pointers = kinds.next().unwrap_or(false);
            let of_one_kind = kinds.all(|pointer| pointer == of_pointers);
            let own: Vec<usize> = (buffers.iter().copied())
                .filter(|k| is_pointer(k) == of_pointers)
                .collect();
            if own.len() != members.members.len() || !of_one_kind {
                return Err(Failure::named(
                    "UnplacedArguments",
                    format!(
                        "buffer {} has {} members for {} arguments",
                        binding.index,
                        members.members.len(),
                        own.len()
                    ),
                ));
            }
            seen += own.len();
            let places = own
                .into_iter()
                .zip(members.members.iter().map(|m| m.offset));
            out.push((binding.index, Held::Packed(places.collect(), bytes)));
        }
    }
    match seen == buffers.len() {
        true => Ok(out),
        false => Err(Failure::named(
            "UnplacedArguments",
            format!("{seen} of {} arguments", buffers.len()),
        )),
    }
}

impl MetalSide {
    /// [`Side::open_cl_source`].
    pub(super) fn compiled_open_cl(&mut self, source: &str) -> Answer<Handle> {
        let options = MTLCompileOptions::new();
        for (selector, name) in [
            (sel!(setSourceLanguage:), "setSourceLanguage:"),
            (sel!(setLanguageVersion:), "setLanguageVersion:"),
            (
                sel!(setAdditionalCompilerArguments:),
                "setAdditionalCompilerArguments:",
            ),
        ] {
            require_selector(&*options, selector, name)?;
        }
        let arguments = NSString::from_str(COMPILER_ARGUMENTS);
        // SAFETY: the selectors take an `NSUInteger`, an `NSInteger` and an `NSString`, and the
        // options answered that they respond to each.
        unsafe {
            let _: () = msg_send![&*options, setLanguageVersion: LANGUAGE_VERSION];
            let _: () = msg_send![&*options, setSourceLanguage: OPENCL_C];
            let _: () = msg_send![&*options, setAdditionalCompilerArguments: &*arguments];
        }
        let library = (self.device)
            .newLibraryWithSource_options_error(&NSString::from_str(source), Some(&options))
            .map_err(|error| Failure::named("NewLibraryWithSource", error.to_string()))?;
        Ok(keep(&mut self.libraries, library))
    }

    /// The pipeline of OpenCL mode of `library`'s `entry`, and what its reflection says.
    pub(super) fn open_cl_pipeline(&mut self, library: Handle, entry: &str) -> Answer<Reflected> {
        let function = self.function_of(library, entry)?;
        require_selector(
            &*function,
            sel!(newFunctionWithPluginData:bitcodeType:),
            "newFunctionWithPluginData:bitcodeType:",
        )?;
        let data = NSData::with_bytes(&PLUGIN_DATA);
        // SAFETY: the selector takes an `NSData` and an `NSUInteger` and answers a new function or
        // nil, and the function answered that it responds to it.
        let variant: Option<Retained<ProtocolObject<dyn MTLFunction>>> = unsafe {
            msg_send![&*function, newFunctionWithPluginData: &*data, bitcodeType: BITCODE_TYPE]
        };
        let variant = variant.ok_or_else(|| {
            Failure::named("NewFunctionWithPluginData", "returned nil".to_owned())
        })?;
        let descriptor = MTLComputePipelineDescriptor::new();
        descriptor.setComputeFunction(Some(&variant));
        require_selector(
            &*descriptor,
            sel!(setOpenCLModeEnabled:),
            "setOpenCLModeEnabled:",
        )?;
        // SAFETY: the selector takes a `BOOL`, and the descriptor answered that it responds to it.
        let _: () = unsafe { msg_send![&*descriptor, setOpenCLModeEnabled: true] };
        let mut reflection = None;
        let state = self
            .device
            .newComputePipelineStateWithDescriptor_options_reflection_error(
                &descriptor,
                MTLPipelineOption::BindingInfo | MTLPipelineOption::BufferTypeInfo,
                Some(&mut reflection),
            )
            .map_err(|error| {
                Failure::named(
                    "NewComputePipelineState",
                    error.localizedDescription().to_string(),
                )
            })?;
        let reflection: Retained<MTLComputePipelineReflection> = reflection.ok_or_else(|| {
            Failure::named("NoReflection", "the creation answered none".to_owned())
        })?;
        let bindings = reflection.bindings();
        let mut found = Vec::new();
        for binding in &bindings {
            found.push(metal_binding(&binding)?);
        }
        keep(&mut self.pipelines, state.clone());
        Ok((state, found))
    }

    /// [`Side::open_cl_library`]: the text assembled by Apple's `metal-as`, in a library of one
    /// kernel this suite's own writer lays out.
    pub(super) fn packed_open_cl(&mut self, source: &ShaderSource<'_>) -> Answer<Handle> {
        let serial = self.libraries.len();
        let at = |extension: &str| self.scratch.dir().join(format!("{serial}.{extension}"));
        let (text, air, library) = (at("air.ll"), at("air"), at("metallib"));
        let build = || -> Result<(), String> {
            let said = |error: std::io::Error| format!("{serial}: {error}");
            std::fs::write(&text, source.air_text).map_err(said)?;
            xcrun(
                "metal-as",
                &[text.as_os_str(), "-o".as_ref(), air.as_os_str()],
            )?;
            let kernel = MtlbFunction {
                name: source.entry,
                type_code: KERNEL,
                bitcode: wrap(&std::fs::read(&air).map_err(said)?),
                constants: Vec::new(),
                public: Vec::new(),
                tags: Vec::new(),
            };
            std::fs::write(&library, metallib(&[kernel])).map_err(said)
        };
        build().map_err(|why| Failure::named("MetalToolFailed", why))?;
        let url = file_url(&library)?;
        let library = self
            .device
            .newLibraryWithURL_error(&url)
            .map_err(|error| Failure::named("NewLibraryWithURL", error.to_string()))?;
        Ok(keep(&mut self.libraries, library))
    }

    /// [`Side::open_cl_bindings`].
    pub(super) fn reflected_open_cl(
        &mut self,
        library: Handle,
        entry: &str,
    ) -> Answer<Vec<BindingFacts>> {
        let (_, bindings) = self.open_cl_pipeline(library, entry)?;
        Ok(bindings)
    }

    /// [`Side::open_cl_dispatch`].
    pub(super) fn dispatched_open_cl(
        &mut self,
        library: Handle,
        dispatch: &OpenClDispatch<'_>,
    ) -> Answer<Vec<Vec<u8>>> {
        let (state, mut found) = self.open_cl_pipeline(library, dispatch.entry)?;
        found.sort_by_key(|binding| binding.index);
        let is_buffer = |binding: &&BindingFacts| {
            binding.binding_type == BindingType::Buffer && binding.index >= HIDDEN_BUFFERS
        };
        let own: Vec<&BindingFacts> = found.iter().filter(is_buffer).collect();
        let places = placed(&own, dispatch.arguments)?;
        let others: Vec<OpenClArgument> = (dispatch.arguments.iter())
            .filter(|argument| argument.slot() != OpenClSlot::Buffer)
            .cloned()
            .collect();
        let other_places = crate::opencl_arguments::placed(
            &others,
            found.iter().filter_map(|binding| {
                let slot = match binding.binding_type {
                    BindingType::ThreadgroupMemory => OpenClSlot::Threadgroup,
                    BindingType::Texture => OpenClSlot::Texture,
                    BindingType::Sampler => OpenClSlot::Sampler,
                    _ => return None,
                };
                Some((slot, binding.index))
            }),
        )?;
        let mut hidden = Vec::new();
        for words in [
            &dispatch.range.offset_and_dimensions()[..],
            &[],
            dispatch.formats,
        ] {
            let mut bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
            bytes.resize(HIDDEN_BYTES, 0);
            hidden.push(self.buffer(&bytes)?);
        }
        let mut buffers = Vec::new();
        for argument in dispatch.arguments {
            buffers.push(match argument {
                OpenClArgument::Pointer(bytes) | OpenClArgument::Value(bytes) => {
                    self.buffer(bytes)?
                }
                // An argument that is no buffer has none: its place holds one nothing binds.
                _ => hidden[1],
            });
        }
        let mut bound = Vec::new();
        for (index, held) in places {
            let handle = match held {
                Held::Argument(k) => buffers[k],
                Held::Packed(members, length) => {
                    let mut whole = vec![0; length as usize];
                    for (k, offset) in members {
                        let bytes = match &dispatch.arguments[k] {
                            OpenClArgument::Pointer(_) => {
                                let buffer: &ProtocolObject<dyn MTLBuffer> =
                                    self.held(buffers[k])?;
                                buffer.gpuAddress().to_le_bytes().to_vec()
                            }
                            OpenClArgument::Value(bytes) => bytes.clone(),
                            _ => Vec::new(),
                        };
                        let at = offset as usize..offset as usize + bytes.len();
                        (whole.get_mut(at))
                            .ok_or_else(|| {
                                Failure::named(
                                    "UnplacedArguments",
                                    format!("argument {k} past the {length} bytes of its buffer"),
                                )
                            })?
                            .copy_from_slice(&bytes);
                    }
                    self.buffer(&whole)?
                }
            };
            bound.push((index, handle));
        }
        let command_buffer = super::command_buffer_of(&self.queue)?;
        let encoder = compute_encoder(&command_buffer)?;
        encoder.setComputePipelineState(&state);
        bound.extend((0..HIDDEN_BUFFERS).zip(hidden));
        for (index, handle) in bound {
            let buffer = self.held(handle)?;
            // SAFETY: the reflection names a buffer at that index, this one holds what it says the
            // buffer holds, and the encoder outlives the call.
            unsafe { encoder.setBuffer_offset_atIndex(Some(buffer), 0, index as usize) };
        }
        for &handle in &buffers {
            let buffer = self.held(handle)?;
            let resource: &ProtocolObject<dyn MTLResource> = ProtocolObject::from_ref(buffer);
            encoder.useResource_usage(resource, MTLResourceUsage::Read | MTLResourceUsage::Write);
        }
        for (argument, index) in others.iter().zip(other_places) {
            let index = index as usize;
            // SAFETY: the reflection names an argument of the kind at that index, and the encoder
            // outlives the call.
            unsafe {
                match argument {
                    OpenClArgument::Local(length) => {
                        encoder.setThreadgroupMemoryLength_atIndex(*length as usize, index);
                    }
                    OpenClArgument::Image(texture) => {
                        encoder.setTexture_atIndex(Some(self.held_texture(*texture)?), index);
                    }
                    OpenClArgument::Sampler(sampler) => {
                        encoder.setSamplerState_atIndex(Some(self.held_sampler(*sampler)?), index);
                    }
                    OpenClArgument::Pointer(_) | OpenClArgument::Value(_) => {}
                }
            }
        }
        encoder.dispatchThreads_threadsPerThreadgroup(
            size(dispatch.range.threads),
            size(dispatch.range.group),
        );
        encoder.endEncoding();
        let outcome = self.finished(command_buffer, Vec::new());
        if outcome.error.is_some() || outcome.status != Value::unit_variant("Completed") {
            return Err(Failure::named(
                "CommandBuffer",
                format!("{:?}: {:?}", outcome.status, outcome.error),
            ));
        }
        (dispatch.arguments.iter().zip(&buffers))
            .filter_map(|(argument, &buffer)| match argument {
                OpenClArgument::Pointer(bytes) => Some(self.read_buffer(buffer, 0, bytes.len())),
                _ => None,
            })
            .collect()
    }
}
