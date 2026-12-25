//! Metal's side of [`crate::case::Side::consumers_call`] ([`crate::consumers_calls`]).

use super::{
    command_buffer_of, compute_encoder, file_url, new_queue, require_selector, shared_bytes, size,
    MetalSide,
};
use crate::api_probes::{ramp, Facts};
use crate::case::{Answer, Failure};
use crate::consumers_calls::{ConsumersCall, WORDS};
use crate::event_orders::Status;
use crate::transcript::Value;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2::{msg_send, sel, AnyThread};
use objc2_foundation::{
    NSArray, NSBundle, NSDictionary, NSError, NSNumber, NSObject, NSRange, NSString, NSUInteger,
    NSURL,
};
use objc2_metal::{
    MTLAllocation, MTLArgumentBuffersTier, MTLArgumentEncoder, MTLBinaryArchive,
    MTLBinaryArchiveDescriptor, MTLBinding, MTLBlitCommandEncoder, MTLBuffer, MTLBufferBinding,
    MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
    MTLCommonCounterSetTimestamp, MTLCommonCounterTimestamp, MTLCompileOptions,
    MTLComputeCommandEncoder, MTLComputePassDescriptor, MTLComputePipelineDescriptor,
    MTLComputePipelineReflection, MTLComputePipelineState, MTLCopyAllDevices, MTLCounter,
    MTLCounterSampleBuffer, MTLCounterSampleBufferDescriptor, MTLCounterSamplingPoint,
    MTLCounterSet, MTLCreateSystemDefaultDevice, MTLDataType, MTLDepthStencilDescriptor,
    MTLDepthStencilState, MTLDevice, MTLDynamicLibrary, MTLFunction, MTLFunctionConstantValues,
    MTLFunctionDescriptor, MTLFunctionStitchingFunctionNode, MTLFunctionStitchingGraph,
    MTLFunctionStitchingInputNode, MTLFunctionStitchingNode, MTLGPUFamily, MTLHeap,
    MTLHeapDescriptor, MTLLanguageVersion, MTLLibrary, MTLLibraryType, MTLLinkedFunctions,
    MTLLoadAction, MTLOrigin, MTLPipelineOption, MTLPixelFormat, MTLPrimitiveType,
    MTLPurgeableState, MTLReadWriteTextureTier, MTLRenderCommandEncoder, MTLRenderPassDescriptor,
    MTLRenderPipelineDescriptor, MTLResidencySet, MTLResidencySetDescriptor, MTLResource,
    MTLResourceOptions, MTLSharedEvent, MTLStitchedLibraryDescriptor, MTLStorageMode,
    MTLStoreAction, MTLTextureDescriptor, MTLTextureUsage,
};
use std::path::Path;
use std::ptr::NonNull;
use std::sync::mpsc;

pub(super) type Buffer = Retained<ProtocolObject<dyn MTLBuffer>>;
type Compute = Retained<ProtocolObject<dyn MTLComputePipelineState>>;
pub(super) type Function = Retained<ProtocolObject<dyn MTLFunction>>;
pub(super) type Library = Retained<ProtocolObject<dyn MTLLibrary>>;
type Set = Retained<ProtocolObject<dyn MTLResidencySet>>;

/// A path no file lies at, in a directory that does not exist.
const NO_FILE: &str = "/no-such-directory/no-such-file.metallib";

/// The bytes of a kernel's input and output.
pub(super) const BYTES: usize = 4 * WORDS;

/// The side of a texture of `WORDS` one-word texels.
const TEXELS: usize = 8;

/// Whether `then` holds wherever `given` does.
fn implies(given: bool, then: bool) -> bool {
    !given || then
}

/// The error a creation that answered nothing gave: its domain and code. A creation that answered
/// an object says so.
pub(super) fn refused<T>(facts: Facts, name: &str, made: Result<T, Retained<NSError>>) -> Facts {
    match made {
        Ok(_) => facts.truth(format!("{name}/refused"), false),
        Err(error) => facts
            .truth(format!("{name}/refused"), true)
            .with(crate::transcript::Node::leaf(
                format!("{name}/domain"),
                crate::transcript::Observed::value(Value::Lines(vec![error.domain().to_string()])),
            ))
            .count(format!("{name}/code"), error.code() as u64),
    }
}

/// The same of a creation whose error's domain is the driver's own.
fn refused_by_the_driver<T>(facts: Facts, name: &str, made: Result<T, Retained<NSError>>) -> Facts {
    let told = made.err().is_some_and(|error| {
        !error.domain().to_string().starts_with("__objc2") && error.code() != 0
    });
    facts.truth(format!("{name}/refused-with-an-error"), told)
}

/// A nil a creation answered, as the failure of the program that needs it.
pub(super) fn some<T>(made: Option<T>, call: &'static str) -> Answer<T> {
    made.ok_or_else(|| Failure::named(call, "returned nil"))
}

/// An error a creation gave, as the failure of the program that needs it.
pub(super) fn made<T>(made: Result<T, Retained<NSError>>, call: &'static str) -> Answer<T> {
    made.map_err(|error| Failure::named(call, error.to_string()))
}

impl MetalSide {
    pub(super) fn answer_consumers_call(&self, call: ConsumersCall) -> Answer<Facts> {
        match call {
            ConsumersCall::FamiliesAndLimits => self.families_and_limits(),
            ConsumersCall::ResidencySet => self.residency_set(),
            ConsumersCall::Errors => self.errors(),
            ConsumersCall::SourceOptions => self.source_options(),
            ConsumersCall::LibraryUrls => self.library_urls(),
            ConsumersCall::PurgeableContents => self.purgeable_contents(),
            ConsumersCall::WriteRounding => self.write_rounding(),
            ConsumersCall::StitchedFunction => self.stitched_function(),
            ConsumersCall::CounterSamples => self.counter_samples(),
            ConsumersCall::Submission => self.submission(),
            ConsumersCall::QueuePriorities => self.queue_priorities(),
            ConsumersCall::DepthStencilMember => self.depth_stencil_member(),
            ConsumersCall::PurgeableKinds => self.purgeable_kinds(),
            ConsumersCall::StitchedInArchive => self.stitched_in_archive(),
            ConsumersCall::ProgressAndRelief => self.progress_and_relief(),
            ConsumersCall::DrawableTextures => self.drawable_textures(),
            ConsumersCall::LinearArray => self.linear_array(),
            ConsumersCall::FunctionArray => self.function_array(),
            ConsumersCall::TargetArchitecture => self.target_architecture(),
            ConsumersCall::SurfaceOfTwoQueues => self.surface_of_two_queues(),
            ConsumersCall::DescriptorObjects => self.descriptor_objects(),
            ConsumersCall::ObjectNames => self.object_names(),
            ConsumersCall::SurfaceCells => self.surface_cells(),
            ConsumersCall::TexturePlaces => self.texture_places(),
            ConsumersCall::DescribedCommandBuffers => self.described_command_buffers(),
            ConsumersCall::LibrariesByHandler => self.libraries_by_handler(),
            ConsumersCall::LibraryPlaces => self.library_places(),
            ConsumersCall::LayerDrawables => self.layer_drawables(),
            ConsumersCall::AliasedResources => self.aliased_resources(),
            ConsumersCall::QueueSwitches => self.queue_switches(),
            ConsumersCall::HeldAndTimed => self.held_and_timed(),
            ConsumersCall::ViewAtAnIndex => self.view_at_an_index(),
            ConsumersCall::RateMapReset => self.rate_map_reset(),
            ConsumersCall::FunctionAnswers => self.function_answers(),
            ConsumersCall::StoredPositions => self.stored_positions(),
            ConsumersCall::TwoPlaneTextures => self.two_plane_textures(),
        }
    }

    /// The library of `source`, compiled for the newest language version the machine has.
    pub(super) fn compiled(&self, source: &str) -> Result<Library, Retained<NSError>> {
        let options = MTLCompileOptions::new();
        options.setLanguageVersion(MTLLanguageVersion::Version4_0);
        (self.device)
            .newLibraryWithSource_options_error(&NSString::from_str(source), Some(&options))
    }

    /// The function `name` of `source`.
    fn compiled_function(&self, source: &str, name: &str) -> Answer<Function> {
        let library = made(self.compiled(source), "NewLibrary")?;
        some(
            library.newFunctionWithName(&NSString::from_str(name)),
            "NewFunction",
        )
    }

    fn pipeline(&self, function: &ProtocolObject<dyn MTLFunction>) -> Answer<Compute> {
        made(
            (self.device).newComputePipelineStateWithFunction_error(function),
            "NewComputePipelineState",
        )
    }

    pub(super) fn shared(&self, length: usize) -> Answer<Buffer> {
        some(
            (self.device)
                .newBufferWithLength_options(length, MTLResourceOptions::StorageModeShared),
            "NewBuffer",
        )
    }

    /// [`ConsumersCall::FamiliesAndLimits`].
    fn families_and_limits(&self) -> Answer<Facts> {
        let device = &self.device;
        let of = |raw: isize| device.supportsFamily(MTLGPUFamily(raw));
        let nested = |raw: std::ops::RangeInclusive<isize>| {
            let below = (*raw.start()..*raw.end()).all(|raw| implies(of(raw + 1), of(raw)));
            below
        };
        let mac2 = device.supportsFamily(MTLGPUFamily::Mac2);
        let apple1 = device.supportsFamily(MTLGPUFamily::Apple1);
        let apple6 = device.supportsFamily(MTLGPUFamily::Apple6);
        let apple7 = device.supportsFamily(MTLGPUFamily::Apple7);
        let common3 = device.supportsFamily(MTLGPUFamily::Common3);
        let metal3 = device.supportsFamily(MTLGPUFamily::Metal3);
        let tier2 = device.argumentBuffersSupport() == MTLArgumentBuffersTier::Tier2;
        let textures = device.readWriteTextureSupport();
        let mut facts = Facts::new()
            .truth(
                "families/an-apple-family-holds-those-below",
                nested(1001..=1010),
            )
            .truth(
                "families/a-common-family-holds-those-below",
                nested(3001..=3003),
            )
            .truth(
                "families/a-metal-family-holds-those-below",
                nested(5001..=5002),
            )
            .truth("families/mac2-holds-common3", implies(mac2, common3))
            .truth("families/apple7-holds-common3", implies(apple7, common3))
            .truth("families/metal3-holds-common3", implies(metal3, common3))
            .truth(
                "families/mac2-or-apple7-holds-metal3",
                implies(mac2 || apple7, metal3),
            )
            .truth("families/of-no-name", of(9999));
        for (name, given, then) in [
            (
                "mac2/bc-textures",
                mac2,
                device.supportsBCTextureCompression(),
            ),
            (
                "mac2/float32-filtering",
                mac2,
                device.supports32BitFloatFiltering(),
            ),
            ("mac2/float32-msaa", mac2, device.supports32BitMSAA()),
            ("mac2/argument-buffers-tier-2", mac2, tier2),
            (
                "mac2/read-write-textures",
                mac2,
                textures != MTLReadWriteTextureTier::TierNone,
            ),
            (
                "mac2/query-texture-lod",
                mac2,
                device.supportsQueryTextureLOD(),
            ),
            (
                "mac2/programmable-sample-positions",
                mac2,
                device.areProgrammableSamplePositionsSupported(),
            ),
            ("apple6/argument-buffers-tier-2", apple6, tier2),
            (
                "apple7/read-write-textures-tier-2",
                apple7,
                textures == MTLReadWriteTextureTier::Tier2,
            ),
            (
                "apple7/barycentrics",
                apple7,
                device.supportsShaderBarycentricCoordinates(),
            ),
            (
                "apple7/raster-order-groups",
                apple7,
                device.areRasterOrderGroupsSupported(),
            ),
            (
                "apple7/function-pointers",
                apple7,
                device.supportsFunctionPointers(),
            ),
            ("apple1/unified-memory", apple1, device.hasUnifiedMemory()),
            (
                "an-external-device-is-removable",
                device.isRemovable(),
                !device.hasUnifiedMemory(),
            ),
        ] {
            facts = facts.truth(format!("queries/{name}"), implies(given, then));
        }
        let most = device.maxThreadsPerThreadgroup();
        facts = facts
            .truth(
                "limits/1024-threads-an-axis",
                [most.width, most.height, most.depth]
                    .iter()
                    .all(|&axis| axis >= 1024),
            )
            .truth(
                "limits/a-buffer-of-256-mib",
                device.maxBufferLength() >= 256 << 20,
            )
            .truth(
                "limits/1024-samplers-in-argument-buffers-of-tier-2",
                implies(tier2, device.maxArgumentBufferSamplerCount() >= 1024),
            )
            .truth(
                "limits/a-working-set",
                device.recommendedMaxWorkingSetSize() > 0,
            );
        let before = device.currentAllocatedSize();
        let length = 8 << 20;
        let _held = some(
            device.newBufferWithLength_options(length, MTLResourceOptions::StorageModePrivate),
            "NewBuffer",
        )?;
        facts = facts.truth(
            "allocated-size/rises-by-a-buffer",
            device.currentAllocatedSize() >= before + length,
        );
        let default = some(
            MTLCreateSystemDefaultDevice(),
            "MTLCreateSystemDefaultDevice",
        )?;
        let listed: Retained<NSArray<ProtocolObject<dyn MTLDevice>>> = MTLCopyAllDevices();
        let ids: Vec<u64> = listed.iter().map(|device| device.registryID()).collect();
        let once = |id: u64| ids.iter().filter(|&&listed| listed == id).count() as u64;
        Ok(facts
            .count("devices/lists-the-default", once(default.registryID()))
            .count("devices/lists-this-one", once(device.registryID()))
            .truth(
                "devices/each-of-its-own-id",
                ids.iter().all(|&id| id != 0 && once(id) == 1),
            )
            .truth(
                "devices/each-named",
                listed.iter().all(|device| {
                    !device.name().is_empty() && !device.architecture().name().is_empty()
                }),
            ))
    }

    /// A residency set of the device, made of a descriptor as it is.
    fn new_set(&self) -> Answer<Set> {
        made(
            (self.device).newResidencySetWithDescriptor_error(&MTLResidencySetDescriptor::new()),
            "NewResidencySet",
        )
    }

    /// One command buffer of `queue` in which `state`'s kernel reads the words `held` points at and
    /// writes `into`, `uses` told to its command buffer: the status it ends with.
    fn read_by_address(
        &self,
        queue: &ProtocolObject<dyn MTLCommandQueue>,
        state: &Compute,
        held: &Buffer,
        into: &Buffer,
        uses: Option<&Set>,
    ) -> Answer<Status> {
        let command_buffer = command_buffer_of(queue)?;
        if let Some(set) = uses {
            command_buffer.useResidencySet(set);
        }
        let encoder = compute_encoder(&command_buffer)?;
        encoder.setComputePipelineState(state);
        // SAFETY: the kernel reads one address from `held`, of a buffer of `WORDS` words the
        // program keeps and a residency set makes resident, and writes `WORDS` words of `into`.
        unsafe {
            encoder.setBuffer_offset_atIndex(Some(held), 0, 0);
            encoder.setBuffer_offset_atIndex(Some(into), 0, 1);
        }
        encoder.dispatchThreads_threadsPerThreadgroup(size([WORDS as u32, 1, 1]), size([8, 1, 1]));
        encoder.endEncoding();
        Ok(super::api_probes::run(&command_buffer))
    }

    /// [`ConsumersCall::ResidencySet`].
    fn residency_set(&self) -> Answer<Facts> {
        fn allocation(buffer: &Buffer) -> &ProtocolObject<dyn MTLAllocation> {
            ProtocolObject::from_ref(&**buffer)
        }
        let set = self.new_set()?;
        let told = |facts: Facts, name: &str, held: [&Buffer; 2]| {
            facts
                .count(format!("{name}/count"), set.allocationCount() as u64)
                .count(format!("{name}/listed"), set.allAllocations().len() as u64)
                .truth(
                    format!("{name}/contains-the-first"),
                    set.containsAllocation(allocation(held[0])),
                )
                .truth(
                    format!("{name}/contains-the-second"),
                    set.containsAllocation(allocation(held[1])),
                )
                .truth(format!("{name}/has-a-size"), set.allocatedSize() > 0)
        };
        let (first, second) = (self.shared(1 << 20)?, self.shared(1 << 16)?);
        let both = [&first, &second];
        let bytes = (first.length() + second.length()) as u64;
        let mut facts = Facts::new().truth(
            "new/is-the-devices",
            set.device().registryID() == self.device.registryID(),
        );
        facts = told(facts, "new", both);
        set.addAllocation(allocation(&first));
        facts = told(facts, "one-added", both);
        set.addAllocation(allocation(&first));
        facts = told(facts, "added-again", both);
        set.addAllocation(allocation(&second));
        facts = told(facts, "two-added", both);
        set.commit();
        facts = told(facts, "committed", both)
            .truth("committed/size-holds-both", set.allocatedSize() >= bytes);
        let whole = set.allocatedSize();
        set.removeAllocation(allocation(&first));
        facts = told(facts, "one-removed", both).truth(
            "one-removed/size-is-the-last-commits",
            set.allocatedSize() == whole,
        );
        set.commit();
        facts = told(facts, "removal-committed", both)
            .truth("removal-committed/size-fell", set.allocatedSize() < whole);
        set.addAllocation(allocation(&first));
        set.removeAllocation(allocation(&first));
        facts = told(facts, "added-and-taken-back", both);
        set.removeAllAllocations();
        set.addAllocation(allocation(&second));
        set.commit();
        facts = told(facts, "all-removed-and-one-added", both);
        set.removeAllAllocations();
        set.commit();
        facts = told(facts, "all-removed", both);

        // A heap and a buffer of it lie in one block.
        let descriptor = MTLHeapDescriptor::new();
        descriptor.setSize(1 << 20);
        descriptor.setStorageMode(MTLStorageMode::Private);
        let heap = some(self.device.newHeapWithDescriptor(&descriptor), "NewHeap")?;
        let within = some(
            heap.newBufferWithLength_options(BYTES, MTLResourceOptions::StorageModePrivate),
            "HeapNewBuffer",
        )?;
        let of_heap = self.new_set()?;
        of_heap.addAllocation(ProtocolObject::from_ref(&*heap));
        of_heap.commit();
        let alone = of_heap.allocatedSize();
        of_heap.addAllocation(allocation(&within));
        of_heap.commit();
        facts = facts
            .count(
                "heap-and-its-buffer/count",
                of_heap.allocationCount() as u64,
            )
            .truth("heap/size-holds-it", alone >= 1 << 20)
            .truth(
                "heap-and-its-buffer/size-is-the-heaps",
                of_heap.allocatedSize() == alone,
            );
        of_heap.removeAllocation(allocation(&within));
        of_heap.commit();

        // A kernel reads a buffer by its address alone.
        let function =
            self.compiled_function(crate::consumers_calls::READS_BY_ADDRESS, "cc_read")?;
        let state = self.pipeline(&function)?;
        let queue = new_queue(&self.device)?;
        let words = ramp(5, WORDS);
        let source = self.shared(BYTES)?;
        super::api_probes::write_words(&source, 0, &words);
        let of_source = self.new_set()?;
        of_source.addAllocation(allocation(&source));
        of_source.commit();
        of_source.requestResidency();
        let held = self.shared(8)?;
        let address = |buffer: &Buffer| {
            let address = buffer.gpuAddress();
            super::api_probes::write_words(&held, 0, &[address as u32, (address >> 32) as u32]);
        };
        address(&source);
        for (name, by_queue) in [("of-the-queue", true), ("of-the-command-buffer", false)] {
            let into = self.shared(BYTES)?;
            if by_queue {
                queue.addResidencySet(&of_source);
            }
            let uses = (!by_queue).then_some(&of_source);
            let status = self.read_by_address(&queue, &state, &held, &into, uses)?;
            if by_queue {
                queue.removeResidencySet(&of_source);
            }
            facts = facts
                .value(format!("read/{name}/status"), status.value())
                .bytes(
                    format!("read/{name}/words"),
                    shared_bytes(&into, BYTES as u64),
                );
        }
        // The heap's buffer, filled by a copy that names it, then read through the heap's set.
        let copy = command_buffer_of(&queue)?;
        let blit = super::blit_encoder(&copy)?;
        // SAFETY: both buffers hold `BYTES` bytes.
        unsafe {
            blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                &source, 0, &within, 0, BYTES,
            );
        }
        blit.endEncoding();
        let copied = super::api_probes::run(&copy);
        address(&within);
        let into = self.shared(BYTES)?;
        let status = self.read_by_address(&queue, &state, &held, &into, Some(&of_heap))?;
        of_source.endResidency();
        Ok(facts
            .value("read/of-a-heap/copied", copied.value())
            .value("read/of-a-heap/status", status.value())
            .bytes("read/of-a-heap/words", shared_bytes(&into, BYTES as u64)))
    }

    /// [`ConsumersCall::Errors`].
    fn errors(&self) -> Answer<Facts> {
        let device = &self.device;
        let nowhere = file_url(Path::new(NO_FILE))?;
        let refusable = made(
            self.compiled(crate::consumers_calls::REFUSABLE),
            "NewLibrary",
        )?;
        let name = |name: &str| NSString::from_str(name);
        let plain = some(
            refusable.newFunctionWithName(&name("cc_plain")),
            "NewFunction",
        )?;
        let mut facts = refused(
            Facts::new(),
            "source-of-an-undeclared-name",
            self.compiled(crate::consumers_calls::REFUSED),
        );
        facts = refused(
            facts,
            "library-at-no-file",
            device.newLibraryWithURL_error(&nowhere),
        );
        facts = refused(
            facts,
            "library-of-zeros",
            device.newLibraryWithData_error(&dispatch2::DispatchData::from_bytes(&[0; 64])),
        );
        facts = refused(
            facts,
            "default-library-of-a-bundle-without-one",
            device.newDefaultLibraryWithBundle_error(&NSBundle::mainBundle()),
        );
        facts = facts.truth(
            "function-the-library-lacks/is-nil",
            refusable.newFunctionWithName(&name("cc_absent")).is_none(),
        );
        let none = MTLFunctionConstantValues::new();
        facts = refused(
            facts,
            "function-the-library-lacks/with-constants",
            refusable.newFunctionWithName_constantValues_error(&name("cc_absent"), &none),
        );
        let descriptor = MTLFunctionDescriptor::functionDescriptor();
        descriptor.setName(Some(&name("cc_absent")));
        facts = refused(
            facts,
            "function-the-library-lacks/by-descriptor",
            refusable.newFunctionWithDescriptor_error(&descriptor),
        );
        let of_type = |data_type: MTLDataType| {
            let values = MTLFunctionConstantValues::new();
            // SAFETY: the four bytes of a `uint` or a `float`, which the call copies.
            unsafe {
                values.setConstantValue_type_atIndex(
                    NonNull::from(&1.0f32.to_bits()).cast(),
                    data_type,
                    0,
                );
            }
            values
        };
        facts = refused(
            facts,
            "constant/of-another-type",
            refusable.newFunctionWithName_constantValues_error(
                &name("cc_counted"),
                &of_type(MTLDataType::Float),
            ),
        );
        facts = refused(
            facts,
            "constant/of-its-type",
            refusable.newFunctionWithName_constantValues_error(
                &name("cc_counted"),
                &of_type(MTLDataType::UInt),
            ),
        );
        facts = refused(
            facts,
            "constant/of-no-value",
            refusable.newFunctionWithName_constantValues_error(&name("cc_counted"), &none),
        );
        let placed_at = |index: i32| {
            let values = of_type(MTLDataType::UInt);
            // SAFETY: the four bytes of an `int`, which the call copies.
            unsafe {
                values.setConstantValue_type_atIndex(
                    NonNull::from(&index).cast(),
                    MTLDataType::Int,
                    1,
                );
            }
            values
        };
        for (site, values) in [
            ("argument/at-an-index-no-constant-decides", none.clone()),
            ("argument/at-anothers-index", placed_at(0)),
            ("argument/at-an-index-of-its-own", placed_at(1)),
        ] {
            facts = refused(
                facts,
                site,
                refusable.newFunctionWithName_constantValues_error(&name("cc_undecided"), &values),
            );
        }
        facts = refused(
            facts,
            "dynamic-library/of-an-executable-one",
            device.newDynamicLibrary_error(&refusable),
        );
        facts = refused(
            facts,
            "dynamic-library/at-no-file",
            device.newDynamicLibraryWithURL_error(&nowhere),
        );
        let descriptor = MTLBinaryArchiveDescriptor::new();
        let archive = made(
            device.newBinaryArchiveWithDescriptor_error(&descriptor),
            "NewBinaryArchive",
        )?;
        descriptor.setUrl(Some(&nowhere));
        facts = refused(
            facts,
            "archive/at-no-file",
            device.newBinaryArchiveWithDescriptor_error(&descriptor),
        );
        let compute = MTLComputePipelineDescriptor::new();
        compute.setComputeFunction(Some(&plain));
        let added = archive.addComputePipelineFunctionsWithDescriptor_error(&compute);
        facts = facts.truth("archive/takes-a-kernel", added.is_ok());
        facts = refused(
            facts,
            "archive/written-to-no-directory",
            archive.serializeToURL_error(&nowhere),
        );
        let empty = made(
            device.newBinaryArchiveWithDescriptor_error(&MTLBinaryArchiveDescriptor::new()),
            "NewBinaryArchive",
        )?;
        compute.setBinaryArchives(Some(&NSArray::from_retained_slice(&[empty])));
        facts = refused_by_the_driver(
            facts,
            "pipeline-not-in-its-archives",
            device.newComputePipelineStateWithDescriptor_options_reflection_error(
                &compute,
                MTLPipelineOption::FailOnBinaryArchiveMiss,
                None,
            ),
        );
        let drawing = MTLRenderPipelineDescriptor::new();
        let corner = refusable.newFunctionWithName(&name("cc_corner"));
        let tinted = refusable.newFunctionWithName(&name("cc_tinted"));
        drawing.setVertexFunction(Some(&*some(corner, "NewFunction")?));
        drawing.setFragmentFunction(Some(&*some(tinted, "NewFunction")?));
        // SAFETY: attachment 0 is inside the fixed-size array every descriptor holds.
        let colour = unsafe { drawing.colorAttachments().objectAtIndexedSubscript(0) };
        colour.setPixelFormat(MTLPixelFormat::RGBA8Unorm);
        Ok(refused_by_the_driver(
            facts,
            "pipeline-of-stages-that-do-not-meet",
            device.newRenderPipelineStateWithDescriptor_error(&drawing),
        ))
    }

    /// The words `function` writes into its only buffer, over `threads` threads, `linked` among its
    /// pipeline's libraries.
    fn written_by(
        &self,
        function: &ProtocolObject<dyn MTLFunction>,
        linked: Option<&Retained<ProtocolObject<dyn MTLDynamicLibrary>>>,
        threads: u32,
    ) -> Answer<(Status, Vec<u8>)> {
        let descriptor = MTLComputePipelineDescriptor::new();
        descriptor.setComputeFunction(Some(function));
        if let Some(library) = linked {
            descriptor.setPreloadedLibraries(&NSArray::from_retained_slice(std::slice::from_ref(
                library,
            )));
        }
        self.written_with(&descriptor, threads)
    }

    /// The words the kernel of a pipeline of `descriptor` writes into its only buffer, over
    /// `threads` threads.
    pub(super) fn written_with(
        &self,
        descriptor: &MTLComputePipelineDescriptor,
        threads: u32,
    ) -> Answer<(Status, Vec<u8>)> {
        let state = made(
            (self.device).newComputePipelineStateWithDescriptor_options_reflection_error(
                descriptor,
                MTLPipelineOption::None,
                None,
            ),
            "NewComputePipelineState",
        )?;
        let queue = new_queue(&self.device)?;
        let into = self.shared(BYTES)?;
        let command_buffer = command_buffer_of(&queue)?;
        let encoder = compute_encoder(&command_buffer)?;
        encoder.setComputePipelineState(&state);
        // SAFETY: the kernel writes at most `WORDS` words of its only buffer.
        unsafe { encoder.setBuffer_offset_atIndex(Some(&into), 0, 0) };
        encoder.dispatchThreads_threadsPerThreadgroup(size([threads, 1, 1]), size([1, 1, 1]));
        encoder.endEncoding();
        let status = super::api_probes::run(&command_buffer);
        Ok((status, shared_bytes(&into, BYTES as u64)))
    }

    /// [`ConsumersCall::SourceOptions`].
    fn source_options(&self) -> Answer<Facts> {
        use crate::consumers_calls::{
            CALLS_THE_DOUBLER, COUNT, DOUBLES, TELLS_ITS_OPTIONS, VERSIONS,
        };
        let device = &self.device;
        let compiled = |source: &str, options: &MTLCompileOptions| {
            made(
                device
                    .newLibraryWithSource_options_error(&NSString::from_str(source), Some(options)),
                "NewLibrary",
            )
        };
        let mut facts = Facts::new();
        for raw in VERSIONS {
            let options = MTLCompileOptions::new();
            options.setLanguageVersion(MTLLanguageVersion(raw as usize));
            let value = NSNumber::new_u32(COUNT);
            let value: &NSObject = &value;
            let macros = NSDictionary::from_slices(&[&*NSString::from_str("CC_COUNT")], &[value]);
            // SAFETY: a dictionary of a string's name and a number, as the header asks.
            unsafe { options.setPreprocessorMacros(Some(&macros)) };
            let library = compiled(TELLS_ITS_OPTIONS, &options)?;
            let told = library.newFunctionWithName(&NSString::from_str("cc_told"));
            let (status, words) = self.written_by(&*some(told, "NewFunction")?, None, 1)?;
            let version = format!("version-{}-{}", raw >> 16, raw & 0xffff);
            facts = facts
                .value(format!("{version}/status"), status.value())
                .bytes(format!("{version}/words"), words[..12].to_vec());
        }
        // Metal takes a dynamic library's functions from the file its install name names.
        let file = self.scratch.dir().join("cc_doubles.metallib");
        let options = MTLCompileOptions::new();
        options.setLibraryType(MTLLibraryType::Dynamic);
        options.setInstallName(Some(&NSString::from_str(&file.to_string_lossy())));
        let doubles = made(
            device.newDynamicLibrary_error(&*compiled(DOUBLES, &options)?),
            "NewDynamicLibrary",
        )?;
        made(
            doubles.serializeToURL_error(&*file_url(&file)?),
            "SerializeToURL",
        )?;
        let options = MTLCompileOptions::new();
        options.setLibraries(Some(&NSArray::from_retained_slice(std::slice::from_ref(
            &doubles,
        ))));
        let library = compiled(CALLS_THE_DOUBLER, &options)?;
        let calls = library.newFunctionWithName(&NSString::from_str("cc_calls"));
        let (status, words) =
            self.written_by(&*some(calls, "NewFunction")?, Some(&doubles), WORDS as u32)?;
        Ok(facts
            .value("calls-a-dynamic-library/status", status.value())
            .bytes("calls-a-dynamic-library/words", words))
    }

    /// [`ConsumersCall::LibraryUrls`].
    fn library_urls(&self) -> Answer<Facts> {
        let dir = self.scratch.dir().join("cc urls");
        let written = |error: std::io::Error| Failure::named("Scratch", error.to_string());
        std::fs::create_dir_all(&dir).map_err(written)?;
        let source = dir.join("cc_read.metal");
        let library = dir.join("cc_read.metallib");
        std::fs::write(&source, crate::consumers_calls::READS_BY_ADDRESS).map_err(written)?;
        super::xcrun(
            "metal",
            &["-o".as_ref(), library.as_os_str(), source.as_os_str()],
        )
        .map_err(|error| Failure::named("Metal", error))?;
        let path = library.to_str().unwrap_or_default().replace(' ', "%20");
        let mut facts = Facts::new();
        for (name, url) in [
            ("file", format!("file://{path}")),
            ("no-scheme", path.clone()),
            ("another-scheme", format!("cc-library:{path}")),
            (
                "another-scheme-and-a-host",
                format!("cc-library://host{path}"),
            ),
        ] {
            let url = some(NSURL::URLWithString(&NSString::from_str(&url)), "NSURL")?;
            let made = self.device.newLibraryWithURL_error(&url);
            facts = facts.truth(
                format!("{name}/names-the-kernel"),
                made.is_ok_and(|library| {
                    library
                        .functionNames()
                        .iter()
                        .any(|name| name.to_string() == "cc_read")
                }),
            );
        }
        Ok(facts)
    }

    /// [`ConsumersCall::PurgeableContents`]. No command uses a resource whose contents are given up:
    /// Metal states nothing of one.
    fn purgeable_contents(&self) -> Answer<Facts> {
        /// The side of the texture and of the buffer's square of words: 1 MiB each, as a small
        /// resource shares its memory with others and keeps it.
        const SIDE: usize = 512;
        let queue = new_queue(&self.device)?;
        let words = ramp(3, WORDS);
        let source = self.shared(BYTES)?;
        super::api_probes::write_words(&source, 0, &words);
        let buffer = some(
            (self.device).newBufferWithLength_options(
                4 * SIDE * SIDE,
                MTLResourceOptions::StorageModePrivate,
            ),
            "NewBuffer",
        )?;
        // SAFETY: a width and a height Metal takes.
        let descriptor = unsafe {
            MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                MTLPixelFormat::R32Uint,
                SIDE,
                SIDE,
                false,
            )
        };
        descriptor.setStorageMode(MTLStorageMode::Private);
        let texture = some(
            self.device.newTextureWithDescriptor(&descriptor),
            "NewTexture",
        )?;
        let through = [
            ("asked-as-made", MTLPurgeableState::KeepCurrent),
            ("emptied", MTLPurgeableState::Empty),
            ("asked-emptied", MTLPurgeableState::KeepCurrent),
            ("taken-back", MTLPurgeableState::NonVolatile),
            ("asked-taken-back", MTLPurgeableState::KeepCurrent),
        ];
        let mut facts = Facts::new();
        for (name, state) in through {
            let (of_buffer, of_texture) = (
                buffer.setPurgeableState(state),
                texture.setPurgeableState(state),
            );
            facts = facts
                .count(format!("buffer/{name}"), of_buffer.0 as u64)
                .count(format!("texture/{name}"), of_texture.0 as u64);
        }
        let (from_buffer, from_texture) = (self.shared(BYTES)?, self.shared(BYTES)?);
        let command_buffer = command_buffer_of(&queue)?;
        let blit = super::blit_encoder(&command_buffer)?;
        let (row, whole) = (4 * TEXELS, size([TEXELS as u32, TEXELS as u32, 1]));
        let origin = MTLOrigin { x: 0, y: 0, z: 0 };
        // SAFETY: each buffer holds `BYTES` bytes, which are `TEXELS` rows of `TEXELS` words, and
        // the texture's first corner has as many.
        unsafe {
            blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                &source, 0, &buffer, 0, BYTES,
            );
            blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                &buffer,
                0,
                &from_buffer,
                0,
                BYTES,
            );
            blit.copyFromBuffer_sourceOffset_sourceBytesPerRow_sourceBytesPerImage_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                &source, 0, row, BYTES, whole, &texture, 0, 0, origin,
            );
            blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
                &texture, 0, 0, origin, whole, &from_texture, 0, row, BYTES,
            );
        }
        blit.endEncoding();
        let status = super::api_probes::run(&command_buffer);
        Ok(facts
            .value("written-again/status", status.value())
            .bytes("buffer/words", shared_bytes(&from_buffer, BYTES as u64))
            .bytes("texture/words", shared_bytes(&from_texture, BYTES as u64)))
    }

    /// [`ConsumersCall::WriteRounding`].
    fn write_rounding(&self) -> Answer<Facts> {
        use crate::consumers_calls::{rounded_texels, ROUNDED_SIDE, STORES_ITS_TEXEL};
        let device = &*self.device;
        require_selector(
            device,
            sel!(supportsTextureWriteRoundingMode:),
            "supportsTextureWriteRoundingMode:",
        )?;
        let descriptor = MTLRenderPipelineDescriptor::new();
        require_selector(
            &*descriptor,
            sel!(setTextureWriteRoundingMode:),
            "setTextureWriteRoundingMode:",
        )?;
        let library = made(self.compiled(STORES_ITS_TEXEL), "NewLibrary")?;
        let function = |name: &str| {
            some(
                library.newFunctionWithName(&NSString::from_str(name)),
                "NewFunction",
            )
        };
        descriptor.setVertexFunction(Some(&*function("cc_whole")?));
        descriptor.setFragmentFunction(Some(&*function("cc_stores")?));
        // SAFETY: attachment 0 is inside the fixed-size array every descriptor holds.
        let colour = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) };
        colour.setPixelFormat(MTLPixelFormat::RGBA16Float);
        let texels = rounded_texels();
        let from = self.shared(4 * texels.len())?;
        super::api_probes::write_words(&from, 0, &texels);
        let side = ROUNDED_SIDE as usize;
        let length = 8 * side * side;
        let queue = new_queue(&self.device)?;
        let mut facts = Facts::new();
        for mode in 0..3usize {
            // SAFETY: the device answers it, of one unsigned word and a BOOL.
            let taken: bool = unsafe { msg_send![device, supportsTextureWriteRoundingMode: mode] };
            facts = facts.truth(format!("mode-{mode}/supported"), taken);
            if !taken {
                continue;
            }
            // SAFETY: the descriptor answers it, of one unsigned word and nothing back.
            unsafe {
                let () = msg_send![&*descriptor, setTextureWriteRoundingMode: mode];
            }
            let state = made(
                self.device
                    .newRenderPipelineStateWithDescriptor_error(&descriptor),
                "NewRenderPipelineState",
            )?;
            // SAFETY: a width and a height Metal takes.
            let of = unsafe {
                MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(
                    MTLPixelFormat::RGBA16Float,
                    side,
                    side,
                    false,
                )
            };
            of.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderWrite);
            of.setStorageMode(MTLStorageMode::Private);
            let target = some(self.device.newTextureWithDescriptor(&of), "NewTexture")?;
            let written = some(self.device.newTextureWithDescriptor(&of), "NewTexture")?;
            let pass = MTLRenderPassDescriptor::new();
            // SAFETY: attachment 0 is inside the fixed-size array every descriptor holds.
            let colour = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
            colour.setTexture(Some(&target));
            colour.setLoadAction(MTLLoadAction::Clear);
            colour.setStoreAction(MTLStoreAction::Store);
            let command_buffer = command_buffer_of(&queue)?;
            let encoder = some(
                command_buffer.renderCommandEncoderWithDescriptor(&pass),
                "RenderCommandEncoder",
            )?;
            encoder.setRenderPipelineState(&state);
            // SAFETY: the fragment function reads a texel of `from` and writes one of `written` for
            // each pixel of a target of their size.
            unsafe {
                encoder.setFragmentBuffer_offset_atIndex(Some(&from), 0, 0);
                encoder.setFragmentTexture_atIndex(Some(&written), 0);
                encoder.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3);
            }
            encoder.endEncoding();
            let read = [self.shared(length)?, self.shared(length)?];
            let blit = super::blit_encoder(&command_buffer)?;
            for (texture, into) in [&target, &written].into_iter().zip(&read) {
                // SAFETY: the buffer holds the texture's `side` rows of `side` eight-byte texels.
                unsafe {
                    blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
                        texture,
                        0,
                        0,
                        MTLOrigin { x: 0, y: 0, z: 0 },
                        size([ROUNDED_SIDE, ROUNDED_SIDE, 1]),
                        into,
                        0,
                        8 * side,
                        length,
                    );
                }
            }
            blit.endEncoding();
            let status = super::api_probes::run(&command_buffer);
            facts = facts
                .value(format!("mode-{mode}/status"), status.value())
                .bytes(
                    format!("mode-{mode}/colour"),
                    shared_bytes(&read[0], length as u64),
                )
                .bytes(
                    format!("mode-{mode}/written"),
                    shared_bytes(&read[1], length as u64),
                );
        }
        Ok(facts)
    }

    /// [`ConsumersCall::StitchedFunction`].
    fn stitched_function(&self) -> Answer<Facts> {
        let library = made(
            self.compiled(crate::consumers_calls::STITCHABLE),
            "NewLibrary",
        )?;
        let name = |name: &str| NSString::from_str(name);
        let function = |named: &str| some(library.newFunctionWithName(&name(named)), "NewFunction");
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
                &name(named),
                &NSArray::from_slice(arguments),
                &NSArray::new(),
            )
        };
        // (a + b) * 3 + a.
        let (a, b) = (input(0), input(1));
        let sum = node(
            "cc_added",
            &[ProtocolObject::from_ref(&*a), ProtocolObject::from_ref(&*b)],
        );
        let scaled = node("cc_scaled", &[ProtocolObject::from_ref(&*sum)]);
        let whole = node(
            "cc_added",
            &[
                ProtocolObject::from_ref(&*scaled),
                ProtocolObject::from_ref(&*a),
            ],
        );
        let graph = MTLFunctionStitchingGraph::initWithFunctionName_nodes_outputNode_attributes(
            MTLFunctionStitchingGraph::alloc(),
            &name("cc_graph"),
            &NSArray::from_slice(&[&*sum, &*scaled]),
            Some(&whole),
            &NSArray::new(),
        );
        let descriptor = MTLStitchedLibraryDescriptor::new();
        descriptor.setFunctionGraphs(&NSArray::from_slice(&[&*graph]));
        let of = [function("cc_added")?, function("cc_scaled")?];
        // SAFETY: both are stitchable functions of this device.
        unsafe { descriptor.setFunctions(&NSArray::from_retained_slice(&of)) };
        let stitched = made(
            self.device
                .newLibraryWithStitchedDescriptor_error(&descriptor),
            "NewLibraryWithStitchedDescriptor",
        )?;
        let names: Vec<String> = (stitched.functionNames().iter())
            .map(|name| name.to_string())
            .collect();
        let made_of = some(
            stitched.newFunctionWithName(&name("cc_graph")),
            "NewFunction",
        )?;
        let linked = MTLLinkedFunctions::new();
        linked.setFunctions(Some(&NSArray::from_slice(&[&*made_of])));
        let pipeline = MTLComputePipelineDescriptor::new();
        pipeline.setComputeFunction(Some(&*function("cc_through")?));
        pipeline.setLinkedFunctions(Some(&linked));
        let (status, words) = self.written_with(&pipeline, WORDS as u32)?;
        Ok(Facts::new()
            .value("library/functions", Value::Lines(names))
            .count("function/type", made_of.functionType().0 as u64)
            .value("called/status", status.value())
            .bytes("called/words", words))
    }

    /// [`ConsumersCall::CounterSamples`].
    fn counter_samples(&self) -> Answer<Facts> {
        let device = &*self.device;
        // SAFETY: a constant of the framework's.
        let timestamps: &NSString = unsafe { MTLCommonCounterSetTimestamp };
        let sets = some(device.counterSets(), "counterSets")?;
        let set = some(
            sets.iter().find(|set| &*set.name() == timestamps),
            "MTLCommonCounterSetTimestamp",
        )?;
        // SAFETY: a constant of the framework's.
        let timestamp: &NSString = unsafe { MTLCommonCounterTimestamp };
        let mut facts = Facts::new().truth(
            "timestamp-set/holds-the-timestamp",
            (set.counters().iter()).any(|counter| &*counter.name() == timestamp),
        );
        let at = |point: MTLCounterSamplingPoint| device.supportsCounterSampling(point);
        let of_passes = at(MTLCounterSamplingPoint::AtStageBoundary);
        let of_dispatches = at(MTLCounterSamplingPoint::AtDispatchBoundary);
        facts = facts.truth(
            "sampled/around-a-pass-or-a-dispatch",
            of_passes || of_dispatches,
        );
        if !of_passes && !of_dispatches {
            return Ok(facts);
        }
        let descriptor = MTLCounterSampleBufferDescriptor::new();
        descriptor.setCounterSet(Some(&set));
        descriptor.setStorageMode(MTLStorageMode::Shared);
        // SAFETY: a count within every device's most.
        unsafe { descriptor.setSampleCount(4) };
        let samples = made(
            device.newCounterSampleBufferWithDescriptor_error(&descriptor),
            "NewCounterSampleBuffer",
        )?;
        facts = facts.count("sample-buffer/samples", samples.sampleCount() as u64);
        let function = self.compiled_function(crate::consumers_calls::REFUSABLE, "cc_plain")?;
        let state = self.pipeline(&function)?;
        let queue = new_queue(&self.device)?;
        let (into, resolved) = (self.shared(BYTES)?, self.shared(4 * 8)?);
        let command_buffer = command_buffer_of(&queue)?;
        for pass in 0..2 {
            let descriptor = MTLComputePassDescriptor::computePassDescriptor();
            if of_passes {
                // SAFETY: attachment 0 is inside the fixed-size array every descriptor holds, and
                // the sample buffer holds four samples.
                unsafe {
                    let sampled = descriptor
                        .sampleBufferAttachments()
                        .objectAtIndexedSubscript(0);
                    sampled.setSampleBuffer(Some(&samples));
                    sampled.setStartOfEncoderSampleIndex(2 * pass);
                    sampled.setEndOfEncoderSampleIndex(2 * pass + 1);
                }
            }
            let encoder = some(
                command_buffer.computeCommandEncoderWithDescriptor(&descriptor),
                "ComputeCommandEncoder",
            )?;
            let sample = |at: usize| {
                if !of_passes {
                    // SAFETY: the sample buffer holds four samples, and the device samples at a
                    // dispatch's boundary.
                    unsafe {
                        encoder.sampleCountersInBuffer_atSampleIndex_withBarrier(&samples, at, true)
                    }
                }
            };
            sample(2 * pass);
            encoder.setComputePipelineState(&state);
            // SAFETY: the kernel writes `WORDS` words of its only buffer.
            unsafe { encoder.setBuffer_offset_atIndex(Some(&into), 0, 0) };
            encoder
                .dispatchThreads_threadsPerThreadgroup(size([WORDS as u32, 1, 1]), size([8, 1, 1]));
            sample(2 * pass + 1);
            encoder.endEncoding();
        }
        let status = super::api_probes::run(&command_buffer);
        // A command buffer of its own, after the passes': a blit in theirs resolves what the host
        // reads on one run and not on another (measured, M3 Max).
        let command_buffer = command_buffer_of(&queue)?;
        let blit = super::blit_encoder(&command_buffer)?;
        // SAFETY: the buffer holds four timestamps, a word pair each.
        unsafe {
            blit.resolveCounters_inRange_destinationBuffer_destinationOffset(
                &samples,
                NSRange::new(0, 4),
                &resolved,
                0,
            );
        }
        blit.endEncoding();
        let copied = super::api_probes::run(&command_buffer);
        // SAFETY: the four samples, whose command buffer completed.
        let read = some(
            unsafe { samples.resolveCounterRange(NSRange::new(0, 4)) },
            "resolveCounterRange",
        )?
        .to_vec();
        let times: Vec<u64> = (read.as_chunks::<8>().0.iter())
            .map(|time| u64::from_le_bytes(*time))
            .collect();
        let told = times.len() == 4 && !times.iter().any(|&time| time == 0 || time == u64::MAX);
        facts = facts
            .value("passes/status", status.value())
            .truth("passes/each-sample-is-a-time", told)
            .truth(
                "passes/the-first-ends-after-it-starts",
                times[1] >= times[0],
            )
            .truth(
                "passes/the-second-ends-after-it-starts",
                times[3] >= times[2],
            )
            .truth(
                "passes/the-second-starts-after-the-first",
                times[2] >= times[0],
            )
            .truth(
                "passes/the-second-ends-after-the-first",
                times[3] >= times[1],
            )
            .value("blit/status", copied.value())
            .truth(
                "blit/resolves-the-same",
                shared_bytes(&resolved, 32) == read,
            );
        let now = || {
            let (mut cpu, mut gpu) = (0u64, 0u64);
            // SAFETY: two words of this frame's, which the call writes.
            unsafe {
                device.sampleTimestamps_gpuTimestamp(
                    NonNull::from(&mut cpu),
                    NonNull::from(&mut gpu),
                );
            }
            [cpu, gpu]
        };
        let (first, second) = (now(), now());
        Ok(facts
            .truth("now/the-hosts-does-not-fall", second[0] >= first[0])
            .truth("now/the-gpus-does-not-fall", second[1] >= first[1])
            .truth("now/after-the-passes", first[1] >= times[3]))
    }

    /// [`ConsumersCall::Submission`].
    fn submission(&self) -> Answer<Facts> {
        use crate::consumers_calls::{FINISHED, HANDLERS, SIGNALLED};
        extern "C" {
            /// The label of a dispatch queue: of the one this runs on for null.
            fn dispatch_queue_get_label(queue: *const std::ffi::c_void) -> *const std::ffi::c_char;
        }
        type Handler = dyn Fn(NonNull<ProtocolObject<dyn MTLCommandBuffer>>);
        let queue = new_queue(&self.device)?;
        let queue = &*queue;
        require_selector(queue, sel!(finish), "finish")?;
        require_selector(queue, sel!(setCompletionQueue:), "setCompletionQueue:")?;
        let filled = |command_buffer: &ProtocolObject<dyn MTLCommandBuffer>| -> Answer<Buffer> {
            let into = self.shared(BYTES)?;
            let blit = super::blit_encoder(command_buffer)?;
            blit.fillBuffer_range_value(&into, NSRange::new(0, BYTES), 0x5a);
            blit.endEncoding();
            Ok(into)
        };
        let landed = |into: &Buffer| shared_bytes(into, BYTES as u64) == vec![0x5a; BYTES];
        let committed = |status: MTLCommandBufferStatus| {
            matches!(
                status,
                MTLCommandBufferStatus::Committed
                    | MTLCommandBufferStatus::Scheduled
                    | MTLCommandBufferStatus::Completed
            )
        };

        let command_buffer = command_buffer_of(queue)?;
        let selector = sel!(commitAndWaitUntilSubmitted);
        require_selector(&*command_buffer, selector, "commitAndWaitUntilSubmitted")?;
        let into = filled(&command_buffer)?;
        // SAFETY: the buffer answers it, of no argument and a BOOL.
        let submitted: bool = unsafe { msg_send![&*command_buffer, commitAndWaitUntilSubmitted] };
        let mut facts = Facts::new()
            .truth("submitted/answered", submitted)
            .truth("submitted/is-committed", committed(command_buffer.status()));
        command_buffer.waitUntilCompleted();
        facts = facts.truth("submitted/work-landed", landed(&into));

        let handlers = dispatch2::DispatchQueue::new(HANDLERS, None);
        // SAFETY: the queue answers it, of a dispatch queue, which it retains, and nothing back.
        unsafe {
            let () = msg_send![queue, setCompletionQueue: &*handlers];
        }
        let (sender, ran) = mpsc::channel::<String>();
        let handler: block2::RcBlock<Handler> =
            block2::RcBlock::new(move |_: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                // SAFETY: null asks for the queue this runs on, whose label is a C string that
                // lives as long as the queue does.
                let label =
                    unsafe { std::ffi::CStr::from_ptr(dispatch_queue_get_label(std::ptr::null())) };
                let _ = sender.send(label.to_string_lossy().into_owned());
            });
        let mut held = Vec::new();
        for _ in 0..FINISHED {
            let command_buffer = command_buffer_of(queue)?;
            let into = filled(&command_buffer)?;
            // SAFETY: the block lives past `finish`, which returns after every handler.
            unsafe { command_buffer.addCompletedHandler(block2::RcBlock::as_ptr(&handler)) };
            command_buffer.commit();
            held.push((command_buffer, into));
        }
        // SAFETY: the queue answers it, of no argument and nothing back.
        unsafe {
            let () = msg_send![queue, finish];
        }
        let labels: Vec<String> = ran.try_iter().collect();
        facts = facts
            .count("finished/handlers-run", labels.len() as u64)
            .truth(
                "finished/on-the-completion-queue",
                labels.iter().all(|label| label == HANDLERS),
            )
            .truth(
                "finished/every-buffer-completed",
                (held.iter()).all(|(command_buffer, into)| {
                    command_buffer.status() == MTLCommandBufferStatus::Completed && landed(into)
                }),
            );

        let event = some(self.device.newSharedEvent(), "NewSharedEvent")?;
        let command_buffer = command_buffer_of(queue)?;
        let selector = sel!(encodeSignalEventScheduled:value:);
        require_selector(
            &*command_buffer,
            selector,
            "encodeSignalEventScheduled:value:",
        )?;
        // SAFETY: the buffer answers it, of an event, which it retains, a word and nothing back.
        unsafe {
            let () =
                msg_send![&*command_buffer, encodeSignalEventScheduled: &*event, value: SIGNALLED];
        }
        let into = filled(&command_buffer)?;
        let (sender, seen) = mpsc::channel::<u64>();
        let read = event.clone();
        let scheduled: block2::RcBlock<Handler> =
            block2::RcBlock::new(move |_: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                let _ = sender.send(read.signaledValue());
            });
        // SAFETY: the block lives past the buffer's completion, awaited below.
        unsafe { command_buffer.addScheduledHandler(block2::RcBlock::as_ptr(&scheduled)) };
        let status = super::api_probes::run(&command_buffer);
        let seen = seen.recv_timeout(crate::api_probes::BOUND).ok();
        Ok(facts
            .value("signalled/status", status.value())
            .truth(
                "signalled/before-the-scheduled-handler",
                seen == Some(SIGNALLED),
            )
            .count("signalled/value", event.signaledValue())
            .truth("signalled/work-landed", landed(&into)))
    }

    /// [`ConsumersCall::QueuePriorities`].
    fn queue_priorities(&self) -> Answer<Facts> {
        let queue = new_queue(&self.device)?;
        let queue = &*queue;
        for (selector, name) in [
            (sel!(setGPUPriority:), "setGPUPriority:"),
            (sel!(setBackgroundGPUPriority:), "setBackgroundGPUPriority:"),
            (sel!(getGPUPriority), "getGPUPriority"),
            (sel!(getBackgroundGPUPriority), "getBackgroundGPUPriority"),
        ] {
            require_selector(queue, selector, name)?;
        }
        let read = |facts: Facts, name: &str| -> Answer<Facts> {
            // SAFETY: the queue answers both, each of no argument and an unsigned word.
            let (own, background): (NSUInteger, NSUInteger) = unsafe {
                (
                    msg_send![queue, getGPUPriority],
                    msg_send![queue, getBackgroundGPUPriority],
                )
            };
            let into = self.shared(BYTES)?;
            let command_buffer = command_buffer_of(queue)?;
            let blit = super::blit_encoder(&command_buffer)?;
            blit.fillBuffer_range_value(&into, NSRange::new(0, BYTES), 0x5a);
            blit.endEncoding();
            let status = super::api_probes::run(&command_buffer);
            Ok(facts
                .count(format!("{name}/priority"), own as u64)
                .count(format!("{name}/background"), background as u64)
                .value(format!("{name}/work"), status.value())
                .truth(
                    format!("{name}/work-landed"),
                    shared_bytes(&into, BYTES as u64) == vec![0x5a; BYTES],
                ))
        };
        let mut facts = read(Facts::new(), "as-made")?;
        for (name, background, priority) in [
            ("background-set-to-2", true, 2usize),
            ("set-to-2", false, 2),
            ("set-to-0", false, 0),
            ("set-back-to-1", false, 1),
        ] {
            // SAFETY: the queue answers both, each of one unsigned word and a BOOL.
            let took: bool = unsafe {
                if background {
                    msg_send![queue, setBackgroundGPUPriority: priority]
                } else {
                    msg_send![queue, setGPUPriority: priority]
                }
            };
            facts = read(facts.truth(format!("{name}/answered"), took), name)?;
        }
        Ok(facts)
    }

    /// [`ConsumersCall::DepthStencilMember`].
    fn depth_stencil_member(&self) -> Answer<Facts> {
        let function =
            self.compiled_function(crate::consumers_calls::STATE_AND_WORDS, "cc_beside")?;
        let mut reflection = None;
        let descriptor = MTLComputePipelineDescriptor::new();
        descriptor.setComputeFunction(Some(&function));
        let state = made(
            (self.device).newComputePipelineStateWithDescriptor_options_reflection_error(
                &descriptor,
                MTLPipelineOption::BindingInfo | MTLPipelineOption::BufferTypeInfo,
                Some(&mut reflection),
            ),
            "NewComputePipelineState",
        )?;
        let reflection: Retained<MTLComputePipelineReflection> =
            some(reflection, "ComputePipelineReflection")?;
        let bindings = reflection.bindings();
        let binding = some(
            bindings.iter().find(|binding| binding.index() == 0),
            "BufferBinding",
        )?;
        let buffer: &ProtocolObject<dyn MTLBufferBinding> =
            super::conforming(&binding, c"MTLBufferBinding")?;
        let members = some(buffer.bufferStructType(), "BufferStructType")?.members();
        let mut facts = Facts::new().count("reflection/members", members.len() as u64);
        for member in members.iter() {
            let name = member.name().to_string();
            facts = facts
                .count(
                    format!("reflection/{name}/data-type"),
                    member.dataType().0 as u64,
                )
                .count(
                    format!("reflection/{name}/id"),
                    member.argumentIndex() as u64,
                );
        }
        // SAFETY: buffer index 0 is the kernel's argument buffer.
        let encoder = unsafe { function.newArgumentEncoderWithBufferIndex(0) };
        let held = self.shared(encoder.encodedLength().max(16))?;
        let source = self.shared(BYTES)?;
        super::api_probes::write_words(&source, 0, &ramp(9, WORDS));
        let set = self.new_set()?;
        set.addAllocation(ProtocolObject::from_ref(&*source));
        set.commit();
        let queue = new_queue(&self.device)?;
        queue.addResidencySet(&set);
        let tested: Retained<ProtocolObject<dyn MTLDepthStencilState>> = some(
            (self.device).newDepthStencilStateWithDescriptor(&MTLDepthStencilDescriptor::new()),
            "NewDepthStencilState",
        )?;
        for (name, member) in [
            ("left-out", None),
            ("set", Some(Some(&*tested))),
            ("set-to-nil", Some(None)),
        ] {
            // SAFETY: `held` holds the encoder's length, and both indices are the struct's.
            unsafe {
                encoder.setArgumentBuffer_offset(Some(&held), 0);
                encoder.setBuffer_offset_atIndex(Some(&source), 0, 1);
                if let Some(state) = member {
                    encoder.setDepthStencilState_atIndex(state, 0);
                }
            }
            let into = self.shared(BYTES)?;
            let status = self.read_by_address(&queue, &state, &held, &into, None)?;
            facts = facts
                .value(format!("{name}/status"), status.value())
                .bytes(format!("{name}/words"), shared_bytes(&into, BYTES as u64));
        }
        Ok(facts)
    }
}
