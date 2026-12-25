//! Metal's side of the calls of [`crate::consumers_calls`] that lie beside a program's own work: what
//! of a heap shares bytes, a queue that runs nothing, a held commit, events by their ports, a
//! view at an index, a rate map set again, what a function says of itself, and the sample positions
//! of a pass.

use super::consumers_calls::{made, some, Buffer};
use super::consumers_objects::{flat, named};
use super::{
    blit_encoder, command_buffer_of, compute_encoder, new_queue, require_selector, shared_bytes,
    MetalSide,
};
use crate::api_probes::Facts;
use crate::case::Answer;
use crate::consumers_calls::{FUNCTION_KINDS, PLACED, REFUSABLE};
use crate::transcript::{FloatWidth, Value};
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2::{msg_send, sel, AnyThread, Encode, Encoding, RefEncode};
use objc2_foundation::{NSArray, NSRange, NSString};
use objc2_metal::{
    MTLBinding, MTLBlitCommandEncoder, MTLClearColor, MTLCommandBuffer, MTLCommandBufferStatus,
    MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder, MTLDevice, MTLHeap,
    MTLHeapDescriptor, MTLHeapType, MTLLoadAction, MTLOrigin, MTLPixelFormat, MTLPrimitiveType,
    MTLPurgeableState, MTLRasterizationRateLayerDescriptor, MTLRasterizationRateMap,
    MTLRasterizationRateMapDescriptor, MTLRenderCommandEncoder, MTLRenderPassDescriptor,
    MTLRenderPipelineDescriptor, MTLRenderPipelineState, MTLResource, MTLResourceOptions,
    MTLSamplePosition, MTLSharedEvent, MTLSize, MTLStorageMode, MTLStoreAction, MTLTexture,
    MTLTextureSwizzle, MTLTextureSwizzleChannels, MTLTextureType, MTLTextureUsage,
};

type Texture = Retained<ProtocolObject<dyn MTLTexture>>;
type Resource = Retained<ProtocolObject<dyn MTLResource>>;
type Shared = Retained<ProtocolObject<dyn MTLSharedEvent>>;
type CommandBuffer = Retained<ProtocolObject<dyn MTLCommandBuffer>>;

/// The side of the textures here, their rows' bytes, and all their bytes.
const SIDE: usize = 4;
const ROW: usize = 256;
const LENGTH: usize = ROW * SIDE;

/// The bytes `bitCodeHash` answers the address of, a structure Metal does not name.
#[repr(C)]
struct Hash([u8; 32]);

// SAFETY: the structure's one member is the 32 bytes.
unsafe impl Encode for Hash {
    const ENCODING: Encoding = Encoding::Struct("?", &[<[u8; 32]>::ENCODING]);
}

// SAFETY: a pointer to it is one to that structure.
unsafe impl RefEncode for Hash {
    const ENCODING_REF: Encoding = Encoding::Pointer(&Self::ENCODING);
}

/// A color of whole channels.
fn color([red, green, blue]: [u8; 3]) -> MTLClearColor {
    MTLClearColor {
        red: f64::from(red),
        green: f64::from(green),
        blue: f64::from(blue),
        alpha: 1.0,
    }
}

/// The first word of a buffer.
fn word(buffer: &Buffer) -> u64 {
    let bytes = shared_bytes(buffer, 4);
    u64::from(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

impl MetalSide {
    /// A Private `RGBA8Unorm` target.
    fn target(&self) -> Answer<Texture> {
        let descriptor = flat(MTLPixelFormat::RGBA8Unorm, [SIDE; 2]);
        descriptor.setUsage(
            MTLTextureUsage::RenderTarget
                | MTLTextureUsage::ShaderRead
                | MTLTextureUsage::PixelFormatView,
        );
        descriptor.setStorageMode(MTLStorageMode::Private);
        some(
            self.device.newTextureWithDescriptor(&descriptor),
            "NewTexture",
        )
    }

    /// Clears `target` in a pass of `command_buffer`.
    fn cleared(command_buffer: &CommandBuffer, target: &Texture, channels: [u8; 3]) -> Answer<()> {
        let pass = MTLRenderPassDescriptor::renderPassDescriptor();
        // SAFETY: index 0 is an attachment every pass has.
        let attachment = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
        attachment.setTexture(Some(target));
        attachment.setLoadAction(MTLLoadAction::Clear);
        attachment.setStoreAction(MTLStoreAction::Store);
        attachment.setClearColor(color(channels));
        some(
            command_buffer.renderCommandEncoderWithDescriptor(&pass),
            "RenderCommandEncoder",
        )?
        .endEncoding();
        Ok(())
    }

    /// Copies `texture`, of [`SIDE`] a side and four bytes a texel, into `into`.
    fn copied(command_buffer: &CommandBuffer, texture: &Texture, into: &Buffer) -> Answer<()> {
        let blit = blit_encoder(command_buffer)?;
        // SAFETY: the texture's one level, whole, into a buffer of its rows.
        unsafe {
            blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
                texture,
                0,
                0,
                MTLOrigin { x: 0, y: 0, z: 0 },
                MTLSize { width: SIDE, height: SIDE, depth: 1 },
                into,
                0,
                ROW,
                LENGTH,
            );
        }
        blit.endEncoding();
        Ok(())
    }

    /// Fills `into` in a blit pass of `command_buffer`.
    fn filled(command_buffer: &CommandBuffer, into: &Buffer, byte: u8) -> Answer<()> {
        let blit = blit_encoder(command_buffer)?;
        blit.fillBuffer_range_value(into, NSRange::new(0, LENGTH), byte);
        blit.endEncoding();
        Ok(())
    }

    /// [`crate::consumers_calls::ConsumersCall::AliasedResources`].
    pub(super) fn aliased_resources(&self) -> Answer<Facts> {
        const PIECE: usize = 0x8000;
        let descriptor = MTLHeapDescriptor::new();
        descriptor.setType(MTLHeapType::Placement);
        descriptor.setSize(0x80000);
        descriptor.setStorageMode(MTLStorageMode::Private);
        let options = MTLResourceOptions::StorageModePrivate;
        let heap = |descriptor: &MTLHeapDescriptor| {
            some(self.device.newHeapWithDescriptor(descriptor), "NewHeap")
        };
        let (held, other) = (heap(&descriptor)?, heap(&descriptor)?);
        let placed = |heap: &ProtocolObject<dyn MTLHeap>, offset: usize, length: usize| {
            // SAFETY: a range inside the heap, at a multiple of 16 KiB.
            let buffer =
                unsafe { heap.newBufferWithLength_options_offset(length, options, offset) };
            some(buffer, "NewBufferInHeap").map(ProtocolObject::from_retained)
        };
        let of_a_texel = flat(MTLPixelFormat::R32Uint, [16; 2]);
        of_a_texel.setStorageMode(MTLStorageMode::Private);
        of_a_texel.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::PixelFormatView);
        // SAFETY: an offset of 128 KiB, a multiple of any alignment a texture of this size has.
        let texture = unsafe { held.newTextureWithDescriptor_offset(&of_a_texel, 4 * PIECE) };
        let texture = some(texture, "NewTextureInHeap")?;
        let view = some(
            texture.newTextureViewWithPixelFormat(MTLPixelFormat::R32Float),
            "NewTextureView",
        )?;
        let own = some(
            self.device.newBufferWithLength_options(PIECE, options),
            "NewBuffer",
        )?;
        let resources: [(&str, Resource); 9] = [
            ("buffer", placed(&held, 0, PIECE)?),
            ("from-its-middle", placed(&held, PIECE / 2, PIECE)?),
            ("behind-it", placed(&held, PIECE, PIECE)?),
            ("over-it", placed(&held, 0, PIECE)?),
            ("under-the-texture", placed(&held, 4 * PIECE, 2 * PIECE)?),
            ("texture", ProtocolObject::from_retained(texture)),
            ("view-of-the-texture", ProtocolObject::from_retained(view)),
            ("in-another-heap", placed(&other, 0, PIECE)?),
            ("in-no-heap", ProtocolObject::from_retained(own)),
        ];
        for (_, resource) in &resources {
            require_selector(&**resource, sel!(doesAliasResource:), "doesAliasResource:")?;
        }
        // SAFETY: private: a resource answers it, of a resource and a BOOL.
        let aliases = |a: &Resource, b: &Resource| -> bool {
            unsafe { msg_send![&**a, doesAliasResource: &**b] }
        };
        let mut facts = Facts::new();
        for (name, resource) in &resources {
            facts = facts
                .value(
                    format!("{name}/aliases"),
                    Value::List(
                        (resources.iter())
                            .map(|(_, of)| Value::Bool(aliases(resource, of)))
                            .collect(),
                    ),
                )
                .truth(format!("{name}/aliasable"), resource.isAliasable());
        }
        let first = &resources[0].1;
        for selector in [
            (
                sel!(doesAliasAllResources:count:),
                "doesAliasAllResources:count:",
            ),
            (
                sel!(doesAliasAnyResources:count:),
                "doesAliasAnyResources:count:",
            ),
        ] {
            require_selector(&**first, selector.0, selector.1)?;
        }
        for (name, list) in [
            ("two-over-it", &[1usize, 3][..]),
            ("one-over-it", &[1, 2]),
            ("none-over-it", &[2, 7]),
            ("no-resource", &[]),
        ] {
            let list: Vec<*const ProtocolObject<dyn MTLResource>> = (list.iter())
                .map(|&at| Retained::as_ptr(&resources[at].1))
                .collect();
            // SAFETY: private: a resource answers each, of so many resources, all alive, and a
            // BOOL.
            let (all, any): (bool, bool) = unsafe {
                (
                    msg_send![&**first, doesAliasAllResources: list.as_ptr(), count: list.len()],
                    msg_send![&**first, doesAliasAnyResources: list.as_ptr(), count: list.len()],
                )
            };
            facts = facts
                .truth(format!("{name}/all"), all)
                .truth(format!("{name}/any"), any);
        }

        descriptor.setType(MTLHeapType::Automatic);
        let automatic = heap(&descriptor)?;
        let from_it = || {
            some(
                automatic.newBufferWithLength_options(PIECE, options),
                "NewBufferInHeap",
            )
            .map(ProtocolObject::<dyn MTLResource>::from_retained)
        };
        let given_up: Resource = from_it()?;
        facts = facts.truth("given-up/aliasable-before", given_up.isAliasable());
        // SAFETY: no work reads or writes the buffer, which nothing was encoded with.
        unsafe { given_up.makeAliasable() };
        let in_its_place: Resource = from_it()?;
        facts = facts
            .truth("given-up/aliasable", given_up.isAliasable())
            .truth(
                "given-up/aliases-the-next",
                aliases(&given_up, &in_its_place),
            )
            .truth("given-up/and-back", aliases(&in_its_place, &given_up));

        let purged = self.shared(1 << 20)?;
        require_selector(&*purged, sel!(isPurgeable), "isPurgeable")?;
        // SAFETY: private: a resource answers it, of no argument and a BOOL.
        let purgeable = || -> bool { unsafe { msg_send![&*purged, isPurgeable] } };
        facts = facts.truth("purgeable/as-made", purgeable());
        for (name, state) in [
            ("volatile", MTLPurgeableState::Volatile),
            ("empty", MTLPurgeableState::Empty),
            ("taken-back", MTLPurgeableState::NonVolatile),
        ] {
            purged.setPurgeableState(state);
            facts = facts.truth(format!("purgeable/{name}"), purgeable());
        }
        Ok(facts)
    }

    /// One switch of [`Self::queue_switches`]: `set` to `to` on a queue between command buffers.
    /// Each buffer clears one target, fills one buffer, runs a kernel, copies the target and
    /// signals an event; `made` says when it was made and committed, against the switch.
    fn switched(
        &self,
        name: &str,
        mut facts: Facts,
        get: &dyn Fn(&ProtocolObject<dyn MTLCommandQueue>) -> bool,
        set: &dyn Fn(&ProtocolObject<dyn MTLCommandQueue>, bool),
        kernel: &ProtocolObject<dyn objc2_metal::MTLComputePipelineState>,
    ) -> Answer<Facts> {
        let queue = new_queue(&self.device)?;
        let target = self.target()?;
        let [filled, counted, copied] = [(); 3].map(|()| self.shared(LENGTH));
        let (filled, counted, copied) = (filled?, counted?, copied?);
        let event = some(self.device.newSharedEvent(), "NewSharedEvent")?;
        let encode = |command_buffer: &CommandBuffer, at: u8| -> Answer<()> {
            let bits = [at & 1, at >> 1 & 1, at >> 2 & 1];
            Self::cleared(command_buffer, &target, bits)?;
            Self::filled(command_buffer, &filled, 0x11 * at)?;
            let encoder = compute_encoder(command_buffer)?;
            encoder.setComputePipelineState(kernel);
            let size = |width| MTLSize {
                width,
                height: 1,
                depth: 1,
            };
            // SAFETY: the kernel writes a word a thread, from the word at the offset on.
            unsafe {
                encoder.setBuffer_offset_atIndex(Some(&counted), 0, 0);
                encoder.dispatchThreads_threadsPerThreadgroup(size(usize::from(at) + 1), size(1));
            }
            encoder.endEncoding();
            Self::copied(command_buffer, &target, &copied)?;
            command_buffer.encodeSignalEvent_value(event.as_ref(), u64::from(at));
            Ok(())
        };
        // The threads the last kernel ran, which counts from 0.
        let threads = || {
            let bytes = shared_bytes(&counted, LENGTH as u64);
            let words = bytes.as_chunks::<4>().0.iter();
            words
                .filter(|word| word.iter().any(|&byte| byte != 0))
                .count() as u64
        };
        let ran = |facts: Facts, when: &str, command_buffer: &CommandBuffer| {
            let status = super::api_probes::run(command_buffer);
            facts
                .value(format!("{name}/{when}/status"), status.value())
                .truth(
                    format!("{name}/{when}/no-error"),
                    command_buffer.error().is_none(),
                )
                .count(format!("{name}/{when}/filled"), word(&filled))
                .count(format!("{name}/{when}/counted"), threads())
                .count(format!("{name}/{when}/copied"), word(&copied))
                .count(format!("{name}/{when}/signalled"), event.signaledValue())
        };
        let as_made = get(&queue);
        let first = command_buffer_of(&queue)?;
        encode(&first, 1)?;
        facts = ran(
            facts.truth(format!("{name}/as-made"), as_made),
            "first",
            &first,
        );
        let before = command_buffer_of(&queue)?;
        encode(&before, 2)?;
        set(&queue, !as_made);
        facts = facts.truth(format!("{name}/switched"), get(&queue));
        facts = ran(facts, "made-before-the-switch", &before);
        let during = command_buffer_of(&queue)?;
        encode(&during, 4)?;
        facts = ran(facts, "switched", &during);
        let late = command_buffer_of(&queue)?;
        encode(&late, 5)?;
        set(&queue, as_made);
        facts = ran(facts, "committed-behind-the-switch-back", &late);
        let last = command_buffer_of(&queue)?;
        Self::copied(&last, &target, &copied)?;
        Ok(ran(facts, "last", &last))
    }

    /// [`crate::consumers_calls::ConsumersCall::QueueSwitches`].
    pub(super) fn queue_switches(&self) -> Answer<Facts> {
        type Queue = ProtocolObject<dyn MTLCommandQueue>;
        let queue = new_queue(&self.device)?;
        for (selector, name) in [
            (sel!(executionEnabled), "executionEnabled"),
            (sel!(setExecutionEnabled:), "setExecutionEnabled:"),
            (sel!(skipRender), "skipRender"),
            (sel!(setSkipRender:), "setSkipRender:"),
        ] {
            require_selector(&*queue, selector, name)?;
        }
        let library = made(self.compiled(REFUSABLE), "NewLibrary")?;
        let kernel = some(named(&library, "cc_plain"), "NewFunction")?;
        let kernel = made(
            self.device
                .newComputePipelineStateWithFunction_error(&kernel),
            "NewComputePipelineState",
        )?;
        // SAFETY: private: a queue answers each getter, of no argument and a BOOL, and each setter,
        // of a BOOL and nothing back.
        let facts = unsafe {
            self.switched(
                "execution",
                Facts::new(),
                &|queue: &Queue| msg_send![queue, executionEnabled],
                &|queue: &Queue, to: bool| msg_send![queue, setExecutionEnabled: to],
                &kernel,
            )?
        };
        unsafe {
            self.switched(
                "skip-render",
                facts,
                &|queue: &Queue| msg_send![queue, skipRender],
                &|queue: &Queue, to: bool| msg_send![queue, setSkipRender: to],
                &kernel,
            )
        }
    }

    /// [`crate::consumers_calls::ConsumersCall::HeldAndTimed`].
    pub(super) fn held_and_timed(&self) -> Answer<Facts> {
        const TIMEOUT: u32 = 1000;
        let queue = new_queue(&self.device)?;
        let (first, second) = (self.shared(LENGTH)?, self.shared(LENGTH)?);
        let (held, next) = (command_buffer_of(&queue)?, command_buffer_of(&queue)?);
        require_selector(&*held, sel!(commitAndHold), "commitAndHold")?;
        Self::filled(&held, &first, 0x44)?;
        Self::filled(&next, &second, 0x55)?;
        // SAFETY: private: the buffer answers it, of no argument and nothing back.
        let () = unsafe { msg_send![&*held, commitAndHold] };
        std::thread::sleep(std::time::Duration::from_millis(100));
        let waits = held.status() == MTLCommandBufferStatus::Committed;
        let mut facts = Facts::new()
            .truth("held/not-scheduled-before-the-next-commit", waits)
            .truth("held/nothing-written-yet", word(&first) == 0);
        let status = super::api_probes::run(&next);
        // The queue runs its buffers in order, so the held one is complete.
        facts = facts
            .value("held/next-status", status.value())
            .truth(
                "held/completed-with-the-next",
                held.status() == MTLCommandBufferStatus::Completed,
            )
            .count("held/filled", word(&first))
            .count("held/next-filled", word(&second));

        let shared = some(self.device.newSharedEvent(), "NewSharedEvent")?;
        let plain = some(self.device.newEvent(), "NewEvent")?;
        shared.setSignaledValue(5);
        let command_buffer = command_buffer_of(&queue)?;
        require_selector(
            &*command_buffer,
            sel!(encodeWaitForEvent:value:timeout:),
            "encodeWaitForEvent:value:timeout:",
        )?;
        // SAFETY: private: the buffer answers it, of an event, a value that is reached and a time in
        // milliseconds, and nothing back.
        let () = unsafe {
            msg_send![&*command_buffer, encodeWaitForEvent: &*shared, value: 5u64, timeout: TIMEOUT]
        };
        Self::filled(&command_buffer, &first, 0x66)?;
        command_buffer.encodeSignalEvent_value(&plain, 3);
        let status = super::api_probes::run(&command_buffer);
        facts = facts
            .value("timed/shared-event-status", status.value())
            .count("timed/shared-event-filled", word(&first));
        let command_buffer = command_buffer_of(&queue)?;
        // SAFETY: as above, of an event the buffer before signals.
        let () = unsafe {
            msg_send![&*command_buffer, encodeWaitForEvent: &*plain, value: 3u64, timeout: TIMEOUT]
        };
        Self::filled(&command_buffer, &first, 0x67)?;
        let status = super::api_probes::run(&command_buffer);
        facts = facts
            .value("timed/event-status", status.value())
            .count("timed/event-filled", word(&first));

        for (selector, name) in [
            (sel!(enableBarrier), "enableBarrier"),
            (sel!(setEnableBarrier:), "setEnableBarrier:"),
        ] {
            require_selector(&*plain, selector, name)?;
        }
        // SAFETY: private: the event answers the getter, of no argument and a BOOL, and the setter,
        // of a BOOL and nothing back.
        let (as_made, set) = unsafe {
            let as_made: bool = msg_send![&*plain, enableBarrier];
            let () = msg_send![&*plain, setEnableBarrier: false];
            let set: bool = msg_send![&*plain, enableBarrier];
            (as_made, set)
        };
        facts = facts
            .truth("barrier/as-made", as_made)
            .truth("barrier/switched-off", !set);
        self.events_by_port(facts, &queue)
    }

    /// A shared event reached by its port, and as an IOSurface's.
    fn events_by_port(
        &self,
        facts: Facts,
        queue: &ProtocolObject<dyn MTLCommandQueue>,
    ) -> Answer<Facts> {
        let device = &*self.device;
        let event = some(device.newSharedEvent(), "NewSharedEvent")?;
        require_selector(&*event, sel!(eventPort), "eventPort")?;
        require_selector(&*event, sel!(IOSurfaceSharedEvent), "IOSurfaceSharedEvent")?;
        require_selector(
            device,
            sel!(newSharedEventWithMachPort:),
            "newSharedEventWithMachPort:",
        )?;
        // SAFETY: private: the event answers it, of no argument and a port's name.
        let port = || -> u32 { unsafe { msg_send![&*event, eventPort] } };
        // SAFETY: private: the device answers it, of a port's name, and an event the caller owns or
        // nil.
        let of_port = |port: u32| -> Option<Shared> {
            unsafe { msg_send![device, newSharedEventWithMachPort: port] }
        };
        // SAFETY: private: the event answers it, of no argument and an object.
        let as_a_surface_s: Option<Retained<AnyObject>> =
            unsafe { msg_send![&*event, IOSurfaceSharedEvent] };
        event.setSignaledValue(4);
        let other = some(of_port(port()), "NewSharedEventWithMachPort")?;
        let mut facts = facts
            .truth("port/named", port() != 0)
            .truth("port/the-same-again", port() == port())
            .truth("port/of-no-port", of_port(0).is_none())
            .count("port/value", other.signaledValue())
            .truth(
                "surface-event/is-the-event",
                as_a_surface_s.is_some_and(|held| {
                    std::ptr::addr_eq(Retained::as_ptr(&held), Retained::as_ptr(&event))
                }),
            );
        other.setSignaledValue(6);
        facts = facts.count("port/set-through-the-other", event.signaledValue());
        let command_buffer = command_buffer_of(queue)?;
        command_buffer.encodeSignalEvent_value(other.as_ref(), 9);
        let status = super::api_probes::run(&command_buffer);
        let waited = event.waitUntilSignaledValue_timeoutMS(9, 2000);
        facts = facts
            .value("port/signal-status", status.value())
            .truth("port/signal-waited-for", waited)
            .count("port/signalled-through-the-other", event.signaledValue());
        let command_buffer = command_buffer_of(queue)?;
        let into = self.shared(LENGTH)?;
        command_buffer.encodeWaitForEvent_value(event.as_ref(), 9);
        Self::filled(&command_buffer, &into, 0x77)?;
        let status = super::api_probes::run(&command_buffer);
        Ok(facts
            .value("port/wait-status", status.value())
            .count("port/wait-filled", word(&into)))
    }

    /// [`crate::consumers_calls::ConsumersCall::ViewAtAnIndex`].
    pub(super) fn view_at_an_index(&self) -> Answer<Facts> {
        const SRGB: MTLPixelFormat = MTLPixelFormat::RGBA8Unorm_sRGB;
        let texture = self.target()?;
        for (selector, name) in [
            (
                sel!(newTextureViewWithPixelFormat:resourceIndex:),
                "newTextureViewWithPixelFormat:resourceIndex:",
            ),
            (
                sel!(newTextureViewWithPixelFormat:textureType:levels:slices:resourceIndex:),
                "newTextureViewWithPixelFormat:textureType:levels:slices:resourceIndex:",
            ),
            (
                sel!(newTextureViewWithPixelFormat:textureType:levels:slices:swizzle:resourceIndex:),
                "newTextureViewWithPixelFormat:textureType:levels:slices:swizzle:resourceIndex:",
            ),
        ] {
            require_selector(&*texture, selector, name)?;
        }
        let whole = NSRange::new(0, 1);
        let kind = MTLTextureType::Type2D;
        let swizzle = MTLTextureSwizzleChannels {
            red: MTLTextureSwizzle::Blue,
            green: MTLTextureSwizzle::Green,
            blue: MTLTextureSwizzle::Red,
            alpha: MTLTextureSwizzle::One,
        };
        // SAFETY: private: a texture answers each, of what its public form takes, the texture's one
        // level and slice, and an index of 0, which asks for none, and a view the caller owns or
        // nil.
        let views: [(&str, Option<Texture>); 3] = unsafe {
            [
                (
                    "format",
                    msg_send![&*texture, newTextureViewWithPixelFormat: SRGB, resourceIndex: 0usize],
                ),
                (
                    "range",
                    msg_send![
                        &*texture,
                        newTextureViewWithPixelFormat: SRGB,
                        textureType: kind,
                        levels: whole,
                        slices: whole,
                        resourceIndex: 0usize,
                    ],
                ),
                (
                    "swizzled",
                    msg_send![
                        &*texture,
                        newTextureViewWithPixelFormat: SRGB,
                        textureType: kind,
                        levels: whole,
                        slices: whole,
                        swizzle: swizzle,
                        resourceIndex: 0usize,
                    ],
                ),
            ]
        };
        let queue = new_queue(&self.device)?;
        let mut facts = Facts::new();
        for (name, view) in views {
            let view = some(view, "NewTextureViewAtAnIndex")?;
            let into = self.shared(LENGTH)?;
            let command_buffer = command_buffer_of(&queue)?;
            Self::cleared(&command_buffer, &texture, [1, 0, 1])?;
            if name != "swizzled" {
                Self::copied(&command_buffer, &view, &into)?;
            }
            let status = super::api_probes::run(&command_buffer);
            let channels = view.swizzle();
            let channels = [channels.red, channels.green, channels.blue, channels.alpha];
            facts = facts
                .count(format!("{name}/format"), view.pixelFormat().0 as u64)
                .count(format!("{name}/type"), view.textureType().0 as u64)
                .value(
                    format!("{name}/swizzle"),
                    Value::List(
                        (channels.iter())
                            .map(|channel| Value::Uint(u64::from(channel.0)))
                            .collect(),
                    ),
                )
                .truth(
                    format!("{name}/of-the-texture"),
                    view.parentTexture().is_some_and(|parent| {
                        std::ptr::addr_eq(Retained::as_ptr(&parent), Retained::as_ptr(&texture))
                    }),
                )
                .value(format!("{name}/status"), status.value())
                .count(format!("{name}/copied"), word(&into));
        }
        Ok(facts)
    }

    /// [`crate::consumers_calls::ConsumersCall::RateMapReset`].
    pub(super) fn rate_map_reset(&self) -> Answer<Facts> {
        // SAFETY: one layer, a count every device is asked of.
        let supported = unsafe { self.device.supportsRasterizationRateMapWithLayerCount(1) };
        let facts = Facts::new().truth("supported", supported);
        if !supported {
            return Ok(facts);
        }
        let size = |width, height| MTLSize {
            width,
            height,
            depth: 0,
        };
        let layer = |rates: [f32; 4]| -> Retained<MTLRasterizationRateLayerDescriptor> {
            // SAFETY: four samples a side, each of which the loop below sets.
            let layer = unsafe {
                MTLRasterizationRateLayerDescriptor::initWithSampleCount(
                    MTLRasterizationRateLayerDescriptor::alloc(),
                    size(4, 4),
                )
            };
            let (across, down) = (
                layer.horizontalSampleStorage(),
                layer.verticalSampleStorage(),
            );
            for (at, rate) in rates.into_iter().enumerate() {
                // SAFETY: each storage holds a float for each of the four samples.
                unsafe {
                    across.add(at).write(rate);
                    down.add(at).write(1.0);
                }
            }
            layer
        };
        let descriptor = MTLRasterizationRateMapDescriptor::new();
        // SAFETY: a screen every device takes, and layer 0 is one every map may have.
        unsafe {
            descriptor.setScreenSize(size(256, 256));
            descriptor.setLayer_atIndex(Some(&layer([1.0, 1.0, 0.5, 0.5])), 0);
        }
        descriptor.setLabel(Some(&NSString::from_str("cc.first")));
        for (selector, name) in [
            (sel!(minFactor), "minFactor"),
            (sel!(setMinFactor:), "setMinFactor:"),
        ] {
            require_selector(&*descriptor, selector, name)?;
        }
        // SAFETY: private: the descriptor and its map answer it, of no argument and a float; and
        // the descriptor the setter, of a float and nothing back.
        let least = |object: &AnyObject| -> f32 { unsafe { msg_send![object, minFactor] } };
        let set = |factor: f32| -> () { unsafe { msg_send![&*descriptor, setMinFactor: factor] } };
        let new_map = || {
            some(
                self.device
                    .newRasterizationRateMapWithDescriptor(&descriptor),
                "NewRasterizationRateMap",
            )
        };
        let float = |value: f32| Value::Float {
            bits: u64::from(value.to_bits()),
            width: FloatWidth::Single,
        };
        let plain = new_map()?;
        require_selector(&*plain, sel!(minFactor), "minFactor")?;
        require_selector(
            &*plain,
            sel!(resetUsingDescriptor:),
            "resetUsingDescriptor:",
        )?;
        let mut facts = facts
            .value("as-made/descriptor-least", float(least(&descriptor)))
            .value("as-made/least", float(least((*plain).as_ref())));
        set(0.25);
        let map = new_map()?;
        let told = |facts: Facts, name: &str| {
            let screen = map.screenSize();
            // SAFETY: the map has layer 0.
            let physical = unsafe { map.physicalSizeForLayer(0) };
            facts
                .value(format!("{name}/least"), float(least((*map).as_ref())))
                .value(
                    format!("{name}/screen"),
                    Value::List(vec![
                        Value::Uint(screen.width as u64),
                        Value::Uint(screen.height as u64),
                    ]),
                )
                .truth(
                    format!("{name}/narrower-than-the-screen"),
                    physical.width < screen.width,
                )
                .truth(
                    format!("{name}/as-tall-as-the-screen"),
                    physical.height == screen.height,
                )
                .count(format!("{name}/layers"), map.layerCount() as u64)
                .value(
                    format!("{name}/label"),
                    Value::Lines(map.label().iter().map(|label| label.to_string()).collect()),
                )
        };
        facts = told(facts, "set");
        set(0.5);
        descriptor.setLabel(Some(&NSString::from_str("cc.second")));
        // SAFETY: as above.
        unsafe {
            descriptor.setScreenSize(size(128, 64));
            descriptor.setLayer_atIndex(Some(&layer([1.0; 4])), 0);
        }
        // SAFETY: private: the map answers it, of a descriptor and nothing back; no work uses it.
        let () = unsafe { msg_send![&*map, resetUsingDescriptor: &*descriptor] };
        Ok(told(facts, "reset"))
    }

    /// [`crate::consumers_calls::ConsumersCall::FunctionAnswers`].
    pub(super) fn function_answers(&self) -> Answer<Facts> {
        let library = made(self.compiled(FUNCTION_KINDS), "NewLibrary")?;
        let mut facts = Facts::new();
        let mut hashes: Vec<[u8; 32]> = Vec::new();
        for name in [
            "ck_layer_word",
            "ck_layer_half_word",
            "ck_no_layer",
            "ck_color",
            "ck_kernel",
            "ck_visible",
            "ck_stitchable",
        ] {
            let function = some(named(&library, name), "NewFunction")?;
            for (selector, call) in [
                (
                    sel!(renderTargetArrayIndexType),
                    "renderTargetArrayIndexType",
                ),
                (sel!(returnType), "returnType"),
                (sel!(bitCodeHash), "bitCodeHash"),
                (sel!(reflectionWithOptions:), "reflectionWithOptions:"),
            ] {
                require_selector(&*function, selector, call)?;
            }
            // SAFETY: private: a function answers each, of no argument: a data type, an object of
            // a type or nil, and the address of 32 bytes that live as long as it does.
            let (index, returned): (usize, Option<Retained<AnyObject>>) = unsafe {
                (
                    msg_send![&*function, renderTargetArrayIndexType],
                    msg_send![&*function, returnType],
                )
            };
            let hash = |function: &ProtocolObject<dyn objc2_metal::MTLFunction>| -> [u8; 32] {
                // SAFETY: as above.
                unsafe {
                    let hash: *const Hash = msg_send![function, bitCodeHash];
                    (*hash).0
                }
            };
            let first = hash(&function);
            let again = some(named(&library, name), "NewFunction")?;
            let returned = match &returned {
                Some(kind) => {
                    // SAFETY: a type answers it, of no argument and a data type.
                    let kind: usize = unsafe { msg_send![&**kind, dataType] };
                    Value::Uint(kind as u64)
                }
                None => Value::Absent,
            };
            facts = facts
                .count(format!("{name}/array-index-type"), index as u64)
                .value(format!("{name}/returns"), returned)
                .truth(format!("{name}/one-hash-a-function"), first == hash(&again))
                .truth(
                    format!("{name}/a-hash-of-its-own"),
                    !hashes.contains(&first),
                );
            hashes.push(first);
            for options in [0usize, 1, 3] {
                // SAFETY: private: a function answers it, of options, and an object of its bindings.
                let reflection: Option<Retained<AnyObject>> =
                    unsafe { msg_send![&*function, reflectionWithOptions: options] };
                let reflection = some(reflection, "ReflectionWithOptions")?;
                // SAFETY: the reflection answers it, of no argument and an array of bindings, or
                // nil.
                let bindings: Option<Retained<NSArray<ProtocolObject<dyn MTLBinding>>>> =
                    unsafe { msg_send![&*reflection, bindings] };
                let told = |binding: Retained<ProtocolObject<dyn MTLBinding>>| {
                    let kind = binding.r#type().0;
                    format!("{} at {}, of type {kind}", binding.name(), binding.index())
                };
                facts = facts.value(
                    format!("{name}/bindings-of-options-{options}"),
                    bindings.map_or(Value::Absent, |bindings| {
                        Value::Lines(bindings.iter().map(told).collect())
                    }),
                );
            }
        }
        Ok(facts)
    }

    /// A pipeline of [`PLACED`]'s functions, into four samples.
    fn placed_pipeline(&self) -> Answer<Retained<ProtocolObject<dyn MTLRenderPipelineState>>> {
        let library = made(self.compiled(PLACED), "NewLibrary")?;
        let descriptor = MTLRenderPipelineDescriptor::new();
        descriptor.setVertexFunction(Some(&*some(named(&library, "ck_placed"), "NewFunction")?));
        descriptor.setFragmentFunction(Some(&*some(named(&library, "ck_white"), "NewFunction")?));
        descriptor.setRasterSampleCount(4);
        // SAFETY: attachment 0 is inside the fixed-size array every descriptor holds.
        let attachment = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) };
        attachment.setPixelFormat(MTLPixelFormat::RGBA8Unorm);
        made(
            self.device
                .newRenderPipelineStateWithDescriptor_error(&descriptor),
            "NewRenderPipelineState",
        )
    }

    /// Three positions of a triangle, as [`PLACED`]'s vertex function reads them.
    fn corners(&self, places: [[f32; 2]; 3]) -> Answer<Buffer> {
        let words: Vec<u32> = (places.into_iter())
            .flat_map(|[x, y]| [x, y, 0.5, 1.0].map(f32::to_bits))
            .collect();
        let buffer = self.shared(4 * words.len())?;
        super::api_probes::write_words(&buffer, 0, &words);
        Ok(buffer)
    }

    /// [`crate::consumers_calls::ConsumersCall::StoredPositions`].
    pub(super) fn stored_positions(&self) -> Answer<Facts> {
        let supported = self.device.areProgrammableSamplePositionsSupported();
        let mut facts = Facts::new().truth("supported", supported);
        if !supported {
            return Ok(facts);
        }
        let state = self.placed_pipeline()?;
        let descriptor = flat(MTLPixelFormat::RGBA8Unorm, [SIDE; 2]);
        descriptor.setTextureType(MTLTextureType::Type2DMultisample);
        // SAFETY: four samples, which every device renders.
        unsafe { descriptor.setSampleCount(4) };
        descriptor.setUsage(MTLTextureUsage::RenderTarget);
        descriptor.setStorageMode(MTLStorageMode::Private);
        // One sample left of a pixel's middle, and three right of it.
        let positions = [[0.25, 0.25], [0.625, 0.5], [0.75, 0.25], [0.875, 0.75]]
            .map(|[x, y]| MTLSamplePosition { x, y });
        // The left half of the second column's pixels is covered, and all of the first's.
        let edge = 2.0 * 1.5 / SIDE as f32 - 1.0;
        let corners = self.corners([[edge, 9.0], [edge, -9.0], [-19.0, 0.0]])?;
        let queue = new_queue(&self.device)?;
        for (name, option) in [("plain", 0usize), ("positions-kept", 1)] {
            let samples = some(
                self.device.newTextureWithDescriptor(&descriptor),
                "NewTexture",
            )?;
            let target = self.target()?;
            let command_buffer = command_buffer_of(&queue)?;
            for stores in [true, false] {
                let pass = MTLRenderPassDescriptor::renderPassDescriptor();
                // SAFETY: index 0 is an attachment every pass has, and the positions are four.
                let attachment = unsafe {
                    pass.setSamplePositions_count(positions.as_ptr(), positions.len());
                    pass.colorAttachments().objectAtIndexedSubscript(0)
                };
                attachment.setTexture(Some(&samples));
                attachment.setClearColor(color([0, 0, 0]));
                if stores {
                    attachment.setLoadAction(MTLLoadAction::Clear);
                    attachment.setStoreAction(MTLStoreAction::Unknown);
                } else {
                    attachment.setLoadAction(MTLLoadAction::Load);
                    attachment.setResolveTexture(Some(&target));
                    attachment.setStoreAction(MTLStoreAction::MultisampleResolve);
                }
                let encoder = some(
                    command_buffer.renderCommandEncoderWithDescriptor(&pass),
                    "RenderCommandEncoder",
                )?;
                if stores {
                    encoder.setRenderPipelineState(&state);
                    // SAFETY: the vertex function reads three corners; attachment 0's store action
                    // is unknown, and is named here, with its options, which are deprecated and so
                    // sent by name, before the pass ends.
                    unsafe {
                        encoder.setVertexBuffer_offset_atIndex(Some(&corners), 0, 0);
                        encoder.drawPrimitives_vertexStart_vertexCount(
                            MTLPrimitiveType::Triangle,
                            0,
                            3,
                        );
                        encoder.setColorStoreAction_atIndex(MTLStoreAction::Store, 0);
                        let () = msg_send![
                            &*encoder,
                            setColorStoreActionOptions: option,
                            atIndex: 0usize,
                        ];
                    }
                }
                encoder.endEncoding();
            }
            let into = self.shared(LENGTH)?;
            Self::copied(&command_buffer, &target, &into)?;
            let status = super::api_probes::run(&command_buffer);
            let rows = shared_bytes(&into, LENGTH as u64);
            facts = facts
                .value(format!("{name}/status"), status.value())
                .bytes(format!("{name}/first-row"), rows[..4 * SIDE].to_vec())
                .truth(
                    format!("{name}/every-row-alike"),
                    (rows.as_chunks::<ROW>().0.iter())
                        .all(|row| row[..4 * SIDE] == rows[..4 * SIDE]),
                );
        }
        Ok(facts)
    }
}
