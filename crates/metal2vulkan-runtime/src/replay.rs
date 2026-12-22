//! What a block's capture is checked against before it is taken again
//! ([`Device::take_block_replayed`](crate::Device::take_block_replayed)): the identity of the build,
//! the physical device and the driver that made it, as opaque bytes the consumer keeps beside its
//! captures ([`Device::replay_identity`](crate::Device::replay_identity)). A capture's opaque
//! addresses mean something to the same Vulkan implementation alone. The identity is compared,
//! whole part by whole part, and nothing else is decided by it.

use ash::vk;
use metal2vulkan::cache::{ARTIFACT_FORMAT_VERSION, RUNTIME_VERSION, SEMANTICS_VERSION};

use crate::device::Core;
use crate::error::{Error, Limit, Refusal, ReplayDiffers, Unreplayable};
use crate::memory::BlockCaptureInfo;

/// The lengths of an identity's parts, in their order: the build's three versions, the device's
/// `deviceUUID` with its two IDs, and the driver's `driverUUID` with its version.
const PARTS: [(ReplayDiffers, usize); 3] = [
    (ReplayDiffers::Build, 12),
    (ReplayDiffers::Device, 24),
    (ReplayDiffers::Driver, 20),
];

/// The identity of `core`'s build, physical device and driver ([`PARTS`]).
pub(crate) fn identity(core: &Core) -> Vec<u8> {
    let instance = core.instance.raw().1;
    let [device, driver] = crate::stage::uuids(instance, core.physical);
    // SAFETY: the instance listed the device.
    let of = unsafe { instance.get_physical_device_properties(core.physical) };
    of_parts(device, driver, &of)
}

/// The identity of this build, of the device and the driver of the UUIDs `device` and `driver` and
/// the properties `of`. A driver may name a device by its place on the bus alone in its
/// `deviceUUID`, and itself by a constant in its `driverUUID`, so the device's IDs and the driver's
/// version stand beside them.
pub(crate) fn of_parts(
    device: [u8; 16],
    driver: [u8; 16],
    of: &vk::PhysicalDeviceProperties,
) -> Vec<u8> {
    let mut bytes = Vec::new();
    for version in [RUNTIME_VERSION, SEMANTICS_VERSION, ARTIFACT_FORMAT_VERSION] {
        bytes.extend(version.to_le_bytes());
    }
    bytes.extend(device);
    bytes.extend([of.vendor_id, of.device_id].map(u32::to_le_bytes).concat());
    bytes.extend(driver);
    bytes.extend(of.driver_version.to_le_bytes());
    bytes
}

/// The first part of `identity` that is not `own`'s, `None` where every one is. Bytes of another
/// length are another build's.
pub(crate) fn differs(own: &[u8], identity: &[u8]) -> Option<ReplayDiffers> {
    if own.len() != identity.len() {
        return Some(ReplayDiffers::Build);
    }
    let mut at = 0;
    PARTS.into_iter().find_map(|(part, len)| {
        let bytes = at..at + len;
        at = bytes.end;
        (own[bytes.clone()] != identity[bytes]).then_some(part)
    })
}

/// Err: [`Limit::NoCaptureReplay`] on a device without capture and replay.
pub(crate) fn enabled(core: &Core) -> Result<(), Error> {
    (core.capture_replay).map_err(|gap| Error::Limit(Limit::NoCaptureReplay { gap }))
}

/// Whether `core` takes `capture`, one of `identity`, by the call for imports (`imports`) or by the
/// one for blocks of the pool.
///
/// Err: [`Limit::NoCaptureReplay`] on a device without capture and replay;
/// [`Refusal::ReplayIdentity`] where the identity is another's; [`Refusal::ReplayKind`] where the
/// capture is the other call's; [`Refusal::Unreplayable`] where the capture holds no opaque address
/// of its buffer, or, for a block of the pool, of its memory.
pub(crate) fn check(
    core: &Core,
    capture: &BlockCaptureInfo,
    imports: bool,
    identity: &[u8],
) -> Result<(), Error> {
    enabled(core)?;
    if let Some(differs) = differs(&self::identity(core), identity) {
        return Err(Error::Refused(Refusal::ReplayIdentity { differs }));
    }
    if capture.imported != imports {
        let imported = capture.imported;
        return Err(Error::Refused(Refusal::ReplayKind { imported }));
    }
    let opaque = match imports {
        true => capture.opaque_buffer_address,
        false => capture.opaque_memory_address,
    };
    if opaque == 0 {
        let cause = Unreplayable::NoAddress;
        return Err(Error::Refused(Refusal::Unreplayable { cause }));
    }
    Ok(())
}
