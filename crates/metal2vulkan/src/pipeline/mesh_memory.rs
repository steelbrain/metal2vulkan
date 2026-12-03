//! Object-stage dynamic memory checked against its queried native limits.
use crate::{device::DeviceProfile, error::Error, pipeline::Stage};

/// Check an object's threadgroup arena with the lengths its render encoder sets.
/// `static_bytes` and `payload` are its [`super::RuntimeFact::ObjectThreadgroupArena`].
/// `lengths` contains only the arguments the object function uses, each once;
/// each is rounded up to 16 bytes, as Metal sizes those arguments. Payload arena
/// alignment and the wrapper's words are included in the native memory limits.
///
/// Returns the translator's typed threadgroup-memory limit error on overflow or
/// when the function, dynamic arguments and payload exceed a queried limit.
pub fn check_object_threadgroup_memory(
    profile: &DeviceProfile,
    static_bytes: u32,
    payload: Option<u32>,
    lengths: &[u32],
) -> Result<(), Error> {
    let bytes = lengths.iter().fold(u64::from(static_bytes), |n, &length| {
        n.saturating_add(u64::from(length).next_multiple_of(16))
    });
    crate::lower::mesh::stage_workgroup_limit(Stage::Object, profile, payload.map(u64::from))
        .check(bytes)
}
