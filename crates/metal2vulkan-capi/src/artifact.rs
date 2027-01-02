//! Bytes the library makes, and a pipeline's stored form.

use std::ffi::c_void;

use translator::cache::{PipelineArtifact, PipelineKey};
use translator::pipeline::{ComputePipeline, RenderPipeline};

use crate::border::{answer, changed, create, destroy, read, seen, slice};
use crate::device::M2VDevice;
use crate::error::{Fault, M2VError};
use crate::numbers::{
    M2VPipelineKind, M2VStatus, M2V_PIPELINE_KIND_COMPUTE, M2V_PIPELINE_KIND_RENDER,
};
use crate::pipeline::{M2VPipeline, Made};

/// Bytes the library made, a multiple of 4 at an address that is one. Immutable: any thread may read
/// them.
pub struct M2VBlob {
    /// The bytes in words, so that they are aligned as SPIR-V is.
    words: Vec<u32>,
    /// The bytes of them that count.
    size: usize,
}

impl M2VBlob {
    pub(crate) fn of_words(words: Vec<u32>) -> M2VBlob {
        M2VBlob {
            size: 4 * words.len(),
            words,
        }
    }

    fn of_bytes(bytes: &[u8]) -> M2VBlob {
        let word = |four: &[u8]| {
            let mut word = [0; 4];
            for (to, from) in word.iter_mut().zip(four) {
                *to = *from;
            }
            u32::from_ne_bytes(word)
        };
        M2VBlob {
            words: bytes.chunks(4).map(word).collect(),
            size: bytes.len(),
        }
    }
}

/// The blob's bytes, which last as long as it; `NULL` of `NULL`.
#[no_mangle]
pub unsafe extern "C" fn m2v_blob_data(blob: *const M2VBlob) -> *const c_void {
    // SAFETY: a blob, by the header.
    unsafe { read(blob, std::ptr::null(), |blob| blob.words.as_ptr().cast()) }
}

/// How many bytes they are.
#[no_mangle]
pub unsafe extern "C" fn m2v_blob_size(blob: *const M2VBlob) -> usize {
    // SAFETY: a blob, by the header.
    unsafe { read(blob, 0, |blob| blob.size) }
}

/// Destroys the blob. `NULL` is nothing.
#[no_mangle]
pub unsafe extern "C" fn m2v_blob_destroy(blob: *mut M2VBlob) {
    // SAFETY: a blob not destroyed yet, by the header.
    unsafe { destroy(blob) }
}

/// Writes the 32 bytes of the pipeline's key at `key`, its artifact's name: what translated it, for
/// which device, by which version.
///
/// Rust: `pipeline::ComputePipeline.key`, `cache::PipelineArtifact::key`, `cache::PipelineKey::digest`
#[no_mangle]
pub unsafe extern "C" fn m2v_pipeline_get_key(
    pipeline: *const M2VPipeline,
    key: *mut u8,
) -> M2VStatus {
    let run = || {
        // SAFETY: a pipeline and 32 bytes, by the header.
        let (pipeline, key) = unsafe {
            (
                seen(pipeline, "pipeline")?,
                changed(key.cast::<[u8; 32]>(), "key")?,
            )
        };
        *key = *pipeline.key();
        Ok(())
    };
    // SAFETY: no error object is asked for.
    unsafe { answer(std::ptr::null_mut(), run) }
}

/// Creates the pipeline's artifact: its bytes to store, which
/// [`m2v_device_create_pipeline_from_artifact`] reads back without translating.
///
/// Rust: `cache::PipelineArtifact::to_bytes`
#[no_mangle]
pub unsafe extern "C" fn m2v_pipeline_create_artifact(
    pipeline: *const M2VPipeline,
    out: *mut *mut M2VBlob,
) -> M2VStatus {
    let make = || {
        // SAFETY: a pipeline, by the header.
        let pipeline = unsafe { seen(pipeline, "pipeline") }?;
        let bytes = match &pipeline.made {
            Made::Compute(made) => made.to_bytes(),
            Made::Render(made) => made.to_bytes(),
        };
        Ok(M2VBlob::of_bytes(&bytes))
    };
    // SAFETY: the caller's pointer, by the header; no error object is asked for.
    unsafe { create(out, std::ptr::null_mut(), make) }
}

/// Creates a pipeline of `kind` of the `size` bytes of an artifact. `key` names the 32 bytes of the key
/// it must have, or is `NULL` for any. Bytes that are damaged, of another version, for another device
/// or of another key are `M2VStatusInvalidArtifact`: translate again.
///
/// The bytes carry a checksum against damage, not against a forger: read only what the program
/// wrote itself.
///
/// Rust: `cache::PipelineArtifact::from_bytes`, `cache::PipelineArtifact::from_bytes_for_key`
#[no_mangle]
pub unsafe extern "C" fn m2v_device_create_pipeline_from_artifact(
    device: *const M2VDevice,
    kind: M2VPipelineKind,
    bytes: *const c_void,
    size: usize,
    key: *const u8,
    out: *mut *mut M2VPipeline,
    error: *mut *mut M2VError,
) -> M2VStatus {
    let make = || {
        // SAFETY: a device, `size` bytes, and null or 32 more, by the header.
        let (device, bytes, key) = unsafe {
            (
                &seen(device, "device")?.device,
                slice(bytes.cast::<u8>(), size, "bytes")?,
                key.cast::<[u8; 32]>().as_ref(),
            )
        };
        let key = key.map(|key| PipelineKey::new(*key));
        match kind {
            M2V_PIPELINE_KIND_COMPUTE => Ok(M2VPipeline::compute(match &key {
                Some(key) => ComputePipeline::from_bytes_for_key(bytes, key, device)?,
                None => ComputePipeline::from_bytes(bytes, device)?,
            })),
            M2V_PIPELINE_KIND_RENDER => Ok(M2VPipeline::render(match &key {
                Some(key) => RenderPipeline::from_bytes_for_key(bytes, key, device)?,
                None => RenderPipeline::from_bytes(bytes, device)?,
            })),
            _ => Err(Fault::argument(format!("no pipeline kind is {kind}"))),
        }
    };
    // SAFETY: the caller's pointers, by the header.
    unsafe { create(out, error, make) }
}
