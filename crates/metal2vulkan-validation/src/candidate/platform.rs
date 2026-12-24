use ash::vk;

mod acceptance;
mod device;
mod enables;
mod graphics_pipeline;
mod ignored_drivers;
mod loader_word;
mod profiles;
mod runtime;
mod runtime_acceptance;
mod runtime_bounds;
mod runtime_depth;
mod runtime_mesh;
mod runtime_multisample;
mod runtime_render;
mod runtime_restriction;
mod runtime_textures;
pub use acceptance::create_acceptance_pipeline;
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
pub use acceptance::opened_worker_device;
pub use device::{capture_formats, echo_validation_messages};
pub(crate) use loader_word::LoaderWord;
pub use profiles::{requested_restriction, restrict_devices_to};
pub use runtime::execute_runtime;
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd), target_os = "linux"))]
pub(crate) use runtime::on_runtime_device;
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
pub(crate) use runtime::LayerOn;
pub use runtime_acceptance::RuntimeKernels;
pub use runtime_mesh::execute_runtime_mesh;
pub use runtime_render::execute_runtime_render;
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd), target_os = "linux"))]
pub(crate) use runtime_render::execute_runtime_render_logged;

/// Whether `stem` is a committed profile ([`profiles::ProfileRestriction::committed`]).
pub fn check_committed(stem: &str) -> Result<(), String> {
    profiles::ProfileRestriction::committed(stem).map(drop)
}

// Metal render encoders define clockwise primitives as front-facing unless the application
// overrides the dynamic winding state. Authored graphics cases exercise that default contract.
pub(super) const METAL_DEFAULT_FRONT_FACE: vk::FrontFace = vk::FrontFace::CLOCKWISE;
