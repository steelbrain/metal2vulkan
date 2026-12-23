//! The buffer slots' accesses a compute pipeline state answers, under a device cfg on every device
//! of the cfg's kind. The harness's `scale_offset` reads slot 0 (`device const float4 *`), writes
//! slot 1 (`device float4 *`, which Metal's reflection answers `ReadWrite`) and reads slot 2
//! (`constant float2 &`): `ReadOnly`, `WriteOnly` and `ReadOnly`. `lcg_step` reads and writes
//! slot 0 and reads slot 1: `ReadWrite` and `ReadOnly`. Each is the slot list a dispatch of the
//! state marks in its hazards.
//!
//! The states' bitmasks of buffer slots are the same facts, a bit a slot: a compute state's
//! `(used, writable)`, and a render state's `(vertex, fragment)`, used and writable, whose
//! `colored_vertex` reads slots 0 and 1 beside a fragment function of no buffer.
//!
//! `llvm-as` assembles the functions; without it the test skips visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::each_device;
    use crate::tests::draw::on_device::{descriptor, examples, library, state};
    use crate::tests::labels::Label;
    use crate::tests::no_constexpr_samplers;
    use crate::{
        BindingAccess, ComputePipelineDescriptor, FunctionDescriptor, PixelFormat, StageSource,
    };
    use metal2vulkan_devtools::fixtures_dir;

    #[test]
    fn every_device_answers_a_state_s_buffer_accesses() {
        let Some(workloads) = library(&fixtures_dir().join("harness/workloads.ll")) else {
            return;
        };
        let cases = [
            (
                "scale_offset",
                vec![
                    (0, BindingAccess::ReadOnly),
                    (1, BindingAccess::WriteOnly),
                    (2, BindingAccess::ReadOnly),
                ],
                (0b111, 0b010),
            ),
            (
                "lcg_step",
                vec![(0, BindingAccess::ReadWrite), (1, BindingAccess::ReadOnly)],
                (0b11, 0b01),
            ),
        ];
        each_device(Label::BufferAccesses, |name, _, device| {
            for (kernel, want, masks) in &cases {
                let function = workloads.function(kernel).expect("the kernel");
                let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                    FunctionDescriptor::new(function),
                ));
                let state = (device.new_compute_pipeline_state(&descriptor, no_constexpr_samplers))
                    .unwrap_or_else(|error| panic!("{name}: {kernel}: {error}"));
                assert_eq!(&state.buffer_accesses(), want, "{name}: {kernel}");
                assert_eq!(state.buffer_masks(), *masks, "{name}: {kernel}: masks");
            }
            println!("{name}: two kernels' buffer accesses answered");
        });
    }

    #[test]
    fn every_device_answers_a_render_state_s_buffer_masks() {
        let Some(library) = examples() else {
            return;
        };
        each_device(Label::RenderBufferMasks, |name, _, device| {
            let descriptor = descriptor(&library, "colored_fragment", PixelFormat::RGBA8Unorm);
            let state = state(name, &device, &descriptor);
            assert_eq!(state.used_buffer_masks(), (0b11, 0), "{name}: used");
            assert_eq!(state.writable_buffer_masks(), (0, 0), "{name}: writable");
            println!("{name}: a render state's buffer masks answered");
        });
    }
}
