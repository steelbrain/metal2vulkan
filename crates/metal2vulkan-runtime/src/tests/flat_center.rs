//! A fragment input stating `air.center` and `air.flat`, in either order, under a device cfg on
//! every device of the cfg's kind.
//!
//! A vertex function draws one triangle covering the target and writes `user(locn0)`, a `float`
//! of 10, 20 and 30 for its vertices 0, 1 and 2, and `user(locn1)`, a `uint` of 11, 22 and 33. A
//! fragment function reads the `float` under `air.center`, `air.flat` and the `uint` under
//! `air.flat`, `air.center` (and the other way round in a second function), and writes both to
//! colour 0 of an `RGBA32Uint` target. On every device each texel holds the first vertex's values,
//! 10.0 as its bits and 11: the triangle's provoking vertex, where a smooth `float` would hold
//! values between 10 and 30 across the target. `llvm-as` assembles the functions; without it the
//! test skips visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::each_device;
    use crate::tests::draw::on_device::{pass, read, run, state, target, SIDE};
    use crate::tests::labels::Label;
    use crate::{
        ColorAttachmentDescriptor, Error, FunctionDescriptor, Library, PixelFormat, PrimitiveType,
        RenderPipelineDescriptor, StageSource, TextureUsage,
    };
    use metal2vulkan_devtools::{llvm_assemble_text, AssembleError};

    /// The vertex function `vs`: vertex `i` at `(4 (i & 1) - 1, 4 (i >> 1) - 1)`, writing
    /// `user(locn0)` as `10 (i + 1)` and `user(locn1)` as `11 (i + 1)`.
    const VERTEX: &str = r#"target triple = "air64-apple-macosx14.0.0"
define <{ <4 x float>, float, i32 }> @vs(i32 %id) {
  %b = and i32 %id, 1
  %bf = uitofp i32 %b to float
  %h = lshr i32 %id, 1
  %hf = uitofp i32 %h to float
  %x4 = fmul float %bf, 4.0
  %x = fadd float %x4, -1.0
  %y4 = fmul float %hf, 4.0
  %y = fadd float %y4, -1.0
  %px = insertelement <4 x float> <float 0.0, float 0.0, float 0.0, float 1.0>, float %x, i32 0
  %p = insertelement <4 x float> %px, float %y, i32 1
  %n = add i32 %id, 1
  %nf = uitofp i32 %n to float
  %f = fmul float %nf, 10.0
  %u = mul i32 %n, 11
  %o0 = insertvalue <{ <4 x float>, float, i32 }> undef, <4 x float> %p, 0
  %o1 = insertvalue <{ <4 x float>, float, i32 }> %o0, float %f, 1
  %o = insertvalue <{ <4 x float>, float, i32 }> %o1, i32 %u, 2
  ret <{ <4 x float>, float, i32 }> %o
}
!air.vertex = !{!0}
!0 = !{ptr @vs, !1, !6}
!1 = !{!2, !3, !4}
!2 = !{!"air.position", !"air.arg_type_name", !"float4", !"air.arg_name", !"position"}
!3 = !{!"air.vertex_output", !"user(locn0)", !"air.arg_type_name", !"float", !"air.arg_name", !"f"}
!4 = !{!"air.vertex_output", !"user(locn1)", !"air.arg_type_name", !"uint", !"air.arg_name", !"u"}
!6 = !{!5}
!5 = !{i32 0, !"air.vertex_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"id"}
"#;

    /// The fragment function `name` reading `user(locn0)` under `float_keys` and `user(locn1)`
    /// under `uint_keys`, writing both as words to colour 0's first lanes.
    fn fragment(name: &str, float_keys: &str, uint_keys: &str) -> String {
        format!(
            r#"target triple = "air64-apple-macosx14.0.0"
define <4 x i32> @{name}(float %f, i32 %u) {{
  %fb = bitcast float %f to i32
  %c0 = insertelement <4 x i32> zeroinitializer, i32 %fb, i32 0
  %c1 = insertelement <4 x i32> %c0, i32 %u, i32 1
  ret <4 x i32> %c1
}}
!air.fragment = !{{!0}}
!0 = !{{ptr @{name}, !1, !3}}
!1 = !{{!2}}
!2 = !{{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"uint4", !"air.arg_name", !"color"}}
!3 = !{{!4, !5}}
!4 = !{{i32 0, !"air.fragment_input", !"user(locn0)", {float_keys}, !"air.arg_type_name", !"float", !"air.arg_name", !"f"}}
!5 = !{{i32 1, !"air.fragment_input", !"user(locn1)", {uint_keys}, !"air.arg_type_name", !"uint", !"air.arg_name", !"u"}}
"#
        )
    }

    /// The stage `name` of the module `text` assembles to, or None where `llvm-as` is missing.
    fn function(text: &str, name: &str) -> Option<StageSource> {
        let bitcode = match llvm_assemble_text(text) {
            Ok(bitcode) => bitcode,
            Err(AssembleError::Missing(why)) => {
                eprintln!("SKIPPED: {why}");
                return None;
            }
            Err(error) => panic!("{error:?}\n{text}"),
        };
        let library = Library::from_air(&bitcode).expect("the library");
        let function = library.function(name).expect("the function");
        Some(StageSource::Function(FunctionDescriptor::new(function)))
    }

    #[test]
    fn every_device_reads_a_centre_and_flat_input_as_the_provoking_vertex() {
        const CENTER_FLAT: &str = "!\"air.center\", !\"air.flat\"";
        const FLAT_CENTER: &str = "!\"air.flat\", !\"air.center\"";
        let cases = [
            ("centre_first", CENTER_FLAT, FLAT_CENTER),
            ("flat_first", FLAT_CENTER, CENTER_FLAT),
        ];
        let Some(vs) = function(VERTEX, "vs") else {
            return;
        };
        let mut pipelines = Vec::new();
        for (name, float_keys, uint_keys) in cases {
            let Some(fs) = function(&fragment(name, float_keys, uint_keys), name) else {
                return;
            };
            let mut d = RenderPipelineDescriptor::new(vs.clone());
            d.fragment = Some(fs);
            d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
            pipelines.push((name, d));
        }
        let want = [10.0f32.to_bits(), 11, 0, 0];
        each_device(Label::FlatCenter, |name, _, device| {
            let queue = device.new_command_queue(4).expect("a queue");
            let mut misses = Vec::new();
            for (case, d) in &pipelines {
                let state = state(&format!("{name}: {case}"), &device, d);
                let color = target(
                    &device,
                    PixelFormat::RGBA32Uint,
                    TextureUsage::RENDER_TARGET,
                );
                let command_buffer = queue.command_buffer().expect("a command buffer");
                let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
                    .unwrap_or_else(|error| panic!("{name}: {case}: {error}"));
                let draw = |result: Result<(), Error>| {
                    result.unwrap_or_else(|e| panic!("{name}: {case}: {e}"))
                };
                draw(encoder.set_render_pipeline_state(&state));
                draw(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
                encoder.end_encoding();
                run(name, &command_buffer);
                let bytes = read(&color, 16);
                let words: Vec<u32> = (bytes.as_chunks::<4>().0.iter())
                    .map(|w| u32::from_le_bytes(*w))
                    .collect();
                let texels = words.as_chunks::<4>().0;
                let wrong = texels.iter().filter(|t| **t != want).count();
                println!("{name}: {case}: {wrong} wrong texels of {}", SIDE * SIDE);
                if wrong > 0 {
                    let first = texels.iter().find(|t| **t != want).expect("a wrong texel");
                    misses.push(format!(
                        "{case}: {wrong} texels, first {first:x?}, want {want:x?}"
                    ));
                }
            }
            assert!(misses.is_empty(), "{name}: {misses:#?}");
        });
    }
}
