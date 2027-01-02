//! Metal's pull-model interpolation where some of the quad's invocations have left or never read:
//! under a device cfg, on every device of the cfg's kind, `colored_vertex` (the owned fixture
//! `examples/runtime_examples.ll`) draws a full-screen triangle whose three vertices have three
//! different colours, so the colour varies from pixel to pixel, and fragment functions written
//! here read it as an `interpolant`:
//! - at an offset and at sample 0, one sample a pixel, and at the four sample indices, four
//!   samples a pixel (resolved, the function writing every sample the mean of its reads);
//! - in uniform flow (the reference), in a branch taken by the odd columns, in a loop whose trip
//!   count differs from column to column, and after a `discard_fragment` taken by the odd
//!   columns, so that in every quad of the draw some lanes have left or never read.
//!
//! The reference's texels are the values the draw's geometry gives (to a tolerance of the device's
//! interpolation). Every divergent function draws the reference's value wherever it reads and what
//! it leaves elsewhere, to the same tolerance: on the Radeon RX 7900 XTX (RADV NAVI31, Mesa
//! 26.2.6) the driver's own reads there are not the input's, so the entry makes them.
//!
//! At an offset each column computes, the same flows read the same triangle, and one whose three
//! vertices have three different `w`: the value is the geometry's with perspective.
//!
//! The same triangle over a target of one pixel, whose quad holds the covered invocation and three
//! helpers, reads at each sample index of four and at the offset, one sample a pixel and four, in
//! flow the whole quad runs and in control flow the helpers do not run: a loop over
//! `[[sample_mask]]` (a helper's is empty) by its computed sample index, a branch on
//! `simd_is_helper_thread()`, and after a `discard_fragment` that the helpers take. The whole
//! quad's read is the geometry's value at its position, and so are the others.
//!
//! A function that reads `[[sample_mask]]` and `[[sample_id]]` loops over its covered samples, and
//! the three helpers of that pixel leave the loop at once. Over the same one pixel, four samples, it
//! reads at a constant sample index and at one the invocation computes, in its first block: the
//! geometry's value at the sample's position, on every device.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::each_device;
    use crate::tests::command::on_device::ran;
    use crate::tests::draw::on_device::{
        descriptor, examples, floats, pass, texels_of, Buffers, SIDE,
    };
    use crate::tests::interpolation::on_device::made;
    use crate::{
        CullMode, Device, Error, Library, PixelFormat, PrecisionNote, PrimitiveType, StageSource,
        StorageMode, StoreAction, Texture, TextureDescriptor, TextureType, TextureUsage,
    };
    use metal2vulkan_devtools::llvm_assemble_text;

    const HEADER: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

declare void @air.discard_fragment() local_unnamed_addr #1
declare <4 x float> @air.interpolate_sample_perspective.v4f32(ptr addrspace(1) readonly captures(none), i32) local_unnamed_addr #2
declare <4 x float> @air.interpolate_offset_perspective.v4f32(ptr addrspace(1) readonly captures(none), <2 x float>) local_unnamed_addr #2

attributes #0 = { mustprogress nounwind willreturn }
attributes #1 = { mustprogress nounwind willreturn }
attributes #2 = { mustprogress nofree nounwind willreturn memory(argmem: read) }

!llvm.module.flags = !{!0, !1, !2, !3, !4, !5, !6, !7, !8}
!air.compile_options = !{!21, !22}
!air.version = !{!18}
!air.language_version = !{!19}

!0 = !{i32 2, !"SDK Version", [2 x i32] [i32 26, i32 5]}
!1 = !{i32 1, !"wchar_size", i32 4}
!2 = !{i32 7, !"frame-pointer", i32 2}
!3 = !{i32 7, !"air.max_device_buffers", i32 31}
!4 = !{i32 7, !"air.max_constant_buffers", i32 31}
!5 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!6 = !{i32 7, !"air.max_textures", i32 128}
!7 = !{i32 7, !"air.max_read_write_textures", i32 8}
!8 = !{i32 7, !"air.max_samplers", i32 16}
!10 = !{!20}
!11 = !{!12, !13}
!12 = !{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"position"}
!13 = !{i32 1, !"air.fragment_input", !"generated(5colorDv4_f)", !"air.interpolation_function", !"air.perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"color"}
!18 = !{i32 2, i32 8, i32 0}
!19 = !{!"Metal", i32 4, i32 0, i32 0}
!20 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!21 = !{!"air.compile.denorms_disable"}
!22 = !{!"air.compile.fast_math_enable"}
"#;

    const OFFSET: &str = "<2 x float> <float 2.500000e-01, float 2.500000e-01>";
    const QUARTER: &str =
        "<float 2.500000e-01, float 2.500000e-01, float 2.500000e-01, float 2.500000e-01>";
    const ZERO: &str = "<4 x float> zeroinitializer";

    /// The offset `%at` of the kind "computed", [`computed`]'s.
    const COMPUTED: &str = "  %cx = extractelement <4 x float> %0, i64 0\n  %ci = fptosi float %cx to i32\n  %ch = lshr i32 %ci, 1\n  %cq = and i32 %ch, 3\n  %cf = uitofp i32 %cq to float\n  %co = fmul float %cf, 2.500000e-01\n  %at = insertelement <2 x float> <float 0.000000e+00, float 2.500000e-01>, float %co, i64 0\n";

    /// Where the kind "computed" reads in column `x`, from the pixel's centre: a quarter of a
    /// pixel further right every other column, four in turn from the pixel's left side.
    fn computed(x: u32) -> (f32, f32) {
        ((x / 2 % 4) as f32 * 0.25 - 0.5, -0.25)
    }

    /// A vertex function of a full-screen triangle of three colours whose vertices have `w` 1, 2
    /// and 4 ([`TILT`]).
    const TILTED: &str = r#"define { <4 x float>, <4 x float> } @tilted_vertex(i32 %vid) local_unnamed_addr #0 {
  %one = icmp eq i32 %vid, 1
  %two = icmp eq i32 %vid, 2
  %p0 = select i1 %one, <4 x float> <float 6.000000e+00, float -2.000000e+00, float 0.000000e+00, float 2.000000e+00>, <4 x float> <float -1.000000e+00, float -1.000000e+00, float 0.000000e+00, float 1.000000e+00>
  %p = select i1 %two, <4 x float> <float -4.000000e+00, float 1.200000e+01, float 0.000000e+00, float 4.000000e+00>, <4 x float> %p0
  %c0 = select i1 %one, <4 x float> <float 0.000000e+00, float 1.000000e+00, float 0.000000e+00, float 1.000000e+00>, <4 x float> <float 1.000000e+00, float 0.000000e+00, float 0.000000e+00, float 1.000000e+00>
  %c = select i1 %two, <4 x float> <float 0.000000e+00, float 0.000000e+00, float 1.000000e+00, float 1.000000e+00>, <4 x float> %c0
  %a = insertvalue { <4 x float>, <4 x float> } undef, <4 x float> %p, 0
  %b = insertvalue { <4 x float>, <4 x float> } %a, <4 x float> %c, 1
  ret { <4 x float>, <4 x float> } %b
}

!air.vertex = !{!900}
!900 = !{ptr @tilted_vertex, !901, !904}
!901 = !{!902, !903}
!902 = !{!"air.position", !"air.arg_type_name", !"float4", !"air.arg_name", !"position"}
!903 = !{!"air.vertex_output", !"generated(5colorDv4_f)", !"air.arg_type_name", !"float4", !"air.arg_name", !"color"}
!904 = !{!905}
!905 = !{i32 0, !"air.vertex_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"vid"}
"#;
    const TILT: [f32; 3] = [1.0, 2.0, 4.0];

    /// The column's parity test every function starts with: `%odd` is true in the odd columns.
    const PARITY: &str = "  %x = extractelement <4 x float> %0, i64 0\n  %xi = fptosi float %x to i32\n  %bit = and i32 %xi, 1\n  %odd = icmp ne i32 %bit, 0\n";

    fn read_at(kind: &str, i: &str) -> String {
        let call = |what: &str| {
            format!("tail call <4 x float> {what}(ptr addrspace(1) readonly captures(none) %1")
        };
        match kind {
            "computed" => format!(
                "{}, <2 x float> %at)",
                call("@air.interpolate_offset_perspective.v4f32")
            ),
            "offset" => format!(
                "{}, {OFFSET})",
                call("@air.interpolate_offset_perspective.v4f32")
            ),
            _ => format!(
                "{}, i32 {i})",
                call("@air.interpolate_sample_perspective.v4f32")
            ),
        }
    }

    /// The function `name` of the reads `kind` ("offset": the offset (0.25, 0.25); "sample": sample
    /// 0; "computed": the offset [`computed`] gives the column) in `flow`, one sample a pixel.
    fn single(name: &str, kind: &str, flow: &str) -> String {
        let first = if kind == "computed" { COMPUTED } else { "" };
        let r = |n: &str| format!("{first}  %{n} = {}\n", read_at(kind, "0"));
        let body = match flow {
            "uniform" => format!("{}  ret <4 x float> %v\n", r("v")),
            "branch" => format!(
                "{PARITY}  br i1 %odd, label %read, label %done\n\nread:\n{}  br label %done\n\ndone:\n  %out = phi <4 x float> [ %v, %read ], [ zeroinitializer, %2 ]\n  ret <4 x float> %out\n",
                r("v")
            ),
            "loop" => format!(
                "{PARITY}  %n = and i32 %xi, 3\n  br label %head\n\nhead:\n  %i = phi i32 [ 0, %2 ], [ %next, %body ]\n  %acc = phi <4 x float> [ zeroinitializer, %2 ], [ %sum, %body ]\n  %stop = icmp uge i32 %i, %n\n  br i1 %stop, label %exit, label %body\n\nbody:\n{}  %part = fmul <4 x float> %v, {QUARTER}\n  %sum = fadd <4 x float> %acc, %part\n  %next = add i32 %i, 1\n  br label %head\n\nexit:\n  ret <4 x float> %acc\n",
                r("v")
            ),
            _ => format!(
                "{PARITY}  br i1 %odd, label %kill, label %live\n\nkill:\n  tail call void @air.discard_fragment()\n  br label %live\n\nlive:\n{}  ret <4 x float> %v\n",
                r("v")
            ),
        };
        format!("define <4 x float> @{name}(<4 x float> %0, ptr addrspace(1) readonly captures(none) %1) local_unnamed_addr #0 {{\n{body}}}\n\n")
    }

    /// The function `name` of the reads at the four sample indices in `flow`: the mean of them
    /// ("uniform", "branch", "discard"), or in "loop" the sum of the first `(x & 3) + 1`, each
    /// quartered; "reference_loop" is "loop" with every read made first.
    fn four(name: &str, flow: &str) -> String {
        let reads = |p: &str| {
            (0..4)
                .map(|i| format!("  %{p}{i} = {}\n", read_at("sample", &i.to_string())))
                .collect::<String>()
        };
        let mean = |p: &str| {
            format!(
                "  %{p}a = fadd <4 x float> %{p}0, %{p}1\n  %{p}b = fadd <4 x float> %{p}2, %{p}3\n  %{p}c = fadd <4 x float> %{p}a, %{p}b\n  %{p}m = fmul <4 x float> %{p}c, {QUARTER}\n"
            )
        };
        let body = match flow {
            "uniform" => format!("{}{}  ret <4 x float> %um\n", reads("u"), mean("u")),
            "branch" => format!(
                "{PARITY}  br i1 %odd, label %read, label %done\n\nread:\n{}{}  br label %done\n\ndone:\n  %out = phi <4 x float> [ %bm, %read ], [ zeroinitializer, %2 ]\n  ret <4 x float> %out\n",
                reads("b"),
                mean("b")
            ),
            "discard" => format!(
                "{PARITY}  br i1 %odd, label %kill, label %live\n\nkill:\n  tail call void @air.discard_fragment()\n  br label %live\n\nlive:\n{}{}  ret <4 x float> %dm\n",
                reads("d"),
                mean("d")
            ),
            "loop" => format!(
                "{PARITY}  %n = and i32 %xi, 3\n  %count = add i32 %n, 1\n  br label %head\n\nhead:\n  %i = phi i32 [ 0, %2 ], [ %next, %body ]\n  %acc = phi <4 x float> [ zeroinitializer, %2 ], [ %sum, %body ]\n  %stop = icmp uge i32 %i, %count\n  br i1 %stop, label %exit, label %body\n\nbody:\n  %v = tail call <4 x float> @air.interpolate_sample_perspective.v4f32(ptr addrspace(1) readonly captures(none) %1, i32 %i)\n  %part = fmul <4 x float> %v, {QUARTER}\n  %sum = fadd <4 x float> %acc, %part\n  %next = add i32 %i, 1\n  br label %head\n\nexit:\n  ret <4 x float> %acc\n"
            ),
            _ => {
                let picks: String = (0..4)
                    .map(|i| {
                        format!(
                            "  %k{i} = icmp ugt i32 %count, {i}\n  %p{i} = select i1 %k{i}, <4 x float> %r{i}, {ZERO}\n  %q{i} = fmul <4 x float> %p{i}, {QUARTER}\n"
                        )
                    })
                    .collect();
                format!(
                    "{PARITY}  %n = and i32 %xi, 3\n  %count = add i32 %n, 1\n{}{picks}  %s01 = fadd <4 x float> %q0, %q1\n  %s23 = fadd <4 x float> %q2, %q3\n  %sum = fadd <4 x float> %s01, %s23\n  ret <4 x float> %sum\n",
                    reads("r")
                )
            }
        };
        format!("define <4 x float> @{name}(<4 x float> %0, ptr addrspace(1) readonly captures(none) %1) local_unnamed_addr #0 {{\n{body}}}\n\n")
    }

    /// The reads of a pixel alone in its quad: at each sample index of four, and at the offset.
    const ALONE_READS: [&str; 5] = ["0", "1", "2", "3", "offset"];

    /// The flows of a pixel alone in its quad ([`alone`]).
    const ALONE_FLOWS: [&str; 4] = ["whole", "mask", "helper", "discard"];

    /// The function `name` of the read `read` (a sample index, or "offset": the offset
    /// (0.25, 0.25)) in `flow`, for a pixel whose quad holds three helpers: "whole", flow the whole
    /// quad runs; "mask", a loop over `[[sample_mask]]` (a helper's is empty) reading at the
    /// iteration's computed sample index, keeping the read where that index is the read's (the
    /// offset read where it is 0); "helper", a branch the helpers skip on
    /// `simd_is_helper_thread()`; "discard", after a `discard_fragment` taken past the pixel,
    /// where the helpers are.
    fn alone(name: &str, read: &str, flow: &str) -> String {
        let (at, keep) = match read {
            "offset" => (read_at("offset", ""), "0"),
            i => (read_at("sample", i), i),
        };
        let body = match flow {
            "whole" => format!("  %v = {at}\n  ret <4 x float> %v\n"),
            "mask" => {
                let at = match read {
                    "offset" => at,
                    _ => read_at("sample", "%i"),
                };
                format!(
                    "  br label %head\n\nhead:\n  %m = phi i32 [ %2, %entry ], [ %rest, %body ]\n  %acc = phi <4 x float> [ zeroinitializer, %entry ], [ %next, %body ]\n  %none = icmp eq i32 %m, 0\n  br i1 %none, label %exit, label %body\n\nbody:\n  %i = tail call i32 @llvm.cttz.i32(i32 %m, i1 true)\n  %less = add i32 %m, -1\n  %rest = and i32 %m, %less\n  %v = {at}\n  %keep = icmp eq i32 %i, {keep}\n  %next = select i1 %keep, <4 x float> %v, <4 x float> %acc\n  br label %head\n\nexit:\n  ret <4 x float> %acc\n"
                )
            }
            "helper" => format!(
                "  %h = tail call i1 @air.simd_is_helper_thread()\n  br i1 %h, label %done, label %read\n\nread:\n  %v = {at}\n  br label %done\n\ndone:\n  %out = phi <4 x float> [ %v, %read ], [ zeroinitializer, %entry ]\n  ret <4 x float> %out\n"
            ),
            _ => format!(
                "  %x = extractelement <4 x float> %0, i64 0\n  %y = extractelement <4 x float> %0, i64 1\n  %right = fcmp ogt float %x, 1.000000e+00\n  %below = fcmp ogt float %y, 1.000000e+00\n  %past = or i1 %right, %below\n  br i1 %past, label %kill, label %live\n\nkill:\n  tail call void @air.discard_fragment()\n  br label %live\n\nlive:\n  %v = {at}\n  ret <4 x float> %v\n"
            ),
        };
        format!("define <4 x float> @{name}(<4 x float> %0, ptr addrspace(1) readonly captures(none) %1, i32 %2) local_unnamed_addr #0 {{\nentry:\n{body}}}\n\n")
    }

    /// The control of the mask loop: the count of `[[sample_mask]]`'s bits, in each colour
    /// channel, which is the pipeline's sample count where the invocation sees the whole pixel's
    /// coverage, as Metal's does. Its alpha is the varying's, 1 at every position, read at a
    /// computed sample index, in flow the whole quad runs: a device that runs a function that
    /// interpolates at a sample once a sample, each run with its own sample's bit alone, shows it
    /// here.
    const COVERAGE: &str = "define <4 x float> @alone_coverage(<4 x float> %0, ptr addrspace(1) readonly captures(none) %1, i32 %2) local_unnamed_addr #0 {\nentry:\n  %n = tail call i32 @llvm.ctpop.i32(i32 %2)\n  %f = uitofp i32 %n to float\n  %none = icmp eq i32 %n, 0\n  %less = add i32 %n, -1\n  %last = select i1 %none, i32 0, i32 %less\n  %v = tail call <4 x float> @air.interpolate_sample_perspective.v4f32(ptr addrspace(1) readonly captures(none) %1, i32 %last)\n  %a = insertelement <4 x float> %v, float %f, i64 0\n  %b = insertelement <4 x float> %a, float %f, i64 1\n  %c = insertelement <4 x float> %b, float %f, i64 2\n  ret <4 x float> %c\n}\n\n";

    /// The function `name`, which loops over its covered samples, since it reads `[[sample_mask]]`
    /// and `[[sample_id]]`. Its first block reads the interpolant at sample `index`, which every
    /// covered sample's run answers alike. `%zero` is the pixel's column, 0 in a target of one
    /// pixel, so an index added to it is computed as the function runs.
    fn looping(name: &str, index: &str) -> String {
        let at = read_at("sample", index);
        format!("define <4 x float> @{name}(<4 x float> %0, ptr addrspace(1) readonly captures(none) %1, i32 %2, i32 %3) local_unnamed_addr #0 {{\nentry:\n  %x = extractelement <4 x float> %0, i64 0\n  %zero = fptosi float %x to i32\n  %computed = add i32 %zero, 1\n  %v = {at}\n  %either = or i32 %2, %3\n  %none = icmp eq i32 %either, 0\n  %out = select i1 %none, <4 x float> zeroinitializer, <4 x float> %v\n  ret <4 x float> %out\n}}\n\n")
    }

    /// The looping functions: each one's name, the index it reads at, and that sample's position
    /// from the pixel's centre (Metal's and Vulkan's standard positions of four samples).
    const LOOPING: [(&str, &str, (f32, f32)); 2] = [
        ("looping_constant", "2", (-0.375, 0.125)),
        ("looping_computed", "%computed", (0.375, -0.125)),
    ];

    fn library() -> Library {
        let mut text = String::from(HEADER);
        let mut defined = Vec::new();
        for kind in ["offset", "sample", "computed"] {
            for flow in ["uniform", "branch", "loop", "discard"] {
                let name = format!("{kind}_{flow}");
                text.push_str(&single(&name, kind, flow));
                defined.push((name, "!11"));
            }
        }
        for (name, flow) in [
            ("four_uniform", "uniform"),
            ("four_branch", "branch"),
            ("four_discard", "discard"),
            ("four_loop", "loop"),
            ("four_reference_loop", "reference_loop"),
        ] {
            text.push_str(&four(name, flow));
            defined.push((name.to_string(), "!11"));
        }
        for flow in ALONE_FLOWS {
            for read in ALONE_READS {
                let name = format!("alone_{flow}_{read}");
                text.push_str(&alone(&name, read, flow));
                defined.push((name, "!23"));
            }
        }
        text.push_str(TILTED);
        text.push_str(COVERAGE);
        defined.push(("alone_coverage".to_string(), "!23"));
        for (name, index, _) in LOOPING {
            text.push_str(&looping(name, index));
            defined.push((name.to_string(), "!25"));
        }
        text.push_str("declare i32 @llvm.cttz.i32(i32, i1 immarg)\n");
        text.push_str("declare i32 @llvm.ctpop.i32(i32)\n");
        text.push_str("declare i1 @air.simd_is_helper_thread() local_unnamed_addr #1\n\n");
        text.push_str("!23 = !{!12, !13, !24}\n");
        text.push_str("!24 = !{i32 2, !\"air.sample_mask_in\", !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"mask\"}\n");
        text.push_str("!25 = !{!12, !13, !24, !26}\n");
        text.push_str("!26 = !{i32 3, !\"air.sample_id\", !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"sample\"}\n");
        text.push_str("!air.fragment = !{");
        text.push_str(
            &defined
                .iter()
                .enumerate()
                .map(|(i, _)| format!("!{}", 30 + i))
                .collect::<Vec<_>>()
                .join(", "),
        );
        text.push_str("}\n");
        for (i, (name, inputs)) in defined.iter().enumerate() {
            text.push_str(&format!("!{} = !{{ptr @{name}, !10, {inputs}}}\n", 30 + i));
        }
        Library::from_air(&llvm_assemble_text(&text)).expect("the fragment library")
    }

    /// The texels of a draw of `function` into a target `side` a side: a full-screen triangle of
    /// three colours, one sample a pixel or four resolved.
    fn draw(
        name: &str,
        device: &Device,
        libraries: (&Library, &Library),
        function: &str,
        size: (u32, u32),
    ) -> Vec<f32> {
        draw_of(name, device, libraries, (function, false), size)
    }

    /// [`draw`], of the triangle whose vertices have three `w` where `tilted` ([`TILTED`]).
    fn draw_of(
        name: &str,
        device: &Device,
        (examples, fragments): (&Library, &Library),
        (function, tilted): (&str, bool),
        (side, samples): (u32, u32),
    ) -> Vec<f32> {
        let mut d = descriptor(examples, "colored_fragment", PixelFormat::RGBA32Float);
        d.fragment = Some(StageSource::Function(crate::FunctionDescriptor::new(
            fragments.function(function).expect("the function"),
        )));
        d.raster_sample_count = samples;
        if tilted {
            d.vertex = StageSource::Function(crate::FunctionDescriptor::new(
                fragments.function("tilted_vertex").expect("the function"),
            ));
        }
        let state = made(&format!("{name}: {function}"), device, &d);
        if LOOPING.iter().any(|(looping, ..)| *looping == function) {
            assert!(
                (state.precision_notes()).contains(&PrecisionNote::LoopedSampleOutputs),
                "{name}: {function} does not loop over its covered samples"
            );
        }
        let mut buffers = Buffers::new(device);
        let positions = buffers.of(device, &floats(&[-1.0, -1.0, 3.0, -1.0, -1.0, 3.0]));
        let colors = buffers.of(
            device,
            &floats(&[
                1.0, 0.0, 0.0, 1.0, //
                0.0, 1.0, 0.0, 1.0, //
                0.0, 0.0, 1.0, 1.0,
            ]),
        );
        let resolved = {
            let mut td =
                TextureDescriptor::new(TextureType::Type2D, PixelFormat::RGBA32Float, side, side);
            td.usage = TextureUsage::RENDER_TARGET;
            td.storage_mode = StorageMode::Shared;
            (device.new_texture_for_views(&td)).expect("a target")
        };
        let multisampled: Option<Texture> = (samples > 1).then(|| {
            let mut td = TextureDescriptor::new(
                TextureType::Type2DMultisample,
                PixelFormat::RGBA32Float,
                side,
                side,
            );
            td.sample_count = samples;
            td.usage = TextureUsage::RENDER_TARGET;
            td.storage_mode = StorageMode::Private;
            device
                .new_texture_for_views(&td)
                .expect("a multisampled target")
        });
        let attachment = multisampled.as_ref().unwrap_or(&resolved);
        let mut p = pass(attachment, None);
        if multisampled.is_some() {
            p.color_attachments[0].store_action = StoreAction::MultisampleResolve;
            p.color_attachments[0].resolve_texture = Some(resolved.clone());
        }
        let queue = device.new_command_queue(4).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder = (command_buffer.render_command_encoder(&p))
            .unwrap_or_else(|error| panic!("{name}: {function}: {error}"));
        let ok = |result: Result<(), Error>| {
            result.unwrap_or_else(|e| panic!("{name}: {function}: {e}"))
        };
        ok(encoder.set_render_pipeline_state(&state));
        encoder.set_cull_mode(CullMode::None);
        ok(encoder.set_vertex_buffer(Some(&positions), 0, 0));
        ok(encoder.set_vertex_buffer(Some(&colors), 0, 1));
        ok(encoder.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0));
        encoder.end_encoding();
        ran(name, &command_buffer);
        let row = 16 * side as usize;
        let image = row * side as usize;
        let bytes = texels_of(&resolved, 0, 0, image);
        (bytes.as_chunks::<4>().0.iter())
            .map(|b| f32::from_le_bytes(*b))
            .collect()
    }

    /// The colour the geometry gives pixel `(x, y)` at `(dx, dy)` pixels from its centre (Metal's
    /// offset (0.25, 0.25) is measured from the pixel's corner, so it is (-0.25, -0.25)): the
    /// barycentric weights of the triangle's three corners.
    fn geometry(side: u32, x: u32, y: u32, (dx, dy): (f32, f32)) -> [f32; 4] {
        let side = side as f32;
        let (px, py) = (x as f32 + 0.5 + dx, y as f32 + 0.5 + dy);
        let w1 = px / (2.0 * side);
        let w2 = (side - py) / (2.0 * side);
        [1.0 - w1 - w2, w1, w2, 1.0]
    }

    const TOLERANCE: f32 = 1.0e-4;

    fn texel(texels: &[f32], x: u32, y: u32) -> [f32; 4] {
        let at = 4 * (y * SIDE + x) as usize;
        [texels[at], texels[at + 1], texels[at + 2], texels[at + 3]]
    }

    fn close(a: [f32; 4], b: [f32; 4]) -> bool {
        a.iter().zip(b).all(|(a, b)| (a - b).abs() <= TOLERANCE)
    }

    /// `what`'s texels that are not `want`'s to the tolerance: how many, and the first, or None.
    fn wrong_texels(
        what: &str,
        got: &[f32],
        want: impl Fn(u32, u32) -> [f32; 4],
    ) -> Option<String> {
        let mut first = None;
        let mut count = 0;
        for y in 0..SIDE {
            for x in 0..SIDE {
                let (g, w) = (texel(got, x, y), want(x, y));
                if !close(g, w) {
                    count += 1;
                    first.get_or_insert(format!("pixel ({x}, {y}): {g:?}, want {w:?}"));
                }
            }
        }
        let all = SIDE * SIDE;
        first.map(|first| format!("{what}: {count} of {all} texels wrong, first {first}"))
    }

    const CLEARED: [f32; 4] = [0.0, 0.0, 0.0, 1.0];

    /// Fails with every wrong texel of `wrong`, each function's.
    fn no_wrong(name: &str, wrong: &[String]) {
        assert!(wrong.is_empty(), "{name}: {}", wrong.join("; "));
    }

    /// The texels of `kind`'s functions in a branch, in a loop and after a discard, where lanes of
    /// every quad have left or never read, that are not `value`'s where they read and what the
    /// function leaves elsewhere.
    fn wrong_flows(
        kind: &str,
        draw: impl Fn(&str) -> Vec<f32>,
        value: impl Fn(u32, u32) -> [f32; 4],
    ) -> Vec<String> {
        let odd = |x: u32| x % 2 == 1;
        let of = |flow: &str, want: &dyn Fn(u32, u32) -> [f32; 4]| {
            let function = format!("{kind}_{flow}");
            wrong_texels(&function, &draw(&function), want)
        };
        let quarters = |x: u32, y: u32| value(x, y).map(|c| 0.25 * (x % 4) as f32 * c);
        [
            of("branch", &|x, y| {
                if odd(x) {
                    value(x, y)
                } else {
                    [0.0; 4]
                }
            }),
            of("loop", &quarters),
            of("discard", &|x, y| {
                if odd(x) {
                    CLEARED
                } else {
                    value(x, y)
                }
            }),
        ]
        .into_iter()
        .flatten()
        .collect()
    }

    /// Interpolation at an offset, at one each column computes and at sample 0 reads the
    /// geometry's value in flow the whole quad runs, the reference, and the reference's value in a
    /// branch, in a loop and after a discard.
    #[test]
    fn interpolation_reads_the_same_wherever_the_lane_is() {
        let (examples, fragments) = (examples(), library());
        each_device(|name, _, device| {
            let both = (&examples, &fragments);
            let mut wrong = Vec::new();
            for kind in ["offset", "computed", "sample"] {
                let at = |x: u32| match kind {
                    "offset" => (-0.25, -0.25),
                    "computed" => computed(x),
                    _ => (0.0, 0.0),
                };
                let draw = |function: &str| draw(name, &device, both, function, (SIDE, 1));
                let function = format!("{kind}_uniform");
                let reference = draw(&function);
                let geometry = |x, y| geometry(SIDE, x, y, at(x));
                wrong.extend(wrong_texels(&function, &reference, geometry));
                wrong.extend(wrong_flows(kind, draw, |x, y| texel(&reference, x, y)));
            }
            no_wrong(name, &wrong);
        });
    }

    /// Over a triangle whose vertices have three `w`, one sample a pixel and four, an offset each
    /// column computes, read in a branch, in a loop and after a discard, reads the geometry's value
    /// there with perspective: the weighted sum of the vertices' colours, each over its `w`, over
    /// that of the `w`s' reciprocals.
    #[test]
    fn a_computed_offset_past_a_branch_reads_the_geometry_with_perspective() {
        let (examples, fragments) = (examples(), library());
        each_device(|name, _, device| {
            let mut wrong = Vec::new();
            for samples in [1, 4] {
                let draw = |function: &str| {
                    let both = (&examples, &fragments);
                    draw_of(name, &device, both, (function, true), (SIDE, samples))
                };
                wrong.extend(wrong_flows("computed", draw, |x, y| {
                    let [a, b, c, _] = geometry(SIDE, x, y, computed(x));
                    let parts = [a / TILT[0], b / TILT[1], c / TILT[2]];
                    let sum: f32 = parts.iter().sum();
                    [parts[0] / sum, parts[1] / sum, parts[2] / sum, 1.0]
                }));
            }
            no_wrong(name, &wrong);
        });
    }

    /// Interpolation at the four sample indices of a four-sample pixel, in a branch, in a loop with
    /// a trip count of its own to each column, and after a discard, reads the reference's value
    /// (every read made in the first block).
    #[test]
    fn interpolation_at_sample_indices_reads_the_same_wherever_the_lane_is() {
        let (examples, fragments) = (examples(), library());
        each_device(|name, _, device| {
            let draw =
                |function: &str| draw(name, &device, (&examples, &fragments), function, (SIDE, 4));
            let reference = draw("four_uniform");
            let reference_loop = draw("four_reference_loop");
            let value = |x, y| texel(&reference, x, y);
            let odd = |x: u32| x % 2 == 1;
            let of = |function: &str, want: &dyn Fn(u32, u32) -> [f32; 4]| {
                wrong_texels(function, &draw(function), want)
            };
            let wrong: Vec<String> = [
                of("four_branch", &|x, y| {
                    if odd(x) {
                        value(x, y)
                    } else {
                        [0.0; 4]
                    }
                }),
                of("four_discard", &|x, y| {
                    if odd(x) {
                        CLEARED
                    } else {
                        value(x, y)
                    }
                }),
                of("four_loop", &|x, y| texel(&reference_loop, x, y)),
            ]
            .into_iter()
            .flatten()
            .collect();
            no_wrong(name, &wrong);
        });
    }

    /// In a target of one pixel, whose quad holds the covered invocation and three helpers, a read
    /// at each sample index and at the offset, one sample a pixel and four, in flow the whole quad
    /// runs is the geometry's value at its position, and so it is in a loop over the sample mask, in
    /// a branch the helpers skip and after a discard they take. A control
    /// reads the sample mask's bits, which the mask loop takes as the pixel's coverage: where they
    /// are not the sample count, the device is named and its mask loop is not measured. A device's
    /// every wrong read is named, with its value, before the test fails.
    #[test]
    fn interpolation_in_a_pixel_alone_in_its_quad_reads_the_same_wherever_the_lane_is() {
        let (examples, fragments) = (examples(), library());
        each_device(|name, _, device| {
            let both = (&examples, &fragments);
            let mut wrong = Vec::new();
            let mut reads = 0;
            for samples in [1, 4] {
                let n = samples as f32;
                let got = draw(name, &device, both, "alone_coverage", (1, samples));
                let got = texel(&got, 0, 0);
                // The mask loop reads only where the mask is the pixel's coverage, as Metal's is;
                // a device whose invocation sees less is named, and its mask loop not measured
                // (lavapipe's clipper draws the full-screen triangle as a fan whose seam crosses
                // the one pixel, each piece reading 2 of the 4 bits:
                // `PrecisionNote::ClippedCoverageSplit`; Intel's Windows driver for the UHD
                // Graphics 630 runs the function once a sample:
                // the known gaps in docs/runtime/RENDER-PIPELINES.md).
                let whole_mask = close(got, [n, n, n, 1.0]);
                if !whole_mask {
                    println!(
                        "{name}: alone_coverage at {samples} samples, the mask's bits: {got:?}, \
                         want {n}; its mask loop is not measured"
                    );
                }
                for read in ALONE_READS {
                    // The distance from the pixel's centre: Metal's (and Vulkan's standard)
                    // positions of one and of four samples, and the offset (0.25, 0.25) from the
                    // pixel's corner.
                    let at = match (samples, read) {
                        (_, "offset") => (-0.25, -0.25),
                        (1, "0") => (0.0, 0.0),
                        (1, _) => continue,
                        (_, "0") => (-0.125, -0.375),
                        (_, "1") => (0.375, -0.125),
                        (_, "2") => (-0.375, 0.125),
                        _ => (0.125, 0.375),
                    };
                    let want = geometry(1, 0, 0, at);
                    for flow in ALONE_FLOWS {
                        if flow == "mask" && !whole_mask {
                            reads += 1;
                            continue;
                        }
                        let function = format!("alone_{flow}_{read}");
                        let got = draw(name, &device, both, &function, (1, samples));
                        let what = format!("{function} at {samples} samples");
                        reads += 1;
                        let got = texel(&got, 0, 0);
                        if !close(got, want) {
                            wrong.push(format!("{what}: {got:?}, want {want:?}"));
                        }
                    }
                }
            }
            assert_eq!(reads, 28, "{name}");
            no_wrong(name, &wrong);
        });
    }

    /// In a target of one pixel, whose quad holds the covered invocation and three helpers, a
    /// function that loops over its covered samples, which the helpers leave at once, reads its
    /// interpolant at a constant and at a computed sample index as the geometry's value at that
    /// sample's position, on every device.
    #[test]
    fn a_function_looping_over_its_samples_reads_its_interpolant_in_a_pixel_alone_in_its_quad() {
        let (examples, fragments) = (examples(), library());
        each_device(|name, _, device| {
            let mut wrong = Vec::new();
            for (function, _, at) in LOOPING {
                let texels = draw(name, &device, (&examples, &fragments), function, (1, 4));
                let (got, want) = (texel(&texels, 0, 0), geometry(1, 0, 0, at));
                println!("{name}: {function}: {got:?}, want {want:?}");
                if !close(got, want) {
                    wrong.push(format!("{function}: {got:?}, want {want:?}"));
                }
            }
            assert!(wrong.is_empty(), "{name}: {}", wrong.join("; "));
        });
    }
}
