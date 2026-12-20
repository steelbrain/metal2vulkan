//! A varying read at another component count than its vertex function writes it, behind a vertex
//! function whose module states `agx.allow_mismatched_component_counts` as 1 (the flag modules
//! Apple's Metal shader converter writes carry), under a device cfg on every device of the cfg's
//! kind. Metal makes such a pipeline (measured on the M3 Max under macOS 27.0.1): a narrower input
//! reads the output's first lanes, and a wider one reads values past the output's lanes that are no
//! constant, which Metal leaves undefined.
//!
//! The vertex function covers the target with one triangle from its vertex ID and writes
//! `user(locn0)` at some component count of a class, each lane a constant; the fragment function
//! reads it at another count under an interpolation and writes it to colour 0's first lanes, a
//! sentinel in the lanes past them, into a 32-bit target of the class. On every device each texel
//! holds the output's lanes exact where the input reads them, 0 in each lane the input reads past
//! the output's (`LoweringInputs::widened_varyings`), and the sentinel past the input's: for
//! `float` under perspective, no-perspective and flat interpolation and for `uint` and `int` flat.
//!
//! `llvm-as` assembles the functions; without it the test skips visibly.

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

    /// A varying's class.
    #[derive(Clone, Copy, Debug)]
    enum Class {
        Float,
        Uint,
        Int,
    }

    impl Class {
        fn llvm(self) -> &'static str {
            match self {
                Class::Float => "float",
                Class::Uint | Class::Int => "i32",
            }
        }

        fn msl(self) -> &'static str {
            match self {
                Class::Float => "float",
                Class::Uint => "uint",
                Class::Int => "int",
            }
        }

        /// Lane `i`'s value the vertex function writes, as the word the target holds.
        fn word(self, i: u32) -> u32 {
            match self {
                Class::Float => (10.0 * (i + 1) as f32).to_bits(),
                Class::Uint => 11 * (i + 1),
                Class::Int => (-(11 * (i + 1) as i32)) as u32,
            }
        }

        /// Lane `i`'s value, an LLVM literal.
        fn value(self, i: u32) -> String {
            match self {
                Class::Float => format!("{}.0", 10 * (i + 1)),
                Class::Uint => format!("{}", 11 * (i + 1)),
                Class::Int => format!("-{}", 11 * (i + 1)),
            }
        }

        /// The fragment function's sentinel past the lanes it reads, as the word the target holds
        /// and as an LLVM literal.
        fn sentinel(self) -> (u32, &'static str) {
            match self {
                Class::Float => (7.0f32.to_bits(), "7.0"),
                Class::Uint => (77, "77"),
                Class::Int => ((-77i32) as u32, "-77"),
            }
        }

        /// The colour target of the class.
        fn format(self) -> PixelFormat {
            match self {
                Class::Float => PixelFormat::RGBA32Float,
                Class::Uint => PixelFormat::RGBA32Uint,
                Class::Int => PixelFormat::RGBA32Sint,
            }
        }
    }

    /// `n` lanes of `c`'s LLVM type.
    fn llvm_ty(c: Class, n: u32) -> String {
        match n {
            1 => c.llvm().to_owned(),
            _ => format!("<{n} x {}>", c.llvm()),
        }
    }

    /// MSL's name of `n` lanes of `c`.
    fn msl_ty(c: Class, n: u32) -> String {
        match n {
            1 => c.msl().to_owned(),
            _ => format!("{}{n}", c.msl()),
        }
    }

    /// A vertex function `vs` covering the target from its vertex ID (vertex `i` at
    /// `(4 (i & 1) - 1, 4 (i >> 1) - 1)`) and writing `user(locn0)`, `n` lanes of `c`, its module
    /// stating `agx.allow_mismatched_component_counts` as 1.
    fn vertex_text(c: Class, n: u32) -> String {
        let ty = llvm_ty(c, n);
        let value = match n {
            1 => c.value(0),
            _ => {
                let lanes: Vec<String> = (0..n)
                    .map(|i| format!("{} {}", c.llvm(), c.value(i)))
                    .collect();
                format!("<{}>", lanes.join(", "))
            }
        };
        let out = format!("<{{ <4 x float>, {ty} }}>");
        format!(
            "target triple = \"air64-apple-macosx14.0.0\"
define {out} @vs(i32 %id) {{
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
  %o0 = insertvalue {out} undef, <4 x float> %p, 0
  %o = insertvalue {out} %o0, {ty} {value}, 1
  ret {out} %o
}}
!llvm.module.flags = !{{!9}}
!9 = !{{i32 7, !\"agx.allow_mismatched_component_counts\", i32 1}}
!air.vertex = !{{!0}}
!0 = !{{ptr @vs, !1, !4}}
!1 = !{{!2, !3}}
!2 = !{{!\"air.position\", !\"air.arg_type_name\", !\"float4\", !\"air.arg_name\", !\"position\"}}
!3 = !{{!\"air.vertex_output\", !\"user(locn0)\", !\"air.arg_type_name\", !\"{name}\", !\"air.arg_name\", !\"v\"}}
!4 = !{{!5}}
!5 = !{{i32 0, !\"air.vertex_id\", !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"id\"}}
",
            name = msl_ty(c, n),
        )
    }

    /// An interpolation's AIR qualifiers.
    const PERSPECTIVE: &str = "!\"air.center\", !\"air.perspective\"";
    const NO_PERSPECTIVE: &str = "!\"air.center\", !\"air.no_perspective\"";
    const FLAT: &str = "!\"air.flat\"";

    /// A fragment function `fs` reading `n` lanes of `c` from `user(locn0)` under
    /// `interpolation` and writing them to colour 0's first lanes, the class's sentinel in the
    /// lanes past them.
    fn fragment_text(c: Class, n: u32, interpolation: &str) -> String {
        let (ty, t) = (llvm_ty(c, n), c.llvm());
        let sentinel = c.sentinel().1;
        let mut body = String::new();
        let mut last = format!("<{t} {sentinel}, {t} {sentinel}, {t} {sentinel}, {t} {sentinel}>");
        for i in 0..n {
            let lane = match n {
                1 => "%v".to_owned(),
                _ => {
                    body += &format!("  %e{i} = extractelement {ty} %v, i32 {i}\n");
                    format!("%e{i}")
                }
            };
            body += &format!("  %c{i} = insertelement <4 x {t}> {last}, {t} {lane}, i32 {i}\n");
            last = format!("%c{i}");
        }
        format!(
            "target triple = \"air64-apple-macosx14.0.0\"
define <4 x {t}> @fs({ty} %v) {{
{body}  ret <4 x {t}> {last}
}}
!air.fragment = !{{!0}}
!0 = !{{ptr @fs, !1, !3}}
!1 = !{{!2}}
!2 = !{{!\"air.render_target\", i32 0, i32 0, !\"air.arg_type_name\", !\"{color}\", !\"air.arg_name\", !\"color\"}}
!3 = !{{!4}}
!4 = !{{i32 0, !\"air.fragment_input\", !\"user(locn0)\", {interpolation}, !\"air.arg_type_name\", !\"{name}\", !\"air.arg_name\", !\"v\"}}
",
            color = msl_ty(c, 4),
            name = msl_ty(c, n),
        )
    }

    /// The function `name` of the module `text` assembles to, or None where `llvm-as` is
    /// missing.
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

    /// Each texel of a draw of `vs` writing `written` lanes and `fs` reading `read`: the lanes the
    /// output writes where the input reads them, 0 in each lane the input reads past them, and
    /// the sentinel past the input's lanes.
    fn want(c: Class, written: u32, read: u32) -> [u32; 4] {
        std::array::from_fn(|i| {
            let i = i as u32;
            match (i < read, i < written) {
                (true, true) => c.word(i),
                (true, false) => 0,
                (false, _) => c.sentinel().0,
            }
        })
    }

    /// The draw of the module docs, for each class and interpolation, wider and narrower inputs.
    #[test]
    fn behind_the_agx_flag_every_device_reads_an_output_s_lanes_and_zeros_past_them() {
        let cases = [
            (Class::Float, PERSPECTIVE),
            (Class::Float, NO_PERSPECTIVE),
            (Class::Float, FLAT),
            (Class::Uint, FLAT),
            (Class::Int, FLAT),
        ];
        let shapes = [(1, 2), (1, 4), (2, 3), (2, 4), (3, 4), (4, 2), (3, 1)];
        let mut pipelines = Vec::new();
        for (c, interpolation) in cases {
            for (written, read) in shapes {
                let (Some(vs), Some(fs)) = (
                    function(&vertex_text(c, written), "vs"),
                    function(&fragment_text(c, read, interpolation), "fs"),
                ) else {
                    return;
                };
                let mut d = RenderPipelineDescriptor::new(vs);
                d.fragment = Some(fs);
                d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(c.format()));
                let case = format!("{c:?} {interpolation}: {written} written, {read} read");
                pipelines.push((case, c, d, want(c, written, read)));
            }
        }
        each_device(Label::MismatchedVaryings, |name, _, device| {
            let queue = device.new_command_queue(4).expect("a queue");
            let mut misses = Vec::new();
            for (case, c, d, want) in &pipelines {
                let state = state(&format!("{name}: {case}"), &device, d);
                let color = target(&device, c.format(), TextureUsage::RENDER_TARGET);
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
                // A float lane of 0 may hold either zero.
                let same = |got: &[u32; 4]| match c {
                    Class::Float => (got.iter().zip(want))
                        .all(|(&g, &w)| f32::from_bits(g) == f32::from_bits(w)),
                    _ => got == want,
                };
                let wrong = texels.iter().filter(|t| !same(t)).count();
                if wrong > 0 {
                    let first = texels.iter().find(|t| !same(t)).expect("a wrong texel");
                    misses.push(format!(
                        "{case}: {wrong} of {} texels, first {first:x?}, want {want:x?}",
                        SIDE * SIDE
                    ));
                }
            }
            assert!(misses.is_empty(), "{name}: {misses:#?}");
            println!("{name}: {} pipelines read exact", pipelines.len());
        });
    }
    /// Without `agx.allow_mismatched_component_counts`, 16-bit IEEE `half` varyings widen to
    /// 32-bit `float` inputs of matching lane count (`1..=4`) under perspective, no-perspective
    /// and flat interpolation, both uniform and per-vertex. Non-uniform draws vary lane 0 and
    /// clip `w` across the triangle so perspective, no-perspective and flat read distinct values.
    #[test]
    fn half_to_float_varyings_widen_across_stages() {
        let half_consts = ["0xH3400", "0xH3800", "0xH3A00", "0xH3C00"];
        let vs_ir = |lanes: u32, uniform: bool| -> String {
            let (ty, name) = if lanes == 1 {
                ("half".to_owned(), "half".to_owned())
            } else {
                (format!("<{lanes} x half>"), format!("half{lanes}"))
            };
            let out = format!("<{{ <4 x float>, {ty} }}>");
            let (body, val) = if uniform {
                let v = if lanes == 1 {
                    half_consts[0].to_owned()
                } else {
                    let es: Vec<String> = half_consts[..lanes as usize]
                        .iter()
                        .map(|c| format!("half {c}"))
                        .collect();
                    format!("<{}>", es.join(", "))
                };
                (String::new(), v)
            } else {
                // Vertex 1 (`%bf = 1.0`) adds 1.0 to lane 0 (`0.25 -> 1.25`, exact in `half`) so
                // lane 0 genuinely varies across the triangle while lanes 1..lanes stay constant.
                let mut b = String::from(
                    "  %bh = fptrunc float %bf to half\n  %l0 = fadd half 0xH3400, %bh\n",
                );
                if lanes == 1 {
                    (b, "%l0".to_owned())
                } else {
                    b += &format!("  %v0 = insertelement {ty} undef, half %l0, i32 0\n");
                    let mut cur = "%v0".to_owned();
                    for (i, c) in half_consts[..lanes as usize].iter().enumerate().skip(1) {
                        b += &format!("  %v{i} = insertelement {ty} {cur}, half {c}, i32 {i}\n");
                        cur = format!("%v{i}");
                    }
                    (b, cur)
                }
            };
            // Vertex 1 uses `w = 4.0` (with clip `x, y` scaled by `w` so the NDC triangle is
            // unchanged) so perspective and no-perspective interpolation differ at every pixel.
            format!(
                "target triple = \"air64-apple-macosx14.0.0\"
define {out} @vs(i32 %id) {{
  %b = and i32 %id, 1
  %bf = uitofp i32 %b to float
  %h = lshr i32 %id, 1
  %hf = uitofp i32 %h to float
  %x4 = fmul float %bf, 4.0
  %x = fadd float %x4, -1.0
  %y4 = fmul float %hf, 4.0
  %y = fadd float %y4, -1.0
  %w3 = fmul float %bf, 3.0
  %w = fadd float %w3, 1.0
  %xw = fmul float %x, %w
  %yw = fmul float %y, %w
  %p0 = insertelement <4 x float> <float 0.0, float 0.0, float 0.0, float 1.0>, float %xw, i32 0
  %p1 = insertelement <4 x float> %p0, float %yw, i32 1
  %p = insertelement <4 x float> %p1, float %w, i32 3
{body}  %o0 = insertvalue {out} undef, <4 x float> %p, 0
  %o = insertvalue {out} %o0, {ty} {val}, 1
  ret {out} %o
}}
!air.vertex = !{{!0}}
!0 = !{{ptr @vs, !1, !4}}
!1 = !{{!2, !3}}
!2 = !{{!\"air.position\", !\"air.arg_type_name\", !\"float4\", !\"air.arg_name\", !\"position\"}}
!3 = !{{!\"air.vertex_output\", !\"user(locn0)\", !\"air.arg_type_name\", !\"{name}\", !\"air.arg_name\", !\"v\"}}
!4 = !{{!5}}
!5 = !{{i32 0, !\"air.vertex_id\", !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"id\"}}
"
            )
        };

        let cases: &[(u32, &str, bool, [f32; 4])] = &[
            (1, PERSPECTIVE, false, [0.25, 7.0, 7.0, 7.0]),
            (2, PERSPECTIVE, false, [0.25, 0.5, 7.0, 7.0]),
            (2, PERSPECTIVE, true, [0.25, 0.5, 7.0, 7.0]),
            (2, NO_PERSPECTIVE, false, [0.25, 0.5, 7.0, 7.0]),
            (2, FLAT, false, [0.25, 0.5, 7.0, 7.0]),
            (3, PERSPECTIVE, false, [0.25, 0.5, 0.75, 7.0]),
            (4, FLAT, false, [0.25, 0.5, 0.75, 1.0]),
        ];
        let mut pipelines = Vec::new();
        for &(lanes, interp, uniform, want) in cases {
            let fs_src = fragment_text(Class::Float, lanes, interp);
            let (Some(vs), Some(fs)) = (
                function(&vs_ir(lanes, uniform), "vs"),
                function(&fs_src, "fs"),
            ) else {
                return;
            };
            let mut d = RenderPipelineDescriptor::new(vs);
            d.fragment = Some(fs);
            d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Float));
            pipelines.push((
                format!("half{lanes}->float{lanes} {interp} uniform={uniform}"),
                lanes as usize,
                interp,
                uniform,
                d,
                want,
            ));
        }
        each_device(Label::MismatchedVaryingsHalfToFloat, |name, _, device| {
            let queue = device.new_command_queue(4).expect("a queue");
            let mut misses = Vec::new();
            for (case, lanes, interp, uniform, d, want) in &pipelines {
                let state = state(&format!("{name}: {case}"), &device, d);
                let color = target(
                    &device,
                    PixelFormat::RGBA32Float,
                    TextureUsage::RENDER_TARGET,
                );
                let cb = queue.command_buffer().expect("a command buffer");
                let mut enc = cb
                    .render_command_encoder(&pass(&color, None))
                    .unwrap_or_else(|e| panic!("{name}: {case}: {e}"));
                enc.set_render_pipeline_state(&state)
                    .unwrap_or_else(|e| panic!("{name}: {case}: {e}"));
                enc.draw_primitives(PrimitiveType::Triangle, 0, 3, 1, 0)
                    .unwrap_or_else(|e| panic!("{name}: {case}: {e}"));
                enc.end_encoding();
                run(name, &cb);
                let bytes = read(&color, 16);
                let words: Vec<f32> = bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|w| f32::from_le_bytes(*w))
                    .collect();
                let texels = words.as_chunks::<4>().0;
                let side = SIDE as usize;
                let mut wrong = 0usize;
                let mut first = None;
                for (idx, t) in texels.iter().enumerate() {
                    let x = idx % side;
                    let u = (x as f32 + 0.5) / (2.0 * SIDE as f32);
                    let mut exp = *want;
                    if !*uniform {
                        if *interp == NO_PERSPECTIVE {
                            exp[0] += u;
                        } else if *interp == PERSPECTIVE {
                            exp[0] += u / (4.0 - 3.0 * u);
                        }
                    }
                    let interpolated = !*uniform && *interp != FLAT;
                    let ok = if interpolated {
                        // Perspective `w * (c / w)` can round constant varying lanes by 1 ULP;
                        // sentinel lanes (`lanes..4`) come from the fragment literal and stay exact.
                        (t[0] - exp[0]).abs() <= 2e-3
                            && (1..*lanes).all(|i| (t[i] - exp[i]).abs() <= 1e-5)
                            && t[*lanes..] == exp[*lanes..]
                    } else {
                        *t == exp
                    };
                    if !ok {
                        wrong += 1;
                        first.get_or_insert((x, *t, exp));
                    }
                }
                if wrong > 0 {
                    let (x, got, exp) = first.expect("a wrong texel");
                    misses.push(format!(
                        "{case}: {wrong} of {} texels, first at x={x}: {got:?}, want {exp:?}",
                        SIDE * SIDE
                    ));
                }
            }
            assert!(misses.is_empty(), "{name}: {misses:#?}");
            println!(
                "{name}: {} half->float varying pipelines read as expected",
                pipelines.len()
            );
        });
    }
}
