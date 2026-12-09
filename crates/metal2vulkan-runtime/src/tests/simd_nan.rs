//! Metal's float and half `simd_min`, `simd_max`, `quad_min` and `quad_max` over groups whose
//! active lanes hold only NaNs, NaNs beside numbers or infinities, or only numbers, under a device
//! cfg on every device of the cfg's kind. Each kernel (inline AIR text, assembled by `llvm-as`)
//! reads a gate and a value per thread and, where the gate is set, stores the simdgroup's or the
//! quad's minimum or maximum of the value, for `float` and `half`, each call with and without
//! `nnan`. Lanes whose gate is clear hold numbers beside the active ones and must not count. Three
//! passes:
//!
//! - a simdgroup's, over one threadgroup of 64 threads (two simdgroups), in the module of the
//!   state's own tier;
//! - a simdgroup's over a threadgroup of 48 (a whole simdgroup and one of 16), which runs the
//!   kernel's emulated-SIMD-group module (its workgroup fold) wherever the state's own module is a
//!   subgroup tier's; each such dispatch must count one `Metrics::emulated_simdgroup_dispatches`;
//! - a quad's, over 64 threads (sixteen quads), whose fold is GLSL `NMin` and `NMax` on every
//!   tier.
//!
//! The Vulkan spec's floating-point environment assumes `NotNaN` for every operation it does not
//! list, `SignedZeroInfNanPreserve` or not, and it lists `OpGroupNonUniformFMin` and `FMax` but no
//! `GLSL.std.450` instruction: the quad's and the emulated fold's `NMin` and `NMax` meet NaN
//! operands that the spec does not promise to skip, which the second and third passes show per
//! device.
//!
//! The expected answers are Metal's: the same cases in MSL, run on an Apple M3 Max under macOS
//! 27.0.1 with `MTLMathModeSafe` and with `MTLMathModeFast`, answer a NaN in every active lane of
//! a group whose active lanes all hold a NaN, else the minimum or maximum of the active lanes'
//! numbers (an infinity among them), and nothing in a lane whose gate is clear, in every pass. Only what Metal documents and the
//! translation promises is compared (`PrecisionNote::NativeMinMax`): whether a result is a NaN or
//! a number, and the number's value. A NaN's bits are not compared, and a zero result where both
//! signs of zero are among the operands may be either. MSL leaves a NaN operand undefined under
//! fast math, so for a call carrying `nnan` only simdgroups without a NaN operand are compared.
//! Where a pipeline records `PrecisionNote::DeviceSignedZeroInfNan`, NaN tests are the device's,
//! so only those simdgroups are compared there too.
//!
//! Each device prints `NANCARD <device> tier <tier> f32 <ok|n wrong> f16 <ok|n wrong|skipped>`
//! for the whole simdgroups, the tier that of the state's own module, and `NANEMU` (the partial
//! simdgroup) and `NANQUAD` (the quads) lines of the same form with `emulated dispatches <n>`
//! after the tier: how many of the pass's dispatches ran an emulated-SIMD-group module. A `half` is held in an `f32` across lanes on
//! every device, so the `half` kernels need no 16-bit subgroup feature; a device that refuses
//! them prints `skipped` with the refusal.
//!
//! `llvm-as` assembles the kernels; without it the test skips visibly.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device, finished};
    use crate::tests::labels::Label;
    use crate::{
        ComputePipelineDescriptor, ComputePipelineState, Device, DispatchType, Error,
        FunctionDescriptor, Library, MemoryClass, PrecisionNote, StageSource,
    };
    use metal2vulkan_devtools::{llvm_assemble_text, loop_kernels, AssembleError};

    /// The threads of the threadgroup: two simdgroups.
    const N: usize = 64;

    /// The word every output starts as, which a thread whose gate is clear keeps.
    const UNSET: u32 = 0xABAB_ABAB;

    /// The float format a kernel reduces.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Ty {
        F32,
        F16,
    }

    impl Ty {
        fn suffix(self) -> &'static str {
            match self {
                Ty::F32 => "f32",
                Ty::F16 => "f16",
            }
        }

        /// The word of `x`, a NaN or a number the format holds exactly.
        fn word(self, x: f32) -> u32 {
            match self {
                Ty::F32 => x.to_bits(),
                Ty::F16 if x.is_nan() => 0x7E00,
                Ty::F16 if x == f32::INFINITY => 0x7C00,
                Ty::F16 if x == f32::NEG_INFINITY => 0xFC00,
                Ty::F16 => u32::from(half_bits(x)),
            }
        }

        fn is_nan(self, w: u32) -> bool {
            match self {
                Ty::F32 => f32::from_bits(w).is_nan(),
                Ty::F16 => w < 0x1_0000 && w & 0x7C00 == 0x7C00 && w & 0x3FF != 0,
            }
        }

        /// The kernel's lines from `%xw`, the value's word, to `%rw`, the result's word.
        fn ops(self, call: &str, flags: &str) -> String {
            let s = self.suffix();
            match self {
                Ty::F32 => format!(
                    "  %x = bitcast i32 %xw to float\n  %s = tail call {flags}float @air.{call}.{s}(float %x) #1\n  %rw = bitcast float %s to i32"
                ),
                Ty::F16 => format!(
                    "  %xh = trunc i32 %xw to i16\n  %x = bitcast i16 %xh to half\n  %s = tail call {flags}half @air.{call}.{s}(half %x) #1\n  %sh = bitcast half %s to i16\n  %rw = zext i16 %sh to i32"
                ),
            }
        }

        fn decl(self, call: &str) -> String {
            let t = match self {
                Ty::F32 => "float",
                Ty::F16 => "half",
            };
            format!("declare {t} @air.{call}.{}({t}) #1", self.suffix())
        }
    }

    /// The `half` bits of `x`, a zero or a number `half` holds exactly.
    fn half_bits(x: f32) -> u16 {
        let bits = x.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        if x == 0.0 {
            return sign;
        }
        let exponent = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
        assert!(
            (1..31).contains(&exponent) && bits & 0x1FFF == 0,
            "{x} is not a normal half"
        );
        sign | ((exponent as u16) << 10) | ((bits >> 13) & 0x3FF) as u16
    }

    /// One case: each thread's gate and value, and Metal's answers for each simdgroup,
    /// `[minimum, maximum]`, `None` for a NaN.
    struct Case {
        name: &'static str,
        on: [bool; N],
        x: [f32; N],
        metal: [[Option<f32>; 2]; 2],
    }

    /// The cases, with the answers the M3 Max gave for `float` and `half` alike, under
    /// `MTLMathModeSafe` and `MTLMathModeFast` alike.
    fn cases() -> Vec<Case> {
        let (nan, inf) = (f32::NAN, f32::INFINITY);
        let mut one = [nan; N];
        one[7] = 3.0;
        one[40] = 6.0;
        let mut zeros: [f32; N] = std::array::from_fn(|t| if t % 2 == 0 { 0.0 } else { -0.0 });
        zeros[5] = 4.0;
        zeros[37] = -2.0;
        let numbers = |t: usize| ((5 * t) % 17) as f32 - 8.0;
        vec![
            Case {
                name: "every lane NaN",
                on: [true; N],
                x: [nan; N],
                metal: [[None, None], [None, None]],
            },
            Case {
                name: "NaN active lanes beside inactive numbers",
                on: std::array::from_fn(|t| t % 2 == 1),
                x: std::array::from_fn(|t| if t % 2 == 1 { nan } else { 1.0 }),
                metal: [[None, None], [None, None]],
            },
            Case {
                name: "every lane but one NaN",
                on: [true; N],
                x: one,
                metal: [[Some(3.0), Some(3.0)], [Some(6.0), Some(6.0)]],
            },
            Case {
                name: "NaNs and numbers beside inactive numbers",
                on: std::array::from_fn(|t| t % 4 != 3),
                x: std::array::from_fn(|t| match t % 8 {
                    3 => -100.0,
                    7 => 100.0,
                    _ if t % 3 == 0 => nan,
                    _ => (t % 13) as f32 - 4.0,
                }),
                metal: [[Some(-4.0), Some(8.0)], [Some(-4.0), Some(8.0)]],
            },
            Case {
                name: "numbers",
                on: [true; N],
                x: std::array::from_fn(numbers),
                metal: [[Some(-8.0), Some(8.0)], [Some(-8.0), Some(8.0)]],
            },
            Case {
                name: "numbers beside inactive numbers",
                on: std::array::from_fn(|t| t % 4 != 0),
                x: std::array::from_fn(|t| match t % 8 {
                    0 => -50.0,
                    4 => 50.0,
                    _ => numbers(t),
                }),
                metal: [[Some(-8.0), Some(8.0)], [Some(-8.0), Some(8.0)]],
            },
            Case {
                name: "zeros of both signs",
                on: [true; N],
                x: zeros,
                metal: [[Some(0.0), Some(4.0)], [Some(-2.0), Some(0.0)]],
            },
            Case {
                name: "one simdgroup NaN beside one of numbers",
                on: [true; N],
                x: std::array::from_fn(|t| match (t < 32, t % 3) {
                    (true, _) => nan,
                    (false, 0) => 2.0,
                    (false, _) => 5.0,
                }),
                metal: [[None, None], [Some(2.0), Some(5.0)]],
            },
            Case {
                name: "NaN lanes beside one infinity",
                on: [true; N],
                x: std::array::from_fn(|t| match t {
                    7 => inf,
                    40 => -inf,
                    _ => nan,
                }),
                metal: [[Some(inf), Some(inf)], [Some(-inf), Some(-inf)]],
            },
            Case {
                name: "NaNs, infinities and numbers beside inactive infinities",
                on: std::array::from_fn(|t| t % 4 != 3),
                x: std::array::from_fn(|t| match (t % 8, t % 32) {
                    (3, _) => -inf,
                    (7, _) => inf,
                    (_, 0) => inf,
                    (_, 1) => -inf,
                    _ if t % 3 == 0 => nan,
                    _ => (t % 13) as f32 - 4.0,
                }),
                metal: [[Some(-inf), Some(inf)], [Some(-inf), Some(inf)]],
            },
            Case {
                name: "NaN lanes beside infinities",
                on: [true; N],
                x: std::array::from_fn(|t| match (t % 2, t < 32) {
                    (0, _) => nan,
                    (_, true) => inf,
                    (_, false) => -inf,
                }),
                metal: [[Some(inf), Some(inf)], [Some(-inf), Some(-inf)]],
            },
        ]
    }

    /// The kernel `name`: `if (limits[t] != 0) out[t] = <call>(limits[64 + t])`, `call` carrying
    /// `flags`.
    fn kernel(name: &str, ty: Ty, call: &str, flags: &str) -> Result<Vec<u8>, AssembleError> {
        let body = format!(
            r#"entry:
  %tz = zext i32 %t to i64
  %pg = getelementptr inbounds i32, ptr addrspace(1) %limits, i64 %tz
  %g = load i32, ptr addrspace(1) %pg, align 4
  %on = icmp ne i32 %g, 0
  br i1 %on, label %go, label %done
go:
  %ix = add i32 %t, 64
  %ixz = zext i32 %ix to i64
  %px = getelementptr inbounds i32, ptr addrspace(1) %limits, i64 %ixz
  %xw = load i32, ptr addrspace(1) %px, align 4
{ops}
  %po = getelementptr inbounds i32, ptr addrspace(1) %out, i64 %tz
  store i32 %rw, ptr addrspace(1) %po, align 4
  br label %done
done:
  ret void"#,
            ops = ty.ops(call, flags)
        );
        let text = loop_kernels::module(name, &body)
            .replace("declare i32 @air.simd_sum.u.i32(i32) #1", &ty.decl(call));
        llvm_assemble_text(&text)
    }

    /// One kernel: its format, whether it is a quad's call, whether it takes the maximum, whether
    /// its call carries `nnan`, and its entry point.
    struct Kernel {
        ty: Ty,
        quad: bool,
        max: bool,
        nnan: bool,
        name: String,
        library: Library,
    }

    /// The sixteen kernels (`simd_min`, `simd_max`, `quad_min` and `quad_max`), or `None` where
    /// `llvm-as` is missing.
    fn kernels() -> Option<Vec<Kernel>> {
        let mut out = Vec::new();
        for quad in [false, true] {
            for ty in [Ty::F32, Ty::F16] {
                for max in [false, true] {
                    for nnan in [false, true] {
                        let call = match (quad, max) {
                            (false, false) => "simd_min",
                            (false, true) => "simd_max",
                            (true, false) => "quad_min",
                            (true, true) => "quad_max",
                        };
                        let name = format!(
                            "nan_{call}_{}{}",
                            ty.suffix(),
                            if nnan { "_nnan" } else { "" }
                        );
                        let flags = if nnan { "nnan " } else { "" };
                        let bitcode = match kernel(&name, ty, call, flags) {
                            Ok(bitcode) => bitcode,
                            Err(AssembleError::Missing(why)) => {
                                eprintln!("SKIPPED: {why}");
                                return None;
                            }
                            Err(error) => panic!("{name}: {error:?}"),
                        };
                        let library = Library::from_air(&bitcode).expect("the library");
                        out.push(Kernel {
                            ty,
                            quad,
                            max,
                            nnan,
                            name,
                            library,
                        });
                    }
                }
            }
        }
        Some(out)
    }

    /// One pass of a kernel over the cases.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Pass {
        /// `simd_min` or `simd_max` over [`N`] threads, two whole simdgroups, in the module of
        /// the state's tier.
        Simd,
        /// `simd_min` or `simd_max` over 48 threads, a whole simdgroup and one of 16 threads: a
        /// threadgroup that is not whole simdgroups, which runs the kernel's emulated-SIMD-group
        /// module wherever the state's own module is a subgroup tier's.
        Partial,
        /// `quad_min` or `quad_max` over [`N`] threads, sixteen quads.
        Quad,
    }

    impl Pass {
        /// The threads of the pass's threadgroup.
        fn threads(self) -> usize {
            match self {
                Pass::Partial => 48,
                Pass::Simd | Pass::Quad => N,
            }
        }

        /// The lanes one answer spans: a simdgroup's 32 or a quad's 4.
        fn width(self) -> usize {
            match self {
                Pass::Quad => 4,
                Pass::Simd | Pass::Partial => 32,
            }
        }
    }

    /// Metal's answer for group `g` of `pass` (lanes `width * g` up to the threadgroup's threads)
    /// in `case`, `None` for a NaN. For whole simdgroups it is the case's table; elsewhere the
    /// minimum or maximum of the group's active numbers, and a NaN where every active lane is NaN,
    /// which is what the M3 Max answered for every case of every pass (a quad's minimum and
    /// maximum, and a simdgroup's in a threadgroup of 48), `float` and `half`, under
    /// `MTLMathModeSafe` and `MTLMathModeFast`, as it is for every whole simdgroup's in the table.
    fn metal(case: &Case, pass: Pass, max: bool, g: usize) -> Option<f32> {
        if pass == Pass::Simd {
            return case.metal[g][usize::from(max)];
        }
        let w = pass.width();
        let numbers = (w * g..(w * g + w).min(pass.threads()))
            .filter(|&t| case.on[t])
            .map(|t| case.x[t])
            .filter(|x| !x.is_nan());
        if max {
            numbers.reduce(f32::max)
        } else {
            numbers.reduce(f32::min)
        }
    }

    /// The tier of the module a threadgroup of [`N`] threads runs on `state`: the emulated one
    /// where the state's module runs any size or [`N`] is not whole groups of its subgroup;
    /// `Quads at the device's size` for a quad-only kernel that takes its quads from the subgroup
    /// at the size the device gives (`ALLOW_VARYING_SUBGROUP_SIZE`, whole groups of the largest
    /// size); else `Direct` for whole groups of 32 lanes and `Cluster32` for 64 or 128.
    fn tier(state: &ComputePipelineState) -> &'static str {
        use ash::vk;

        let interface = &state.inner.compiled.whole.interface;
        let varying = interface
            .stage_flags
            .contains(vk::PipelineShaderStageCreateFlags::ALLOW_VARYING_SUBGROUP_SIZE);
        match interface.multiples[..] {
            [] => "Emulated",
            [m] if !(N as u32).is_multiple_of(m) => "Emulated",
            [_] if varying => "Quads at the device's size",
            [32] => "Direct",
            [64] | [128] => "Cluster32",
            ref other => panic!("whole groups of {other:?}"),
        }
    }

    /// The words `state` stores for `case` in one threadgroup of `threads` threads, of the [`N`]
    /// words a thread may store.
    fn run(
        label: &str,
        device: &Device,
        state: &ComputePipelineState,
        ty: Ty,
        case: &Case,
        threads: usize,
    ) -> Vec<u32> {
        let block = device
            .take_block(MemoryClass::Shared, 12 * N as u64)
            .expect("a Shared block");
        let limits = device
            .new_buffer(block.id, 0, 8 * N as u64, Some(0))
            .expect("the limits");
        let out = device
            .new_buffer(block.id, 8 * N as u64, 4 * N as u64, Some(0))
            .expect("the output");
        let input: Vec<u32> = (case.on.iter().map(|&on| u32::from(on)))
            .chain(case.x.iter().map(|&x| ty.word(x)))
            .collect();
        for (buffer, words) in [(&limits, input), (&out, vec![UNSET; N])] {
            let contents = buffer.contents().expect("a Shared buffer");
            for (i, w) in words.into_iter().enumerate() {
                // SAFETY: the word lies in the buffer, which is alive, and no GPU work uses it.
                unsafe { contents.as_ptr().cast::<u32>().add(i).write_unaligned(w) };
            }
        }
        let queue = device.new_command_queue(4).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let mut encoder = command_buffer
            .compute_command_encoder(DispatchType::Serial)
            .expect("an encoder");
        encoder.set_compute_pipeline_state(state).expect("a state");
        encoder.set_buffer(Some(&limits), 0, 0).expect("a buffer");
        encoder.set_buffer(Some(&out), 0, 1).expect("a buffer");
        encoder
            .dispatch_threadgroups([1, 1, 1], [threads as u32, 1, 1])
            .unwrap_or_else(|error| panic!("{label}: {error}"));
        encoder.end_encoding();
        command_buffer.commit().expect("a commit");
        finished(label, &command_buffer);
        assert_eq!(command_buffer.error(), None, "{label}");
        let contents = out.contents().expect("a Shared buffer");
        (0..N)
            // SAFETY: the word lies in the buffer, which is alive, and its work completed.
            .map(|i| unsafe { contents.as_ptr().cast::<u32>().add(i).read_unaligned() })
            .collect()
    }

    /// What is wrong in `got`, `kernel`'s words for `case` in `pass`, against Metal's answers: one
    /// line a thread. A thread past the pass's threads stores nothing. `nans_native`: the
    /// pipeline records `PrecisionNote::DeviceSignedZeroInfNan`.
    fn wrong(
        kernel: &Kernel,
        case: &Case,
        pass: Pass,
        got: &[u32],
        nans_native: bool,
    ) -> Vec<String> {
        let ty = kernel.ty;
        let (w, threads) = (pass.width(), pass.threads());
        let mut out = Vec::new();
        for (t, &w) in got.iter().enumerate().skip(threads) {
            if w != UNSET {
                out.push(format!(
                    "{} {} ({pass:?}): thread {t}, past the threads: {w:#010x}",
                    kernel.name, case.name
                ));
            }
        }
        for g in 0..threads.div_ceil(w) {
            let lanes = w * g..(w * g + w).min(threads);
            let active: Vec<f32> = lanes
                .clone()
                .filter(|&t| case.on[t])
                .map(|t| case.x[t])
                .collect();
            let nans = active.iter().filter(|x| x.is_nan()).count();
            // A NaN operand: undefined in MSL under fast math, or a NaN test the device's own.
            if (kernel.nnan || nans_native) && nans > 0 {
                continue;
            }
            let both_zeros = [0.0f32, -0.0].iter().all(|z| {
                active
                    .iter()
                    .any(|x| *x == 0.0 && x.is_sign_negative() == z.is_sign_negative())
            });
            let metal = metal(case, pass, kernel.max, g);
            for t in lanes {
                let w = got[t];
                let ok = match (case.on[t], metal) {
                    (false, _) => w == UNSET,
                    (true, None) => ty.is_nan(w),
                    (true, Some(v)) if v == 0.0 && both_zeros => {
                        w == ty.word(0.0) || w == ty.word(-0.0)
                    }
                    (true, Some(v)) => w == ty.word(v),
                };
                if !ok {
                    let want = match (case.on[t], metal) {
                        (false, _) => "nothing".to_string(),
                        (true, None) => "a NaN".to_string(),
                        (true, Some(v)) => format!("{v} ({:#x})", ty.word(v)),
                    };
                    out.push(format!(
                        "{} {} ({pass:?}): thread {t}: {w:#010x}, Metal {want}",
                        kernel.name, case.name
                    ));
                }
            }
        }
        out
    }

    /// What one pass found on a device: the tiers its states ran, how many of its dispatches ran
    /// an emulated-SIMD-group module, and the wrong words for `float` and `half`.
    #[derive(Default)]
    struct Found {
        tiers: Vec<&'static str>,
        emulated: u64,
        f32_wrong: Vec<String>,
        f16_wrong: Vec<String>,
    }

    /// Every device answers Metal's NaN or Metal's number for each case, at its own tier, for a
    /// simdgroup's minimum and maximum over whole simdgroups and over a partial one (the
    /// emulated-SIMD-group module), and for a quad's.
    #[test]
    fn every_device_answers_metals_nan_or_number_for_a_float_simd_min_or_max() {
        let Some(kernels) = kernels() else {
            return;
        };
        let cases = cases();
        each_device(Label::SimdNanMinMax, |name, _, device| {
            let mut found: [Found; 3] = Default::default();
            let mut f16_refused = None;
            for kernel in &kernels {
                let function = kernel.library.function(&kernel.name).expect("the kernel");
                let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                    FunctionDescriptor::new(function),
                ));
                let state = match device
                    .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers)
                {
                    Ok(state) => state,
                    Err(Error::Unsupported(gap)) if kernel.ty == Ty::F16 => {
                        f16_refused = Some(format!("{}: {gap:?}", kernel.name));
                        continue;
                    }
                    Err(error) => panic!("{name} {}: {error}", kernel.name),
                };
                let notes = state.precision_notes();
                let nans_native = notes.contains(&PrecisionNote::DeviceSignedZeroInfNan);
                if nans_native {
                    println!(
                        "{name} {}: DeviceSignedZeroInfNan: only groups without a NaN operand \
                         compared",
                        kernel.name
                    );
                }
                let passes: &[(usize, Pass)] = if kernel.quad {
                    &[(2, Pass::Quad)]
                } else {
                    &[(0, Pass::Simd), (1, Pass::Partial)]
                };
                for &(i, pass) in passes {
                    let f = &mut found[i];
                    f.tiers.push(tier(&state));
                    for case in &cases {
                        let label = format!("{name} {} {} ({pass:?})", kernel.name, case.name);
                        let emulated = || device.counters().metrics().emulated_simdgroup_dispatches;
                        let before = emulated();
                        let got = run(&label, &device, &state, kernel.ty, case, pass.threads());
                        let ran = emulated() - before;
                        f.emulated += ran;
                        // A partial simdgroup runs the emulated-SIMD-group module wherever the
                        // state's own is a subgroup tier's.
                        if pass == Pass::Partial && tier(&state) != "Emulated" {
                            assert_eq!(ran, 1, "{label}: the emulated module's dispatches");
                        }
                        let wrong = wrong(kernel, case, pass, &got, nans_native);
                        match kernel.ty {
                            Ty::F32 => f.f32_wrong.extend(wrong),
                            Ty::F16 => f.f16_wrong.extend(wrong),
                        }
                    }
                }
            }
            let count = |wrong: &[String]| match wrong.len() {
                0 => "ok".to_string(),
                n => format!("{n} wrong"),
            };
            for (word, f) in ["NANCARD", "NANEMU", "NANQUAD"].iter().zip(&mut found) {
                f.tiers.dedup();
                let f16 = match &f16_refused {
                    Some(_) => "skipped".to_string(),
                    None => count(&f.f16_wrong),
                };
                let emulated = match *word {
                    "NANCARD" => String::new(),
                    _ => format!(" emulated dispatches {}", f.emulated),
                };
                println!(
                    "{word} {name} tier {}{emulated} f32 {} f16 {f16}",
                    f.tiers.join("/"),
                    count(&f.f32_wrong)
                );
            }
            if let Some(refusal) = f16_refused {
                println!("{name}: the half kernels are refused: {refusal}");
            }
            for f in &found {
                assert!(
                    f.f32_wrong.is_empty() && f.f16_wrong.is_empty(),
                    "{name}: words differ from Metal's: {:#?} {:#?}",
                    f.f32_wrong,
                    f.f16_wrong
                );
            }
        });
    }
}
