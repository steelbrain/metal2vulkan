//! Metal's float and half `simd_min` and `simd_max` over simdgroups whose active lanes hold only
//! NaNs, NaNs beside numbers, or only numbers, under a device cfg on every device of the cfg's
//! kind. Each kernel (inline AIR text, assembled by `llvm-as`) reads a gate and a value per
//! thread and, where the gate is set, stores the simdgroup minimum or maximum of the value, over
//! one threadgroup of 64 threads (two simdgroups), for `float` and `half`, each call with and
//! without `nnan`. Lanes whose gate is clear hold numbers beside the active ones and must not
//! count.
//!
//! The expected answers are Metal's: the same cases in MSL, run on an Apple M3 Max under macOS
//! 27.0.1 with `MTLMathModeSafe` and with `MTLMathModeFast`, answer a NaN in every active lane of
//! a simdgroup whose active lanes all hold a NaN, else the minimum or maximum of the active lanes'
//! numbers, and nothing in a lane whose gate is clear. Only what Metal documents and the
//! translation promises is compared (`PrecisionNote::NativeMinMax`): whether a result is a NaN or
//! a number, and the number's value. A NaN's bits are not compared, and a zero result where both
//! signs of zero are among the operands may be either. A call carrying `nnan` whose active lanes
//! all hold a NaN is undefined in MSL (fast math), so nothing is compared for that simdgroup.
//! Where a pipeline records `PrecisionNote::DeviceSignedZeroInfNan`, NaN tests are the device's,
//! so only simdgroups without a NaN operand are compared there.
//!
//! Each device prints `NANCARD <device> tier <tier> f32 <ok|n wrong> f16 <ok|n wrong|skipped>`,
//! the tier that of the module the dispatches ran. A `half` is held in an `f32` across lanes on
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
        let nan = f32::NAN;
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

    /// One kernel: its format, whether it takes the maximum, whether its call carries `nnan`, and
    /// its entry point.
    struct Kernel {
        ty: Ty,
        max: bool,
        nnan: bool,
        name: String,
        library: Library,
    }

    /// The eight kernels, or `None` where `llvm-as` is missing.
    fn kernels() -> Option<Vec<Kernel>> {
        let mut out = Vec::new();
        for ty in [Ty::F32, Ty::F16] {
            for max in [false, true] {
                for nnan in [false, true] {
                    let call = if max { "simd_max" } else { "simd_min" };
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
                        max,
                        nnan,
                        name,
                        library,
                    });
                }
            }
        }
        Some(out)
    }

    /// The tier of the module a threadgroup of [`N`] threads runs on `state`: the emulated one
    /// where the state's module runs any size or [`N`] is not whole groups of its subgroup, else
    /// `Direct` for whole groups of 32 lanes and `Cluster32` for 64 or 128.
    fn tier(state: &ComputePipelineState) -> &'static str {
        match state.inner.compiled.whole.interface.multiples[..] {
            [] => "Emulated",
            [m] if N as u32 % m != 0 => "Emulated",
            [32] => "Direct",
            [64] | [128] => "Cluster32",
            ref other => panic!("whole groups of {other:?}"),
        }
    }

    /// The words `state` stores for `case` in one threadgroup of [`N`] threads.
    fn run(
        label: &str,
        device: &Device,
        state: &ComputePipelineState,
        ty: Ty,
        case: &Case,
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
            .dispatch_threadgroups([1, 1, 1], [N as u32, 1, 1])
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

    /// What is wrong in `got`, `kernel`'s words for `case`, against Metal's answers: one line a
    /// thread. `nans_native`: the pipeline records `PrecisionNote::DeviceSignedZeroInfNan`.
    fn wrong(kernel: &Kernel, case: &Case, got: &[u32], nans_native: bool) -> Vec<String> {
        let ty = kernel.ty;
        let mut out = Vec::new();
        for sg in 0..N / 32 {
            let lanes = 32 * sg..32 * sg + 32;
            let active: Vec<f32> = lanes
                .clone()
                .filter(|&t| case.on[t])
                .map(|t| case.x[t])
                .collect();
            let nans = active.iter().filter(|x| x.is_nan()).count();
            // Undefined in MSL under fast math, or a NaN test the device's own.
            if (kernel.nnan && nans == active.len()) || (nans_native && nans > 0) {
                continue;
            }
            let both_zeros = [0.0f32, -0.0].iter().all(|z| {
                active
                    .iter()
                    .any(|x| *x == 0.0 && x.is_sign_negative() == z.is_sign_negative())
            });
            let metal = case.metal[sg][usize::from(kernel.max)];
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
                        "{} {}: thread {t}: {w:#010x}, Metal {want}",
                        kernel.name, case.name
                    ));
                }
            }
        }
        out
    }

    /// Every device answers Metal's NaN or Metal's number for each case, at its own tier.
    #[test]
    fn every_device_answers_metals_nan_or_number_for_a_float_simd_min_or_max() {
        let Some(kernels) = kernels() else {
            return;
        };
        let cases = cases();
        each_device(Label::SimdNanMinMax, |name, _, device| {
            let mut tiers = Vec::new();
            let (mut f32_wrong, mut f16_wrong) = (Vec::new(), Vec::new());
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
                tiers.push(tier(&state));
                let notes = state.precision_notes();
                let nans_native = notes.contains(&PrecisionNote::DeviceSignedZeroInfNan);
                if nans_native {
                    println!(
                        "{name} {}: DeviceSignedZeroInfNan: only simdgroups without a NaN \
                         operand compared",
                        kernel.name
                    );
                }
                for case in &cases {
                    let label = format!("{name} {} {}", kernel.name, case.name);
                    let got = run(&label, &device, &state, kernel.ty, case);
                    let wrong = wrong(kernel, case, &got, nans_native);
                    match kernel.ty {
                        Ty::F32 => f32_wrong.extend(wrong),
                        Ty::F16 => f16_wrong.extend(wrong),
                    }
                }
            }
            tiers.dedup();
            let count = |wrong: &[String]| match wrong.len() {
                0 => "ok".to_string(),
                n => format!("{n} wrong"),
            };
            let f16 = match &f16_refused {
                Some(_) => "skipped".to_string(),
                None => count(&f16_wrong),
            };
            println!(
                "NANCARD {name} tier {} f32 {} f16 {f16}",
                tiers.join("/"),
                count(&f32_wrong)
            );
            if let Some(refusal) = f16_refused {
                println!("{name}: the half kernels are refused: {refusal}");
            }
            assert!(
                f32_wrong.is_empty() && f16_wrong.is_empty(),
                "{name}: words differ from Metal's: {f32_wrong:#?} {f16_wrong:#?}"
            );
        });
    }
}
