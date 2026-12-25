//! The process's first compile of a pipeline runs alone (`crate::cache::First`). Until one has
//! ended, a creation asks the driver to fail where it would compile: one a cache answers is made at
//! once and opens nothing, and one that would compile is called again, the first of those alone.
//! From then on a creation is one call, beside any other.
//!
//! The rule is held without a device. Under a device cfg, on every device of the cfg's kind, of a
//! kernel whose stored constant is new in each run, so no cache holds it: while the process's first
//! compile runs, on that device or on another, the kernel's pipeline is not made, and its wait is
//! counted; a pipeline the device's pipeline cache answers is made meanwhile; and once a compile has
//! ended, a creation held open keeps no other from its end.

use crate::cache::First;
use crate::counters::Counters;
use ash::vk::PipelineCreateFlags as Flags;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::sync::{Barrier, Mutex};
use std::time::Duration;

/// Each call a creation through `first` makes, of a pipeline a cache holds or not: whether it asks
/// the driver to fail where it would compile.
fn calls(first: &First, held: bool) -> Vec<bool> {
    let mut calls = Vec::new();
    let create = |flags: Flags| {
        calls.push(flags == Flags::FAIL_ON_PIPELINE_COMPILE_REQUIRED);
        held || flags.is_empty()
    };
    assert!(
        first.create(&Counters::new(), create, |&made| !made),
        "made"
    );
    calls
}

/// Creations that caches answer leave the first compile still to come, however many end; after one
/// that compiled, none asks.
#[test]
fn a_creation_a_cache_answers_is_not_the_first_compile() {
    let first = First::new();
    assert_eq!(calls(&first, true), [true], "a cache's answer");
    assert_eq!(calls(&first, true), [true], "a second one");
    assert_eq!(calls(&first, false), [true, false], "a compile");
    assert_eq!(calls(&first, false), [false], "a later compile");
    assert_eq!(calls(&first, true), [false], "a later answer");
}

/// Of threads that each create at once after a cache answered one creation, the first to compile has
/// ended before another compiles, and those that wait for it are counted.
#[test]
fn the_first_compile_is_alone_after_a_cache_s_answer() {
    const THREADS: usize = 8;
    let (first, counters, gate) = (First::new(), Counters::new(), Barrier::new(THREADS));
    let (inside, most_beside_the_first) = (AtomicUsize::new(0), Mutex::new(None));
    calls(&first, true);
    std::thread::scope(|scope| {
        for _ in 0..THREADS {
            scope.spawn(|| {
                gate.wait();
                let create = |flags: Flags| {
                    if !flags.is_empty() {
                        return false;
                    }
                    inside.fetch_add(1, SeqCst);
                    std::thread::sleep(Duration::from_millis(20));
                    let mut most = most_beside_the_first.lock().expect("no panic");
                    most.get_or_insert(inside.load(SeqCst));
                    inside.fetch_sub(1, SeqCst);
                    true
                };
                assert!(first.create(&counters, create, |&made| !made));
            });
        }
    });
    let most = *most_beside_the_first.lock().expect("no panic");
    assert_eq!(most, Some(1), "compiles running as the first ended");
    let waits = counters.metrics().pipeline_cache_lock_waits;
    assert!(waits >= 1, "the waits for it: {waits}");
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::cache::{creation, hold_the_first_compile};
    use crate::tests::command::on_device::within;
    use crate::tests::devices_of_the_cfgs_kind;
    use crate::{
        ComputePipelineDescriptor, ComputePipelineState, Device, DeviceOptions, FunctionDescriptor,
        Gauges, Library, StageSource,
    };
    use std::sync::atomic::{AtomicU32, Ordering::SeqCst};
    use std::time::Duration;

    /// A kernel whose thread `t` stores `t` times `$UNIQUE` at word `t` of its buffer.
    const KERNEL: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define void @unique_kernel(ptr addrspace(1) %out, i32 %t) {
  %x = mul i32 %t, $UNIQUE
  %o = getelementptr inbounds i32, ptr addrspace(1) %out, i32 %t
  store i32 %x, ptr addrspace(1) %o, align 4
  ret void
}

!air.kernel = !{!0}
!air.version = !{!20}
!air.language_version = !{!21}

!0 = !{ptr @unique_kernel, !1, !2}
!1 = !{}
!2 = !{!3, !4}
!3 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!4 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"t"}
!20 = !{i32 2, i32 8, i32 0}
!21 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

    /// [`KERNEL`] with a constant no earlier run had.
    fn unique() -> ComputePipelineDescriptor {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let now = std::time::UNIX_EPOCH.elapsed().expect("a time after 1970");
        let constant = (now.as_micros() as u32)
            .wrapping_mul(64)
            .wrapping_add(NEXT.fetch_add(1, SeqCst));
        // An odd number, as `i32` prints it.
        let text = KERNEL.replace("$UNIQUE", &((constant | 1) as i32).to_string());
        let library = Library::from_air(&metal2vulkan_devtools::llvm_assemble_text(&text))
            .expect("the library");
        let function = library.function("unique_kernel").expect("the kernel");
        ComputePipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(function)))
    }

    /// `kernel`'s state on `device`, its pipeline made.
    fn made(
        name: &str,
        device: &Device,
        kernel: &ComputePipelineDescriptor,
    ) -> ComputePipelineState {
        let state = (device
            .new_compute_pipeline_state(kernel, crate::tests::no_constexpr_samplers))
        .unwrap_or_else(|error| panic!("{name}: {error}"));
        (state.finish_pipeline()).unwrap_or_else(|error| panic!("{name}: finished: {error}"));
        state
    }

    #[test]
    fn no_pipeline_is_compiled_beside_the_process_s_first() {
        /// How long the first compile runs while another waits.
        const HELD: Duration = Duration::from_millis(100);
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let open = || {
                Device::new(physical, DeviceOptions::default())
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            let (device, other) = (open(), open());
            let counters = device.counters();
            let held = unique();
            drop(made(name, &device, &held));
            for (at, on) in [("its device", &device), ("another device", &other)] {
                let first = hold_the_first_compile(&on.counters());
                let before = counters.metrics();
                let kernel = unique();
                let (state, during) = std::thread::scope(|scope| {
                    let making = scope.spawn(|| made(name, &device, &kernel));
                    std::thread::sleep(HELD);
                    let during = counters.metrics().pipelines_created;
                    drop(first);
                    (making.join().expect("the kernel's pipeline"), during)
                });
                let after = counters.metrics();
                assert_eq!(
                    during, before.pipelines_created,
                    "{name}: a pipeline compiled beside the process's first compile, on {at}"
                );
                assert_eq!(after.pipelines_created, during + 1, "{name}: then made");
                let waited =
                    after.pipeline_cache_lock_wait_nanos - before.pipeline_cache_lock_wait_nanos;
                assert!(waited > 0, "{name}: its wait counted, on {at}");
                println!("{name}: a compile waited {waited} ns for the first, on {at}");
                drop(state);
            }
            answered_meanwhile(name, &device, &held);
            // A compile has ended: a creation held open keeps no other from its end.
            let open = creation(device.core(), None);
            let before = counters.metrics().pipelines_created;
            drop(made(name, &device, &unique()));
            assert_eq!(counters.metrics().pipelines_created, before + 1, "{name}");
            drop(open);
            drop((device, other));
            within("the teardown", || counters.gauges() == Gauges::default());
        }
    }

    /// While the process's first compile runs, the pipeline of `held`, which `device` made once and
    /// dropped, is made where the pipeline cache answers it.
    fn answered_meanwhile(name: &str, device: &Device, held: &ComputePipelineDescriptor) {
        let counters = device.counters();
        let first = hold_the_first_compile(&counters);
        let before = counters.metrics();
        let answered = std::thread::scope(|scope| {
            let making = scope.spawn(|| drop(made(name, device, held)));
            let deadline = std::time::Instant::now() + Duration::from_secs(1);
            while !making.is_finished() && std::time::Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(1));
            }
            let answered = making.is_finished();
            drop(first);
            making.join().expect("the kernel's pipeline");
            answered
        });
        let hits = counters.metrics().pipeline_cache_hits - before.pipeline_cache_hits;
        assert!(
            answered || hits == 0,
            "{name}: a pipeline the cache answered waited for the first compile"
        );
        println!(
            "{name}: made beside the first compile: {answered}, answered from the cache: {hits}"
        );
    }
}
