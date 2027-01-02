//! A device's first compile of a shader is the runtime's own kernel, made alone before any of its
//! pipelines (`crate::first_compile`), and no creation but a kernel's past the stage bound asks the
//! driver to fail where it would compile.
//!
//! The rule is held without a device. Under a device cfg, on every device of the cfg's kind: while
//! such a compile runs, no device's kernel is made, and the waits are counted; from its end on, a
//! creation held open keeps no other from its end; each device of a process makes its own, on a new
//! instance and beside a living device; and a kernel the driver's own disk cache holds is made twice
//! at a device's start, both `VkPipeline`s living, where the device's pipeline cache holds it not.

use crate::counters::Counters;
use crate::first_compile::{First, UNIQUE, WORDS};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
use std::sync::Barrier;
use std::time::Duration;

/// Of threads that each create at once on two devices, one a device makes the device's first
/// compile, which has ended before any of the device's passes and never runs beside the other's,
/// and each that waited is counted; a later creation neither makes one nor waits.
#[test]
fn a_device_s_first_compile_is_made_once_and_alone_before_any_creation() {
    const THREADS: usize = 8;
    let (firsts, counters, gate) = (
        [First::default(), First::default()],
        Counters::new(),
        Barrier::new(THREADS),
    );
    let (compiles, ended) = (
        [const { AtomicUsize::new(0) }; 2],
        [const { AtomicBool::new(false) }; 2],
    );
    let running = AtomicUsize::new(0);
    let compile = |device: usize| {
        assert_eq!(
            running.fetch_add(1, SeqCst),
            0,
            "two first compiles at once"
        );
        compiles[device].fetch_add(1, SeqCst);
        std::thread::sleep(Duration::from_millis(20));
        ended[device].store(true, SeqCst);
        running.fetch_sub(1, SeqCst);
        true
    };
    std::thread::scope(|scope| {
        for thread in 0..THREADS {
            let (firsts, counters, gate) = (&firsts, &counters, &gate);
            let (compile, ended) = (&compile, &ended);
            scope.spawn(move || {
                let device = thread % 2;
                gate.wait();
                firsts[device].before(counters, || compile(device));
                let ended = ended[device].load(SeqCst);
                assert!(ended, "a creation beside its device's first compile");
            });
        }
    });
    let made = || compiles.each_ref().map(|made| made.load(SeqCst));
    assert_eq!(made(), [1, 1], "the first compiles");
    let metrics = counters.metrics();
    let (waits, longest) = (
        metrics.pipeline_cache_lock_waits,
        metrics.pipeline_cache_lock_wait_max_nanos,
    );
    assert!(waits >= 1, "the waits for it: {waits}");
    assert!(longest >= 20_000_000, "the longest: {longest} ns");
    firsts[0].before(&counters, || compile(0));
    assert_eq!(made(), [1, 1], "a later creation");
    assert_eq!(counters.metrics().pipeline_cache_lock_waits, waits);
}

/// A first compile that failed opens nothing: the next creation makes one, and none waits for it.
#[test]
fn a_creation_after_a_failed_first_compile_makes_another() {
    let (first, counters) = (First::default(), Counters::new());
    let compiles = [false, false, true, true].map(|made| {
        let mut compiled = false;
        first.before(&counters, || {
            compiled = true;
            made
        });
        compiled
    });
    assert_eq!(compiles, [true, true, true, false]);
}

/// Every call that makes a pipeline is in a closure of `made_through_cache` or
/// `created_through_cache`, whose one way to run it is `timed_creation`, which the device's first
/// compile comes before: links of libraries and libraries without a shader too. Two calls are not:
/// the first compile's own, and the stage helper's, which makes its pipelines on one thread of a
/// process of its own (`stage::compile_through`).
#[test]
fn every_creation_waits_for_its_device_s_first_compile() {
    let (mut gates, mut bare) = (Vec::new(), Vec::new());
    for (file, text) in crate::tests::product_sources() {
        let count = |found: &dyn Fn(&str) -> bool| {
            let code = (text.lines()).filter(|line| !line.trim_start().starts_with("//"));
            code.filter(|line| found(line)).count()
        };
        let creates = count(&|line| {
            line.contains(".create_compute_pipelines(")
                || line.contains(".create_graphics_pipelines(")
        });
        let behind =
            count(&|line| line.contains("_through_cache(") && line.contains("|cache, feedback|"));
        if creates != behind {
            bare.push((file.clone(), creates, behind));
        }
        if count(&|line| line.contains("first_compile::before(")) > 0 {
            gates.push(file);
        }
    }
    assert_eq!(gates, ["pipeline.rs"]);
    let two = ["first_compile.rs", "stage.rs"].map(|file| (file.to_owned(), 1, 0));
    assert_eq!(bare, two);
}

/// The kernel's words hold the constant each process replaces once, as a constant's literal.
#[test]
fn the_first_compile_s_kernel_holds_its_constant_once() {
    let at: Vec<usize> = (0..WORDS.len()).filter(|&at| WORDS[at] == UNIQUE).collect();
    let [at] = at[..] else {
        panic!("the constant at {at:?}");
    };
    // `OpConstant`, four words long: its type, its result and its literal.
    assert_eq!(WORDS[at - 3], 4 << 16 | 43);
}

/// `VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT` is in one create alone, of a kernel
/// past the stage bound (`crate::stage::made`).
#[test]
fn one_create_alone_asks_to_fail_where_it_would_compile() {
    let asks: Vec<(String, usize)> = (crate::tests::product_sources().into_iter())
        .map(|(file, text)| {
            let code = (text.lines()).filter(|line| !line.trim_start().starts_with("//"));
            let asks = code.filter(|line| line.contains("FAIL_ON_PIPELINE_COMPILE_REQUIRED"));
            (file, asks.count())
        })
        .filter(|&(_, asks)| asks > 0)
        .collect();
    assert_eq!(asks, [("pipeline.rs".to_owned(), 1)]);
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::cache::{creation, Key};
    use crate::counters::OWN;
    use crate::first_compile::hold;
    use crate::pipeline::created_through_cache;
    use crate::tests::command::on_device::within;
    use crate::tests::devices_of_the_cfgs_kind;
    use crate::{
        ComputePipelineDescriptor, ComputePipelineState, Device, DeviceOptions, FunctionDescriptor,
        Gauges, Library, PipelinePart, StageSource,
    };
    use ash::vk;
    use std::sync::atomic::{AtomicU32, Ordering::SeqCst};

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
        named("unique_kernel", constant())
    }

    /// A constant no earlier run had.
    fn constant() -> i32 {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let now = std::time::UNIX_EPOCH.elapsed().expect("a time after 1970");
        let constant = (now.as_micros() as u32)
            .wrapping_mul(64)
            .wrapping_add(NEXT.fetch_add(1, SeqCst));
        (constant | 1) as i32
    }

    /// [`KERNEL`] named `name`, with `constant`.
    fn named(name: &str, constant: i32) -> ComputePipelineDescriptor {
        let text =
            (KERNEL.replace("$UNIQUE", &constant.to_string())).replace("unique_kernel", name);
        let library = Library::from_air(&metal2vulkan_devtools::llvm_assemble_text(&text))
            .expect("the library");
        let function = library.function(name).expect("the kernel");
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
    fn no_pipeline_is_made_beside_a_device_s_first_compile() {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let open = || {
                Device::new(physical, DeviceOptions::default())
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            let devices = [open(), open()];
            let counters = devices.each_ref().map(Device::counters);
            let read = || counters.each_ref().map(|counters| counters.metrics());
            let first = hold(&devices.each_ref().map(|device| &**device.core()));
            let before = read();
            let during = std::thread::scope(|scope| {
                let creations = devices
                    .each_ref()
                    .map(|device| scope.spawn(move || drop(made(name, device, &unique()))));
                // Until each device's creation has begun, however late its thread runs. One that ends
                // meanwhile went past the first compile.
                while !(devices.iter()).all(|device| device.core().caches.creating() > 0)
                    && !(creations.iter()).any(|creation| creation.is_finished())
                {
                    std::thread::yield_now();
                }
                let during = read();
                drop(first);
                during
            });
            let after = read();
            for at in 0..2 {
                let made = [&before, &during, &after].map(|metrics| metrics[at].pipelines_created);
                assert_eq!(
                    made,
                    [made[0], made[0], made[0] + 1],
                    "{name}: device {at}'s pipelines before the first compile, during and after"
                );
            }
            // Each device's creation makes its device's.
            for at in 0..2 {
                let waits = [&before, &after].map(|metrics| metrics[at].pipeline_cache_lock_waits);
                assert!(waits[1] > waits[0], "{name}: device {at}'s wait counted");
            }
            let [device, other] = &devices;
            // A creation that finds no compile ended makes one, and its time is the wait counted:
            // with nothing else the devices make beside it, such as their blocks of memory.
            devices
                .iter()
                .for_each(crate::tests::blit::on_device::settled);
            // A cache look after the earlier creation can add a second wait to the same
            // counter. Hold the cache shared before measuring so only the first compile waits.
            let open = creation(device.core(), None);
            drop(hold(&[device.core()]));
            let before = counters[0].metrics();
            drop(made(name, device, &unique()));
            let after = counters[0].metrics();
            let waits = after.pipeline_cache_lock_waits - before.pipeline_cache_lock_waits;
            assert_eq!(waits, 1, "{name}: the first compile is one wait");
            println!(
                "{name}: the first compile took {} ns",
                after.pipeline_cache_lock_wait_nanos - before.pipeline_cache_lock_wait_nanos
            );
            // It has ended: a creation held open keeps no other from its end.
            let before = counters[0].metrics();
            drop(made(name, device, &unique()));
            let after = counters[0].metrics();
            assert_eq!(after.pipelines_created, before.pipelines_created + 1);
            drop(open);
            drop(made(name, other, &unique()));
            drop(devices);
            within("the teardown", || {
                (counters.iter()).all(|counters| counters.gauges() == Gauges::default())
            });
        }
    }

    /// The loader unloads the driver with the last `VkInstance`, and what the driver set up goes
    /// with it: a device of a process's second instance makes a first compile of its own, and so
    /// does one beside a living device.
    #[test]
    fn each_device_of_a_process_makes_a_first_compile() {
        for round in 0..2 {
            let instance = crate::tests::validation::instance(&[]);
            let devices = devices_of_the_cfgs_kind(&instance);
            assert!(!devices.is_empty(), "no device of this cfg's kind");
            for (name, physical) in &devices {
                let living = [0, 1].map(|at| {
                    let device = Device::new(physical, DeviceOptions::default())
                        .unwrap_or_else(|error| panic!("{name}: {error}"));
                    let waits = || device.counters().metrics().pipeline_cache_lock_waits;
                    crate::tests::blit::on_device::settled(&device);
                    let before = waits();
                    drop(made(name, &device, &unique()));
                    let first = waits() - before;
                    assert_eq!(first, 1, "{name}: instance {round}, device {at}");
                    device
                });
                drop(living);
            }
        }
    }

    /// A link of libraries, whose create names no key, and a library that takes no shader wait for
    /// the device's first compile as any other creation: each is asked here as a device's first,
    /// and makes nothing.
    #[test]
    fn a_link_and_a_library_without_a_shader_wait_for_the_first_compile() {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let stageless = Key::of(&[1, 2, 3]).silent(true);
            for (what, key) in [("a link", None), ("no shader", Some(stageless))] {
                let device = Device::new(physical, DeviceOptions::default())
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
                crate::tests::blit::on_device::settled(&device);
                let waits = || device.counters().metrics().pipeline_cache_lock_waits;
                let before = waits();
                let core = device.core();
                let of = (&OWN, PipelinePart::Library);
                let made = created_through_cache(core, of, key, "none", |_, _| {
                    assert_eq!(waits(), before + 1, "{name}: {what}: its wait has ended");
                    Err((Vec::new(), vk::Result::ERROR_UNKNOWN))
                });
                assert!(made.is_err(), "{name}: {what}");
            }
        }
    }

    /// Two functions of one body are two contents of the same words. The driver's own disk cache,
    /// where it keeps one, holds them once another device has made one; a fresh device's pipeline
    /// cache does not. Its two `VkPipeline`s, the first a living one as the second is made, are the
    /// device's first: in a create that asks to fail where it would compile, Intel's Windows driver
    /// (101.2140) reads address 0 for the second.
    #[test]
    fn two_living_pipelines_of_the_same_words_are_made_at_a_device_s_start() {
        let instance = crate::tests::validation::instance(&[]);
        let devices = devices_of_the_cfgs_kind(&instance);
        assert!(!devices.is_empty(), "no device of this cfg's kind");
        for (name, physical) in &devices {
            let open = || {
                Device::new(physical, DeviceOptions::default())
                    .unwrap_or_else(|error| panic!("{name}: {error}"))
            };
            let constant = constant();
            let kernels = ["one_kernel", "two_kernel"].map(|name| named(name, constant));
            let earlier = open();
            drop(made(name, &earlier, &kernels[0]));
            drop(earlier);
            let device = open();
            let before = device.counters().metrics();
            let states = kernels.each_ref().map(|kernel| made(name, &device, kernel));
            let words = (states.each_ref()).map(|state| state.inner.compiled.whole.words());
            assert_eq!(words[0], words[1], "{name}: the two contents' words");
            let after = device.counters().metrics();
            let made = after.pipelines_created - before.pipelines_created;
            assert_eq!(made, 2, "{name}: a content each");
            println!(
                "{name}: two pipelines of the same words, {} answered from the pipeline cache",
                after.pipeline_cache_hits - before.pipeline_cache_hits
            );
        }
    }
}
