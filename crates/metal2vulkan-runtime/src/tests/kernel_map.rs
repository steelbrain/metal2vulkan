//! The device's compiled kernels by content (`kernel_map`).
//!
//! - Under a device cfg, on every device of the cfg's kind: two states of one content share one
//!   translation, one shader module and one `VkPipeline` per variant, for a kernel that tiles its
//!   grid and for one that observes its threadgroups, and a make whose equal landed in the map
//!   first is dropped and counted; states of other constant values, or of
//!   other linked functions, do not share, nor does the state of a function share with that of the
//!   function the consumer compiled; filled past a cap of 2, the map holds 2, a forgotten
//!   kernel lives while a state holds it and goes once that state does, and a content forgotten
//!   compiles again; the idle trim forgets the contents no state holds, keeps one a state holds,
//!   which a later state of it shares, and forgets that one once its states are gone; every gauge
//!   reads 0 once the device is gone.

use crate::counters::Counters;
use crate::kernel_map::{Handles, Kinds, Lru};
use crate::program::{Lives, Program};
use std::time::{Duration, Instant};

/// The map filled past its cap: the least recently used goes first, a lookup is a use, and a key
/// kept twice keeps the first value and lets the second go.
#[test]
fn the_map_holds_its_cap_and_forgets_the_least_recently_used() {
    let mut map: Lru<u32, &str> = Lru::new(3);
    for (key, value) in [(1, "one"), (2, "two"), (3, "three")] {
        assert_eq!(map.keep(key, value, ()), (value, None));
    }
    assert_eq!(map.get(&1, ()), Some("one"));
    // 2 is now the least recently used.
    assert_eq!(map.keep(4, "four", ()), ("four", Some("two")));
    assert_eq!(map.len(), 3);
    assert_eq!(map.get(&2, ()), None);
    assert_eq!(
        map.keep(1, "uno", ()),
        ("one", Some("uno")),
        "the entry held stays"
    );
    // 3 is now the least recently used, then 4.
    assert_eq!(map.keep(5, "five", ()), ("five", Some("three")));
    assert_eq!(map.keep(6, "six", ()), ("six", Some("four")));
    assert_eq!(map.len(), 3);
    for (key, value) in [(1, "one"), (5, "five"), (6, "six")] {
        assert_eq!(map.get(&key, ()), Some(value));
    }
    for key in 7..100 {
        map.keep(key, "more", ());
    }
    assert_eq!(map.len(), 3);
    assert_eq!(map.clear().len(), 3);
    assert_eq!(map.len(), 0);
}

/// Functions that reach nothing through a handle are asked for the map of the border a sampler of
/// theirs reads past the edge of an extended-range texture at a slot, and for nothing else, while
/// one of each kind lives that asks a content of those that do: so none of those is a reason to
/// refuse a draw of a state that is not lowered again.
#[test]
fn a_border_at_a_slot_asks_for_nothing_a_handle_would() {
    let counters = Counters::new();
    let program = Program::everyone();
    for kind in [
        Lives::Chroma,
        Lives::TwoPlane,
        Lives::SrgbPlane,
        Lives::XrSrgb,
        Lives::Coded,
        Lives::ExtendedPlane,
        Lives::R10X6,
        Lives::Rg10X12,
        Lives::SwizzledBuffer,
        Lives::BorderSampler,
    ] {
        program.rise(&counters, kind);
    }
    let none = Handles {
        reads: false,
        writes: false,
        texels: false,
        samplers: false,
        border: true,
    };
    for (aliased, border) in [(false, false), (false, true), (true, false), (true, true)] {
        assert_eq!(
            none.kinds((&*program, aliased), true, || border),
            (Kinds::default().borders(border), border),
            "an alias declared written {aliased}, a border read {border}"
        );
    }
}

/// The idle trim forgets the entries whose last use was stamped at or before its time, a lookup
/// counting as a use, and keeps the rest and those `forget` refuses. The test gives each use its
/// time, so no clock's resolution or sleep decides what goes.
#[test]
fn the_map_forgets_entries_unused_since_a_time() {
    let start = Instant::now();
    let at = |ms| start + Duration::from_millis(ms);
    let mut map: Lru<u32, &str, Instant> = Lru::new(8);
    map.keep(1, "one", at(0));
    map.keep(2, "two", at(0));
    map.keep(3, "three", at(2));
    assert_eq!(map.get(&1, at(2)), Some("one"), "a lookup is a use");
    let mut gone = map.forget_unused_since(at(1), |_| true);
    gone.sort();
    assert_eq!(gone, ["two"]);
    assert_eq!(map.len(), 2);
    assert_eq!(map.get(&2, at(3)), None);
    assert_eq!(
        map.forget_unused_since(at(1), |_| true).len(),
        0,
        "nothing older is left"
    );
    assert_eq!(
        map.forget_unused_since(at(3), |v| *v != "three"),
        ["one"],
        "what `forget` refuses stays"
    );
    assert_eq!(map.len(), 1);
    assert_eq!(map.get(&3, at(4)), Some("three"));
    // A use stamped at the time itself has been idle for the whole span: a trim of no span asks
    // at the instant it reads, which the last use shares on a clock that has not advanced since.
    map.keep(4, "four", at(5));
    assert_eq!(
        map.forget_unused_since(at(5), |v| *v == "four"),
        ["four"],
        "a use stamped at the time goes"
    );
    assert_eq!(map.len(), 1);
}

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::kernel_map::KernelKey;
    use crate::tests::budget;
    use crate::tests::command::on_device::{each_device, each_device_with};
    use crate::tests::compute::on_device::addresses;
    use crate::tests::extended_range::on_device::coded;
    use crate::tests::small_draws::on_device::a_cpu;
    use crate::{
        ComputePipelineDescriptor, ComputePipelineState, Device, FunctionDescriptor, Library,
        StageSource,
    };
    use metal2vulkan::library::{FunctionConstantValue, FunctionConstantValues};
    use metal2vulkan::metal::DataType;
    use metal2vulkan::pipeline::{LinkedFunction, LinkedFunctions, LoweringInputs, StageEntries};
    use metal2vulkan::Budget;
    use metal2vulkan_devtools::{engine_dir, fixtures_dir, llvm_assemble};
    use std::path::Path;
    use std::sync::Arc;

    /// The library of the engine fixture `fixture.ll`.
    fn library(fixture: &str) -> Library {
        library_at(&engine_dir().join(format!("{fixture}.ll")))
    }

    /// The library of the fixture at `ll`.
    fn library_at(ll: &Path) -> Library {
        Library::from_air(&llvm_assemble(ll)).expect("the library")
    }

    /// The harness's `signed_zero_products`, whose two `float` function constants are 0 and 1.
    fn products() -> metal2vulkan::library::Function {
        let library = library_at(&fixtures_dir().join("harness/workloads.ll"));

        library
            .function("signed_zero_products")
            .expect("the kernel")
    }

    /// The descriptor of `function`.
    fn of(function: FunctionDescriptor) -> ComputePipelineDescriptor {
        ComputePipelineDescriptor::new(StageSource::Function(function))
    }

    /// The state of `descriptor` on `device`, its main pipeline then finished, as a consumer
    /// finishes it once it has answered.
    fn state(
        name: &str,
        device: &Device,
        descriptor: &ComputePipelineDescriptor,
    ) -> ComputePipelineState {
        let state = device
            .new_compute_pipeline_state(descriptor, crate::tests::no_constexpr_samplers)
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        (state.finish_pipeline()).unwrap_or_else(|error| panic!("{name}: finished: {error}"));
        state
    }

    /// Whether two states share their compiled kernel.
    fn shared(a: &ComputePipelineState, b: &ComputePipelineState) -> bool {
        Arc::ptr_eq(&a.inner.compiled, &b.inner.compiled)
    }

    /// `signed_zero_products` with its constants `value` and `-value`.
    fn vector(function: &metal2vulkan::library::Function, value: u32) -> ComputePipelineDescriptor {
        let float = |v: f32| FunctionConstantValue::new(DataType::Float, v.to_le_bytes());
        let constants = FunctionConstantValues::defaults()
            .with_index(0, float(value as f32))
            .with_index(1, float(-(value as f32)));
        let mut function = FunctionDescriptor::new(function.clone());
        function.constants = constants;
        function.specialized = true;
        of(function)
    }

    /// On a device that reads no constant-space argument through a uniform view ([`addresses`])
    /// and holds a texture of an extended range that shaders read, so that every kernel lowered
    /// while it lives reads one, as a compiled kernel does: the state of a kernel the consumer
    /// compiled under the descriptor's inputs, then the state of the same kernel's function. The
    /// second takes a content of its own, which links the kernel's functions and so answers their
    /// handles; the first's answers none.
    #[test]
    fn every_device_keeps_a_function_s_kernel_apart_from_a_compiled_one() {
        let (caller, functions) = (
            library("visible_table_caller"),
            library("visible_table_functions"),
        );
        let function = |name: &str| functions.function(name).expect(name);
        let linked = LinkedFunctions::new()
            .with_function(function("table_add"))
            .with_function(function("table_mul"));
        let kernel = (caller.function("visible_table_dispatch")).expect("the kernel");
        let lowered = of(FunctionDescriptor::new(kernel).with_linked(linked));
        each_device_with(addresses, |name, _, device| {
            assert!(!device.core().constant_views, "{name}: a uniform view");
            let _coded = coded(name, &device);
            let StageSource::Function(source) = &lowered.kernel else {
                unreachable!("a function's descriptor");
            };
            let mut compiled = lowered.clone();
            compiled.kernel = StageSource::Compiled(
                (device.translator())
                    .compile_function(source, &lowered.lowering_inputs(), &Budget::standard())
                    .unwrap_or_else(|error| panic!("{name}: {error}")),
            );
            let compiled = state(name, &device, &compiled);
            let lowered = state(name, &device, &lowered);
            let handle = |of: &ComputePipelineState| {
                of.function_handle(&LinkedFunction::new(function("table_add")))
            };
            assert!(handle(&compiled).is_none(), "{name}: a compiled kernel's");
            assert!(
                handle(&lowered).is_some(),
                "{name}: the function's state links nothing: it took the compiled kernel's content"
            );
            assert!(!shared(&compiled, &lowered), "{name}: one content");
        });
    }

    /// Two states of one content share one translation, one shader module and one `VkPipeline`
    /// per variant: `a1_bool_from_float`, which tiles its grid (one lowering, and its tiles'
    /// `VkPipeline` made with the first state alone), and `icb_replay_grid_template`, which
    /// observes its threadgroups (one lowering, its plain module's, with the first state alone).
    /// The map holds one
    /// entry each, and a kernel lives while a state or the map holds it. A make kept under a key
    /// the map holds already answers the map's kernel, and counts in
    /// `Metrics::kernel_makes_dropped`.
    #[test]
    fn every_device_shares_one_compiled_kernel_between_states_of_one_content() {
        let (tiled, observing) = (
            library("a1_bool_from_float"),
            library("icb_replay_grid_template"),
        );
        let tiled = of(FunctionDescriptor::new(
            tiled.function("a1_bool_from_float").expect("the kernel"),
        ));
        let observing = of(FunctionDescriptor::new(
            observing
                .function("icb_replay_grid_template")
                .expect("the kernel"),
        ));
        each_device(|name, _, device| {
            let counters = device.counters();
            for (kernel, descriptor, lowerings, pipelines) in
                [("tiled", &tiled, 1, 1), ("observing", &observing, 1, 0)]
            {
                let before = counters.metrics();
                let first = state(name, &device, descriptor);
                let made = counters.metrics();
                assert_eq!(
                    made.translations - before.translations,
                    lowerings,
                    "{name}: {kernel}: lowerings"
                );
                assert_eq!(
                    made.pipelines_created - before.pipelines_created,
                    pipelines,
                    "{name}: {kernel}: pipelines"
                );
                let second = state(name, &device, &descriptor.clone());
                let again = counters.metrics();
                assert_eq!(
                    again.translations, made.translations,
                    "{name}: {kernel}: a second lowering"
                );
                assert_eq!(
                    again.translations_loaded, made.translations_loaded,
                    "{name}: {kernel}"
                );
                assert_eq!(
                    again.pipelines_created, made.pipelines_created,
                    "{name}: {kernel}: a second pipeline"
                );
                assert!(
                    shared(&first, &second),
                    "{name}: {kernel}: one compiled kernel"
                );
                assert!(!first.is(&second), "{name}: {kernel}: two states");
                let compiled = Arc::clone(&first.inner.compiled);
                drop((first, second));
                // The map holds it still, beside this test's handle.
                assert_eq!(Arc::strong_count(&compiled), 2, "{name}: {kernel}");
            }
            // A make whose equal landed first: the observing kernel's content kept under the
            // tiled kernel's key, which the map holds.
            let core = device.core();
            let key = |descriptor: &ComputePipelineDescriptor| {
                KernelKey::compute(core, device.program(), descriptor)
            };
            let held = (core.kernels.find(&key(&tiled))).expect("the tiled kernel");
            let ours = (core.kernels.find(&key(&observing))).expect("the observing kernel");
            let dropped = counters.metrics().kernel_makes_dropped;
            let kept = core.kernels.keep(key(&tiled), ours, &core.counters);
            assert!(
                Arc::ptr_eq(&kept, &held) && counters.metrics().kernel_makes_dropped == dropped + 1,
                "{name}: a make whose equal landed first, dropped and counted"
            );
            let gauges = counters.gauges();
            assert_eq!(
                (gauges.kernels, gauges.kernel_entries),
                (2, 2),
                "{name}: the map's kernels"
            );
            println!("{name}: two states of a content share its kernel, for a tiling and an observing kernel");
        });
    }

    /// States of other constant values, or of other linked functions, do not share; a state of
    /// the first constant values again shares the first's.
    #[test]
    fn every_device_compiles_other_constants_and_linked_functions_apart() {
        let (constant, caller, functions, other) = (
            products(),
            library("linked_visible_caller"),
            library("linked_visible_functions"),
            library("linked_other_functions"),
        );
        let entry = caller
            .function("linked_visible_caller")
            .expect("the kernel");
        let offset = caller.function("linked_offset").expect("linked_offset");
        let blend = functions.function("linked_blend").expect("linked_blend");
        let linked = |scale| {
            of(FunctionDescriptor::new(entry.clone()).with_linked(
                LinkedFunctions::new()
                    .with_function(scale)
                    .with_function(blend.clone())
                    .with_private_function(offset.clone()),
            ))
        };
        let scale = functions.function("linked_scale").expect("linked_scale");
        let other_scale = other
            .function("linked_scale")
            .expect("the other linked_scale");
        each_device(|name, _, device| {
            let counters = device.counters();
            let one = state(name, &device, &vector(&constant, 1));
            let two = state(name, &device, &vector(&constant, 2));
            let lowered = counters.metrics().translations;
            let one_again = state(name, &device, &vector(&constant, 1));
            assert!(!shared(&one, &two), "{name}: other constant values");
            assert!(shared(&one, &one_again), "{name}: the same constant values");
            assert_eq!(counters.metrics().translations, lowered, "{name}");
            let first = state(name, &device, &linked(scale.clone()));
            let second = state(name, &device, &linked(other_scale.clone()));
            let first_again = state(name, &device, &linked(scale.clone()));
            assert!(!shared(&first, &second), "{name}: other linked functions");
            assert!(
                shared(&first, &first_again),
                "{name}: the same linked functions"
            );
            assert_eq!(counters.gauges().kernel_entries, 4, "{name}");
            println!("{name}: other constants and other linked functions compile apart");
        });
    }

    /// The user-space instructions a check of a kernel's partition retires where the device holds
    /// the kernel's entry ordered, as it does for a second state or variant of the kernel: of a
    /// kernel that links nothing, and of one that links four functions, the least of eight rounds
    /// of 64, the second at most its bar where the device's type is a CPU's (lavapipe's). The entry
    /// is found by the hashes of what the kernel links, compared in place, and none of it is
    /// digested. Printed on every device in an optimised build where the kernel offers the counter
    /// (Linux; `crate::tests::budget`).
    #[test]
    fn every_device_finds_a_kernel_with_linked_functions_within_the_instruction_budget() {
        const ASKS: u64 = 64;
        const BAR: u64 = 6_225;
        let first = |library: Library| {
            let name = library.functions().next().expect("a function").name;
            FunctionDescriptor::new(library.function(name).expect("the kernel"))
        };
        let (caller, functions) = (
            library("linked_visible_caller"),
            library("linked_visible_functions"),
        );
        let links = ["linked_scale", "linked_blend", "linked_sample"]
            .map(|name| functions.function(name).expect(name))
            .into_iter()
            .chain(caller.function("linked_offset"))
            .fold(
                LinkedFunctions::new(),
                LinkedFunctions::with_private_function,
            );
        let kernel = (caller.function("linked_visible_caller")).expect("the kernel");
        let linked = FunctionDescriptor::new(kernel).with_linked(links);
        let kernels = [first(library("store_const")), linked];
        each_device(|name, instance, device| {
            let Some(mut counter) = budget::counter(name) else {
                return;
            };
            let (inputs, limits) = (LoweringInputs::new(), Budget::standard());
            let [plain, linked] = kernels.each_ref().map(|kernel| {
                let entries = StageEntries::new();
                let ask = || {
                    (device.translator())
                        .kernel_observes_partition(kernel, &inputs, &limits, &entries)
                        .unwrap_or_else(|error| panic!("{name}: {error}"))
                };
                ask();
                let rounds = (0..8).map(|_| {
                    let asks = || {
                        for _ in 0..ASKS {
                            std::hint::black_box(ask());
                        }
                    };
                    counter.measure(asks).expect("a count").1 / ASKS
                });
                rounds.min().expect("eight rounds")
            });
            let held = a_cpu(instance, &device);
            println!(
                "{name}: user-space instructions a partition check whose entry the device holds: \
                 {plain} of a kernel that links nothing, {linked} of one that links four \
                 functions (the bar {BAR}, held {held})"
            );
            budget::measured(name);
            assert!(!held || linked <= BAR, "{name}: {linked} over {BAR}");
        });
    }

    /// Filled past a cap of 2, the map holds 2 and forgets the least recently used, which lives
    /// while a state holds it and goes once that state does; a content forgotten compiles again,
    /// and one the map holds does not.
    #[test]
    fn every_device_bounds_the_map_and_frees_a_forgotten_kernel_with_its_last_state() {
        let constant = products();
        each_device(|name, _, device| {
            device.core().kernels.set_cap(2);
            let counters = device.counters();
            let gauges = || {
                let gauges = counters.gauges();
                (gauges.kernels, gauges.kernel_entries)
            };
            let lowered = || counters.metrics().translations;
            let start = lowered();
            let one = state(name, &device, &vector(&constant, 1));
            let each = lowered() - start;
            assert!(each > 0, "{name}: a lowering");
            let two = state(name, &device, &vector(&constant, 2));
            assert_eq!(gauges(), (2, 2), "{name}");
            // 1 is the least recently used, and goes from the map; its state keeps it.
            let three = state(name, &device, &vector(&constant, 3));
            assert_eq!(
                gauges(),
                (3, 2),
                "{name}: a forgotten kernel its state holds"
            );
            let two_again = state(name, &device, &vector(&constant, 2));
            assert!(shared(&two, &two_again), "{name}: 2 is held");
            assert_eq!(lowered() - start, 3 * each, "{name}: 2 compiled once");
            drop(one);
            assert_eq!(
                gauges(),
                (2, 2),
                "{name}: the forgotten kernel went with its last state"
            );
            // 1 compiles again, and 3, now the least recently used, goes from the map.
            let one = state(name, &device, &vector(&constant, 1));
            assert_eq!(lowered() - start, 4 * each, "{name}: 1 compiled again");
            assert_eq!(gauges(), (3, 2), "{name}");
            drop(three);
            assert_eq!(gauges(), (2, 2), "{name}");
            drop((one, two, two_again));
            assert_eq!(gauges(), (2, 2), "{name}: the map holds 2");
            println!(
                "{name}: the map held 2 of 3 contents, and freed a forgotten kernel with its state"
            );
        });
    }

    /// `Device::forget_idle_contents` forgets the map's idle entries no state holds, which go at
    /// once; an entry a state holds stays and is shared by a later state of its content; a
    /// forgotten content compiles again.
    #[test]
    fn every_device_forgets_idle_contents_and_frees_those_no_state_holds() {
        let constant = products();
        each_device(|name, _, device| {
            let counters = device.counters();
            let gauges = || {
                let gauges = counters.gauges();
                (gauges.kernels, gauges.kernel_entries)
            };
            let lowered = || counters.metrics().translations;
            let start = lowered();
            let one = state(name, &device, &vector(&constant, 1));
            let each = lowered() - start;
            drop(state(name, &device, &vector(&constant, 2)));
            assert_eq!(gauges(), (2, 2), "{name}: the map holds both");
            assert_eq!(
                device.forget_idle_contents(std::time::Duration::from_secs(3600)),
                0,
                "{name}: none idle that long"
            );
            assert_eq!(
                device.forget_idle_contents(std::time::Duration::ZERO),
                1,
                "{name}: the one no state holds"
            );
            assert_eq!(
                gauges(),
                (1, 1),
                "{name}: 2 went, 1 stays held by its state"
            );
            let one_again = state(name, &device, &vector(&constant, 1));
            assert!(
                shared(&one, &one_again),
                "{name}: a held content is shared, not compiled again"
            );
            assert_eq!(lowered() - start, 2 * each, "{name}");
            drop((one, one_again));
            assert_eq!(gauges(), (1, 1), "{name}: the map still holds 1");
            assert_eq!(
                device.forget_idle_contents(std::time::Duration::ZERO),
                1,
                "{name}"
            );
            assert_eq!(gauges(), (0, 0), "{name}: 1 went once no state held it");
            let _again = state(name, &device, &vector(&constant, 2));
            assert_eq!(
                lowered() - start,
                3 * each,
                "{name}: a forgotten content compiles again"
            );
            println!("{name}: idle contents forgotten, held ones kept until their states went");
        });
    }
}
