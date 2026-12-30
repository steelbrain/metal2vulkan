//! Tests of the public compile API: library parsing and lookup, compile keys, compute and render
//! pipelines from `Function` and `Compiled` stage sources, the work a `Compiled` stage does not do,
//! panics surfacing as `Internal`, and concurrent compiles of one function.
//!
//! SPIR-V is checked with L3 (`spirv-val` under the profile, requirements ⊆ profile) when
//! `spirv-val` is present.

use crate::air::container::sha256;
use crate::air::error::{AbiError, ContainerError, InputErrorKind};
use crate::budget::{Budget, Meter};
use crate::device::{Device, DeviceDescription};
use crate::error::{DescriptorError, Error, Feature, InternalKind, Needs};
use crate::library::{FunctionConstantValue, FunctionConstantValues, FunctionStage, Library};
use crate::metal;
use crate::pipeline::descriptor::{
    ColorAttachmentDescriptor, ComputePipelineDescriptor, DynamicLibraries, FunctionDescriptor,
    LinkedFunction, LinkedFunctions, RenderPipelineDescriptor, StageInputDescriptor, StageSource,
    TessellationDescriptor, VertexAttributeDescriptor, VertexBufferLayoutDescriptor,
    VertexDescriptor,
};
use crate::pipeline::lower_inputs::{LoweringInputs, VertexFetchProjection};
use crate::pipeline::testing::{
    device, engine_dir, engine_fixture, kernel_meta, llvm_assemble, llvm_assemble_text, HEADER,
};
use crate::spirv::testing::check_words_valid;
use crate::vk;
use metal2vulkan_devtools::metallib::{metallib, wrap, MtlbFunction};

/// A test-only panic in the lowering path, armed per thread.
pub(crate) mod inject {
    use std::cell::Cell;

    thread_local! {
        static ARMED: Cell<bool> = const { Cell::new(false) };
    }

    /// Panic when this thread armed the injection.
    pub(crate) fn panic_if_armed() {
        if ARMED.with(Cell::get) {
            panic!("injected lowering panic");
        }
    }

    /// Run `f` with the injection armed on this thread.
    pub(crate) fn armed<T>(f: impl FnOnce() -> T) -> T {
        ARMED.with(|a| a.set(true));
        let out = f();
        ARMED.with(|a| a.set(false));
        out
    }
}

/// Committed profile `stem` as the Khronos reader describes it.
fn description(stem: &str) -> DeviceDescription {
    let path = metal2vulkan_devtools::profiles_dir().join(format!("{stem}.json"));
    let text = std::fs::read_to_string(&path).expect("profile");
    DeviceDescription::from_khronos_json(&text, None).expect("description")
}

/// L3 of one stage's final words.
fn l3(words: &[u32], requirements: &crate::device::requirements::Requirements, dev: &Device) {
    check_words_valid(words, requirements, dev.profile()).unwrap_or_else(|e| panic!("L3: {e}"));
}

fn kernel(f: crate::library::Function) -> ComputePipelineDescriptor {
    ComputePipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(f)))
}

fn has_tint(v: bool) -> FunctionConstantValues {
    FunctionConstantValues::defaults().with_index(
        0,
        FunctionConstantValue::new(metal::DataType::Bool, vec![u8::from(v)]),
    )
}

#[test]
fn public_types_are_send_and_sync() {
    fn send_sync<T: Send + Sync>() {}
    send_sync::<Library>();
    send_sync::<crate::library::Function>();
    send_sync::<crate::library::CompiledFunction>();
    send_sync::<Device>();
    send_sync::<super::api::RenderPipelineKeys>();
}

/// A wrapper or raw module is a library of **every** entry it declares, in metadata order, with its
/// constants; lookup by name and index is typed.
#[test]
fn from_air_enumerates_every_entry() {
    let bc = engine_fixture("stage_io");
    let lib = Library::from_air(&bc).expect("library");
    assert_eq!(lib, Library::parse(&bc).expect("parse"));
    assert_eq!(lib.content_hash(), &sha256(&bc));
    let names: Vec<(&str, FunctionStage)> = lib.functions().map(|f| (f.name, f.stage)).collect();
    // The fixture declares five vertex and four fragment entries.
    assert_eq!(names.len(), 9, "{names:?}");
    assert!(names.contains(&("stage_io_vertex", FunctionStage::Vertex)));
    assert!(names.contains(&("stage_io_fragment", FunctionStage::Fragment)));
    // Vertex entries come before fragment entries (`!air.vertex`, then `!air.fragment`).
    let first_fragment = names.iter().position(|n| n.1 == FunctionStage::Fragment);
    assert!(names[..first_fragment.unwrap_or(0)]
        .iter()
        .all(|n| n.1 == FunctionStage::Vertex));
    for f in lib.functions() {
        assert_eq!(f.air_hash, sha256(&bc));
    }
    let v = lib.function("stage_io_vertex").expect("vertex");
    assert_eq!(v.info().name, "stage_io_vertex");
    assert_eq!(lib.function_at(v.index()).expect("by index"), v);
    assert!(matches!(
        lib.function("no_such_entry"),
        Err(Error::InvalidDescriptor(DescriptorError::EntryNotFound { available, .. }))
            if available == lib.len()
    ));
    assert!(matches!(
        lib.function_at(lib.len()),
        Err(Error::InvalidDescriptor(
            DescriptorError::EntryNotFound { .. }
        ))
    ));

    let gated = engine_fixture("stage_io_gated");
    let lib = Library::from_air(&gated).expect("library");
    let gated_fn = lib.function("stage_io_vertex_gated").expect("gated");
    let info = gated_fn.info();
    assert_eq!(info.constants.len(), 1);
    let c = &info.constants[0];
    assert_eq!((c.name.as_str(), c.index), ("has_tint", Some(0)));
    // AIR metadata spells the type only as an MSL name.
    assert_eq!(c.ty, None);
}

/// A metallib's table comes from its tags alone (no bitcode is decoded at parse), its function
/// `HASH` is the air hash, `from_air` refuses a metallib, and `from_metallib` refuses bare AIR.
#[test]
fn a_metallib_parses_from_its_tags_alone() {
    let bc = engine_fixture("store_const");
    let wrapped = wrap(&bc);
    // The second function's bitcode is not bitcode: parsing never decodes it.
    let garbage = wrap(&[0x42, 0x43, 0xC0, 0xDE, 1, 2, 3, 4]);
    let bytes = metallib(&[
        MtlbFunction {
            name: "store_const",
            type_code: 2,
            bitcode: wrapped.clone(),
            constants: vec![("scale", 3, 5)],
            public: vec![],
            tags: vec![],
        },
        MtlbFunction {
            name: "broken",
            type_code: 2,
            bitcode: garbage,
            constants: vec![],
            public: vec![],
            tags: vec![],
        },
    ]);
    let lib = Library::parse(&bytes).expect("metallib");
    assert_eq!(lib.len(), 2);
    let store = lib.function("store_const").expect("function");
    let info = store.info();
    assert_eq!(info.stage, FunctionStage::Kernel);
    assert_eq!(info.air_hash, sha256(&wrapped));
    assert_eq!(info.constants[0].ty, Some(metal::DataType::Float));
    assert_eq!(info.constants[0].index, Some(5));
    assert!(matches!(
        Library::from_air(&bytes),
        Err(Error::InvalidInput(e)) if matches!(e.kind, InputErrorKind::Container(ContainerError::BadMagic))
    ));
    // `from_metallib` takes the metallib and refuses bare AIR, raw or wrapped, as Metal's
    // `newLibraryWithData:` does.
    assert_eq!(Library::from_metallib(&bytes).expect("metallib").len(), 2);
    for bare in [&bc, &wrapped] {
        assert!(matches!(
            Library::from_metallib(bare),
            Err(Error::InvalidInput(e)) if matches!(e.kind, InputErrorKind::Container(ContainerError::BadMagic))
        ));
    }
    // Compiling the broken function fails at decode, typed.
    let dev = device("runtime-floor");
    let broken = lib.function("broken").expect("broken");
    assert!(matches!(
        dev.compile_compute_pipeline(&kernel(broken), &Budget::standard()),
        Err(Error::InvalidInput(_))
    ));
}

/// A metallib function compiles through its container cross-check: its `CNST` entries must match
/// the declared constants, so a wrong `MTLDataType` refuses the function.
#[test]
fn a_metallib_function_compiles_after_its_container_check() {
    let bc = engine_fixture("store_const");
    let dev = device("runtime-floor");
    let bytes = metallib(&[MtlbFunction {
        name: "store_const",
        type_code: 2,
        bitcode: wrap(&bc),
        constants: vec![],
        public: vec![],
        tags: vec![],
    }]);
    let lib = Library::parse(&bytes).expect("metallib");
    let f = lib.function("store_const").expect("function");
    let pipe = dev
        .compile_compute_pipeline(&kernel(f.clone()), &Budget::standard())
        .expect("compute pipeline");
    l3(&pipe.stage.spirv, &pipe.requirements, &dev);

    // A `TYPE` that disagrees with the AIR entry's stage.
    let vertex_tag = metallib(&[MtlbFunction {
        name: "store_const",
        type_code: 0,
        bitcode: wrap(&bc),
        constants: vec![],
        public: vec![],
        tags: vec![],
    }]);
    let lib = Library::parse(&vertex_tag).expect("metallib");
    let err = dev
        .compile_compute_pipeline(
            &kernel(lib.function("store_const").expect("f")),
            &Budget::standard(),
        )
        .expect_err("mismatch");
    assert!(
        matches!(&err, Error::InvalidInput(e) if matches!(e.kind, InputErrorKind::Abi(AbiError::ContainerMismatch))),
        "{err:?}"
    );

    let gated = engine_fixture("stage_io_gated");
    for (ty, ok) in [(0x35u8, true), (3u8, false)] {
        let bytes = metallib(&[MtlbFunction {
            name: "stage_io_vertex_gated",
            type_code: 0,
            bitcode: wrap(&gated),
            constants: vec![("has_tint", ty, 0)],
            public: vec![],
            tags: vec![],
        }]);
        let lib = Library::parse(&bytes).expect("metallib");
        let mut fd = FunctionDescriptor::new(lib.function("stage_io_vertex_gated").expect("f"));
        fd.constants = has_tint(true);
        let r = dev.compile_function(&fd, &LoweringInputs::new(), &Budget::standard());
        assert_eq!(r.is_ok(), ok, "MTLDataType {ty}: {r:?}");
    }
}

/// A compute pipeline end to end from a `Function` source: its words pass L3, its key is the
/// no-decode key, and its Metal info answers the compute queries.
#[test]
fn a_compute_pipeline_compiles_from_a_function() {
    let bc = engine_fixture("store_const");
    let lib = Library::from_air(&bc).expect("library");
    let f = lib.function("store_const").expect("function");
    for stem in ["moltenvk-m3", "runtime-floor"] {
        let dev = device(stem);
        let mut d = kernel(f.clone());
        d.max_total_threads_per_threadgroup = Some(64);
        d.support_indirect_command_buffers = true;
        let pipe = dev
            .compile_compute_pipeline(&d, &Budget::standard())
            .expect(stem);
        assert_eq!(pipe.key, dev.compute_pipeline_key(&d), "{stem}");
        assert_eq!(pipe.stage.entry_point, c"main");
        assert_eq!(pipe.stage.stage, crate::vk::ShaderStage::COMPUTE);
        assert_eq!(pipe.layout.sets.len(), 1);
        // The buffer is a set-0 binding where the device binds a kernel's buffers, else reached
        // at its device address.
        let bound = usize::from(dev.profile().binds_kernel_buffers());
        assert_eq!(pipe.layout.sets[0].bindings.len(), bound, "{stem}");
        assert_eq!(pipe.metal_info.max_total_threads_per_threadgroup, 64);
        assert_eq!(pipe.metal_info.thread_execution_width, 32);
        assert_eq!(pipe.metal_info.static_threadgroup_memory_length, 0);
        assert!(pipe.metal_info.support_indirect_command_buffers);
        l3(&pipe.stage.spirv, &pipe.requirements, &dev);
        // Metal's 0 is the device maximum.
        d.max_total_threads_per_threadgroup = None;
        let pipe = dev
            .compile_compute_pipeline(&d, &Budget::standard())
            .expect(stem);
        assert_eq!(
            pipe.metal_info.max_total_threads_per_threadgroup,
            dev.profile()
                .fields()
                .limits
                .max_compute_work_group_invocations
        );
    }
}

/// A function's compile key is its compile's, whatever its stage: the inputs a compile settles by
/// the stage alone (OpenCL mode a kernel's) are the key's too,
/// so the artifact a consumer stored loads under the key it asked for.
#[test]
fn a_function_compile_key_is_its_compile_s_in_every_stage() {
    let (mesh, kernel) = (engine_fixture("mesh_order"), engine_fixture("store_const"));
    let mut open_cl = LoweringInputs::new();
    open_cl.open_cl_mode = true;
    for (stem, bc, entry) in [
        ("amd-780m-radv", &mesh, "mesh_order_object"),
        ("amd-780m-radv", &mesh, "mesh_order_mesh"),
        ("amd-780m-radv", &kernel, "store_const"),
    ] {
        let dev = device(stem);
        let library = Library::from_air(bc).expect("library");
        let f = FunctionDescriptor::new(library.function(entry).expect("function"));
        for inp in [&LoweringInputs::new(), &open_cl] {
            let what = format!("{entry}, OpenCL mode {}", inp.open_cl_mode);
            let compiled = (dev.compile_function(&f, inp, &Budget::standard()))
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            let key = dev.function_compile_key(&f, inp);
            assert_eq!(compiled.key(), &key, "{what}");
            let bytes = compiled.to_bytes();
            crate::library::CompiledFunction::from_bytes_for_key(&bytes, &key, &dev)
                .unwrap_or_else(|e| panic!("{what}: {e:?}"));
        }
    }
}

/// A `Compiled` stage is link and relocate only. The pipeline meter does no work (no decode, no
/// lowering), and the result equals the `Function` path's.
#[test]
fn a_compiled_stage_links_without_decoding() {
    let bc = engine_fixture("store_const");
    let dev = device("moltenvk-m3");
    let f = Library::from_air(&bc)
        .expect("library")
        .function("store_const")
        .expect("function");
    let fd = FunctionDescriptor::new(f.clone());
    let inp = LoweringInputs::new();
    let compiled = dev
        .compile_function(&fd, &inp, &Budget::standard())
        .expect("compile");
    assert_eq!(compiled.key(), &dev.function_compile_key(&fd, &inp));
    // The artifact carries its provenance.
    assert_eq!(compiled.artifact().profile, dev.profile().fingerprint());

    let mut m = Meter::new(&Budget::default());
    let from_function = dev
        .compute_pipeline(&kernel(f), &inp, &mut m)
        .expect("function");
    assert!(m.work() > 0, "the function path decodes and lowers");

    let d = ComputePipelineDescriptor::new(StageSource::Compiled(compiled.clone()));
    let mut m = Meter::new(&Budget::default());
    let from_compiled = dev.compute_pipeline(&d, &inp, &mut m).expect("compiled");
    assert_eq!(
        (m.work(), m.ledger_peak()),
        (0, 0),
        "a compiled stage is not decoded"
    );
    assert_eq!(from_compiled, from_function);
    assert_eq!(from_compiled.key, dev.compute_pipeline_key(&d));

    // A function compiled for another profile is refused, not linked.
    let other = device("runtime-floor");
    assert_eq!(
        other.compile_compute_pipeline(&d, &Budget::standard()),
        Err(Error::InvalidDescriptor(
            DescriptorError::ForeignCompiledFunction
        ))
    );
}

/// A value for a constant the function does not declare, by index or by name, is ignored, as
/// Metal's `newFunctionWithName:constantValues:` ignores it: the function compiles to the artifact
/// it compiles to without the value (the key, which covers the values as supplied, aside), a
/// declared constant's value still binds, and a declared constant's value of another type is still
/// refused.
#[test]
fn values_for_undeclared_constants_are_ignored() {
    let bc = engine_fixture("stage_io_gated");
    let f = Library::from_air(&bc)
        .expect("library")
        .function("stage_io_vertex_gated")
        .expect("function");
    let dev = device("moltenvk-m3");
    let compile = |constants: FunctionConstantValues| {
        let mut fd = FunctionDescriptor::new(f.clone());
        fd.constants = constants;
        dev.compile_function(&fd, &LoweringInputs::new(), &Budget::standard())
    };
    let uint = || FunctionConstantValue::new(metal::DataType::UInt, 7u32.to_le_bytes());
    for tint in [true, false] {
        let declared = compile(has_tint(tint)).expect("the declared constant alone");
        let extra = compile(
            has_tint(tint)
                .with_index(9, uint())
                .with_name("undeclared", uint()),
        )
        .expect("a value of no declared constant is ignored");
        let mut ignored = extra.artifact().clone();
        assert_ne!(ignored.key, declared.artifact().key);
        ignored.key = declared.artifact().key;
        assert_eq!(&ignored, declared.artifact(), "has_tint {tint}");
    }
    // The declared constant's value binds: the two values compile differently.
    assert_ne!(
        compile(has_tint(true)).expect("true").artifact().module,
        compile(has_tint(false)).expect("false").artifact().module
    );
    // A value of another type for the declared constant is still refused.
    let wrong = FunctionConstantValues::defaults().with_index(0, uint());
    assert_eq!(
        compile(wrong).expect_err("a uint for a bool constant"),
        Error::InvalidDescriptor(DescriptorError::FunctionConstantType { index: 0 })
    );
}

/// A module with no container tag tells an `int` constant from a `uint` one, and a `bool` from a
/// `uchar`, by the type its metadata spells, and a value of another type is refused, as Metal
/// refuses it (the conformance case `function-constants-of-other-types`).
#[test]
fn a_value_of_another_type_of_the_same_bits_is_refused() {
    let bc = engine_fixture("unspecialized_stage_functions");
    let library = Library::from_air(&bc).expect("library");
    let f = library.function("unspecialized_guarded").expect("function");
    let dev = device("moltenvk-m3");
    let compile = |index, ty, bytes: &[u8]| {
        let mut fd = FunctionDescriptor::new(f.clone());
        let value = FunctionConstantValue::new(ty, bytes.to_vec());
        fd.constants = FunctionConstantValues::defaults().with_index(index, value);
        let compiled = dev.compile_function(&fd, &LoweringInputs::new(), &Budget::standard());
        compiled.map(|_| ())
    };
    let seven = 7u32.to_le_bytes();
    assert_eq!(compile(0, metal::DataType::UInt, &seven), Ok(()));
    assert_eq!(compile(1, metal::DataType::Bool, &[1]), Ok(()));
    let refused = |index| {
        Err(Error::InvalidDescriptor(
            DescriptorError::FunctionConstantType { index },
        ))
    };
    assert_eq!(compile(0, metal::DataType::Int, &seven), refused(0));
    assert_eq!(compile(1, metal::DataType::UChar, &[1]), refused(1));
}

/// A constant given both by index and by name takes the value given by index, as Metal answers in
/// the conformance cases `function-constant-setters-index-then-name` and `-name-then-index`.
#[test]
fn a_constant_s_value_by_index_wins_over_its_value_by_name() {
    let bc = engine_fixture("stage_io_gated");
    let f = Library::from_air(&bc)
        .expect("library")
        .function("stage_io_vertex_gated")
        .expect("function");
    let name = f.info().constants[0].name.clone();
    let dev = device("moltenvk-m3");
    let module = |constants: FunctionConstantValues| {
        let mut fd = FunctionDescriptor::new(f.clone());
        fd.constants = constants;
        let compiled = dev.compile_function(&fd, &LoweringInputs::new(), &Budget::standard());
        compiled.expect("a function").artifact().module.clone()
    };
    let bool = |v: bool| FunctionConstantValue::new(metal::DataType::Bool, vec![u8::from(v)]);
    for tint in [true, false] {
        let by_name = || FunctionConstantValues::defaults().with_name(name.clone(), bool(!tint));
        assert_eq!(module(by_name()), module(has_tint(!tint)), "by name alone");
        let both = module(by_name().with_index(0, bool(tint)));
        assert_eq!(both, module(has_tint(tint)), "has_tint {tint}");
        assert_ne!(both, module(has_tint(!tint)), "has_tint {tint}");
    }
}

/// A constant of three lanes takes its 12 bytes, or the 16 a `float3` takes in Metal's memory, whose
/// last 4 say nothing; any other length is refused.
#[test]
fn a_three_lane_constant_takes_the_room_of_four() {
    let bc = engine_fixture("function_constant_setters");
    let f = Library::from_air(&bc)
        .expect("library")
        .function("function_constant_setters")
        .expect("function");
    let dev = device("moltenvk-m3");
    let module = |bytes: &[u8]| {
        let mut fd = FunctionDescriptor::new(f.clone());
        let value = FunctionConstantValue::new(metal::DataType::Float3, bytes.to_vec());
        fd.constants = FunctionConstantValues::defaults().with_index(1, value);
        let compiled = dev.compile_function(&fd, &LoweringInputs::new(), &Budget::standard());
        compiled.map(|c| c.artifact().module.clone())
    };
    let lanes: Vec<u8> = ([1.5f32, -2.0, 0.25, 9.0].iter())
        .flat_map(|lane| lane.to_le_bytes())
        .collect();
    let packed = module(&lanes[..12]).expect("12 bytes");
    assert_eq!(module(&lanes).expect("16 bytes"), packed);
    for length in [4, 15] {
        assert_eq!(
            module(&lanes[..length]).err(),
            Some(Error::InvalidDescriptor(
                DescriptorError::FunctionConstantType { index: 1 }
            )),
            "{length} bytes"
        );
    }
}

/// The key a `StageEntries` keeps a stage under is told apart by everything that specializes the
/// stage, and by nothing else: the same bytes loaded again answer to it.
#[test]
fn a_stage_s_key_covers_what_specializes_it() {
    use super::StageAsk;
    let (gated, other) = (
        engine_fixture("stage_io_gated"),
        engine_fixture("simd_divergent"),
    );
    let stage = |air: &[u8], name: &str| {
        let library = Library::from_air(air).expect("library");
        FunctionDescriptor::new(library.function(name).expect("function"))
    };
    let base = || stage(&gated, "stage_io_vertex_gated");
    let given = |consts| FunctionDescriptor {
        constants: consts,
        ..base()
    };
    let given_libraries = |libraries| FunctionDescriptor {
        libraries,
        ..base()
    };
    let add = |k| crate::tests::engine_dynamic_libraries::dylib("add", 1, k);
    let linking = |linked| base().with_linked(linked);
    let (none, own) = (LinkedFunctions::new, LinkedFunction::new(base().function));
    let grouped = LinkedFunctions {
        groups: [("g".to_owned(), vec![own.clone()])].into(),
        ..none()
    };
    let stages = [
        base(),
        given(has_tint(true)),
        given(has_tint(false)),
        linking(none().with_private_function(own.clone())),
        linking(none().with_function(own.clone())),
        linking(none().with_function(own.clone()).with_function(own.clone())),
        linking(none().with_function(own.clone().with_specialized(true))),
        linking(none().with_function(own.clone().with_constants(has_tint(true)))),
        linking(none().with_function(own.clone().with_specialized_name("other"))),
        linking(none().with_function(stage(&other, "branch_k").function)),
        linking(grouped),
        given_libraries(DynamicLibraries::new().with_preloaded(add(3))),
        given_libraries(DynamicLibraries::new().with_preloaded(add(4))),
        given_libraries(DynamicLibraries::new().with_loaded("a", add(3))),
        given_libraries(DynamicLibraries::new().with_loaded("b", add(3))),
        stage(&other, "branch_k"),
        stage(&other, "break_k"),
    ];
    let asks = (stages.iter().map(|fd| (fd, 1, false)))
        .chain([(&stages[0], 2, false), (&stages[0], 1, true)])
        .map(|(fd, depth, open_cl)| StageAsk::of(fd, depth, open_cl));
    let asks: Vec<_> = asks.collect();
    let keys: Vec<_> = asks.iter().map(StageAsk::key).collect();
    for (a, ask) in asks.iter().enumerate() {
        for (k, key) in keys.iter().enumerate() {
            assert_eq!(ask.is(key), a == k, "ask {a} of key {k}");
        }
    }
    let again = base();
    assert!(StageAsk::of(&again, 0, false).is(&keys[0]), "loaded again");
    let again = linking(none().with_private_function(base().function));
    assert!(StageAsk::of(&again, 1, false).is(&keys[3]), "linked again");
}

/// The key covers the constants, the profile, and the lowering inputs, and needs no decode; an
/// empty vertex-fetch projection is the canonical "none".
#[test]
fn function_keys_cover_their_inputs() {
    let bc = engine_fixture("stage_io_gated");
    let f = Library::from_air(&bc)
        .expect("library")
        .function("stage_io_vertex_gated")
        .expect("function");
    let (a, b) = (device("moltenvk-m3"), device("runtime-floor"));
    let mut fd = FunctionDescriptor::new(f);
    let none = LoweringInputs::new();
    let base = a.function_compile_key(&fd, &none);
    assert_ne!(base, b.function_compile_key(&fd, &none));
    let mut empty = LoweringInputs::new();
    empty.vertex_fetch = Some(VertexFetchProjection::new());
    assert_eq!(base, a.function_compile_key(&fd, &empty));
    fd.constants = has_tint(true);
    let with_true = a.function_compile_key(&fd, &none);
    assert_ne!(base, with_true);
    fd.constants = has_tint(false);
    assert_ne!(with_true, a.function_compile_key(&fd, &none));
    // The compile's own key is the no-decode key.
    fd.constants = has_tint(true);
    let c = a
        .compile_function(&fd, &none, &Budget::standard())
        .expect("compile");
    assert_eq!(*c.key(), with_true);
    // The emulated-simdgroups input is part of the key.
    let mut emulated = LoweringInputs::new();
    emulated.emulated_simdgroups = true;
    assert_ne!(with_true, a.function_compile_key(&fd, &emulated));
    // So are the signed-integer color attachments, by attachment.
    let signed = |a_: &[u32]| {
        let mut i = LoweringInputs::new();
        i.signed_color_attachments = a_.iter().copied().collect();
        a.function_compile_key(&fd, &i)
    };
    assert_ne!(with_true, signed(&[0]));
    assert_ne!(signed(&[0]), signed(&[1]));
    // So is a multisampled pipeline's fragment input.
    let mut multisampled = LoweringInputs::new();
    multisampled.multisampled = true;
    let multisampled = a.function_compile_key(&fd, &multisampled);
    assert_ne!(with_true, multisampled);
    assert_ne!(signed(&[0]), multisampled);
    // So is a kernel's OpenCL mode, which binds the hidden buffers and honors `air.convert`'s
    // suffixes: a pipeline of either mode never takes the other's translation. No other stage's
    // compile reads it.
    let mut cl = LoweringInputs::new();
    cl.open_cl_mode = true;
    assert_eq!(with_true, a.function_compile_key(&fd, &cl));
    let bc = engine_fixture("store_const");
    let kernel = FunctionDescriptor::new(
        Library::from_air(&bc)
            .expect("library")
            .function("store_const")
            .expect("function"),
    );
    assert_ne!(
        a.function_compile_key(&kernel, &none),
        a.function_compile_key(&kernel, &cl)
    );
    // So is the raw viewport index's varying.
    let mut viewport = LoweringInputs::new();
    viewport.viewport_index_varying = true;
    let viewport = a.function_compile_key(&fd, &viewport);
    assert_ne!(with_true, viewport);
    assert_ne!(multisampled, viewport);
    // So is the raw render target slice index's varying.
    let mut layer = LoweringInputs::new();
    layer.render_target_array_index_varying = true;
    let layer = a.function_compile_key(&fd, &layer);
    assert_ne!(with_true, layer);
    assert_ne!(viewport, layer);
    // So is how the fragment function rounds its color outputs, by attachment and rule.
    use crate::pipeline::ChannelWrite;
    let writes = |entries: &[(u32, [Option<ChannelWrite>; 4])]| {
        let mut i = LoweringInputs::new();
        for &(color, rules) in entries {
            i.held_colors.entry(color).or_default().rules = rules;
        }
        a.function_compile_key(&fd, &i)
    };
    let unorm = [Some(ChannelWrite::Unorm { bits: 8 }); 4];
    let srgb = [
        Some(ChannelWrite::Srgb),
        Some(ChannelWrite::Srgb),
        Some(ChannelWrite::Srgb),
        Some(ChannelWrite::Unorm { bits: 8 }),
    ];
    let device = [Some(ChannelWrite::Device); 4];
    assert_ne!(with_true, writes(&[(0, unorm)]));
    assert_ne!(writes(&[(0, unorm)]), writes(&[(1, unorm)]));
    assert_ne!(writes(&[(0, unorm)]), writes(&[(0, srgb)]));
    assert_ne!(writes(&[(0, unorm)]), writes(&[(0, device)]));
    assert_ne!(layer, writes(&[(0, device)]));
    // So is how it writes a `BGR10_XR` or `BGRA10_XR` attachment, by attachment and format.
    use crate::pipeline::lower_inputs::{ColorForm, ExtendedUnormColor};
    let unorm_colors = |entries: &[(u32, metal::PixelFormat)]| {
        let mut i = LoweringInputs::new();
        for &(color, pf) in entries {
            i.held_colors.entry(color).or_default().form =
                ColorForm::Unorm(ExtendedUnormColor::new(pf));
        }
        a.function_compile_key(&fd, &i)
    };
    let bgr10 = unorm_colors(&[(0, metal::PixelFormat::BGR10XR)]);
    assert_ne!(with_true, bgr10);
    assert_ne!(writes(&[(0, unorm)]), bgr10);
    assert_ne!(bgr10, unorm_colors(&[(1, metal::PixelFormat::BGR10XR)]));
    assert_ne!(bgr10, unorm_colors(&[(0, metal::PixelFormat::BGRA10XR)]));
    // So are the slots bound to a `BGR10_XR_sRGB` texture, each slot, and whether one may be
    // reached through a handle: a function lowered for neither is never taken for one that is.
    let xr_srgb = |slots: &[u32], handles| {
        let mut i = LoweringInputs::new();
        i.xr_srgb_slots = (slots.iter())
            .map(|&index| crate::pipeline::sym::SlotRef {
                stage: crate::pipeline::sym::Stage::Vertex,
                class: crate::pipeline::sym::SlotClass::Texture,
                index,
            })
            .collect();
        i.xr_srgb_handles = handles;
        a.function_compile_key(&fd, &i)
    };
    // And the state such a slot is sampled under, where there is one: without a slot it is not read.
    let state = |slots: &[u32], state| {
        let mut i = LoweringInputs::new();
        i.xr_srgb_slots = (slots.iter())
            .map(|&index| crate::pipeline::sym::SlotRef {
                stage: crate::pipeline::sym::Stage::Vertex,
                class: crate::pipeline::sym::SlotClass::Texture,
                index,
            })
            .collect();
        i.xr_srgb_state = state;
        a.function_compile_key(&fd, &i)
    };
    use crate::pipeline::{XrSrgbSamplers, XrSrgbState};
    let common = XrSrgbState {
        channels: true,
        one_level: true,
        samplers: XrSrgbSamplers::Common,
    };
    let unfiltered = XrSrgbState {
        samplers: XrSrgbSamplers::Unfiltered,
        ..common
    };
    assert_eq!(state(&[], common), with_true);
    assert_eq!(state(&[0], XrSrgbState::default()), xr_srgb(&[0], false));
    // A padded photo plane needs its own lowering even alongside an XR handle.
    let padded = |xr| {
        let mut i = LoweringInputs::new();
        i.padded_handles = true;
        i.xr_srgb_handles = xr;
        a.function_compile_key(&fd, &i)
    };
    // So is whether a texture held as its planes may be of an `_sRGB` format, where the function
    // reads one held so at all, at a slot or through a handle.
    let planes = |slots: &[u32], handles, srgb| {
        let mut i = LoweringInputs::new();
        i.two_plane_slots = (slots.iter())
            .map(|&index| crate::pipeline::sym::SlotRef {
                stage: crate::pipeline::sym::Stage::Vertex,
                class: crate::pipeline::sym::SlotClass::Texture,
                index,
            })
            .collect();
        i.two_plane_handles = handles;
        i.two_plane_srgb = srgb;
        a.function_compile_key(&fd, &i)
    };
    assert_eq!(planes(&[], false, true), with_true);
    let mut uncoded = LoweringInputs::new();
    uncoded.no_extended_slots = true;
    let mut unhandled = LoweringInputs::new();
    unhandled.no_extended_handles = true;
    let keys = [
        with_true,
        padded(false),
        padded(true),
        xr_srgb(&[0], false),
        xr_srgb(&[1], false),
        xr_srgb(&[], true),
        xr_srgb(&[0], true),
        state(&[0], common),
        state(&[0], unfiltered),
        planes(&[0], false, false),
        planes(&[0], false, true),
        planes(&[], true, false),
        planes(&[], true, true),
        a.function_compile_key(&fd, &uncoded),
        a.function_compile_key(&fd, &unhandled),
    ];
    for (i, key) in keys.iter().enumerate() {
        assert!(!keys[..i].contains(key), "{i}");
    }
}

/// A panic in the lowering path is `Internal(Panic)`, never an unwind into the caller.
#[test]
fn a_lowering_panic_surfaces_as_internal() {
    let bc = engine_fixture("store_const");
    let dev = device("moltenvk-m3");
    let f = Library::from_air(&bc)
        .expect("library")
        .function("store_const")
        .expect("function");
    let fd = FunctionDescriptor::new(f.clone());
    let r = inject::armed(|| dev.compile_compute_pipeline(&kernel(f), &Budget::standard()));
    assert!(
        matches!(&r, Err(Error::Internal(e)) if e.kind == InternalKind::Panic),
        "{r:?}"
    );
    let r =
        inject::armed(|| dev.compile_function(&fd, &LoweringInputs::new(), &Budget::standard()));
    assert!(
        matches!(&r, Err(Error::Internal(e)) if e.kind == InternalKind::Panic),
        "{r:?}"
    );
    // The injection is per thread and disarmed again.
    assert!(dev
        .compile_function(&fd, &LoweringInputs::new(), &Budget::standard())
        .is_ok());
}

/// Concurrent compiles of one `Function` share no mutable state: every thread gets the same
/// artifact.
#[test]
fn concurrent_compiles_of_one_function_agree() {
    let bc = engine_fixture("store_const");
    let dev = device("runtime-floor");
    let f = Library::from_air(&bc)
        .expect("library")
        .function("store_const")
        .expect("function");
    let fd = FunctionDescriptor::new(f.clone());
    let compile = |dev: &Device| {
        let c = dev.compile_function(&fd, &LoweringInputs::new(), &Budget::standard())?;
        let p = dev.compile_compute_pipeline(&kernel(f.clone()), &Budget::standard())?;
        Ok::<_, Error>((c, p))
    };
    let serial = compile(&dev).expect("serial");
    let results: Vec<_> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..4).map(|_| s.spawn(|| compile(&dev))).collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("thread"))
            .collect()
    });
    for r in results {
        assert_eq!(r.expect("compile"), serial);
    }
}

/// A lowering through a creation's object reads the ordered entry the object holds, never a copy
/// of it. The object keeps the module's decode, the specialized entry and its order for later
/// creations, so a lowering that copied the order held a fourth copy of the kernel's code through
/// its emission. A compute creation's partition check orders the kernel's entry and keeps it; then
/// each lowering's analysis, which selection and emission read, is that entry itself, by address.
#[test]
fn a_lowering_reads_the_ordered_entry_its_object_holds() {
    use super::{
        analyze_one, kernel_observes_partition, with_request_shared, InputsFrom, Shared, StageAsk,
        StageEntries,
    };
    let bc = engine_fixture("store_const");
    let fd = FunctionDescriptor::new(
        Library::from_air(&bc)
            .expect("library")
            .function("store_const")
            .expect("function"),
    );
    let dev = device("runtime-floor");
    let inputs = LoweringInputs::new();
    let entries = StageEntries::new();
    let mut m = Meter::new(&Budget::standard());
    kernel_observes_partition(&fd, InputsFrom::Given(&inputs), &entries, &mut m)
        .expect("the partition check");
    let kept = entries
        .ordered(StageAsk::of(&fd, 1, false), &mut m)
        .expect("the order the check kept");
    // Two lowerings of one creation, as a kernel's partial-threadgroups variant and its plain
    // module are.
    for lowering in 0..2 {
        with_request_shared(
            &fd.function,
            &fd.constants,
            (&fd.linked, &fd.libraries),
            InputsFrom::Given(&inputs),
            Shared::Entry(&entries, StageAsk::of(&fd, 1, false)),
            |r| {
                let analyzed = analyze_one(r, dev.profile(), &mut m)?;
                assert!(
                    std::ptr::eq(analyzed.spec(), &kept.spec),
                    "lowering {lowering} reads a copy of the ordered entry the object holds"
                );
                Ok(())
            },
        )
        .expect("the analysis");
    }
    assert_eq!(
        entries.orders(),
        (1, 3),
        "ordered once, by the check; found by the read above and by both lowerings"
    );
}

/// The lowerings of one kernel for one device read one memory analysis, whatever inputs each lowers
/// under: a kernel's partial-threadgroups variant, its variant of emulated simdgroups and its plain
/// module. Each is charged what a lowering that finds nothing kept is charged.
#[test]
fn a_kernels_lowerings_read_one_memory_analysis() {
    use super::{analyze_one, with_request_shared, InputsFrom, Shared, StageAsk, StageEntries};
    use crate::memory::plan::ANALYSES;
    let bc = engine_fixture("store_const");
    let lib = Library::from_air(&bc).expect("library");
    let fd = FunctionDescriptor::new(lib.function("store_const").expect("function"));
    let dev = device("runtime-floor");
    let mut partial = LoweringInputs::new();
    partial.partial_threadgroups = true;
    let mut emulated = LoweringInputs::new();
    emulated.emulated_simdgroups = true;
    let forms = [partial, emulated, LoweringInputs::new()];
    let charged = |entries: &StageEntries, inputs: &LoweringInputs| {
        let mut m = Meter::new(&Budget::standard());
        let links = (&fd.linked, &fd.libraries);
        let shared = Shared::Entry(entries, StageAsk::of(&fd, 1, false));
        let given = InputsFrom::Given(inputs);
        with_request_shared(&fd.function, &fd.constants, links, given, shared, |r| {
            analyze_one(r, dev.profile(), &mut m).map(drop)
        })
        .expect("the analysis");
        (m.work(), m.ledger(), m.ledger_peak())
    };
    let kept = StageEntries::new();
    let before = ANALYSES.get();
    let shared: Vec<_> = forms.iter().map(|i| charged(&kept, i)).collect();
    assert_eq!(
        ANALYSES.get() - before,
        1,
        "one analysis for three lowerings"
    );
    let alone = |i| charged(&StageEntries::new(), i);
    assert_eq!(shared, forms.iter().map(alone).collect::<Vec<_>>());
}

/// The plan of a kernel holds one lowering for each of its values through emission, so what a value
/// takes there bounds how large a function translates within the ledger: an arithmetic value takes
/// 96 bytes at most, whatever the largest lowering of a memory access or of a texture takes.
#[test]
fn a_plan_keeps_few_bytes_for_an_arithmetic_value() {
    use super::{analyze_one, with_request_shared, InputsFrom, Shared};
    use crate::lower::simd::WidestPin;
    use std::fmt::Write;
    // The values of a straight line of `n` operations, and what their plan holds of the ledger.
    let planned = |n: u32| {
        let mut body = String::from("  %v0 = xor i32 %t, 5\n");
        for i in 1..n {
            let op = if i % 2 == 0 { "mul" } else { "xor" };
            writeln!(body, "  %v{i} = {op} i32 %v{}, %t", i - 1).expect("a string");
        }
        let text = format!(
            "{HEADER}define void @line(ptr addrspace(1) noundef \"air-buffer-no-alias\" %b0, \
             i32 %t) {{\nentry:\n{body}  store i32 %v{}, ptr addrspace(1) %b0, align 4\n  \
             ret void\n}}\n\n{}",
            n - 1,
            kernel_meta("line", 1)
        );
        let lib = Library::from_air(&llvm_assemble_text(&text)).expect("library");
        let fd = FunctionDescriptor::new(lib.function("line").expect("function"));
        let dev = device("lavapipe");
        let mut m = Meter::new(&Budget::standard());
        with_request_shared(
            &fd.function,
            &fd.constants,
            (&fd.linked, &fd.libraries),
            InputsFrom::Given(&LoweringInputs::new()),
            Shared::Nothing,
            |r| {
                let analyzed = analyze_one(r, dev.profile(), &mut m)?;
                let before = m.ledger();
                let (plan, _) = analyzed.select(dev.profile(), WidestPin::Weighed, &mut m)?;
                let selected = plan.strategy.iter().flatten().count();
                Ok((selected as u64, m.ledger() - before))
            },
        )
        .expect("the plan")
    };
    let ((few, small), (many, large)) = (planned(1_000), planned(5_000));
    assert!(many - few >= 4_000, "{few} and {many} lowered values");
    let each = (large - small) / (many - few);
    assert!(each <= 96, "{each} bytes a value");
}

/// A compile derives its module's interface and requirements three times whatever passes edit the
/// module: as emission ends, after the last pass, and in the verifier's check of what is recorded.
#[test]
fn a_compile_records_its_modules_requirements_once_after_its_passes() {
    use crate::spirv::requirements::DERIVED;
    let bc = examples();
    let lib = Library::from_air(&bc).expect("library");
    let fragment = FunctionDescriptor::new(lib.function("sampled_fragment").expect("fragment"));
    let dev = device("lavapipe");
    assert!(
        dev.profile().fields().leaf.float16,
        "it computes `half` in 16 bits"
    );
    let before = DERIVED.get();
    dev.compile_function(&fragment, &LoweringInputs::new(), &Budget::standard())
        .expect("the fragment function");
    assert_eq!(DERIVED.get() - before, 3);
}

/// The bitcode of the owned `runtime_examples` fixture.
fn examples() -> Vec<u8> {
    let path = metal2vulkan_devtools::fixtures_dir().join("examples/runtime_examples.ll");
    llvm_assemble(&path)
}

/// A creation finds the varyings its vertex function writes alike at every vertex of a primitive
/// once: its key reads them for the fragment function, and the compile of the vertex function
/// states them in its interface, from one analysis.
#[test]
fn a_creation_finds_its_vertex_functions_uniform_varyings_once() {
    use crate::lower::simd::uniform::PRIMITIVES;
    use crate::pipeline::compile::StageEntries;
    let bc = examples();
    let lib = Library::from_air(&bc).expect("library");
    let vertex = FunctionDescriptor::new(lib.function("colored_vertex").expect("vertex"));
    let fragment = FunctionDescriptor::new(lib.function("sampled_fragment").expect("fragment"));
    let dev = device("runtime-floor");
    let mut d = RenderPipelineDescriptor::new(StageSource::Function(vertex.clone()));
    d.fragment = Some(StageSource::Function(fragment));
    let color = ColorAttachmentDescriptor::new(metal::PixelFormat::RGBA8Unorm);
    d.color_attachments[0] = Some(color);
    let (budget, entries) = (Budget::standard(), StageEntries::new());
    let before = PRIMITIVES.get();
    let keys = dev
        .render_variant_key(&d, &crate::cache::VariantKey::new(), &budget, &entries)
        .expect("keys");
    let inputs = keys.vertex_inputs.as_ref().expect("vertex inputs");
    dev.compile_function_from_entries(&vertex, inputs, &budget, &entries)
        .expect("the vertex function");
    assert_eq!(PRIMITIVES.get() - before, 1);
}

/// The stage words of the owned `runtime_examples` fixture's `colored_vertex` and
/// `sampled_fragment` (a `half` sample: a texel format class constant) to an RGBA8 and a BGRA8
/// target on two profiles, each compiled on a fresh device, labelled by profile, format and stage.
fn determinism_stage_words() -> Vec<(String, Vec<u32>)> {
    let lib = Library::from_air(&examples()).expect("library");
    let vertex = lib.function("colored_vertex").expect("vertex");
    let fragment = lib.function("sampled_fragment").expect("fragment");
    let mut out = Vec::new();
    for stem in ["moltenvk-m3", "runtime-floor"] {
        for format in [
            metal::PixelFormat::RGBA8Unorm,
            metal::PixelFormat::BGRA8Unorm,
        ] {
            let dev = device(stem);
            let mut d = RenderPipelineDescriptor::new(StageSource::Function(
                FunctionDescriptor::new(vertex.clone()),
            ));
            d.fragment = Some(StageSource::Function(FunctionDescriptor::new(
                fragment.clone(),
            )));
            d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(format));
            let pipe = dev
                .compile_render_pipeline(&d, &Budget::standard())
                .unwrap_or_else(|e| panic!("{stem} {format:?}: {e}"));
            assert_eq!(pipe.stages.len(), 2, "{stem} {format:?}: two stages");
            for s in &pipe.stages {
                out.push((format!("{stem} {format:?} {:?}", s.stage), s.spirv.to_vec()));
            }
        }
    }
    out
}

/// Each of [`determinism_stage_words`]' labels with the SHA-256 of its words, in hex.
fn determinism_hashes(words: &[(String, Vec<u32>)]) -> Vec<String> {
    words
        .iter()
        .map(|(label, w)| {
            let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
            let hex: String = sha256(&bytes).iter().map(|b| format!("{b:02x}")).collect();
            format!("{label} {hex}")
        })
        .collect()
}

/// A render pipeline compiled again, in other threads (each with its own hash seeds), on fresh
/// devices, gives byte-identical stage SPIR-V: the runtime's shared module key, so a state converts
/// to the same MSL text, which Metal's own shader cache finds.
#[test]
fn a_render_pipeline_s_stage_words_are_the_same_in_every_compile() {
    let first = determinism_stage_words();
    let others: Vec<_> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..3).map(|_| s.spawn(determinism_stage_words)).collect();
        handles
            .into_iter()
            .map(|h| h.join().expect("thread"))
            .collect()
    });
    for other in others {
        assert!(other == first, "the stage words differ");
    }
}

/// [`determinism_hashes`], printed for [`a_render_pipeline_s_stage_words_are_the_same_in_other_processes`].
#[test]
#[ignore = "run in a child process by a_render_pipeline_s_stage_words_are_the_same_in_other_processes"]
fn print_the_determinism_hashes() {
    let words = determinism_stage_words();
    for line in determinism_hashes(&words) {
        println!("WORDS {line}");
    }
}

/// The same stage words in other processes (each with its own allocator, addresses and hash
/// seeds): this test's binary run twice more as child processes prints the words' hashes
/// ([`print_the_determinism_hashes`]), which are this process's. So no emission depends on a
/// `HashMap`'s order or an address, and a later process's state keys the same module and
/// converts the same MSL.
#[test]
fn a_render_pipeline_s_stage_words_are_the_same_in_other_processes() {
    let words = determinism_stage_words();
    let mine = determinism_hashes(&words);
    let exe = std::env::current_exe().expect("the test binary");
    for run in 0..2 {
        let out = std::process::Command::new(&exe)
            .args([
                "--exact",
                "pipeline::compile::tests::print_the_determinism_hashes",
                "--ignored",
                "--nocapture",
                "--test-threads=1",
            ])
            .output()
            .expect("the child process");
        assert!(out.status.success(), "child {run}: {out:?}");
        let theirs: Vec<String> = String::from_utf8_lossy(&out.stdout)
            .lines()
            // The harness may print the test's name on the line before its first output.
            .filter_map(|l| {
                l.find("WORDS ")
                    .map(|at| l[at + "WORDS ".len()..].to_string())
            })
            .collect();
        assert_eq!(theirs, mine, "child {run}'s stage words");
    }
}

/// A stage-input descriptor is a compute pipeline's lowering input, and a kernel in a render
/// pipeline's vertex slot is a stage mismatch.
#[test]
fn a_stage_input_descriptor_and_a_mismatched_stage_are_checked() {
    let bc = engine_fixture("store_const");
    let dev = device("moltenvk-m3");
    let f = Library::from_air(&bc)
        .expect("library")
        .function("store_const")
        .expect("function");
    // A stage-input descriptor is a compute pipeline's lowering input: a kernel without
    // `[[stage_in]]` compiles under one as without it.
    let mut d = kernel(f.clone());
    d.stage_input = Some(StageInputDescriptor::new());
    let with = dev
        .compile_compute_pipeline(&d, &Budget::standard())
        .expect("a kernel without stage inputs under a stage-input descriptor");
    let without = dev
        .compile_compute_pipeline(&kernel(f.clone()), &Budget::standard())
        .expect("the kernel alone");
    assert_eq!(with.stage.spirv, without.stage.spirv);
    let r = RenderPipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(f)));
    // A kernel in the vertex slot is a stage mismatch.
    assert!(matches!(
        dev.compile_render_pipeline(&r, &Budget::standard()),
        Err(Error::InvalidDescriptor(
            DescriptorError::StageMismatch { .. }
        ))
    ));
}

/// A post-tessellation vertex function compiles to an evaluation stage, which link puts behind the
/// synthesized vertex and control stages; its key is computed under the pulled patch projection,
/// and the descriptor's tessellation state is part of the pipeline key.
#[test]
fn a_render_pipeline_of_a_post_tessellation_function_is_tessellated() {
    let bc = engine_fixture("tessellation");
    let dev = device("moltenvk-m3");
    let lib = Library::from_air(&bc).expect("library");
    for entry in ["tess_quad_buffer", "tess_triangle_points"] {
        let f = lib.function(entry).expect("function");
        let mut r =
            RenderPipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(f)));
        let mut d = VertexDescriptor::new();
        let mut points = VertexBufferLayoutDescriptor::new(Some(24));
        points.step_function = metal::VertexStepFunction::PerPatchControlPoint;
        let mut patches = VertexBufferLayoutDescriptor::new(Some(16));
        patches.step_function = metal::VertexStepFunction::PerPatch;
        d.layouts.insert(0, points);
        d.layouts.insert(1, patches);
        for (a, format, offset, buffer) in [
            (0, metal::VertexFormat::Float4, 0, 0),
            (1, metal::VertexFormat::Half2, 16, 0),
            (5, metal::VertexFormat::Float4, 0, 1),
        ] {
            d.attributes
                .insert(a, VertexAttributeDescriptor::new(format, offset, buffer));
        }
        r.vertex_descriptor = Some(d);
        let keys = dev
            .render_pipeline_key(&r, &Budget::standard())
            .unwrap_or_else(|e| panic!("{entry}: {e}"));
        let p = dev
            .compile_render_pipeline(&r, &Budget::standard())
            .unwrap_or_else(|e| panic!("{entry}: {e}"));
        assert_eq!(p.key, keys.pipeline, "{entry}");
        let stages: Vec<vk::ShaderStage> = p.stages.iter().map(|m| m.stage).collect();
        assert_eq!(
            stages,
            [
                vk::ShaderStage::VERTEX,
                vk::ShaderStage::TESSELLATION_CONTROL,
                vk::ShaderStage::TESSELLATION_EVALUATION
            ],
            "{entry}"
        );
        r.tessellation = Some(TessellationDescriptor {
            partition_mode: metal::TessellationPartitionMode::Integer,
            ..TessellationDescriptor::default()
        });
        let other = dev
            .render_pipeline_key(&r, &Budget::standard())
            .unwrap_or_else(|e| panic!("{entry}: {e}"));
        assert_ne!(other.pipeline, keys.pipeline, "{entry}");
    }
}

/// A vertex descriptor with each `(attribute, format)` of `attributes` in buffer 0, 16 bytes apart.
fn vertex_descriptor(attributes: &[(u32, metal::VertexFormat)]) -> VertexDescriptor {
    let mut d = VertexDescriptor::new();
    d.layouts
        .insert(0, VertexBufferLayoutDescriptor::new(Some(64)));
    for (offset, (a, format)) in (0u32..).step_by(16).zip(attributes) {
        d.attributes
            .insert(*a, VertexAttributeDescriptor::new(*format, offset, 0));
    }
    d
}

/// A render pipeline end to end: a vertex-only pipeline (rasterization disabled) compiles, its
/// words pass L3, its keys are the ones `render_pipeline_key` names, and the `Compiled` path
/// gives the same pipeline without work.
#[test]
fn a_render_pipeline_compiles_from_functions() {
    let bc = engine_fixture("stage_io");
    let lib = Library::from_air(&bc).expect("library");
    let vertex = lib.function("stage_io_vertex_position").expect("vertex");
    for stem in ["moltenvk-m3", "runtime-floor"] {
        let dev = device(stem);
        let mut d = RenderPipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(
            vertex.clone(),
        )));
        d.rasterization_enabled = false;
        let keys = dev
            .render_pipeline_key(&d, &Budget::standard())
            .expect("keys");
        let pipe = dev
            .compile_render_pipeline(&d, &Budget::standard())
            .expect(stem);
        assert_eq!(pipe.key, keys.pipeline, "{stem}");
        assert_eq!(keys.fragment, None);
        assert_eq!(pipe.stages.len(), 1);
        assert_eq!(pipe.stages[0].stage, crate::vk::ShaderStage::VERTEX);
        l3(&pipe.stages[0].spirv, &pipe.requirements, &dev);
        let compiled = dev
            .compile_function(
                &FunctionDescriptor::new(vertex.clone()),
                &LoweringInputs::new(),
                &Budget::standard(),
            )
            .expect("compile");
        assert_eq!(*compiled.key(), keys.vertex);
        assert_eq!(
            compiled.artifact().kernel,
            crate::library::KernelFacts::default(),
            "a vertex function has no kernel facts"
        );
        d.vertex = StageSource::Compiled(compiled);
        let mut m = Meter::new(&Budget::default());
        assert_eq!(
            dev.render_pipeline(&d, &crate::cache::VariantKey::new(), &mut m)
                .expect("compiled"),
            pipe
        );
        assert_eq!(m.work(), 0);
    }

    // A vertex and a fragment stage: linked when link numbers their interfaces, else a typed
    // refusal (never a panic or an invalid module).
    let dev = device("moltenvk-m3");
    let mut d = RenderPipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(
        vertex.clone(),
    )));
    d.fragment = Some(StageSource::Function(FunctionDescriptor::new(
        lib.function("stage_io_fragment_primitive")
            .expect("fragment"),
    )));
    d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(
        metal::PixelFormat::RGBA8Unorm,
    ));
    match dev.compile_render_pipeline(&d, &Budget::standard()) {
        Ok(pipe) => {
            assert_eq!(pipe.stages.len(), 2);
            let keys = dev
                .render_pipeline_key(&d, &Budget::standard())
                .expect("keys");
            assert_eq!(pipe.key, keys.pipeline);
            for s in &pipe.stages {
                l3(&s.spirv, &pipe.requirements, &dev);
            }
        }
        Err(Error::Unsupported(_)) => {}
        Err(e) => panic!("{e:?}"),
    }
}

/// A stage compiled from a creation's entries is the stage `compile_function` compiles, and the
/// compile makes no entry the creation's key already made: each stage is decoded and specialized
/// once per creation. A stage no check or key made is made there, once.
#[test]
fn a_compile_from_a_creations_entries_is_the_plain_compile() {
    use crate::pipeline::compile::StageEntries;
    let bc = engine_fixture("stage_io");
    let lib = Library::from_air(&bc).expect("library");
    let vertex = FunctionDescriptor::new(lib.function("stage_io_vertex_position").expect("vertex"));
    let fragment = FunctionDescriptor::new(
        lib.function("stage_io_fragment_primitive")
            .expect("fragment"),
    );
    let dev = device("moltenvk-m3");
    let mut d = RenderPipelineDescriptor::new(StageSource::Function(vertex.clone()));
    d.fragment = Some(StageSource::Function(fragment.clone()));
    d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(
        metal::PixelFormat::RGBA8Unorm,
    ));
    let budget = Budget::standard();
    let entries = StageEntries::new();
    let made = || entries.counts().0;
    let keys = dev
        .render_variant_key(&d, &crate::cache::VariantKey::new(), &budget, &entries)
        .expect("keys");
    let after_key = made();
    assert!(after_key >= 1, "the key made an entry");
    for (fd, inputs) in [
        (&vertex, keys.vertex_inputs.as_ref().expect("vertex inputs")),
        (
            &fragment,
            keys.fragment_inputs.as_ref().expect("fragment inputs"),
        ),
    ] {
        let plain = dev.compile_function(fd, inputs, &budget).expect("plain");
        let from = dev
            .compile_function_from_entries(fd, inputs, &budget, &entries)
            .expect("from the entries");
        assert_eq!(from, plain);
    }
    assert_eq!(
        made(),
        after_key.max(2),
        "one entry per stage, the key's kept"
    );
    // Fresh entries: the compile makes the stage's entry there, once.
    let fresh = StageEntries::new();
    let inputs = keys.vertex_inputs.as_ref().expect("vertex inputs");
    for _ in 0..2 {
        assert_eq!(
            dev.compile_function_from_entries(&vertex, inputs, &budget, &fresh),
            dev.compile_function(&vertex, inputs, &budget)
        );
    }
    assert_eq!(fresh.counts().0, 1);
}

/// One entry set given to the keys of pipeline states that differ only in their own fields
/// specializes each stage once, not once a state: an entry is the function, its constants, its
/// linked functions and its dynamic libraries alone, so a consumer that keeps one object and
/// gives it to every creation decodes and specializes a sweep's functions once.
#[test]
fn one_entry_set_specializes_a_sweeps_stages_once() {
    use crate::pipeline::compile::StageEntries;
    let bc = engine_fixture("stage_io");
    let lib = Library::from_air(&bc).expect("library");
    let vertex = FunctionDescriptor::new(lib.function("stage_io_vertex_position").expect("vertex"));
    let fragment = FunctionDescriptor::new(
        lib.function("stage_io_fragment_primitive")
            .expect("fragment"),
    );
    let dev = device("moltenvk-m3");
    let budget = Budget::standard();
    let entries = StageEntries::new();
    // Eight states of the one function pair, each writing its colors through a different write
    // mask, which is a field of the state and of no stage's entry.
    let masks = [
        metal::ColorWriteMask::ALL,
        metal::ColorWriteMask::RED,
        metal::ColorWriteMask::GREEN,
        metal::ColorWriteMask::BLUE,
        metal::ColorWriteMask::ALPHA,
        metal::ColorWriteMask::RED | metal::ColorWriteMask::GREEN,
        metal::ColorWriteMask::BLUE | metal::ColorWriteMask::ALPHA,
        metal::ColorWriteMask::RED | metal::ColorWriteMask::ALPHA,
    ];
    for mask in masks {
        let mut d = RenderPipelineDescriptor::new(StageSource::Function(vertex.clone()));
        d.fragment = Some(StageSource::Function(fragment.clone()));
        let mut color = ColorAttachmentDescriptor::new(metal::PixelFormat::RGBA8Unorm);
        color.write_mask = mask;
        d.color_attachments[0] = Some(color);
        dev.render_variant_key(&d, &crate::cache::VariantKey::new(), &budget, &entries)
            .expect("keys");
    }
    let (specialized, shared) = entries.counts();
    assert_eq!(
        specialized, 2,
        "the vertex and the fragment stage, once each over the eight states"
    );
    assert!(shared >= 14, "every later ask read an entry: {shared}");
    assert_eq!(
        entries.push_ends(),
        (1, 7),
        "the vertex stage's floor push base computed once and reused across the seven sibling states"
    );
    // A set of its own for every state specializes both stages for every state, which is the
    // work the shared set spares.
    let apart = (0..8)
        .map(|_| {
            let own = StageEntries::new();
            let mut d = RenderPipelineDescriptor::new(StageSource::Function(vertex.clone()));
            d.fragment = Some(StageSource::Function(fragment.clone()));
            d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(
                metal::PixelFormat::RGBA8Unorm,
            ));
            dev.render_variant_key(&d, &crate::cache::VariantKey::new(), &budget, &own)
                .expect("keys");
            own.counts().0
        })
        .sum::<u64>();
    assert_eq!(apart, 16, "two stages specialized for each of the eight");
}

/// The stages' inputs without the keys (`Device::render_stage_inputs`) are the keys' but for where
/// the fragment function's push fields start, which the compiled vertex function answers: they plan
/// no vertex function, where the keys plan one. A state whose private sample mask drops a sample
/// plans it, for the fragment function's one compile there, and its inputs are the keys' whole; so
/// are those behind a compiled vertex stage, which plan nothing.
#[test]
fn a_render_pipelines_stage_inputs_are_its_keys_without_a_plan_of_the_vertex_function() {
    use crate::pipeline::compile::StageEntries;
    let bc = engine_fixture("stage_io");
    let lib = Library::from_air(&bc).expect("library");
    let function = |name| FunctionDescriptor::new(lib.function(name).expect("the function"));
    let mut plain =
        RenderPipelineDescriptor::new(StageSource::Function(function("stage_io_vertex_position")));
    plain.fragment = Some(StageSource::Function(function(
        "stage_io_fragment_primitive",
    )));
    plain.color_attachments[0] = Some(ColorAttachmentDescriptor::new(
        metal::PixelFormat::RGBA8Unorm,
    ));
    let mut masked = plain.clone();
    masked.raster_sample_count = 4;
    masked.private.sample_mask = 0b0101;
    let (budget, variant) = (Budget::standard(), crate::cache::VariantKey::new());
    for (stem, dev) in [
        ("moltenvk-m3", device("moltenvk-m3")),
        ("runtime-floor", device("runtime-floor")),
    ] {
        let keyed = |d: &RenderPipelineDescriptor| {
            let entries = StageEntries::new();
            let keys = (dev.render_variant_key(d, &variant, &budget, &entries)).expect("the keys");
            (keys, entries.push_ends())
        };
        let asked = |d: &RenderPipelineDescriptor| {
            let entries = StageEntries::new();
            let inputs = (dev.render_stage_inputs(d, &variant, &budget, &entries)).expect("inputs");
            (inputs, entries.push_ends())
        };
        let (keys, planned) = keyed(&plain);
        assert_eq!(planned, (1, 0), "{stem}: the keys plan the vertex function");
        let (inputs, planned) = asked(&plain);
        assert_eq!(planned, (0, 0), "{stem}: the inputs plan nothing");
        assert_eq!(inputs.vertex, keys.vertex_inputs, "{stem}: the vertex's");
        let vertex = inputs.vertex.expect("the vertex function's inputs");
        let StageSource::Function(f) = &plain.vertex else {
            panic!("a vertex function");
        };
        let vertex = dev.compile_function(f, &vertex, &budget).expect("compiles");
        let mut fragment = inputs.fragment.expect("the fragment function's inputs");
        assert_eq!(fragment.push_base, 0, "{stem}: the caller's to set");
        fragment.push_base = vertex.fragment_push_base();
        assert_eq!(
            Some(fragment),
            keys.fragment_inputs,
            "{stem}: the fragment's"
        );

        let (keys, _) = keyed(&masked);
        let (inputs, planned) = asked(&masked);
        assert_eq!(planned, (1, 0), "{stem}: a mask's compile needs the base");
        assert_eq!(
            (inputs.vertex, inputs.fragment),
            (keys.vertex_inputs, keys.fragment_inputs),
            "{stem}: masked"
        );

        let mut behind = plain.clone();
        behind.vertex = StageSource::Compiled(vertex);
        let (keys, _) = keyed(&behind);
        let (inputs, planned) = asked(&behind);
        assert_eq!(planned, (0, 0), "{stem}: a compiled vertex stage");
        assert_eq!(
            (inputs.vertex, inputs.fragment),
            (None, keys.fragment_inputs),
            "{stem}: behind a compiled vertex stage"
        );
    }
}

/// The key on `Device::from_queries`' path is the same for an equal descriptor, whose key writes no
/// lowering inputs again, and on another device of the same profile, and differs from the
/// descriptor's where one field group of it changes: the stages, the vertex descriptor,
/// a colour attachment's every field, the depth and
/// stencil formats, the sample and rasterization state, the topology class and amplification,
/// tessellation, indirect command buffers, the call-stack depths, binary functions, buffer
/// mutability, the rounding mode, each private field group, and the profile.
#[test]
fn a_queried_render_descriptor_key_covers_each_field_group() {
    let bc = engine_fixture("stage_io");
    let lib = Library::from_air(&bc).expect("library");
    let vertex = lib.function("stage_io_vertex_position").expect("vertex");
    let fragment = lib
        .function("stage_io_fragment_primitive")
        .expect("fragment");
    let dev = device("moltenvk-m3");
    let mut d = RenderPipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(
        vertex.clone(),
    )));
    d.fragment = Some(StageSource::Function(FunctionDescriptor::new(
        fragment.clone(),
    )));
    d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(
        metal::PixelFormat::RGBA8Unorm,
    ));
    let key = dev.queried_render_descriptor_key(&d);
    let written = || crate::pipeline::compile::key::WRITTEN.with(std::cell::Cell::get);
    let before = written();
    assert_eq!(dev.queried_render_descriptor_key(&d.clone()), key);
    assert_eq!(written(), before, "a later key writes no inputs");
    assert_eq!(device("moltenvk-m3").queried_render_descriptor_key(&d), key);
    assert_ne!(
        device("runtime-floor").queried_render_descriptor_key(&d),
        key,
        "the profile"
    );
    let with_layout = |e: &mut RenderPipelineDescriptor, stride| {
        let mut v = VertexDescriptor::new();
        v.layouts
            .insert(0, VertexBufferLayoutDescriptor::new(stride));
        v.attributes.insert(
            0,
            VertexAttributeDescriptor::new(metal::VertexFormat::Float4, 0, 0),
        );
        e.vertex_descriptor = Some(v);
    };
    let color = |e: &RenderPipelineDescriptor| e.color_attachments[0].expect("the attachment");
    type Change<'a> = Box<dyn Fn(&mut RenderPipelineDescriptor) + 'a>;
    let changes: Vec<(&str, Change<'_>)> = vec![
        ("no fragment", Box::new(|e| e.fragment = None)),
        (
            "the fragment's function",
            Box::new(|e| {
                e.fragment = Some(StageSource::Function(FunctionDescriptor::new(
                    vertex.clone(),
                )));
            }),
        ),
        (
            "constants",
            Box::new(|e| {
                if let StageSource::Function(f) = &mut e.vertex {
                    f.constants = has_tint(true);
                }
            }),
        ),
        (
            "a vertex descriptor",
            Box::new(|e| with_layout(e, Some(16))),
        ),
        ("another stride", Box::new(|e| with_layout(e, Some(32)))),
        ("the dynamic stride", Box::new(|e| with_layout(e, None))),
        (
            "a step function",
            Box::new(|e| {
                with_layout(e, Some(16));
                if let Some(v) = &mut e.vertex_descriptor {
                    if let Some(l) = v.layouts.get_mut(&0) {
                        l.step_function = metal::VertexStepFunction::PerInstance;
                    }
                }
            }),
        ),
        (
            "an attribute's offset",
            Box::new(|e| {
                with_layout(e, Some(16));
                if let Some(v) = &mut e.vertex_descriptor {
                    if let Some(a) = v.attributes.get_mut(&0) {
                        a.offset = 4;
                    }
                }
            }),
        ),
        (
            "a color format",
            Box::new(|e| {
                e.color_attachments[0] = Some(ColorAttachmentDescriptor::new(
                    metal::PixelFormat::BGRA8Unorm,
                ));
            }),
        ),
        (
            "a second attachment",
            Box::new(|e| {
                e.color_attachments[1] = Some(color(e));
            }),
        ),
        (
            "blending",
            Box::new(|e| {
                let mut c = color(e);
                c.blending_enabled = true;
                e.color_attachments[0] = Some(c);
            }),
        ),
        (
            "a blend factor",
            Box::new(|e| {
                let mut c = color(e);
                c.destination_alpha_blend_factor = metal::BlendFactor::One;
                e.color_attachments[0] = Some(c);
            }),
        ),
        (
            "a blend operation",
            Box::new(|e| {
                let mut c = color(e);
                c.alpha_blend_operation = metal::BlendOperation::Max;
                e.color_attachments[0] = Some(c);
            }),
        ),
        (
            "a write mask",
            Box::new(|e| {
                let mut c = color(e);
                c.write_mask = metal::ColorWriteMask::RED;
                e.color_attachments[0] = Some(c);
            }),
        ),
        (
            "depth",
            Box::new(|e| e.depth_format = Some(metal::PixelFormat::Depth32Float)),
        ),
        (
            "stencil",
            Box::new(|e| e.stencil_format = Some(metal::PixelFormat::Stencil8)),
        ),
        ("samples", Box::new(|e| e.raster_sample_count = 4)),
        (
            "alpha to coverage",
            Box::new(|e| e.alpha_to_coverage = true),
        ),
        ("alpha to one", Box::new(|e| e.alpha_to_one = true)),
        (
            "rasterization",
            Box::new(|e| e.rasterization_enabled = false),
        ),
        (
            "the topology class",
            Box::new(|e| e.input_primitive_topology = metal::PrimitiveTopologyClass::Line),
        ),
        (
            "amplification",
            Box::new(|e| e.max_vertex_amplification_count = 2),
        ),
        (
            "tessellation",
            Box::new(|e| e.tessellation = Some(TessellationDescriptor::default())),
        ),
        (
            "indirect command buffers",
            Box::new(|e| e.support_indirect_command_buffers = true),
        ),
        (
            "a call-stack depth",
            Box::new(|e| e.max_fragment_call_stack_depth = 2),
        ),
        (
            "binary functions",
            Box::new(|e| e.support_adding_vertex_binary_functions = true),
        ),
        (
            "a buffer's mutability",
            Box::new(|e| {
                e.fragment_buffers.insert(0, metal::Mutability::Immutable);
            }),
        ),
        (
            "the rounding mode",
            Box::new(|e| {
                e.texture_write_rounding_mode = metal::TextureWriteRoundingMode::NearestEven
            }),
        ),
        ("the sample mask", Box::new(|e| e.private.sample_mask = 1)),
        (
            "coverage 0.0",
            Box::new(|e| e.private.sample_coverage = 0.0),
        ),
        (
            "coverage -0.0",
            Box::new(|e| e.private.sample_coverage = -0.0),
        ),
        (
            "the alpha test",
            Box::new(|e| e.private.alpha_test_function = 3),
        ),
        (
            "the logic operation",
            Box::new(|e| e.private.logic_operation = 5),
        ),
        (
            "a clip distance",
            Box::new(|e| e.private.clip_distance_enable_mask = 1),
        ),
        (
            "a private flag",
            Box::new(|e| e.private.two_side_enabled = true),
        ),
        (
            "a clamp mask",
            Box::new(|e| e.private.fragment_depth_compare_clamp_mask = 1),
        ),
        (
            "the amplification mode",
            Box::new(|e| e.private.vertex_amplification_mode = 1),
        ),
        (
            "a visibility group",
            Box::new(|e| e.private.explicit_visibility_group_id = 0),
        ),
        (
            "OpenGL mode",
            Box::new(|e| e.private.open_gl_mode_enabled = true),
        ),
    ];
    let mut seen = vec![key];
    for (what, change) in &changes {
        let mut e = d.clone();
        change(&mut e);
        let k = dev.queried_render_descriptor_key(&e);
        assert!(!seen.contains(&k), "{what} changes the key");
        seen.push(k);
    }
}

/// A render pipeline requires `extendedDynamicState` exactly when its graphics state makes a state
/// of `VK_EXT_extended_dynamic_state` dynamic, which it does exactly when the device lists the
/// feature. A 1.2 device that lacks it gets a typed requirement from `required_enables`; one that
/// lists it through the extension is told to enable both; from 1.3 nothing is enabled.
#[test]
fn a_render_pipeline_requires_extended_dynamic_state_exactly_when_it_makes_one_dynamic() {
    use crate::device::requirements::{VkExtension, VkFeature};
    use crate::error::Capability;
    use crate::vk::DynamicState as D;
    const CORE: [D; 7] = [
        D::VIEWPORT,
        D::SCISSOR,
        D::DEPTH_BIAS,
        D::BLEND_CONSTANTS,
        D::STENCIL_COMPARE_MASK,
        D::STENCIL_WRITE_MASK,
        D::STENCIL_REFERENCE,
    ];
    let bc = engine_fixture("stage_io");
    let lib = Library::from_air(&bc).expect("library");
    let vertex = lib.function("stage_io_vertex_position").expect("vertex");
    let mut d = RenderPipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(
        vertex.clone(),
    )));
    d.rasterization_enabled = false;
    let compile = |desc: &DeviceDescription| {
        let dev = Device::from_queries(desc.clone()).expect("device");
        let pipe = dev
            .compile_render_pipeline(&d, &Budget::standard())
            .expect("render pipeline");
        let extended = pipe
            .graphics
            .dynamic_states
            .iter()
            .any(|s| !CORE.contains(s));
        let required = pipe
            .requirements
            .features
            .contains(&VkFeature::ExtendedDynamicState);
        assert_eq!(required, extended, "{:?}", pipe.graphics.dynamic_states);
        assert_eq!(extended, desc.has(VkFeature::ExtendedDynamicState));
        assert_eq!(extended, dev.profile().fields().dynamic_vertex_stride);
        l3(&pipe.stages[0].spirv, &pipe.requirements, &dev);
        pipe
    };
    // Vulkan 1.2 without the extension (`runtime-floor` as a 1.2 context reads it): static states,
    // no requirement.
    let floor = crate::pipeline::testing::description_at_1_2("runtime-floor", false)
        .expect("runtime-floor");
    assert!(!floor.has(VkFeature::ExtendedDynamicState));
    let plain = compile(&floor);
    assert!(plain
        .graphics
        .dynamic_states
        .iter()
        .all(|s| CORE.contains(s)));

    // Vulkan 1.2 with the extension and its feature: the states, the requirement, and both
    // enables; the same device without the feature enabled is told what it lacks.
    let mut extended = floor.clone();
    extended
        .extensions
        .insert(VkExtension::ExtExtendedDynamicState);
    extended.features.insert(VkFeature::ExtendedDynamicState);
    let pipe = compile(&extended);
    assert!(pipe.graphics.dynamic_states.contains(&D::CULL_MODE));
    let enables = extended
        .required_enables(&pipe.requirements)
        .expect("enables");
    assert!(enables.features.contains(&VkFeature::ExtendedDynamicState));
    assert!(enables
        .extensions
        .contains(&VkExtension::ExtExtendedDynamicState));
    assert_eq!(
        floor.required_enables(&pipe.requirements),
        Err(Capability::Feature(VkFeature::ExtendedDynamicState))
    );

    // From Vulkan 1.3 the states are core without a feature member: required, nothing to enable.
    for stem in ["lavapipe", "moltenvk-m3", "runtime-floor"] {
        let desc = description(stem);
        assert!(desc.api_version >= crate::device::requirements::ApiVersion::V1_3);
        let pipe = compile(&desc);
        assert!(
            pipe.graphics.dynamic_states.contains(&D::CULL_MODE),
            "{stem}"
        );
        let enables = desc.required_enables(&pipe.requirements).expect(stem);
        assert!(!enables.features.contains(&VkFeature::ExtendedDynamicState));
        assert!(!enables
            .extensions
            .contains(&VkExtension::ExtExtendedDynamicState));
    }

    // A state no link makes has no guessed requirement.
    let mut unknown = pipe.graphics.clone();
    unknown.dynamic_states.push(D::RASTERIZER_DISCARD_ENABLE);
    assert!(matches!(
        unknown.dynamic_state_features(),
        Err(Error::Internal(e)) if e.kind == InternalKind::Invariant
    ));
}

/// An untessellated vertex pipeline makes its topology and primitive restart dynamic exactly where
/// the profile has both extended dynamic states, by their features and never by the device's
/// version: at Vulkan 1.2 through `VK_EXT_extended_dynamic_state` and
/// `VK_EXT_extended_dynamic_state2` with their features, which it then requires and is told to
/// enable; at 1.2 with either alone, neither is dynamic; from 1.3, where both are core without a
/// feature member, both are dynamic and nothing is enabled.
#[test]
fn a_vertex_pipeline_makes_its_input_assembly_dynamic_exactly_with_both_extended_dynamic_states() {
    use crate::device::requirements::{VkExtension, VkFeature};
    use crate::error::Capability;
    use crate::vk::DynamicState as D;
    let bc = engine_fixture("stage_io");
    let lib = Library::from_air(&bc).expect("library");
    let vertex = lib.function("stage_io_vertex_position").expect("vertex");
    let mut d = RenderPipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(
        vertex.clone(),
    )));
    d.rasterization_enabled = false;
    let compile = |desc: &DeviceDescription| {
        let dev = Device::from_queries(desc.clone()).expect("device");
        dev.compile_render_pipeline(&d, &Budget::standard())
            .expect("render pipeline")
    };
    let assembly = |pipe: &crate::pipeline::RenderPipeline| {
        let states = &pipe.graphics.dynamic_states;
        let topology = states.contains(&D::PRIMITIVE_TOPOLOGY);
        assert_eq!(
            topology,
            states.contains(&D::PRIMITIVE_RESTART_ENABLE),
            "{states:?}"
        );
        assert_eq!(
            topology,
            pipe.requirements
                .features
                .contains(&VkFeature::ExtendedDynamicState2),
            "{states:?}"
        );
        topology
    };
    // `runtime-floor` as a Vulkan 1.2 context reads it, without either extension.
    let floor = crate::pipeline::testing::description_at_1_2("runtime-floor", false)
        .expect("runtime-floor");
    assert!(!floor.has(VkFeature::ExtendedDynamicState));
    assert!(!floor.has(VkFeature::ExtendedDynamicState2));
    assert!(!assembly(&compile(&floor)));
    let with = |extensions: &[(VkExtension, VkFeature)]| {
        let mut desc = floor.clone();
        for &(extension, feature) in extensions {
            desc.extensions.insert(extension);
            desc.features.insert(feature);
        }
        desc
    };
    let first = (
        VkExtension::ExtExtendedDynamicState,
        VkFeature::ExtendedDynamicState,
    );
    let second = (
        VkExtension::ExtExtendedDynamicState2,
        VkFeature::ExtendedDynamicState2,
    );
    // Either alone: the input assembly stays static.
    assert!(!assembly(&compile(&with(&[first]))));
    assert!(!assembly(&compile(&with(&[second]))));
    // Both, at Vulkan 1.2: dynamic, required, and both enabled.
    let both = with(&[first, second]);
    let pipe = compile(&both);
    assert!(assembly(&pipe));
    let enables = both.required_enables(&pipe.requirements).expect("enables");
    assert!(enables.features.contains(&VkFeature::ExtendedDynamicState2));
    assert!(enables
        .extensions
        .contains(&VkExtension::ExtExtendedDynamicState2));
    assert_eq!(
        with(&[first]).required_enables(&pipe.requirements),
        Err(Capability::Feature(VkFeature::ExtendedDynamicState2))
    );
    // From Vulkan 1.3: dynamic, nothing to enable.
    for stem in ["lavapipe", "moltenvk-m3", "runtime-floor"] {
        let desc = description(stem);
        let pipe = compile(&desc);
        assert!(assembly(&pipe), "{stem}");
        let enables = desc.required_enables(&pipe.requirements).expect(stem);
        assert!(!enables.features.contains(&VkFeature::ExtendedDynamicState2));
        assert!(!enables
            .extensions
            .contains(&VkExtension::ExtExtendedDynamicState2));
    }
}

/// A render pipeline whose fragment function reads its color attachment reads the input
/// attachment without rasterization-order access on every device, lavapipe (which has
/// `rasterizationOrderColorAttachmentAccess`) included, with the ordered pixel interlock or not:
/// the consumer's barriers order it between draws alone, a blend is the device's, and its fragment
/// stage records `PrecisionNote::UnorderedFetchWithinDraw`. A raster order group on the color
/// input (`fetch_ordered`) orders that read alone: no interlock, noted. No requirement names
/// either feature.
#[test]
fn a_framebuffer_fetch_pipeline_is_ordered_between_draws_on_every_device() {
    use crate::device::requirements::VkFeature;
    use crate::pipeline::{PrecisionNote, RenderPipeline};
    const ORDERED: VkFeature = VkFeature::RasterizationOrderColorAttachmentAccess;
    const INTERLOCK: VkFeature = VkFeature::FragmentShaderPixelInterlock;
    let (io, fetch) = (engine_fixture("stage_io"), engine_fixture("fragment_fetch"));
    let vertex = Library::from_air(&io)
        .expect("library")
        .function("stage_io_vertex_position")
        .expect("vertex");
    let fragment = Library::from_air(&fetch)
        .expect("library")
        .function("fetch_scalar")
        .expect("fragment");
    let mut d =
        RenderPipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(vertex)));
    d.fragment = Some(StageSource::Function(FunctionDescriptor::new(fragment)));
    d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(metal::PixelFormat::R32Float));
    // Blended, adding the destination.
    let mut blended = d.clone();
    if let Some(c) = blended.color_attachments[0].as_mut() {
        c.blending_enabled = true;
        c.destination_rgb_blend_factor = metal::BlendFactor::One;
    }
    let mut grouped = d.clone();
    grouped.fragment = Some(StageSource::Function(FunctionDescriptor::new(
        Library::from_air(&fetch)
            .expect("library")
            .function("fetch_ordered")
            .expect("fragment"),
    )));
    let compile = |desc: &DeviceDescription, d: &RenderPipelineDescriptor| {
        let dev = Device::from_queries(desc.clone()).expect("device");
        let pipe = dev.compile_render_pipeline(d, &Budget::standard())?;
        for s in &pipe.stages {
            l3(&s.spirv, &pipe.requirements, &dev);
        }
        desc.required_enables(&pipe.requirements)
            .expect("the requirements are the device's");
        Ok::<RenderPipeline, Error>(pipe)
    };

    let unordered = |pipe: &RenderPipeline| {
        (pipe.stages.iter())
            .filter(|s| s.stage == vk::ShaderStage::FRAGMENT)
            .any(|s| {
                s.precision_notes
                    .contains(&PrecisionNote::UnorderedFetchWithinDraw)
            })
    };
    let lavapipe = description("lavapipe");
    assert!(lavapipe.has(ORDERED) && lavapipe.has(INTERLOCK));
    let mut without = lavapipe.clone();
    without.features.remove(&INTERLOCK);
    for desc in [&lavapipe, &without] {
        for pd in [&d, &blended, &grouped] {
            let pipe = compile(desc, pd).expect("unordered");
            assert!(unordered(&pipe));
            assert_eq!(crate::pipeline::testing::fetched_colors(&pipe), [0]);
            for f in [ORDERED, INTERLOCK] {
                assert!(!pipe.requirements.features.contains(&f), "{f:?}");
            }
        }
    }
}

/// Under the identity domains (rt's, on a device without the pixel interlock), a color read takes
/// no input attachment and no descriptor: the fragment fetches the
/// sampled-texture array's element pushed for the attachment (`PushField::FetchedColor`), in the
/// attachment's own numeric class (an unsigned read of a signed-integer attachment as `int`, which
/// the element's view takes), noted `UnorderedFetchWithinDraw`. A read of another class than the
/// attachment's is Metal's pipeline error, at link.
#[test]
fn an_identity_fetch_reads_its_attachments_pushed_texture_in_the_attachments_class() {
    use crate::device::requirements::VkFeature;
    use crate::error::MetalAnswer;
    use crate::pipeline::sym::{PushField, SampledType, Stage};
    use crate::pipeline::{PrecisionNote, RenderPipeline};
    let (io, fetch, count) = (
        engine_fixture("stage_io"),
        engine_fixture("fragment_fetch"),
        engine_fixture("exf_fetch_count"),
    );
    let function = |bytes: &[u8], name: &str| {
        StageSource::Function(FunctionDescriptor::new(
            (Library::from_air(bytes).expect("library").function(name)).expect(name),
        ))
    };
    let pipeline = |fragment: StageSource, format: metal::PixelFormat| {
        let mut d = RenderPipelineDescriptor::new(function(&io, "stage_io_vertex_position"));
        d.fragment = Some(fragment);
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(format));
        d
    };
    let mut without = description("lavapipe");
    without
        .features
        .remove(&VkFeature::FragmentShaderPixelInterlock);
    let dev = Device::from_queries(without).expect("device");
    let compile =
        |d: &RenderPipelineDescriptor| dev.compile_render_pipeline(d, &Budget::standard());
    let fetched = |pipe: &RenderPipeline| -> Vec<PushField> {
        (pipe.interface.push.iter())
            .filter(|p| p.stage == Stage::Fragment)
            .flat_map(|p| p.fields.iter().map(|f| f.field))
            .filter(|f| matches!(f, PushField::FetchedColor { .. }))
            .collect()
    };
    for (fragment, format, texels) in [
        (
            "fetch_scalar",
            metal::PixelFormat::R32Float,
            SampledType::Float,
        ),
        (
            "exf_fetch_count",
            metal::PixelFormat::RGBA32Uint,
            SampledType::Uint,
        ),
        (
            "exf_fetch_count",
            metal::PixelFormat::RGBA32Sint,
            SampledType::Sint,
        ),
    ] {
        let bytes = match fragment {
            "fetch_scalar" => &fetch,
            _ => &count,
        };
        let pipe = compile(&pipeline(function(bytes, fragment), format))
            .unwrap_or_else(|e| panic!("{fragment} {format:?}: {e:?}"));
        assert_eq!(
            fetched(&pipe),
            [PushField::FetchedColor { color: 0, texels }],
            "{fragment} {format:?}: the element pushed for attachment 0, of its class"
        );
        assert!(
            (pipe.layout.sets.iter())
                .filter(|s| s.set == 0)
                .all(|s| s.bindings.is_empty()),
            "{fragment} {format:?}: no descriptor in set 0"
        );
        let fragment_stage = (pipe.stages.iter())
            .find(|s| s.stage == vk::ShaderStage::FRAGMENT)
            .expect("a fragment stage");
        assert!(fragment_stage
            .precision_notes
            .contains(&PrecisionNote::UnorderedFetchWithinDraw));
        for s in &pipe.stages {
            l3(&s.spirv, &pipe.requirements, &dev);
        }
    }
    for (fragment, format) in [
        ("fetch_scalar", metal::PixelFormat::R32Uint),
        ("exf_fetch_count", metal::PixelFormat::RGBA32Float),
    ] {
        let bytes = match fragment {
            "fetch_scalar" => &fetch,
            _ => &count,
        };
        match compile(&pipeline(function(bytes, fragment), format)) {
            Err(Error::InvalidDescriptor(DescriptorError::ColorAttachment { index, metal })) => {
                assert_eq!((index, metal), (0, MetalAnswer::NilWithError), "{fragment}")
            }
            other => panic!("{fragment} {format:?}: {:?}", other.map(|_| ())),
        }
    }
}

/// A colour the fragment function reads and never writes reaches no input attachment: `fetch_blend` reads its colour 2 through the element pushed for it
/// (`PushField::FetchedColor`). An `A8Unorm` attachment there, held in red on lavapipe (no
/// `A8_UNORM` image), links: the element's view presents Metal's `(0, 0, 0, a)`, which the
/// function reads with no alpha-in-red conversion and records in no alpha-in-red set, so link's
/// set and the function's agree. (Before, the function converted and recorded it, link's set left
/// it out, and the pipeline was refused `NeedsInput(ColorWrites)`.)
#[test]
fn an_identity_fetch_of_an_alpha_held_in_red_reads_through_the_view() {
    use crate::device::requirements::VkFeature;
    use crate::pipeline::sym::{PushField, SampledType, Stage};
    let (io, fetch) = (engine_fixture("stage_io"), engine_fixture("fragment_fetch"));
    let function = |bytes: &[u8], name: &str| {
        StageSource::Function(FunctionDescriptor::new(
            (Library::from_air(bytes).expect("library").function(name)).expect(name),
        ))
    };
    let mut without = description("lavapipe");
    without
        .features
        .remove(&VkFeature::FragmentShaderPixelInterlock);
    let dev = Device::from_queries(without).expect("device");
    assert!(
        metal::format::alpha_in_red(metal::PixelFormat::A8Unorm, dev.profile()),
        "lavapipe's profile holds an A8_UNORM image"
    );
    let mut d = RenderPipelineDescriptor::new(function(&io, "stage_io_vertex_position"));
    d.fragment = Some(function(&fetch, "fetch_blend"));
    let formats = [
        metal::PixelFormat::RGBA16Float,
        metal::PixelFormat::RGBA32Uint,
        metal::PixelFormat::A8Unorm,
    ];
    for (i, format) in formats.into_iter().enumerate() {
        d.color_attachments[i] = Some(ColorAttachmentDescriptor::new(format));
    }
    let pipe = (dev.compile_render_pipeline(&d, &Budget::standard()))
        .unwrap_or_else(|e| panic!("fetch_blend with an A8Unorm colour 2: {e:?}"));
    let fetched: Vec<PushField> = (pipe.interface.push.iter())
        .filter(|p| p.stage == Stage::Fragment)
        .flat_map(|p| p.fields.iter().map(|f| f.field))
        .filter(|f| matches!(f, PushField::FetchedColor { .. }))
        .collect();
    assert!(
        fetched.contains(&PushField::FetchedColor {
            color: 2,
            texels: SampledType::Float
        }),
        "{fetched:?}"
    );
    for s in &pipe.stages {
        l3(&s.spirv, &pipe.requirements, &dev);
    }
}

/// The SPIR-V `OpTypeImage`s of `words` as `(dim, arrayed, ms)` operand triples, and whether a
/// variable is decorated `BuiltIn SampleId`.
fn images_and_sample_id(words: &[u32]) -> (Vec<(u32, u32, u32)>, bool) {
    const TYPE_IMAGE: u32 = crate::spv::Op::TypeImage as u32;
    const DECORATE: u32 = crate::spv::Op::Decorate as u32;
    const BUILT_IN: u32 = 11;
    const SAMPLE_ID: u32 = 18;
    let mut images = Vec::new();
    let mut sample_id = false;
    let mut at = 5;
    while at < words.len() {
        let (count, op) = ((words[at] >> 16) as usize, words[at] & 0xFFFF);
        let inst = &words[at..at + count.max(1)];
        match op {
            TYPE_IMAGE => images.push((inst[3], inst[5], inst[6])),
            DECORATE if inst.get(2..4) == Some(&[BUILT_IN, SAMPLE_ID]) => sample_id = true,
            _ => {}
        }
        at += count.max(1);
    }
    (images, sample_id)
}

/// Metal runs a function that reads a color attachment of a multisampled pass once per covered
/// sample, reading its own sample. Compiled for a pipeline of 4 samples, the fragment reads each
/// color at its `SampleId` (which runs it once per covered sample under sample shading) through a
/// multisampled 2D element of the sampled-texture array (`lower::fragment::color`), unordered
/// within a draw (noted). Where the device lacks sample-rate shading, the refusal names it;
/// `[[sample_mask]]` in is the pixel's coverage, which no device gives a per-sample invocation. One sample compiles as before: no `SampleId`, a single-sample 2D image.
#[test]
fn a_multisampled_framebuffer_fetch_reads_each_samples_own_color() {
    use crate::device::requirements::VkFeature;
    use crate::error::Capability;
    use crate::pipeline::{PrecisionNote, RenderPipeline};
    const DIM_2D: u32 = 1;
    let (io, blend, ms) = (
        engine_fixture("stage_io"),
        engine_fixture("exf_fetch_blend"),
        engine_fixture("msf_fetch_ms"),
    );
    let vertex = Library::from_air(&io)
        .expect("library")
        .function("stage_io_vertex_position")
        .expect("vertex");
    let blend = Library::from_air(&blend).expect("library");
    let ms = Library::from_air(&ms).expect("library");
    let descriptor = |lib: &Library, entry: &str, samples: u32| {
        let mut d = RenderPipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(
            vertex.clone(),
        )));
        d.fragment = Some(StageSource::Function(FunctionDescriptor::new(
            lib.function(entry).expect("fragment"),
        )));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(
            metal::PixelFormat::RGBA32Float,
        ));
        d.raster_sample_count = samples;
        d
    };
    let compile = |desc: &DeviceDescription, d: &RenderPipelineDescriptor| {
        let dev = Device::from_queries(desc.clone()).expect("device");
        let pipe = dev.compile_render_pipeline(d, &Budget::standard())?;
        for s in &pipe.stages {
            l3(&s.spirv, &pipe.requirements, &dev);
        }
        desc.required_enables(&pipe.requirements)
            .expect("the requirements are the device's");
        Ok::<RenderPipeline, Error>(pipe)
    };
    let fragment_words = |pipe: &RenderPipeline| pipe.stages[1].spirv.to_vec();
    let refusal = |r: Result<RenderPipeline, Error>| match r {
        Err(Error::Unsupported(u)) => (u.feature, u.needs),
        other => panic!("{:?}", other.map(|_| ())),
    };
    let unordered = |pipe: &RenderPipeline| {
        pipe.stages[1]
            .precision_notes
            .contains(&PrecisionNote::UnorderedFetchWithinDraw)
    };

    // The fetched color's own sample, ordered between draws alone.
    let lavapipe = description("lavapipe");
    {
        let desc = &lavapipe;
        let pipe = compile(desc, &descriptor(&blend, "exf_fetch_blend", 4)).expect("four");
        assert_eq!(crate::pipeline::testing::fetched_colors(&pipe), [0]);
        assert!(unordered(&pipe));
        assert_eq!(
            pipe.graphics.rasterization_samples,
            vk::SampleCountFlags::COUNT_4
        );
        assert!(pipe
            .requirements
            .features
            .contains(&VkFeature::SampleRateShading));
        assert_eq!(
            images_and_sample_id(&fragment_words(&pipe)),
            (vec![(DIM_2D, 0, 1)], true)
        );
        let one = compile(desc, &descriptor(&blend, "exf_fetch_blend", 1)).expect("one");
        assert_eq!(
            images_and_sample_id(&fragment_words(&one)),
            (vec![(DIM_2D, 0, 0)], false)
        );
        // The returned mask and alpha to coverage stay the fixed function's.
        compile(desc, &descriptor(&ms, "msf_fetch_mask_out", 4)).expect("mask out");
    }
    // Without sample-rate shading no form reads a sample.
    {
        let mut no_rate = lavapipe.clone();
        no_rate.features.remove(&VkFeature::SampleRateShading);
        let (feature, needs) =
            refusal(compile(&no_rate, &descriptor(&blend, "exf_fetch_blend", 4)));
        assert_eq!(feature, Feature::FramebufferFetch);
        let Needs::AnyOf(alternatives) = needs else {
            panic!("{needs:?}");
        };
        assert!(alternatives
            .iter()
            .flatten()
            .any(|c| *c == Capability::Feature(VkFeature::SampleRateShading)));
    }
    // `[[sample_mask]]` in beside a fetch reads the pixel's coverage (measured): no device.
    {
        assert_eq!(
            refusal(compile(&lavapipe, &descriptor(&ms, "msf_fetch_mask_in", 4))),
            (Feature::PixelCoverageAtSampleRate, Needs::NotRepresentable)
        );
    }
}

/// A render pipeline requires `independentBlend` exactly when the elements of its `pAttachments`
/// differ, and `dualSrcBlend` exactly when a blend reads the second output. `exf2_skip_one` writes
/// color attachments 0 and 2, not 1: on `lavapipe` attachment 1 is masked and the feature required
/// (and enabled); on `runtime-floor` without the feature, every element is identical, an absent
/// attachment 1's included, and a written attachment that blends differently is refused typed. A
/// blend of one and zero, added, of an attachment whose channels convert by a rule other than the
/// device's (`HeldColor::rules`) takes no Vulkan blend, so it differs from no other element.
#[test]
fn a_render_pipeline_requires_the_blend_features_its_attachments_need() {
    use crate::device::requirements::VkFeature;
    use crate::error::{Capability, Unsupported};
    use crate::pipeline::RenderPipeline;
    const INDEPENDENT: VkFeature = VkFeature::IndependentBlend;
    let (io, skip) = (engine_fixture("stage_io"), engine_fixture("exf2_skip_one"));
    let io = Library::from_air(&io).expect("library");
    let vertex = io.function("stage_io_vertex_position").expect("vertex");
    let fragment = Library::from_air(&skip)
        .expect("library")
        .function("exf2_skip_one")
        .expect("fragment");
    let descriptor = |fragment: &crate::library::Function, middle: bool| {
        let mut d = RenderPipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(
            vertex.clone(),
        )));
        d.fragment = Some(StageSource::Function(FunctionDescriptor::new(
            fragment.clone(),
        )));
        let rgba8 = ColorAttachmentDescriptor::new(metal::PixelFormat::RGBA8Unorm);
        d.color_attachments[0] = Some(rgba8);
        d.color_attachments[1] = middle.then_some(rgba8);
        d.color_attachments[2] = Some(ColorAttachmentDescriptor::new(
            metal::PixelFormat::RGBA32Uint,
        ));
        d
    };
    let compile = |desc: &DeviceDescription, d: &RenderPipelineDescriptor| {
        let dev = Device::from_queries(desc.clone()).expect("device");
        let pipe = dev.compile_render_pipeline(d, &Budget::standard())?;
        let enables = desc
            .required_enables(&pipe.requirements)
            .expect("the requirements are the device's");
        assert_eq!(
            enables.features.contains(&INDEPENDENT),
            pipe.requirements.features.contains(&INDEPENDENT)
        );
        for s in &pipe.stages {
            l3(&s.spirv, &pipe.requirements, &dev);
        }
        Ok::<RenderPipeline, Error>(pipe)
    };
    let masks = |pipe: &RenderPipeline| -> Vec<vk::ColorComponentFlags> {
        pipe.graphics
            .color_blend_attachments()
            .into_iter()
            .map(|(mask, _)| mask)
            .collect()
    };
    let all = vk::ColorComponentFlags::R
        | vk::ColorComponentFlags::G
        | vk::ColorComponentFlags::B
        | vk::ColorComponentFlags::A;
    let none = vk::ColorComponentFlags::empty();
    let lavapipe = description("lavapipe");
    assert!(lavapipe.has(INDEPENDENT));
    // `runtime-floor` without `independentBlend`, which the runtime's floor requires.
    let mut floor = description("runtime-floor");
    floor.features.remove(&INDEPENDENT);

    // The unwritten attachment.
    let d = descriptor(&fragment, true);
    let pipe = compile(&lavapipe, &d).expect("lavapipe");
    assert_eq!(masks(&pipe), [all, none, all]);
    assert!(pipe.requirements.features.contains(&INDEPENDENT));
    let pipe = compile(&floor, &d).expect("the floor");
    assert_eq!(masks(&pipe), [all, all, all]);
    assert!(!pipe.requirements.features.contains(&INDEPENDENT));
    // An absent attachment 1: its element is the others'.
    let d = descriptor(&fragment, false);
    for (stem, desc) in [("lavapipe", &lavapipe), ("the floor", &floor)] {
        let pipe = compile(desc, &d).expect(stem);
        assert!(pipe.graphics.color_attachments[1].is_none());
        assert_eq!(masks(&pipe), [all, all, all], "{stem}");
        assert!(!pipe.requirements.features.contains(&INDEPENDENT), "{stem}");
    }
    // Attachment 0 blends with (one, zero, add), which lavapipe's `RGBA8Unorm` write rounds in
    // the function: no Vulkan blend, so every element is the same.
    let mut d = descriptor(&fragment, false);
    if let Some(a) = d.color_attachments[0].as_mut() {
        a.blending_enabled = true;
    }
    let pipe = compile(&lavapipe, &d).expect("lavapipe");
    let blend = |pipe: &RenderPipeline, at: usize| {
        pipe.graphics.color_attachments[at]
            .as_ref()
            .expect("attachment")
            .blend
    };
    assert_eq!(blend(&pipe, 0), None);
    assert!(!pipe.requirements.features.contains(&INDEPENDENT));
    // Attachment 0 blends over the destination, attachment 2 does not.
    if let Some(a) = d.color_attachments[0].as_mut() {
        a.destination_rgb_blend_factor = metal::BlendFactor::OneMinusSourceAlpha;
    }
    let pipe = compile(&lavapipe, &d).expect("lavapipe");
    assert!(blend(&pipe, 0).is_some());
    assert_eq!(blend(&pipe, 2), None);
    assert!(pipe.requirements.features.contains(&INDEPENDENT));
    // Refused at attachment 2, whose state differs from attachment 0's.
    let at_2 = crate::error::Location::render_pipeline()
        .with_attachment(crate::error::Attachment::Color(2));
    // The refusal names attachment 2's pixel format.
    let mut refused = Unsupported::needs(
        Feature::IndependentBlending,
        Capability::Feature(INDEPENDENT),
    )
    .at(at_2);
    refused.attachment_format = d.color_attachments[2].as_ref().map(|a| a.pixel_format);
    assert!(refused.attachment_format.is_some());
    assert_eq!(
        compile(&floor, &d).unwrap_err(),
        Error::Unsupported(refused)
    );

    // Dual-source blending: required exactly when a factor reads the second output.
    let dual = io
        .function("stage_io_fragment_dual_source")
        .expect("fragment");
    for (factor, required) in [
        (metal::BlendFactor::Source1Alpha, true),
        (metal::BlendFactor::SourceAlpha, false),
    ] {
        let mut d = descriptor(&dual, false);
        d.color_attachments[2] = None;
        if let Some(a) = d.color_attachments[0].as_mut() {
            a.blending_enabled = true;
            a.source_rgb_blend_factor = factor;
        }
        let pipe = compile(&lavapipe, &d).expect("lavapipe");
        assert_eq!(
            pipe.requirements
                .features
                .contains(&VkFeature::DualSrcBlend),
            required,
            "{factor:?}"
        );
    }
}

/// A `Function` vertex stage's key includes the vertex-fetch projection over the attributes it
/// reads, and only those: an unread descriptor attribute does not change it, a missing one is an
/// invalid descriptor.
#[test]
fn a_vertex_key_projects_the_attributes_it_reads() {
    let bc = engine_fixture("stage_io");
    let dev = device("moltenvk-m3");
    let vertex = Library::from_air(&bc)
        .expect("library")
        .function("stage_io_vertex")
        .expect("vertex");
    let fd = FunctionDescriptor::new(vertex);
    // The fixture declares float3 / half2 at 0 and 1, ushort2 / uchar4 at 4 and 7; the
    // descriptor gives each attribute a format of its declared class.
    use metal::VertexFormat as V;
    let read = [
        (0u32, V::Float3),
        (1, V::Half2),
        (4, V::UShort2),
        (7, V::UChar4),
    ];
    let mut d = RenderPipelineDescriptor::new(StageSource::Function(fd.clone()));
    d.rasterization_enabled = false;
    d.vertex_descriptor = Some(vertex_descriptor(&read));
    let keys = dev
        .render_pipeline_key(&d, &Budget::standard())
        .expect("keys");
    let expected = crate::pipeline::link::vertex::vertex_fetch_projection(
        d.vertex_descriptor.as_ref(),
        &{
            use crate::lower::stage_io::fetch::AttributeClass::{Float, Int};
            [(0, Float), (1, Float), (4, Int), (7, Int)].into()
        },
        dev.profile(),
    )
    .expect("projection");
    let mut inp = LoweringInputs::new();
    inp.vertex_fetch = Some(expected);
    assert_eq!(keys.vertex, dev.function_compile_key(&fd, &inp));
    assert_ne!(
        keys.vertex,
        dev.function_compile_key(&fd, &LoweringInputs::new())
    );

    let mut wider = d.clone();
    let mut wide = read.to_vec();
    wide.push((9, V::Float4));
    wider.vertex_descriptor = Some(vertex_descriptor(&wide));
    let wider_keys = dev
        .render_pipeline_key(&wider, &Budget::standard())
        .expect("keys");
    assert_eq!(wider_keys.vertex, keys.vertex);
    assert_ne!(wider_keys.pipeline, keys.pipeline);

    let mut missing = d.clone();
    missing.vertex_descriptor = Some(vertex_descriptor(&read[..3]));
    assert_eq!(
        dev.render_pipeline_key(&missing, &Budget::standard()),
        Err(Error::InvalidDescriptor(DescriptorError::VertexAttribute {
            attribute: 7
        }))
    );

    // A float format feeding the `uint` attribute 4 is an invalid descriptor, as on Metal.
    let mut mismatched = d.clone();
    let mut classes = read.to_vec();
    classes[2].1 = V::Float2;
    mismatched.vertex_descriptor = Some(vertex_descriptor(&classes));
    assert_eq!(
        dev.render_pipeline_key(&mismatched, &Budget::standard()),
        Err(Error::InvalidDescriptor(DescriptorError::VertexAttribute {
            attribute: 4
        }))
    );
}

/// A vertex function and a fragment function that each read a word-typed constant global through
/// a byte pointer (punned), so each keeps its global in its own constant blob: bytes 1-4 for the
/// vertex stage, 5-12 for the fragment stage.
const STAGE_BLOBS: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

@vt = internal addrspace(2) constant [1 x i32] [i32 67305985], align 4
@ft = internal addrspace(2) constant [2 x i32] [i32 134678021, i32 202050057], align 4

define <4 x float> @blob_vertex(i32 %vid) {
entry:
  %k = and i32 %vid, 3
  %b = getelementptr inbounds i8, ptr addrspace(2) @vt, i32 %k
  %byte = load i8, ptr addrspace(2) %b, align 1
  %z = zext i8 %byte to i32
  %f = uitofp i32 %z to float
  %v = insertelement <4 x float> <float poison, float 0.0, float 0.0, float 1.0>, float %f, i64 0
  ret <4 x float> %v
}

define <4 x float> @blob_fragment(<4 x float> %pos) {
entry:
  %x = extractelement <4 x float> %pos, i64 0
  %xi = fptoui float %x to i32
  %k = and i32 %xi, 7
  %b = getelementptr inbounds i8, ptr addrspace(2) @ft, i32 %k
  %byte = load i8, ptr addrspace(2) %b, align 1
  %z = zext i8 %byte to i32
  %f = uitofp i32 %z to float
  %v = insertelement <4 x float> <float poison, float 0.0, float 0.0, float 1.0>, float %f, i64 0
  ret <4 x float> %v
}

!air.vertex = !{!0}
!air.fragment = !{!5}
!0 = !{ptr @blob_vertex, !1, !3}
!1 = !{!2}
!2 = !{!"air.position", !"air.arg_type_name", !"float4"}
!3 = !{!4}
!4 = !{i32 0, !"air.vertex_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"vid"}
!5 = !{ptr @blob_fragment, !6, !8}
!6 = !{!7}
!7 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!8 = !{!9}
!9 = !{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"position"}
"#;

/// A render pipeline whose vertex and fragment stages both carry constant data compiles, each
/// stage's module holding its own blob, and the pipeline round-trips through its cache encoding.
#[test]
fn each_stage_carries_its_own_constant_blob() {
    use crate::cache::PipelineArtifact;
    use crate::pipeline::artifact::RenderPipeline;

    let bc = llvm_assemble_text(STAGE_BLOBS);
    let lib = Library::from_air(&bc).expect("library");
    let vertex = lib.function("blob_vertex").expect("vertex");
    let fragment = lib.function("blob_fragment").expect("fragment");
    for stem in ["moltenvk-m3", "runtime-floor", "lavapipe"] {
        let dev = device(stem);
        let mut d = RenderPipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(
            vertex.clone(),
        )));
        d.fragment = Some(StageSource::Function(FunctionDescriptor::new(
            fragment.clone(),
        )));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(
            metal::PixelFormat::RGBA8Unorm,
        ));
        let pipe = dev
            .compile_render_pipeline(&d, &Budget::standard())
            .expect(stem);
        assert_eq!(pipe.stages.len(), 2, "{stem}");
        for s in &pipe.stages {
            l3(&s.spirv, &pipe.requirements, &dev);
        }
        let back = RenderPipeline::from_bytes(&pipe.to_bytes(), &dev).expect("decode");
        assert_eq!(back, pipe, "{stem}");
    }
}

/// The linked functions a module's references reach are decoded once per module (here three
/// functions of one module and one of another are two decodes), a value for a constant the module
/// does not declare is ignored, and a module that does not decode is recorded for canonicalization,
/// which refuses it only at a surviving call.
#[test]
fn linked_functions_decode_once_per_module_and_defer_their_errors() {
    use super::{linked_modules, LinkedSource, Shared};
    let (caller, functions) = (
        engine_fixture("linked_visible_caller"),
        engine_fixture("linked_visible_functions"),
    );
    let m = &mut Meter::new(&Budget::default());
    let abi = crate::air::decode(&caller, m).expect("decode").abi;
    let none = FunctionConstantValues::defaults();
    let named = FunctionConstantValues::defaults().with_name(
        "undeclared",
        FunctionConstantValue::new(metal::DataType::UInt, 1u32.to_le_bytes()),
    );
    let garbage = [0u8; 16];
    let linked = [
        LinkedSource::new("linked_scale", &functions, &none),
        LinkedSource::new("linked_blend", &functions, &named),
        LinkedSource::new("linked_sample", &functions, &none),
        LinkedSource::new("linked_offset", &caller, &none),
        // The same function listed again is one function.
        LinkedSource::new("linked_scale", &functions, &none),
        // Nothing references it: never decoded.
        LinkedSource::new("unreferenced", &garbage, &none),
    ];
    let modules = linked_modules(&abi, &linked, Shared::Nothing, m).expect("linked modules");
    let names = |i: usize| {
        modules[i]
            .functions
            .iter()
            .map(|f| String::from_utf8_lossy(&f.name).into_owned())
            .collect::<Vec<_>>()
    };
    assert_eq!(modules.len(), 2);
    assert_eq!(names(0), ["linked_scale", "linked_blend", "linked_sample"]);
    assert_eq!(names(1), ["linked_offset"]);
    assert!(modules.iter().all(|l| l.code.is_ok()));
    // `undeclared` names no constant of the module: ignored, as Metal ignores it.
    assert_eq!(modules[0].functions[1].constants, Default::default());
    // A referenced function whose module does not decode is recorded too.
    let broken = [LinkedSource::new("linked_scale", &garbage, &none)];
    let modules = linked_modules(&abi, &broken, Shared::Nothing, m).expect("linked modules");
    assert_eq!(modules.len(), 1);
    assert!(matches!(
        modules[0].code,
        Err(crate::air::error::Error::InvalidInput(_))
    ));
}

/// On a portability-subset device a render pipeline's requirements name the subset's features it
/// relies on: `constantAlphaColorBlendFactors` for a constant-alpha RGB blend factor and
/// `vertexAttributeAccessBeyondStride` for a fixed-function attribute ending past its stride.
/// The Khronos reader takes them from MoltenVK's capture (which withholds `samplerMipLodBias`);
/// a device without the subset neither lists nor needs them. Where the subset withholds one, the
/// requirements never name it (the blend under an empty mask is dropped, a per-bind stride left
/// to the consumer), so they stay within the profile, and a static stride's attribute past its
/// stride is pulled. The pipelines compile under the identity domains, the
/// runtime's, the only ones where an attribute is fetched in fixed function.
#[test]
fn a_render_pipeline_requires_the_portability_features_it_uses() {
    use crate::device::requirements::{VkExtension, VkFeature};
    let io = engine_fixture("stage_io");
    let io = Library::from_air(&io).expect("library");
    let alpha = VkFeature::ConstantAlphaColorBlendFactors;
    let beyond = VkFeature::VertexAttributeAccessBeyondStride;
    let portability = [
        alpha,
        beyond,
        VkFeature::SamplerMipLodBias,
        VkFeature::MutableComparisonSamplers,
        VkFeature::ShaderSampleRateInterpolationFunctions,
    ];
    let mvk = description("moltenvk-m3");
    assert!(mvk.extensions.contains(&VkExtension::KhrPortabilitySubset));
    assert_eq!(
        portability.map(|f| mvk.features.contains(&f)),
        [true, true, false, true, true]
    );
    let lavapipe = description("lavapipe");
    assert!(portability.iter().all(|f| !lavapipe.features.contains(f)));
    let without = |f: VkFeature| {
        let mut d = mvk.clone();
        d.features.remove(&f);
        d
    };
    // Every pipeline that compiles requires only what its device enabled.
    let compile = |desc: &DeviceDescription, d: &RenderPipelineDescriptor| {
        let dev = Device::from_queries(desc.clone()).expect("device");
        dev.compile_render_pipeline(d, &Budget::standard())
            .map(|p| {
                assert_eq!(dev.profile().check(&p.requirements), Ok(()));
                (p.requirements.features, p.vertex_input)
            })
    };

    let position = io.function("stage_io_vertex_position").expect("vertex");
    let mut blended = ColorAttachmentDescriptor::new(metal::PixelFormat::RGBA8Unorm);
    blended.blending_enabled = true;
    blended.source_rgb_blend_factor = metal::BlendFactor::BlendAlpha;
    let mut d =
        RenderPipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(position)));
    d.color_attachments[0] = Some(blended);
    let (features, _) = compile(&mvk, &d).expect("moltenvk-m3");
    assert!(features.contains(&alpha));
    let (features, _) = compile(&lavapipe, &d).expect("lavapipe");
    assert!(!features.contains(&alpha));
    // Without a fragment function the attachment's mask is empty, so where the subset withholds
    // the factor the blend is dropped (link refuses it on a written attachment).
    let (features, _) = compile(&without(alpha), &d).expect("withheld");
    assert!(!features.contains(&alpha));

    // The fixture's float3 / half2 at 0 and 1, ushort2 / uchar4 at 4 and 7: the float3 takes
    // bytes [8, 20) of a 16-byte element.
    use metal::VertexFormat as V;
    let attributes = io.function("stage_io_vertex").expect("vertex");
    let mut vd = vertex_descriptor(&[(1, V::Half2), (4, V::UShort2), (7, V::UChar4)]);
    vd.layouts
        .insert(1, VertexBufferLayoutDescriptor::new(Some(16)));
    vd.attributes
        .insert(0, VertexAttributeDescriptor::new(V::Float3, 8, 1));
    let mut d =
        RenderPipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(attributes)));
    d.rasterization_enabled = false;
    d.vertex_descriptor = Some(vd);
    let fixed = |vi: &crate::pipeline::VertexInputState| vi.pulled.iter().all(|p| p.attribute != 0);
    let (features, vi) = compile(&mvk, &d).expect("moltenvk-m3");
    assert!(features.contains(&beyond) && fixed(&vi));
    let (features, vi) = compile(&lavapipe, &d).expect("lavapipe");
    assert!(!features.contains(&beyond) && fixed(&vi));
    let (features, vi) = compile(&without(beyond), &d).expect("withheld");
    assert!(!features.contains(&beyond) && !fixed(&vi));

    // A per-bind stride is the bind's: the pipeline relies on the feature where the device has
    // it, and where the subset withholds it the consumer pulls a stride below the attribute's end,
    // so the requirements do not name it.
    let mut per_bind = d.clone();
    if let Some(vd) = per_bind.vertex_descriptor.as_mut() {
        vd.layouts
            .insert(1, VertexBufferLayoutDescriptor::new(None));
    }
    let (features, vi) = compile(&mvk, &per_bind).expect("moltenvk-m3");
    assert!(features.contains(&beyond) && fixed(&vi));
    let (features, vi) = compile(&without(beyond), &per_bind).expect("withheld");
    assert!(!features.contains(&beyond) && fixed(&vi));
    let (features, _) = compile(&lavapipe, &per_bind).expect("lavapipe");
    assert!(!features.contains(&beyond));
}

/// A multisampled render pipeline's requirements name the framebuffer sample counts its
/// attachments need, which the device it compiled for provides.
#[test]
fn a_render_pipeline_requires_its_framebuffer_sample_counts() {
    use crate::device::requirements::VkProperty;
    let io = engine_fixture("stage_io");
    let io = Library::from_air(&io).expect("library");
    let vertex = io.function("stage_io_vertex_position").expect("vertex");
    let mut d =
        RenderPipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(vertex)));
    d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(
        metal::PixelFormat::RGBA8Unorm,
    ));
    d.depth_format = Some(metal::PixelFormat::Depth32Float);
    for (count, want) in [
        (1, vec![]),
        (
            4,
            vec![
                VkProperty::FramebufferColorSampleCount(4),
                VkProperty::FramebufferDepthSampleCount(4),
            ],
        ),
    ] {
        d.raster_sample_count = count;
        let dev = Device::from_queries(description("lavapipe")).expect("device");
        let pipe = dev
            .compile_render_pipeline(&d, &Budget::standard())
            .expect("lavapipe");
        let stated: Vec<VkProperty> = pipe
            .requirements
            .properties
            .iter()
            .copied()
            .filter(|p| {
                matches!(
                    p,
                    VkProperty::FramebufferColorSampleCount(_)
                        | VkProperty::FramebufferDepthSampleCount(_)
                )
            })
            .collect();
        assert_eq!(stated, want, "{count} samples");
        assert_eq!(dev.profile().check(&pipe.requirements), Ok(()));
    }
}

/// The interface states the texture slots a fragment function reads only at its own pixel
/// (`spirv::requirements::own_pixel`): owned fixture `tob_renders`'s `tob_read`
/// (`t.read(uint2(in.position.xy))`) on every profile, whether the device's robustness returns
/// Metal's out-of-bounds texel or the shader clamps the read (the runtime's floor without
/// `robustImageAccess2`, a device below that floor), where the slot's image is its element of a
/// set-1 array at its pushed resource ID; not `tob_sample` (a sample at the pixel's center), `tob_read_buffer` (a texture buffer's
/// texel by arithmetic), nor `tob_solid`, which reads no texture. The same where the function
/// pushes more than one field, so its pushed fields end with a tail and each resource ID is the
/// tail's fold of its member (`lower::push::fold_never_pushed`): owned fixture `own_pixel_tail`'s
/// `opt_read_tinted` (the read beside a constant buffer) and `opt_read_two` (two textures read
/// so) on every profile, and of `opt_read_and_first` only the texture it reads at its own pixel,
/// not the one it reads at its first texel. The same where the coordinates are 16 bits wide: owned
/// fixture `own_pixel_short`'s `ops_read_short` (`t.read(ushort2(in.position.xy))`) and
/// `ops_read_narrowed` (converted to 32 bits first), but neither `ops_read_byte`, whose
/// coordinates end at 255, nor `ops_read_low_byte`, which reads at their low 8 bits.
#[test]
fn the_interface_states_the_textures_read_at_the_fragments_own_pixel() {
    use crate::device::requirements::VkFeature;
    let bc = engine_fixture("tob_renders");
    let owned = |stem: &str| {
        let ll = format!("own_pixel_tail/{stem}.ll");
        Some(llvm_assemble(
            &crate::pipeline::testing::fixtures_dir().join(ll),
        ))
    };
    let (Some(tail), Some(short)) = (owned("own_pixel_tail"), owned("own_pixel_short")) else {
        return;
    };
    let mut checks = std::collections::BTreeSet::new();
    let mut profiles: Vec<(&str, crate::device::profile::DeviceProfile)> = [
        "intel-irisxe-anv",
        "nvidia-rtx5080-laptop",
        "amd-780m-radv",
        "lavapipe",
        "moltenvk-m3",
        "runtime-floor",
    ]
    .map(|stem| {
        let p = crate::pipeline::testing::profile(stem).expect("profile");
        (stem, p)
    })
    .into();
    let clamped = crate::pipeline::testing::profile_without(
        "runtime-floor",
        &[VkFeature::RobustImageAccess2],
    )
    .expect("profile");
    profiles.push(("runtime-floor without robustImageAccess2", clamped));
    for (stem, p) in profiles {
        checks.insert(crate::memory::contain::device_reads_texels(&p, false));
        for (module, entry, own) in [
            (&bc, "tob_read", &[0u32][..]),
            (&bc, "tob_sample", &[]),
            (&bc, "tob_read_buffer", &[]),
            (&bc, "tob_solid", &[]),
            (&tail, "opt_read_tinted", &[0]),
            (&tail, "opt_read_two", &[0, 1]),
            (&tail, "opt_read_and_first", &[0]),
            (&short, "ops_read_short", &[0]),
            (&short, "ops_read_narrowed", &[0]),
            (&short, "ops_read_byte", &[]),
            (&short, "ops_read_low_byte", &[]),
        ] {
            let a = crate::pipeline::testing::compile(module, entry, &p)
                .unwrap_or_else(|e| panic!("{stem} {entry}: {e}"));
            assert_eq!(a.interface.own_pixel_textures, own, "{stem} {entry}");
            if std::ptr::eq(module, &tail) {
                let field = crate::lower::push::tail(&a.interface.push);
                assert!(field.is_some(), "{stem} {entry}: a tail");
            }
        }
    }
    assert_eq!(checks.len(), 2, "both read checks");
}

/// The interface states whether the function writes memory another invocation or a later command
/// can read: a buffer store, an image write (through an argument buffer's handle too), in a
/// fragment function or a kernel alike; a function that only reads does not, nor does one that only
/// reads through a pointer it loads (`WIDE_READ`).
#[test]
fn the_interface_states_whether_the_function_writes_memory() {
    let p = crate::pipeline::testing::profile("lavapipe").expect("profile");
    for (stem, entry, writes) in [
        ("a3_rog_buffer_rmw", "a3_rog_buffer_rmw", true),
        ("fragment_rog", "rog_loop", true),
        ("handles", "select_null_write", true),
        ("handles", "argument_buffer_array_write", true),
        ("stage_io", "stage_io_fragment_point", false),
        ("sampling", "sample_fragment", false),
    ] {
        let bc = engine_fixture(stem);
        let a = crate::pipeline::testing::compile(&bc, entry, &p)
            .unwrap_or_else(|e| panic!("{entry}: {e}"));
        assert_eq!(a.interface.writes_memory, writes, "{entry}");
    }
    let bc = llvm_assemble_text(WIDE_READ);
    let a = crate::pipeline::testing::compile(&bc, "wide_read_fragment", &p)
        .unwrap_or_else(|e| panic!("wide_read_fragment: {e}"));
    assert!(!a.interface.writes_memory);
}

/// A kernel over `out` (buffer 0, read-write) and `params` (buffer 1, read), with
/// `thread_position_in_grid` as `%2`; `body` holds the entry's instructions and its blocks, `extra`
/// any function it calls.
fn effects_kernel(name: &str, body: &str, extra: &str) -> String {
    format!(
        "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"\n\
         target triple = \"air64_v28-apple-macosx26.0.0\"\n\n\
         {extra}\
         define void @{name}(ptr addrspace(1) noundef \"air-buffer-no-alias\" %0, ptr addrspace(1) noundef \"air-buffer-no-alias\" %1, i32 noundef %2) {{\nentry:\n{body}}}\n\n\
         !air.kernel = !{{!9}}\n!air.version = !{{!17}}\n!air.language_version = !{{!18}}\n\
         !9 = !{{ptr @{name}, !10, !11}}\n!10 = !{{}}\n!11 = !{{!12, !13, !14}}\n\
         !12 = !{{i32 0, !\"air.buffer\", !\"air.location_index\", i32 0, i32 1, !\"air.read_write\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"out\"}}\n\
         !13 = !{{i32 1, !\"air.buffer\", !\"air.location_index\", i32 1, i32 1, !\"air.read\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"params\"}}\n\
         !14 = !{{i32 2, !\"air.thread_position_in_grid\", !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"t\"}}\n\
         !17 = !{{i32 2, i32 8, i32 0}}\n!18 = !{{!\"Metal\", i32 4, i32 0, i32 0}}\n"
    )
}

/// A compute pipeline's interface states whether its kernel writes memory, which the runtime reads
/// to record nothing for a dispatch of a kernel that does not: a kernel that returns at once, one
/// that only reads its buffers, and one that writes only its own thread's array write none; one that
/// stores to its buffer behind a branch, and one whose callee (kept a call, `noinline`) stores
/// through the pointer it is passed, write memory.
#[test]
fn a_compute_pipeline_states_whether_its_kernel_writes_memory() {
    let p = crate::pipeline::testing::profile("lavapipe").expect("profile");
    let callee = "define void @put(ptr addrspace(1) noundef %p, i32 noundef %v) #0 {\nentry:\n  store i32 %v, ptr addrspace(1) %p, align 4\n  ret void\n}\n\nattributes #0 = { noinline }\n\n";
    for (name, body, extra, writes) in [
        ("bare_return", "  ret void\n", "", false),
        (
            "only_reads",
            "  %p = load i32, ptr addrspace(1) %1, align 4\n  %q = load i32, ptr addrspace(1) %0, align 4\n  %s = add i32 %p, %q\n  ret void\n",
            "",
            false,
        ),
        (
            "local_only",
            "  %a = alloca [4 x i32], align 4\n  %i = and i32 %2, 3\n  %ie = zext i32 %i to i64\n  %e = getelementptr inbounds [4 x i32], ptr %a, i64 0, i64 %ie\n  store i32 %2, ptr %e, align 4\n  %j = xor i32 %i, 1\n  %je = zext i32 %j to i64\n  %f = getelementptr inbounds [4 x i32], ptr %a, i64 0, i64 %je\n  %v = load i32, ptr %f, align 4\n  ret void\n",
            "",
            false,
        ),
        (
            "branch_store",
            "  %p = load i32, ptr addrspace(1) %1, align 4\n  %c = icmp ne i32 %p, 0\n  br i1 %c, label %then, label %done\nthen:\n  store i32 %2, ptr addrspace(1) %0, align 4\n  br label %done\ndone:\n  ret void\n",
            "",
            true,
        ),
        (
            "callee_store",
            "  call void @put(ptr addrspace(1) noundef %0, i32 noundef %2)\n  ret void\n",
            callee,
            true,
        ),
    ] {
        let bc = llvm_assemble_text(&effects_kernel(name, body, extra));
        let a = crate::pipeline::testing::compile(&bc, name, &p)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(a.interface.writes_memory, writes, "{name}");
        let linked = crate::pipeline::link::link(
            &[&*a],
            &crate::pipeline::link::LinkInputs::standalone(),
            &p,
        )
        .unwrap_or_else(|e| panic!("{name}: link: {e}"));
        assert_eq!(linked.interface.writes_memory, writes, "{name}: pipeline");
        crate::pipeline::testing::link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{name}: {e}"));
    }
}

/// The interface states whether the function takes an indirect command buffer, from the AIR's
/// metadata: an argument buffer's `command_buffer` member the kernel never encodes through
/// (`kernel_icb_declared_handle_is_inert`) counts; a kernel that takes none
/// (`icb_replay_template`, which a command runs) does not. A pipeline's interface states it where
/// one of its stages does.
#[test]
fn the_interface_states_whether_the_function_takes_a_command_buffer() {
    let p = crate::pipeline::testing::profile("lavapipe").expect("profile");
    let dirs = [crate::pipeline::testing::fixtures_dir(), engine_dir()];
    for (dir, stem, entry, reaches) in [
        (
            &dirs[0],
            "kernel_icb_declared_handle_is_inert",
            "kernel_icb_declared_handle_is_inert",
            true,
        ),
        (
            &dirs[1],
            "icb_replay_template",
            "icb_replay_template",
            false,
        ),
    ] {
        let bc = llvm_assemble(&dir.join(format!("{stem}.ll")));
        let a = crate::pipeline::testing::compile(&bc, entry, &p)
            .unwrap_or_else(|e| panic!("{entry}: {e}"));
        assert_eq!(a.interface.reaches_command_buffers, reaches, "{entry}");
        let linked = crate::pipeline::link::link(
            &[&*a],
            &crate::pipeline::link::LinkInputs::standalone(),
            &p,
        )
        .unwrap_or_else(|e| panic!("{entry}: link: {e}"));
        assert_eq!(linked.interface.reaches_command_buffers, reaches, "{entry}");
    }
}

/// The interface states whether the function may write a texture, from its AIR: a fragment
/// function's `read_write` texture it writes (`rog_texture`), an argument buffer's texture array
/// (`argument_buffer_array_write`), a heap's texture (`a4_heap_textures`), and texture atomics
/// (`trh_texture_atomic`) count; a fragment function or a kernel that writes only a buffer
/// (`rog_buffer`, `a3_rog_buffer_rmw`), and ones that only read or sample textures
/// (`argument_buffer_read`, `sample_fragment`), do not. A standalone kernel's pipeline lists its
/// stage where the function writes.
#[test]
fn the_interface_states_whether_the_function_writes_textures() {
    let p = crate::pipeline::testing::profile("lavapipe").expect("profile");
    for (stem, entry, writes) in [
        ("fragment_rog", "rog_texture", true),
        ("handles", "argument_buffer_array_write", true),
        ("a4_heap_textures", "a4_heap_textures", true),
        ("trh_texture_atomic", "trh_texture_atomic", true),
        ("fragment_rog", "rog_buffer", false),
        ("a3_rog_buffer_rmw", "a3_rog_buffer_rmw", false),
        ("handles", "argument_buffer_read", false),
        ("sampling", "sample_fragment", false),
    ] {
        let bc = engine_fixture(stem);
        let a = crate::pipeline::testing::compile(&bc, entry, &p)
            .unwrap_or_else(|e| panic!("{entry}: {e}"));
        assert_eq!(a.interface.writes_textures, writes, "{entry}");
        if a.interface.stage == crate::pipeline::sym::Stage::Kernel {
            let linked = crate::pipeline::link::link(
                &[&*a],
                &crate::pipeline::link::LinkInputs::standalone(),
                &p,
            )
            .unwrap_or_else(|e| panic!("{entry}: link: {e}"));
            let stages = if writes {
                vec![crate::pipeline::sym::Stage::Kernel]
            } else {
                Vec::new()
            };
            assert_eq!(linked.interface.texture_writing_stages, stages, "{entry}");
        }
    }
}

/// The interface states whether the function reads or writes a resource through anything but
/// its bound slots, and whether it reaches one so for any use, from its AIR and memory plan.
/// Through bound slots alone, which reach nothing more: textures selected between two arguments
/// or between an argument and null, with queries and null tests through them, a texture array
/// argument indexed at run time and samplers selected between arguments (`handles`), and atomics
/// on a bound buffer (`rd_touch`, and a fragment function's `a3_rog_buffer_rmw`). Through an
/// argument buffer's texture: a read (`argument_buffer_read`) and a write
/// (`argument_buffer_array_write`), the argument buffer's own words being a bound slot. Through an
/// address the function loads from a buffer: loads and stores (`ob2_loaded_pointer`) and an
/// atomic, which reads and writes (`rd_tally_fragment`). Through the resource ID of an argument
/// buffer's visible-function table: its words (`argument_table_dispatch`). Of these, the argument buffer's textures
/// reached through their storage images: the write, and a read of an `access::read_write`
/// texture (`abt_frag_storage`), which writes no texture; a sample of one is not
/// (`abt_frag_sample`). Reaching one with no
/// read or write of its texels (`unbound_handles`): a bound texture sampled with an argument
/// buffer's sampler, and an argument buffer's texture queried, tested for null, merged with the
/// null texture and tested, fenced, and its level of detail calculated. A standalone kernel's
/// pipeline states its function's.
#[test]
fn the_interface_states_what_the_function_reaches_beyond_its_bound_slots() {
    let p = crate::pipeline::testing::profile("lavapipe").expect("profile");
    // Entry, then reads, writes, storage textures, texture writes and any reach beyond the bound
    // slots.
    for (stem, entry, (reads, writes, storage, texels, handles)) in [
        (
            "handles",
            "select_read",
            (false, false, false, false, false),
        ),
        (
            "handles",
            "select_null_write",
            (false, false, false, false, false),
        ),
        ("handles", "array_read", (false, false, false, false, false)),
        (
            "handles",
            "sampler_select",
            (false, false, false, false, false),
        ),
        (
            "resident_draws",
            "rd_touch",
            (false, false, false, false, false),
        ),
        (
            "a3_rog_buffer_rmw",
            "a3_rog_buffer_rmw",
            (false, false, false, false, false),
        ),
        (
            "handles",
            "argument_buffer_read",
            (true, false, false, false, true),
        ),
        (
            "handles",
            "argument_buffer_array_write",
            (false, true, true, true, true),
        ),
        (
            "abt_descriptor_sets",
            "abt_frag_storage",
            (true, false, true, false, true),
        ),
        (
            "abt_descriptor_sets",
            "abt_frag_sample",
            (true, false, false, false, true),
        ),
        (
            "ob2_loaded_pointer",
            "ob2_loaded_pointer",
            (true, true, false, false, true),
        ),
        (
            "resident_draws",
            "rd_tally_fragment",
            (true, true, false, false, true),
        ),
        (
            "uni_argument_tables",
            "argument_table_dispatch",
            (true, false, false, false, true),
        ),
    ] {
        let bc = engine_fixture(stem);
        let a = crate::pipeline::testing::compile(&bc, entry, &p)
            .unwrap_or_else(|e| panic!("{entry}: {e}"));
        let facts = (
            a.interface.reads_unbound_resources,
            a.interface.writes_unbound_resources,
            a.interface.unbound_storage_textures,
            a.interface.writes_unbound_textures,
            a.interface.reaches_unbound_handles,
        );
        assert_eq!(facts, (reads, writes, storage, texels, handles), "{entry}");
        if a.interface.stage == crate::pipeline::sym::Stage::Kernel {
            let linked = crate::pipeline::link::link(
                &[&*a],
                &crate::pipeline::link::LinkInputs::standalone(),
                &p,
            )
            .unwrap_or_else(|e| panic!("{entry}: link: {e}"));
            let linked_facts = (
                linked.interface.reads_unbound_resources,
                linked.interface.writes_unbound_resources,
                linked.interface.unbound_storage_textures,
                linked.interface.writes_unbound_textures,
                linked.interface.reaches_unbound_handles,
            );
            assert_eq!(
                linked_facts,
                (reads, writes, storage, texels, handles),
                "{entry}: pipeline"
            );
        }
    }
}

/// Each function of `unbound_handles` reaches a resource through a handle an argument buffer holds
/// without a texel read or write through a texture loaded from it: a sampler beside a bound
/// texture, a width query, a null test (of the handle, and of it merged with the null texture), a
/// fence and a level-of-detail calculation. The analysis a compile runs states the reach of each,
/// and no unbound read or write.
#[test]
fn an_operation_through_a_handle_from_memory_reaches_beyond_the_bound_slots() {
    let p = crate::pipeline::testing::profile("lavapipe").expect("profile");
    let bc = engine_fixture("unbound_handles");
    let none = FunctionConstantValues::defaults();
    for entry in [
        "uh_sampler",
        "uh_query",
        "uh_null",
        "uh_null_merge",
        "uh_fence",
        "uh_lod",
    ] {
        let m = &mut crate::pipeline::testing::meter();
        let e = crate::pipeline::testing::specialized_entry(&bc, entry, &none, &[], m)
            .unwrap_or_else(|e| panic!("{entry}: {e}"));
        let memory = crate::memory::plan::analyze_memory(&e, &p, m)
            .unwrap_or_else(|e| panic!("{entry}: memory: {e}"));
        let u = super::unbound::unbound(&e, &memory);
        let facts = (
            u.reads,
            u.writes,
            u.storage_textures,
            u.texture_writes,
            u.handles,
        );
        assert_eq!(facts, (false, false, false, false, true), "{entry}");
    }
}

/// A render pipeline whose fragment function reads `[[sample_id]]` and `[[point_coord]]`
/// (`stage_io_fragment_point`) compiles at one sample and at four, where Vulkan's sample shading
/// may move the point coordinate to the sample while Metal keeps it at the pixel's: there its
/// fragment module notes `MultisamplePosition`, and at one sample nothing.
#[test]
fn a_sample_rate_point_coordinate_is_noted_under_multisampling() {
    use crate::pipeline::artifact::PrecisionNote;
    let bc = engine_fixture("stage_io");
    let lib = Library::from_air(&bc).expect("library");
    let mut d = RenderPipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(
        lib.function("stage_io_vertex_position").expect("vertex"),
    )));
    d.fragment = Some(StageSource::Function(FunctionDescriptor::new(
        lib.function("stage_io_fragment_point").expect("fragment"),
    )));
    d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(
        metal::PixelFormat::RGBA16Float,
    ));
    for stem in ["moltenvk-m3", "lavapipe"] {
        let dev = device(stem);
        for samples in [1, 4] {
            d.raster_sample_count = samples;
            let p = dev
                .compile_render_pipeline(&d, &Budget::standard())
                .unwrap_or_else(|e| panic!("{stem} at {samples}: {e}"));
            let fragment = p
                .stages
                .iter()
                .find(|m| m.stage == crate::vk::ShaderStage::FRAGMENT)
                .expect("fragment stage");
            assert_eq!(
                fragment
                    .precision_notes
                    .contains(&PrecisionNote::MultisamplePosition),
                samples == 4,
                "{stem} at {samples}"
            );
        }
    }
}

/// A vertex function over a two-triangle strip with a center varying `uv`, and a fragment
/// function that loads `root->next` (a `device uint *` member of its `device Node *` buffer)
/// and reads through it beside `uv`, writing nothing.
const WIDE_READ: &str = r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define <{ <4 x float>, <2 x float> }> @wide_read_vertex(i32 %vid) {
entry:
  %lo = and i32 %vid, 1
  %hi = lshr i32 %vid, 1
  %x = uitofp i32 %lo to float
  %y = uitofp i32 %hi to float
  %p0 = insertelement <4 x float> <float poison, float poison, float 0.5, float 1.0>, float %x, i64 0
  %p = insertelement <4 x float> %p0, float %y, i64 1
  %u0 = insertelement <2 x float> poison, float %x, i64 0
  %u = insertelement <2 x float> %u0, float %y, i64 1
  %r0 = insertvalue <{ <4 x float>, <2 x float> }> poison, <4 x float> %p, 0
  %r = insertvalue <{ <4 x float>, <2 x float> }> %r0, <2 x float> %u, 1
  ret <{ <4 x float>, <2 x float> }> %r
}

define <4 x float> @wide_read_fragment(<2 x float> %uv, ptr addrspace(1) %root) {
entry:
  %next = load ptr addrspace(1), ptr addrspace(1) %root, align 8
  %word = load i32, ptr addrspace(1) %next, align 4
  %f = uitofp i32 %word to float
  %x = extractelement <2 x float> %uv, i64 0
  %y = extractelement <2 x float> %uv, i64 1
  %a = insertelement <4 x float> <float poison, float poison, float poison, float 1.0>, float %x, i64 0
  %b = insertelement <4 x float> %a, float %y, i64 1
  %c = insertelement <4 x float> %b, float %f, i64 2
  ret <4 x float> %c
}

!air.vertex = !{!0}
!air.fragment = !{!6}
!air.version = !{!15}
!air.language_version = !{!16}
!0 = !{ptr @wide_read_vertex, !1, !4}
!1 = !{!2, !3}
!2 = !{!"air.position", !"air.arg_type_name", !"float4", !"air.arg_name", !"position"}
!3 = !{!"air.vertex_output", !"generated(2uvDv2_f)", !"air.arg_type_name", !"float2", !"air.arg_name", !"uv"}
!4 = !{!5}
!5 = !{i32 0, !"air.vertex_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"vid"}
!6 = !{ptr @wide_read_fragment, !7, !9}
!7 = !{!8}
!8 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!9 = !{!10, !11}
!10 = !{i32 0, !"air.fragment_input", !"generated(2uvDv2_f)", !"air.center", !"air.perspective", !"air.arg_type_name", !"float2", !"air.arg_name", !"uv"}
!11 = !{i32 1, !"air.indirect_buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.struct_type_info", !12, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"Node", !"air.arg_name", !"root"}
!12 = !{i32 0, i32 8, i32 0, !"uint", !"next", !"air.indirect_argument", !13, i32 8, i32 4, i32 0, !"uint", !"value", !"air.indirect_argument", !14}
!13 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"next"}
!14 = !{i32 1, !"air.indirect_constant", !"air.location_index", i32 1, i32 1, !"air.arg_type_name", !"uint", !"air.arg_name", !"value"}
!15 = !{i32 2, i32 8, i32 0}
!16 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

/// A multisampled render pipeline whose fragment function only reads through a pointer it loads
/// from a buffer (`WIDE_READ`) does not write memory, so its fragment stage records nothing of its
/// runs (`PrecisionNote::DeviceFragmentRuns`) and compiles on moltenvk-m3 as on lavapipe.
#[test]
fn a_fragment_reading_through_a_loaded_pointer_writes_no_memory() {
    let bc = llvm_assemble_text(WIDE_READ);
    let lib = Library::from_air(&bc).expect("library");
    let mut d = RenderPipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(
        lib.function("wide_read_vertex").expect("vertex"),
    )));
    d.fragment = Some(StageSource::Function(FunctionDescriptor::new(
        lib.function("wide_read_fragment").expect("fragment"),
    )));
    d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(
        metal::PixelFormat::RGBA16Float,
    ));
    d.raster_sample_count = 4;
    for stem in ["moltenvk-m3", "lavapipe"] {
        let pipe = device(stem)
            .compile_render_pipeline(&d, &Budget::standard())
            .unwrap_or_else(|e| panic!("{stem}: {e}"));
        assert!(
            !pipe.stages.iter().any(|m| m
                .precision_notes
                .contains(&crate::pipeline::PrecisionNote::DeviceFragmentRuns)),
            "{stem}"
        );
    }
}

/// A render pipeline made for indirect command buffers links its vertex input as its vertex stage
/// is compiled: every `[[stage_in]]` attribute pulled (`RenderLinkInputs::pull_every`), as a
/// command binds its vertex buffers by address alone. `icb_render_stride_template`'s one
/// attribute links with no fixed-function binding or attribute, pulled at its layout's stride,
/// static or per bind, and every stage passes L3.
#[test]
fn a_pipeline_for_indirect_command_buffers_pulls_its_stage_in() {
    use crate::pipeline::VertexStride;
    let bc = engine_fixture("icb_render_stride_template");
    let vertex = Library::from_air(&bc)
        .expect("library")
        .function("icb_render_stride_template")
        .expect("vertex");
    for stem in ["moltenvk-m3", "runtime-floor"] {
        let dev = device(stem);
        for (stride, pulled) in [
            (Some(8), VertexStride::Static(8)),
            (None, VertexStride::PerBind),
        ] {
            let mut d = RenderPipelineDescriptor::new(StageSource::Function(
                FunctionDescriptor::new(vertex.clone()),
            ));
            d.rasterization_enabled = false;
            d.support_indirect_command_buffers = true;
            // The attribute's layout at buffer 1: buffer 0 is the function's `out`.
            let mut v = VertexDescriptor::new();
            v.layouts
                .insert(1, VertexBufferLayoutDescriptor::new(stride));
            v.attributes.insert(
                0,
                VertexAttributeDescriptor::new(metal::VertexFormat::UInt, 0, 1),
            );
            d.vertex_descriptor = Some(v);
            let p = dev
                .compile_render_pipeline(&d, &Budget::standard())
                .unwrap_or_else(|e| panic!("{stem}, stride {stride:?}: {e}"));
            let input = &p.vertex_input;
            assert!(input.bindings.is_empty(), "{stem}, stride {stride:?}");
            assert!(input.attributes.is_empty(), "{stem}, stride {stride:?}");
            assert_eq!(input.pulled.len(), 1, "{stem}, stride {stride:?}");
            assert_eq!(input.pulled[0].stride, pulled, "{stem}");
            for stage in &p.stages {
                l3(&stage.spirv, &p.requirements, &dev);
            }
        }
    }
}

/// A vertex function lowered apart under `VariantKey::pulled_attributes` and given to
/// `compile_render_pipeline` as its compiled stage links as it was lowered: its attribute pulled,
/// at its layout's stride, static or per bind, with no fixed-function binding or attribute, where
/// the same descriptor's own lowering fetches it in fixed function. Every stage passes L3.
#[test]
fn a_vertex_function_lowered_to_pull_its_stage_in_links_so() {
    use crate::pipeline::compile::StageEntries;
    use crate::pipeline::VertexStride;
    let bc = engine_fixture("icb_render_stride_template");
    let vertex = Library::from_air(&bc)
        .expect("library")
        .function("icb_render_stride_template")
        .expect("vertex");
    let budget = Budget::standard();
    for stem in ["moltenvk-m3", "runtime-floor"] {
        let dev = device(stem);
        for (stride, pulled) in [
            (Some(8), VertexStride::Static(8)),
            (None, VertexStride::PerBind),
        ] {
            let function = FunctionDescriptor::new(vertex.clone());
            let mut d = RenderPipelineDescriptor::new(StageSource::Function(function.clone()));
            d.rasterization_enabled = false;
            // The attribute's layout at buffer 1: buffer 0 is the function's `out`.
            let mut v = VertexDescriptor::new();
            v.layouts
                .insert(1, VertexBufferLayoutDescriptor::new(stride));
            v.attributes.insert(
                0,
                VertexAttributeDescriptor::new(metal::VertexFormat::UInt, 0, 1),
            );
            d.vertex_descriptor = Some(v);
            for pull in [false, true] {
                let what = format!("{stem}, stride {stride:?}, pulled {pull}");
                let mut variant = crate::cache::VariantKey::new();
                variant.pulled_attributes = pull;
                let keys = dev
                    .render_variant_key(&d, &variant, &budget, &StageEntries::new())
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                let inputs = keys.vertex_inputs.expect("vertex inputs");
                let lowered = dev
                    .compile_function(&function, &inputs, &budget)
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                let mut apart = d.clone();
                apart.vertex = StageSource::Compiled(lowered);
                let p = dev
                    .compile_render_pipeline(&apart, &budget)
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                let input = &p.vertex_input;
                let fixed = usize::from(!pull);
                assert_eq!(input.bindings.len(), fixed, "{what}");
                assert_eq!(input.attributes.len(), fixed, "{what}");
                assert_eq!(input.pulled.len(), 1 - fixed, "{what}");
                if pull {
                    assert_eq!(input.pulled[0].stride, pulled, "{what}");
                }
                for stage in &p.stages {
                    l3(&stage.spirv, &p.requirements, &dev);
                }
            }
        }
    }
}

/// A vertex function that writes `[[viewport_array_index]]` depends on the draw's viewport count,
/// which its push window holds (`PushField::ViewportCount`), and writes the index as written to a
/// flat varying (`IoRole::ViewportIndex`). In its pipeline a fragment
/// function that reads the index compiles under `viewport_index_varying` and reads that varying, as
/// `render_pipeline_key` names, its push fields from the vertex function's push end
/// (`CompiledFunction::fragment_push_base`); one that does not read it compiles without
/// `viewport_index_varying`. A reading fragment compiled for the other kind of
/// vertex function is `NeedsInput(ViewportIndex)` either way. Every module passes L3.
#[test]
fn a_fragment_reads_the_viewport_index_its_vertex_function_wrote() {
    use crate::error::RuntimeInput;
    use crate::pipeline::stage_io::{IoRole, StageBuiltin};
    use crate::pipeline::sym::{PushField, VaryingKey};
    let (bc, other) = (
        engine_fixture("rt6_viewports"),
        engine_fixture("rt6_render_state"),
    );
    let lib = Library::from_air(&bc).expect("library");
    let other = Library::from_air(&other).expect("library");
    let function = |lib: &Library, name: &str| {
        FunctionDescriptor::new(lib.function(name).unwrap_or_else(|e| panic!("{name}: {e}")))
    };
    let dev = device("moltenvk-m3");
    let budget = Budget::standard();
    let pipeline = |vertex: StageSource, fragment: StageSource| {
        let mut d = RenderPipelineDescriptor::new(vertex);
        d.fragment = Some(fragment);
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(
            metal::PixelFormat::RGBA8Unorm,
        ));
        d
    };
    let select = || StageSource::Function(function(&lib, "rt6_select"));
    let reader = function(&lib, "rt6_viewport_read");

    // The vertex function: the push field, the builtin, and the raw varying.
    let vertex = dev
        .compile_function(
            &function(&lib, "rt6_select"),
            &LoweringInputs::new(),
            &budget,
        )
        .expect("vertex");
    let a = vertex.artifact();
    assert!(a
        .interface
        .push
        .fields
        .iter()
        .any(|f| f.field == PushField::ViewportCount));
    assert!(a
        .interface
        .io
        .builtins
        .contains(&StageBuiltin::ViewportIndex));
    let raw: Vec<_> = a
        .interface
        .io
        .outputs
        .iter()
        .filter(|v| v.role == IoRole::ViewportIndex)
        .collect();
    assert_eq!(raw.len(), 1);
    assert_eq!(raw[0].key, VaryingKey::viewport_index());

    // The reading fragment in the pipeline: the field, the varying, no builtin.
    let d = pipeline(select(), StageSource::Function(reader.clone()));
    let keys = dev.render_pipeline_key(&d, &budget).expect("keys");
    let inputs = keys.fragment_inputs.clone().expect("fragment inputs");
    assert!(inputs.viewport_index_varying);
    let pipe = dev.compile_render_pipeline(&d, &budget).expect("pipeline");
    assert_eq!(pipe.key, keys.pipeline);
    for s in &pipe.stages {
        l3(&s.spirv, &pipe.requirements, &dev);
    }
    let fragment = dev
        .compile_function(&reader, &inputs, &budget)
        .expect("fragment");
    assert_eq!(Some(*fragment.key()), keys.fragment);
    let io = &fragment.artifact().interface.io;
    assert!(io.inputs.iter().any(|v| v.role == IoRole::ViewportIndex));
    assert!(!io.builtins.contains(&StageBuiltin::ViewportIndex));

    // A fragment that does not read the index keeps its key.
    let white = function(&lib, "rt6_white");
    let keys = dev
        .render_pipeline_key(
            &pipeline(select(), StageSource::Function(white.clone())),
            &budget,
        )
        .expect("keys");
    let inputs = keys.fragment_inputs.clone().expect("fragment inputs");
    assert!(!inputs.viewport_index_varying);
    assert_eq!(
        keys.fragment,
        Some(dev.function_compile_key(&white, &inputs))
    );

    // Compiled for the other kind of vertex function: refused, never a wrong read.
    let without = dev
        .compile_function(&reader, &LoweringInputs::new(), &budget)
        .expect("fragment");
    let mut under = LoweringInputs::new();
    under.viewport_index_varying = true;
    let under = dev
        .compile_function(&reader, &under, &budget)
        .expect("fragment");
    let full = || StageSource::Function(function(&other, "rt6_full"));
    for d in [
        pipeline(select(), StageSource::Compiled(without)),
        pipeline(full(), StageSource::Compiled(under)),
    ] {
        assert_eq!(
            dev.compile_render_pipeline(&d, &budget).err(),
            Some(Error::NeedsInput(RuntimeInput::ViewportIndex))
        );
    }
}

/// `fpv_swz_sample`, one sample of a slot lowered for `BGR10_XR_sRGB`, filters decoded texels under
/// a stage bound of its module's weight with that filter; under one an instruction less it keeps
/// the device's filter of the codes, lighter, so the filter takes no function past the bound.
#[test]
fn a_filter_of_decoded_texels_passes_no_stage_bound() {
    use super::{compile_bounded, EntryRef, Request, StageBounds, SPIRV_WORDS};
    use crate::pipeline::sym::{SlotClass, SlotRef, Stage};
    use crate::pipeline::PrecisionNote;
    let bc = engine_fixture("fpv_swizzled_reads");
    let mut inputs = LoweringInputs::new();
    inputs.xr_srgb_slots.insert(SlotRef {
        stage: Stage::Kernel,
        class: SlotClass::Texture,
        index: 0,
    });
    let consts = FunctionConstantValues::defaults();
    let entry = EntryRef::Name("fpv_swz_sample");
    let (_, p) = (crate::spirv::testing::committed_profiles().expect("profiles"))
        .into_iter()
        .next()
        .expect("a profile");
    let compiled = |compiled: u64| {
        let r = Request::bitcode(&bc, entry, &consts, &[], &inputs);
        let bounds = (SPIRV_WORDS, StageBounds { compiled });
        let mut m = Meter::new(&Budget::default());
        let (a, ..) = compile_bounded(&r, &p, &mut m, bounds, |_| ()).expect("the kernel");
        assert!(a.precision.contains(&PrecisionNote::SrgbTexelDecode));
        a.stats.entry_weight
    };
    let weight = compiled(StageBounds::MEASURED.compiled);
    assert_eq!(compiled(weight), weight);
    let kept = compiled(weight - 1);
    assert!(kept < weight, "{kept} beside {weight}");
}
