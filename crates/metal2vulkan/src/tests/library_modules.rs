//! A library's bytes, split at load into one allocation for each module and one for everything
//! else: assembled again, they equal the loaded input; a function holds its own module's
//! allocation, which every function over that module shares, and not its library, so it keeps no
//! other module once the library is released and compiles as it did.

use std::path::Path;

use metal2vulkan_devtools::metallib::{
    core_image_metallib, metallib, metallib_linked, universal, wrap, MtlbFunction, MtlbLinkage,
    UniversalHeader,
};

use crate::air::container;
use crate::budget::{Budget, Meter};
use crate::device::{Device, DeviceDescription, DevicePolicy};
use crate::library::{Function, FunctionConstantValues, Library, LibraryType};
use crate::lower::select::LowerInputs;
use crate::pipeline::compile::{compile_stage, InputsFrom};
use crate::pipeline::testing::{fixtures_dir, llvm_assemble, AssembleError};
use crate::pipeline::{
    ComputePipelineDescriptor, DynamicLibraries, FunctionDescriptor, LinkedFunctions, StageSource,
};

/// The CPU type of a universal file's AIR slice.
const AIR_SLICE: u32 = 0x0100_0017;

fn device() -> Device {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../metal2vulkan-validation/profiles/moltenvk-m3.json");
    let text = std::fs::read_to_string(path).expect("profile");
    let desc = DeviceDescription::from_khronos_json(&text, None).expect("description");
    Device::from_queries(desc, DevicePolicy::RESIDENT_TABLES).expect("device")
}

/// The example `name`'s bitcode, or None where `llvm-as` is missing.
fn module(name: &str) -> Option<Vec<u8>> {
    match llvm_assemble(&fixtures_dir().join(format!("examples/{name}.ll"))) {
        Ok(bitcode) => Some(bitcode),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected {name}.ll: {why}"),
    }
}

/// An entry of `name` and type `type_code` over `bitcode`.
fn entry<'a>(name: &'a str, type_code: u8, bitcode: &[u8]) -> MtlbFunction<'a> {
    MtlbFunction {
        name,
        type_code,
        bitcode: bitcode.to_vec(),
        constants: Vec::new(),
        public: Vec::new(),
        tags: Vec::new(),
    }
}

/// The wrapped modules of `pool_reach` and `heap_samples`, or None where `llvm-as` is missing.
fn modules() -> Option<(Vec<u8>, Vec<u8>)> {
    Some((wrap(&module("pool_reach")?), wrap(&module("heap_samples")?)))
}

/// `bytes()` equals the loaded input: of a metallib of two kernels over a module each; of a
/// Core Image kernel library, whose two extern functions share one module; of a dynamic library,
/// whose exported function is over the library's one module; of a universal file, whose loaded
/// input is its AIR slice; and of a bare module. The content hash is the SHA-256 of those bytes.
#[test]
fn bytes_equal_the_loaded_input_for_every_form() {
    let Some((reach, sample)) = modules() else {
        return;
    };
    let plain = metallib(&[
        entry("pool_reach", 2, &reach),
        entry("hs_sample", 2, &sample),
    ]);
    let shared = core_image_metallib(&[entry("tint", 5, &reach), entry("shift", 5, &reach)]);
    let linkage = MtlbLinkage {
        dynamic: true,
        install_name: Some("reach.metallib"),
        ..MtlbLinkage::default()
    };
    let dynamic = metallib_linked(&[entry("pool_reach", 3, &reach)], &linkage);
    for (form, bytes) in [
        ("plain", &plain),
        ("shared", &shared),
        ("dynamic", &dynamic),
        ("bare", &reach),
    ] {
        let library = Library::parse(bytes).expect(form);
        assert_eq!(library.bytes(), *bytes, "{form}");
        assert_eq!(
            library.content_hash(),
            &container::sha256(&library.bytes()),
            "{form}"
        );
    }
    let library = Library::parse(&dynamic).expect("dynamic");
    assert_eq!(library.library_type(), LibraryType::Dynamic);
    assert_eq!(library.dynamic_module(), Some(&reach[..]));
    for header in UniversalHeader::ALL {
        let file = universal(
            header,
            &[(0x0100_0013, &b"gpu code"[..]), (AIR_SLICE, &plain[..])],
        );
        let library = Library::parse(&file).expect("universal");
        assert_eq!(library.bytes(), plain, "{header:?}: its AIR slice");
    }
}

/// A function holds its own module: the entry's bitcode, one allocation for every function over
/// it (two calls for one function, and a Core Image kernel library's two functions over one
/// module), and not its library: once the library is released it names none, keeps its module and
/// the library's content hash, and compiles under the same key to the same module.
#[test]
fn a_function_holds_its_own_module_and_not_its_library() {
    let Some((reach, sample)) = modules() else {
        return;
    };
    let device = device();
    let plain = metallib(&[
        entry("pool_reach", 2, &reach),
        entry("hs_sample", 2, &sample),
    ]);
    let library = Library::parse(&plain).expect("the metallib");
    let kernel = library.function("pool_reach").expect("the kernel");
    let twice = library.function("pool_reach").expect("the kernel again");
    let other = library.function("hs_sample").expect("the other kernel");
    assert_eq!(kernel.bitcode(), &reach[..]);
    assert_eq!(other.bitcode(), &sample[..]);
    assert!(
        std::ptr::eq(kernel.bitcode(), twice.bitcode()),
        "one allocation per module"
    );
    assert_eq!(kernel.library().as_ref(), Some(&library));
    assert_eq!(kernel.library_content_hash(), library.content_hash());

    let shared = core_image_metallib(&[entry("tint", 5, &reach), entry("shift", 5, &reach)]);
    let shared = Library::parse(&shared).expect("the Core Image kernel library");
    let (tint, shift) = (shared.function_at(0), shared.function_at(1));
    let (tint, shift) = (tint.expect("tint"), shift.expect("shift"));
    assert!(
        std::ptr::eq(tint.bitcode(), shift.bitcode()),
        "functions over one module share its allocation"
    );

    let compile = |f: &Function| {
        let mut meter = Meter::new(&Budget::standard());
        let stage = compile_stage(
            f,
            &FunctionConstantValues::defaults(),
            (&LinkedFunctions::new(), &DynamicLibraries::default()),
            device.profile(),
            InputsFrom::Given(&LowerInputs::new()),
            &mut meter,
        )
        .expect("the kernel compiles");
        let key = device.compute_pipeline_key(&ComputePipelineDescriptor::new(
            StageSource::Function(FunctionDescriptor::new(f.clone())),
        ));
        (key, *stage.key(), stage.artifact().module.words.clone())
    };
    let before = compile(&kernel);
    let hash = *library.content_hash();
    drop((library, twice, other));
    assert_eq!(kernel.library(), None, "a function keeps no library");
    assert_eq!(kernel.bitcode(), &reach[..]);
    assert_eq!(kernel.library_content_hash(), &hash);
    assert!(compile(&kernel) == before, "it compiles as it did");
}
