//! Compiles one kernel for one Vulkan device and writes its SPIR-V's size and what it binds: the
//! shortest use of the library, which the repository's README quotes. It needs no GPU and no
//! feature.
//!
//! ```sh
//! cargo run -p metal2vulkan --example compile_kernel
//! ```
//!
//! The kernel is `add_arrays` and the device lavapipe's committed profile, both files of the
//! repository; `tests/readme_examples.rs` runs it and holds the README's code to it.

use std::path::{Path, PathBuf};

use metal2vulkan::device::{Device, DeviceDescription};
use metal2vulkan::library::Library;
use metal2vulkan::pipeline::{ComputePipelineDescriptor, FunctionDescriptor, StageSource};
use metal2vulkan::Budget;

/// A file of the repository, by its path from the root. Cargo names this package's directory to
/// what it runs.
fn repository(path: &str) -> PathBuf {
    let package = std::env::var_os("CARGO_MANIFEST_DIR");
    let package = package.unwrap_or_else(|| env!("CARGO_MANIFEST_DIR").into());
    Path::new(&package).join("../..").join(path)
}

pub fn main() -> Result<(), Box<dyn std::error::Error>> {
    let air = "crates/metal2vulkan-validation/fixtures/public/guide/add_arrays.air";
    let profile = "crates/metal2vulkan-validation/profiles/lavapipe.json";

    // The Vulkan device to compile for, as a Khronos profiles JSON describes it.
    let json = std::fs::read_to_string(repository(profile))?;
    let description = DeviceDescription::from_khronos_json(&json, None)?;
    let device = Device::from_queries(description)?;

    // The library, from a metallib or AIR bitcode, and the functions it holds.
    let library = Library::parse(&std::fs::read(repository(air))?)?;
    for function in library.functions() {
        println!("{} ({:?})", function.name, function.stage);
    }

    // The pipeline of one kernel.
    let kernel = FunctionDescriptor::new(library.function("add_arrays")?);
    let descriptor = ComputePipelineDescriptor::new(StageSource::Function(kernel));
    let pipeline = device.compile_compute_pipeline(&descriptor, &Budget::standard())?;

    // Create the Vulkan objects from these, and bind each dispatch by the interface.
    println!("{} SPIR-V words", pipeline.stage.spirv.len());
    println!("{} descriptor sets", pipeline.layout.sets.len());
    for (slot, binding) in &pipeline.interface.slots {
        println!("{slot:?}: {binding:?}");
    }
    Ok(())
}
