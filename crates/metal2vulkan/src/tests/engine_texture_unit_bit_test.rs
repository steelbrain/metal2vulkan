//! A texture unit a `switch` picks (a PHI of constants) and a bit test of the unit that every unit
//! it can pick passes, the shape GL's AIR takes where it emulates a cube texture as a 2D array: the
//! owned fixture `kernel_texture_unit_bit_test` compiles on committed profiles, its cube sample of
//! a `texture2d_array` (on the way no unit takes) deleted by SCCP's values of a few constants.

use crate::air::ir::print::print;
use crate::budget::Budget;
use crate::device::Device;
use crate::library::{FunctionConstantValues, Library};
use crate::pipeline::testing::{
    description, fixtures_dir, llvm_assemble, meter, specialized_entry,
};
use crate::pipeline::{ComputePipelineDescriptor, FunctionDescriptor, StageSource};

const ENTRY: &str = "kernel_texture_unit_bit_test";

const PROFILES: [&str; 3] = ["lavapipe", "amd-780m-radv", "moltenvk-m3"];

fn fixture() -> Vec<u8> {
    llvm_assemble(&fixtures_dir().join(format!("{ENTRY}.ll")))
}

/// The fixture's kernel as the compile specializes it, printed: the same on every profile.
fn specialized(bc: &[u8]) -> String {
    let none = FunctionConstantValues::defaults();
    match specialized_entry(bc, ENTRY, &none, &[], &mut meter()) {
        Ok(e) => print(&e.module),
        Err(e) => format!("not specialized: {e}"),
    }
}

/// The bit test is true for every unit the `switch` picks, so the cube sample is deleted and the
/// kernel's pipeline compiles on every profile.
#[test]
fn a_cube_sample_no_picked_unit_reaches_is_deleted() {
    let bc = fixture();
    let library = Library::from_air(&bc).expect("library");
    let text = specialized(&bc);
    for stem in PROFILES {
        let dev = Device::from_queries(description(stem).expect("committed description"))
            .expect("device");
        let d = ComputePipelineDescriptor::new(StageSource::Function(FunctionDescriptor::new(
            library.function(ENTRY).expect("entry"),
        )));
        if let Err(e) = dev.compile_compute_pipeline(&d, &Budget::standard()) {
            panic!("{stem}: {e}\n{text}");
        }
        assert!(!text.contains("sample_texture_cube"), "{stem}: {text}");
        assert!(text.contains("sample_texture_2d_array"), "{stem}: {text}");
    }
}
