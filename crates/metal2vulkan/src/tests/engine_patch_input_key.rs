//! A post-tessellation vertex function whose patch input locations carry their user key compiles.
//!
//! metalfe-32023.35 writes `generated(__air_placeholder__)` after the location of an
//! `air.patch_input` and of each `air.patch_control_point_input` field. The owned fixture
//! `vertex_patch_input_user_key` carries both. `llvm-as` assembles the fixture; a missing tool
//! skips visibly.

use std::collections::BTreeMap;

use crate::error::{Error, RuntimeInput};
use crate::metal::{VertexFormat, VertexStepFunction};
use crate::pipeline::descriptor::{
    VertexAttributeDescriptor, VertexBufferLayoutDescriptor, VertexDescriptor,
};
use crate::pipeline::link::tessellation::patch_fetch_projection;
use crate::pipeline::lower_inputs::LoweringInputs;
use crate::pipeline::stage_io::IoNumeric;
use crate::pipeline::testing::{
    compile, compile_with, fixtures_dir, link_and_validate, llvm_assemble, profile, AssembleError,
};

fn fixture() -> Option<Vec<u8>> {
    match llvm_assemble(&fixtures_dir().join("vertex_patch_input_user_key.ll")) {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected the fixture: {why}"),
    }
}

/// On `nvidia-rtx50-linux`, without a vertex descriptor, the function asks for attribute 2's, the
/// patch input's location (the control point's attribute 0 is its first need's answer on the same
/// terms): the key is read and the attribute binds by its location, as the same function without
/// the key does.
#[test]
fn a_patch_input_with_its_user_key_binds_by_location() {
    let Some(bc) = fixture() else { return };
    let p = profile("nvidia-rtx50-linux").expect("profile");
    match compile(&bc, "patch_input_user_key", &p) {
        Err(Error::NeedsInput(RuntimeInput::VertexDescriptor { attribute: 2 })) => {}
        other => panic!(
            "expected a request for attribute 2's descriptor, got {:?}",
            other.map(|_| ())
        ),
    }
}

/// On `nvidia-rtx50-linux`, with a descriptor for attribute 0 (a control point's `uchar4`, per
/// control point) and 2 (the patch input's `uint`, per patch) the function compiles, pulls exactly
/// those two attributes, links and validates.
#[test]
fn a_patch_input_with_its_user_key_compiles_with_a_descriptor() {
    let Some(bc) = fixture() else { return };
    let p = profile("nvidia-rtx50-linux").expect("profile");
    let mut d = VertexDescriptor::new();
    for (attribute, format, buffer) in [(0, VertexFormat::UChar4, 0), (2, VertexFormat::UInt, 1)] {
        d.attributes
            .insert(attribute, VertexAttributeDescriptor::new(format, 0, buffer));
    }
    let mut points = VertexBufferLayoutDescriptor::new(Some(4));
    points.step_function = VertexStepFunction::PerPatchControlPoint;
    let mut patches = VertexBufferLayoutDescriptor::new(Some(4));
    patches.step_function = VertexStepFunction::PerPatch;
    d.layouts.insert(0, points);
    d.layouts.insert(1, patches);
    let classes = BTreeMap::from([(0, IoNumeric::Uint), (2, IoNumeric::Uint)]);
    let mut inputs = LoweringInputs::new();
    inputs.vertex_fetch = Some(patch_fetch_projection(Some(&d), &classes).expect("projection"));
    let a =
        compile_with(&bc, "patch_input_user_key", &p, &inputs).unwrap_or_else(|e| panic!("{e}"));
    let pulled: Vec<u32> = a.interface.io.pulled.iter().map(|x| x.index).collect();
    assert_eq!(pulled, [0, 2]);
    link_and_validate(&a, &p).unwrap_or_else(|e| panic!("L3: {e}"));
}
