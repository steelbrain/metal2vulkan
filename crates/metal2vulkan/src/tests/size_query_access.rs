//! A texture slot a function only asks its size, array length, level count or sample count of has
//! an interface entry of no access: no sample, read or write (`TextureAccess`), in every stage.
//! The runtime takes such a slot, bound to a texture its pass renders, as no read of the
//! attachment: it moves nothing, copies nothing and refuses nothing for it. A query reads no texel
//! (Vulkan's "Query operations do not access any texels in the image", SPIR-V Image Query
//! Instructions), and each query marks its slot queried alone
//! (`lower::texture::select_query`), decided from the IR.
//!
//! `examples/size_queries` holds, each at texture slot 0: a vertex and a fragment function that
//! ask a 2D texture's width, height and level count; a mesh draw's object function that asks its
//! width and mesh function that asks its height and level count; and a kernel for each other
//! query: a 3D texture's depth, a 2D array texture's array length, a 2D multisample texture's
//! sample count, and a read-write 2D texture's width and level count. `llvm-as` assembles it;
//! without it the tests skip visibly.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::device::{Device, DeviceDescription};
use crate::library::Library;
use crate::metal::PixelFormat;
use crate::pipeline::descriptor::{ColorAttachmentDescriptor, MeshPipelineDescriptor};
use crate::pipeline::interface::{SlotInterface, TextureAccess};
use crate::pipeline::sym::{SlotClass, SlotRef, Stage};
use crate::pipeline::testing::{llvm_assemble, AssembleError};
use crate::pipeline::{FunctionDescriptor, LoweringInputs, RenderPipelineDescriptor, StageSource};
use crate::Budget;

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../metal2vulkan-validation/fixtures/public/examples/size_queries.ll")
}

/// The fixture's library, or `None` where `llvm-as` is missing (the reason is printed).
fn library() -> Option<Library> {
    match llvm_assemble(&fixture()) {
        Ok(bitcode) => Some(Library::from_air(&bitcode).expect("the fixture decodes")),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejects the fixture:\n{why}"),
    }
}

fn device(stem: &str) -> Device {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../metal2vulkan-validation/profiles")
        .join(format!("{stem}.json"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let description = DeviceDescription::from_khronos_json(&text, None).expect(stem);
    Device::from_queries(description).expect(stem)
}

/// Profiles with and without device addresses and mesh shading, and the floor.
const PROFILES: [&str; 3] = ["nvidia-rtx5080-laptop", "moltenvk-m3", "runtime-floor"];

/// The texture slots an interface's `slots` list for `stage`, each with its access.
fn texture_slots(
    slots: &BTreeMap<SlotRef, SlotInterface>,
    stage: Stage,
) -> Vec<(u32, TextureAccess)> {
    (slots.iter())
        .filter(|(slot, _)| slot.stage == stage && slot.class == SlotClass::Texture)
        .map(|(slot, used)| match used {
            SlotInterface::Texture(texture) => (slot.index, texture.access),
            other => panic!("texture slot {} holds {other:?}", slot.index),
        })
        .collect()
}

/// Slot 0 listed, with no access.
fn queried() -> Vec<(u32, TextureAccess)> {
    vec![(0, TextureAccess::new(false, false, false))]
}

fn stage(library: &Library, name: &str) -> StageSource {
    StageSource::Function(FunctionDescriptor::new(
        library.function(name).expect("the function"),
    ))
}

#[test]
fn a_vertex_and_a_fragment_function_that_ask_a_textures_sizes_list_it_with_no_access() {
    let Some(library) = library() else {
        return;
    };
    for (vertex, fragment, asking) in [
        ("size_vertex", "seen_fragment", Stage::Vertex),
        ("corner_vertex", "size_fragment", Stage::Fragment),
    ] {
        let mut d = RenderPipelineDescriptor::new(stage(&library, vertex));
        d.fragment = Some(stage(&library, fragment));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
        for stem in PROFILES {
            let pipeline = device(stem)
                .compile_render_pipeline(&d, &Budget::default())
                .unwrap_or_else(|e| panic!("{stem} {vertex}: the pipeline links: {e:?}"));
            assert_eq!(
                texture_slots(&pipeline.interface.slots, asking),
                queried(),
                "{stem}: {vertex} with {fragment}, the {asking:?} function's texture slots"
            );
        }
    }
}

#[test]
fn an_object_and_a_mesh_function_that_ask_a_textures_sizes_list_it_with_no_access() {
    let Some(library) = library() else {
        return;
    };
    let mut d = MeshPipelineDescriptor::new(stage(&library, "size_mesh"));
    d.object = Some(stage(&library, "size_object"));
    d.fragment = Some(stage(&library, "seen_fragment"));
    d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
    let mut compiled = 0;
    for stem in PROFILES {
        // A device without mesh shading refuses the pipeline; the one with it is the first.
        let Ok(pipeline) = device(stem).compile_mesh_pipeline(&d, &Budget::default()) else {
            assert_ne!(stem, PROFILES[0], "{stem}: the mesh pipeline links");
            continue;
        };
        compiled += 1;
        for asking in [Stage::Object, Stage::Mesh] {
            assert_eq!(
                texture_slots(&pipeline.interface.slots, asking),
                queried(),
                "{stem}: the {asking:?} function's texture slots"
            );
        }
    }
    assert!(compiled > 0, "no profile linked the mesh pipeline");
}

#[test]
fn a_kernel_that_asks_a_textures_depth_array_length_samples_or_sizes_lists_it_with_no_access() {
    let Some(library) = library() else {
        return;
    };
    for name in [
        "query_2d",
        "query_3d",
        "query_array",
        "query_samples",
        "query_read_write",
    ] {
        let descriptor = FunctionDescriptor::new(library.function(name).expect("the kernel"));
        for stem in PROFILES {
            let compiled = device(stem)
                .compile_function(&descriptor, &LoweringInputs::new(), &Budget::default())
                .unwrap_or_else(|e| panic!("{stem} {name}: the kernel compiles: {e:?}"));
            assert_eq!(
                texture_slots(&compiled.artifact().interface.slots, Stage::Kernel),
                queried(),
                "{stem}: {name}'s texture slots"
            );
        }
    }
}
