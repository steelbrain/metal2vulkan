//! What a pipeline's linking keeps against Metal's answers, for the owned fixture
//! `examples/icb_linked_arguments` (its functions' bodies are the probes', on an M4 under macOS
//! 27.0.1): which texels a fragment function keeps, which of its inputs it drops, and whether a
//! vertex function returns a value.

use super::linked::fragment_returned;
use super::live::{forward_reach, kept_parameters, Reach, Returned};
use crate::air::abi::ParamRole;
use crate::budget::{Budget, Meter};
use crate::library::Library;
use crate::metal::{BlendFactor, ColorWriteMask, PixelFormat};
use crate::pipeline::testing::{fixtures_dir, llvm_assemble, AssembleError};
use crate::pipeline::{
    ColorAttachmentDescriptor, FunctionDescriptor, MeshPipelineDescriptor,
    RenderPipelineDescriptor, StageEntries, StageSource,
};
use std::collections::BTreeSet;

/// The fixture's library; `None` (skipped visibly) without `llvm-as`.
fn library() -> Option<Library> {
    match llvm_assemble(&fixtures_dir().join("examples/icb_linked_arguments.ll")) {
        Ok(bitcode) => Some(Library::from_air(&bitcode).expect("the fixture decodes")),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected the fixture: {why}"),
    }
}

fn source(library: &Library, name: &str) -> StageSource {
    StageSource::Function(FunctionDescriptor::new(
        library.function(name).expect("function"),
    ))
}

/// Color attachment 0 of `RGBA8Unorm`, as Metal's probes attach.
fn color() -> Option<ColorAttachmentDescriptor> {
    Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm))
}

/// A vertex function returns a value where its return type is not `void`: a struct of varyings,
/// a struct of its position alone, or a bare position.
#[test]
fn a_vertex_function_returns_a_value_where_its_type_is_not_void() {
    let Some(library) = library() else {
        return;
    };
    for (vertex_function, returns) in [
        ("depth_vertex", true),
        ("position_only_vertex", true),
        ("plain_vertex", true),
        ("position_value_vertex", true),
        ("void_store_vertex", false),
        // A post-tessellation vertex function returning its position.
        ("post_tess_vertex", true),
    ] {
        let mut descriptor = RenderPipelineDescriptor::new(source(&library, vertex_function));
        descriptor.rasterization_enabled = false;
        // Twice through one object: the second ask reads the answer the first read, and the two
        // agree, as a creation of the same function after another gets it.
        let entries = StageEntries::new();
        for _ in 0..2 {
            assert_eq!(
                descriptor.vertex_returns_value(&Budget::standard(), &entries),
                Ok(returns),
                "{vertex_function}"
            );
        }
        assert_eq!(
            format!("{entries:?}"),
            "StageEntries { made: 0 }",
            "a plain answer keeps no specialized entry"
        );
    }
}

/// A rasterizing render pipeline whose vertex function returns `void` is refused at its link,
/// with or without a fragment function, as Metal refuses it (`RasterizedVoidVertex`): the compile
/// reads it from the vertex entry it specializes anyway, so a creation asks no question for it.
/// With rasterization disabled it links, and so does every vertex function returning a value.
/// Under OpenGL mode Metal makes it, a state that runs the vertex function and rasterizes nothing
/// (an Apple M3 Max, macOS 27.0.1, `metal2vulkan-conformance/probes/opengl_mode.m`): the compile
/// makes the pipeline of the descriptor with rasterization disabled and no fragment function,
/// its key included (the mode changes no other pipeline's). On a device whose vertex stage stores
/// to buffers (lavapipe's), as the `void` function does.
#[test]
fn a_rasterizing_void_vertex_function_is_refused_at_its_link() {
    use crate::device::{Device, DeviceDescription};
    use crate::error::{DescriptorError, Error};
    let Some(library) = library() else {
        return;
    };
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../metal2vulkan-validation/profiles/lavapipe.json");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let description = DeviceDescription::from_khronos_json(&text, None).expect("profile");
    let device = Device::from_queries(description).expect("device");
    let refused = Err(Error::InvalidDescriptor(
        DescriptorError::RasterizedVoidVertex,
    ));
    for fragment in [None, Some("inputless_fragment")] {
        let mut descriptor = RenderPipelineDescriptor::new(source(&library, "void_store_vertex"));
        descriptor.fragment = fragment.map(|name| source(&library, name));
        descriptor.color_attachments[0] = color();
        let linked = device.compile_render_pipeline(&descriptor, &Budget::standard());
        assert_eq!(linked.map(|_| ()), refused, "{fragment:?} rasterizing");
        let mut gl = descriptor.clone();
        gl.private.open_gl_mode_enabled = true;
        let made = device.compile_render_pipeline(&gl, &Budget::standard());
        descriptor.rasterization_enabled = false;
        descriptor.fragment = None;
        let unrasterized = device.compile_render_pipeline(&descriptor, &Budget::standard());
        let unrasterized = unrasterized.unwrap_or_else(|e| panic!("{fragment:?}: {e}"));
        let made = made.unwrap_or_else(|e| panic!("{fragment:?} OpenGL mode: {e}"));
        assert!(made.graphics.rasterizer_discard, "{fragment:?} OpenGL mode");
        assert_eq!(made, unrasterized, "{fragment:?} OpenGL mode");
    }
    for vertex_function in [
        "position_only_vertex",
        "plain_vertex",
        "position_value_vertex",
    ] {
        let mut descriptor = RenderPipelineDescriptor::new(source(&library, vertex_function));
        descriptor.fragment = Some(source(&library, "inputless_fragment"));
        descriptor.color_attachments[0] = color();
        let linked = device.compile_render_pipeline(&descriptor, &Budget::standard());
        assert!(linked.is_ok(), "{vertex_function}: {linked:?}");
    }
}

/// A pipeline configuration of Metal's fragment rows.
#[derive(Clone, Copy, Debug)]
enum Setup {
    /// Color 0 of `RGBA8Unorm`, every channel written.
    Color,
    /// No color attachment.
    NoColor,
    /// No color attachment, a depth attachment.
    NoColorDepth,
    /// Color 0 of no format, color 1 of `RGBA8Unorm`.
    SecondColor,
    /// Color 0 under write mask `mask`.
    Mask(ColorWriteMask),
    /// Color 0 of `format` under write mask `mask`.
    Format(PixelFormat, ColorWriteMask),
    /// Color 0 and rasterization disabled (the vertex function `void_plain_vertex`).
    RasterOff,
    /// No color attachment and rasterization disabled.
    RasterOffNoColor,
    /// Color 0 and a depth attachment.
    Depth,
    /// Color 0 blending a second source.
    SecondSource,
}

/// The render descriptor of `vertex` and `fragment` under `setup`.
fn setup(
    library: &Library,
    vertex: &str,
    fragment: &str,
    setup: Setup,
) -> RenderPipelineDescriptor {
    let raster_off = matches!(setup, Setup::RasterOff | Setup::RasterOffNoColor);
    let vertex = if raster_off {
        "void_plain_vertex"
    } else {
        vertex
    };
    let mut d = RenderPipelineDescriptor::new(source(library, vertex));
    d.fragment = Some(source(library, fragment));
    d.rasterization_enabled = !raster_off;
    d.color_attachments[0] = match setup {
        Setup::NoColor | Setup::NoColorDepth | Setup::SecondColor | Setup::RasterOffNoColor => None,
        _ => color(),
    };
    match setup {
        Setup::SecondColor => d.color_attachments[1] = color(),
        Setup::Mask(mask) => {
            if let Some(a) = &mut d.color_attachments[0] {
                a.write_mask = mask;
            }
        }
        Setup::Format(format, mask) => {
            let mut a = ColorAttachmentDescriptor::new(format);
            a.write_mask = mask;
            d.color_attachments[0] = Some(a);
        }
        Setup::NoColorDepth | Setup::Depth => d.depth_format = Some(PixelFormat::Depth32Float),
        Setup::SecondSource => {
            if let Some(a) = &mut d.color_attachments[0] {
                a.blending_enabled = true;
                a.source_rgb_blend_factor = BlendFactor::Source1Color;
                a.destination_rgb_blend_factor = BlendFactor::OneMinusSource1Color;
            }
        }
        _ => {}
    }
    d
}

/// A fragment function's texture is kept where Metal keeps it: a texel that reaches a side effect,
/// a depth, stencil or sample mask output, or a color its attachment writes, with or without
/// rasterization; not one that reaches only a color the pipeline has no attachment for, writes no
/// channel of, or a dual-source second color without blending (one row per row of our probes on an
/// M4 under macOS 27.0.1). A color under a partial write mask Metal keeps channel by channel (an
/// alpha the mask leaves out is dropped, a red it writes kept), which the analysis does not track:
/// it keeps the whole color, whatever Metal does.
#[test]
fn a_fragment_function_keeps_its_texture_where_metal_does() {
    let Some(library) = library() else {
        return;
    };
    let rgb = ColorWriteMask::RED
        .union(ColorWriteMask::GREEN)
        .union(ColorWriteMask::BLUE);
    let gba = ColorWriteMask::GREEN
        .union(ColorWriteMask::BLUE)
        .union(ColorWriteMask::ALPHA);
    let partial = true;
    for (fragment, configuration, kept) in [
        ("texel_fragment", Setup::Color, true),
        ("texel_fragment", Setup::NoColor, false),
        ("texel_fragment", Setup::NoColorDepth, false),
        ("texel_fragment", Setup::SecondColor, false),
        ("texel_fragment", Setup::Mask(ColorWriteMask::NONE), false),
        ("texel_fragment", Setup::RasterOff, true),
        ("texel_fragment", Setup::RasterOffNoColor, false),
        ("discarding_fragment", Setup::Color, true),
        ("discarding_fragment", Setup::NoColor, true),
        (
            "discarding_fragment",
            Setup::Mask(ColorWriteMask::NONE),
            true,
        ),
        ("discarding_fragment", Setup::RasterOffNoColor, true),
        ("storing_fragment", Setup::Color, true),
        ("storing_fragment", Setup::NoColor, true),
        ("storing_fragment", Setup::Mask(ColorWriteMask::NONE), true),
        ("storing_fragment", Setup::RasterOffNoColor, true),
        ("second_color_fragment", Setup::Color, false),
        ("second_color_fragment", Setup::NoColor, false),
        ("second_color_fragment", Setup::SecondColor, true),
        ("second_color_fragment", Setup::RasterOff, false),
        // Metal refuses, refuses, makes, refuses, makes, refuses.
        ("texel_fragment", Setup::Mask(rgb), partial),
        ("alpha_fragment", Setup::Color, true),
        ("alpha_fragment", Setup::Mask(rgb), partial),
        (
            "alpha_fragment",
            Setup::Mask(ColorWriteMask::ALPHA),
            partial,
        ),
        ("red_fragment", Setup::Mask(gba), partial),
        ("red_fragment", Setup::Mask(ColorWriteMask::RED), partial),
        ("depth_writing_fragment", Setup::Depth, true),
        ("depth_writing_fragment", Setup::NoColorDepth, true),
        ("mask_fragment", Setup::Color, true),
        ("mask_fragment", Setup::NoColor, true),
        ("stencil_fragment", Setup::Color, true),
        ("dual_source_fragment", Setup::Color, false),
        ("dual_source_fragment", Setup::SecondSource, true),
        ("dual_source_fragment", Setup::NoColor, false),
        // The consumer's row on an M3 Max under macOS 26.6.2: a mask holding none of the
        // format's channels writes nothing, made. One holding them writes a color in part.
        (
            "texel_fragment",
            Setup::Format(PixelFormat::R8Unorm, ColorWriteMask::ALPHA),
            false,
        ),
        (
            "alpha_fragment",
            Setup::Format(PixelFormat::R8Unorm, ColorWriteMask::ALPHA),
            false,
        ),
        (
            "texel_fragment",
            Setup::Format(PixelFormat::R8Unorm, ColorWriteMask::ALL),
            partial,
        ),
        (
            "texel_fragment",
            Setup::Format(PixelFormat::RG8Unorm, ColorWriteMask::BLUE),
            false,
        ),
    ] {
        let descriptor = setup(&library, "plain_vertex", fragment, configuration);
        let Some(StageSource::Function(f)) = &descriptor.fragment else {
            panic!("{fragment}: a fragment function");
        };
        let mut m = Meter::new(&Budget::standard());
        let entry = (StageEntries::new().specialized(f, 0, false, &mut m)).expect(fragment);
        let returned = fragment_returned(&entry.spec, &descriptor.color_attachments);
        let params = kept_parameters(&entry.spec, &returned, &mut m).expect(fragment);
        let texture = entry.spec.ep.params.iter().any(|p| {
            matches!(p.role, ParamRole::Texture(_) | ParamRole::Sampler { .. })
                && params[p.param as usize]
        });
        assert_eq!(texture, kept, "{fragment} {configuration:?}");
    }
}

/// The forward analysis is the backward one's dual, the check a compile makes before it reads a
/// stage input the linking drops as zero (`dropped_fragment_inputs`) resting on it: in every
/// function of the fixture, with nothing and everything of its returned value kept, a parameter's
/// value reaches what the linking keeps (its effects, its returned value, a loop, a branch that
/// decides either) exactly where an instruction the linking keeps reads the parameter.
#[test]
fn values_followed_forward_reach_what_is_kept_exactly_where_the_linking_keeps_their_reads() {
    let Some(library) = library() else {
        return;
    };
    let names: Vec<String> = library.functions().map(|f| f.name.to_string()).collect();
    let mut checked = 0usize;
    for name in &names {
        let descriptor = FunctionDescriptor::new(library.function(name).expect("function"));
        let mut m = Meter::new(&Budget::standard());
        let entry = (StageEntries::new().specialized(&descriptor, 0, false, &mut m)).expect(name);
        for returned in [Returned::Nothing, Returned::All] {
            let kept = kept_parameters(&entry.spec, &returned, &mut m).expect(name);
            for p in &entry.spec.ep.params {
                let params = BTreeSet::from([p.param]);
                let reach = forward_reach(&entry.spec, &params, &returned, &mut m).expect(name);
                assert_eq!(
                    reach == Reach::Kept,
                    kept[p.param as usize],
                    "{name}: parameter {} ({:?}), {returned:?}",
                    p.param,
                    p.role
                );
                checked += 1;
            }
        }
    }
    assert!(checked > 50, "only {checked} parameters checked");
}

/// The `Location`s of the `Input` variables of SPIR-V module `words` (built-ins carry none).
fn input_locations(words: &[u32]) -> Vec<u32> {
    const OP_VARIABLE: u32 = 59;
    const OP_DECORATE: u32 = 71;
    const LOCATION: u32 = 30;
    const INPUT: u32 = 1;
    let mut inputs = Vec::new();
    let mut decorated = Vec::new();
    let mut at = 5;
    while let Some(&first) = words.get(at) {
        let length = (first >> 16) as usize;
        assert!(length > 0, "an instruction of zero words at {at}");
        let word = |k: usize| words.get(at + k).copied().unwrap_or(u32::MAX);
        match first & 0xffff {
            OP_VARIABLE if word(3) == INPUT => inputs.push(word(2)),
            OP_DECORATE if word(2) == LOCATION => decorated.push((word(1), word(3))),
            _ => {}
        }
        at += length;
    }
    let mut out: Vec<u32> = decorated
        .into_iter()
        .filter(|(id, _)| inputs.contains(id))
        .map(|(_, location)| location)
        .collect();
    out.sort_unstable();
    out
}

/// A fragment function's stage input that the vertex function writes no output of, and that the
/// linking drops, is absent from the compiled fragment module: it has no input variable and is
/// read as zero. Metal makes such a state (the probe's `vc`+`fd` without a color
/// attachment, on an M4 under macOS 27.0.1). This holds where the input reaches only a color the
/// pipeline drops, by its value or by a branch on it. An input the linking keeps, by its value
/// or by a branch whose arms make a kept color, keeps its variable, and the link refuses the
/// pair, as Metal does. An input written to a color under a partial write mask is kept, Metal's
/// answer unmeasured.
#[test]
fn a_dropped_unwritten_fragment_input_is_absent_from_the_compiled_fragment() {
    use crate::device::{Device, DeviceDescription};
    let Some(library) = library() else {
        return;
    };
    let rgb = ColorWriteMask::RED
        .union(ColorWriteMask::GREEN)
        .union(ColorWriteMask::BLUE);
    let devices: Vec<(&str, Device)> = ["moltenvk-m3", "runtime-floor"]
        .into_iter()
        .map(|stem| {
            let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../metal2vulkan-validation/profiles")
                .join(format!("{stem}.json"));
            let text = std::fs::read_to_string(&path)
                .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            let description = DeviceDescription::from_khronos_json(&text, None).expect(stem);
            (stem, Device::from_queries(description).expect(stem))
        })
        .collect();
    let color = crate::air::abi::UserKey(b"generated(5colorDv4_f)".to_vec().into());
    for (fragment, configuration, absent) in [
        ("varying_fragment", Setup::Color, false),
        ("varying_fragment", Setup::NoColor, true),
        ("varying_fragment", Setup::Mask(ColorWriteMask::NONE), true),
        ("varying_fragment", Setup::Mask(rgb), false),
        (
            "varying_fragment",
            Setup::Format(PixelFormat::R8Unorm, ColorWriteMask::ALPHA),
            true,
        ),
        ("branching_fragment", Setup::Color, false),
        ("branching_fragment", Setup::NoColor, true),
        ("varying_first_color_fragment", Setup::Color, false),
        ("varying_first_color_fragment", Setup::SecondColor, true),
    ] {
        let row = format!("{fragment} {configuration:?}");
        let descriptor = setup(&library, "position_value_vertex", fragment, configuration);
        let Some(StageSource::Function(f)) = &descriptor.fragment else {
            panic!("{row}: a fragment function");
        };
        let mut m = Meter::new(&Budget::standard());
        let dropped = (StageEntries::new().specialized(f, 0, false, &mut m))
            .and_then(|entry| {
                super::dropped_fragment_inputs(&entry.spec, &descriptor.color_attachments, &mut m)
            })
            .unwrap_or_else(|e| panic!("{row}: {e:?}"));
        assert_eq!(dropped.contains(&color), absent, "{row}: {dropped:?}");
        for (stem, device) in &devices {
            match device.compile_render_pipeline(&descriptor, &Budget::standard()) {
                Ok(pipeline) => {
                    assert!(absent, "{stem} {row}: links though the input is kept");
                    let fragment_module = pipeline.stages.last().expect("a fragment stage");
                    assert_eq!(
                        input_locations(&fragment_module.spirv),
                        Vec::<u32>::new(),
                        "{stem} {row}: the absent input has a variable"
                    );
                }
                Err(e) => assert!(!absent, "{stem} {row}: refused: {e:?}"),
            }
        }
    }
}

/// An unwritten fragment input of a tessellated and of a mesh pipeline: Metal refuses the pair with
/// color 0 attached and makes it without (on an M4 under macOS 27.0.1). Kept, the link refuses the
/// pair; dropped, each compile reads it as zero (no input variable) and links.
#[test]
fn tessellated_and_mesh_pipelines_drop_an_unwritten_fragment_input_as_a_vertex_function_s() {
    use crate::device::{Device, DeviceDescription};
    let Some(library) = library() else {
        return;
    };
    // A profile with tessellation and mesh shading.
    let stem = "nvidia-rtx5080-laptop";
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../metal2vulkan-validation/profiles")
        .join(format!("{stem}.json"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let description = DeviceDescription::from_khronos_json(&text, None).expect(stem);
    let device = Device::from_queries(description).expect(stem);
    let budget = Budget::standard();
    for attached in [true, false] {
        let mut tessellated = RenderPipelineDescriptor::new(source(&library, "post_tess_vertex"));
        tessellated.fragment = Some(source(&library, "varying_fragment"));
        let mut meshed = MeshPipelineDescriptor::new(source(&library, "position_mesh"));
        meshed.fragment = Some(source(&library, "mesh_varying_fragment"));
        if attached {
            tessellated.color_attachments[0] = color();
            meshed.color_attachments[0] = color();
        }
        let compiled = device
            .compile_render_pipeline(&tessellated, &budget)
            .map(|p| p.stages.last().map(|s| s.spirv.clone()));
        match (attached, compiled) {
            (true, compiled) => assert!(compiled.is_err(), "tessellated: links though kept"),
            (false, Ok(Some(spirv))) => assert_eq!(
                input_locations(&spirv),
                Vec::<u32>::new(),
                "tessellated: the absent input has a variable"
            ),
            (false, other) => panic!("tessellated: {other:?}"),
        }
        if !attached {
            let compiled = device
                .compile_mesh_pipeline(&meshed, &budget)
                .map(|p| p.stages.last().map(|s| s.spirv.clone()));
            match compiled {
                Ok(Some(spirv)) => assert_eq!(
                    input_locations(&spirv),
                    Vec::<u32>::new(),
                    "mesh: the absent input has a variable"
                ),
                other => panic!("mesh: {:?}", other.map(|s| s.map(|w| w.len()))),
            }
        }
    }
}

/// Two creations of one content read each stage's one specialized entry: given one `StageEntries`,
/// the second key specializes nothing, and answers as a key that shares nothing.
#[test]
fn two_keys_of_one_content_specialize_each_stage_once() {
    use crate::cache::VariantKey;
    use crate::device::Device;
    let Some(library) = library() else {
        return;
    };
    let description = crate::pipeline::testing::description("lavapipe").expect("lavapipe");
    let device = Device::from_queries(description).expect("lavapipe");
    let budget = Budget::standard();
    let mut descriptor = RenderPipelineDescriptor::new(source(&library, "varying_vertex"));
    descriptor.fragment = Some(source(&library, "depth_writing_fragment"));
    descriptor.color_attachments[0] = color();
    let shared = StageEntries::new();
    let keys = [(); 2]
        .map(|()| device.render_variant_key(&descriptor, &VariantKey::new(), &budget, &shared));
    assert_eq!(format!("{shared:?}"), "StageEntries { made: 2 }");
    for key in keys {
        assert_eq!(key, device.render_pipeline_key(&descriptor, &budget));
        key.expect("the keys");
    }
}

/// A pipeline whose private sample mask drops a sample has its fragment function lowered for its
/// key, from the entry the creation's `StageEntries` holds: one more read of it, no decode apart.
#[test]
fn a_private_sample_mask_s_lowering_reads_the_shared_entry() {
    use crate::cache::VariantKey;
    use crate::device::Device;
    let Some(library) = library() else {
        return;
    };
    let description = crate::pipeline::testing::description("lavapipe").expect("lavapipe");
    let device = Device::from_queries(description).expect("lavapipe");
    let mut descriptor = RenderPipelineDescriptor::new(source(&library, "varying_vertex"));
    descriptor.fragment = Some(source(&library, "depth_writing_fragment"));
    descriptor.color_attachments[0] = color();
    descriptor.depth_format = Some(crate::metal::PixelFormat::Depth32Float);
    descriptor.raster_sample_count = 4;
    let counts = |descriptor: &RenderPipelineDescriptor| {
        let shared = StageEntries::new();
        (device.render_variant_key(descriptor, &VariantKey::new(), &Budget::standard(), &shared))
            .expect("the keys");
        shared.counts()
    };
    let (made, found) = counts(&descriptor);
    descriptor.private.sample_mask = 0b0101;
    assert!(crate::pipeline::private_state::applied_masks(&descriptor).is_some());
    assert_eq!(counts(&descriptor), (made, found + 1));
}
