//! Fragment semantics end to end.
//!
//! The owned fixtures `engine/fragment_discard` (MSL 4.0: demote semantics) and
//! `engine/fragment_discard_msl22` (MSL 2.2: terminate semantics) go through the whole
//! per-function pipeline on every committed profile. Each discard site takes the form of the
//! matrix, the module contains exactly that form's instructions, and it passes L3. The owned
//! fixtures `engine/fragment_rog` and `fragment_rog_msl22` cover raster order groups: the body
//! runs as a function called between `Begin/EndInvocationInterlockEXT`, only the entry kills, and
//! the body's loops stay in it. `engine/fragment_fetch` covers framebuffer fetch: input
//! attachments, ordered between draws. No GPU is used.

use crate::budget::Budget;
use crate::device::requirements::VkFeature;
use crate::device::subgroup::OpBits;
use crate::device::Device;
use crate::device::DeviceProfile;
use crate::error::{Capability, Cause, Error, Feature, IdentityCause, LowerFamily, Needs};
use crate::library::Library;
use crate::lower::fragment::DiscardForm;
use crate::metal::PixelFormat;
use crate::pipeline::artifact::PrecisionNote;
use crate::pipeline::descriptor::{
    ColorAttachmentDescriptor, FunctionDescriptor, RenderPipelineDescriptor, StageSource,
};
use crate::pipeline::lower_inputs::LoweringInputs;
use crate::pipeline::testing::{
    compile, compile_with, description, device, engine_dir, engine_fixture, interlocked_coherence,
    link_and_validate, llvm_assemble, llvm_assemble_text, moltenvk_msl_compile, profile,
    profile_without, spirv_insts, typed_module, AssembleError, Scratch,
};
use crate::spirv::ids::FuncId;
use crate::spirv::ir::{ExecMode, Inst, MemoryOrder, Scope, Terminator, TypedModule};
use crate::spirv::testing::{committed_profiles, is_moltenvk_capture};

/// What a module's discard lowering left behind.
#[derive(Debug, Default, PartialEq, Eq)]
struct Kills {
    demotes: usize,
    kills: usize,
    terminates: usize,
}

/// Compile `entry` on `p`, check its discard sites all took `form` and that the module holds
/// exactly that form's instructions, and run L3 on the compiled artifact.
fn check_form(bc: &[u8], entry: &str, stem: &str, p: &DeviceProfile, form: DiscardForm) {
    let (plan, module) =
        typed_module(bc, entry, p).unwrap_or_else(|e| panic!("{entry} on {stem}: {e}"));
    let fp = &plan.families.fragment;
    assert!(!fp.discards.is_empty(), "{entry}: no discard site");
    for (site, f) in &fp.discards {
        assert_eq!(*f, form, "{entry} on {stem}: site {site:?}");
    }
    let mut k = Kills::default();
    for b in module.blocks() {
        k.demotes += b
            .insts
            .iter()
            .filter(|n| matches!(n.inst, Inst::DemoteToHelperInvocation))
            .count();
        match b.term {
            Terminator::Kill => k.kills += 1,
            Terminator::TerminateInvocation => k.terminates += 1,
            _ => {}
        }
    }
    // One kill per site or at the entry's single return, and one per whole-quad exit, which a
    // demoting site's function places too.
    let killed = |n| {
        if fp.terminate_invocation {
            Kills {
                terminates: n,
                ..Kills::default()
            }
        } else {
            Kills {
                kills: n,
                ..Kills::default()
            }
        }
    };
    let exits = fp.quad_exits.len();
    let expected = match form {
        DiscardForm::Demote => Kills {
            demotes: 1,
            ..killed(exits)
        },
        DiscardForm::Terminate | DiscardForm::Predicate => killed(1 + exits),
    };
    assert_eq!(k, expected, "{entry} on {stem} ({form:?})");
    let a = compile(bc, entry, p).unwrap_or_else(|e| panic!("{entry} on {stem}: {e}"));
    link_and_validate(&a, p).unwrap_or_else(|e| panic!("{entry} on {stem}: L3: {e}"));
}

fn refusal(bc: &[u8], entry: &str, p: &DeviceProfile) -> (Feature, Needs) {
    match compile(bc, entry, p) {
        Err(Error::Unsupported(u)) => (u.feature, u.needs),
        other => panic!("{entry}: expected a refusal, got {:?}", other.map(|_| ())),
    }
}

/// The runtime's floor without `shaderDemoteToHelperInvocation`, a device below that floor: the
/// one that predicates a discard.
const NO_DEMOTE: &str = "runtime-floor without shaderDemoteToHelperInvocation";

fn no_demote() -> DeviceProfile {
    crate::pipeline::testing::profile_without(
        "runtime-floor",
        &[VkFeature::ShaderDemoteToHelperInvocation],
    )
    .expect(NO_DEMOTE)
}

/// The committed profiles and [`NO_DEMOTE`]'s.
fn discard_profiles() -> Vec<(String, DeviceProfile)> {
    let mut out = committed_profiles().expect("profiles");
    out.push((NO_DEMOTE.to_string(), no_demote()));
    out
}

/// MSL ≥ 2.3 demotes (or predicates without demote); MSL < 2.3 terminates when nothing tangled
/// follows, and otherwise takes MSL 2.3's form, a loop or a simdgroup operation after the site
/// included, as an M4 runs a discarded MSL 2.2 thread as an MSL 2.3 one. A site before a simdgroup
/// operation is predicated with a whole-quad exit before it where the profile has fragment quad
/// operations; elsewhere it demotes, or is the device gap without demote.
#[test]
fn discard_forms_follow_the_d6_matrix() {
    let (new, old) = (
        engine_fixture("fragment_discard"),
        engine_fixture("fragment_discard_msl22"),
    );
    let profiles = discard_profiles();
    for (stem, p) in &profiles {
        let helper = if p.fields().fragment.demote_to_helper {
            DiscardForm::Demote
        } else {
            DiscardForm::Predicate
        };
        check_form(&new, "discard_demote", stem, p, helper);
        check_form(&old, "discard_terminate", stem, p, DiscardForm::Terminate);
        check_form(&old, "discard_derivative", stem, p, helper);
        check_form(&old, "discard_loop", stem, p, helper);
        simd_after_discard(&old, "discard_simd", stem, p);
    }
}

/// A module of Apple's OpenGL front end states its own language, `OpenGL GLSL` 1.0.0
/// (`metadata/open_gl_language`), or `OpenGL Program` for an assembly program, whose fast math it
/// states both disabled and enabled (`metadata/open_gl_program`). Each of its functions compiles on
/// every profile to the module it has where it states MSL 2.2 and one math mode instead, and passes
/// L3. A discard ends the invocation where nothing after it can tell, and keeps a helper where a
/// derivative follows, as at MSL 2.2. With both math modes a `half` colour takes the notes of a
/// module with fast math.
#[test]
fn a_module_of_opengl_s_front_end_compiles_and_discards_as_msl_before_2_3_does() {
    for (fixture, language) in [
        ("open_gl_language", "OpenGL GLSL"),
        ("open_gl_program", "OpenGL Program"),
    ] {
        let path = metal2vulkan_devtools::fixtures_dir().join(format!("metadata/{fixture}.ll"));
        let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path:?}: {e}"));
        let stated = format!("!{{!\"{language}\", i32 1, i32 0, i32 0}}");
        assert_eq!(text.matches(&stated).count(), 1);
        let metal = text.replace(&stated, "!{!\"Metal\", i32 2, i32 2, i32 0}");
        let [off, on] = ["disable", "enable"].map(|to| format!("air.compile.fast_math_{to}"));
        let both = text.contains(&off);
        assert_eq!(both, fixture == "open_gl_program");
        // One mode alone: the other's node repeats it.
        let metal = metal.replace(&off, &on);
        let [gl, metal] = [&text, &metal].map(|t| llvm_assemble_text(t));
        for (stem, p) in &discard_profiles() {
            let helper = if p.fields().fragment.demote_to_helper {
                DiscardForm::Demote
            } else {
                DiscardForm::Predicate
            };
            check_form(&gl, "gl_cutout", stem, p, DiscardForm::Terminate);
            check_form(&gl, "gl_cutout_edge", stem, p, helper);
            let entries = ["gl_vertex", "gl_cutout", "gl_cutout_edge", "gl_transform"];
            for entry in entries.into_iter().chain(both.then_some("gl_halves")) {
                let what = format!("{entry} of {fixture} on {stem}");
                let [a, b] = [&gl, &metal]
                    .map(|bc| compile(bc, entry, p).unwrap_or_else(|e| panic!("{what}: {e}")));
                link_and_validate(&a, p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
                assert_eq!(a.module.words, b.module.words, "{what}");
                assert_eq!(a.precision, b.precision, "{what}");
                let halves = [&a, &b].map(|s| s.interface.io.half_fast_colors.as_slice());
                let color: &[u32] = if entry == "gl_halves" { &[0] } else { &[] };
                assert_eq!(halves, [color; 2], "{what}");
            }
        }
    }
}

/// Whether profile `p` runs quad operations in the fragment stage, which a whole-quad exit
/// needs.
fn fragment_quads(p: &DeviceProfile) -> bool {
    let f = &p.fields().subgroup.fragment;
    f.supported && f.ops.contains(OpBits::QUAD)
}

/// Check `entry`, whose discard a simdgroup operation follows, on profile `p`: predicated with one
/// whole-quad exit where the profile has fragment quad operations, else demoted, else refused
/// needing demote. Where the discard has its form and the device runs no subgroup operation in the
/// fragment stage (the runtime's floor), the simdgroup operation is refused needing that stage.
///
/// Where the discard form allows it but the profile lacks `shaderQuadControl`, the simdgroup
/// operation is refused needing it: it counts the helpers Metal runs, which only full quads give.
fn simd_after_discard(bc: &[u8], entry: &str, stem: &str, p: &DeviceProfile) {
    let formed = fragment_quads(p) || p.fields().fragment.demote_to_helper;
    let full_quads = p.fields().subgroup.quad_control;
    if formed && !p.fields().subgroup.fragment.supported {
        let stage = crate::pipeline::sym::Stage::Fragment;
        assert_eq!(
            refusal(bc, entry, p),
            (
                Feature::SubgroupOperations,
                Needs::AnyOf(vec![vec![Capability::Property(
                    crate::device::requirements::VkProperty::SubgroupStage(stage)
                )]])
            ),
            "{entry} on {stem}"
        );
    } else if formed && !full_quads {
        assert_eq!(
            refusal(bc, entry, p),
            (
                Feature::SubgroupOperations,
                Needs::AnyOf(vec![vec![Capability::Feature(
                    VkFeature::ShaderQuadControl
                )]])
            ),
            "{entry} on {stem}"
        );
    } else if fragment_quads(p) {
        check_form(bc, entry, stem, p, DiscardForm::Predicate);
        let (plan, _) = typed_module(bc, entry, p).expect("plan");
        assert_eq!(
            plan.families.fragment.quad_exits.len(),
            1,
            "{entry} on {stem}"
        );
    } else if p.fields().fragment.demote_to_helper {
        check_form(bc, entry, stem, p, DiscardForm::Demote);
    } else {
        assert_eq!(
            refusal(bc, entry, p),
            (
                Feature::Lowering(LowerFamily::Fragment),
                Needs::AnyOf(vec![vec![Capability::Feature(
                    VkFeature::ShaderDemoteToHelperInvocation
                )]])
            ),
            "{entry} on {stem}"
        );
    }
}

/// The `if !discarded` selections of `m`: conditional branches on the negation of a load of a
/// `Private` variable, as the guard of a side effect a predicated site reaches is written.
fn discard_guards(m: &TypedModule) -> usize {
    use crate::spirv::ir::{StorageClass, UnOp, ValueOrigin};
    let defs: std::collections::HashMap<_, _> = m
        .blocks()
        .iter()
        .flat_map(|b| &b.insts)
        .filter_map(|n| n.result.map(|r| (r, &n.inst)))
        .collect();
    let private = |v: crate::spirv::ids::Value| {
        matches!(
            m.values().get(v.index()).map(|d| d.origin),
            Some(ValueOrigin::Global(g))
                if m.globals().get(g.index()).is_some_and(|g| g.class == StorageClass::Private)
        )
    };
    let loaded = |v| matches!(defs.get(&v), Some(Inst::Load { ptr, .. }) if private(*ptr));
    let not_discarded =
        |v| matches!(defs.get(&v), Some(Inst::Unary { op: UnOp::LogicalNot, a }) if loaded(*a));
    m.blocks()
        .iter()
        .filter(|b| matches!(&b.term, Terminator::CondBranch { cond, .. } if not_discarded(*cond)))
        .count()
}

/// A side effect after a demoted discard needs no guard (a helper invocation has none); after a
/// predicated one it runs only where the invocation was not discarded, under `if !discarded`.
/// `discard_then_store` demotes where the profile has demote, and is predicated with its store
/// guarded where it does not ([`NO_DEMOTE`]). Every module passes L3.
#[test]
fn predication_guards_the_side_effects_after_a_site() {
    let bc = engine_fixture("fragment_discard");
    let mut predicated = 0;
    for (stem, p) in discard_profiles() {
        let f = p.fields();
        if !f.leaf.fragment_stores_and_atomics {
            continue;
        }
        let what = format!("discard_then_store on {stem}");
        let (form, guards) = if f.fragment.demote_to_helper {
            (DiscardForm::Demote, 0)
        } else {
            predicated += 1;
            (DiscardForm::Predicate, 1)
        };
        check_form(&bc, "discard_then_store", &stem, &p, form);
        let (plan, m) =
            typed_module(&bc, "discard_then_store", &p).unwrap_or_else(|e| panic!("{what}: {e}"));
        assert_eq!(plan.families.fragment.guarded.len(), guards, "{what}");
        assert_eq!(discard_guards(&m), guards, "{what}");
        let a = compile(&bc, "discard_then_store", &p).unwrap_or_else(|e| panic!("{what}: {e}"));
        link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
    }
    assert!(predicated > 0, "no profile predicates");
}

/// The owned fixture `rch_guarded_effects`'s side effects after a predicated discard, each under
/// `if !discarded`: a store, an atomic and the store its old value indexes (two guards; the
/// atomic's result is merged with zero for a discarded invocation), a store in a loop, a texture
/// write, a copy. They are predicated where the profile has no demote
/// ([`NO_DEMOTE`]); `rch_guarded_simd`'s simdgroup sum is refused there needing
/// demote, as no whole-quad exit can be placed on a profile without fragment quad operations. A
/// device that demotes (`moltenvk-m3`, `intel-arl-anv`) demotes each and guards nothing; the
/// simdgroup sum, which counts the helpers Metal runs, is refused needing `shaderQuadControl`
/// where the device lacks it (`moltenvk-m3`), as only full quads give those helpers. Every module
/// passes L3.
#[test]
fn a_predicated_discard_guards_each_later_store_atomic_and_image_write() {
    use crate::spirv::ir::ValueOrigin;
    let bc = engine_fixture("rch_guarded_effects");
    // (entry, its side effects after the discard)
    let cases = [
        ("rch_guarded_store", 1),
        ("rch_guarded_atomic", 2),
        ("rch_guarded_loop", 1),
        ("rch_guarded_write", 1),
        ("rch_guarded_copy", 1),
        ("rch_guarded_simd", 1),
    ];
    let committed = |stem: &str| profile(stem).expect("profile");
    for (stem, p) in [
        ("moltenvk-m3", committed("moltenvk-m3")),
        (NO_DEMOTE, no_demote()),
        ("intel-arl-anv", committed("intel-arl-anv")),
    ] {
        for (entry, effects) in cases {
            let what = format!("{entry} on {stem}");
            let demotes = p.fields().fragment.demote_to_helper;
            let simd = entry == "rch_guarded_simd";
            if simd && !demotes && !fragment_quads(&p) {
                // No whole-quad exit can drop a quad of discarded invocations before the sum,
                // and no demote keeps them helpers.
                assert_eq!(
                    refusal(&bc, entry, &p),
                    (
                        Feature::Lowering(LowerFamily::Fragment),
                        Needs::AnyOf(vec![vec![Capability::Feature(
                            VkFeature::ShaderDemoteToHelperInvocation
                        )]])
                    ),
                    "{what}"
                );
                continue;
            }
            if simd && !p.fields().subgroup.quad_control {
                assert_eq!(
                    refusal(&bc, entry, &p),
                    (
                        Feature::SubgroupOperations,
                        Needs::AnyOf(vec![vec![Capability::Feature(
                            VkFeature::ShaderQuadControl
                        )]])
                    ),
                    "{what}"
                );
                continue;
            }
            // Predicated where the profile has no demote.
            let predicated = !demotes;
            let (plan, m) = typed_module(&bc, entry, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            let fp = &plan.families.fragment;
            let form = if predicated {
                DiscardForm::Predicate
            } else {
                DiscardForm::Demote
            };
            assert!(!fp.discards.is_empty(), "{what}");
            assert!(fp.discards.values().all(|f| *f == form), "{what}: {fp:?}");
            let guards = if predicated { effects } else { 0 };
            assert_eq!(fp.guarded.len(), guards, "{what}: {:?}", fp.guarded);
            assert_eq!(discard_guards(&m), guards, "{what}");
            if predicated && entry == "rch_guarded_atomic" {
                // The atomic's old value is merged with a constant for a discarded invocation.
                let zero_merged = m.blocks().iter().flat_map(|b| &b.phis).any(|phi| {
                    phi.incoming.iter().any(|(v, _)| {
                        matches!(
                            m.values().get(v.index()).map(|d| d.origin),
                            Some(ValueOrigin::Const(_))
                        )
                    })
                });
                assert!(zero_merged, "{what}: no merge of the atomic's result");
            }
            let a = compile(&bc, entry, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
        }
    }
}

/// A module that does not state its language version cannot say which discard semantics apply, so a
/// discard there is refused.
#[test]
fn a_discard_without_a_language_version_is_refused() {
    let src = engine_dir().join("fragment_discard_msl22.ll");
    let text = std::fs::read_to_string(&src).expect("fixture text");
    let stripped: String = text
        .lines()
        .filter(|l| !l.starts_with("!air.language_version"))
        .map(|l| format!("{l}\n"))
        .collect();
    assert_ne!(stripped.len(), text.len(), "the fixture states its version");
    let bc = llvm_assemble_text(&stripped);
    let (_, p) = committed_profiles()
        .expect("profiles")
        .into_iter()
        .find(|(s, _)| s == "moltenvk-m3")
        .expect("moltenvk-m3");
    assert_eq!(
        refusal(&bc, "discard_terminate", &p),
        (
            Feature::Lowering(LowerFamily::Fragment),
            Needs::NotImplemented
        )
    );
}

/// Whether module `words` holds a constant composite of 256 or more constituents: Metal's sRGB
/// table (`lower::arith::srgb::declare`), which no other initializer of these fixtures reaches.
pub(super) fn holds_srgb_table(words: &[u32]) -> bool {
    const CONSTANT_COMPOSITE: u32 = crate::spv::Op::ConstantComposite as u32;
    for inst in spirv_insts(words) {
        if inst[0] & 0xffff == CONSTANT_COMPOSITE && inst.len() >= 3 + 256 {
            return true;
        }
    }
    false
}

/// The attachments of a pipeline a guest made: color 0 of `pf`, unblended under every channel,
/// beside an `RG16Float` color 1 and an `RGB10A8_2P_XR10` color 2, both of mask none.
fn fetched_colors(pf: PixelFormat) -> Vec<Option<ColorAttachmentDescriptor>> {
    use crate::metal::ColorWriteMask;
    let fetched = ColorAttachmentDescriptor::new(pf);
    let mut read = ColorAttachmentDescriptor::new(PixelFormat::RG16Float);
    read.write_mask = ColorWriteMask::NONE;
    let mut unwritten = ColorAttachmentDescriptor::new(PixelFormat::RGB10A82PXR10);
    unwritten.write_mask = ColorWriteMask::NONE;
    vec![Some(fetched), Some(read), Some(unwritten)]
}

/// The attachments of a pipeline whose function reads color 0 of `pf`: color 0 written under every
/// channel where the function writes it (`writes_read`), else of mask none, and an `RGBA32Float`
/// color 1 written where the function writes color 0 not.
fn read_colors(pf: PixelFormat, writes_read: bool) -> Vec<Option<ColorAttachmentDescriptor>> {
    use crate::metal::ColorWriteMask;
    let mut read = ColorAttachmentDescriptor::new(pf);
    let mut wide = ColorAttachmentDescriptor::new(PixelFormat::RGBA32Float);
    match writes_read {
        true => wide.write_mask = ColorWriteMask::NONE,
        false => read.write_mask = ColorWriteMask::NONE,
    }
    vec![Some(read), Some(wide)]
}

/// The lowering inputs `Device::compile_render_pipeline` gives a fragment function of a render
/// pipeline whose color attachments are `colors`, on `p`.
fn fetch_inputs(colors: &[Option<ColorAttachmentDescriptor>], p: &DeviceProfile) -> LoweringInputs {
    let mut inputs = LoweringInputs::new();
    let modes = (false, false, Default::default());
    inputs.held_colors = crate::pipeline::color_writes::held_colors(
        crate::pipeline::color_writes::Attachments::written(colors),
        modes,
        p,
    );
    inputs
}

/// Function `name` of the library of bitcode `bc`.
fn library_function(bc: &[u8], name: &str) -> FunctionDescriptor {
    FunctionDescriptor::new(
        Library::from_air(bc)
            .expect("library")
            .function(name)
            .expect("function"),
    )
}

/// A fragment function reads either `BGR10_XR` format or `BGRA10_XR` at color 0 (`exf_fetch_blend`'s `float4`,
/// every lane of it, color 0 written back) and an `RGB10A8_2P_XR10` color 0's red, green and blue
/// (`xrf_fetch`'s `float4` and `half4` reads, an `RGBA32Float` color 1 written alone) on every
/// committed profile: each read
/// decodes the image's codes and records `PrecisionNote::ExtendedRangeFetch`, and the function's
/// interface names the attachment among its extended-range colors, which link holds to the
/// pipeline's. The whole pipeline of each links on `moltenvk-m3` and `lavapipe`.
#[test]
fn a_fetched_extended_unorm_attachment_is_decoded() {
    let (blend, rgb) = (
        engine_fixture("exf_fetch_blend"),
        engine_fixture("xrf_fetch"),
    );
    let note = PrecisionNote::ExtendedRangeFetch;
    let reads = [
        (PixelFormat::BGR10XR, &blend, "exf_fetch_blend"),
        (PixelFormat::BGR10XRSRGB, &blend, "exf_fetch_blend"),
        (PixelFormat::BGRA10XR, &blend, "exf_fetch_blend"),
        (PixelFormat::RGB10A82PXR10, &rgb, "xrf_fetch_read_rgb"),
        (PixelFormat::RGB10A82PXR10, &rgb, "xrf_fetch_read_rgb_half"),
    ];
    let mut checked = 0;
    for (stem, p) in committed_profiles().expect("profiles") {
        for (pf, bc, entry) in reads {
            let colors = read_colors(pf, entry == "exf_fetch_blend");
            let what = format!("{stem}: {pf:?} {entry}");
            let a = compile_with(bc, entry, &p, &fetch_inputs(&colors, &p))
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            assert!(a.precision.contains(&note), "{what}: {:?}", a.precision);
            if pf == PixelFormat::BGR10XRSRGB {
                assert!(
                    a.precision.contains(&PrecisionNote::DevicePackConversion),
                    "{what}"
                );
            }
            assert!(
                a.interface.io.held(0).unorm().is_some(),
                "{what}: {:?}",
                a.interface.io.held_colors
            );
            checked += 1;
        }
    }
    assert!(checked > 0, "no committed profile");
    let io = engine_fixture("stage_io");
    for stem in ["moltenvk-m3", "lavapipe"] {
        let dev = device(stem);
        for (pf, bc, entry) in reads {
            let mut d = RenderPipelineDescriptor::new(StageSource::Function(library_function(
                &io,
                "stage_io_vertex_position",
            )));
            d.fragment = Some(StageSource::Function(library_function(bc, entry)));
            let colors = read_colors(pf, entry == "exf_fetch_blend");
            for (i, c) in colors.into_iter().enumerate() {
                d.color_attachments[i] = c;
            }
            let made = dev.compile_render_pipeline(&d, &Budget::standard());
            assert!(
                made.is_ok(),
                "{stem}: {pf:?} {entry}: {:?}",
                made.map(|_| ())
            );
        }
    }
}

/// A fragment function reads each padded 10-bit format at color 0 (`pfx_fetch`'s `float4` and
/// `half4` reads) on every committed profile, through the element alone, the attachment's input and,
/// where the device has it, its tile image: the element's texels are `uint`s, which the read
/// decodes, recording `PrecisionNote::ExtendedRangeFetch` and
/// `PrecisionNote::DevicePackConversion`, and the interface names the attachment as held raw. An
/// integer read is Metal's pipeline error.
#[test]
fn a_fetched_padded_attachment_is_decoded() {
    use crate::pipeline::sym::{PushField, SampledType};
    let bc = engine_fixture("pfx_fetch");
    let formats = [
        PixelFormat::R10UnormX6,
        PixelFormat::R10UnormX6SRGB,
        PixelFormat::RG10UnormX12,
        PixelFormat::RG10UnormX12SRGB,
        PixelFormat::RGB10A2UnormSRGB,
    ];
    let tiled = tile_image_device();
    let mut profiles: Vec<(String, DeviceProfile, bool)> = (committed_profiles())
        .expect("profiles")
        .into_iter()
        .map(|(stem, p)| (stem.to_string(), p, false))
        .collect();
    assert!(!profiles.is_empty(), "no committed profile");
    profiles.push(("tile images".to_owned(), tiled.profile().clone(), true));
    for (stem, p, tile) in &profiles {
        for pf in formats {
            for entry in ["pfx_fetch_read", "pfx_fetch_read_half"] {
                let colors = read_colors(pf, false);
                for input in [false, true] {
                    let what = format!("{stem}: {pf:?} {entry}, input {input}");
                    let mut inputs = fetch_inputs(&colors, p);
                    inputs.input_attachments = match input {
                        true => crate::pipeline::color_writes::input_attachments(&colors, false, p),
                        false => Default::default(),
                    };
                    inputs.tile_image_attachments = *tile && input;
                    let a = compile_with(&bc, entry, p, &inputs)
                        .unwrap_or_else(|e| panic!("{what}: {e}"));
                    for note in [
                        PrecisionNote::ExtendedRangeFetch,
                        PrecisionNote::DevicePackConversion,
                    ] {
                        assert!(a.precision.contains(&note), "{what}: {note:?}");
                    }
                    let read = PushField::FetchedColor {
                        color: 0,
                        texels: SampledType::Uint,
                    };
                    let fields = &a.interface.push.fields;
                    assert!(fields.iter().any(|f| f.field == read), "{what}");
                    assert_eq!(a.interface.in_place_colors.contains(&0), input, "{what}");
                    assert!(a.interface.io.held(0).raw().is_some(), "{what}");
                    assert!(a.interface.io.decoded_fetches.is_empty(), "{what}");
                    link_and_validate(&a, p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
                }
            }
        }
    }
    let io = engine_fixture("stage_io");
    for (stem, pf) in ["moltenvk-m3", "lavapipe"]
        .into_iter()
        .flat_map(|stem| formats.map(|pf| (stem, pf)))
    {
        let vertex = library_function(&io, "stage_io_vertex_position");
        let mut d = RenderPipelineDescriptor::new(StageSource::Function(vertex));
        d.fragment = Some(StageSource::Function(library_function(
            &bc,
            "pfx_fetch_read",
        )));
        for (i, c) in read_colors(pf, false).into_iter().enumerate() {
            d.color_attachments[i] = c;
        }
        let made = device(stem).compile_render_pipeline(&d, &Budget::standard());
        assert!(made.is_ok(), "{stem}: {pf:?}: {:?}", made.map(|_| ()));
    }
}

/// A fragment function reads an `RGBX8Unorm`, `RGBX16Float` or `RGBX32Float` attachment through its
/// element, its input attachment or its tile image, as `float4` and as `half4`: each module is
/// valid, and only a read in place puts alpha one over the image's X.
#[test]
fn a_fetched_rgbx_attachment_reads_alpha_one() {
    let bc = engine_fixture("pfx_fetch");
    let tiled = tile_image_device();
    let mut profiles: Vec<(String, DeviceProfile, bool)> = (committed_profiles())
        .expect("profiles")
        .into_iter()
        .map(|(stem, p)| (stem.to_string(), p, false))
        .collect();
    assert!(!profiles.is_empty(), "no committed profile");
    profiles.push(("tile images".to_owned(), tiled.profile().clone(), true));
    let formats = [
        PixelFormat::RGBX8Unorm,
        PixelFormat::RGBX16Float,
        PixelFormat::RGBX32Float,
    ];
    for ((stem, p, tile), pf) in profiles.iter().flat_map(|p| formats.map(|pf| (p, pf))) {
        for entry in ["pfx_fetch_read", "pfx_fetch_read_half"] {
            let colors = read_colors(pf, false);
            for input in [false, true] {
                let what = format!("{stem}: {pf:?} {entry}, input {input}");
                let mut inputs = fetch_inputs(&colors, p);
                if input {
                    inputs.input_attachments =
                        crate::pipeline::color_writes::input_attachments(&colors, false, p);
                }
                inputs.tile_image_attachments = *tile && input;
                let a =
                    compile_with(&bc, entry, p, &inputs).unwrap_or_else(|e| panic!("{what}: {e}"));
                assert_eq!(a.interface.in_place_colors.contains(&0), input, "{what}");
                let (_, words) =
                    link_and_validate(&a, p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
                assert_eq!(alphas_of_one(&words), usize::from(input), "{what}");
            }
        }
    }
}

/// How many times `words` puts the constant one into a value's fourth component. A function's return
/// of a struct inserts too, at its members' places.
fn alphas_of_one(words: &[u32]) -> usize {
    use crate::spv::Op;
    let all = instructions(words);
    let of = |op: Op| all.iter().filter(move |w| w[0] & 0xffff == op as u32);
    let ones: Vec<u32> = of(Op::Constant)
        .filter(|w| w[3..] == [1f32.to_bits()])
        .map(|w| w[2])
        .collect();
    of(Op::CompositeInsert)
        .filter(|w| ones.contains(&w[3]) && w[5..] == [3])
        .count()
}

/// An explicit color input and the destination of a blend on that color share
/// the same word and sample. Validate both branches of the in-place read and the
/// element alone, including the coherent tile-image form.
#[test]
fn xr_srgb_blend_and_color_input_share_the_fetch_plan() {
    use crate::metal::BlendFactor;
    use crate::pipeline::sym::PushField;
    let bc = engine_fixture("exf_fetch_blend");
    let dev = tile_image_device();
    let p = dev.profile();
    let formats = [PixelFormat::BGR10XRSRGB, PixelFormat::BGRA10XRSRGB];
    for (pf, multisampled) in formats.into_iter().flat_map(|pf| [(pf, false), (pf, true)]) {
        let mut colors = read_colors(pf, true);
        let c = colors[0].as_mut().unwrap();
        c.blending_enabled = true;
        c.destination_rgb_blend_factor = BlendFactor::One;
        for (input, tile) in [(false, false), (true, false), (true, true)] {
            let mut inputs = fetch_inputs(&colors, p);
            inputs.multisampled = multisampled;
            if input {
                inputs.input_attachments =
                    crate::pipeline::color_writes::input_attachments(&colors, false, p);
            }
            inputs.tile_image_attachments = tile;
            let a = compile_with(&bc, "exf_fetch_blend", p, &inputs).expect("fetch and blend");
            let io = &a.interface;
            assert_eq!(
                io.push
                    .fields
                    .iter()
                    .filter(|f| matches!(f.field, PushField::FetchedColor { color: 0, .. }))
                    .count(),
                1
            );
            assert_eq!(io.in_place_colors.contains(&0), input);
            assert!(io.io.decoded_fetches.contains(&0));
            assert!(a.precision.contains(&PrecisionNote::ExtendedRangeFetch));
            assert!(a.precision.contains(&PrecisionNote::ExtendedRangeBlend));
            assert_eq!(
                a.precision
                    .contains(&PrecisionNote::UnorderedFetchWithinDraw),
                !tile
            );
            assert_eq!(
                a.precision
                    .contains(&PrecisionNote::UndefinedFetchInHelpers),
                tile
            );
            let (_, words) = link_and_validate(&a, p).expect("XR fetch and blend spirv-val");
            assert_eq!(subpass_images(&words), usize::from(input && !tile));
        }
    }
}

/// A read of an `RGB10A8_2P_XR10` color 0 whose function may use its alpha lane
/// (`exf_fetch_blend`'s `float4`, read whole into its blend) is refused at color 0 on every
/// committed profile without the attachment feedback loop, as needing it
/// (`VkFeature::AttachmentFeedbackLoopLayout`): its alpha plane is read only in that loop
/// ([`a_fetched_two_plane_attachment_reads_its_alpha_plane`]). A read of a format held raw, the remaining
/// `_sRGB` twins of Apple's extended-range
/// formats (`exf_fetch_blend`'s, and `exf_fetch_three`'s `float4` and `half4` of the
/// `RGB10A8_2P_XR10_sRGB` twin among two such attachments), is refused `NotImplemented(Format)`
/// naming `FormatCause::ExtendedRangeRead`. The guest's whole pipeline of the alpha read is
/// refused as needing the loop on `moltenvk-m3`.
#[test]
fn a_fetched_extended_range_attachment_is_refused() {
    use crate::error::{Attachment, Cause, FormatCause};
    let (blend, three) = (
        engine_fixture("exf_fetch_blend"),
        engine_fixture("exf_fetch_three"),
    );
    let refused = |r: Result<std::sync::Arc<crate::library::FunctionArtifact>, Error>,
                   cause: FormatCause,
                   what: &str| match r {
        Err(Error::Unsupported(u)) => {
            assert_eq!(u.feature, Feature::Format, "{what}: {u:?}");
            assert_eq!(u.needs, Needs::NotImplemented, "{what}: {u:?}");
            assert_eq!(u.cause, Some(Cause::Format(cause)), "{what}: {u:?}");
            let at = u.location.as_ref().and_then(|l| l.attachment());
            assert_eq!(at, Some(Attachment::Color(0)), "{what}: {u:?}");
        }
        other => panic!("{what}: {:?}", other.as_ref().map(|a| &a.facts)),
    };
    let looped = |p: &DeviceProfile| {
        (p.fields().enabled.features).contains(&VkFeature::AttachmentFeedbackLoopLayout)
    };
    let needs_loop = |r: Result<std::sync::Arc<crate::library::FunctionArtifact>, Error>,
                      what: &str| match r {
        Err(Error::Unsupported(u)) => {
            let loop_ = Capability::Feature(VkFeature::AttachmentFeedbackLoopLayout);
            assert_eq!(u.needs, Needs::AnyOf(vec![vec![loop_]]), "{what}: {u:?}");
            let at = u.location.as_ref().and_then(|l| l.attachment());
            assert_eq!(at, Some(Attachment::Color(0)), "{what}: {u:?}");
        }
        other => panic!("{what}: {:?}", other.as_ref().map(|a| &a.facts)),
    };
    let xr = [(
        PixelFormat::RGB10A82PXR10SRGB,
        FormatCause::ExtendedRangeRead,
    )];
    let mut checked = 0;
    for (stem, p) in committed_profiles().expect("profiles") {
        if !looped(&p) {
            let colors = fetched_colors(PixelFormat::RGB10A82PXR10);
            let r = compile_with(&blend, "exf_fetch_blend", &p, &fetch_inputs(&colors, &p));
            needs_loop(r, &format!("{stem}: RGB10A82PXR10"));
        }
        for (pf, cause) in xr {
            let colors = fetched_colors(pf);
            let r = compile_with(&blend, "exf_fetch_blend", &p, &fetch_inputs(&colors, &p));
            refused(r, cause, &format!("{stem}: {pf:?}"));
            checked += 1;
        }
        let mut both = fetched_colors(PixelFormat::RGB10A82PXR10SRGB);
        both[1] = Some(ColorAttachmentDescriptor::new(PixelFormat::R32Uint));
        both[2] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGB10A82PXR10));
        let r = compile_with(&three, "exf_fetch_three", &p, &fetch_inputs(&both, &p));
        refused(r, FormatCause::ExtendedRangeRead, &format!("{stem}: three"));
    }
    assert!(checked > 0, "no committed profile");
    let io = engine_fixture("stage_io");
    let stem = "moltenvk-m3";
    let dev = device(stem);
    let mut d = RenderPipelineDescriptor::new(StageSource::Function(library_function(
        &io,
        "stage_io_vertex_position",
    )));
    d.fragment = Some(StageSource::Function(library_function(
        &blend,
        "exf_fetch_blend",
    )));
    for (i, c) in fetched_colors(PixelFormat::RGB10A82PXR10)
        .into_iter()
        .enumerate()
    {
        d.color_attachments[i] = c;
    }
    d.depth_format = Some(PixelFormat::Depth32FloatStencil8);
    d.stencil_format = Some(PixelFormat::Depth32FloatStencil8);
    match dev.compile_render_pipeline(&d, &Budget::standard()) {
        Err(Error::Unsupported(u)) => {
            let loop_ = Capability::Feature(VkFeature::AttachmentFeedbackLoopLayout);
            assert_eq!(u.needs, Needs::AnyOf(vec![vec![loop_]]), "{stem}: {u:?}");
        }
        other => panic!("{stem}: the guest's pipeline: {:?}", other.map(|_| ())),
    }
}

/// On a profile without `AttachmentFeedbackLoopLayout` (`moltenvk-m3`), an `RGB10A8_2P_XR10`
/// alpha-plane framebuffer fetch (`exf_fetch_blend`) still refuses without input attachments, but
/// succeeds when `LoweringInputs::input_attachments` includes both color 0 and its second plane
/// (below `IN_PLACE_COLORS`): the fragment declares two `SubpassData` images (color 0 and its
/// alpha plane at slot 3), pushes no `FetchedPlane`, and validates under `spirv-val`.
#[test]
fn a_fetched_two_plane_attachment_reads_its_alpha_plane_through_input_attachments() {
    use crate::pipeline::sym::PushField;
    let blend = engine_fixture("exf_fetch_blend");
    let stem = "moltenvk-m3";
    let p = profile(stem).expect("profile");
    assert!(!(p.fields().enabled.features).contains(&VkFeature::AttachmentFeedbackLoopLayout));
    // [RGB10A8_2P_XR10, RGBA16Float, R32Float] -> alpha plane sits at Vulkan attachment 3 < 8.
    let attachments = vec![
        Some(ColorAttachmentDescriptor::new(PixelFormat::RGB10A82PXR10)),
        Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA16Float)),
        Some(ColorAttachmentDescriptor::new(PixelFormat::R32Float)),
    ];
    let mut inputs = fetch_inputs(&attachments, &p);
    inputs.input_attachments =
        crate::pipeline::color_writes::input_attachments(&attachments, false, &p);
    crate::pipeline::color_writes::add_plane_inputs(&mut inputs, 8);
    assert!(
        inputs.input_attachments.contains_key(&0) && inputs.input_attachments.contains_key(&3),
        "{stem}: expected input attachments 0 and 3, got {:?}",
        inputs.input_attachments
    );
    let needs_loop = |input: &LoweringInputs| {
        let got = compile_with(&blend, "exf_fetch_blend", &p, input);
        assert!(
            matches!(&got, Err(Error::Unsupported(u)) if u.feature == Feature::FramebufferFetch
                && u.needs == Needs::AnyOf(vec![vec![Capability::Feature(VkFeature::AttachmentFeedbackLoopLayout)]])),
            "{stem}: incomplete inputs: {:?}",
            got.map(|_| ())
        );
    };
    for missing in [0, 3] {
        let mut partial = inputs.clone();
        partial.input_attachments.remove(&missing);
        needs_loop(&partial);
    }
    let mut tile = inputs.clone();
    tile.tile_image_attachments = true;
    needs_loop(&tile);
    for slot in [0, 3] {
        let mut integer = inputs.clone();
        integer
            .input_attachments
            .insert(slot, crate::pipeline::sym::SampledType::Uint);
        needs_loop(&integer);
    }
    // A device that takes three input attachments has none for the alpha plane at 3.
    let mut past = fetch_inputs(&attachments, &p);
    past.input_attachments =
        crate::pipeline::color_writes::input_attachments(&attachments, false, &p);
    crate::pipeline::color_writes::add_plane_inputs(&mut past, 3);
    assert!(!past.input_attachments.contains_key(&0));
    assert!(!past.input_attachments.contains_key(&3));
    needs_loop(&past);
    let a = compile_with(&blend, "exf_fetch_blend", &p, &inputs)
        .unwrap_or_else(|e| panic!("{stem}: {e}"));
    assert_eq!(a.interface.in_place_colors, [0u32], "{stem}");
    assert!(
        a.precision.contains(&PrecisionNote::ExtendedRangeFetch),
        "{stem}: missing ExtendedRangeFetch note"
    );
    let fields: Vec<PushField> = (a.interface.push.fields.iter()).map(|f| f.field).collect();
    assert!(
        !fields
            .iter()
            .any(|f| matches!(f, PushField::FetchedPlane { .. })),
        "{stem}: own-inputs two-plane fetch should not push FetchedPlane: {fields:?}"
    );
    let (_, words) = link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: {e}"));
    assert_eq!(
        subpass_images(&words),
        1,
        "{stem}: shared SubpassData float image type"
    );
    let has_input = |slot| {
        a.interface
            .descriptors
            .iter()
            .any(|d| d.slot.kind == crate::pipeline::sym::ResourceKind::InputAttachment(slot))
    };
    assert!(
        has_input(0) && has_input(3),
        "{stem}: expected InputAttachment(0) and InputAttachment(3) in {:?}",
        a.interface.descriptors
    );
}

/// A read of an `RGB10A8_2P_XR10` color 0 whose function may use its alpha lane
/// (`exf_fetch_blend`'s `float4`, read whole into its blend) builds on every committed profile
/// with the attachment feedback loop: the function pushes the attachment's set-2 element
/// (`PushField::FetchedPlane`) beside its colour plane's (`PushField::FetchedColor`), reads its
/// alpha there, and records `PrecisionNote::ExtendedRangeFetch`. The guest's whole pipeline of it
/// links on `lavapipe`.
#[test]
fn a_fetched_two_plane_attachment_reads_its_alpha_plane() {
    use crate::pipeline::sym::PushField;
    let blend = engine_fixture("exf_fetch_blend");
    let pf = PixelFormat::RGB10A82PXR10;
    let mut checked = 0;
    for (stem, p) in committed_profiles().expect("profiles") {
        let looped =
            (p.fields().enabled.features).contains(&VkFeature::AttachmentFeedbackLoopLayout);
        if !looped {
            continue;
        }
        let colors = fetched_colors(pf);
        let a = compile_with(&blend, "exf_fetch_blend", &p, &fetch_inputs(&colors, &p))
            .unwrap_or_else(|e| panic!("{stem}: {e}"));
        let fields: Vec<PushField> = (a.interface.push.fields.iter()).map(|f| f.field).collect();
        assert!(
            fields.contains(&PushField::FetchedPlane { color: 0 }),
            "{stem}: {fields:?}"
        );
        assert!(
            (fields.iter()).any(|f| matches!(f, PushField::FetchedColor { color: 0, .. })),
            "{stem}: {fields:?}"
        );
        assert!(
            a.precision.contains(&PrecisionNote::ExtendedRangeFetch),
            "{stem}: {:?}",
            a.precision
        );
        checked += 1;
    }
    assert!(checked > 0, "no committed profile with the feedback loop");
    let io = engine_fixture("stage_io");
    let dev = device("lavapipe");
    let mut d = RenderPipelineDescriptor::new(StageSource::Function(library_function(
        &io,
        "stage_io_vertex_position",
    )));
    d.fragment = Some(StageSource::Function(library_function(
        &blend,
        "exf_fetch_blend",
    )));
    for (i, c) in fetched_colors(pf).into_iter().enumerate() {
        d.color_attachments[i] = c;
    }
    d.depth_format = Some(PixelFormat::Depth32FloatStencil8);
    d.stencil_format = Some(PixelFormat::Depth32FloatStencil8);
    let made = dev.compile_render_pipeline(&d, &Budget::standard());
    assert!(made.is_ok(), "lavapipe: {:?}", made.map(|_| ()));
}

/// `moltenvk-m3` with `features` removed from its description.
pub(super) fn moltenvk_without(features: &[VkFeature]) -> DeviceProfile {
    let mut desc = description("moltenvk-m3").expect("description");
    for f in features {
        assert!(desc.features.remove(f), "moltenvk-m3 has {f:?}");
    }
    Device::from_queries(desc)
        .expect("device")
        .profile()
        .clone()
}

/// The refusal of a raster order group on a device without pixel interlock.
fn pixel_interlock() -> Needs {
    Needs::AnyOf(vec![vec![Capability::Feature(
        VkFeature::FragmentShaderPixelInterlock,
    )]])
}

/// After a site with demote semantics (MSL ≥ 2.3), a simdgroup reduction predicates the site with a
/// whole-quad exit before the reduction where the profile has fragment quad operations (a discarded
/// thread stays a lane while its quad keeps a live thread, and a wholly discarded quad leaves, as
/// in Metal), else keeps the demoted site, else refuses as the device gap needing demote.
#[test]
fn a_later_simdgroup_operation_predicates_with_a_whole_quad_exit() {
    let bc = engine_fixture("fragment_rog");
    let mut quads = 0;
    for (stem, p) in committed_profiles().expect("profiles") {
        quads += usize::from(fragment_quads(&p));
        simd_after_discard(&bc, "discard_then_simd", &stem, &p);
    }
    assert!(
        quads > 0,
        "no committed profile has fragment quad operations"
    );
    // Without demote, the whole-quad exit is the form that compiles (moltenvk has fragment
    // quad operations).
    let p = moltenvk_without(&[VkFeature::ShaderDemoteToHelperInvocation]);
    assert!(fragment_quads(&p));
    simd_after_discard(&bc, "discard_then_simd", "moltenvk-m3 without demote", &p);
}

/// A site a store follows (`hoisted_written_read`) demotes, and where the profile has fragment quad
/// operations a quad whose four invocations are helpers exits before the simdgroup operations after
/// it (one `OpIsHelperInvocationEXT` and a kill per exit), as Metal drops a quad whose every thread
/// is discarded: Vulkan leaves such a quad to the implementation, and lavapipe under
/// `RequireFullQuadsKHR` kept it a lane of a later `simd_sum` (master's gate at 5991e117).
#[test]
fn a_demoting_site_exits_a_quad_of_helpers_before_a_later_simdgroup_operation() {
    let bc = engine_fixture("fragment_discard_hoist");
    let mut exited = 0;
    for (stem, p) in committed_profiles().expect("profiles") {
        let f = p.fields();
        if !f.leaf.fragment_stores_and_atomics
            || !f.fragment.demote_to_helper
            || !f.subgroup.quad_control
        {
            continue;
        }
        let entry = "hoisted_written_read";
        check_form(&bc, entry, &stem, &p, DiscardForm::Demote);
        let (plan, module) =
            typed_module(&bc, entry, &p).unwrap_or_else(|e| panic!("{entry} on {stem}: {e}"));
        let exits = plan.families.fragment.quad_exits.len();
        let helpers = module
            .blocks()
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|n| matches!(n.inst, Inst::IsHelperInvocation))
            .count();
        assert_eq!(helpers, exits, "{entry} on {stem}: a helper test per exit");
        assert_eq!(exits > 0, fragment_quads(&p), "{entry} on {stem}");
        exited += usize::from(exits > 0);
    }
    assert!(exited > 0, "no committed profile placed the exits");
}

/// Where Metal places the sum ahead of each discard of the owned fixture `fragment_discard_hoist`,
/// as Apple M4 and M3 Max draw it, and what canonicalization makes of
/// it: `Moved` where Metal counts only the lanes that survive the discard, `Counted` where it
/// counts the dropped quads too for a measured reason, `Unknown` where no rule covers the shape (a
/// use between, a nested discard, which Metal was measured placing both ways), which alone records
/// `QuadsCountedBeforeDiscard`.
const HOIST_SHAPES: [(&str, Placement); 13] = [
    ("hoisted_known", Placement::Moved),
    ("counted_dependent", Placement::Counted),
    ("hoisted_const", Placement::Moved),
    ("hoisted_device_read", Placement::Moved),
    ("hoisted_written_read", Placement::Moved),
    ("hoisted_sample", Placement::Moved),
    ("hoisted_texture_read", Placement::Moved),
    ("hoisted_loop", Placement::Moved),
    ("hoisted_call", Placement::Moved),
    ("counted_call_use", Placement::Unknown),
    ("hoisted_nested", Placement::Unknown),
    ("counted_store", Placement::Counted),
    ("counted_atomic", Placement::Counted),
];

/// What canonicalization makes of a fixture's sum ahead of a discard.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Placement {
    /// Moved past the discard: no discard follows it in the canonical body.
    Moved,
    /// Left ahead of it, as Metal does.
    Counted,
    /// Left ahead of it, Metal's placement unknown.
    Unknown,
}

/// Where the canonical body of `entry` places each of its simdgroup sums of a constant (the
/// count each shape takes ahead of its discard; the later counts of `fragment_discard_hoist` read
/// a buffer value), in layout order.
fn sum_placements(bc: &[u8], entry: &str) -> Vec<Placement> {
    use crate::air::canon::discard_sink::{self, Facts};
    use crate::air::intrinsics::{AirIntrinsic, GroupOp};
    use crate::air::ir::{Callee, InstKind, Value};
    let mut m = crate::budget::Meter::new(&Budget::default());
    let decoded = crate::air::decode(bc, &mut m).unwrap_or_else(|e| panic!("{entry}: {e}"));
    let request = crate::air::SpecRequest {
        call_stack_depth: 1,
        entry: entry.into(),
        ..crate::air::SpecRequest::default()
    };
    let e = crate::air::specialize(decoded, &request, &mut m)
        .unwrap_or_else(|err| panic!("{entry}: {err}"));
    let body = e
        .module
        .func(e.func)
        .and_then(|f| f.body.as_ref())
        .expect("the entry's body");
    let counts: Vec<_> = body
        .blocks
        .iter()
        .flat_map(|(b, _)| {
            body.block_insts(b)
                .filter_map(move |(id, i)| match &i.kind {
                    InstKind::Call(c)
                        if matches!(
                            c.callee,
                            Callee::Air { op: AirIntrinsic::Group(g), .. } if g.op == GroupOp::Sum
                        ) && matches!(c.args.first(), Some(Value::Const(_))) =>
                    {
                        Some((b, id))
                    }
                    _ => None,
                })
        })
        .collect();
    let Some(facts) = Facts::of(body, &mut m).expect("facts") else {
        // No block of the body discards, so every sum in it is placed as Metal places it.
        return counts.into_iter().map(|_| Placement::Moved).collect();
    };
    let placed = counts
        .into_iter()
        .map(
            |(home, op)| match discard_sink::placement(&facts, body, op, home) {
                discard_sink::Placement::NoDiscard => Placement::Moved,
                discard_sink::Placement::Counted => Placement::Counted,
                discard_sink::Placement::Unknown => Placement::Unknown,
                moved @ discard_sink::Placement::Moved(_) => {
                    panic!("{entry}: canonicalization left a movable sum ({moved:?})")
                }
            },
        )
        .collect();
    facts.release(&mut m);
    placed
}

/// Each measured shape of `fragment_discard_hoist` takes Metal's placement, and only a sum whose
/// placement is unknown records `PrecisionNote::QuadsCountedBeforeDiscard` (its lanes may include
/// the quads the discard drops, which Metal's may leave out). The sum ahead of
/// `fragment_discard_counts`' discard moves past it; an operation only after a discard records
/// nothing.
#[test]
fn a_sum_before_a_discard_takes_metals_placement() {
    let (hoist, counts, old) = (
        engine_fixture("fragment_discard_hoist"),
        engine_fixture("fragment_discard_counts"),
        engine_fixture("fragment_discard_msl22"),
    );
    let p = profile("amd-780m-radv").expect("profile");
    let noted = |bc: &[u8], entry: &str| {
        compile(bc, entry, &p)
            .unwrap_or_else(|e| panic!("{entry}: {e}"))
            .precision
            .contains(&PrecisionNote::QuadsCountedBeforeDiscard)
    };
    for (entry, expected) in HOIST_SHAPES {
        assert_eq!(sum_placements(&hoist, entry), [expected], "{entry}");
        assert_eq!(
            noted(&hoist, entry),
            expected == Placement::Unknown,
            "{entry}: the note"
        );
    }
    // Its count ahead of the discard and the one after it.
    assert_eq!(
        sum_placements(&counts, "discard_counts"),
        [Placement::Moved, Placement::Moved]
    );
    assert!(!noted(&counts, "discard_counts"));
    assert!(!noted(&old, "discard_simd"));
    assert!(!noted(&old, "discard_loop"));
}

/// On every committed profile `Device::from_queries` derives, a fragment function that runs a
/// quad or simdgroup operation (`fragment_discard_msl22`'s `discard_simd`, a `simd_sum`) records
/// `PrecisionNote::QuadsSplitByClipping`, and one that runs none (its `discard_terminate`) does
/// not: no Vulkan query tells a device that shades a clipped triangle as several apart.
#[test]
fn a_fragment_group_operation_records_the_clipping_split_on_every_device() {
    let bc = engine_fixture("fragment_discard_msl22");
    let note = PrecisionNote::QuadsSplitByClipping;
    let mut noted = 0;
    for (stem, p) in crate::spirv::testing::committed_profiles().expect("committed profiles") {
        let plain = compile(&bc, "discard_terminate", &p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        assert!(
            !plain.precision.contains(&note),
            "{stem}: discard_terminate"
        );
        // A device without the subgroup operations refuses the sum.
        let Ok(a) = compile(&bc, "discard_simd", &p) else {
            continue;
        };
        assert!(a.precision.contains(&note), "{stem}: discard_simd");
        noted += 1;
    }
    assert!(noted >= 7, "{noted} profiles noted the split");
}

/// The kills (`OpKill` and `OpTerminateInvocation`) and returns of function `f`.
fn exits(m: &TypedModule, f: FuncId) -> (usize, usize) {
    let (mut kills, mut returns) = (0, 0);
    for &b in &m.functions()[f.index()].blocks {
        match m.blocks()[b.index()].term {
            Terminator::Kill | Terminator::TerminateInvocation => kills += 1,
            Terminator::Return => returns += 1,
            _ => {}
        }
    }
    (kills, returns)
}

/// The functions `f` calls, in call order.
fn callees(m: &TypedModule, f: FuncId) -> Vec<FuncId> {
    let mut out = Vec::new();
    for &b in &m.functions()[f.index()].blocks {
        for n in &m.blocks()[b.index()].insts {
            if let Inst::Call { func, .. } = &n.inst {
                out.push(*func);
            }
        }
    }
    out
}

/// Check the shape of an interlocked module: the entry is `Begin; call body; End; [if discarded {
/// kill }]; return` under `mode`, and the body holds no interlock instruction and never kills.
/// Every other function is a routine the body reaches: only the body or another routine calls
/// it, and it neither interlocks nor
/// kills. Returns the body.
fn check_interlocked(m: &TypedModule, mode: ExecMode, what: &str) -> FuncId {
    let entry = m.entry();
    assert!(entry.modes.contains(&mode), "{what}: {:?}", entry.modes);
    let mut order = Vec::new();
    let mut body = None;
    for &b in &m.functions()[entry.func.index()].blocks {
        for n in &m.blocks()[b.index()].insts {
            match &n.inst {
                Inst::BeginInterlock => order.push("begin"),
                Inst::EndInterlock => order.push("end"),
                Inst::Call { func, .. } => {
                    body = Some(*func);
                    order.push("call");
                }
                _ => {}
            }
        }
    }
    assert_eq!(order, ["begin", "call", "end"], "{what}");
    let body = body.expect("the entry calls the body");
    assert_ne!(body, entry.func, "{what}: the body is outlined");
    // Everything the body reaches, and nothing else, besides the entry.
    let mut reached = vec![body];
    let mut i = 0;
    while let Some(&f) = reached.get(i) {
        for c in callees(m, f) {
            assert!(c != entry.func && c != body, "{what}: {f:?} calls {c:?}");
            if !reached.contains(&c) {
                reached.push(c);
            }
        }
        i += 1;
    }
    assert_eq!(
        reached.len() + 1,
        m.functions().len(),
        "{what}: the entry, the body, and the routines the body reaches"
    );
    for &f in &reached {
        for &b in &m.functions()[f.index()].blocks {
            for n in &m.blocks()[b.index()].insts {
                assert!(
                    !matches!(n.inst, Inst::BeginInterlock | Inst::EndInterlock),
                    "{what}: the critical section is the entry's"
                );
            }
        }
        assert_eq!(exits(m, f).0, 0, "{what}: {f:?} under the body never kills");
    }
    body
}

/// A function that names a raster order group on a buffer or a texture it uses runs its body inside
/// `PixelInterlockOrderedEXT` where the device has pixel interlock, and passes L3 there; elsewhere
/// it is refused. (A group on a parameter the body never uses interlocks nothing:
/// `tests::engine_dead_reads`.)
#[test]
fn raster_order_groups_run_the_body_inside_the_interlock() {
    let bc = engine_fixture("fragment_rog");
    let entries = [
        "rog_buffer",
        "rog_texture",
        "rog_discard",
        "rog_loop",
        "rog_sample",
    ];
    let mut compiled = 0;
    for (stem, p) in committed_profiles().expect("profiles") {
        let f = p.fields();
        for entry in entries {
            if !f.fragment.pixel_interlock {
                match compile(&bc, entry, &p) {
                    Err(Error::Unsupported(_)) => {}
                    other => panic!("{entry} on {stem}: {:?}", other.map(|_| ())),
                }
                continue;
            }
            let what = format!("{entry} on {stem}");
            let m = match typed_module(&bc, entry, &p) {
                Ok((_, m)) => m,
                // A read_write texture without format-less storage reads needs its format, which
                // this test does not supply.
                Err(Error::NeedsInput(_)) if entry == "rog_texture" => continue,
                Err(e) => panic!("{what}: {e}"),
            };
            check_interlocked(&m, ExecMode::PixelInterlockOrdered, &what);
            let a = compile(&bc, entry, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
            compiled += 1;
        }
    }
    assert!(compiled > 0, "no committed profile has pixel interlock");
}

/// A raster order group that holds only a color output the function does not read (`rog_output`)
/// needs no interlock: Vulkan already orders a fragment's color writes and blending per sample in
/// rasterization order, as Metal does. It compiles without an interlock mode or instruction on
/// every committed profile, and on a device without the interlock, and passes L3. (A group on a
/// color input orders only the input attachment's read, between draws:
/// `framebuffer_fetch_reads_an_input_attachment_ordered_between_draws`.)
#[test]
fn a_group_of_color_outputs_alone_needs_no_interlock() {
    let bc = engine_fixture("fragment_rog");
    let below = moltenvk_without(&[VkFeature::FragmentShaderPixelInterlock]);
    let profiles = committed_profiles()
        .expect("profiles")
        .into_iter()
        .chain([("moltenvk-m3 without interlock".to_string(), below)]);
    let mut without = 0;
    for (stem, p) in profiles {
        let what = format!("rog_output on {stem}");
        let (_, m) = typed_module(&bc, "rog_output", &p).unwrap_or_else(|e| panic!("{what}: {e}"));
        let entry = m.entry();
        assert!(
            !entry.modes.iter().any(|mode| mode.is_interlock()),
            "{what}: {:?}",
            entry.modes
        );
        for f in m.functions() {
            for &b in &f.blocks {
                for n in &m.blocks()[b.index()].insts {
                    assert!(
                        !matches!(n.inst, Inst::BeginInterlock | Inst::EndInterlock),
                        "{what}: an interlock instruction"
                    );
                }
            }
        }
        let a = compile(&bc, "rog_output", &p).unwrap_or_else(|e| panic!("{what}: {e}"));
        link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
        if !p.fields().fragment.pixel_interlock {
            without += 1;
        }
    }
    assert!(without > 0, "no profile without pixel interlock");
}

/// A device with the sample interlock and not the pixel interlock refuses a raster order group,
/// one of a function that runs at sample rate included: the translator takes the pixel interlock
/// alone.
#[test]
fn without_the_pixel_interlock_a_sample_rate_group_is_refused() {
    let bc = engine_fixture("fragment_rog");
    let p = moltenvk_without(&[VkFeature::FragmentShaderPixelInterlock]);
    for entry in ["rog_sample", "rog_buffer"] {
        assert_eq!(
            refusal(&bc, entry, &p),
            (Feature::RasterOrderGroups, pixel_interlock()),
            "{entry}"
        );
    }
}

/// A loop in a raster order group runs inside the interlocked body, which the entry calls once
/// between `Begin` and `End`.
#[test]
fn a_loop_in_a_raster_order_group_stays_in_the_interlocked_body() {
    let bc = engine_fixture("fragment_rog");
    let mut interlocked = 0;
    for (stem, p) in committed_profiles().expect("profiles") {
        if !p.fields().fragment.pixel_interlock {
            continue;
        }
        let (_, m) = typed_module(&bc, "rog_loop", &p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        let body = check_interlocked(&m, ExecMode::PixelInterlockOrdered, &stem);
        assert!(!m.loops().is_empty(), "{stem}: the loop");
        for l in m.loops() {
            let header = &m.blocks()[l.header.index()];
            assert_eq!(header.func, body, "{stem}: the loop is the body's");
        }
        interlocked += 1;
    }
    assert!(interlocked > 0, "no committed profile has pixel interlock");
}

/// Inside the interlocked body a discard never kills. A terminate-semantics site records the
/// discard and returns, a predicated one records it; the entry kills once, after `End`. Demote
/// stays a demote.
#[test]
fn an_interlocked_discard_kills_only_in_the_entry() {
    let (new, old) = (
        engine_fixture("fragment_rog"),
        engine_fixture("fragment_rog_msl22"),
    );
    let mut cases: Vec<(String, DeviceProfile)> = committed_profiles()
        .expect("profiles")
        .into_iter()
        .filter(|(_, p)| p.fields().fragment.pixel_interlock)
        .collect();
    cases.push((
        "moltenvk-m3 without demote".to_owned(),
        moltenvk_without(&[VkFeature::ShaderDemoteToHelperInvocation]),
    ));
    for (stem, p) in &cases {
        let helper = if p.fields().fragment.demote_to_helper {
            DiscardForm::Demote
        } else {
            DiscardForm::Predicate
        };
        let checks: [(&[u8], &str, DiscardForm); 2] = [
            (&old, "rog_terminate", DiscardForm::Terminate),
            (&new, "rog_discard", helper),
        ];
        for (bc, entry, form) in checks {
            let what = format!("{entry} on {stem}");
            let (plan, m) = typed_module(bc, entry, p).unwrap_or_else(|e| panic!("{what}: {e}"));
            let fp = &plan.families.fragment;
            assert!(!fp.discards.is_empty(), "{what}");
            assert!(fp.discards.values().all(|f| *f == form), "{what}: {fp:?}");
            let body = check_interlocked(&m, ExecMode::PixelInterlockOrdered, &what);
            let (kills, _) = exits(&m, m.entry().func);
            let (_, returns) = exits(&m, body);
            match form {
                DiscardForm::Demote => assert_eq!(kills, 0, "{what}"),
                DiscardForm::Predicate => assert_eq!((kills, returns), (1, 1), "{what}"),
                // The discard's own return and the body's.
                DiscardForm::Terminate => assert_eq!((kills, returns), (1, 2), "{what}"),
            }
            let a = compile(bc, entry, p).unwrap_or_else(|e| panic!("{what}: {e}"));
            link_and_validate(&a, p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
        }
    }
}

/// One function the interlock coherence test compiles: its fixture, its entry, and whether it
/// needs the Vulkan memory model.
struct Interlocked<'a> {
    bc: &'a [u8],
    entry: &'static str,
    vulkan: bool,
}

/// Every access of memory another invocation may write inside the interlock is coherent at device
/// scope, on both kinds of that memory a render stage reaches: device addresses (its buffers'
/// form) and a texture's storage images. Under `GLSL450` the storage images are `Coherent`
/// (`rog_texture`); a coherent access (`rog_texture_coherent`) or a device address, which no
/// decoration covers (`rog_buffer`, `a3_rog_argument_buffer`, `rog_texture_pointer`), selects the
/// Vulkan model, whose accesses carry `MakePointer*`/`MakeTexel*` at `Device` scope, and a
/// volatile texture's `VolatileTexel`. A device without that model refuses what needs it, naming
/// the feature. Every module passes L3, and on `moltenvk-m3` compiles through SPIRV-Cross to Metal.
#[test]
fn every_access_inside_the_interlock_is_coherent() {
    let (rog, dvp, arg) = (
        engine_fixture("fragment_rog"),
        engine_fixture("dvp_rog_coherence"),
        engine_fixture("a3_rog_argument_buffer"),
    );
    let cases = [
        Interlocked {
            bc: &rog,
            entry: "rog_buffer",
            vulkan: true,
        },
        Interlocked {
            bc: &rog,
            entry: "rog_texture",
            vulkan: false,
        },
        Interlocked {
            bc: &arg,
            entry: "a3_rog_argument_buffer",
            vulkan: true,
        },
        Interlocked {
            bc: &dvp,
            entry: "rog_texture_coherent",
            vulkan: true,
        },
        Interlocked {
            bc: &dvp,
            entry: "rog_texture_pointer",
            vulkan: true,
        },
    ];
    // Accesses checked under each model: [GLSL450, Vulkan] x [buffer, device address, image],
    // and the volatile image accesses under the Vulkan model.
    let mut seen = [[0usize; 3]; 2];
    let mut volatile = 0;
    for (stem, p) in committed_profiles().expect("profiles") {
        if !p.fields().fragment.pixel_interlock {
            continue;
        }
        for c in &cases {
            let what = format!("{} on {stem}", c.entry);
            let texture = c.entry.starts_with("rog_texture");
            let a = match compile(c.bc, c.entry, &p) {
                Ok(a) => a,
                // A read_write texture without format-less storage reads needs its format.
                Err(Error::NeedsInput(_)) if texture => continue,
                Err(e) => panic!("{what}: {e}"),
            };
            let (_, words) = link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            let n = interlocked_coherence(&words).unwrap_or_else(|e| panic!("{what}: {e}"));
            assert_eq!(n.vulkan, c.vulkan, "{what}: the memory model");
            // MoltenVK's path (SPIRV-Cross, then Metal) takes the per-access operands.
            if is_moltenvk_capture(&stem) {
                match moltenvk_msl_compile(&words) {
                    Ok(()) => {}
                    Err(AssembleError::Missing(why)) => eprintln!("SKIPPED MSL: {why}"),
                    Err(AssembleError::Rejected(why)) => panic!("{what}: MSL: {why}"),
                }
            }
            let row = &mut seen[usize::from(n.vulkan)];
            row[0] += n.buffer;
            row[1] += n.device_address;
            row[2] += n.storage_image;
            volatile += n.volatile_texel;
        }
    }
    // Every kind is checked under each model that can hold it (`GLSL450` has no coherent device
    // address, and a render stage no bound buffer).
    assert!(
        seen[0][0] == 0 && seen[0][1] == 0 && seen[0][2] > 0,
        "{seen:?}"
    );
    assert!(seen[1][1] > 0 && seen[1][2] > 0, "{seen:?}");
    // A texture the device may read back a dropped write from is volatile: under the Vulkan model,
    // which bans the decoration, its accesses carry `VolatileTexel`.
    assert!(volatile > 0, "no volatile texture under the Vulkan model");
    // Without the Vulkan model, a device address inside the interlock is refused; a storage image
    // alone stays `Coherent` under `GLSL450`.
    let p = moltenvk_without(&[VkFeature::VulkanMemoryModel]);
    for (bc, entry) in [(&arg, "a3_rog_argument_buffer"), (&rog, "rog_buffer")] {
        assert_eq!(
            refusal(bc, entry, &p),
            (
                Feature::CoherentMemory,
                Needs::AnyOf(vec![vec![Capability::Feature(
                    VkFeature::VulkanMemoryModel
                )]])
            ),
            "{entry}"
        );
    }
    let a = compile(&rog, "rog_texture", &p).expect("rog_texture");
    let (_, words) = link_and_validate(&a, &p).expect("rog_texture: L3");
    assert!(!interlocked_coherence(&words).expect("rog_texture").vulkan);
}

/// A fragment function `f` of a synthetic module: it reads the varying `v` (`float4`, qualified
/// `interp`, AIR's `!"air.center", !"air.perspective"` form) and the `i32` the `body` lines leave
/// in `%r` from `%x`, the varying's first lane's bits, and writes them to color 0.
fn varying_fragment(name: &str, interp: &str, body: &str, decls: &str) -> Vec<u8> {
    let text = format!(
        r#"target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"

define <{{ <4 x float> }}> @f(<4 x float> noundef %pos, <4 x float> noundef %v) local_unnamed_addr #0 {{
  %lane = extractelement <4 x float> %v, i64 0
  %x = bitcast float %lane to i32
{body}
  %rf = bitcast i32 %r to float
  %out = insertelement <4 x float> %v, float %rf, i64 1
  %ret = insertvalue <{{ <4 x float> }}> undef, <4 x float> %out, 0
  ret <{{ <4 x float> }}> %ret
}}

{decls}

attributes #0 = {{ convergent mustprogress nounwind willreturn }}
attributes #1 = {{ convergent nounwind willreturn }}

!air.fragment = !{{!0}}
!air.compile_options = !{{!6, !7, !8}}
!air.version = !{{!9}}
!air.language_version = !{{!10}}

!0 = !{{ptr @f, !1, !3}}
!1 = !{{!2}}
!2 = !{{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4", !"air.arg_name", !"color"}}
!3 = !{{!4, !5}}
!4 = !{{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"pos"}}
!5 = !{{i32 1, !"air.fragment_input", !"generated(1vDv4_f)", {interp}, !"air.arg_type_name", !"float4", !"air.arg_name", !"v"}}
!6 = !{{!"air.compile.denorms_disable"}}
!7 = !{{!"air.compile.fast_math_enable"}}
!8 = !{{!"air.compile.framebuffer_fetch_disable"}}
!9 = !{{i32 2, i32 8, i32 0}}
!10 = !{{!"Metal", i32 4, i32 0, i32 0}}
"#
    );
    let scratch = Scratch::new(&format!("m2v-unm-varying-{}", name.replace(' ', "-")));
    let dir = scratch.path();
    let path = dir.join("f.ll");
    std::fs::write(&path, text).expect("write");
    llvm_assemble(&path)
}

/// The answer of `f` in the module `bc` on each committed profile, as whether it records `note`:
/// every profile in `noted` compiles it and records the note, and every other profile that
/// compiles it (one may refuse an operation it lacks) does not.
fn notes_on(bc: &[u8], what: &str, note: PrecisionNote, noted: &[&str]) {
    for (stem, p) in committed_profiles().expect("profiles") {
        let want = noted.contains(&stem.as_str());
        match compile(bc, "f", &p) {
            Ok(a) => assert_eq!(a.precision.contains(&note), want, "{what} on {stem}"),
            Err(e) => assert!(!want, "{what} on {stem}: {e}"),
        }
    }
}

/// A fragment function that reads a varying the device interpolates records
/// `PrecisionNote::DeviceInterpolation`, whatever its sampling and perspective, on every committed
/// profile. One whose varying is flat, which no interpolation touches, records none anywhere.
#[test]
fn a_varying_the_device_interpolates_records_the_device_interpolation_note() {
    let note = PrecisionNote::DeviceInterpolation;
    let profiles = committed_profiles().expect("profiles");
    let devices: Vec<&str> = profiles.iter().map(|(stem, _)| stem.as_str()).collect();
    assert!(devices.len() > 10, "{devices:?}");
    let body = "  %r = add i32 %x, 1";
    let cases = [
        ("perspective", r#"!"air.center", !"air.perspective""#, true),
        ("linear", r#"!"air.center", !"air.no_perspective""#, true),
        ("centroid", r#"!"air.centroid", !"air.perspective""#, true),
        ("flat", r#"!"air.flat""#, false),
    ];
    for (what, interp, interpolated) in cases {
        let bc = varying_fragment(what, interp, body, "");
        let noted = if interpolated { &devices[..] } else { &[][..] };
        notes_on(&bc, what, note, noted);
    }
}

/// The opcodes of every instruction in `words`, and the capabilities it declares.
fn opcodes_and_capabilities(words: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let (mut ops, mut caps) = (Vec::new(), Vec::new());
    for inst in spirv_insts(words) {
        let op = inst[0] & 0xFFFF;
        ops.push(op);
        if op == 17 {
            caps.extend(inst.get(1).copied());
        }
    }
    (ops, caps)
}

/// A fragment function's `dfdx`, `dfdy` and `fwidth` are Metal's fine derivatives, each pixel's own
/// quad row's and column's differences (measured on an M3), so they are `OpDPdxFine`, `OpDPdyFine`
/// and `OpFwidthFine` under the `DerivativeControl` capability, never the unqualified `OpDPdx`,
/// `OpDPdy` and `OpFwidth` a driver may compute coarsely, on every committed profile;
/// `fragment_quad_derivatives` makes all three, of `float` and `half` vectors.
#[test]
fn a_fragment_functions_derivatives_are_fine() {
    const UNQUALIFIED: [u32; 3] = [207, 208, 209];
    const FINE: [u32; 3] = [210, 211, 212];
    const DERIVATIVE_CONTROL: u32 = 51;
    let path = metal2vulkan_devtools::fixtures_dir().join("fragment_quad_derivatives.ll");
    let bc = llvm_assemble(&path);
    let mut compiled = 0;
    for (stem, p) in committed_profiles().expect("committed profiles") {
        let a = match compile(&bc, "fragment_quad_derivatives", &p) {
            Ok(a) => a,
            Err(Error::Unsupported(_)) => continue,
            Err(e) => panic!("{stem}: {e}"),
        };
        let (ops, caps) = opcodes_and_capabilities(&a.module.words);
        for op in FINE {
            assert!(ops.contains(&op), "{stem}: no opcode {op}");
        }
        assert!(
            !ops.iter().any(|op| UNQUALIFIED.contains(op)),
            "{stem}: an unqualified derivative"
        );
        assert!(caps.contains(&DERIVATIVE_CONTROL), "{stem}: {caps:?}");
        link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: L3: {e}"));
        compiled += 1;
    }
    assert!(compiled >= 10, "{compiled} profiles compiled it");
}

/// A derivative of a `half` is a `half`, as Metal's library declares it: the `float` difference a
/// device computes, which need be no `half`, is read by nothing but its rounding, `fwidth`'s two
/// among them, on every committed profile. `fwidth`'s sum is the device's 16-bit one, whose
/// rounding NVIDIA's driver does not fold, where the device has it.
#[test]
fn a_derivative_of_a_half_is_rounded_to_half() {
    const DX_AND_DY: [u32; 2] = [210, 211]; // OpDPdxFine, OpDPdyFine
    const FWIDTH: u32 = 212; // OpFwidthFine
    const ROUNDINGS: [u32; 2] = [115, 116]; // OpFConvert, OpQuantizeToF16
    const FUNCTION: u32 = crate::spv::Op::Function as u32; // OpFunction
    const FLOAT_TYPE: u32 = 22; // OpTypeFloat
    const SUM: u32 = 129; // OpFAdd
    let bc = engine_fixture("fragment_half_derivatives");
    for (stem, p) in committed_profiles().expect("committed profiles") {
        let a = compile(&bc, "hd_differences", &p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        let words = &a.module.words;
        let mut code = Vec::new();
        for inst in spirv_insts(words) {
            code.push((inst[0] & 0xFFFF, &inst[1..]));
        }
        let half = (code.iter())
            .find(|(op, operands)| *op == FLOAT_TYPE && operands[1] == 16)
            .map(|(_, operands)| operands[0]);
        let code = code
            .into_iter()
            .skip_while(|(op, _)| *op != FUNCTION)
            .collect::<Vec<_>>();
        assert!(code.iter().all(|(op, _)| *op != FWIDTH), "{stem}");
        let sums = (code.iter().filter(|(op, _)| *op == SUM))
            .map(|(_, operands)| Some(operands[0]) == half)
            .collect::<Vec<bool>>();
        assert_eq!(sums, [p.fields().leaf.float16], "{stem}: a 16-bit sum");
        for derivative in DX_AND_DY {
            let made = (code.iter().filter(|(op, _)| *op == derivative))
                .map(|(_, operands)| operands[1])
                .collect::<Vec<u32>>();
            assert_eq!(made.len(), 2, "{stem}: opcode {derivative}");
            for id in made {
                let readers = (code.iter())
                    .filter(|(op, operands)| *op != derivative && operands.contains(&id))
                    .map(|(op, _)| *op)
                    .collect::<Vec<u32>>();
                assert!(
                    !readers.is_empty() && readers.iter().all(|op| ROUNDINGS.contains(op)),
                    "{stem}: opcode {derivative} is read by {readers:?}"
                );
            }
        }
        link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: L3: {e}"));
    }
}

/// The `SubpassData` images module `words` declares (`OpTypeImage` of that dimension).
fn subpass_images(words: &[u32]) -> usize {
    let (mut i, mut n) = (5, 0);
    while i < words.len() {
        let (len, opcode) = ((words[i] >> 16) as usize, words[i] & 0xFFFF);
        assert!(len > 0 && i + len <= words.len(), "malformed module");
        let dim = words.get(i + 3).copied();
        n += usize::from(opcode == crate::spv::Op::TypeImage as u32 && dim == Some(6));
        i += len;
    }
    n
}

/// A colour read through an arrayed element (`LoweringInputs::arrayed_fetches`) is at the layer
/// the fragment renders: the module declares one `Layer` input and the interface says so
/// (`StageIo::fetches_layer`), not that the function reads Metal's index
/// (`StageBuiltin::Layer`), which link would ask of the vertex function. A read through a 2D
/// element declares none, and nor does an arrayed one on a device whose fragment functions cannot,
/// which reads layer 0.
#[test]
fn an_arrayed_color_read_is_at_the_fragments_own_layer() {
    use crate::pipeline::stage_io::StageBuiltin;
    use crate::spv::{BuiltIn, Decoration, Op};
    let bc = engine_fixture("exf_fetch_count");
    let layers = |words: &[u32]| {
        let (mut i, mut n) = (5, 0);
        while i < words.len() {
            let (len, opcode) = ((words[i] >> 16) as usize, words[i] & 0xFFFF);
            assert!(len > 0 && i + len <= words.len(), "malformed module");
            n += usize::from(
                opcode == Op::Decorate as u32
                    && words[i + 2..i + len] == [Decoration::BuiltIn as u32, BuiltIn::Layer as u32],
            );
            i += len;
        }
        n
    };
    let mut without = description("lavapipe").expect("profile");
    without.features.remove(&VkFeature::ShaderOutputLayer);
    without.features.remove(&VkFeature::GeometryShader);
    without.features.remove(&VkFeature::MeshShader);
    let without = Device::from_queries(without).expect("device");
    let with = device("lavapipe");
    for (what, dev, arrayed, want) in [
        ("arrayed", &with, true, 1),
        ("2D", &with, false, 0),
        ("arrayed, no Layer input", &without, true, 0),
    ] {
        for multisampled in [false, true] {
            let mut inputs = LoweringInputs::new();
            inputs.multisampled = multisampled;
            if arrayed {
                inputs.arrayed_fetches.insert(0);
            }
            let p = dev.profile();
            let a = compile_with(&bc, "exf_fetch_count", p, &inputs)
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            let io = &a.interface.io;
            assert_eq!(io.fetches_layer, want == 1, "{what}");
            assert!(!io.builtins.contains(&StageBuiltin::Layer), "{what}");
            let (_, words) = link_and_validate(&a, p).unwrap_or_else(|e| panic!("{what}: {e}"));
            assert_eq!(layers(&words), want, "{what}");
        }
    }
}

/// A colour read through an element holding a 3D view (`LoweringInputs::volume_fetches`) fetches a
/// 3D image at the pass's first plane, which the pushed word holds above the element, and the layer
/// the fragment renders past it: the module declares one 3D sampled image and one `Layer` input,
/// links and validates. A multisampled pipeline, which renders no 3D texture, ignores it.
#[test]
fn a_color_read_of_a_depth_plane_is_of_a_volume_at_the_pushed_plane() {
    use crate::spv::Op;
    let bc = engine_fixture("exf_fetch_count");
    let volumes = |words: &[u32]| {
        let (mut i, mut n) = (5, 0);
        while i < words.len() {
            let (len, opcode) = ((words[i] >> 16) as usize, words[i] & 0xFFFF);
            assert!(len > 0 && i + len <= words.len(), "malformed module");
            // `OpTypeImage` result, sampled type, dimension: 2 is `3D`.
            n += usize::from(opcode == Op::TypeImage as u32 && words[i + 3] == 2);
            i += len;
        }
        n
    };
    let dev = device("lavapipe");
    let p = dev.profile();
    for (multisampled, want) in [(false, 1), (true, 0)] {
        let mut inputs = LoweringInputs::new();
        inputs.multisampled = multisampled;
        inputs.volume_fetches.insert(0);
        let a = compile_with(&bc, "exf_fetch_count", p, &inputs).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(a.interface.io.fetches_layer, want == 1);
        let (_, words) = link_and_validate(&a, p).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(volumes(&words), want, "multisampled {multisampled}");
    }
}

/// A fragment function's colour read (`exf_fetch_count`'s `[[color(0)]]` of an `RGBA32Uint`
/// attachment) and a texture slot it reads only at its own pixel (`tob_read`'s slot 0, beside a
/// `BGRA8Unorm` colour 0), lowered for a render pass object whose colours are their own input
/// attachments (`LoweringInputs::input_attachments`, which `VariantKey::input_attachments` asks):
/// each reads colour 0's input where its word says so, so the interface names it
/// (`StageInterface::in_place_colors`, `in_place_textures`), the module declares one `SubpassData`
/// image and links and validates under `spirv-val`. Lowered without the inputs, neither names it
/// and the module declares none.
#[test]
fn own_pixel_reads_take_their_colours_input_where_the_word_says_so() {
    let (fetch, tob) = (
        engine_fixture("exf_fetch_count"),
        engine_fixture("tob_renders"),
    );
    for stem in ["lavapipe", "runtime-floor", "intel-irisxe-anv"] {
        let p = profile(stem).expect("profile");
        for (bc, entry, pf, colors, slots) in [
            (
                &fetch,
                "exf_fetch_count",
                PixelFormat::RGBA32Uint,
                &[0u32][..],
                &[][..],
            ),
            (&tob, "tob_read", PixelFormat::BGRA8Unorm, &[], &[0]),
        ] {
            let what = format!("{stem}: {entry}");
            let attachments = vec![Some(ColorAttachmentDescriptor::new(pf))];
            let plain = fetch_inputs(&attachments, &p);
            let mut inputs = fetch_inputs(&attachments, &p);
            inputs.input_attachments =
                crate::pipeline::color_writes::input_attachments(&attachments, false, &p);
            assert_eq!(inputs.input_attachments.len(), 1, "{what}");
            let a = compile_with(bc, entry, &p, &inputs).unwrap_or_else(|e| panic!("{what}: {e}"));
            assert_eq!(a.interface.in_place_colors, colors, "{what}");
            assert_eq!(a.interface.in_place_textures, slots, "{what}");
            let (_, words) = link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            assert_eq!(subpass_images(&words), 1, "{what}: one input");
            let b = compile_with(bc, entry, &p, &plain).unwrap_or_else(|e| panic!("{what}: {e}"));
            assert!(b.interface.in_place_colors.is_empty(), "{what}: plain");
            assert!(b.interface.in_place_textures.is_empty(), "{what}: plain");
            let (_, words) = link_and_validate(&b, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            assert_eq!(subpass_images(&words), 0, "{what}: plain");
        }
    }
}

/// Lavapipe's committed profile with the attachment feedback loop and `VK_EXT_shader_tile_image`'s
/// colour read: a device the runtime lowers its render contents for under
/// `VariantKey::tile_image_attachments`.
fn tile_image_device() -> Device {
    use crate::device::VkExtension;
    let mut desc = description("lavapipe").expect("profile");
    desc.extensions.insert(VkExtension::ExtShaderTileImage);
    desc.features
        .insert(VkFeature::ShaderTileImageColorReadAccess);
    desc.extensions
        .insert(VkExtension::ExtAttachmentFeedbackLoopLayout);
    desc.features
        .insert(VkFeature::AttachmentFeedbackLoopLayout);
    Device::from_queries(desc).expect("device")
}

#[test]
fn tile_image_reads_emit_color_attachment_read_ext_and_validate() {
    use crate::device::{SpirvExtension, VkExtension};
    use crate::pipeline::sym::PushField;
    let (fetch, tob, blend) = (
        engine_fixture("exf_fetch_count"),
        engine_fixture("tob_renders"),
        engine_fixture("exf_fetch_blend"),
    );
    let dev = tile_image_device();
    let p = dev.profile();
    let count_tile_ops = |words: &[u32]| {
        let (mut i, mut tile_imgs, mut tile_reads) = (5, 0usize, 0usize);
        while i < words.len() {
            let (len, opcode) = ((words[i] >> 16) as usize, words[i] & 0xFFFF);
            assert!(len > 0 && i + len <= words.len(), "malformed module");
            if opcode == crate::spv::Op::TypeImage as u32
                && words.get(i + 3).copied() == Some(crate::spv::Dim::TileImageDataEXT as u32)
            {
                tile_imgs += 1;
            }
            if opcode == crate::spv::Op::ColorAttachmentReadEXT as u32 {
                tile_reads += 1;
            }
            i += len;
        }
        (tile_imgs, tile_reads)
    };

    // 1. Framebuffer fetch [[color(0)]] lowers to coherent OpColorAttachmentReadEXT.
    let attachments = vec![Some(ColorAttachmentDescriptor::new(
        PixelFormat::RGBA32Uint,
    ))];
    let mut inputs = fetch_inputs(&attachments, p);
    inputs.input_attachments =
        crate::pipeline::color_writes::input_attachments(&attachments, false, p);
    inputs.tile_image_attachments = true;
    let a = compile_with(&fetch, "exf_fetch_count", p, &inputs).expect("exf_fetch_count");
    assert_eq!(a.interface.in_place_colors, [0u32]);
    assert!(!a
        .precision
        .contains(&PrecisionNote::UnorderedFetchWithinDraw));
    assert!(a
        .requirements
        .features
        .contains(&VkFeature::ShaderTileImageColorReadAccess));
    assert!(a
        .requirements
        .extensions
        .contains(&VkExtension::ExtShaderTileImage));
    assert!(a
        .requirements
        .spirv_extensions
        .contains(&SpirvExtension::ExtShaderTileImage));
    let (_, words) = link_and_validate(&a, p).expect("exf_fetch_count spirv-val");
    assert_eq!(subpass_images(&words), 0);
    assert_eq!(count_tile_ops(&words), (1, 1));

    // 2. Ordinary own-pixel texture reads stay off the tile-image path (no forced raster-order).
    let attachments = vec![Some(ColorAttachmentDescriptor::new(
        PixelFormat::BGRA8Unorm,
    ))];
    let mut inputs = fetch_inputs(&attachments, p);
    inputs.input_attachments =
        crate::pipeline::color_writes::input_attachments(&attachments, false, p);
    inputs.tile_image_attachments = true;
    let t = compile_with(&tob, "tob_read", p, &inputs).expect("tob_read");
    assert!(t.interface.in_place_textures.is_empty());
    let (_, words) = link_and_validate(&t, p).expect("tob_read spirv-val");
    assert_eq!(count_tile_ops(&words), (0, 0));

    // 3. A two-plane RGB10A8_2P_XR10 fetch stays off the tile-image path: its alpha plane is read
    // through its second-plane element (`PushField::FetchedPlane`), which the consumer orders
    // between draws alone.
    let attachments = vec![
        Some(ColorAttachmentDescriptor::new(PixelFormat::RGB10A82PXR10)),
        Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA16Float)),
        Some(ColorAttachmentDescriptor::new(PixelFormat::R32Float)),
    ];
    let mut inputs = fetch_inputs(&attachments, p);
    inputs.input_attachments =
        crate::pipeline::color_writes::input_attachments(&attachments, false, p);
    inputs.tile_image_attachments = true;
    let b = compile_with(&blend, "exf_fetch_blend", p, &inputs).expect("exf_fetch_blend");
    assert!(b.interface.in_place_colors.is_empty());
    assert!(b
        .precision
        .contains(&PrecisionNote::UnorderedFetchWithinDraw));
    assert!(
        b.interface
            .push
            .fields
            .iter()
            .any(|f| matches!(f.field, PushField::FetchedPlane { color: 0 })),
        "a two-plane fetch reads its alpha plane through FetchedPlane"
    );
    let (_, words) = link_and_validate(&b, p).expect("exf_fetch_blend spirv-val");
    assert_eq!(count_tile_ops(&words), (0, 0));
}

/// A `[[color(n)]]` read through a tile image (`LoweringInputs::tile_image_attachments`) notes that
/// its value is undefined in a helper invocation (`PrecisionNote::UndefinedFetchInHelpers`), which
/// Vulkan leaves so on a device whose `shaderTileImageReadFromHelperInvocation` is false, on every
/// device it is lowered for. The same read through the attachment's input attachment, and through
/// its texture (the feedback loop's form), each defined in a helper, does not note it.
#[test]
fn a_tile_image_fetch_notes_its_value_undefined_in_helpers() {
    let fetch = engine_fixture("exf_fetch_count");
    let dev = tile_image_device();
    let p = dev.profile();
    let helpers = |notes: &[PrecisionNote]| notes.contains(&PrecisionNote::UndefinedFetchInHelpers);
    let attachments = vec![Some(ColorAttachmentDescriptor::new(
        PixelFormat::RGBA32Uint,
    ))];
    let looped = fetch_inputs(&attachments, p);
    let mut inputs = fetch_inputs(&attachments, p);
    inputs.input_attachments =
        crate::pipeline::color_writes::input_attachments(&attachments, false, p);
    let input = inputs.clone();
    inputs.tile_image_attachments = true;
    for (form, inputs, noted) in [
        ("tile image", &inputs, true),
        ("input attachment", &input, false),
        ("feedback loop", &looped, false),
    ] {
        let a = compile_with(&fetch, "exf_fetch_count", p, inputs)
            .unwrap_or_else(|e| panic!("{form}: {e}"));
        assert_eq!(helpers(&a.precision), noted, "{form}: {:?}", a.precision);
    }
}

/// The read a `BGR10_XR_sRGB` blend makes of its destination through a tile image notes neither
/// its order, which is Metal's, nor its value in a helper invocation, which reaches the function's
/// color output alone.
#[test]
fn a_blends_tile_image_read_notes_nothing_of_order_or_helpers() {
    let bc = engine_fixture("rt6_samples");
    let dev = tile_image_device();
    let p = dev.profile();
    let mut c = ColorAttachmentDescriptor::new(PixelFormat::BGR10XRSRGB);
    c.blending_enabled = true;
    c.destination_rgb_blend_factor = crate::metal::BlendFactor::One;
    let attachments = vec![Some(c)];
    let mut inputs = fetch_inputs(&attachments, p);
    inputs.input_attachments =
        crate::pipeline::color_writes::input_attachments(&attachments, false, p);
    inputs.tile_image_attachments = true;
    let a = compile_with(&bc, "rt6_fill_rgba32float", p, &inputs).expect("the blend");
    assert_eq!(a.interface.in_place_colors, [0u32]);
    assert!(a.precision.contains(&PrecisionNote::ExtendedRangeFetch));
    for note in [
        PrecisionNote::UnorderedFetchWithinDraw,
        PrecisionNote::UndefinedFetchInHelpers,
    ] {
        assert!(!a.precision.contains(&note), "{note:?}");
    }
}

/// A content that fetches no colour lowers word for word under tile images as without them. On a
/// device the runtime lowers every render content for under `VariantKey::tile_image_attachments`,
/// which fills `LoweringInputs::input_attachments` for each, `tob_read`'s slot 0, read only at its
/// own pixel, keeps its element's read (`stage_bound`'s `in_place` takes no slot under tile
/// images): its module, interface, notes and requirements are those lowered without the inputs,
/// and only its key differs.
#[test]
fn a_content_that_fetches_nothing_lowers_as_without_tile_images() {
    let tob = engine_fixture("tob_renders");
    let dev = tile_image_device();
    let p = dev.profile();
    let attachments = vec![Some(ColorAttachmentDescriptor::new(
        PixelFormat::BGRA8Unorm,
    ))];
    let plain = fetch_inputs(&attachments, p);
    let mut tiled = fetch_inputs(&attachments, p);
    tiled.input_attachments =
        crate::pipeline::color_writes::input_attachments(&attachments, false, p);
    assert_eq!(tiled.input_attachments.len(), 1);
    tiled.tile_image_attachments = true;
    let a = compile_with(&tob, "tob_read", p, &plain).expect("tob_read");
    let b = compile_with(&tob, "tob_read", p, &tiled).expect("tob_read under tile images");
    assert_ne!(a.key, b.key, "the key names the inputs");
    assert_eq!(a.module, b.module, "word for word");
    assert_eq!(a.interface, b.interface);
    assert_eq!(a.precision, b.precision);
    assert_eq!(a.requirements, b.requirements);
}

/// A module's instructions, each its words.
fn instructions(words: &[u32]) -> Vec<&[u32]> {
    let (mut i, mut out) = (5, Vec::new());
    while i < words.len() {
        let len = (words[i] >> 16) as usize;
        assert!(len > 0 && i + len <= words.len(), "malformed module");
        out.push(&words[i..i + len]);
        i += len;
    }
    out
}

/// A fetch of a multisampled pipeline (`LoweringInputs::multisampled`) read through a tile image
/// reads its own sample: a multisampled `TileImageDataEXT` image read by
/// `OpColorAttachmentReadEXT` with the `Sample` operand, the invocation's `SampleId`, whose input
/// runs the function once per covered sample (sample shading with `minSampleShading` 1.0, which
/// `VUID-RuntimeSpirv-minSampleShading-08731` and `-08732` ask of a tile image read), and it links
/// and validates under `spirv-val`.
#[test]
fn a_multisampled_tile_image_fetch_reads_its_own_sample() {
    use crate::spv::{BuiltIn, Decoration, Dim, Op};
    let fetch = engine_fixture("exf_fetch_count");
    let dev = tile_image_device();
    let p = dev.profile();
    let attachments = vec![Some(ColorAttachmentDescriptor::new(
        PixelFormat::RGBA32Uint,
    ))];
    let mut inputs = fetch_inputs(&attachments, p);
    inputs.multisampled = true;
    inputs.input_attachments =
        crate::pipeline::color_writes::input_attachments(&attachments, false, p);
    inputs.tile_image_attachments = true;
    let a = compile_with(&fetch, "exf_fetch_count", p, &inputs).expect("exf_fetch_count");
    assert_eq!(a.interface.in_place_colors, [0u32]);
    let (_, words) = link_and_validate(&a, p).expect("exf_fetch_count spirv-val");
    let insts = instructions(&words);
    let images: Vec<&&[u32]> = (insts.iter())
        .filter(|w| w[0] & 0xFFFF == Op::TypeImage as u32 && w[3] == Dim::TileImageDataEXT as u32)
        .collect();
    assert_eq!(images.len(), 1);
    assert_eq!(images[0][6], 1, "a multisampled image");
    let reads: Vec<&&[u32]> = (insts.iter())
        .filter(|w| w[0] & 0xFFFF == Op::ColorAttachmentReadEXT as u32)
        .collect();
    assert_eq!(reads.len(), 1);
    assert_eq!(
        reads[0].len(),
        5,
        "result type, result, attachment and sample"
    );
    let sample_id = (insts.iter()).any(|w| {
        w[0] & 0xFFFF == Op::Decorate as u32
            && w.get(2) == Some(&(Decoration::BuiltIn as u32))
            && w.get(3) == Some(&(BuiltIn::SampleId as u32))
    });
    assert!(sample_id, "the read's sample is the invocation's SampleId");
}

/// A later zero inserted in a second output must leave the first store's source intact.
/// The position's x component and the constant go straight to their respective stores.
#[test]
fn scalar_color_stores_use_the_inserted_values() {
    use crate::pipeline::sym::VaryingKey;
    use crate::spirv::ir::{ConstKind, Constant, GlobalKind, ValueOrigin};

    let source = r#"target datalayout = "e-p:64:64-i1:8:8-i8:8-i16:16-i32:32-i64:64-v128:128:128"
target triple = "air64_v28-apple-macosx26.0.0"
define <{ float, float }> @colors(<4 x float> %pos) memory(none) {
  %x = extractelement <4 x float> %pos, i64 0
  %a = insertvalue <{ float, float }> poison, float %x, 0
  %b = insertvalue <{ float, float }> %a, float 0.0, 1
  ret <{ float, float }> %b
}
!air.fragment = !{!0}
!air.version = !{!5}
!air.language_version = !{!6}
!0 = !{ptr @colors, !1, !2}
!1 = !{!3, !4}
!2 = !{!7}
!7 = !{i32 0, !"air.position", !"air.center", !"air.no_perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"pos"}
!3 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float"}
!4 = !{!"air.render_target", i32 1, i32 0, !"air.arg_type_name", !"float"}
!5 = !{i32 2, i32 8, i32 0}
!6 = !{!"Metal", i32 4, i32 0, i32 0}"#;
    let bc = llvm_assemble_text(source);
    for (stem, p) in committed_profiles().expect("profiles") {
        let (_, module) = typed_module(&bc, "colors", &p).expect("colors");
        let nodes = module.blocks().iter().flat_map(|b| &b.insts);
        let stored = |color| {
            let key = VaryingKey::color(color, 0);
            let output = module
                .globals()
                .iter()
                .find(|g| matches!(&g.kind, GlobalKind::Io { key: k, .. } if k == &key))
                .expect("colour output");
            nodes
                .clone()
                .find_map(|n| match n.inst {
                    Inst::Store { ptr, value, .. } if ptr == output.value => Some(value),
                    _ => None,
                })
                .expect("colour store")
        };
        let mut extracts = nodes
            .clone()
            .filter(|n| matches!(n.inst, Inst::CompositeExtract { .. }));
        let x = extracts.next().expect("position lane").result.expect("x");
        assert_eq!(stored(0), x, "{stem}: first colour");
        assert!(
            extracts.next().is_none(),
            "{stem}: only the position lane remains"
        );
        let ValueOrigin::Const(zero) = module.value(stored(1)).expect("second colour").origin
        else {
            panic!("{stem}: second colour is not constant");
        };
        assert!(
            matches!(
                module.consts().get(zero).map(|d| &d.kind),
                Ok(ConstKind::Plain(Constant::Scalar { bits, .. })) if bits.0 == 0
            ),
            "{stem}: second colour"
        );
        let a = compile(&bc, "colors", &p).expect("compile");
        link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: L3: {e}"));
    }
}

/// A render stage's threadgroup barrier and fence (`lower::sync::barrier`): on every committed
/// profile whose fragment stage has subgroups, and on one without `vulkanMemoryModelDeviceScope`,
/// the module of `fw_barrier` with `threadgroup_barrier` in the place of its `simdgroup_barrier`
/// (refused on the others, `runtime-floor` alone) holds one barrier of its simdgroup,
/// which orders the memories it names at `Device` scope, waits alone where it names none of a
/// fragment function's, and adds nothing to the device's fence word. Beside a coherent load, which
/// selects the Vulkan memory model where the profile has that scope, the barrier also makes what it
/// orders available and visible. With a fence of threadgroup scope there it is the module of a fence
/// of the device's scope, also in a vertex function, and the functions of `stage_fences`, which fence
/// buffers, textures and the threadgroup's memory, are made, but for the two that read and write a
/// texture where the device does so with a format alone, which are refused without a fence too. Tile
/// memory is refused, as a vertex function's threadgroup barrier is.
#[test]
fn a_render_stage_s_threadgroup_is_any_of_its_threads() {
    let path = engine_dir().join("../shader_programs/fragment_words.air.ll");
    let text = std::fs::read_to_string(path).expect("the fixture");
    let in_fragment = |call: &str| {
        text.replace("@air.simdgroup.barrier(i32 1, i32 1)", call)
            .replace(
                "declare void @air.simdgroup.barrier(i32, i32)",
                &declaration(call),
            )
    };
    let entry =
        "define <{ <4 x float>, <2 x float> }> @fw_cells(i32 noundef %0) local_unnamed_addr #0 {\n";
    assert!(text.contains(entry), "the vertex function");
    let in_vertex = |call: &str| {
        let body = format!("{entry}  call void {call}\n");
        text.replace(entry, &body) + "\n" + &declaration(call) + "\n"
    };
    let barrier = |flags: u32| format!("@air.wg.barrier(i32 {flags}, i32 1)");
    let fence = |scope: u32| format!("@air.atomic.fence(i32 5, i32 5, i32 {scope})");
    let made = |text: String| llvm_assemble_text(&text);
    // Metal's flags, and whether they order the memory of buffers and of images here.
    let barriers = [
        (0, [false, false]),
        (1, [true, false]),
        (2, [false, false]),
        (3, [true, false]),
        (4, [false, true]),
        (5, [true, true]),
    ]
    .map(|(flags, storage)| {
        let what = format!("the barrier of flags {flags}");
        (what, made(in_fragment(&barrier(flags))), storage)
    });
    let load = "load i32, i32 addrspace(1)* %14, align 4, !tbaa !37, !alias.scope !39";
    let coherent = "@air.load.system_coherent.volatile.i32.p1i32(i32 addrspace(1)*";
    let beside_coherent = in_fragment(&barrier(1))
        .replace(load, &format!("tail call i32 {coherent} %14)"))
        + &format!("\ndeclare i32 {coherent})\n");
    let beside_coherent = made(beside_coherent);
    let fences = [
        (
            "fw_barrier",
            made(in_fragment(&fence(1))),
            made(in_fragment(&fence(2))),
        ),
        (
            "fw_cells",
            made(in_vertex(&fence(1))),
            made(in_vertex(&fence(2))),
        ),
    ];
    let stage_fences =
        std::fs::read_to_string(engine_dir().join("../shader_programs/stage_fences.air.ll"))
            .expect("the fences' fixture");
    // The same functions without their fences.
    let unfenced: String = (stage_fences.lines())
        .filter(|line| !(line.contains("call void @air.") && line.contains("fence")))
        .flat_map(|line| [line, "\n"])
        .collect();
    assert_ne!(stage_fences, unfenced);
    let (stage_fences, unfenced) = (made(stage_fences), made(unfenced));
    let refused = [
        ("fw_barrier", made(in_fragment(&barrier(8)))),
        ("fw_cells", made(in_vertex(&barrier(1)))),
    ];
    let scope = VkFeature::VulkanMemoryModelDeviceScope;
    let mut profiles = committed_profiles().expect("committed profiles");
    for stem in ["runtime-floor", "nvidia-rtx5080-laptop"] {
        let without = profile_without(stem, &[scope]).expect("the profile");
        profiles.push((format!("{stem} without the scope"), without));
    }
    let mut vulkan_models = 0;
    let mut waitless = Vec::new();
    for (stem, p) in profiles {
        let barrier_of = |bc: &[u8], what: &str| {
            let a = compile(bc, "fw_barrier", &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
            let (_, module) =
                typed_module(bc, "fw_barrier", &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            let found: Vec<_> = (module.blocks().iter())
                .flat_map(|b| &b.insts)
                .filter_map(|n| match &n.inst {
                    Inst::ControlBarrier { exec, mem, sem } => {
                        Some((exec.scope, mem.scope, sem.sem))
                    }
                    Inst::MemoryBarrier { .. } | Inst::Atomic { .. } => {
                        panic!("{what}: {:?}", n.inst)
                    }
                    _ => None,
                })
                .collect();
            let [(exec, mem, sem)] = found.as_slice() else {
                panic!("{what}: {found:?}");
            };
            assert_eq!(*exec, Scope::Subgroup, "{what}");
            (*mem, *sem)
        };
        // The wait is one for the simdgroup, so it needs subgroups in the fragment stage.
        let waits = p.subgroups().fragment.supported;
        if !waits {
            for (what, bc, _) in &barriers {
                let refused = compile(bc, "fw_barrier", &p).map(|_| ());
                let Err(Error::Unsupported(u)) = &refused else {
                    panic!("{stem}: {what}: {refused:?}");
                };
                assert_eq!(u.feature, Feature::SubgroupOperations, "{stem}: {what}");
            }
            waitless.push(stem.clone());
        }
        for (what, bc, storage) in barriers.iter().filter(|_| waits) {
            let what = format!("{stem}: {what}");
            let (mem, sem) = barrier_of(bc, &what);
            let (order, of) = match storage.contains(&true) {
                true => (MemoryOrder::AcquireRelease, Scope::Device),
                false => (MemoryOrder::Relaxed, Scope::Subgroup),
            };
            let named = [sem.uniform_memory, sem.image_memory];
            assert_eq!((mem, sem.order, named), (of, order, *storage), "{what}");
            assert!(!sem.workgroup_memory && !sem.make_available, "{what}");
        }
        let fields = p.fields();
        if waits && fields.vulkan_memory_model && fields.enabled.features.contains(&scope) {
            let (mem, sem) = barrier_of(&beside_coherent, &stem);
            assert_eq!(mem, Scope::Device, "{stem}");
            assert!(sem.uniform_memory && sem.make_available && sem.make_visible);
            vulkan_models += 1;
        }
        for (entry, threadgroup, device) in &fences {
            let of = |bc: &[u8]| {
                compile(bc, entry, &p).unwrap_or_else(|e| panic!("{stem}: {entry}'s fence: {e}"))
            };
            let a = of(threadgroup);
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: {entry}: L3: {e}"));
            assert_eq!(a.module.words, of(device).module.words, "{stem}: {entry}");
        }
        for entry in [
            "vertex_buffer",
            "vertex_threadgroup",
            "fragment_buffer",
            "fragment_texture",
            "fragment_both",
            "fragment_threadgroup",
        ] {
            let refusal = match compile(&stage_fences, entry, &p) {
                Ok(a) => {
                    link_and_validate(&a, &p)
                        .unwrap_or_else(|e| panic!("{stem}: {entry}: L3: {e}"));
                    continue;
                }
                Err(e) => e,
            };
            // A device that reads or writes no storage image without a format refuses a function
            // that does, with the fence and without it.
            let images = &fields.images;
            let formatless =
                images.storage_read_without_format && images.storage_write_without_format;
            let format = Some(Cause::Identity(IdentityCause::StorageTextureFormat));
            let of_the_format = |e: &Error| matches!(e, Error::Unsupported(u) if u.cause == format);
            assert!(
                !formatless
                    && ["fragment_texture", "fragment_both"].contains(&entry)
                    && of_the_format(&refusal),
                "{stem}: {entry}: {refusal}"
            );
            let without = compile(&unfenced, entry, &p).map(|_| ());
            assert!(
                matches!(&without, Err(e) if of_the_format(e)),
                "{stem}: {entry} without its fence: {without:?}"
            );
        }
        for (entry, bc) in &refused {
            let refused = compile(bc, entry, &p).map(|_| ());
            let tile =
                matches!(&refused, Err(Error::Unsupported(u)) if u.feature == Feature::TileShading);
            assert!(tile, "{stem}: {entry}: {refused:?}");
        }
    }
    assert!(vulkan_models > 0, "no profile with the Vulkan memory model");
    let floor = ["runtime-floor", "runtime-floor without the scope"];
    assert_eq!(waitless, floor, "the profiles without the wait");
}

/// The declaration of the function that `call`, its name and its `i32` arguments, calls.
fn declaration(call: &str) -> String {
    let name = call.split('(').next().expect("a name");
    let operands = vec!["i32"; call.split(',').count()].join(", ");
    format!("declare void {name}({operands})")
}
