//! The loop over the covered samples over the owned fixtures `engine/rt6_attachmentless`,
//! `engine/sample_rate`, `engine/coverage_loop`, `engine/coverage_natural` and
//! `engine/coverage_outputs`:
//!
//! - `rt6_mark_coverage` reads `[[sample_mask]]` and writes memory without a sample index or a
//!   sample-qualified varying. An Apple M3 Max was measured to run such a function once per
//!   covered sample, and
//!   documented Metal names no count, so it runs as the device runs it
//!   (`PrecisionNote::DeviceFragmentRuns`): compiled as written, with no loop, no `SampleId` and no
//!   `SampleRateShading`, reading `SampleMask`. Its interface needs no loop
//!   (`CoverageLoop::NotNeeded`), and compiled on its own it links at four samples.
//! - `sample_rate_mask_in` returns a color beside `[[sample_mask]]` and `[[sample_id]]`: Metal runs
//!   it once per covered sample, and compiled for a multisampled pipeline it runs once per pixel,
//!   without sample shading, and runs its body from a loop over the coverage's set bits
//!   (`FindILsb`), its color the last pass's (`PrecisionNote::LoopedSampleOutputs`). Its interface
//!   says so (`CoverageLoop::Looped`); compiled on its own it says `Unlooped`, and link asks for
//!   `multisampled` (`NeedsInput(Multisampled)`) at four samples.
//! - `rt6_mark_sample` runs per sample without reading the coverage: no loop.
//! - `coverage_loop`'s memory writers read `[[sample_id]]` and loop at four samples wherever the
//!   device makes them; each of
//!   its functions holding one thing the loop does not fit (early fragment tests, a simdgroup
//!   operation, a color attachment read) is refused by that thing; its
//!   sample-qualified varying is interpolated at its samples (`InterpolateAtSample`, no `Sample`
//!   decoration), or refused as needing the interpolation functions where withheld.
//!
//! - `coverage_passes`' functions discard or look across their quad, and loop: a discard is a store
//!   of the loop's predicate and never ends the invocation, the stage writes `SampleMask`, and an
//!   operation over the quad makes the loop's passes every sample's of the pipeline.
//!
//! - `coverage_natural`'s functions read no `[[position]]` beside a sample index or varying: each
//!   that reads one loops, and each that reads neither runs as the device runs it.
//!
//! Every pipeline that compiles passes L3 (`spirv-val` and requirements within the profile). No GPU
//! is used.

use crate::budget::Budget;
use crate::device::Device;
use crate::error::{Error, Feature, Needs, RuntimeInput, Unsupported};
use crate::library::Library;
use crate::metal::PixelFormat;
use crate::pipeline::artifact::PrecisionNote;
use crate::pipeline::descriptor::{
    ColorAttachmentDescriptor, FunctionDescriptor, RenderPipelineDescriptor, StageSource,
};
use crate::pipeline::lower_inputs::LoweringInputs;
use crate::pipeline::stage_io::{CoverageLoop, CoverageLoopRefusal};
use crate::pipeline::testing::{description, engine_dir, llvm_assemble, spirv_insts};
use crate::pipeline::RenderPipeline;
use crate::spirv::testing::check_words_valid;

const COVER: &str = "rt6_cover";
const COVERAGE: &str = "rt6_mark_coverage";
const SAMPLE: &str = "rt6_mark_sample";
const MASK_IN: &str = "sample_rate_mask_in";

/// `coverage_loop`'s vertex functions, the functions the loop fits, and the ones it refuses with
/// what each is refused for.
const COV_COVER: &str = "cov_cover";
const COV_COVER_UV: &str = "cov_cover_uv";
const COV_FITS: [&str; 4] = [
    "cov_loop_record",
    "cov_loop_union",
    "cov_loop_discard",
    "cov_loop_derivative",
];
const COV_VARYING: &str = "cov_loop_varying";
const COV_FETCH: &str = "cov_loop_fetch";
/// `coverage_passes`' fragment functions, each with whether it discards and whether it looks across
/// its quad.
const PASSES: [(&str, bool, bool); 5] = [
    ("cvp_discard", true, false),
    ("cvp_discard_masked", true, false),
    ("cvp_derivative", false, true),
    ("cvp_neighbor", false, true),
    ("cvp_discard_derivative", true, true),
];
/// `coverage_natural`'s functions, each with the `coverage_loop` vertex function that feeds it and
/// whether it loops: those that read a sample index or a sample-qualified varying.
const NATURAL: [(&str, &str, bool); 4] = [
    ("nat_coverage", COV_COVER, false),
    ("nat_coverage_at_pixel", COV_COVER, false),
    ("nat_sample", COV_COVER, true),
    ("nat_varying", COV_COVER_UV, true),
];
const COV_REFUSED: [(&str, CoverageLoopRefusal); 3] = [
    ("cov_loop_early", CoverageLoopRefusal::EarlyFragmentTests),
    (
        "cov_loop_simdgroup",
        CoverageLoopRefusal::SimdgroupOperations,
    ),
    (COV_FETCH, CoverageLoopRefusal::Attachments),
];

/// SPIR-V opcodes, decorations, builtins, capabilities, and `GLSL.std.450` numbers read here.
const OP_CAPABILITY: u32 = crate::spv::Op::Capability as u32;
const OP_EXT_INST: u32 = crate::spv::Op::ExtInst as u32;
const OP_DECORATE: u32 = crate::spv::Op::Decorate as u32;
const OP_LOOP_MERGE: u32 = crate::spv::Op::LoopMerge as u32;
const DECORATION_SAMPLE: u32 = 17;
const DECORATION_BUILTIN: u32 = 11;
const BUILTIN_SAMPLE_ID: u32 = 18;
const BUILTIN_SAMPLE_MASK: u32 = 20;
const BUILTIN_FRAG_COORD: u32 = 15;
const CAPABILITY_SAMPLE_RATE_SHADING: u32 = 35;
const FIND_ILSB: u32 = 73;
const INTERPOLATE_AT_SAMPLE: u32 = 77;
const OP_CONSTANT: u32 = crate::spv::Op::Constant as u32;

fn library(name: &str) -> Library {
    Library::from_air(&llvm_assemble(&engine_dir().join(format!("{name}.ll")))).expect("library")
}

fn device(stem: &str) -> Device {
    Device::from_queries(description(stem).expect("description")).expect("device")
}

/// Every committed profile's stem, sorted.
fn stems() -> Vec<String> {
    let dir = metal2vulkan_devtools::profiles_dir();
    let mut out: Vec<String> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .map(|e| e.expect("profile directory entry").path())
        .filter(|p| p.extension().is_some_and(|x| x == "json"))
        .map(|p| p.file_stem().expect("stem").to_string_lossy().into_owned())
        .collect();
    out.sort();
    out
}

/// The pipeline of `rt6_cover` and `fragment` from `fragments` at `samples`, with no attachment
/// unless `color`.
fn render(
    cover: &Library,
    fragment: StageSource,
    samples: u32,
    color: bool,
) -> RenderPipelineDescriptor {
    let vertex = StageSource::Function(FunctionDescriptor::new(
        cover.function(COVER).expect("vertex"),
    ));
    let mut d = RenderPipelineDescriptor::new(vertex);
    d.fragment = Some(fragment);
    if color {
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA32Uint));
    }
    d.raster_sample_count = samples;
    d
}

fn function(lib: &Library, name: &str) -> StageSource {
    StageSource::Function(FunctionDescriptor::new(
        lib.function(name).expect("function"),
    ))
}

/// The fragment module of `p`.
fn fragment_words(p: &RenderPipeline) -> &[u32] {
    &p.stages
        .iter()
        .find(|m| m.stage == crate::vk::ShaderStage::FRAGMENT)
        .expect("fragment stage")
        .spirv
}

/// What the fragment module of a looping function must and must not hold.
#[derive(Debug, Default, PartialEq, Eq)]
struct Shape {
    sample_id: bool,
    sample_mask: bool,
    sample_rate_shading: bool,
    loops: bool,
    find_lsb: bool,
    at_sample: bool,
    sample_decorated: bool,
    frag_coord: bool,
}

fn shape(words: &[u32]) -> Shape {
    let mut s = Shape::default();
    for inst in spirv_insts(words) {
        let op = inst[0] & 0xFFFF;
        let at = |k: usize| inst.get(k).copied().unwrap_or(u32::MAX);
        match op {
            OP_DECORATE if at(2) == DECORATION_BUILTIN => {
                s.sample_id |= at(3) == BUILTIN_SAMPLE_ID;
                s.sample_mask |= at(3) == BUILTIN_SAMPLE_MASK;
                s.frag_coord |= at(3) == BUILTIN_FRAG_COORD;
            }
            OP_DECORATE => s.sample_decorated |= at(2) == DECORATION_SAMPLE,
            OP_CAPABILITY => s.sample_rate_shading |= at(1) == CAPABILITY_SAMPLE_RATE_SHADING,
            OP_LOOP_MERGE => s.loops = true,
            OP_EXT_INST => {
                s.find_lsb |= at(4) == FIND_ILSB;
                s.at_sample |= at(4) == INTERPOLATE_AT_SAMPLE;
            }
            _ => {}
        }
    }
    s
}

/// The sample operand of each `InterpolateAtSample` in `words`, in module order: its value where
/// it is a 32-bit constant, `None` where it is computed.
fn interpolated_samples(words: &[u32]) -> Vec<Option<u32>> {
    let mut constants = std::collections::BTreeMap::new();
    let mut reads = Vec::new();
    for inst in spirv_insts(words) {
        let op = inst[0] & 0xFFFF;
        let at = |k: usize| inst.get(k).copied().unwrap_or(u32::MAX);
        match op {
            OP_CONSTANT if inst.len() == 4 => {
                constants.insert(at(2), at(3));
            }
            OP_EXT_INST if at(4) == INTERPOLATE_AT_SAMPLE => {
                reads.push(constants.get(&at(6)).copied());
            }
            _ => {}
        }
    }
    reads
}

/// Whether a stage of `p` records `note`.
fn noted(p: &RenderPipeline, note: PrecisionNote) -> bool {
    p.stages.iter().any(|m| m.precision_notes.contains(&note))
}

/// On every committed profile, the coverage-reading memory writer without a sample index at two
/// and four samples runs as the device runs it: compiled as written, with no loop, no `SampleId`
/// and no `SampleRateShading`, reading `SampleMask`, and recording
/// `PrecisionNote::DeviceFragmentRuns`; or refused for what the device lacks (fragment stores),
/// never as not representable. At one sample it compiles the same, recording nothing of its runs.
#[test]
fn a_coverage_reading_memory_writer_runs_as_the_device_runs_it() {
    let lib = library("rt6_attachmentless");
    let mut plain = 0;
    for stem in stems() {
        let dev = device(&stem);
        for samples in [2, 4] {
            let what = format!("{stem} at {samples}");
            let d = render(&lib, function(&lib, COVERAGE), samples, false);
            match dev.compile_render_pipeline(&d, &Budget::standard()) {
                Ok(p) => {
                    plain += 1;
                    assert_eq!(
                        Shape {
                            frag_coord: false,
                            ..shape(fragment_words(&p))
                        },
                        Shape {
                            sample_mask: true,
                            ..Shape::default()
                        },
                        "{what}"
                    );
                    assert!(noted(&p, PrecisionNote::DeviceFragmentRuns), "{what}");
                    for m in &p.stages {
                        check_words_valid(&m.spirv, &p.requirements, dev.profile())
                            .unwrap_or_else(|e| panic!("{what} {:?}: L3: {e}", m.stage));
                    }
                }
                Err(Error::Unsupported(u)) => {
                    assert_ne!(
                        u.feature,
                        Feature::PixelCoverageAtSampleRate,
                        "{what}: {u:?}"
                    );
                }
                Err(e) => panic!("{what}: {e}"),
            }
        }
        let d = render(&lib, function(&lib, COVERAGE), 1, false);
        if let Ok(p) = dev.compile_render_pipeline(&d, &Budget::standard()) {
            let s = shape(fragment_words(&p));
            assert!(!s.loops && !s.sample_id, "{stem} at 1: {s:?}");
            assert!(!noted(&p, PrecisionNote::DeviceFragmentRuns), "{stem} at 1");
        }
    }
    assert!(plain >= 6, "{plain} pipelines compiled it as written");
}

/// A coverage reader in a multisampled pipeline records `PrecisionNote::ClippedCoverageSplit` on
/// every device, as no Vulkan query states that a clipped primitive is split into the pieces Metal
/// hands separate runs; at one sample, where the coverage is the one sample's, it records nothing
/// anywhere.
#[test]
fn a_multisampled_coverage_reader_announces_the_split() {
    let lib = library("rt6_attachmentless");
    let note = PrecisionNote::ClippedCoverageSplit;
    let notes = |p: &RenderPipeline| -> Vec<PrecisionNote> {
        p.stages
            .iter()
            .flat_map(|m| m.precision_notes.iter().copied())
            .collect()
    };
    let mut noted = 0;
    for stem in stems() {
        let dev = device(&stem);
        let d = render(&lib, function(&lib, COVERAGE), 4, false);
        match dev.compile_render_pipeline(&d, &Budget::standard()) {
            Ok(p) => {
                assert!(notes(&p).contains(&note), "{stem} at 4");
                noted += 1;
            }
            Err(Error::Unsupported(_)) => {}
            Err(e) => panic!("{stem} at 4: {e}"),
        }
        let d = render(&lib, function(&lib, COVERAGE), 1, false);
        if let Ok(p) = dev.compile_render_pipeline(&d, &Budget::standard()) {
            assert!(!notes(&p).contains(&note), "{stem} at 1");
        }
    }
    assert!(noted >= 7, "{noted} pipelines noted the split");
}

/// A function that reads a centroid varying and runs once per pixel (`air_2_1_front_end`'s
/// `a21_blit_fs`) records `PrecisionNote::ClippedCoverageSplit` in a multisampled pipeline on every
/// device, its centroid the whole coverage's where Metal's may be a piece's; at one sample it records
/// nothing, and neither does one that runs per sample (`multisample`'s
/// `multisample_centroid_at_sample`), which reads the varying at its own sample.
#[test]
fn a_multisampled_centroid_reader_at_the_pixel_announces_the_split() {
    let (a21, ms) = (library("air_2_1_front_end"), library("multisample"));
    let note = PrecisionNote::ClippedCoverageSplit;
    let mut noted = 0;
    for stem in stems() {
        let dev = device(&stem);
        for (lib, vertex, fragment, samples, recorded) in [
            (&a21, "a21_blit_vs", "a21_blit_fs", 4, true),
            (&a21, "a21_blit_vs", "a21_blit_fs", 1, false),
            (
                &ms,
                "multisample_vertex",
                "multisample_centroid_at_sample",
                4,
                false,
            ),
        ] {
            let mut d = RenderPipelineDescriptor::new(function(lib, vertex));
            d.fragment = Some(function(lib, fragment));
            d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
            d.raster_sample_count = samples;
            match dev.compile_render_pipeline(&d, &Budget::standard()) {
                Ok(p) => {
                    let notes: Vec<PrecisionNote> = (p.stages.iter())
                        .flat_map(|m| m.precision_notes.iter().copied())
                        .collect();
                    assert_eq!(
                        notes.contains(&note),
                        recorded,
                        "{stem}: {fragment} at {samples}"
                    );
                    noted += usize::from(recorded);
                }
                Err(Error::Unsupported(_)) => {}
                Err(e) => panic!("{stem}: {fragment} at {samples}: {e}"),
            }
        }
    }
    assert!(noted >= 7, "{noted} pipelines noted the split");
}

/// The interface states the loop: `Looped` under `multisampled`, `Unlooped` without, and link asks
/// a function compiled without it for `multisampled` at four samples; a function that runs per
/// sample without reading the coverage has no loop, and neither has a memory writer that reads the
/// coverage without a sample index, which compiled on its own links at four samples and at one; a
/// looping function with a color output records `PrecisionNote::LoopedSampleOutputs`.
#[test]
fn the_interface_states_the_coverage_loop() {
    let (attachmentless, sample_rate) = (library("rt6_attachmentless"), library("sample_rate"));
    let dev = device("amd-780m-radv");
    let mut multisampled = LoweringInputs::new();
    multisampled.multisampled = true;
    let compile = |lib: &Library, name: &str, inputs: &LoweringInputs| {
        let f = FunctionDescriptor::new(lib.function(name).expect("function"));
        dev.compile_function(&f, inputs, &Budget::standard())
            .unwrap_or_else(|e| panic!("{name}: {e}"))
    };
    let state = |lib: &Library, name: &str, inputs: &LoweringInputs| {
        compile(lib, name, inputs)
            .artifact()
            .interface
            .io
            .coverage_loop
    };
    let none = LoweringInputs::new();
    for (lib, name, alone, under) in [
        (
            &attachmentless,
            COVERAGE,
            CoverageLoop::NotNeeded,
            CoverageLoop::NotNeeded,
        ),
        (
            &attachmentless,
            SAMPLE,
            CoverageLoop::NotNeeded,
            CoverageLoop::NotNeeded,
        ),
        (
            &sample_rate,
            MASK_IN,
            CoverageLoop::Unlooped,
            CoverageLoop::Looped,
        ),
    ] {
        assert_eq!(state(lib, name, &none), alone, "{name} alone");
        assert_eq!(
            state(lib, name, &multisampled),
            under,
            "{name} multisampled"
        );
    }
    // Compiled on its own, the memory writer links at four samples, as the device runs it.
    let alone = StageSource::Compiled(compile(&attachmentless, COVERAGE, &none));
    let budget = Budget::standard();
    let four = dev
        .compile_render_pipeline(&render(&attachmentless, alone.clone(), 4, false), &budget)
        .expect("four samples");
    assert!(noted(&four, PrecisionNote::DeviceFragmentRuns));
    dev.compile_render_pipeline(&render(&attachmentless, alone, 1, false), &budget)
        .expect("one sample");
    // A color output beside the coverage at sample rate loops, its color the last pass's.
    let alone = StageSource::Compiled(compile(&sample_rate, MASK_IN, &none));
    assert_eq!(
        dev.compile_render_pipeline(&render(&attachmentless, alone, 4, true), &budget)
            .map(|_| ()),
        Err(Error::NeedsInput(RuntimeInput::Multisampled))
    );
    let p = dev
        .compile_render_pipeline(
            &render(&attachmentless, function(&sample_rate, MASK_IN), 4, true),
            &budget,
        )
        .expect("the looping color writer");
    let s = shape(fragment_words(&p));
    assert!(s.loops && s.find_lsb && !s.sample_id, "{s:?}");
    assert!(p.stages.iter().any(|m| m
        .precision_notes
        .contains(&PrecisionNote::LoopedSampleOutputs)));
    assert_eq!(
        CoverageLoopRefusal::EarlyFragmentTests.error(),
        Error::Unsupported(Unsupported::not_representable(
            Feature::PixelCoverageAtSampleRate
        ))
    );
    let Error::Unsupported(u) = CoverageLoopRefusal::SimdgroupOperations.error() else {
        panic!("not a refusal");
    };
    assert_eq!(
        (u.feature, u.needs),
        (Feature::PixelCoverageAtSampleRate, Needs::NotImplemented)
    );
}

/// The pipeline of `coverage_loop`'s `vertex` and `fragment` on `dev` at four samples, with an
/// `R32Uint` color attachment for the function that reads one and none otherwise.
fn coverage_loop_pipeline(
    dev: &Device,
    lib: &Library,
    vertex: &str,
    fragment: &str,
) -> Result<RenderPipeline, Error> {
    let mut d = RenderPipelineDescriptor::new(function(lib, vertex));
    d.fragment = Some(function(lib, fragment));
    if fragment == COV_FETCH {
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::R32Uint));
    }
    d.raster_sample_count = 4;
    dev.compile_render_pipeline(&d, &Budget::standard())
}

/// Every stage of `p` passes L3 on `dev`.
fn l3(dev: &Device, p: &RenderPipeline, what: &str) {
    for m in &p.stages {
        check_words_valid(&m.spirv, &p.requirements, dev.profile())
            .unwrap_or_else(|e| panic!("{what} {:?}: L3: {e}", m.stage));
    }
}

/// Over `coverage_loop` on every committed profile at four samples: where the device makes the
/// memory writers, they loop without sample shading, each function holding one thing the loop
/// does not fit is refused for that thing (or first for a feature the device lacks, but never
/// made), and the sample-qualified varying loops, read at each
/// pass's sample through `InterpolateAtSample` with no `Sample` decoration, or is refused as
/// needing the interpolation functions on a device that withholds them. A device that does not
/// make the memory writers refuses them for what it lacks, never for the loop, and every other
/// function by its reason.
#[test]
fn the_loop_refuses_each_function_it_does_not_fit_by_its_reason() {
    let lib = library("coverage_loop");
    let looped = Shape {
        sample_mask: true,
        loops: true,
        find_lsb: true,
        ..Shape::default()
    };
    let (mut fitted, mut varying, mut refused) = (0, 0, [0; COV_REFUSED.len()]);
    for stem in stems() {
        let dev = device(&stem);
        let fits = COV_FITS.map(|f| coverage_loop_pipeline(&dev, &lib, COV_COVER, f));
        if fits.iter().any(Result::is_err) {
            for (f, made) in COV_FITS.iter().zip(&fits) {
                match made {
                    Ok(_) => {}
                    Err(Error::Unsupported(u)) => assert_ne!(
                        u.feature,
                        Feature::PixelCoverageAtSampleRate,
                        "{f} on {stem}: {u:?}"
                    ),
                    Err(e) => panic!("{f} on {stem}: {e}"),
                }
            }
            continue;
        }
        for (f, p) in COV_FITS.iter().zip(&fits) {
            let Ok(p) = p else {
                continue;
            };
            let what = format!("{f} on {stem}");
            assert_eq!(
                Shape {
                    frag_coord: false,
                    ..shape(fragment_words(p))
                },
                looped,
                "{what}"
            );
            l3(&dev, p, &what);
        }
        fitted += 1;
        for (k, (f, refusal)) in COV_REFUSED.into_iter().enumerate() {
            match coverage_loop_pipeline(&dev, &lib, COV_COVER, f).map(|_| ()) {
                Err(e) if e == refusal.error() => refused[k] += 1,
                Err(Error::Unsupported(u))
                    if u.feature != Feature::PixelCoverageAtSampleRate
                        && matches!(u.needs, Needs::AnyOf(_)) => {}
                other => panic!("{f} on {stem}: {other:?}, not {:?}", refusal.error()),
            }
        }
        let what = format!("{COV_VARYING} on {stem}");
        match coverage_loop_pipeline(&dev, &lib, COV_COVER_UV, COV_VARYING) {
            Ok(p) => {
                varying += 1;
                assert_eq!(
                    Shape {
                        frag_coord: false,
                        ..shape(fragment_words(&p))
                    },
                    Shape {
                        at_sample: true,
                        ..looped
                    },
                    "{what}"
                );
                l3(&dev, &p, &what);
            }
            Err(e) => assert!(
                e == CoverageLoopRefusal::InterpolationFunctions.error(),
                "{what}: {e:?}"
            ),
        }
    }
    assert!(fitted >= 6, "{fitted} profiles made the memory writers");
    for ((f, _), n) in COV_REFUSED.iter().zip(refused) {
        assert!(n >= 6, "{f} refused by its reason on {n} profiles");
    }
    assert!(varying >= 6, "{varying} profiles looped the varying");
}

/// `coverage_natural` at 2 and 4 samples on every committed profile: each function that reads a
/// sample index or a sample-qualified varying loops without sample shading, its coverage read, and
/// each that reads neither compiles as written, with no loop; every one, as a memory writer,
/// records `PrecisionNote::DeviceFragmentRuns`. Or it is refused for what the device lacks (the
/// interpolation functions among them), never for the loop.
#[test]
fn the_natural_functions_loop_where_they_read_a_sample() {
    let (natural_lib, vertex_lib) = (library("coverage_natural"), library("coverage_loop"));
    let mut compiled = 0;
    for stem in stems() {
        let dev = device(&stem);
        for (f, vertex, loops) in NATURAL {
            for samples in [2, 4] {
                let what = format!("{f} at {samples} on {stem}");
                let mut d = RenderPipelineDescriptor::new(function(&vertex_lib, vertex));
                d.fragment = Some(function(&natural_lib, f));
                d.raster_sample_count = samples;
                match dev.compile_render_pipeline(&d, &Budget::standard()) {
                    Ok(p) => {
                        let s = shape(fragment_words(&p));
                        assert!(s.sample_mask, "{what}: {s:?}");
                        assert_eq!((s.loops, s.find_lsb), (loops, loops), "{what}: {s:?}");
                        assert!(!s.sample_rate_shading, "{what}: {s:?}");
                        assert!(noted(&p, PrecisionNote::DeviceFragmentRuns), "{what}");
                        compiled += 1;
                        l3(&dev, &p, &what);
                    }
                    Err(e) if e == CoverageLoopRefusal::InterpolationFunctions.error() => {}
                    Err(Error::Unsupported(u)) => {
                        assert_ne!(
                            u.feature,
                            Feature::PixelCoverageAtSampleRate,
                            "{what}: {u:?}"
                        );
                    }
                    Err(e) => panic!("{what}: {e}"),
                }
            }
        }
    }
    assert!(
        compiled >= 6 * NATURAL.len(),
        "{compiled} pipelines compiled"
    );
}

/// A looping function's sample-qualified varying (`coverage_loop`'s `cov_loop_varying`, and
/// `coverage_natural`'s `nat_varying`, at 2 and 4 samples) is read at every sample a pipeline of
/// the device may have, each by its constant index from 0, a power of two of them and at least
/// the pipeline's samples, and at no computed sample, on every profile that loops it: before the
/// loop, which the helper invocations of a partly covered quad leave at once. Each varying is
/// perspective (`sample_perspective`), so every module records
/// `PrecisionNote::ExtrapolatedInterpolation`.
#[test]
fn a_looping_function_reads_its_sample_varying_at_every_sample_before_the_loop() {
    let (loop_lib, natural_lib) = (library("coverage_loop"), library("coverage_natural"));
    let mut before = 0;
    for stem in stems() {
        let dev = device(&stem);
        for (lib, f) in [(&loop_lib, COV_VARYING), (&natural_lib, "nat_varying")] {
            for samples in [2, 4] {
                let what = format!("{f} at {samples} on {stem}");
                let mut d = RenderPipelineDescriptor::new(function(&loop_lib, COV_COVER_UV));
                d.fragment = Some(function(lib, f));
                d.raster_sample_count = samples;
                let Ok(p) = dev.compile_render_pipeline(&d, &Budget::standard()) else {
                    continue;
                };
                let words = fragment_words(&p);
                if !shape(words).loops {
                    continue;
                }
                assert!(
                    p.stages.iter().any(|m| m
                        .precision_notes
                        .contains(&PrecisionNote::ExtrapolatedInterpolation)),
                    "{what}: the extrapolation note"
                );
                before += 1;
                let reads = interpolated_samples(words);
                let n = reads.len() as u32;
                assert!(n.is_power_of_two() && n >= samples, "{what}: {reads:?}");
                let every: Vec<Option<u32>> = (0..n).map(Some).collect();
                assert_eq!(reads, every, "{what}");
                l3(&dev, &p, &what);
            }
        }
    }
    assert!(
        before >= 6 * 4,
        "{before} pipelines read it before the loop"
    );
}

/// How many `BuiltIn SampleMask` decorations `words` holds: the input's, and the output's where
/// the module writes one.
fn sample_mask_decorations(words: &[u32]) -> usize {
    let mut n = 0;
    for inst in spirv_insts(words) {
        let op = inst[0] & 0xFFFF;
        let at = |k: usize| inst.get(k).copied().unwrap_or(u32::MAX);
        n += usize::from(
            op == OP_DECORATE && at(2) == DECORATION_BUILTIN && at(3) == BUILTIN_SAMPLE_MASK,
        );
    }
    n
}

/// `coverage_outputs`' memory writers return a color beside `[[sample_mask]]`, one also a sample
/// mask, and read no sample index: Apple's GPUs were measured to write them per covered sample,
/// each from that sample's run (our probe `co`), and documented Metal names no count. At two and
/// four samples on every committed profile each runs as the device runs it, compiled with no loop
/// and recording `PrecisionNote::DeviceFragmentRuns` and not `LoopedSampleOutputs`, or is refused
/// for what the device lacks, never as the coverage at sample rate; the masked one declares the
/// `SampleMask` output beside the input.
#[test]
fn coverage_reading_color_writers_run_as_the_device_runs_them() {
    let lib = library("coverage_outputs");
    let mut plain = 0;
    for stem in stems() {
        let dev = device(&stem);
        for (name, masks) in [("cvo_color", 1), ("cvo_masked", 2)] {
            for samples in [2, 4] {
                let what = format!("{name} on {stem} at {samples}");
                let mut d = RenderPipelineDescriptor::new(function(&lib, "cvo_vertex"));
                d.fragment = Some(function(&lib, name));
                d.color_attachments[0] =
                    Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Uint));
                d.raster_sample_count = samples;
                match dev.compile_render_pipeline(&d, &Budget::standard()) {
                    Ok(p) => {
                        let words = fragment_words(&p);
                        let s = shape(words);
                        assert_eq!(
                            (s.loops, s.find_lsb, s.sample_id),
                            (false, false, false),
                            "{what}"
                        );
                        assert_eq!(sample_mask_decorations(words), masks, "{what}");
                        assert!(noted(&p, PrecisionNote::DeviceFragmentRuns), "{what}");
                        assert!(!noted(&p, PrecisionNote::LoopedSampleOutputs), "{what}");
                        for m in &p.stages {
                            check_words_valid(&m.spirv, &p.requirements, dev.profile())
                                .unwrap_or_else(|e| panic!("{what} {:?}: L3: {e}", m.stage));
                        }
                        plain += 1;
                    }
                    Err(Error::Unsupported(u)) => {
                        assert_ne!(
                            u.feature,
                            Feature::PixelCoverageAtSampleRate,
                            "{what}: {u:?}"
                        );
                    }
                    Err(e) => panic!("{what}: {e}"),
                }
            }
        }
    }
    assert!(plain >= 12, "{plain} compiled as written");
}

/// `runs_f4` counts its runs in a buffer and returns a color, reading neither `[[sample_mask]]`
/// nor a sample index.
const RUNS_F4: &str = r#"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v28-apple-macosx26.0.0"
declare i32 @air.atomic.global.add.u.i32(ptr addrspace(1), i32, i32, i32, i1)
define <4 x float> @runs_f4(ptr addrspace(1) noundef %0) {
  %r = tail call i32 @air.atomic.global.add.u.i32(ptr addrspace(1) %0, i32 1, i32 0, i32 2, i1 true)
  ret <4 x float> <float 5.000000e-01, float 2.500000e-01, float 0.000000e+00, float 5.000000e-01>
}
!air.fragment = !{!0}
!air.version = !{!5}
!air.language_version = !{!6}
!0 = !{ptr @runs_f4, !1, !3}
!1 = !{!2}
!2 = !{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4"}
!3 = !{!4}
!4 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.struct_type_info", !7, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"metal::_atomic", !"air.arg_name", !"out"}
!5 = !{i32 2, i32 8, i32 0}
!6 = !{!"Metal", i32 4, i32 0, i32 0}
!7 = !{i32 0, i32 4, i32 0, !"uint", !"__s"}
"#;

/// A blend the function computes over its own read of the attachment runs the function per sample
/// (`SampleId`), where Vulkan's blend runs it as the device chooses. A function that writes memory
/// records `PrecisionNote::DeviceFragmentRuns` at four samples under either, and at one sample
/// under neither: a 32-bit float target's blend on lavapipe with and without native blending, and
/// `BGR10_XR`'s blend of the source's color with and without `dualSrcBlend`. None is refused.
#[test]
fn a_memory_writer_whose_blend_the_function_computes_records_the_devices_runs() {
    use crate::cache::VariantKey;
    use crate::device::requirements::VkFeature;
    use crate::metal::BlendFactor;
    use crate::pipeline::StageEntries;
    use crate::vk::{Format, FormatFeatureFlags2};
    let cover = library("rt6_attachmentless");
    let air = metal2vulkan_devtools::llvm_assemble_text(RUNS_F4);
    let lib = Library::from_air(&air).expect("library");
    let device = |in_function: bool| {
        let mut d = description("lavapipe").expect("description");
        d.features.remove(&VkFeature::AttachmentFeedbackLoopLayout);
        if in_function {
            d.features.remove(&VkFeature::DualSrcBlend);
            let f = d.formats.formats.get_mut(&Format::R32G32_SFLOAT);
            let tiling = &mut f.expect("RG32Float").optimal_tiling;
            *tiling = tiling.difference(FormatFeatureFlags2::COLOR_ATTACHMENT_BLEND);
        }
        Device::from_queries(d).expect("device")
    };
    let budget = Budget::standard();
    for (format, factor) in [
        (PixelFormat::RG32Float, BlendFactor::OneMinusSourceAlpha),
        (PixelFormat::BGR10XR, BlendFactor::OneMinusSourceColor),
    ] {
        for in_function in [false, true] {
            let dev = device(in_function);
            for samples in [1, 4] {
                let what = format!("{format:?} in the function {in_function} at {samples}");
                let mut d = render(&cover, function(&lib, "runs_f4"), samples, false);
                let mut c = ColorAttachmentDescriptor::new(format);
                c.blending_enabled = true;
                c.destination_rgb_blend_factor = factor;
                d.color_attachments[0] = Some(c);
                let mut variant = VariantKey::new();
                variant.input_attachments = crate::pipeline::IN_PLACE_COLORS as u8;
                let inputs = dev
                    .render_variant_key(&d, &variant, &budget, &StageEntries::new())
                    .expect("keys")
                    .fragment_inputs
                    .expect("the fragment function's inputs");
                let f = FunctionDescriptor::new(lib.function("runs_f4").expect("function"));
                let f = dev
                    .compile_function(&f, &inputs, &budget)
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                assert_eq!(
                    f.artifact().interface.in_place_colors,
                    if in_function { vec![0] } else { Vec::new() },
                    "{what}"
                );
                d.fragment = Some(StageSource::Compiled(f));
                let p = dev
                    .compile_render_pipeline(&d, &budget)
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                assert_eq!(
                    shape(fragment_words(&p)).sample_id,
                    in_function && samples > 1,
                    "{what}"
                );
                assert_eq!(
                    noted(&p, PrecisionNote::DeviceFragmentRuns),
                    samples > 1,
                    "{what}"
                );
                for m in &p.stages {
                    check_words_valid(&m.spirv, &p.requirements, dev.profile())
                        .unwrap_or_else(|e| panic!("{what} {:?}: L3: {e}", m.stage));
                }
            }
        }
    }
}

/// A fragment function that reads `[[sample_mask]]` and `[[sample_id]]`, so runs its body from a
/// loop over its covered samples, and reads its `float4` interpolant in its first block by `read`
/// (an interpolation call that defines `%v`).
fn looping_interpolant(read: &str) -> String {
    format!(
        r#"target triple = "air64-apple-macosx14.0.0"

define <4 x float> @looped(ptr addrspace(1) %color, i32 %mask, i32 %sample) {{
{read}  %b = or i32 %mask, %sample
  %m = uitofp i32 %b to float
  %c = insertelement <4 x float> %v, float %m, i64 3
  ret <4 x float> %c
}}
declare <4 x float> @air.interpolate_sample_perspective.v4f32(ptr addrspace(1), i32)
declare <4 x float> @air.interpolate_offset_perspective.v4f32(ptr addrspace(1), <2 x float>)
!air.fragment = !{{!0}}
!air.language_version = !{{!6}}
!0 = !{{ptr @looped, !1, !3}}
!1 = !{{!2}}
!2 = !{{!"air.render_target", i32 0, i32 0, !"air.arg_type_name", !"float4", !"air.arg_name", !"out"}}
!3 = !{{!4, !5, !7}}
!4 = !{{i32 0, !"air.fragment_input", !"generated(5colorDv4_f)", !"air.interpolation_function", !"air.perspective", !"air.arg_type_name", !"float4", !"air.arg_name", !"color"}}
!5 = !{{i32 1, !"air.sample_mask_in", !"air.arg_type_name", !"uint", !"air.arg_name", !"mask"}}
!6 = !{{!"Metal", i32 4, i32 0, i32 0}}
!7 = !{{i32 2, !"air.sample_id", !"air.arg_type_name", !"uint", !"air.arg_name", !"sample"}}
"#
    )
}

/// A looping function's interpolant read at a sample, a run-time or a constant one, in its first
/// block, which runs inside the loop, where the helper invocations of a partly covered quad have
/// left: it is read at every sample a pipeline of the device may have, by constant, before the
/// loop, as a sample-qualified varying is. One read at an offset, whose operand is the body's, has
/// its plane read there: at the pixel's center, an offset of 0, and at no sample.
///
/// For a pass that places its samples (`LoweringInputs::placed_samples`) each of those reads is at
/// the sample's pushed position through `InterpolateAtOffset` and none names a sample.
#[test]
fn a_looping_function_reads_its_interpolant_at_every_sample_before_the_loop() {
    use crate::pipeline::testing::{compile_with, link_and_validate, llvm_assemble_text};
    let at_sample = |i: &str| {
        format!("  %v = call <4 x float> @air.interpolate_sample_perspective.v4f32(ptr addrspace(1) %color, i32 {i})\n")
    };
    let at_offset = "  %v = call <4 x float> @air.interpolate_offset_perspective.v4f32(ptr addrspace(1) %color, <2 x float> <float 2.500000e-01, float 2.500000e-01>)\n";
    let mut inputs = LoweringInputs::new();
    inputs.multisampled = true;
    let mut placed = inputs.clone();
    placed.placed_samples = true;
    for (what, read, sampled) in [
        ("run-time", at_sample("%sample"), true),
        ("constant", at_sample("1"), true),
        ("offset", at_offset.to_owned(), false),
    ] {
        let bc = llvm_assemble_text(&looping_interpolant(&read));
        let mut checked = 0;
        for (stem, p) in crate::spirv::testing::committed_profiles().expect("profiles") {
            let what = format!("{what} on {stem}");
            let a = match compile_with(&bc, "looped", &p, &inputs) {
                Ok(a) => a,
                Err(Error::Unsupported(_)) => continue,
                Err(e) => panic!("{what}: {e}"),
            };
            let (_, words) = link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            assert!(shape(&words).loops, "{what}: no loop");
            let reads = interpolated_samples(&words);
            let every: Vec<Option<u32>> = (0..reads.len() as u32).map(Some).collect();
            assert_eq!(reads.len() >= 4, sampled, "{what}: {reads:?}");
            let planes = super::engine_interpolate_flow::interpolations(&words, true);
            assert_eq!(
                planes,
                (usize::from(!sampled), 0),
                "{what}: the plane's read"
            );
            assert_eq!(reads, every, "{what}");
            let a = match compile_with(&bc, "looped", &p, &placed) {
                Ok(a) => a,
                Err(Error::Unsupported(_)) => continue,
                Err(e) => panic!("{what}, placed: {e}"),
            };
            let (_, words) =
                link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}, placed: {e}"));
            assert_eq!(interpolated_samples(&words), [], "{what}, placed");
            let (first, later) = super::engine_interpolate_flow::interpolations(&words, true);
            let wanted = if sampled { reads.len() } else { 1 };
            assert_eq!(first + later, wanted, "{what}, placed: reads at an offset");
            checked += 1;
        }
        assert!(checked >= 6, "{what}: {checked} profiles");
    }
}

/// On every committed profile that makes them, `coverage_passes`' functions loop at four samples
/// without sample shading: none ends its invocation, whichever kill the device has; the stage writes
/// `SampleMask` exactly where a function discards; and the loop's count is the pipeline's sample
/// count (a specialization constant) exactly where the function looks across its quad.
#[test]
fn a_pass_discards_its_sample_and_looks_across_its_quad() {
    use crate::spv::Op;
    let lib = library("coverage_passes");
    let mut made = [0; PASSES.len()];
    for stem in stems() {
        let dev = device(&stem);
        for (k, (fragment, discards, quad)) in PASSES.into_iter().enumerate() {
            let what = format!("{fragment} on {stem}");
            let mut d = RenderPipelineDescriptor::new(function(&lib, "cvp_vertex"));
            d.fragment = Some(function(&lib, fragment));
            d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::R32Uint));
            d.raster_sample_count = 4;
            let p = match dev.compile_render_pipeline(&d, &Budget::standard()) {
                Ok(p) => p,
                Err(Error::Unsupported(u)) => {
                    assert_ne!(
                        u.feature,
                        Feature::PixelCoverageAtSampleRate,
                        "{what}: {u:?}"
                    );
                    continue;
                }
                Err(e) => panic!("{what}: {e}"),
            };
            made[k] += 1;
            let words = fragment_words(&p);
            let s = shape(words);
            assert!(
                s.loops && !s.sample_rate_shading && !s.sample_id,
                "{what}: {s:?}"
            );
            let count = |ops: &[Op]| {
                (spirv_insts(words).iter())
                    .filter(|i| ops.iter().any(|&op| i[0] & 0xFFFF == op as u32))
                    .count()
            };
            let kills = [
                Op::Kill,
                Op::TerminateInvocation,
                Op::DemoteToHelperInvocation,
            ];
            assert_eq!(count(&kills), 0, "{what}");
            assert_eq!(count(&[Op::SpecConstant]) > 0, quad, "{what}");
            let masks = sample_mask_decorations(words);
            assert_eq!(masks, 1 + usize::from(discards), "{what}");
            assert!(noted(&p, PrecisionNote::LoopedSampleOutputs), "{what}");
            l3(&dev, &p, &what);
        }
    }
    assert!(made.iter().all(|&n| n >= 6), "{made:?}");
}

/// `[[sample_mask, post_depth_coverage]]` on every committed profile: a pixel-rate function
/// (`pdc_post_depth_coverage`'s `pdc_after`) and one that reads its sample's index too
/// (`coverage_passes`' `cvp_post_depth`), which loops, declare the `PostDepthCoverage` mode where
/// the device lists `VK_EXT_post_depth_coverage`, and are refused for that extension alone where it
/// does not.
#[test]
fn the_coverage_after_the_depth_test_needs_its_extension() {
    use crate::device::requirements::VkExtension;
    use crate::error::Capability;
    use crate::spv::{ExecutionMode, Op};
    let without = Unsupported::needs(
        Feature::PostDepthCoverage,
        Capability::Extension(VkExtension::ExtPostDepthCoverage),
    );
    let mut made = [0; 2];
    let mut refused = 0;
    for stem in stems() {
        let dev = device(&stem);
        let listed = dev.profile().fields().fragment.post_depth_coverage;
        for (k, (fixture, vertex, fragment, format)) in [
            (
                "pdc_post_depth_coverage",
                "pdc_vertex",
                "pdc_after",
                PixelFormat::RGBA8Unorm,
            ),
            (
                "coverage_passes",
                "cvp_vertex",
                "cvp_post_depth",
                PixelFormat::R32Uint,
            ),
        ]
        .into_iter()
        .enumerate()
        {
            let lib = library(fixture);
            let what = format!("{fragment} on {stem}");
            let mut d = RenderPipelineDescriptor::new(function(&lib, vertex));
            d.fragment = Some(function(&lib, fragment));
            d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(format));
            d.raster_sample_count = 4;
            match dev.compile_render_pipeline(&d, &Budget::standard()) {
                Ok(p) => {
                    assert!(listed, "{what}");
                    made[k] += 1;
                    let words = fragment_words(&p);
                    let modes: Vec<u32> = (spirv_insts(words).iter())
                        .filter(|i| i[0] & 0xFFFF == Op::ExecutionMode as u32)
                        .map(|i| i[2])
                        .collect();
                    for mode in [
                        ExecutionMode::EarlyFragmentTests,
                        ExecutionMode::PostDepthCoverage,
                    ] {
                        assert!(modes.contains(&(mode as u32)), "{what}: {modes:?}");
                    }
                    assert_eq!(shape(words).loops, k == 1, "{what}");
                    l3(&dev, &p, &what);
                }
                Err(Error::Unsupported(u)) if !listed => {
                    assert_eq!(
                        (u.feature, u.needs),
                        (without.feature.clone(), without.needs.clone()),
                        "{what}"
                    );
                    refused += 1;
                }
                Err(Error::Unsupported(u)) => {
                    assert_ne!(u.feature, Feature::PostDepthCoverage, "{what}: {u:?}");
                }
                Err(e) => panic!("{what}: {e}"),
            }
        }
    }
    assert!(
        made.iter().all(|&n| n >= 6) && refused >= 1,
        "{made:?} {refused}"
    );
}
