//! The coordinates a device's gathers and samples read. A gather and a sample through a constexpr
//! normalized sampler are the device's sampler's on every device, at the coordinate as given: a
//! subnormal coordinate reaches the device unflushed, the border axes' included. A constexpr pixel
//! sampler's sample or gather of a 1D or 2D texture that is no array hands the device's
//! unnormalized sampler the coordinate itself (a nearest sample with an offset, its texel's centre
//! moved by the offset), with no `PixelSamplerScaling`; of an array or a 3D texture its nearest
//! sample hands its texel's centre and the rest the coordinate divided by the level-0 size, noted;
//! a cube reads it as a normalized sampler. A runtime sampler's gather reads only its word's
//! coordinates bit, and its sample also its `NearestPixelSampler` specialization. Every module
//! requires the device's sampler (`VkProperty::DeviceSampling`) and validates on every committed
//! profile.
//!
//! A cube's sample and gather hand the device the direction as the kernel computed it: no
//! instruction but a bit move computes their coordinate operand. A texture slot sampled and
//! gathered through one runtime sampler slot takes its pixel-coordinate factor once, in the
//! function's first block: one level-0 size query and one division, however many sites read it.

use crate::device::requirements::VkProperty;
use crate::library::FunctionArtifact;
use crate::pipeline::sym::PushField;
use crate::pipeline::testing::{
    compile, engine_dir, link_and_validate, llvm_assemble, llvm_assemble_text, uses, HEADER,
};

/// Bitcode of the module `body` (after the AIR header).
fn assemble(body: &str) -> Vec<u8> {
    llvm_assemble_text(&format!("{HEADER}{body}"))
}

/// AIR address mode codes.
const ZERO: u64 = 0;
const EDGE: u64 = 1;
const REPEAT: u64 = 2;
const MIRROR: u64 = 3;

/// The words of a constexpr sampler: minification and magnification `filter` (0 nearest, 1
/// linear), mip filter `mip` (0 none, 1 nearest, 2 linear), axes `s`, `t`, `r` addressed by `address`'s
/// codes, and `pixel` coordinates, with the fields Apple's compiler writes for the rest (the
/// `hlf_half_address` fixture's sampler).
fn sampler(filter: u64, mip: u64, address: [u64; 3], pixel: bool) -> u64 {
    const BASE: u64 = 0x007b_ff00_0008_0000;
    BASE | address[0]
        | address[1] << 3
        | address[2] << 6
        | filter << 9
        | filter << 11
        | mip << 13
        | u64::from(pixel) << 15
}

/// What a test kernel does with texture slot 0 at `float2` buffer 0's lane `tid`, storing the
/// `float4` to buffer 1.
#[derive(Clone, Copy, Debug)]
enum Op {
    /// `texture2d<float>::gather(s, uv, offset, component::y)`.
    Gather { offset: (i32, i32) },
    /// `texture2d_array<float>::gather(s, uv, 1, int2(0), component::x)`.
    GatherArray,
    /// `texture1d<float>::sample(s, uv.x)`.
    Sample1D,
    /// `texture2d<float>::sample(s, uv)`.
    Sample2D,
    /// `texture2d_array<float>::sample(s, uv, 1)`.
    SampleArray,
    /// `texture2d<float>::sample(s, uv, level(lod))` with a dynamic level (buffer 2).
    SampleLevel,
    /// `texture3d<float>::sample(s, float3(uv, 0.5))`.
    Sample3D,
    /// `texturecube<float>::sample(s, float3(uv, 0.5))`.
    SampleCube,
    /// `texturecube<float>::gather(s, float3(uv, 0.5), component::y)`.
    GatherCube,
}

/// A kernel performing `op` through constexpr sampler `words` (`None`: the runtime
/// `[[sampler(0)]]`).
fn kernel(op: Op, words: Option<u64>) -> String {
    kernel_of(op, words, false)
}

/// [`kernel`], its coordinate, where `flushed`, replaced in the AIR by the zero of its sign on
/// each lane whose magnitude is subnormal (integer operations on its bits, a select between them):
/// the shape a flush of the coordinate takes in the module.
fn kernel_of(op: Op, words: Option<u64>, flushed: bool) -> String {
    let s = if words.is_some() {
        "@__air_sampler_state"
    } else {
        "%s"
    };
    let (tex_ty, call, decl) = match op {
        Op::Gather { offset: (ox, oy) } => (
            "texture2d<float, sample>",
            format!("@air.gather_texture_2d.v4f32(ptr addrspace(1) %t, ptr addrspace(2) {s}, <2 x float> %uv, i1 true, <2 x i32> <i32 {ox}, i32 {oy}>, i32 1, i32 0)"),
            "@air.gather_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x float>, i1, <2 x i32>, i32, i32)",
        ),
        Op::GatherArray => (
            "texture2d_array<float, sample>",
            format!("@air.gather_texture_2d_array.v4f32(ptr addrspace(1) %t, ptr addrspace(2) {s}, <2 x float> %uv, i32 1, i1 true, <2 x i32> zeroinitializer, i32 0, i32 0)"),
            "@air.gather_texture_2d_array.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x float>, i32, i1, <2 x i32>, i32, i32)",
        ),
        Op::Sample1D => (
            "texture1d<float, sample>",
            format!("@air.sample_texture_1d.v4f32(ptr addrspace(1) %t, ptr addrspace(2) {s}, float %u, i1 false, i32 0, i1 false, float 0.0, float 0.0, i32 0)"),
            "@air.sample_texture_1d.v4f32(ptr addrspace(1), ptr addrspace(2), float, i1, i32, i1, float, float, i32)",
        ),
        Op::Sample2D => (
            "texture2d<float, sample>",
            format!("@air.sample_texture_2d.v4f32(ptr addrspace(1) %t, ptr addrspace(2) {s}, <2 x float> %uv, i1 true, <2 x i32> zeroinitializer, i1 false, float 0.0, float 0.0, i32 0)"),
            "@air.sample_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x float>, i1, <2 x i32>, i1, float, float, i32)",
        ),
        Op::SampleArray => (
            "texture2d_array<float, sample>",
            format!("@air.sample_texture_2d_array.v4f32(ptr addrspace(1) %t, ptr addrspace(2) {s}, <2 x float> %uv, i32 1, i1 true, <2 x i32> zeroinitializer, i1 false, float 0.0, float 0.0, i32 0)"),
            "@air.sample_texture_2d_array.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x float>, i32, i1, <2 x i32>, i1, float, float, i32)",
        ),
        Op::SampleLevel => (
            "texture2d<float, sample>",
            format!("@air.sample_texture_2d.v4f32(ptr addrspace(1) %t, ptr addrspace(2) {s}, <2 x float> %uv, i1 true, <2 x i32> zeroinitializer, i1 true, float %lod, float 0.0, i32 0)"),
            "@air.sample_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x float>, i1, <2 x i32>, i1, float, float, i32)",
        ),
        Op::Sample3D => (
            "texture3d<float, sample>",
            format!("@air.sample_texture_3d.v4f32(ptr addrspace(1) %t, ptr addrspace(2) {s}, <3 x float> %uvw, i1 true, <3 x i32> zeroinitializer, i1 false, float 0.0, float 0.0, i32 0)"),
            "@air.sample_texture_3d.v4f32(ptr addrspace(1), ptr addrspace(2), <3 x float>, i1, <3 x i32>, i1, float, float, i32)",
        ),
        Op::SampleCube => (
            "texturecube<float, sample>",
            format!("@air.sample_texture_cube.v4f32(ptr addrspace(1) %t, ptr addrspace(2) {s}, <3 x float> %uvw, i1 false, float 0.0, float 0.0, i32 0)"),
            "@air.sample_texture_cube.v4f32(ptr addrspace(1), ptr addrspace(2), <3 x float>, i1, float, float, i32)",
        ),
        Op::GatherCube => (
            "texturecube<float, sample>",
            format!("@air.gather_texture_cube.v4f32(ptr addrspace(1) %t, ptr addrspace(2) {s}, <3 x float> %uvw, i32 1, i32 0)"),
            "@air.gather_texture_cube.v4f32(ptr addrspace(1), ptr addrspace(2), <3 x float>, i32, i32)",
        ),
    };
    let level = matches!(op, Op::SampleLevel);
    let mut params = String::new();
    let mut mds = Vec::new();
    let mut next = 3;
    if level {
        params.push_str(", ptr addrspace(1) %lods");
        mds.push(format!("!{{i32 {next}, !\"air.buffer\", !\"air.location_index\", i32 2, i32 1, !\"air.read\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"float\", !\"air.arg_name\", !\"lods\"}}"));
        next += 1;
    }
    if words.is_none() {
        params.push_str(", ptr addrspace(2) %s");
        mds.push(format!("!{{i32 {next}, !\"air.sampler\", !\"air.location_index\", i32 0, i32 1, !\"air.arg_type_name\", !\"sampler\", !\"air.arg_name\", !\"s\"}}"));
        next += 1;
    }
    mds.push(format!("!{{i32 {next}, !\"air.thread_position_in_grid\", !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"tid\"}}"));
    let first = 7;
    let arg_mds: Vec<String> = (0..mds.len()).map(|i| format!("!{}", first + i)).collect();
    let tail: String = mds
        .iter()
        .enumerate()
        .map(|(i, m)| format!("!{} = {m}\n", first + i))
        .collect();
    let load_lod = if level {
        "  %pl = getelementptr inbounds float, ptr addrspace(1) %lods, i64 %i\n  %lod = load float, ptr addrspace(1) %pl, align 4\n"
    } else {
        ""
    };
    let (state, states, state_md) = match words {
        Some(w) => (
            format!("@__air_sampler_state = internal addrspace(2) constant [2 x i64] [i64 {w}, i64 0], align 8\n\n"),
            "!air.sampler_states = !{!6}\n",
            "!6 = !{!\"air.sampler_state\", ptr addrspace(2) @__air_sampler_state}\n",
        ),
        None => (String::new(), "", ""),
    };
    let load = match flushed {
        false => "  %uv = load <2 x float>, ptr addrspace(1) %p, align 8\n".to_owned(),
        true => [
            "  %given = load <2 x float>, ptr addrspace(1) %p, align 8",
            "  %bits = bitcast <2 x float> %given to <2 x i32>",
            "  %magnitude = and <2 x i32> %bits, <i32 2147483647, i32 2147483647>",
            "  %small = icmp ult <2 x i32> %magnitude, <i32 8388608, i32 8388608>",
            "  %sign = and <2 x i32> %bits, <i32 -2147483648, i32 -2147483648>",
            "  %kept = select <2 x i1> %small, <2 x i32> %sign, <2 x i32> %bits",
            "  %uv = bitcast <2 x i32> %kept to <2 x float>",
            "",
        ]
        .join("\n"),
    };
    format!(
        r#"{state}define void @k(ptr addrspace(1) %t, ptr addrspace(1) %c, ptr addrspace(1) %out{params}, i32 %tid) {{
  %i = zext i32 %tid to i64
  %p = getelementptr inbounds <2 x float>, ptr addrspace(1) %c, i64 %i
{load}  %u = extractelement <2 x float> %uv, i64 0
  %uvw = shufflevector <2 x float> %uv, <2 x float> <float 0.5, float 0.5>, <3 x i32> <i32 0, i32 1, i32 2>
{load_lod}  %r = call {{ <4 x float>, i8 }} {call}
  %v = extractvalue {{ <4 x float>, i8 }} %r, 0
  %q = getelementptr inbounds <4 x float>, ptr addrspace(1) %out, i64 %i
  store <4 x float> %v, ptr addrspace(1) %q, align 16
  ret void
}}

declare {{ <4 x float>, i8 }} {decl}

!air.kernel = !{{!0}}
{states}!0 = !{{ptr @k, !1, !2}}
!1 = !{{}}
!2 = !{{!3, !4, !5, {arg_mds}}}
!3 = !{{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"{tex_ty}", !"air.arg_name", !"t"}}
!4 = !{{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"float2", !"air.arg_name", !"c"}}
!5 = !{{i32 2, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4", !"air.arg_name", !"out"}}
{state_md}{tail}"#,
        arg_mds = arg_mds.join(", "),
    )
}

/// Whether compiled `a` requires the device's sampler (`VkProperty::DeviceSampling`).
fn requires_the_sampler(a: &FunctionArtifact) -> bool {
    a.requirements
        .properties
        .contains(&VkProperty::DeviceSampling)
}

/// The kernels of the selection test, each with its access's census name.
fn cases() -> Vec<(&'static str, Op, Option<u64>, &'static str)> {
    let near = |a: [u64; 3]| Some(sampler(0, 0, a, false));
    let gather = Op::Gather { offset: (0, 0) };
    vec![
        ("gather edge", gather, near([EDGE; 3]), "sampler.gather"),
        ("gather zero", gather, near([ZERO; 3]), "sampler.gather"),
        (
            "gather repeat offset",
            Op::Gather { offset: (1, -1) },
            near([REPEAT; 3]),
            "sampler.gather",
        ),
        ("gather mirror", gather, near([MIRROR; 3]), "sampler.gather"),
        (
            "gather linear sampler",
            gather,
            Some(sampler(1, 0, [EDGE; 3], false)),
            "sampler.gather",
        ),
        (
            "gather array",
            Op::GatherArray,
            near([EDGE; 3]),
            "sampler.gather",
        ),
        ("gather runtime sampler", gather, None, "sampler.gather"),
        (
            "nearest repeat 2d",
            Op::Sample2D,
            near([REPEAT; 3]),
            "sampler.sample",
        ),
        (
            "nearest mirror s, edge t",
            Op::Sample2D,
            near([MIRROR, EDGE, EDGE]),
            "sampler.sample",
        ),
        (
            "nearest repeat 1d",
            Op::Sample1D,
            near([REPEAT; 3]),
            "sampler.sample",
        ),
        (
            "nearest repeat r only 3d",
            Op::Sample3D,
            near([EDGE, EDGE, REPEAT]),
            "sampler.sample",
        ),
        (
            "nearest repeat, nearest mip filter, level 0",
            Op::Sample2D,
            Some(sampler(0, 1, [REPEAT; 3], false)),
            "sampler.sample",
        ),
        (
            "nearest edge",
            Op::Sample2D,
            near([EDGE; 3]),
            "sampler.sample",
        ),
        (
            "nearest repeat, nearest mip filter, dynamic level",
            Op::SampleLevel,
            Some(sampler(0, 1, [REPEAT; 3], false)),
            "sampler.sample",
        ),
        (
            "nearest repeat runtime sampler",
            Op::Sample2D,
            None,
            "sampler.sample",
        ),
        (
            "nearest cube",
            Op::SampleCube,
            near([EDGE; 3]),
            "sampler.sample",
        ),
        (
            "linear cube",
            Op::SampleCube,
            Some(sampler(1, 0, [EDGE; 3], false)),
            "sampler.sample",
        ),
        (
            "nearest cube runtime sampler",
            Op::SampleCube,
            None,
            "sampler.sample",
        ),
    ]
}

/// On every committed profile, each kernel's gather or sample through a normalized or runtime
/// sampler is the device's sampler's, under its census name, requires the device's sampler, and
/// validates.
#[test]
fn normalized_gathers_and_samples_are_the_device_s_sampler_s() {
    let profiles = crate::spirv::testing::committed_profiles().expect("profiles");
    for (name, op, words, census) in cases() {
        let bc = assemble(&kernel(op, words));
        for (stem, p) in &profiles {
            let what = format!("{name} on {stem}");
            let a = compile(&bc, "k", p).unwrap_or_else(|e| panic!("{what}: {e}"));
            link_and_validate(&a, p).unwrap_or_else(|e| panic!("{what}: {e}"));
            assert_eq!(uses(&a, census), 1, "{what}");
            assert!(requires_the_sampler(&a), "{what}");
        }
    }
}

/// Over an owned fixture: `unk_gather`'s five gathers of cubes (three color, two depth) and its
/// four comparison gathers (of cubes, and of a depth 2D texture and array) are the device's
/// sampler's on every committed profile that compiles it.
#[test]
fn the_fixture_cube_gathers_are_the_device_s() {
    let bc = llvm_assemble(&engine_dir().join("unk_gather.ll"));
    for (stem, p) in crate::spirv::testing::committed_profiles().expect("profiles") {
        let a = match compile(&bc, "unk_gather", &p) {
            Ok(a) => a,
            // A profile without cube arrays refuses the fixture.
            Err(e) => {
                eprintln!("{stem}: refused: {e}");
                continue;
            }
        };
        link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        assert_eq!(uses(&a, "sampler.gather"), 5, "{stem}");
        assert_eq!(uses(&a, "sampler.gather_compare"), 4, "{stem}");
        assert!(requires_the_sampler(&a), "{stem}");
    }
}

/// Whether every coordinate operand of every sample and gather in the module `words` is the
/// coordinate the kernel loaded, its bits unchanged: built from the loaded words by bit moves alone
/// (loads, bitcasts, the extraction, construction and shuffle of lanes, constants), and an array's
/// layer by its conversion to `float`. Also whether the module samples or gathers at all.
fn coordinates_pass_through(words: &[u32]) -> (bool, bool) {
    use crate::spirv_binary::{parse_bytes, Operand};
    use crate::spv::Op as O;
    use std::collections::HashMap;
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let parsed = parse_bytes(&bytes).expect("parse");
    let defs: HashMap<u32, &crate::spirv_binary::Instruction> = parsed
        .instructions
        .iter()
        .filter_map(|i| i.result_id.map(|id| (id, i)))
        .collect();
    let ids = |i: &crate::spirv_binary::Instruction| -> Vec<u32> {
        i.operands
            .iter()
            .filter_map(|o| match o {
                Operand::IdRef(w) => Some(*w),
                _ => None,
            })
            .collect()
    };
    // The value `id` is a bit move of the loaded coordinate (or a constant, or a layer).
    fn moves(
        id: u32,
        defs: &HashMap<u32, &crate::spirv_binary::Instruction>,
        ids: &dyn Fn(&crate::spirv_binary::Instruction) -> Vec<u32>,
    ) -> bool {
        let Some(i) = defs.get(&id) else {
            return false;
        };
        match i.opcode {
            // A load's operand is its pointer, not a value of the coordinate's.
            O::Load
            | O::Constant
            | O::ConstantComposite
            | O::ConstantNull
            | O::ConvertUToF
            | O::ConvertSToF => true,
            O::Bitcast
            | O::CompositeExtract
            | O::CompositeConstruct
            | O::CompositeInsert
            | O::VectorShuffle
            | O::CopyObject => ids(i).into_iter().all(|v| moves(v, defs, ids)),
            // The in-shader check's `select(inb, v, 0)` moves either value; its condition is no
            // value of the coordinate's.
            O::Select => ids(i).into_iter().skip(1).all(|v| moves(v, defs, ids)),
            _ => false,
        }
    }
    let mut sampled = false;
    let mut all = true;
    for i in &parsed.instructions {
        let coordinate = match i.opcode {
            O::ImageSampleImplicitLod
            | O::ImageSampleExplicitLod
            | O::ImageSampleDrefImplicitLod
            | O::ImageSampleDrefExplicitLod
            | O::ImageGather
            | O::ImageDrefGather => ids(i).get(1).copied(),
            _ => continue,
        };
        sampled = true;
        all &= coordinate.is_some_and(|c| moves(c, &defs, &ids));
    }
    (sampled, all)
}

/// The kernels of the subnormal test: through constexpr normalized samplers whose every axis
/// addresses through the border (clamp to zero, and to an opaque white border), nearest and linear,
/// of 1D, 2D and 3D textures and a 2D gather.
fn border_cases() -> Vec<(String, Op, u64)> {
    const OPAQUE_WHITE: u64 = 2 << 56;
    let mut out = Vec::new();
    for (op, what) in [
        (Op::Sample1D, "1d"),
        (Op::Sample2D, "2d"),
        (Op::Sample3D, "3d"),
        (Op::Gather { offset: (0, 0) }, "gather"),
    ] {
        for filter in [0, 1] {
            for (border, colour) in [(0, "zero"), (OPAQUE_WHITE, "white")] {
                let words = sampler(filter, 0, [ZERO; 3], false) | border;
                out.push((format!("border {what} {filter} {colour}"), op, words));
            }
        }
    }
    out
}

/// A subnormal coordinate reaches the device's sampler as given, on every committed profile: the
/// coordinate operand of each sample and gather through a constexpr normalized sampler whose axes
/// address through the border (where Metal's texture unit reads a subnormal as the zero of its
/// sign before the address mode decides, `PrecisionNote::DeviceSampling`) is the loaded coordinate,
/// its bits unchanged. The negative control: the same kernels with the coordinate flushed in the
/// AIR, whose modules read the coordinate's bits before the sample, are told apart.
#[test]
fn a_subnormal_coordinate_reaches_the_device_unflushed() {
    let profiles = crate::spirv::testing::committed_profiles().expect("profiles");
    for (name, op, words) in border_cases() {
        for flushed in [false, true] {
            let bc = assemble(&kernel_of(op, Some(words), flushed));
            for (stem, p) in &profiles {
                let what = format!("{name} (flushed: {flushed}) on {stem}");
                let a = compile(&bc, "k", p).unwrap_or_else(|e| panic!("{what}: {e}"));
                link_and_validate(&a, p).unwrap_or_else(|e| panic!("{what}: {e}"));
                let (sampled, through) = coordinates_pass_through(&a.module.words);
                assert!(sampled, "{what}: no sample or gather");
                assert_eq!(through, !flushed, "{what}");
                if !flushed {
                    assert!(requires_the_sampler(&a), "{what}");
                }
            }
        }
    }
}

/// Per sample, gather and level query of the module `words`, in module order: how many
/// instructions other than bit moves (those [`coordinates_pass_through`] reads as moves, and the
/// load and constants they start from) compute its coordinate operand, each counted once.
fn coordinate_work(words: &[u32]) -> Vec<usize> {
    use crate::spirv_binary::{parse_bytes, Instruction, Operand};
    use crate::spv::Op as O;
    use std::collections::{HashMap, HashSet};
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let parsed = parse_bytes(&bytes).expect("parse");
    let defs: HashMap<u32, &Instruction> = parsed
        .instructions
        .iter()
        .filter_map(|i| i.result_id.map(|id| (id, i)))
        .collect();
    let ids = |i: &Instruction| -> Vec<u32> {
        i.operands
            .iter()
            .filter_map(|o| match o {
                Operand::IdRef(w) => Some(*w),
                _ => None,
            })
            .collect()
    };
    let mut out = Vec::new();
    for i in &parsed.instructions {
        let coordinate = match i.opcode {
            O::ImageSampleImplicitLod
            | O::ImageSampleExplicitLod
            | O::ImageSampleDrefImplicitLod
            | O::ImageSampleDrefExplicitLod
            | O::ImageGather
            | O::ImageDrefGather
            | O::ImageQueryLod => ids(i).get(1).copied(),
            _ => continue,
        };
        let mut seen = HashSet::new();
        let mut open: Vec<u32> = coordinate.into_iter().collect();
        let mut work = 0;
        while let Some(id) = open.pop() {
            if !seen.insert(id) {
                continue;
            }
            let Some(d) = defs.get(&id) else {
                continue;
            };
            match d.opcode {
                // A load's operand is its pointer, not a value of the coordinate's.
                O::Load
                | O::Constant
                | O::ConstantComposite
                | O::ConstantNull
                | O::Variable
                | O::Function
                | O::FunctionParameter => continue,
                O::Bitcast
                | O::CompositeExtract
                | O::CompositeConstruct
                | O::CompositeInsert
                | O::VectorShuffle
                | O::CopyObject => {}
                _ => work += 1,
            }
            open.extend(ids(d));
        }
        out.push(work);
    }
    out
}

/// A cube's direction reaches the device's sampler as the kernel computed it, on every committed
/// profile: no instruction but a bit move ([`coordinate_work`]) computes the coordinate operand of
/// a cube's sample, through a nearest, a linear and a runtime sampler, or of its gather. The device
/// selects the face, a tie's and a zero, subnormal or huge direction's included, its own way
/// (`PrecisionNote::DeviceSampling`).
#[test]
fn a_cube_direction_reaches_the_device_as_given() {
    let near = Some(sampler(0, 0, [EDGE; 3], false));
    let cases = [
        ("nearest cube", Op::SampleCube, near),
        (
            "linear cube",
            Op::SampleCube,
            Some(sampler(1, 0, [EDGE; 3], false)),
        ),
        ("runtime sampler cube", Op::SampleCube, None),
        ("cube gather", Op::GatherCube, near),
    ];
    let profiles = crate::spirv::testing::committed_profiles().expect("profiles");
    for (name, op, words) in cases {
        let bc = assemble(&kernel(op, words));
        for (stem, p) in &profiles {
            let what = format!("{name} on {stem}");
            let a = compile(&bc, "k", p).unwrap_or_else(|e| panic!("{what}: {e}"));
            link_and_validate(&a, p).unwrap_or_else(|e| panic!("{what}: {e}"));
            assert_eq!(
                coordinate_work(&a.module.words),
                vec![0],
                "{what}: the instructions computing the direction"
            );
            assert!(requires_the_sampler(&a), "{what}");
        }
    }
}

/// A kernel that samples texture slot 0 (`texture2d<float>`) at `float2` buffer 0's lane `tid`
/// and at twice it, and gathers it there, through the runtime `[[sampler(0)]]`, storing the sum to
/// `float4` buffer 1.
fn pair_kernel() -> String {
    let sample = |at: &str| {
        format!("call {{ <4 x float>, i8 }} @air.sample_texture_2d.v4f32(ptr addrspace(1) %t, ptr addrspace(2) %s, <2 x float> {at}, i1 true, <2 x i32> zeroinitializer, i1 false, float 0.0, float 0.0, i32 0)")
    };
    format!(
        r#"define void @k(ptr addrspace(1) %t, ptr addrspace(1) %c, ptr addrspace(1) %out, ptr addrspace(2) %s, i32 %tid) {{
  %i = zext i32 %tid to i64
  %p = getelementptr inbounds <2 x float>, ptr addrspace(1) %c, i64 %i
  %uv = load <2 x float>, ptr addrspace(1) %p, align 8
  %uv2 = fmul <2 x float> %uv, <float 2.0, float 2.0>
  %r0 = {first}
  %r1 = {second}
  %r2 = call {{ <4 x float>, i8 }} @air.gather_texture_2d.v4f32(ptr addrspace(1) %t, ptr addrspace(2) %s, <2 x float> %uv, i1 true, <2 x i32> zeroinitializer, i32 1, i32 0)
  %v0 = extractvalue {{ <4 x float>, i8 }} %r0, 0
  %v1 = extractvalue {{ <4 x float>, i8 }} %r1, 0
  %v2 = extractvalue {{ <4 x float>, i8 }} %r2, 0
  %a = fadd <4 x float> %v0, %v1
  %b = fadd <4 x float> %a, %v2
  %q = getelementptr inbounds <4 x float>, ptr addrspace(1) %out, i64 %i
  store <4 x float> %b, ptr addrspace(1) %q, align 16
  ret void
}}

declare {{ <4 x float>, i8 }} @air.sample_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x float>, i1, <2 x i32>, i1, float, float, i32)
declare {{ <4 x float>, i8 }} @air.gather_texture_2d.v4f32(ptr addrspace(1), ptr addrspace(2), <2 x float>, i1, <2 x i32>, i32, i32)

!air.kernel = !{{!0}}
!0 = !{{ptr @k, !1, !2}}
!1 = !{{}}
!2 = !{{!3, !4, !5, !6, !7}}
!3 = !{{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.sample", !"air.arg_type_name", !"texture2d<float, sample>", !"air.arg_name", !"t"}}
!4 = !{{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 8, !"air.arg_type_align_size", i32 8, !"air.arg_type_name", !"float2", !"air.arg_name", !"c"}}
!5 = !{{i32 2, !"air.buffer", !"air.location_index", i32 1, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 16, !"air.arg_type_align_size", i32 16, !"air.arg_type_name", !"float4", !"air.arg_name", !"out"}}
!6 = !{{i32 3, !"air.sampler", !"air.location_index", i32 0, i32 1, !"air.arg_type_name", !"sampler", !"air.arg_name", !"s"}}
!7 = !{{i32 4, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}}
"#,
        first = sample("%uv"),
        second = sample("%uv2"),
    )
}

/// A texture slot's pixel-coordinate factor through a runtime sampler slot is made once per pair,
/// in the function's first block: a kernel that samples one pair at two coordinates and gathers it
/// at a third site holds one division on every committed profile, by the size it is pushed for the
/// slot (`PushField::TextureSize`), and no query of the image. Each site multiplies by the factor
/// (1 for a normalized sampler), so none divides.
#[test]
fn a_pairs_pixel_factor_is_made_once() {
    use crate::spirv_binary::parse_bytes;
    use crate::spv::Op as O;
    let bc = assemble(&pair_kernel());
    let profiles = crate::spirv::testing::committed_profiles().expect("profiles");
    for (stem, p) in &profiles {
        let a = compile(&bc, "k", p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        link_and_validate(&a, p).unwrap_or_else(|e| panic!("{stem}: {e}"));
        assert_eq!(uses(&a, "sampler.sample"), 2, "{stem}");
        assert_eq!(uses(&a, "sampler.gather"), 1, "{stem}");
        let bytes: Vec<u8> = a
            .module
            .words
            .iter()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let parsed = parse_bytes(&bytes).expect("parse");
        let count = |op: O| {
            parsed
                .instructions
                .iter()
                .filter(|i| i.opcode == op)
                .count()
        };
        assert_eq!(
            (count(O::ImageQuerySizeLod), count(O::FDiv)),
            (0, 1),
            "{stem}: level-0 size queries and divisions"
        );
        let sizes = (a.interface.push.fields.iter())
            .filter(|f| matches!(f.field, PushField::TextureSize(s) if s.index == 0))
            .count();
        assert_eq!(sizes, 1, "{stem}: the slot's pushed size");
    }
}

/// A nearest, clamp-to-edge pixel sampler's sample of a 2D texture is a fetch clamped by the slot's
/// pushed size, with no query of the image; an array's asks the image for its layer count and its
/// size at once, and pushes no word.
#[test]
fn a_pixel_fetch_is_clamped_by_the_pushed_size_but_an_array_s() {
    let words = Some(sampler(0, 0, [EDGE; 3], true));
    let profiles = crate::spirv::testing::committed_profiles().expect("profiles");
    for (op, want) in [(Op::Sample2D, (1, 0)), (Op::SampleArray, (0, 1))] {
        let bc = assemble(&kernel(op, words));
        for (stem, p) in &profiles {
            let a = compile(&bc, "k", p).unwrap_or_else(|e| panic!("{op:?} on {stem}: {e}"));
            let (_, words) =
                link_and_validate(&a, p).unwrap_or_else(|e| panic!("{op:?} on {stem}: {e}"));
            assert_eq!(
                super::engine_texture_size::sizes((&a, &words)),
                want,
                "{op:?} on {stem}: pushed sizes and size queries"
            );
        }
    }
}
