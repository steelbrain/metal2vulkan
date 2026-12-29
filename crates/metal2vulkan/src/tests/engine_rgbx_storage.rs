//! RGBX textures at storage slots (`metal::format::x_channel`): under a slot's choice with
//! `x_channel`, the function reads every texel with alpha 1 and writes green into the fourth
//! channel, Metal's X field, as plain Metal reads and stores the RGBX formats (an M4 under macOS
//! 27.0.1).
//!
//! On the CPU interpreter, each kernel runs under the choice without the conversion and with it,
//! on the same image and values, for `float`, `half`, `uint` and `int` texels and the class a
//! held RGBA twin takes (`Identity`, a half-float twin's too): a `read_write` read
//! is the plain read with alpha 1, in bounds and past the texture (whose alpha Metal reads 1
//! too); a write, `access::write` or `read_write`, stores the plain write's texel with its fourth
//! lane the green lane's bits, after the class's conversion. An sRGB twin's `SrgbEncode`, and an
//! `_sRGB` format's at any storage slot, reads and writes its codes by the MSL transfer through
//! the device's `Pow`, with and without the RGBX conversion (the interpreter models no `Pow`, so
//! those modules are checked by their instructions and notes). An `RGB9E5Float` texture's `SharedExponentBits`
//! writes Metal's truncated shared-exponent word through its `R32_UINT` alias and reads it exactly.

use crate::lower::select::LowerInputs;
use crate::pipeline::sym::Stage;
use crate::pipeline::sym::{SlotClass, SlotRef};
use crate::pipeline::testing::{link_and_validate, llvm_assemble_text, HEADER};
use crate::spirv::testing::committed_profiles;

pub(super) const SLOT: SlotRef = SlotRef {
    stage: Stage::Kernel,
    class: SlotClass::Texture,
    index: 0,
};

/// A texel type of the kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Texel {
    Float,
    Half,
    Uint,
}

impl Texel {
    /// The AIR vector, the intrinsic suffix, the Metal type, its vector's name and its size.
    fn air(self) -> (&'static str, &'static str, &'static str, &'static str, u32) {
        match self {
            Texel::Float => ("<4 x float>", "v4f32", "float", "float4", 16),
            Texel::Half => ("<4 x half>", "v4f16", "half", "half4", 8),
            Texel::Uint => ("<4 x i32>", "u.v4i32", "uint", "uint4", 16),
        }
    }
}

/// Bitcode of the module `body` (after the AIR header).
pub(super) fn assemble(body: &str) -> Vec<u8> {
    llvm_assemble_text(&format!("{HEADER}{body}"))
}

/// A kernel reading `read_write` texture slot 0 at its thread's texel moved `dx` texels right,
/// storing the texel to `out[gid.x]` (buffer 0).
pub(super) fn read_kernel(texel: Texel, dx: u32) -> String {
    let (vec4, suffix, ty, out_ty, size) = texel.air();
    format!(
        r#"define void @k(ptr addrspace(1) %t, ptr addrspace(1) %out, <2 x i32> %gid) {{
  %x = extractelement <2 x i32> %gid, i64 0
  %i = zext i32 %x to i64
  %rx = add i32 %x, {dx}
  %at = insertelement <2 x i32> %gid, i32 %rx, i64 0
  %rs = call ptr addrspace(2) @air.get_read_sampler()
  %r = call {{ {vec4}, i8 }} @air.read_texture_2d.{suffix}(ptr addrspace(1) %t, ptr addrspace(2) %rs, <2 x i32> %at, <2 x i32> zeroinitializer, i32 0, i32 3)
  %v = extractvalue {{ {vec4}, i8 }} %r, 0
  %q = getelementptr inbounds {vec4}, ptr addrspace(1) %out, i64 %i
  store {vec4} %v, ptr addrspace(1) %q, align {size}
  ret void
}}

declare ptr addrspace(2) @air.get_read_sampler()
declare {{ {vec4}, i8 }} @air.read_texture_2d.{suffix}(ptr addrspace(1), ptr addrspace(2), <2 x i32>, <2 x i32>, i32, i32)

!air.kernel = !{{!0}}
!0 = !{{ptr @k, !1, !2}}
!1 = !{{}}
!2 = !{{!3, !4, !5}}
!3 = !{{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.arg_type_name", !"texture2d<{ty}, read_write>", !"air.arg_name", !"t"}}
!4 = !{{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 {size}, !"air.arg_type_align_size", i32 {size}, !"air.arg_type_name", !"{out_ty}", !"air.arg_name", !"out"}}
!5 = !{{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint2", !"air.arg_name", !"gid"}}
"#
    )
}

/// A kernel writing `value[gid.x]` (buffer 0) to texture slot 0 (`access` `write` or
/// `read_write`) at its thread's texel.
pub(super) fn write_kernel(texel: Texel, access: &str) -> String {
    let (vec4, suffix, ty, out_ty, size) = texel.air();
    let code = if access == "write" { 2 } else { 3 };
    format!(
        r#"define void @k(ptr addrspace(1) %t, ptr addrspace(2) %value, <2 x i32> %gid) {{
  %x = extractelement <2 x i32> %gid, i64 0
  %i = zext i32 %x to i64
  %q = getelementptr inbounds {vec4}, ptr addrspace(2) %value, i64 %i
  %v = load {vec4}, ptr addrspace(2) %q, align {size}
  call void @air.write_texture_2d.{suffix}(ptr addrspace(1) %t, <2 x i32> %gid, {vec4} %v, i32 0, i32 {code})
  ret void
}}

declare void @air.write_texture_2d.{suffix}(ptr addrspace(1), <2 x i32>, {vec4}, i32, i32)

!air.kernel = !{{!0}}
!0 = !{{ptr @k, !1, !2}}
!1 = !{{}}
!2 = !{{!3, !4, !5}}
!3 = !{{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"air.{access}", !"air.arg_type_name", !"texture2d<{ty}, {access}>", !"air.arg_name", !"t"}}
!4 = !{{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 2, !"air.arg_type_size", i32 {size}, !"air.arg_type_align_size", i32 {size}, !"air.arg_type_name", !"{out_ty}", !"air.arg_name", !"value"}}
!5 = !{{i32 2, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint2", !"air.arg_name", !"gid"}}
"#
    )
}

/// The lowering inputs holding texture slot 0 as an `RGBA8Unorm_sRGB` texture's UNORM twin on
/// profile `p` (its storage choice, `metal::format::storage_image_choice`, class `SrgbEncode`), as
/// the runtime gives them.
fn srgb_twin(p: &crate::device::DeviceProfile) -> LowerInputs {
    let choice =
        crate::metal::format::storage_image_choice(crate::metal::PixelFormat::RGBA8UnormSRGB, p)
            .expect("an sRGB storage choice");
    assert_eq!(choice.class, crate::pipeline::StorageImageClass::SrgbEncode);
    let mut inputs = LowerInputs::new();
    inputs.storage_images.insert(SLOT, choice);
    inputs
}

/// A `read_write` read of an 8-bit sRGB texture's codes through its UNORM twin ([`srgb_twin`])
/// decodes the codes the view reads by the MSL transfer through
/// the device's `Pow`, declaring no Metal table, and records `PrecisionNote::SrgbTexelDecode`
/// (Metal decodes each code through its twelve-bit table), `float` and `half`, on every committed
/// profile; each module validates.
#[test]
fn an_srgb_storage_read_takes_the_devices_transfer() {
    use crate::pipeline::PrecisionNote;
    let mut ran = 0;
    for texel in [Texel::Float, Texel::Half] {
        let what = format!("{texel:?}");
        let bc = assemble(&read_kernel(texel, 0));
        for (stem, p) in committed_profiles().expect("profiles") {
            let what = format!("{what} on {stem}");
            let a = crate::pipeline::testing::compile_with(&bc, "k", &p, &srgb_twin(&p))
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            let words = &a.module.words;
            assert!(super::engine_srgb_decode::takes_pow(words), "{what}");
            assert!(!super::engine_fragment::holds_srgb_table(words), "{what}");
            assert!(
                a.precision.contains(&PrecisionNote::SrgbTexelDecode),
                "{what}"
            );
            ran += 1;
        }
    }
    assert!(ran > 0);
}

/// A write of an 8-bit sRGB texture through its UNORM twin ([`srgb_twin`]),
/// `access::write` and `read_write`, of `float` and of `half` texels, encodes each color channel by
/// the MSL transfer through the device's `Pow` and `PackUnorm4x8` (`pack::pack`'s
/// `unorm4x8_srgb`), declaring no Metal table, and records `PrecisionNote::DevicePackConversion`
/// (Metal encodes through its twelve-bit table), on every committed profile; each module
/// validates.
#[test]
fn an_srgb_storage_write_takes_the_devices_conversion() {
    use crate::pipeline::PrecisionNote;
    let mut ran = 0;
    for texel in [Texel::Float, Texel::Half] {
        for access in ["write", "read_write"] {
            let what = format!("{texel:?} {access}");
            let bc = assemble(&write_kernel(texel, access));
            for (stem, p) in committed_profiles().expect("profiles") {
                let what = format!("{what} on {stem}");
                let a = crate::pipeline::testing::compile_with(&bc, "k", &p, &srgb_twin(&p))
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
                let words = &a.module.words;
                assert!(super::engine_srgb_decode::takes_pow(words), "{what}");
                assert!(!super::engine_fragment::holds_srgb_table(words), "{what}");
                assert!(
                    a.precision.contains(&PrecisionNote::DevicePackConversion),
                    "{what}"
                );
                ran += 1;
            }
        }
    }
    assert!(ran > 0);
}

/// A write of a 4:4:4 texture held as its two planes (`StorageImageClass::Planes`), of `float` and
/// of `half` texels, stores through two elements of the run its `PushField::TextureLevelBase`
/// names: the codes themselves for `RGB8_444_2P`, and for `YCBCR8_444_2P` and its `_sRGB` twin the
/// steps' codes, of either range. Each records `PrecisionNote::DeviceColorConversion`, no NaN's note among them, on
/// every committed profile the identity domains derive, and validates. A `read_write` slot under
/// the choice, whose texels no one element holds, and an integer one are not representable.
#[test]
fn a_write_of_two_planes_stores_through_both_elements_of_its_run() {
    use crate::metal::format::{plane_store_choice, YCbCrMatrix, YCbCrRange};
    use crate::metal::PixelFormat;
    use crate::pipeline::sym::PushField;
    use crate::pipeline::PrecisionNote;
    let writes = |words: &[u32]| {
        let mut at = 5;
        let mut writes = 0;
        while at < words.len() {
            writes += u32::from(words[at] & 0xffff == crate::spv::Op::ImageWrite as u32);
            at += (words[at] >> 16) as usize;
        }
        writes
    };
    let converted = |range| (PixelFormat::YCBCR84442P, (range, YCbCrMatrix::Bt709));
    let mut ran = 0;
    for (pf, conversion) in [
        (
            PixelFormat::RGB84442P,
            (YCbCrRange::Full, YCbCrMatrix::Bt601),
        ),
        converted(YCbCrRange::Video),
        converted(YCbCrRange::Full),
        (
            PixelFormat::YCBCR84442PSRGB,
            (YCbCrRange::Video, YCbCrMatrix::Bt601),
        ),
    ] {
        let choice = plane_store_choice(pf, conversion).expect("a 4:4:4 format's choice");
        let mut inputs = LowerInputs::new();
        inputs.storage_images.insert(SLOT, choice);
        for (texel, access) in [
            (Texel::Float, "write"),
            (Texel::Half, "write"),
            (Texel::Float, "read_write"),
            (Texel::Uint, "write"),
        ] {
            let body = match access {
                "write" => write_kernel(texel, access),
                _ => read_kernel(texel, 0),
            };
            let bc = assemble(&body);
            for (stem, p) in super::engine_word_phases::identity_profiles() {
                let what = format!("{pf:?} {conversion:?} {texel:?} {access} on {stem}");
                let compiled = crate::pipeline::testing::compile_with(&bc, "k", &p, &inputs);
                if access != "write" || texel == Texel::Uint {
                    match compiled {
                        Err(crate::error::Error::Unsupported(u)) => assert_eq!(
                            u.needs,
                            crate::error::Needs::NotRepresentable,
                            "{what}: {u}"
                        ),
                        other => panic!("{what}: {:?}", other.map(|_| ())),
                    }
                    continue;
                }
                let a = compiled.unwrap_or_else(|e| panic!("{what}: {e}"));
                link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
                assert!(
                    (a.interface.push.fields.iter())
                        .any(|f| matches!(f.field, PushField::TextureLevelBase(_))),
                    "{what}: the run"
                );
                assert_eq!(writes(&a.module.words), 2, "{what}: one write a plane");
                let notes = &a.precision;
                assert!(
                    notes.contains(&PrecisionNote::DeviceColorConversion),
                    "{what}"
                );
                assert!(!notes.contains(&PrecisionNote::DeviceNanEncoding), "{what}");
                ran += 1;
            }
        }
    }
    assert!(ran > 0);
    for pf in [
        PixelFormat::YCBCR84202P,
        PixelFormat::RGB84202P,
        PixelFormat::YCBCR84202PSRGB,
        PixelFormat::R8Unorm,
    ] {
        let conversion = (YCbCrRange::Full, YCbCrMatrix::Bt601);
        assert_eq!(plane_store_choice(pf, conversion), None, "{pf:?}");
    }
}

/// Under the identity domains, an `access::write` slot of an 8-bit sRGB texture held through its
/// UNORM twin ([`srgb_twin`]) writes through the twin's view in the run of the storage array its
/// `PushField::TextureLevelBase` names (`lower::texture::slot::aliased`), encoding each color
/// channel by the MSL transfer through the device's `Pow`, with no Metal table, and records
/// `PrecisionNote::DevicePackConversion`, `float` and `half`, on every committed profile the
/// identity domains derive; each module validates. The same kernel without the input keeps its
/// own key and module, with no `Pow` and no run; an integer slot under the choice is refused as
/// not representable, as for any converting class.
#[test]
fn an_srgb_twin_write_under_the_identity_domains_encodes() {
    use crate::pipeline::sym::PushField;
    use crate::pipeline::PrecisionNote;
    let mut ran = 0;
    for texel in [Texel::Float, Texel::Half, Texel::Uint] {
        let what = format!("{texel:?}");
        let bc = assemble(&write_kernel(texel, "write"));
        for (stem, p) in super::engine_word_phases::identity_profiles() {
            let what = format!("{what} on {stem}");
            let compiled =
                |inputs: &LowerInputs| crate::pipeline::testing::compile_with(&bc, "k", &p, inputs);
            let plain = compiled(&LowerInputs::new()).unwrap_or_else(|e| panic!("{what}: {e}"));
            let srgb = srgb_twin(&p);
            if texel == Texel::Uint {
                match compiled(&srgb) {
                    Err(crate::error::Error::Unsupported(u)) => assert_eq!(
                        u.needs,
                        crate::error::Needs::NotRepresentable,
                        "{what}: {u}"
                    ),
                    other => panic!("{what}: {:?}", other.map(|_| ())),
                }
                continue;
            }
            let a = compiled(&srgb).unwrap_or_else(|e| panic!("{what}: {e}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            assert_ne!(a.key, plain.key, "{what}");
            let [run, plain_run] = [&a, &plain].map(|a| {
                (a.interface.push.fields.iter())
                    .any(|f| matches!(f.field, PushField::TextureLevelBase(_)))
            });
            assert!(run && !plain_run, "{what}: the run");
            let words = &plain.module.words;
            assert!(!super::engine_srgb_decode::takes_pow(words), "{what}");
            let note = PrecisionNote::DevicePackConversion;
            let words = &a.module.words;
            assert!(super::engine_srgb_decode::takes_pow(words), "{what}");
            assert!(!super::engine_fragment::holds_srgb_table(words), "{what}");
            assert!(a.precision.contains(&note), "{what}");
            ran += 1;
        }
    }
    assert!(ran > 0);
}
