//! Functions lowered for a `BGR10_XR_sRGB` or `BGRA10_XR_sRGB` texture (`lower::texture::extended_unorm`): at a slot
//! (`LoweringInputs::xr_srgb_slots`), the owned fixture `fpv_swizzled_reads`'s read, sample through
//! a runtime sampler and gathers of texture slot 0; through a handle
//! (`LoweringInputs::xr_srgb_handles`), `a4_heap_sample`'s samples of an argument buffer's texture.
//! A function lowered without them holds no sRGB transfer
//! (`engine_sampler::a_float_sample_site_calls_no_srgb_transfer`), and one lowered under
//! `LoweringInputs::no_extended_slots` maps no code at a slot at all.

use crate::lower::select::LowerInputs;
use crate::pipeline::sym::{SlotClass, SlotRef, Stage};
use crate::pipeline::testing::{compile_with, engine_dir, engine_fixture, link_and_validate};
use crate::pipeline::PrecisionNote;
use crate::spirv::testing::committed_profiles;

use super::engine_sampler::{opcodes, pow_calls};
use crate::spv::Op;

/// `fpv_swizzled_reads`' texture slot.
const SLOT: SlotRef = SlotRef {
    stage: Stage::Kernel,
    class: SlotClass::Texture,
    index: 0,
};

/// Each of `fpv_swizzled_reads`' kernels of a read, a sample and a gather of its texture, lowered
/// with its slot named in `LoweringInputs::xr_srgb_slots`, validates on every committed profile and
/// takes the device's texel through the transfer: one call of the one routine that holds a `Pow`,
/// which the filter of decoded texels (`lower::sampler::xr_srgb`) has none of. Lowered without it
/// the module holds neither, and one lowered with a slot the kernel does not declare is that
/// module, word for word. Both record `PrecisionNote::SrgbTexelDecode`, whose class covers the
/// transfer and the filter, and neither `DeviceSampleLevel` (the kernel takes no derivative).
#[test]
fn a_slot_bound_to_a_bgr10_xr_srgb_texture_decodes_its_transfer() {
    let bc = engine_fixture("fpv_swizzled_reads");
    let mut named = LowerInputs::new();
    named.xr_srgb_slots.insert(SLOT);
    let mut elsewhere = LowerInputs::new();
    (elsewhere.xr_srgb_slots).insert(SlotRef { index: 5, ..SLOT });
    let mut ran = 0;
    for (stem, p) in committed_profiles().expect("profiles") {
        for entry in ["fpv_swz_read", "fpv_swz_sample", "fpv_swz_gather_x"] {
            let what = format!("{entry} on {stem}");
            let compiled = |inputs: &LowerInputs| {
                compile_with(&bc, entry, &p, inputs).unwrap_or_else(|e| panic!("{what}: {e}"))
            };
            let plain = compiled(&LowerInputs::new());
            assert_eq!(pow_calls(&plain.module.words), (0, 0), "{what}");
            let decoded = compiled(&named);
            link_and_validate(&decoded, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            assert_eq!(pow_calls(&decoded.module.words), (1, 1), "{what}");
            let level = PrecisionNote::DeviceSampleLevel;
            assert!(!decoded.precision.contains(&level), "{what}");
            for m in [&plain, &decoded] {
                let note = PrecisionNote::SrgbTexelDecode;
                assert!(m.precision.contains(&note), "{what}: {:?}", m.precision);
            }
            let unbound = compiled(&elsewhere);
            assert_eq!(plain.module.words, unbound.module.words, "{what}");
            ran += 1;
        }
    }
    assert!(ran > 0);
}

/// The number of gathers whose decoded texels are rounded before the dot product weighs them.
/// Without that rounding a white footprint can filter to one step above 1.
fn rounded_gathers(words: &[u32]) -> usize {
    use crate::spirv_binary::{parse_bytes, Operand};
    use crate::spv::Decoration;
    let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let module = parse_bytes(&bytes).expect("parse");
    let mut rounded = Vec::new();
    let mut products = Vec::new();
    let mut count = 0;
    for i in &module.instructions {
        match (i.opcode, i.result_id, i.operands.as_slice()) {
            (Op::Decorate, _, [Operand::IdRef(id), Operand::Word(d)])
                if *d == Decoration::NoContraction as u32 =>
            {
                rounded.push(*id)
            }
            (Op::FMul, Some(id), _) if rounded.contains(&id) => products.push(id),
            (Op::Dot, _, [Operand::IdRef(a), Operand::IdRef(b)])
                if products.contains(a) || products.contains(b) =>
            {
                count += 1
            }
            _ => {}
        }
    }
    count
}

/// `fpv_swz_sample`, whose sampler is bound at a slot, holds the filter its
/// `LoweringInputs::xr_srgb_state` asks: none where no bound sampler filters, one of the common state
/// that gathers its footprint, or one of any state, which loops over the texels and gathers none.
#[test]
fn a_function_holds_the_filter_its_bound_state_asks() {
    use crate::pipeline::{XrSrgbSamplers, XrSrgbState};
    let bc = engine_fixture("fpv_swizzled_reads");
    for (stem, p) in committed_profiles().expect("profiles") {
        for (channels, samplers, want) in [
            (true, XrSrgbSamplers::Unfiltered, (0, 0)),
            (true, XrSrgbSamplers::Common, (3, 0)),
            (false, XrSrgbSamplers::Common, (0, 1)),
            (true, XrSrgbSamplers::Any, (0, 1)),
        ] {
            let what = format!("{samplers:?} on {stem}");
            let mut inputs = LowerInputs::new();
            inputs.xr_srgb_slots.insert(SLOT);
            inputs.xr_srgb_state = XrSrgbState {
                channels,
                one_level: true,
                samplers,
            };
            let a = compile_with(&bc, "fpv_swz_sample", &p, &inputs)
                .unwrap_or_else(|e| panic!("{what}: {e}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            let ops = opcodes(&a.module.words);
            let count = |op: Op| ops.iter().filter(|&&o| o == op as u16).count();
            let holds = (count(Op::ImageGather), count(Op::LoopMerge));
            assert_eq!(holds, want, "{what}");
            assert_eq!(rounded_gathers(&a.module.words), want.0, "{what}");
            assert_eq!(pow_calls(&a.module.words), (1, 1), "{what}");
        }
    }
}

/// `XrSrgbState::of` of a texture's swizzle and levels and of the samplers bound: each fact of the
/// common state alone takes it from it, one sampler of several for all, and a sampler that filters
/// nothing says nothing of the others. A `BGRA10_XR_sRGB` texture is never of the common state,
/// even one whose swizzle reads alpha as 1: its fields are 16 bits wide.
#[test]
fn a_bound_state_is_common_only_where_every_filtering_sampler_is() {
    use crate::bind::state::SamplerDescriptor;
    use crate::metal::resource_word::TextureWord;
    use crate::metal::sampler::SamplerWord;
    use crate::metal::{
        PixelFormat, SamplerAddressMode as Address, SamplerMinMagFilter as Filter,
        SamplerMipFilter as Mip, TextureSwizzle, TextureSwizzleChannels,
    };
    use crate::pipeline::{XrSrgbSamplers as Samplers, XrSrgbState};
    let texture = |swizzle| {
        TextureWord::of(PixelFormat::BGR10XRSRGB, swizzle).expect("a texture of the format")
    };
    let plain = texture(TextureSwizzleChannels::DEFAULT);
    let nearest = SamplerWord::of(&SamplerDescriptor::new());
    let of = |change: &dyn Fn(&mut SamplerDescriptor)| {
        let mut d = SamplerDescriptor::new();
        d.min_filter = Filter::Linear;
        d.mag_filter = Filter::Linear;
        change(&mut d);
        SamplerWord::of(&d)
    };
    let linear = of(&|_| ());
    let state = |levels, samplers: &[SamplerWord]| {
        XrSrgbState::of([(plain, levels)], samplers.iter().copied()).samplers
    };
    assert_eq!(state(1, &[]), Samplers::Unfiltered);
    assert_eq!(state(1, &[SamplerWord(0), nearest]), Samplers::Unfiltered);
    assert_eq!(state(9, &[linear]), Samplers::Common);
    assert_eq!(state(1, &[nearest, linear, nearest]), Samplers::Common);
    let repeated = of(&|d| d.s_address_mode = Address::MirrorRepeat);
    assert_eq!(state(1, &[repeated, linear]), Samplers::Common);
    let mipped = of(&|d| d.mip_filter = Mip::Linear);
    assert_eq!(state(1, &[mipped]), Samplers::Common);
    assert_eq!(state(2, &[mipped]), Samplers::Any);
    for uncommon in [
        of(&|d| d.min_filter = Filter::Nearest),
        of(&|d| d.mag_filter = Filter::Nearest),
        of(&|d| d.t_address_mode = Address::ClampToZero),
        of(&|d| d.s_address_mode = Address::ClampToBorderColor),
    ] {
        assert_eq!(state(1, &[uncommon, linear]), Samplers::Any);
        assert_eq!(state(1, &[linear, uncommon, nearest]), Samplers::Any);
    }
    // An anisotropic sampler keeps the device's filter, whatever its filters.
    assert_eq!(
        state(1, &[of(&|d| d.max_anisotropy = 4)]),
        Samplers::Unfiltered
    );
    let green = |green| {
        texture(TextureSwizzleChannels {
            green,
            ..TextureSwizzleChannels::DEFAULT
        })
    };
    let bound = |textures: [(TextureWord, u32); 2]| {
        let s = XrSrgbState::of(textures, [linear]);
        (s.channels, s.one_level, s.samplers)
    };
    assert_eq!(
        bound([(plain, 1), (plain, 1)]),
        (true, true, Samplers::Common)
    );
    let (red, zero) = (green(TextureSwizzle::Red), green(TextureSwizzle::Zero));
    assert_eq!(
        bound([(plain, 1), (red, 1)]),
        (true, true, Samplers::Common)
    );
    assert_eq!(bound([(plain, 1), (zero, 1)]), (false, true, Samplers::Any));
    assert_eq!(
        bound([(plain, 3), (plain, 1)]),
        (true, false, Samplers::Common)
    );
    for alpha in [TextureSwizzle::Alpha, TextureSwizzle::One] {
        let swizzle = TextureSwizzleChannels {
            alpha,
            ..TextureSwizzleChannels::DEFAULT
        };
        let wide = TextureWord::of(PixelFormat::BGRA10XRSRGB, swizzle).expect("a texture of it");
        assert_eq!(bound([(plain, 1), (wide, 1)]), (false, true, Samplers::Any));
    }
}

/// `hnq_half_layer_composite` with `n` implicit-level samples of its texture slot 0 in place of its
/// one, each at a coordinate of its own, added up.
fn samples_of_slot_0(n: u32) -> Vec<u8> {
    let path = engine_dir().join("hnq_half_layer_composite.ll");
    let text = std::fs::read_to_string(path).expect("the fixture");
    let at = text.find("  %40 = tail call").expect("the sample");
    let end = at + text[at..].find('\n').expect("its end") + 1;
    let sample = &text[at..end];
    let value = "  %41 = extractvalue { <4 x half>, i8 } %40, 0\n";
    let rest = text[end..].strip_prefix(value).expect("its value");
    let mut all = format!("{}{sample}", &text[..at]);
    all += "  %sum0 = extractvalue { <4 x half>, i8 } %40, 0\n";
    for i in 1..n {
        let last = i - 1;
        let before = if i == 1 {
            "%39".to_owned()
        } else {
            format!("%at{last}")
        };
        all += &format!("  %at{i} = fadd <2 x float> {before}, %39\n");
        all += &sample
            .replace("%40 =", &format!("%s{i} ="))
            .replace("<2 x float> %39", &format!("<2 x float> %at{i}"));
        all += &format!("  %v{i} = extractvalue {{ <4 x half>, i8 }} %s{i}, 0\n");
        all += &format!("  %sum{i} = fadd <4 x half> %sum{last}, %v{i}\n");
    }
    all += &format!("  %41 = fadd <4 x half> %sum{}, zeroinitializer\n", n - 1);
    metal2vulkan_devtools::llvm_assemble_text(&(all + rest))
}

/// A fragment function of `n` implicit-level samples of one texture slot through a runtime sampler,
/// lowered for `BGR10_XR_sRGB` at it on every committed profile: up to `xr_srgb::MOST_SITES`
/// samples each filters decoded texels, by the one routine they share, and the function records its
/// notes; past it none does, the notes go, and each sample takes the device's filter of the codes
/// through the transfer.
#[test]
fn a_function_past_the_cap_keeps_the_devices_filter_at_every_sample() {
    use crate::lower::sampler::xr_srgb::MOST_SITES;
    let mut inputs = LowerInputs::new();
    inputs.xr_srgb_slots.insert(SlotRef {
        stage: Stage::Fragment,
        ..SLOT
    });
    for n in [1, 2, MOST_SITES, MOST_SITES + 1, 2 * MOST_SITES] {
        let bc = samples_of_slot_0(n);
        for (stem, p) in committed_profiles().expect("profiles") {
            let what = format!("{n} samples on {stem}");
            let compiled = |inputs: &LowerInputs| {
                compile_with(&bc, "hnq_half_layer_composite", &p, inputs)
                    .unwrap_or_else(|e| panic!("{what}: {e}"))
            };
            let (plain, a) = (compiled(&LowerInputs::new()), compiled(&inputs));
            let filters = n <= MOST_SITES;
            let level = PrecisionNote::DeviceSampleLevel;
            assert_eq!(a.precision.contains(&level), filters, "{what}");
            let loops = |words: &[u32]| {
                let ops = opcodes(words);
                ops.iter().filter(|&&o| o == Op::LoopMerge as u16).count()
            };
            let more = loops(&a.module.words) > loops(&plain.module.words);
            assert_eq!(more, filters, "{what}");
            assert!(
                a.precision.contains(&PrecisionNote::SrgbTexelDecode),
                "{what}"
            );
            assert_eq!(pow_calls(&a.module.words), (n as usize, 1), "{what}");
        }
    }
}

/// `a4_heap_sample`, which samples an argument buffer's `float` texture, lowered under
/// `LoweringInputs::xr_srgb_handles` validates and takes each sample through the transfer, alone
/// and with `LoweringInputs::chroma_handles` and `LoweringInputs::two_plane_handles`, on every
/// committed profile that compiles it, those with room for the second-plane array alone under the
/// last; lowered under any of those two without it, it holds none;
/// `fpv_swz_read`, which reaches no texture through a handle, lowers under it to the module it
/// lowers to without it, word for word.
#[test]
fn xr_srgb_handles_decode_only_a_function_that_reaches_textures_through_handles() {
    let (heap, slots) = (
        engine_fixture("a4_heap_sample"),
        engine_fixture("fpv_swizzled_reads"),
    );
    let mut ran = [0; 4];
    for (stem, p) in committed_profiles().expect("profiles") {
        for (bits, ran) in ran.iter_mut().enumerate() {
            let mut without = LowerInputs::new();
            without.chroma_handles = bits & 1 != 0;
            without.two_plane_handles = bits & 2 != 0;
            let mut with = without.clone();
            with.xr_srgb_handles = true;
            let what = format!("a4_heap_sample on {stem}, combination {bits}");
            if let Ok(plain) = compile_with(&heap, "a4_heap_sample", &p, &without) {
                assert!(plain.interface.handle_float_images, "{what}");
                assert_eq!(pow_calls(&plain.module.words), (0, 0), "{what}");
                let decoded = compile_with(&heap, "a4_heap_sample", &p, &with)
                    .unwrap_or_else(|e| panic!("{what}: {e}"));
                let (calls, pows) = pow_calls(&decoded.module.words);
                assert!(calls > 0 && pows == 1, "{what}: ({calls}, {pows})");
                if !with.two_plane_handles || p.second_planes() {
                    link_and_validate(&decoded, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
                    *ran += 1;
                }
            }
            let what = format!("fpv_swz_read on {stem}, combination {bits}");
            let compiled = |inputs: &LowerInputs| {
                compile_with(&slots, "fpv_swz_read", &p, inputs)
                    .unwrap_or_else(|e| panic!("{what}: {e}"))
            };
            let (plain, under) = (compiled(&without), compiled(&with));
            assert_eq!(plain.module.words, under.module.words, "{what}");
        }
    }
    assert!(ran.iter().all(|&n| n > 0), "{ran:?}");
}

/// Each of `fpv_swizzled_reads`' kernels of a read, a sample and a gather of its texture, lowered
/// under `LoweringInputs::no_extended_slots`, validates on every committed profile and holds no
/// map of an extended-range texture's codes, whose value alone multiplies by the `f32` nearest
/// `1 / 510`'s high part; lowered with its slot also in `LoweringInputs::xr_srgb_slots` it is the
/// module of that slot's name alone, and `a4_heap_sample`, which reaches its texture through a
/// handle, the module it is without the input, word for word. Under
/// `LoweringInputs::no_extended_handles` that one validates and holds no map either, still says it
/// may reach such a texture (`StageInterface::handle_float_images`), and under
/// `LoweringInputs::xr_srgb_handles` too is the module of that input alone.
#[test]
fn no_extended_textures_drops_the_map_at_unnamed_slots_and_handles_alone() {
    /// The literal word of the map's first product, `extended_unorm`'s `KH`.
    const STEP: u32 = 0x3b00_8000;
    let (bc, heap) = (
        engine_fixture("fpv_swizzled_reads"),
        engine_fixture("a4_heap_sample"),
    );
    let with = |inputs: &LowerInputs| {
        let mut uncoded = inputs.clone();
        uncoded.no_extended_slots = true;
        uncoded
    };
    let (any, mut named) = (LowerInputs::new(), LowerInputs::new());
    named.xr_srgb_slots.insert(SLOT);
    let (mut ran, mut handles) = (0, 0);
    for (stem, p) in committed_profiles().expect("profiles") {
        for entry in ["fpv_swz_read", "fpv_swz_sample", "fpv_swz_gather_x"] {
            let what = format!("{entry} on {stem}");
            let compiled = |inputs: &LowerInputs| {
                compile_with(&bc, entry, &p, inputs).unwrap_or_else(|e| panic!("{what}: {e}"))
            };
            let mapped = compiled(&any);
            assert!(mapped.module.words.contains(&STEP), "{what}");
            let bare = compiled(&with(&any));
            link_and_validate(&bare, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            assert!(!bare.module.words.contains(&STEP), "{what}");
            assert!(
                bare.module.words.len() < mapped.module.words.len(),
                "{what}"
            );
            assert_eq!(
                compiled(&named).module.words,
                compiled(&with(&named)).module.words,
                "{what}"
            );
            ran += 1;
        }
        if let Ok(mapped) = compile_with(&heap, "a4_heap_sample", &p, &any) {
            let under = compile_with(&heap, "a4_heap_sample", &p, &with(&any))
                .unwrap_or_else(|e| panic!("a4_heap_sample on {stem}: {e}"));
            assert_eq!(
                mapped.module.words, under.module.words,
                "a4_heap_sample on {stem}"
            );
            let what = format!("a4_heap_sample on {stem}");
            let compiled = |none: bool, srgb: bool| {
                let mut inputs = any.clone();
                (inputs.no_extended_handles, inputs.xr_srgb_handles) = (none, srgb);
                compile_with(&heap, "a4_heap_sample", &p, &inputs)
                    .unwrap_or_else(|e| panic!("{what}: {e}"))
            };
            let bare = compiled(true, false);
            link_and_validate(&bare, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
            assert!(mapped.module.words.contains(&STEP), "{what}");
            assert!(!bare.module.words.contains(&STEP), "{what}");
            assert!(bare.interface.handle_float_images, "{what}");
            assert_eq!(
                compiled(true, true).module.words,
                compiled(false, true).module.words,
                "{what}"
            );
            handles += 1;
        }
    }
    assert!(ran > 0 && handles > 0, "{ran} {handles}");
}
