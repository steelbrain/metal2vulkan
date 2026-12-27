//! Texture buffers held as words (`metal::format::texel_buffer_form`).
//!
//! Under the identity domains a texture buffer of a colour format the device does not hold
//! directly as a uniform texel buffer, a storage texel buffer and a storage texel buffer written
//! without a format, and, for one made both to be read and to be written, read without a format,
//! is a view of its bytes as `R32_UINT`. Its
//! resource ID's word carries, on every device, its format's code wherever the format has a word
//! layout, its texels per word, whether a texel is two words, and the texels its last word holds
//! past its width, and whether it was made both to be read and to be written
//! (`resource_word::TextureWord::of_texture_buffer`); the module takes the codes its device holds
//! as words for each usage from its profile (`metal::format::texel_buffer_word_codes`), and
//! declares nothing of this where there are none. A texture-buffer slot's read, write and width
//! query test the code, and where the two usages' codes differ the usage bit, against those
//! ([`Words`]), under the stage's `SpecKey::TexelBufferWords` ([`gate`]):
//! where that is false, as it is by default, the test and every arm of the words are dead code at
//! pipeline creation and each access is the texture's own view's alone. Where the device does
//! not hold the code as words the access is the texture's own view's, as it is for every other
//! texture buffer; elsewhere a read or write calls
//! one of the module's routines ([`Routine`]), defined once and kept out of line (`DontInline`),
//! which takes the texel's word from the view's element and converts it by the code, its cases
//! the profile's codes alone. The width is the view's words times the
//! texels per word, halved where a texel is two words, less the padding. The routine tests the
//! texel against that width itself: a read outside it is Metal's out-of-bounds texel (zero, alpha
//! 1 for a format without alpha, bit 12 of the word), a write outside it is dropped, as Metal
//! drops it, the padding of the last word included.
//!
//! A read through a sampler (MSL 4.1) is addressed by its sampler's state against the words'
//! width, as the own view's read is against its size (`emit::through::buffer_index`), and where it
//! reads the border it hands back its format's border texel, from its code ([`border_texels`]):
//! a texture buffer of a word layout carries its fields in its word's border texels, so a slot's
//! read through a sampler of its own view takes its format's from its code too. A read that
//! observes its residency is the words' too, its status 0, Metal's for a texture that is not
//! sparse, as a texture buffer never is. A read of an sRGB texture's codes and a write of fewer
//! than four lanes are not built for the words, and a texture buffer held as words has no own view
//! to take them: on a profile that holds some format so, the compile refuses such an access
//! (`Feature::Format`, not implemented). MSL reaches neither: the AIR front end takes a colour
//! texture's write of four lanes alone, and an sRGB texture's codes are never a texture buffer's
//! (`srgb_texels`).
//!
//! A read converts each channel as Metal reads it: a normalized code `c` of `n` bits to
//! `c / (2^n - 1)` correctly rounded ([`unorm_values`]: the code's repeating binary expansion,
//! normalized to 32 significant bits with a sticky bit, converted once), a signed one to
//! `max(c / (2^(n-1) - 1), -1)`, a half or small float exactly (a NaN as `0x7fc00000`, Metal's),
//! `RGB9E5Float` exactly, an integer as it is (sign-extended). An 8-bit sRGB colour channel is
//! its code's value decoded by the MSL transfer through the device's division and `Pow`
//! (`PrecisionNote::SrgbTexelDecode`), and an extended-range texel by
//! `extended_range::decode` (`PrecisionNote::DevicePackConversion`).
//!
//! A write converts as Metal writes a kernel's texel: a normalized channel's value clamped (a NaN
//! 0) times `2^n - 1` (`2^(n-1) - 1` signed), the exact product rounded to nearest even; a half or
//! small float rounded toward zero, a finite value past the largest to the largest, an infinity
//! kept, a NaN to the quiet NaN (`color_write::small_float`); `RGB9E5Float` as `emit::rgb9e5_word`;
//! an integer saturated to its channel. A fragment function's write in a pipeline of
//! `textureWriteRoundingMode` 2 rounds a half or small float to nearest even instead (a
//! half-float's finite value past the largest to the infinity, an `RG11B10Float` one's held at the
//! largest) and an `RGB9E5Float` word's mantissas half up, as Metal's texture buffer does. An 8-bit
//! sRGB colour channel is encoded by the MSL transfer through the device's `Pow` and
//! `PackUnorm4x8`, and an extended-range texel by `extended_range::encode_by_transfer` (both
//! `PrecisionNote::DevicePackConversion`).
//!
//! A texel of four or eight bytes is written with plain stores of its words. A texel of one or two
//! bytes shares its word with its neighbours: the write clears its bits with an atomic AND and
//! sets them with an atomic OR, both relaxed at `Device` scope, so a write by another invocation
//! to a neighbour in the same word, in the same dispatch or not, keeps its bits, as Metal keeps a
//! texel's neighbours. Two writes to the same texel that race, or a read that races a write of it,
//! are a data race in Metal, whose result Metal does not define; here such a read may see the
//! texel's bits cleared between the two atomics, and racing writes may leave the OR of both
//! texels.

use std::collections::{BTreeMap, BTreeSet};

use crate::air::intrinsics::ImageDim;
use crate::error::Error;
use crate::lower::arith::legal::{FloatFmt, Form, Held};
use crate::lower::emit::EmitCx;
use crate::lower::select::SelectCx;
use crate::memory::leaf::Coherence;
use crate::metal::format::{
    texel_buffer_word_codes, texel_words, ExtendedRange, FieldKind, TexelField, TexelWords,
    WordCodes, WordLayout, WORD_FORMATS,
};
use crate::metal::resource_word::TextureWord;
use crate::pipeline::artifact::PrecisionNote;
use crate::pipeline::lower_inputs::{ChannelWrite, StorageImageClass};
use crate::spirv::builder::constructs::{ArmEnd, ArmFn, Merged};
use crate::spirv::builder::{FunctionBuilder, ModuleBuilder};
use crate::spirv::error::BResult;
use crate::spirv::ids::{FuncId, GlobalId, TypeId, Value as SValue};
use crate::spirv::ir::{
    AtomicOp, BinOp, ConstBits, Constant, ConvOp, Dim, GlslOp, ImageOperands, ImageQuery,
    ImageUsage, MemAccess, Scope, Semantics, Type as SType, UnOp,
};

use super::emit::through;
use super::{ImageDecl, ImageRef, QueryKind, TexelClass, TexelConv, TextureStrategy};

/// The census name of the routines' words, once per module and routine.
pub const CENSUS_NAME: &str = "texture.words.routine";

/// A routine's words, at most: the prologue (the element's size, the width, the word's or two
/// words' access), each format's conversion, and the out-of-bounds texel or the stores.
pub const ROUTINE_WORDS: u64 = 256 + WORD_FORMATS.len() as u64 * 160;

/// The words a site adds to its access's own: the code's test, the branch and its merge, the
/// call, and a read's held conversion or a width's arithmetic.
pub const SITE_WORDS: u32 = 64;

/// The words a read through a sampler adds to its site past its sampler's state and addressing,
/// which the site takes again: the view's size, the width, and the border texels by code.
pub const THROUGH_WORDS: u32 = 128;

/// A routine of the module's texture buffers held as words. `nonuniform`: its element index may
/// differ between invocations (an argument buffer's texture), so it indexes the array
/// `NonUniform`. `coherent`: its accesses are a device-coherent texture buffer's under the Vulkan
/// memory model (`Read::coherent`), whose words it reads and writes coherent at `Device` scope.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Routine {
    /// A read of a texture buffer of numeric class `class` (`Float`, `Sint` or `Uint`), through
    /// the storage texel-buffer array where `storage`, else the uniform one: the texel as a `vec4`
    /// of `f32` (`Float`) or of `u32` (an integer class, signed ones in two's complement).
    Read {
        class: TexelClass,
        storage: bool,
        nonuniform: bool,
        coherent: bool,
    },
    /// A write of a texture buffer of numeric class `class`, of a `vec4` of `f32` or `u32`.
    Write {
        class: TexelClass,
        nonuniform: bool,
        coherent: bool,
    },
}

/// The texture buffers held as words a function reaches.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WordsPlan {
    /// The routines its accesses call.
    pub routines: BTreeSet<Routine>,
    /// An access reaches the uniform texel-buffer array's `R32_UINT` elements.
    pub uniform: bool,
    /// An access reaches the storage texel-buffer array's `R32_UINT` elements.
    pub storage: bool,
    /// An access is of an argument buffer's texture buffer, whose handle then carries its word's
    /// low bits ([`HANDLE_WORD`]).
    pub heap: bool,
    /// The codes the profile holds as words, by usage: bit `c` for code `c`
    /// (`metal::format::texel_buffer_word_codes`).
    pub codes: WordCodes,
    /// Its writes round as Metal's mode 2 does (`Write::half_up`: a fragment function's, in a
    /// pipeline of `textureWriteRoundingMode` 2): a half-float or `RG11B10Float` channel to nearest
    /// even and an `RGB9E5Float` word's mantissas half up (`write_texel`), else toward zero.
    pub half_up: bool,
}

/// The formats of `codes` ([`WordsPlan::codes`]) with their word layouts.
fn held(codes: u64) -> impl Iterator<Item = TexelWords> {
    WORD_FORMATS
        .iter()
        .filter_map(|&pf| texel_words(pf))
        .filter(move |w| codes >> w.code & 1 == 1)
}

/// Under the identity domains, where a function reaches an argument buffer's texture buffer held as
/// words ([`WordsPlan::heap`]) or reads an argument buffer's texture through a sampler
/// (`AccessPlan::heap_border`, whose border texels `TextureWord::BORDER_TEXELS` are), each
/// texture handle carries the low 14 bits of its resource ID's
/// word (`TextureWord::TEXEL_BUFFER_FIELDS`, the out-of-bounds alpha and
/// `TextureWord::TEXEL_BUFFER_LAYOUT`) from bit
/// [`HANDLE_WORD_SHIFT`], above its element (below `pipeline::link::IDENTITY_TEXTURES`, 16 bits) and
/// below `memory::handles::HANDLE_ALPHA_ONE`; every heap access then masks its handle to the
/// element (`emit::heap_element_index`).
pub(crate) const HANDLE_WORD: u32 = 0x3fff;

/// The lowest bit of a handle's [`HANDLE_WORD`] field.
pub(crate) const HANDLE_WORD_SHIFT: u32 = 16;

const _: () = assert!(crate::pipeline::link::IDENTITY_TEXTURES <= 1 << HANDLE_WORD_SHIFT);
const _: () =
    assert!((HANDLE_WORD << HANDLE_WORD_SHIFT) & crate::memory::handles::HANDLE_ALPHA_ONE == 0);
const _: () = assert!(
    (TextureWord::TEXEL_BUFFER_FIELDS
        | TextureWord::OUT_OF_BOUNDS_ALPHA_ONE
        | TextureWord::TEXEL_BUFFER_LAYOUT)
        & !HANDLE_WORD
        == 0
);
const _: () = assert!(TextureWord::BORDER_TEXELS & !HANDLE_WORD == 0);

/// The module-scope objects of [`WordsPlan`].
#[derive(Clone, Debug, Default)]
pub struct WordsDecl {
    /// The uniform texel-buffer array of unsigned integer elements.
    pub uniform: Option<GlobalId>,
    /// The storage texel-buffer array of `R32Uint` elements.
    pub storage: Option<GlobalId>,
    /// Each routine.
    pub routines: BTreeMap<Routine, FuncId>,
}

/// A texture buffer's read, write or width query under the identity domains, of a slot or an
/// argument buffer's texture: where the texture's word names a format held as words, the
/// routine's access ([`Routine`], `None` for the width), else `native`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Words {
    /// The texture.
    pub image: ImageRef,
    /// The texture's element is in the storage arrays (a `write` or `read_write` slot, a storage
    /// heap group).
    pub storage: bool,
    /// The routine a read or write calls.
    pub routine: Option<Routine>,
    /// The access through the texture's own view.
    pub native: TextureStrategy,
}

impl Words {
    /// The words a read through a sampler adds to its site ([`THROUGH_WORDS`] and the sampler's
    /// own addressing again).
    pub(super) fn through_words(&self) -> u32 {
        match &self.native {
            TextureStrategy::Read(r) => r.through.map_or(0, |t| t.words() + THROUGH_WORDS),
            _ => 0,
        }
    }

    /// The census name.
    pub(super) fn name(&self) -> &'static str {
        match self.native {
            TextureStrategy::Read(_) => "texture.read.words",
            TextureStrategy::Write(_) => "texture.write.words",
            _ => "texture.query.words",
        }
    }
}

/// Strategy `s` of texture operation of shape `dim` on `image`, of numeric class `class` where it
/// has a texel: under the identity domains, a texture buffer's read, write and width query, of a
/// slot or an argument buffer's texture, become [`Words`], with the routine and arrays they reach
/// planned, the device-scope atomics a write may take, and the precision notes of the conversions
/// a `float` access may take; but a read or write the routines do not build is refused, since a
/// texture buffer held as words has no own view to take it (module docs). Any other strategy is
/// `s`.
pub(super) fn wrap(
    cx: &mut SelectCx<'_>,
    (image, dim): (ImageRef, ImageDim),
    class: Option<TexelClass>,
    s: TextureStrategy,
) -> Result<TextureStrategy, Error> {
    if dim != ImageDim::Buffer {
        return Ok(s);
    }
    let codes = texel_buffer_word_codes(cx.profile);
    if codes.any() == 0 {
        return Ok(s);
    }
    let (storage, _) = super::image_access(cx, image)?;
    let nonuniform = image.heap();
    let class = class.filter(|c| *c != TexelClass::Uint64);
    let routine = match (&s, class) {
        (TextureStrategy::Read(r), Some(class)) => Some(Routine::Read {
            class,
            storage,
            nonuniform,
            coherent: r.coherent == Some(Coherence::Device),
        }),
        (TextureStrategy::Write(w), Some(class)) => {
            if w.texel.lanes != 4 {
                return Err(not_built());
            }
            Some(Routine::Write {
                class,
                nonuniform,
                coherent: w.coherent == Some(Coherence::Device),
            })
        }
        (
            TextureStrategy::Query(super::QueryOp {
                kind: QueryKind::Size { component: 0 },
                level: None,
                ..
            }),
            _,
        ) => None,
        _ => return Ok(s),
    };
    let half_up = matches!(&s, TextureStrategy::Write(w) if w.half_up);
    let plan = &mut cx.families.texture.words;
    plan.half_up |= half_up;
    match storage {
        true => plan.storage = true,
        false => plan.uniform = true,
    }
    plan.heap |= nonuniform;
    plan.codes = codes;
    // The conversions the routine's cases take: an 8-bit sRGB colour's and an extended-range
    // texel's are the device's.
    let srgb = held(codes.any()).any(|w| match w.layout {
        WordLayout::Fields { fields, .. } => fields.iter().flatten().any(|f| f.srgb),
        _ => false,
    });
    let extended = held(codes.any()).any(|w| matches!(w.layout, WordLayout::Extended(_)));
    if let Some(r) = routine {
        plan.routines.insert(r);
        match r {
            Routine::Read {
                class: TexelClass::Float,
                ..
            } => {
                if srgb {
                    cx.precision.insert(PrecisionNote::SrgbTexelDecode);
                }
                if extended {
                    cx.precision.insert(PrecisionNote::DevicePackConversion);
                }
            }
            Routine::Write { class, .. } => {
                // A texel of one or two bytes is written by two device-scope atomics.
                crate::lower::sync::memory_model::note_device_scope(cx);
                if class == TexelClass::Float && (srgb || extended) {
                    cx.precision.insert(PrecisionNote::DevicePackConversion);
                }
            }
            Routine::Read { .. } => {}
        }
    }
    Ok(TextureStrategy::Words(Box::new(Words {
        image,
        storage,
        routine,
        native: s,
    })))
}

/// The refusal of a texture buffer's access the words do not build ([`wrap`]).
fn not_built() -> Error {
    crate::error::Unsupported::not_implemented(crate::error::Feature::Format).into()
}

/// The declaration of a texel-buffer array of unsigned integer elements: the uniform one, or the
/// storage one of `R32Uint` (`storage`).
fn array_decl(storage: bool) -> ImageDecl {
    ImageDecl {
        dim: Dim::Buffer,
        arrayed: false,
        multisampled: false,
        depth: false,
        usage: match storage {
            true => ImageUsage::Storage,
            false => ImageUsage::Sampled,
        },
        format: match storage {
            true => crate::spv::ImageFormat::R32ui,
            false => crate::spv::ImageFormat::Unknown,
        },
        texel: TexelClass::Uint,
        cube_as_array: false,
        class: StorageImageClass::Identity,
        level_views: None,
        extended: None,
        x_channel: false,
        swizzle: None,
    }
}

/// Declare `plan`'s arrays (each once among the module's heap classes, `heap`) and define its
/// routines. `coherence` and `volatile` are the storage accesses' memory operands.
pub(super) fn declare(
    mb: &mut ModuleBuilder,
    plan: &WordsPlan,
    heap: &mut BTreeMap<crate::pipeline::sym::ImageHandleClass, GlobalId>,
    array: &mut dyn FnMut(
        &mut ModuleBuilder,
        crate::pipeline::sym::ImageHandleClass,
        ImageDecl,
    ) -> BResult<GlobalId>,
    (coherence, volatile): (Coherence, bool),
) -> BResult<WordsDecl> {
    let mut d = WordsDecl::default();
    for (storage, wanted) in [(false, plan.uniform), (true, plan.storage)] {
        if !wanted {
            continue;
        }
        let decl = array_decl(storage);
        let Some(class) = super::slot::identity_class(&decl) else {
            continue;
        };
        let g = match heap.get(&class) {
            Some(g) => *g,
            None => {
                let g = array(mb, class, decl)?;
                // The storage array serves the words alone: no texture atomic goes through it,
                // for its class would be declared by now. Whether a texture buffer is held as
                // words is its own word's to say ([`held_test`]), the same for its reads and its
                // writes, so the formatless array of the class never reaches an element this one
                // does.
                if storage {
                    mb.apart(g);
                }
                heap.insert(class, g);
                g
            }
        };
        match storage {
            true => d.storage = Some(g),
            false => d.uniform = Some(g),
        }
    }
    // A device-coherent texture buffer's routine makes its words available and visible at
    // `Device` scope (`Routine`'s `coherent`, only under the Vulkan model).
    let device = |coherent: bool| match coherent {
        true => Coherence::Device,
        false => coherence,
    };
    for &r in &plan.routines {
        let f = match r {
            Routine::Read {
                class,
                storage,
                nonuniform,
                coherent,
            } => {
                let g = match storage {
                    true => d.storage,
                    false => d.uniform,
                };
                let Some(g) = g else { continue };
                let array = Array {
                    global: g,
                    storage,
                    nonuniform,
                };
                let memory = (device(coherent), volatile);
                define_read(mb, (class, plan.codes.any()), array, memory)?
            }
            Routine::Write {
                class,
                nonuniform,
                coherent,
            } => {
                let Some(g) = d.storage else { continue };
                let array = Array {
                    global: g,
                    storage: true,
                    nonuniform,
                };
                define_write(
                    mb,
                    (class, plan.codes.any(), plan.half_up),
                    array,
                    (device(coherent), volatile),
                )?
            }
        };
        d.routines.insert(r, f);
    }
    Ok(d)
}

/// The texture's element and word: a slot's from its resource ID, an argument buffer's from its
/// handle ([`HANDLE_WORD`]).
pub(super) fn element_word(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    image: ImageRef,
) -> BResult<(SValue, SValue)> {
    match image {
        ImageRef::Slot(index) => super::emit::identity_id(cx, fb, index),
        ImageRef::Heap { handle, .. } => {
            let h = crate::lower::access::handle::heap_value(cx, fb, handle)?;
            let mask = fb.u32_value(crate::pipeline::link::IDENTITY_TEXTURES - 1)?;
            let element = fb.binary(BinOp::BitwiseAnd, h, mask)?;
            let shift = fb.u32_value(HANDLE_WORD_SHIFT)?;
            let word = fb.binary(BinOp::ShiftRightLogical, h, shift)?;
            let bits = fb.u32_value(HANDLE_WORD)?;
            let word = fb.binary(BinOp::BitwiseAnd, word, bits)?;
            Ok((element, word))
        }
    }
}

/// The site of [`Words`] `w`: the routine's access where the texture's word names a format held
/// as words, else `w.native`'s.
pub(super) fn emit(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    w: &Words,
) -> BResult<Option<SValue>> {
    let (element, word) = element_word(cx, fb, w.image)?;
    let test = held_test(fb, word, cx.plan.families.texture.words.codes)?;
    let gate = gate(cx, fb)?;
    let held = fb.binary(BinOp::LogicalAnd, gate, test)?;
    let routine = match w.routine {
        Some(r) => match cx.decl.families.texture.words.routines.get(&r) {
            Some(f) => Some(*f),
            None => return Err(cx.fail("a texture buffer's word routine is not defined")),
        },
        None => None,
    };
    let native = &w.native;
    let other: ArmFn<'_, EmitCx<'_>> = Box::new(move |fb, cx| {
        let v = super::emit::value(cx, fb, native, None)?;
        Ok(ArmEnd::FallThrough(v.into_iter().collect()))
    });
    let array = match w.storage {
        true => cx.decl.families.texture.words.storage,
        false => cx.decl.families.texture.words.uniform,
    };
    let nonuniform = w.image.heap();
    let words: ArmFn<'_, EmitCx<'_>> = match (native, routine) {
        (TextureStrategy::Read(r), Some(f)) => Box::new(move |fb, cx| {
            // A read through a sampler: its index addressed by the sampler's state against the
            // words' width, and the border texel its format's, from its code.
            let (x, border) = match r.through {
                None => (cx.operand(fb, r.at.plane)?, None),
                Some(t) => {
                    let Some(array) = array else {
                        return Err(cx.fail("a texture buffer's word array is not declared"));
                    };
                    let state = through::state(cx, fb, t.sampler)?;
                    let size = view_size(fb, (array, nonuniform), element)?;
                    let width = width(fb, word, size)?;
                    let (x, out) = through::buffer_index(cx, fb, r, &state, width)?;
                    (x, out.map(|out| (state, out)))
                }
            };
            let Some(v) = fb.call(f, &[element, word, x])? else {
                return Err(cx.fail("a word read without a texel"));
            };
            let entry = match r.by_entry {
                true => Some(super::swizzles::entry(cx, fb, r.image)?),
                false => None,
            };
            let v = match (r.texel.lanes, entry) {
                (1, _) => fb.composite_extract(v, &[0])?,
                (_, Some(entry)) => super::swizzles::applied(fb, v, entry)?,
                (_, None) => v,
            };
            let held = match r.texel.conv {
                TexelConv::F32 | TexelConv::F16 => TexelClass::Float,
                _ => TexelClass::Uint,
            };
            let v = super::emit::held_texel(fb, held, r.texel, v)?;
            let v = match border {
                Some((state, out)) => {
                    let bits = border_texels(fb, word)?;
                    let border = through::border_texel(cx, fb, (bits, entry), &state, v)?;
                    fb.select(out, border, v)?
                }
                None => v,
            };
            let v = super::emit::with_word(cx, fb, &r.result, v)?;
            Ok(ArmEnd::FallThrough(vec![v]))
        }),
        (TextureStrategy::Write(wr), Some(f)) => Box::new(move |fb, cx| {
            let v = cx.operand(fb, wr.value)?;
            let v = match wr.texel.conv {
                // A 16-bit integer held zero-extended, sign-extended for a signed texture.
                TexelConv::I16 { signed: true } => {
                    let sixteen = ku4(fb, [16; 4])?;
                    let up = fb.binary(BinOp::ShiftLeftLogical, v, sixteen)?;
                    let iv = ivec4(fb)?;
                    let s = fb.convert(ConvOp::Bitcast, up, iv)?;
                    let s = fb.binary(BinOp::ShiftRightArithmetic, s, sixteen)?;
                    let uv = uvec4(fb)?;
                    fb.convert(ConvOp::Bitcast, s, uv)?
                }
                _ => v,
            };
            let x = cx.operand(fb, wr.at.plane)?;
            fb.call(f, &[element, word, x, v])?;
            Ok(ArmEnd::FallThrough(Vec::new()))
        }),
        (TextureStrategy::Query(_), None) => {
            let Some(array) = array else {
                return Err(cx.fail("a texture buffer's word array is not declared"));
            };
            Box::new(move |fb, _| {
                let size = view_size(fb, (array, nonuniform), element)?;
                let v = width(fb, word, size)?;
                Ok(ArmEnd::FallThrough(vec![v]))
            })
        }
        _ => return Err(cx.fail("a texture buffer's word access of another form")),
    };
    let Merged(m) = fb.if_(cx, held, words, Some(other))?;
    Ok(m.first().copied())
}

/// The words of element `element` of texel-buffer array `array` (indexed `NonUniform` where
/// `nonuniform`): its view's size.
fn view_size(
    fb: &mut FunctionBuilder<'_>,
    (array, nonuniform): (GlobalId, bool),
    element: SValue,
) -> BResult<SValue> {
    let base = fb.module().global_value(array)?;
    let p = match nonuniform {
        true => fb.access_chain_non_uniform(base, element)?,
        false => fb.access_chain(base, &[element])?,
    };
    let img = fb.load(p, MemAccess::default())?;
    fb.query(ImageQuery::Size, img)
}

/// The stage's `SpecKey::TexelBufferWords`, a `bool` fixed at pipeline creation (false by
/// default), which gates each site's test and the word bits a handle carries: where it is false
/// they are dead code, and each access is its texture's own view's alone.
pub(crate) fn gate(cx: &EmitCx<'_>, fb: &mut FunctionBuilder<'_>) -> BResult<SValue> {
    let ty = fb.module().ty(SType::Bool)?;
    let key = crate::pipeline::sym::SpecKey::TexelBufferWords {
        stage: cx.plan.stage,
        handles: cx.plan.families.texture.words.heap,
    };
    let c = fb.module().spec(key, ty, ConstBits(0))?;
    fb.module().const_value(c)
}

/// Whether word `word` (`u32`) names a format held as words ([`WordsPlan::codes`]): a texture
/// buffer's word of a word layout (`TextureWord::TEXEL_BUFFER_LAYOUT`, which every other word
/// clears, its bits 2-7 then a border texel's) whose code is held as words for its usage. Where
/// the profile holds the same codes for either usage the word's usage bit
/// (`TextureWord::TEXEL_BUFFER_READ_WRITE`) is not read: the code's bit of those codes, or
/// nothing besides the layout where they are every format's. Else the code's bit of those held
/// for a texture buffer made to be read or written alone, or the usage bit and the code's bit of
/// those held only for one made both to be read and to be written.
fn held_test(fb: &mut FunctionBuilder<'_>, word: SValue, codes: WordCodes) -> BResult<SValue> {
    let every = held(u64::MAX).fold(0u64, |all, w| all | 1 << w.code);
    let layout = layout_test(fb, word)?;
    if codes.alone == codes.read_write && codes.alone == every {
        return Ok(layout);
    }
    let code = code_of(fb, word)?;
    let mut bit = code_in(fb, code, codes.alone)?;
    let read_write_alone = codes.read_write & !codes.alone;
    if read_write_alone != 0 {
        let flag = fb.u32_value(TextureWord::TEXEL_BUFFER_READ_WRITE)?;
        let flag = fb.binary(BinOp::BitwiseAnd, word, flag)?;
        let zero = fb.u32_value(0)?;
        let made = fb.binary(BinOp::INotEqual, flag, zero)?;
        let moved = code_in(fb, code, read_write_alone)?;
        let moved = fb.binary(BinOp::LogicalAnd, made, moved)?;
        bit = fb.binary(BinOp::LogicalOr, bit, moved)?;
    }
    fb.binary(BinOp::LogicalAnd, layout, bit)
}

/// Whether word `word` (`u32`) is a texture buffer's of a word layout
/// (`TextureWord::TEXEL_BUFFER_LAYOUT`).
fn layout_test(fb: &mut FunctionBuilder<'_>, word: SValue) -> BResult<SValue> {
    let flag = fb.u32_value(TextureWord::TEXEL_BUFFER_LAYOUT)?;
    let flag = fb.binary(BinOp::BitwiseAnd, word, flag)?;
    let zero = fb.u32_value(0)?;
    fb.binary(BinOp::INotEqual, flag, zero)
}

/// The code field of word `word` (`u32`, `TextureWord::TEXEL_BUFFER_WORDS`), 0 to 63.
fn code_of(fb: &mut FunctionBuilder<'_>, word: SValue) -> BResult<SValue> {
    let shift = fb.u32_value(TextureWord::TEXEL_BUFFER_CODE_SHIFT)?;
    let code = fb.binary(BinOp::ShiftRightLogical, word, shift)?;
    let field = fb.u32_value(63)?;
    fb.binary(BinOp::BitwiseAnd, code, field)
}

/// Whether bit `code` (`u32`, 0 to 63) of `mask` is set: of its low half below 32, of its high
/// half from 32.
fn code_in(fb: &mut FunctionBuilder<'_>, code: SValue, mask: u64) -> BResult<SValue> {
    let thirty_two = fb.u32_value(32)?;
    let low = fb.binary(BinOp::ULessThan, code, thirty_two)?;
    let lo = fb.u32_value(mask as u32)?;
    let hi = fb.u32_value((mask >> 32) as u32)?;
    let half = fb.select(low, lo, hi)?;
    let place = fb.u32_value(31)?;
    let at = fb.binary(BinOp::BitwiseAnd, code, place)?;
    let bit = fb.binary(BinOp::ShiftRightLogical, half, at)?;
    let one = fb.u32_value(1)?;
    let bit = fb.binary(BinOp::BitwiseAnd, bit, one)?;
    let zero = fb.u32_value(0)?;
    fb.binary(BinOp::INotEqual, bit, zero)
}

/// The border texels each word layout's format has under each channel's own swizzle
/// (`metal::sampler::border_texels`), in the layout of `TextureWord::BORDER_TEXELS`, with the
/// codes of the formats that have them (bit `c` for code `c`): one entry a value, the value most
/// codes have last.
fn border_groups() -> Vec<(u32, u64)> {
    let mut groups: BTreeMap<u32, u64> = BTreeMap::new();
    for &pf in WORD_FORMATS.iter() {
        let (Some(w), Some(bits)) = (
            texel_words(pf),
            crate::metal::sampler::border_texels(pf, crate::metal::TextureSwizzleChannels::DEFAULT),
        ) else {
            continue;
        };
        *groups.entry(bits).or_default() |= 1 << w.code;
    }
    let mut groups: Vec<(u32, u64)> = groups.into_iter().collect();
    groups.sort_by_key(|&(bits, codes)| (codes.count_ones(), std::cmp::Reverse(bits)));
    groups
}

/// The border texels (`TextureWord::BORDER_TEXELS`' layout) of the format whose code word `word`
/// (`u32`) of a texture buffer of a word layout carries in their place
/// (`TextureWord::TEXEL_BUFFER_LAYOUT`): that format's ([`border_groups`]), chosen by the code
/// among the few values the word layouts' formats take.
pub(super) fn border_texels(fb: &mut FunctionBuilder<'_>, word: SValue) -> BResult<SValue> {
    let groups = border_groups();
    let Some((&(most, _), rest)) = groups.split_last() else {
        return fb.u32_value(0);
    };
    let code = code_of(fb, word)?;
    let mut bits = fb.u32_value(most)?;
    for &(value, codes) in rest {
        let is = code_in(fb, code, codes)?;
        let value = fb.u32_value(value)?;
        bits = fb.select(is, value, bits)?;
    }
    Ok(bits)
}

/// Where a texture buffer slot's word holds a word layout's fields
/// (`TextureWord::TEXEL_BUFFER_LAYOUT`), its format's border texels from its code
/// ([`border_texels`]), else `bits`, the word's own border texels.
pub(super) fn slot_border_texels(
    fb: &mut FunctionBuilder<'_>,
    word: SValue,
    bits: SValue,
) -> BResult<SValue> {
    let coded = border_texels(fb, word)?;
    let layout = layout_test(fb, word)?;
    fb.select(layout, coded, bits)
}

/// The fields of word `word` (`u32`) a routine reads.
struct Fields {
    /// The base-2 logarithm of the texels per word.
    log: SValue,
    /// 1 where a texel is two words, else 0.
    wide: SValue,
    /// The format's code.
    code: SValue,
}

fn fields(fb: &mut FunctionBuilder<'_>, word: SValue) -> BResult<Fields> {
    let field = |fb: &mut FunctionBuilder<'_>, shift: u32, mask: u32| -> BResult<SValue> {
        let s = fb.u32_value(shift)?;
        let x = fb.binary(BinOp::ShiftRightLogical, word, s)?;
        let m = fb.u32_value(mask)?;
        fb.binary(BinOp::BitwiseAnd, x, m)
    };
    Ok(Fields {
        log: field(fb, TextureWord::TEXEL_BUFFER_PACKING_SHIFT, 3)?,
        wide: field(fb, TextureWord::TEXEL_BUFFER_WIDE.trailing_zeros(), 1)?,
        code: field(fb, TextureWord::TEXEL_BUFFER_CODE_SHIFT, 63)?,
    })
}

/// The width of a texture buffer held as words whose view has `size` words, of word `word`:
/// `((size << log) >> wide) - padding`.
fn width(fb: &mut FunctionBuilder<'_>, word: SValue, size: SValue) -> BResult<SValue> {
    let f = fields(fb, word)?;
    let texels = fb.binary(BinOp::ShiftLeftLogical, size, f.log)?;
    let texels = fb.binary(BinOp::ShiftRightLogical, texels, f.wide)?;
    let pad_mask = fb.u32_value(TextureWord::TEXEL_BUFFER_PADDING)?;
    let pad = fb.binary(BinOp::BitwiseAnd, word, pad_mask)?;
    fb.binary(BinOp::ISub, texels, pad)
}

/// The prologue a routine shares: the element's image and its pointer, the width test, and the
/// word (and second word) the texel at `x` lies in, clamped into the view.
struct Prologue {
    ptr: SValue,
    img: SValue,
    inb: SValue,
    /// The index of the texel's (first) word.
    at: SValue,
    fields: Fields,
}

/// A routine's array: its variable, whether it is the storage one, and whether the routine
/// indexes it `NonUniform`.
#[derive(Clone, Copy)]
struct Array {
    global: GlobalId,
    storage: bool,
    nonuniform: bool,
}

fn prologue(
    fb: &mut FunctionBuilder<'_>,
    array: Array,
    (element, word, x): (SValue, SValue, SValue),
) -> BResult<Prologue> {
    let base = fb.module().global_value(array.global)?;
    let ptr = match array.nonuniform {
        true => fb.access_chain_non_uniform(base, element)?,
        false => fb.access_chain(base, &[element])?,
    };
    let img = fb.load(ptr, MemAccess::default())?;
    let size = fb.query(ImageQuery::Size, img)?;
    let w = width(fb, word, size)?;
    let inb = fb.binary(BinOp::ULessThan, x, w)?;
    let f = fields(fb, word)?;
    let at = fb.binary(BinOp::ShiftRightLogical, x, f.log)?;
    let at = fb.binary(BinOp::ShiftLeftLogical, at, f.wide)?;
    Ok(Prologue {
        ptr,
        img,
        inb,
        at,
        fields: f,
    })
}

/// The four-lane vector a texel of `class` is held in.
fn texel_type(mb: &mut ModuleBuilder, class: TexelClass) -> BResult<TypeId> {
    let elem = match class {
        TexelClass::Float => mb.f32_ty()?,
        _ => mb.uint_ty(32)?,
    };
    mb.ty(SType::Vector { elem, len: 4 })
}

/// Define the read routine of `class` through `array`, a case for each format of `codes`.
fn define_read(
    mb: &mut ModuleBuilder,
    (class, codes): (TexelClass, u64),
    array: Array,
    (coherence, volatile): (Coherence, bool),
) -> BResult<FuncId> {
    let u = mb.uint_ty(32)?;
    let ret = texel_type(mb, class)?;
    let mut fb = mb.kept_routine(ret)?;
    let element = fb.param(u)?;
    let word = fb.param(u)?;
    let x = fb.param(u)?;
    let p = prologue(&mut fb, array, (element, word, x))?;
    let mem = coherence.texel(&mut fb)?.with_volatile(volatile);
    // The texel's words, each index clamped into the view so the access stays inside it (a nil
    // element is the null descriptor, which reads zero).
    let size = fb.query(ImageQuery::Size, p.img)?;
    let one = fb.u32_value(1)?;
    let some = fb.glsl(GlslOp::UMax, &[size, one])?;
    let last = fb.binary(BinOp::ISub, some, one)?;
    let next = fb.binary(BinOp::IAdd, p.at, p.fields.wide)?;
    let word_at = |fb: &mut FunctionBuilder<'_>, at: SValue| -> BResult<SValue> {
        let at = fb.glsl(GlslOp::UMin, &[at, last])?;
        let texel = match array.storage {
            true => fb.read(p.img, at, &ImageOperands::default(), mem)?,
            false => fb.fetch(p.img, at, &ImageOperands::default())?,
        };
        fb.composite_extract(texel, &[0])
    };
    let lo = word_at(&mut fb, p.at)?;
    let hi = word_at(&mut fb, next)?;
    // A narrow texel's bits: the word shifted right by its place, `sub · (32 >> log)`.
    let per = fb.binary(BinOp::ShiftLeftLogical, one, p.fields.log)?;
    let sub_mask = fb.binary(BinOp::ISub, per, one)?;
    let sub = fb.binary(BinOp::BitwiseAnd, x, sub_mask)?;
    let five = fb.u32_value(5)?;
    let place_log = fb.binary(BinOp::ISub, five, p.fields.log)?;
    let place = fb.binary(BinOp::ShiftLeftLogical, sub, place_log)?;
    let t = fb.binary(BinOp::ShiftRightLogical, lo, place)?;
    let mut cases: Vec<(Vec<u32>, ArmFn<'_, ()>)> = Vec::new();
    for w in held(codes) {
        if layout_class(w.layout) != Some(class) {
            continue;
        }
        let layout = w.layout;
        cases.push((
            vec![w.code],
            Box::new(move |fb, _| {
                let v = read_texel(fb, class, layout, (t, hi))?;
                Ok(ArmEnd::FallThrough(vec![v]))
            }),
        ));
    }
    let zero = match class {
        TexelClass::Float => kf4(&mut fb, [0.0; 4])?,
        _ => ku4(&mut fb, [0; 4])?,
    };
    let default: ArmFn<'_, ()> = Box::new(move |_, _| Ok(ArmEnd::FallThrough(vec![zero])));
    let Merged(m) = fb.switch_(&mut (), p.fields.code, cases, default)?;
    let texel = m.first().copied().unwrap_or(zero);
    // Metal's out-of-bounds texel: zero, alpha 1 for a format without alpha.
    let alpha_bit = fb.u32_value(TextureWord::OUT_OF_BOUNDS_ALPHA_ONE)?;
    let alpha = fb.binary(BinOp::BitwiseAnd, word, alpha_bit)?;
    let none = fb.u32_value(0)?;
    let one_alpha = fb.binary(BinOp::INotEqual, alpha, none)?;
    let (oob_zero, oob_one) = match class {
        TexelClass::Float => (zero, kf4(&mut fb, [0.0, 0.0, 0.0, 1.0])?),
        _ => (zero, ku4(&mut fb, [0, 0, 0, 1])?),
    };
    let oob = fb.select(one_alpha, oob_one, oob_zero)?;
    let v = fb.select(p.inb, texel, oob)?;
    fb.ret(Some(v))?;
    fb.finish()
}

/// Define the write routine of `class` through storage array `array`, a case for each format of
/// `codes`.
fn define_write(
    mb: &mut ModuleBuilder,
    (class, codes, half_up): (TexelClass, u64, bool),
    array: Array,
    (coherence, volatile): (Coherence, bool),
) -> BResult<FuncId> {
    let u = mb.uint_ty(32)?;
    let value = texel_type(mb, class)?;
    let void = mb.ty(SType::Void)?;
    let mut fb = mb.kept_routine(void)?;
    let element = fb.param(u)?;
    let word = fb.param(u)?;
    let x = fb.param(u)?;
    let v = fb.param(value)?;
    let p = prologue(&mut fb, array, (element, word, x))?;
    let mem = coherence.texel(&mut fb)?.with_volatile(volatile);
    let mut cases: Vec<(Vec<u32>, ArmFn<'_, ()>)> = Vec::new();
    for w in held(codes) {
        if layout_class(w.layout) != Some(class) {
            continue;
        }
        let layout = w.layout;
        cases.push((
            vec![w.code],
            Box::new(move |fb, _| {
                let (lo, hi) = write_texel(fb, (layout, half_up), v)?;
                Ok(ArmEnd::FallThrough(vec![lo, hi]))
            }),
        ));
    }
    let zero = fb.u32_value(0)?;
    let default: ArmFn<'_, ()> = Box::new(move |_, _| Ok(ArmEnd::FallThrough(vec![zero, zero])));
    let Merged(m) = fb.switch_(&mut (), p.fields.code, cases, default)?;
    let (lo, hi) = match m[..] {
        [lo, hi] => (lo, hi),
        _ => (zero, zero),
    };
    let Fields { log, wide, .. } = p.fields;
    let (ptr, img, at) = (p.ptr, p.img, p.at);
    let store: ArmFn<'_, ()> = Box::new(move |fb, _| {
        let whole = fb.binary(BinOp::IEqual, log, zero)?;
        // A texel of four or eight bytes: its words stored (a four-byte one's twice, at the same
        // word, so the store needs no branch on its width).
        let words: ArmFn<'_, ()> = Box::new(move |fb, _| {
            let uv = uvec4(fb)?;
            let first = fb.composite_construct(uv, &[lo, lo, lo, lo])?;
            fb.write(img, at, first, &ImageOperands::default(), mem)?;
            let two = fb.binary(BinOp::INotEqual, wide, zero)?;
            let second = fb.select(two, hi, lo)?;
            let second = fb.composite_construct(uv, &[second, second, second, second])?;
            let next = fb.binary(BinOp::IAdd, at, wide)?;
            fb.write(img, next, second, &ImageOperands::default(), mem)?;
            Ok(ArmEnd::FallThrough(Vec::new()))
        });
        // A texel of one or two bytes: its bits cleared and set in its word by two atomics.
        let bits: ArmFn<'_, ()> = Box::new(move |fb, _| {
            let one = fb.u32_value(1)?;
            let per = fb.binary(BinOp::ShiftLeftLogical, one, log)?;
            let sub_mask = fb.binary(BinOp::ISub, per, one)?;
            let sub = fb.binary(BinOp::BitwiseAnd, x, sub_mask)?;
            let five = fb.u32_value(5)?;
            let place_log = fb.binary(BinOp::ISub, five, log)?;
            let place = fb.binary(BinOp::ShiftLeftLogical, sub, place_log)?;
            // The texel's bits, `0xffffffff >> (32 - (32 >> log))`, at its place.
            let thirty_two = fb.u32_value(32)?;
            let bits = fb.binary(BinOp::ShiftRightLogical, thirty_two, log)?;
            let unused = fb.binary(BinOp::ISub, thirty_two, bits)?;
            let all = fb.u32_value(u32::MAX)?;
            let mask = fb.binary(BinOp::ShiftRightLogical, all, unused)?;
            let mask = fb.binary(BinOp::ShiftLeftLogical, mask, place)?;
            let keep = fb.unary(UnOp::Not, mask)?;
            let set = fb.binary(BinOp::ShiftLeftLogical, lo, place)?;
            let set = fb.binary(BinOp::BitwiseAnd, set, mask)?;
            let sample = fb.u32_value(0)?;
            let texel = fb.image_texel_pointer(ptr, at, sample)?;
            let sem = Semantics {
                volatile,
                ..Semantics::RELAXED
            };
            fb.atomic(AtomicOp::And, texel, Scope::Device, sem, keep)?;
            fb.atomic(AtomicOp::Or, texel, Scope::Device, sem, set)?;
            Ok(ArmEnd::FallThrough(Vec::new()))
        });
        fb.if_(&mut (), whole, words, Some(bits))?;
        Ok(ArmEnd::FallThrough(Vec::new()))
    });
    fb.if_(&mut (), p.inb, store, None)?;
    fb.ret(None)?;
    fb.finish()
}

/// The numeric class whose texture buffers hold `layout`'s formats.
fn layout_class(layout: WordLayout) -> Option<TexelClass> {
    Some(match layout {
        WordLayout::Fields { kind, .. } => match kind {
            FieldKind::Unorm | FieldKind::Snorm | FieldKind::Half => TexelClass::Float,
            FieldKind::Uint => TexelClass::Uint,
            FieldKind::Sint => TexelClass::Sint,
        },
        WordLayout::SharedExponent | WordLayout::SmallFloats | WordLayout::Extended(_) => {
            TexelClass::Float
        }
    })
}

/// The texel of `layout` in words `(t, hi)` (a narrow texel's bits at the bottom of `t`): a `vec4`
/// of `f32` for the float class, of `u32` for an integer one.
fn read_texel(
    fb: &mut FunctionBuilder<'_>,
    class: TexelClass,
    layout: WordLayout,
    (t, hi): (SValue, SValue),
) -> BResult<SValue> {
    match layout {
        WordLayout::Fields { fields, kind } => {
            let c = field_codes(fb, fields, (t, hi))?;
            let n = widths(fields, 1);
            let v = match kind {
                FieldKind::Unorm => {
                    let v = unorm_values(fb, c, n)?;
                    let srgb = fields.map(|f| f.is_some_and(|f| f.srgb));
                    match srgb.contains(&true) {
                        true => crate::lower::arith::pack::srgb_decode_texel(fb, v, srgb)?,
                        false => v,
                    }
                }
                FieldKind::Snorm => snorm_values(fb, c, widths(fields, 2))?,
                FieldKind::Half => small_float_values(fb, c, [10; 4], [true; 4])?,
                FieldKind::Uint => c,
                FieldKind::Sint => {
                    let up = ku4(fb, widths(fields, 32).map(|n| 32 - n))?;
                    let s = fb.binary(BinOp::ShiftLeftLogical, c, up)?;
                    let iv = ivec4(fb)?;
                    let s = fb.convert(ConvOp::Bitcast, s, iv)?;
                    let s = fb.binary(BinOp::ShiftRightArithmetic, s, up)?;
                    let uv = uvec4(fb)?;
                    fb.convert(ConvOp::Bitcast, s, uv)?
                }
            };
            missing(fb, class, fields.map(|f| f.is_some()), v)
        }
        WordLayout::SharedExponent => {
            let zero = fb.u32_value(0)?;
            let uv = uvec4(fb)?;
            let x = fb.composite_construct(uv, &[t, zero, zero, zero])?;
            let form = super::TexelForm {
                conv: TexelConv::F32,
                lanes: 4,
            };
            super::emit::shared_exponent_texel(fb, form, x)
        }
        WordLayout::SmallFloats => {
            let uv = uvec4(fb)?;
            let w = fb.composite_construct(uv, &[t, t, t, t])?;
            let shifts = ku4(fb, [0, 11, 22, 0])?;
            let c = fb.binary(BinOp::ShiftRightLogical, w, shifts)?;
            let masks = ku4(fb, [0x7ff, 0x7ff, 0x3ff, 0])?;
            let c = fb.binary(BinOp::BitwiseAnd, c, masks)?;
            let v = small_float_values(fb, c, [6, 6, 5, 6], [false; 4])?;
            missing(fb, class, [true, true, true, false], v)
        }
        WordLayout::Extended(form) => {
            let raw = extended_raw(fb, form, (t, hi))?;
            crate::lower::arith::extended_range::decode(fb, form, raw, false)
        }
    }
}

/// `h`, each lane of `v` (a `vec4` of `f32`) rounded to nearest even to a small float, with a lane
/// that rounded to the infinity from a finite value held at its format's largest finite value
/// (`largest`): an infinity stays, and a NaN is the quiet NaN still. Told on the bits, so no device
/// may assume there is no infinity.
fn held_finite(
    fb: &mut FunctionBuilder<'_>,
    v: SValue,
    h: SValue,
    largest: [f32; 4],
) -> BResult<SValue> {
    let (uv, fv) = (uvec4(fb)?, fvec4(fb)?);
    let v = fb.convert(ConvOp::Bitcast, v, uv)?;
    let h = fb.convert(ConvOp::Bitcast, h, uv)?;
    let infinity = ku4(fb, [f32::INFINITY.to_bits(); 4])?;
    let past = fb.binary(BinOp::IEqual, h, infinity)?;
    let finite = fb.binary(BinOp::INotEqual, v, infinity)?;
    let held = fb.binary(BinOp::LogicalAnd, past, finite)?;
    let top = ku4(fb, largest.map(f32::to_bits))?;
    let h = fb.select(held, top, h)?;
    fb.convert(ConvOp::Bitcast, h, fv)
}

/// For the tests: the words `(lo, hi)` a write of `v` (a `vec4` of `f32`) stores in a texel of
/// `pf`, a format held as words ([`write_texel`]), at `textureWriteRoundingMode` 2 where
/// `half_up`.
#[cfg(test)]
pub(crate) fn written_words(
    fb: &mut FunctionBuilder<'_>,
    pf: crate::metal::PixelFormat,
    half_up: bool,
    v: SValue,
) -> BResult<(SValue, SValue)> {
    let layout = texel_words(pf).expect("a format held as words").layout;
    write_texel(fb, (layout, half_up), v)
}

/// The words `(lo, hi)` of the texel of `layout` that a write of `v` (a `vec4` of `f32` for the
/// float class, of `u32` for an integer one) stores, a narrow texel's bits at the bottom of `lo`.
/// Where `half_up` (a fragment function's write in a pipeline of `textureWriteRoundingMode` 2), a
/// half-float channel is rounded to nearest even, a finite value past the largest to the infinity,
/// an `RG11B10Float` channel to nearest even held at the largest finite value, and an
/// `RGB9E5Float` word's mantissas half up (`emit::rgb9e5_word`), as Metal's texture buffer stores
/// them (the conformance crate's probe `texture_buffer_write_rounding`).
fn write_texel(
    fb: &mut FunctionBuilder<'_>,
    (layout, half_up): (WordLayout, bool),
    v: SValue,
) -> BResult<(SValue, SValue)> {
    let f4 = Form {
        held: Held::Float(FloatFmt::F32),
        lanes: 4,
    };
    match layout {
        WordLayout::Fields { fields, kind } => {
            let c = match kind {
                FieldKind::Unorm if fields.iter().flatten().any(|f| f.srgb) => {
                    return srgb_word(fb, fields, v);
                }
                FieldKind::Unorm => {
                    let c = crate::lower::arith::color_write::clamped(fb, f4, v)?;
                    let scale = kf4(fb, widths(fields, 1).map(|n| (1u32 << n) as f32))?;
                    let k =
                        crate::lower::arith::color_write::round_scaled_product(fb, f4, c, scale)?;
                    let uv = uvec4(fb)?;
                    fb.convert(ConvOp::ConvertFToU, k, uv)?
                }
                FieldKind::Snorm => {
                    let is_nan = fb.unary(UnOp::IsNan, v)?;
                    let zero = kf4(fb, [0.0; 4])?;
                    let c = fb.select(is_nan, zero, v)?;
                    let low = kf4(fb, [-1.0; 4])?;
                    let high = kf4(fb, [1.0; 4])?;
                    let c = fb.glsl(GlslOp::NClamp, &[c, low, high])?;
                    let a = fb.glsl(GlslOp::FAbs, &[c])?;
                    let n = widths(fields, 2);
                    let scale = kf4(fb, n.map(|n| (1u32 << (n - 1)) as f32))?;
                    let k =
                        crate::lower::arith::color_write::round_scaled_product(fb, f4, a, scale)?;
                    let uv = uvec4(fb)?;
                    let m = fb.convert(ConvOp::ConvertFToU, k, uv)?;
                    let neg = fb.binary(BinOp::FOrdLessThan, c, zero)?;
                    let none = ku4(fb, [0; 4])?;
                    let minus = fb.binary(BinOp::ISub, none, m)?;
                    let masks = ku4(fb, n.map(low_bits))?;
                    let minus = fb.binary(BinOp::BitwiseAnd, minus, masks)?;
                    fb.select(neg, minus, m)?
                }
                FieldKind::Half => {
                    let rule = match half_up {
                        true => ChannelWrite::FloatNearestEven {
                            mantissa: 10,
                            signed: true,
                        },
                        false => ChannelWrite::FloatTowardZero {
                            mantissa: 10,
                            signed: true,
                        },
                    };
                    let h = crate::lower::arith::color_write::small_float(fb, f4, v, rule)?;
                    small_float_bits(fb, h, [10; 4], [true; 4])?
                }
                FieldKind::Uint => {
                    let top = ku4(fb, widths(fields, 32).map(low_bits))?;
                    fb.glsl(GlslOp::UMin, &[v, top])?
                }
                FieldKind::Sint => {
                    let n = widths(fields, 32);
                    let iv = ivec4(fb)?;
                    let s = fb.convert(ConvOp::Bitcast, v, iv)?;
                    let low = ki4(fb, n.map(|n| -(1i64 << (n - 1))))?;
                    let high = ki4(fb, n.map(|n| (1i64 << (n - 1)) - 1))?;
                    let s = fb.glsl(GlslOp::SClamp, &[s, low, high])?;
                    let uv = uvec4(fb)?;
                    let s = fb.convert(ConvOp::Bitcast, s, uv)?;
                    let masks = ku4(fb, n.map(low_bits))?;
                    fb.binary(BinOp::BitwiseAnd, s, masks)?
                }
            };
            placed(fb, fields, c)
        }
        WordLayout::SharedExponent => {
            let word = super::emit::rgb9e5_word(fb, v, half_up)?;
            let zero = fb.u32_value(0)?;
            Ok((word, zero))
        }
        WordLayout::SmallFloats => {
            let word = rg11b10f_word(fb, v, half_up)?;
            let zero = fb.u32_value(0)?;
            Ok((word, zero))
        }
        WordLayout::Extended(form) => {
            let raw = crate::lower::arith::extended_range::encode_by_transfer(fb, form, v)?;
            extended_words(fb, form, raw)
        }
    }
}

/// The `RG11B10Float` word, a `u32`, of the red, green and blue of `v` (a `vec4` of `f32`): red's
/// bits from bit 0, green's from 11, blue's from 22. Each channel is rounded toward zero or, where
/// `nearest`, to nearest with ties to even, and a finite value past its float's largest finite
/// value is held there (65024 for an 11-bit float, 64512 for a 10-bit one). A negative value is 0,
/// an infinity the infinity and a NaN the quiet NaN of its fraction's top bit.
pub(crate) fn rg11b10f_word(
    fb: &mut FunctionBuilder<'_>,
    v: SValue,
    nearest: bool,
) -> BResult<SValue> {
    let f4 = Form {
        held: Held::Float(FloatFmt::F32),
        lanes: 4,
    };
    let rule = |mantissa| match nearest {
        true => ChannelWrite::FloatNearestEven {
            mantissa,
            signed: false,
        },
        false => ChannelWrite::FloatTowardZero {
            mantissa,
            signed: false,
        },
    };
    let rg = crate::lower::arith::color_write::small_float(fb, f4, v, rule(6))?;
    let b = crate::lower::arith::color_write::small_float(fb, f4, v, rule(5))?;
    let h = fb.vector_shuffle(rg, b, &[0, 1, 6, 3])?;
    let h = match nearest {
        true => held_finite(fb, v, h, [65024.0, 65024.0, 64512.0, 65024.0])?,
        false => h,
    };
    let codes = small_float_bits(fb, h, [6, 6, 5, 6], [false; 4])?;
    let field = |shift, bits| {
        Some(TexelField {
            shift,
            bits,
            srgb: false,
        })
    };
    let fields = [field(0, 11), field(11, 11), field(22, 10), None];
    let (word, _) = placed(fb, fields, codes)?;
    Ok(word)
}

/// The words `(lo, hi)` of codes `c` (a `uvec4`, each code within its field) placed in `fields`.
fn placed(
    fb: &mut FunctionBuilder<'_>,
    fields: [Option<TexelField>; 4],
    c: SValue,
) -> BResult<(SValue, SValue)> {
    let (mut lo, mut hi) = (None::<SValue>, None::<SValue>);
    for (lane, f) in (0u32..).zip(fields) {
        let Some(f) = f else { continue };
        let code = fb.composite_extract(c, &[lane])?;
        let shift = u32::from(f.shift);
        let code = match shift % 32 {
            0 => code,
            s => {
                let s = fb.u32_value(s)?;
                fb.binary(BinOp::ShiftLeftLogical, code, s)?
            }
        };
        let slot = if shift >= 32 { &mut hi } else { &mut lo };
        *slot = Some(match *slot {
            None => code,
            Some(w) => fb.binary(BinOp::BitwiseOr, w, code)?,
        });
    }
    let zero = fb.u32_value(0)?;
    Ok((lo.unwrap_or(zero), hi.unwrap_or(zero)))
}

/// The word of an 8-bit sRGB format's texel that a write of `v` stores: its colour channels
/// through the MSL transfer by the device's `Pow` and every channel through `PackUnorm4x8`
/// (`pack::pack`), each byte the channel whose field starts there.
fn srgb_word(
    fb: &mut FunctionBuilder<'_>,
    fields: [Option<TexelField>; 4],
    v: SValue,
) -> BResult<(SValue, SValue)> {
    let f4 = Form {
        held: Held::Float(FloatFmt::F32),
        lanes: 4,
    };
    let mut order = [0u32; 4];
    let mut bytes = 0u32;
    for (lane, f) in (0u32..).zip(fields) {
        let Some(f) = f else { continue };
        let byte = u32::from(f.shift / 8);
        if let Some(o) = order.get_mut(byte as usize) {
            *o = lane;
        }
        bytes = bytes.max(byte + 1);
    }
    let x = fb.vector_shuffle(v, v, &order)?;
    let word = crate::lower::arith::pack::pack(
        fb,
        crate::air::intrinsics::PackFormat::Unorm4x8Srgb,
        f4,
        x,
    )?;
    let word = match bytes {
        4 => word,
        n => {
            let m = fb.u32_value(low_bits(8 * n))?;
            fb.binary(BinOp::BitwiseAnd, word, m)?
        }
    };
    let zero = fb.u32_value(0)?;
    Ok((word, zero))
}

/// The raw texel (`extended_range`'s `uvec4`, the raw format's lanes) of an extended-range
/// format's words `(t, hi)`: `BGR10_XR`'s word in its first lane, `BGRA10_XR`'s four 16-bit
/// fields, the low word's first.
fn extended_raw(
    fb: &mut FunctionBuilder<'_>,
    form: ExtendedRange,
    (t, hi): (SValue, SValue),
) -> BResult<SValue> {
    let uv = uvec4(fb)?;
    match form {
        ExtendedRange::Bgra10 { .. } => {
            let w = fb.composite_construct(uv, &[t, t, hi, hi])?;
            let shifts = ku4(fb, [0, 16, 0, 16])?;
            let w = fb.binary(BinOp::ShiftRightLogical, w, shifts)?;
            let m = ku4(fb, [0xffff; 4])?;
            fb.binary(BinOp::BitwiseAnd, w, m)
        }
        _ => {
            let zero = fb.u32_value(0)?;
            fb.composite_construct(uv, &[t, zero, zero, zero])
        }
    }
}

/// The words of raw texel `raw` ([`extended_raw`]'s form).
fn extended_words(
    fb: &mut FunctionBuilder<'_>,
    form: ExtendedRange,
    raw: SValue,
) -> BResult<(SValue, SValue)> {
    let lane = |fb: &mut FunctionBuilder<'_>, i: u32| fb.composite_extract(raw, &[i]);
    match form {
        ExtendedRange::Bgra10 { .. } => {
            let sixteen = fb.u32_value(16)?;
            let word = |fb: &mut FunctionBuilder<'_>, i: u32| -> BResult<SValue> {
                let low = lane(fb, i)?;
                let high = lane(fb, i + 1)?;
                let high = fb.binary(BinOp::ShiftLeftLogical, high, sixteen)?;
                fb.binary(BinOp::BitwiseOr, low, high)
            };
            let lo = word(fb, 0)?;
            let hi = word(fb, 2)?;
            Ok((lo, hi))
        }
        _ => {
            let zero = fb.u32_value(0)?;
            Ok((lane(fb, 0)?, zero))
        }
    }
}

/// The codes of `fields` in words `(t, hi)`: lane `i` field `i`'s bits, 0 where it is absent.
fn field_codes(
    fb: &mut FunctionBuilder<'_>,
    fields: [Option<TexelField>; 4],
    (t, hi): (SValue, SValue),
) -> BResult<SValue> {
    let mut lanes = Vec::with_capacity(4);
    for f in fields {
        let Some(f) = f else {
            lanes.push(fb.u32_value(0)?);
            continue;
        };
        let shift = u32::from(f.shift);
        let src = if shift >= 32 { hi } else { t };
        let x = match shift % 32 {
            0 => src,
            s => {
                let s = fb.u32_value(s)?;
                fb.binary(BinOp::ShiftRightLogical, src, s)?
            }
        };
        let m = fb.u32_value(low_bits(u32::from(f.bits)))?;
        lanes.push(fb.binary(BinOp::BitwiseAnd, x, m)?);
    }
    let uv = uvec4(fb)?;
    fb.composite_construct(uv, &lanes)
}

/// Each field's width, `absent` where a lane has none.
fn widths(fields: [Option<TexelField>; 4], absent: u32) -> [u32; 4] {
    fields.map(|f| f.map_or(absent, |f| u32::from(f.bits)))
}

/// The low `n` bits set (`n` in `1..=32`).
fn low_bits(n: u32) -> u32 {
    u32::MAX >> (32 - n.clamp(1, 32))
}

/// `v` (a `vec4` of the class's type) with each lane `present` does not hold replaced by Metal's
/// value of a missing channel: 0 for a colour, 1 for alpha.
fn missing(
    fb: &mut FunctionBuilder<'_>,
    class: TexelClass,
    present: [bool; 4],
    v: SValue,
) -> BResult<SValue> {
    if !present.contains(&false) {
        return Ok(v);
    }
    let fill = match class {
        TexelClass::Float => kf4(fb, [0.0, 0.0, 0.0, 1.0])?,
        _ => ku4(fb, [0, 0, 0, 1])?,
    };
    let pick: Vec<u32> = (0u32..)
        .zip(present)
        .map(|(i, p)| if p { i } else { 4 + i })
        .collect();
    fb.vector_shuffle(v, fill, &pick)
}

/// The repeating pattern of an `n`-bit code's binary expansion, top-aligned in 32 bits: a 1 at
/// the top of each whole `n`-bit period.
pub(super) fn rep_top(n: u32) -> u32 {
    (0..32 / n).fold(0, |acc, i| acc | 1 << (32 - n * (i + 1)))
}

/// The bits of 32 a whole number of `n`-bit periods leaves at the bottom.
pub(super) fn leftover(n: u32) -> u32 {
    32 - n * (32 / n)
}

/// Each lane `c` (a `uvec4`, code `c` of `n[i]` bits, `n` in `1..=16`) as `c / (2^n - 1)` correctly
/// rounded, a `vec4` of `f32`. The quotient's binary expansion repeats `c`'s `n` bits; shifted left
/// by `z`, the leading zeros of `c` in `n` bits, it repeats `r = c << z`, whose top bit is set, so
/// its first 32 bits, `r` times the period pattern ([`rep_top`]) with the next period's top bits
/// below ([`leftover`]), hold every bit the rounding to 24 reads, and a sticky 1 stands for the
/// nonzero rest. `ConvertUToF` rounds them once, and `2^-(32 + z)` scales exactly; a code of 0 is
/// 0. The test `tests::unorm_mirror` checks every code of every width against the exact quotient.
pub(super) fn unorm_values(
    fb: &mut FunctionBuilder<'_>,
    c: SValue,
    n: [u32; 4],
) -> BResult<SValue> {
    let msb = fb.glsl(GlslOp::FindUMsb, &[c])?;
    let top = ku4(fb, n.map(|n| n - 1))?;
    // A code of 0 takes `z = n` (its `FindUMsb` is -1) and is selected as 0 below.
    let z = fb.binary(BinOp::ISub, top, msb)?;
    let r = fb.binary(BinOp::ShiftLeftLogical, c, z)?;
    let rep = ku4(fb, n.map(rep_top))?;
    let p = fb.binary(BinOp::IMul, r, rep)?;
    let below = ku4(fb, n.map(|n| n - leftover(n)))?;
    let tail = fb.binary(BinOp::ShiftRightLogical, r, below)?;
    let p = fb.binary(BinOp::BitwiseOr, p, tail)?;
    let sticky = ku4(fb, [1; 4])?;
    let p = fb.binary(BinOp::BitwiseOr, p, sticky)?;
    let fv = fvec4(fb)?;
    let f = fb.convert(ConvOp::ConvertUToF, p, fv)?;
    // `2^-(32 + z)`: the `f32` of biased exponent `95 - z`.
    let bias = ku4(fb, [95; 4])?;
    let e = fb.binary(BinOp::ISub, bias, z)?;
    let at = ku4(fb, [23; 4])?;
    let e = fb.binary(BinOp::ShiftLeftLogical, e, at)?;
    let scale = fb.convert(ConvOp::Bitcast, e, fv)?;
    let v = fb.binary(BinOp::FMul, f, scale)?;
    let none = ku4(fb, [0; 4])?;
    let zero = fb.binary(BinOp::IEqual, c, none)?;
    let fzero = kf4(fb, [0.0; 4])?;
    fb.select(zero, fzero, v)
}

/// Each lane `c` (a `uvec4`, a two's-complement code of `n[i]` bits, `n` in `2..=16`) as
/// `max(c / (2^(n-1) - 1), -1)`, a `vec4` of `f32`: its magnitude's [`unorm_values`] of `n - 1` bits,
/// `-2^(n-1)` taken as `-(2^(n-1) - 1)`, with its sign.
fn snorm_values(fb: &mut FunctionBuilder<'_>, c: SValue, n: [u32; 4]) -> BResult<SValue> {
    let up = ku4(fb, n.map(|n| 32 - n))?;
    let s = fb.binary(BinOp::ShiftLeftLogical, c, up)?;
    let iv = ivec4(fb)?;
    let s = fb.convert(ConvOp::Bitcast, s, iv)?;
    let s = fb.binary(BinOp::ShiftRightArithmetic, s, up)?;
    let izero = ki4(fb, [0; 4])?;
    let neg = fb.binary(BinOp::SLessThan, s, izero)?;
    let minus = fb.unary(UnOp::SNegate, s)?;
    let mag = fb.select(neg, minus, s)?;
    let uv = uvec4(fb)?;
    let mag = fb.convert(ConvOp::Bitcast, mag, uv)?;
    let most = ku4(fb, n.map(|n| low_bits(n - 1)))?;
    let mag = fb.glsl(GlslOp::UMin, &[mag, most])?;
    let u = unorm_values(fb, mag, n.map(|n| n - 1))?;
    let bits = fb.convert(ConvOp::Bitcast, u, uv)?;
    let sign = ku4(fb, [0x8000_0000; 4])?;
    let none = ku4(fb, [0; 4])?;
    let sign = fb.select(neg, sign, none)?;
    let bits = fb.binary(BinOp::BitwiseOr, bits, sign)?;
    let fv = fvec4(fb)?;
    fb.convert(ConvOp::Bitcast, bits, fv)
}

/// Each lane `c` (a `uvec4`) as a float of a five-bit exponent (bias 15) and `m[i]` fraction bits,
/// with a sign bit above them where `signed[i]`, exactly, a `vec4` of `f32`: a NaN as
/// `0x7fc00000`, Metal's.
fn small_float_values(
    fb: &mut FunctionBuilder<'_>,
    c: SValue,
    m: [u32; 4],
    signed: [bool; 4],
) -> BResult<SValue> {
    let shift = ku4(fb, m)?;
    let e = fb.binary(BinOp::ShiftRightLogical, c, shift)?;
    let five = ku4(fb, [31; 4])?;
    let e = fb.binary(BinOp::BitwiseAnd, e, five)?;
    let fraction = ku4(fb, m.map(low_bits))?;
    let mant = fb.binary(BinOp::BitwiseAnd, c, fraction)?;
    let bias = ku4(fb, [112; 4])?;
    let biased = fb.binary(BinOp::IAdd, e, bias)?;
    let at = ku4(fb, [23; 4])?;
    let normal = fb.binary(BinOp::ShiftLeftLogical, biased, at)?;
    let up = ku4(fb, m.map(|m| 23 - m))?;
    let moved = fb.binary(BinOp::ShiftLeftLogical, mant, up)?;
    let normal = fb.binary(BinOp::BitwiseOr, normal, moved)?;
    // A denormal: its fraction times `2^(-14 - m)`, exact.
    let fv = fvec4(fb)?;
    let uv = uvec4(fb)?;
    let mf = fb.convert(ConvOp::ConvertUToF, mant, fv)?;
    let scale = kf4(fb, m.map(|m| 2f32.powi(-14 - m as i32)))?;
    let den = fb.binary(BinOp::FMul, mf, scale)?;
    let den = fb.convert(ConvOp::Bitcast, den, uv)?;
    let none = ku4(fb, [0; 4])?;
    let is_den = fb.binary(BinOp::IEqual, e, none)?;
    let bits = fb.select(is_den, den, normal)?;
    let sign_at = ku4(fb, m.map(|m| m + 5))?;
    let sign = fb.binary(BinOp::ShiftRightLogical, c, sign_at)?;
    let sign_mask = ku4(fb, signed.map(u32::from))?;
    let sign = fb.binary(BinOp::BitwiseAnd, sign, sign_mask)?;
    let top = ku4(fb, [31; 4])?;
    let sign = fb.binary(BinOp::ShiftLeftLogical, sign, top)?;
    let bits = fb.binary(BinOp::BitwiseOr, bits, sign)?;
    let infinity = ku4(fb, [0x7f80_0000; 4])?;
    let infinity = fb.binary(BinOp::BitwiseOr, infinity, sign)?;
    let nan = ku4(fb, [0x7fc0_0000; 4])?;
    let no_fraction = fb.binary(BinOp::IEqual, mant, none)?;
    let special = fb.select(no_fraction, infinity, nan)?;
    let all = ku4(fb, [31; 4])?;
    let is_special = fb.binary(BinOp::IEqual, e, all)?;
    let bits = fb.select(is_special, special, bits)?;
    fb.convert(ConvOp::Bitcast, bits, fv)
}

/// Each lane of `h` (a `vec4` of `f32`, each a value a float of a five-bit exponent and `m[i]`
/// fraction bits holds exactly, an infinity, or a NaN) as that float's bits, a `uvec4`: a NaN the
/// quiet NaN of its fraction's top bit, the sign kept where `signed[i]`.
fn small_float_bits(
    fb: &mut FunctionBuilder<'_>,
    h: SValue,
    m: [u32; 4],
    signed: [bool; 4],
) -> BResult<SValue> {
    let uv = uvec4(fb)?;
    let fv = fvec4(fb)?;
    let b = fb.convert(ConvOp::Bitcast, h, uv)?;
    let abs = ku4(fb, [0x7fff_ffff; 4])?;
    let a = fb.binary(BinOp::BitwiseAnd, b, abs)?;
    let at = ku4(fb, [23; 4])?;
    let e = fb.binary(BinOp::ShiftRightLogical, a, at)?;
    let rebias = ku4(fb, [112 << 23; 4])?;
    let normal = fb.binary(BinOp::ISub, a, rebias)?;
    let down = ku4(fb, m.map(|m| 23 - m))?;
    let normal = fb.binary(BinOp::ShiftRightLogical, normal, down)?;
    // A denormal: the value times `2^(14 + m)`, an exact integer below `2^m`. A normal lane (an
    // infinity and a NaN included) converts zero instead, since its product may be past `u32`,
    // where `OpConvertFToU` is undefined; the select below drops the code it gives.
    let smallest = ku4(fb, [113; 4])?;
    let is_normal = fb.binary(BinOp::UGreaterThanEqual, e, smallest)?;
    let none = ku4(fb, [0; 4])?;
    let small = fb.select(is_normal, none, a)?;
    let af = fb.convert(ConvOp::Bitcast, small, fv)?;
    let scale = kf4(fb, m.map(|m| 2f32.powi(14 + m as i32)))?;
    let den = fb.binary(BinOp::FMul, af, scale)?;
    let den = fb.convert(ConvOp::ConvertFToU, den, uv)?;
    let bits = fb.select(is_normal, normal, den)?;
    let fraction = ku4(fb, [0x007f_ffff; 4])?;
    let f = fb.binary(BinOp::BitwiseAnd, a, fraction)?;
    let f = fb.binary(BinOp::ShiftRightLogical, f, down)?;
    let exp = ku4(fb, m.map(|m| 31 << m))?;
    let special = fb.binary(BinOp::BitwiseOr, exp, f)?;
    let max = ku4(fb, [255; 4])?;
    let is_special = fb.binary(BinOp::IEqual, e, max)?;
    let bits = fb.select(is_special, special, bits)?;
    let thirty_one = ku4(fb, [31; 4])?;
    let sign = fb.binary(BinOp::ShiftRightLogical, b, thirty_one)?;
    let sign_mask = ku4(fb, signed.map(u32::from))?;
    let sign = fb.binary(BinOp::BitwiseAnd, sign, sign_mask)?;
    let sign_at = ku4(fb, m.map(|m| m + 5))?;
    let sign = fb.binary(BinOp::ShiftLeftLogical, sign, sign_at)?;
    fb.binary(BinOp::BitwiseOr, bits, sign)
}

fn uvec4(fb: &mut FunctionBuilder<'_>) -> BResult<TypeId> {
    let u = fb.uint_ty(32)?;
    fb.module().ty(SType::Vector { elem: u, len: 4 })
}

fn ivec4(fb: &mut FunctionBuilder<'_>) -> BResult<TypeId> {
    let i = fb.module().ty(SType::Int {
        width: 32,
        signed: true,
    })?;
    fb.module().ty(SType::Vector { elem: i, len: 4 })
}

fn fvec4(fb: &mut FunctionBuilder<'_>) -> BResult<TypeId> {
    let f = fb.f32_ty()?;
    fb.module().ty(SType::Vector { elem: f, len: 4 })
}

/// The composite constant of type `ty` whose lanes are scalars of type `elem` with bits `bits`.
fn lanes(
    fb: &mut FunctionBuilder<'_>,
    (ty, elem): (TypeId, TypeId),
    bits: [u64; 4],
) -> BResult<SValue> {
    let mut parts = Vec::with_capacity(4);
    for b in bits {
        parts.push(fb.module().scalar_const(elem, b)?);
    }
    let c = fb.module().constant(Constant::Composite {
        ty,
        parts: parts.into(),
    })?;
    fb.module().const_value(c)
}

fn ku4(fb: &mut FunctionBuilder<'_>, v: [u32; 4]) -> BResult<SValue> {
    let u = fb.uint_ty(32)?;
    let t = uvec4(fb)?;
    lanes(fb, (t, u), v.map(u64::from))
}

fn ki4(fb: &mut FunctionBuilder<'_>, v: [i64; 4]) -> BResult<SValue> {
    let i = fb.module().ty(SType::Int {
        width: 32,
        signed: true,
    })?;
    let t = ivec4(fb)?;
    lanes(fb, (t, i), v.map(|x| u64::from(x as i32 as u32)))
}

fn kf4(fb: &mut FunctionBuilder<'_>, v: [f32; 4]) -> BResult<SValue> {
    let f = fb.f32_ty()?;
    let t = fvec4(fb)?;
    lanes(fb, (t, f), v.map(|x| u64::from(x.to_bits())))
}

#[cfg(test)]
mod tests {
    use super::{border_groups, leftover, rep_top, texel_words, WORD_FORMATS};
    use crate::metal::TextureSwizzleChannels;

    /// Each word layout's code is in one of [`border_groups`]' entries, whose value is its
    /// format's border texels, as its texture word holds them; the last entry is one most codes
    /// share, and the entries are few (by the channels the formats have).
    #[test]
    fn each_code_takes_its_format_s_border_texels() {
        let groups = border_groups();
        for &pf in WORD_FORMATS.iter() {
            let code = texel_words(pf).expect("a word layout").code;
            let word =
                crate::metal::resource_word::TextureWord::of(pf, TextureSwizzleChannels::DEFAULT)
                    .expect("a word")
                    .0;
            let bits = word & crate::metal::resource_word::TextureWord::BORDER_TEXELS;
            let of: Vec<u32> = (groups.iter())
                .filter(|&&(_, codes)| codes >> code & 1 == 1)
                .map(|&(value, _)| value)
                .collect();
            assert_eq!(of, [bits], "{pf:?}");
        }
        let most = groups.iter().map(|(_, codes)| codes.count_ones()).max();
        assert_eq!(groups.last().map(|(_, codes)| codes.count_ones()), most);
        assert!(groups.len() <= 5, "{groups:x?}");
    }

    /// The routine's arithmetic of [`super::unorm_values`], on the CPU.
    fn mirror(c: u32, n: u32) -> f32 {
        if c == 0 {
            return 0.0;
        }
        let z = (n - 1).wrapping_sub(31 - c.leading_zeros());
        let r = c << z;
        let p = r.wrapping_mul(rep_top(n)) | r >> (n - leftover(n)) | 1;
        let f = p as f32;
        f * f32::from_bits((95 - z) << 23)
    }

    /// Every code of every width, `1` to `16` bits, decodes to `c / (2^n - 1)` correctly rounded.
    /// The reference rounds the quotient to `f64` and then to `f32`, which is the correctly rounded
    /// `f32`: the denominator is odd, so a quotient strictly between 0 and 1 is never a dyadic
    /// rational and lies at least `1 / (d · 2^25)` of its magnitude from every `f32` midpoint, far
    /// past the `2^-53` the first rounding moves it.
    #[test]
    fn unorm_mirror() {
        for n in 1..=16u32 {
            let d = (1u64 << n) - 1;
            for c in 0..=d {
                let exact = c as f64 / d as f64;
                let want = exact as f32;
                assert_eq!(
                    mirror(c as u32, n).to_bits(),
                    want.to_bits(),
                    "{c} of {n} bits"
                );
            }
        }
    }
}
