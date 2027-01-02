//! Vertex fetch: the in-shader (pulled) fetch of the attributes a vertex function's projection
//! pulls, and the format encodings both fetch paths share.
//!
//! **Projection.** The one projection is `pipeline::link::vertex::vertex_fetch_projection`: it
//! takes each attribute's declared class, and the compile API and link both call it. The projection
//! is part of the function's lowering inputs and its compile key; the rest of the vertex descriptor
//! is link-time `VertexInputState`.
//!
//! **Pulled fetch**. A pulled attribute is not an `Input` variable. The function reads it once, in
//! its first block before any instruction of the body (`super::emit_entry`), from the storage
//! buffer `ResourceSlot{Vertex, Buffer, buffer_index}` (a word view, `memory::views`, or its device
//! address; see *Source buffers* below), at the Metal displacement
//!
//! ```text
//! element · stride + offset
//! ```
//!
//! from the bind offset (a view adds the bind residual `SlotBindOffset(buffer)`), in `u32`
//! arithmetic, where `stride` is the layout's, compiled in where the descriptor fixes it and from
//! `PushField::VertexBufferStride(buffer)` where each bind sets it
//! (`MTLBufferLayoutStrideDynamic`), and `element` is the step's element index. Metal places an element in 64 bits,
//! so where an element's bytes run past the first `2^32` bytes from the bind offset
//! (`element · stride + offset + size > 2^32`, decided exactly, where the `u32` displacement would
//! wrap back into the buffer) the read lies outside the buffer and yields zero bytes on every
//! device (`within_reach`, `access::pulled::prepare_within`), as plain Metal on an M3 Max reads a
//! vertex buffer bound at a stride of `2^31 + 4` (`metal2vulkan-conformance`'s
//! `attribute-stride-vertex-buffer`) (no buffer the runtime makes is longer than 2 GiB). The steps:
//!
//! - `PerVertex`: `VertexIndex` (it includes the base vertex in Vulkan as `[[vertex_id]]` does in
//!   Metal);
//! - `PerInstance` with rate 1: `InstanceIndex` (which includes the base instance in both APIs);
//! - `PerInstance` with rate `n > 1`: `base + (InstanceIndex - base) / n`, the element the
//!   fixed-function divisor fetches, where `base` is the `BaseInstance` builtin, which needs
//!   `shaderDrawParameters`. This is Metal's element as MoltenVK relies on it: it maps
//!   Vulkan's divisor to Metal's step rate and the first instance to Metal's base instance
//!   unchanged while advertising `supportsNonZeroFirstInstance` (not observed on Metal here);
//! - `Constant`: no element, the attribute's offset alone. Metal fetches the first element
//!   whatever the base instance: MoltenVK emulates Vulkan's zero divisor with Metal's constant
//!   step by offsetting the bound buffer by `firstInstance · stride`.
//!
//! An attribute of 32-bit components whose offset and fixed stride are multiples of 4 is read as
//! vertex input fetches it: whole words, in one load, from the bind's address rounded down to a
//! multiple of 4, where vertex input and an M3 Max read it too (`access::pulled::prepare_words`).
//! The bytes of any other are the format's store size, read through the access family's leaf
//! composition (`memory::leaf`) on the byte path, because neither the stride nor the bind residual
//! has an alignment the shader can rely on: Metal's minimum alignment of a layout stride and an
//! attribute offset is 1 byte on Apple5 and later (4 bytes only on Apple2-Apple4; Metal feature
//! set tables), and the projection pulls the attributes whose offset or stride fixed-function input
//! could not align. Either is checked against the slot's buffer, a read outside it reading zero at
//! the zero range (`pulled`), and decoded ([`Encoding`]): integers zero- or sign-extended by the
//! format's signedness, normalized integers by one product of the device's that is Metal's value,
//! the correctly rounded quotient of the code and its maximum, but for an unsigned 16-bit field,
//! within one `f32` ulp of it ([`normalized`]: `PrecisionNote::DeviceVertexConversion`),
//! `half` bits by the device's widening (`narrow::from_bits`), and the packed 10:10:10:2, 11:11:10
//! float, and 9:9:9:5 shared-exponent formats by their layouts. Missing components read as `(0, 0,
//! 0, 1)` and extra ones are dropped. A float format then rounds to a narrow float parameter; an
//! integer format is masked to a narrow integer parameter, and a `bool` one is the integer's
//! lowest bit. Across the classes ([`class_match`]): an unnormalized integer format read into a
//! float parameter converts each extended component to its value as a float (exact for 8 and 16
//! bits, the device's `float` conversion for 32) and rounds it to a narrow one; and a float-class
//! format read into an integer parameter is an invalid descriptor, as Metal refuses the pipeline,
//! which the projection answers and the pulled read again for a hand-built projection.
//!
//! **Kernel stage inputs**. A kernel's `[[stage_in]]` attribute is fetched the same way, once at
//! entry, from the kernel buffer slot `ResourceSlot{Kernel, Buffer, buffer_index}` its stage-input
//! descriptor names, at `element · stride + offset` with the layout's stride: a fixed one compiled
//! in, or for a layout of `MTLBufferLayoutStrideDynamic` the one the encoder binds the buffer with,
//! from `PushField::StageInStride(buffer_index)`, where `element` is the step's ([`Step::Grid`],
//! [`Step::Indexed`], [`Step::Constant`]; `super::stage_in` plans them), with the same reach as a
//! vertex attribute's. A dynamic layout bound with `MTLAttributeStrideStatic`, a vertex layout's or
//! a kernel's, reads at its low 32 bits, `2^32 - 1`, so its first element is the one at the bind
//! offset and every element past it reads zero, as plain Metal on an M3 Max answers both.
//!
//! **Source buffers**. This family records which Metal buffer indices the fetch reads
//! ([`super::StageIoPlan::buffers`]); their slots are the access family's (`lower::access::pulled`,
//! chosen by `access::finish_slots` with the function's own slots). A source buffer whose index is
//! also an accessed buffer argument shares that argument's slot, widened to a `Whole` storage slot:
//! Metal binds one buffer at one offset per vertex-buffer index, so both reach the same memory. The
//! argument may be written or reached by atomics: the fetch precedes every access of the body, so
//! it reads what Metal's attribute holds. An argument window outside the first 2³² bytes above the
//! bind offset is refused. Every source buffer is reached at its device address (`pulled`): the
//! fetch reads the Metal displacement `element · stride + offset` from the slot's own pushed
//! address, which holds the bind offset, checked against the slot's buffer.

use crate::error::{DescriptorError, Error, TessellationCause, Unsupported};
use crate::lower::access::pulled::{self, SourceRead};
use crate::lower::arith::{narrow, ops, FloatFmt, Form, Held};
use crate::lower::dispatch;
use crate::lower::emit::EmitCx;
use crate::lower::select::SelectCx;
use crate::memory::leaf::{Leaf, Path};
use crate::metal::vertex::{vertex_alignment, vk_vertex_format};
use crate::metal::{VertexFormat, VertexStepFunction};
use crate::pipeline::lower_inputs::VertexFetch;
use crate::pipeline::stage_io::{PulledInput, StageBuiltin};
use crate::pipeline::sym::{PushField, SlotClass, SlotRef, Stage};
use crate::spirv::builder::FunctionBuilder;
use crate::spirv::error::{BResult, BuildError, Dangling};
use crate::spirv::ids::Value as SValue;
use crate::spirv::ir::{BinOp, Contraction, ConvOp, GlslOp, IoDir, MemAccess, Type};
use crate::vk;

use super::plan::{builtin, draw_bases_enabled, Shape};

/// How the bytes of a Metal vertex format encode its components (little-endian; the packed
/// formats are named from the least significant bit).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Encoding {
    /// `count` components of `bits` bits (8, 16, or 32), in order.
    Int {
        bits: u8,
        count: u8,
        signed: bool,
        normalized: bool,
    },
    /// `count` IEEE binary16 components.
    Half { count: u8 },
    /// `count` IEEE binary32 components.
    Float { count: u8 },
    /// Four unsigned normalized bytes in memory order b, g, r, a (`UChar4Normalized_BGRA`).
    Bgra8Unorm,
    /// One word: x, y, z in 10-bit fields from bit 0, w in the top 2 bits; normalized.
    Rgb10A2 { signed: bool },
    /// One word: unsigned 11-bit floats x (bit 0) and y (bit 11), an unsigned 10-bit float z
    /// (bit 22); each has a 5-bit exponent of bias 15.
    Rg11B10Float,
    /// One word: 9-bit mantissas x, y, z from bit 0 and a shared 5-bit exponent at bit 27;
    /// component `m · 2^(e - 24)`.
    Rgb9E5Float,
}

impl Encoding {
    /// The format's store size in bytes.
    pub fn bytes(self) -> u32 {
        match self {
            Encoding::Int { bits, count, .. } => u32::from(bits / 8) * u32::from(count),
            Encoding::Half { count } => 2 * u32::from(count),
            Encoding::Float { count } => 4 * u32::from(count),
            Encoding::Bgra8Unorm
            | Encoding::Rgb10A2 { .. }
            | Encoding::Rg11B10Float
            | Encoding::Rgb9E5Float => 4,
        }
    }

    /// Whether a component is a float narrower than 32 bits, which the fetch widens to `float`:
    /// the `half` formats, and the 11- and 10-bit fields of `FloatRG11B10`, whose exponent field
    /// is all ones for a NaN. The 9:9:9:5 shared-exponent format decodes every code to a finite
    /// value, so none of its components is ever a NaN.
    pub fn widens_narrow_float(self) -> bool {
        matches!(self, Encoding::Half { .. } | Encoding::Rg11B10Float)
    }

    /// Whether each component is a code divided by its own maximum: the 8- and 16-bit
    /// `Normalized` formats of either sign, `UChar4Normalized_BGRA` and the two
    /// `1010102Normalized` words.
    pub fn is_normalized(self) -> bool {
        matches!(
            self,
            Encoding::Int {
                normalized: true,
                ..
            } | Encoding::Bgra8Unorm
                | Encoding::Rgb10A2 { .. }
        )
    }

    /// Whether the components are floats (every format except the unnormalized integers).
    pub fn is_float(self) -> bool {
        !matches!(
            self,
            Encoding::Int {
                normalized: false,
                ..
            }
        )
    }

    /// The number of components the format has.
    #[cfg(test)]
    pub fn components(self) -> u8 {
        match self {
            Encoding::Int { count, .. } | Encoding::Half { count } | Encoding::Float { count } => {
                count
            }
            Encoding::Bgra8Unorm | Encoding::Rgb10A2 { .. } => 4,
            Encoding::Rg11B10Float | Encoding::Rgb9E5Float => 3,
        }
    }

    /// The raw form the bytes are read in: `u32`-held lanes of the component width, or one word
    /// for a packed format.
    fn raw(self) -> Form {
        let (bits, lanes) = match self {
            Encoding::Int { bits, count, .. } => (bits, count),
            Encoding::Half { count } => (16, count),
            Encoding::Float { count } => (32, count),
            Encoding::Bgra8Unorm => (8, 4),
            Encoding::Rgb10A2 { .. } | Encoding::Rg11B10Float | Encoding::Rgb9E5Float => (32, 1),
        };
        Form {
            held: Held::Int {
                bits,
                container: 32,
            },
            lanes,
        }
    }

    /// The leaf the bytes are read as (the byte path: see the module docs).
    fn leaf(self) -> Leaf {
        Leaf {
            form: self.raw(),
            bytes: self.bytes(),
            path: Path::Bytes,
            on_word: false,
        }
    }
}

/// The class of the type a function declares an attribute with, which decides the formats it takes
/// ([`class_match`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AttributeClass {
    /// A float or a vector of them, of any width.
    Float,
    /// An integer or a vector of them, of any width and sign.
    Int,
    /// A `bool` or a vector of them. No format holds one: a component is the lowest bit of the
    /// integer it fetches, as Metal's is (the conformance case `fixture-forms-casts-to-bools`).
    Bool,
}

impl AttributeClass {
    /// The class of an attribute of form `form`.
    pub fn of(form: Form) -> Self {
        match form.held {
            Held::Float(_) => AttributeClass::Float,
            Held::Int { .. } => AttributeClass::Int,
            Held::Bool => AttributeClass::Bool,
        }
    }
}

/// How a format's components meet the class of the attribute that reads them: the shader
/// declares every attribute `float` or `uint`, a `bool` one as the integers it takes a bit of.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ClassMatch {
    /// The format's own class: a float-class format (float, half, normalized, packed) into a
    /// float attribute, an unnormalized integer format into an integer one.
    Same,
    /// An unnormalized 8- or 16-bit integer format into a float attribute: each component reads
    /// as its integer value, zero- or sign-extended by the format's signedness, as a float, which
    /// is exact, and the missing ones as `(0, 0, 0, 1)`; a `half` attribute rounds that value to
    /// nearest even (65520 and above to infinity). Metal's answer, measured on an Apple M4.
    ///
    /// A 32-bit format's component is its integer value too, rounded to `float` by the device where
    /// it has no exact one. Apple's documentation takes the conversion ("Casting any
    /// MTLVertexFormat to a float or half is valid", `MTLVertexAttributeDescriptor.format`) without
    /// saying what it reads: the value is our reading of a cast, and what the narrower formats read.
    /// Metal on an Apple M3 Max (macOS 27.0.1) makes no state of it: an accepted difference
    /// (docs/ACCEPTED-DIFFERENCES.md, Conversions).
    IntToFloat,
}

/// How `encoding`, the format of vertex attribute `attribute`, meets an attribute declared of
/// `class` ([`ClassMatch`]). A float-class format into an integer attribute is
/// `InvalidDescriptor(VertexAttribute)`: Metal refuses the pipeline (an Apple M3 Max), and Apple's
/// documentation states a normalized format's cast to be "only valid to float or half". A `bool`
/// attribute takes an unnormalized signed format of 8 or 16 bits and no other, as Metal does (the
/// conformance case `attribute-classes-of-bools`).
pub fn class_match(
    encoding: Encoding,
    class: AttributeClass,
    attribute: u32,
) -> Result<ClassMatch, Error> {
    match (class, encoding) {
        (AttributeClass::Float, e) if e.is_float() => Ok(ClassMatch::Same),
        (AttributeClass::Float, _) => Ok(ClassMatch::IntToFloat),
        (AttributeClass::Int, e) if !e.is_float() => Ok(ClassMatch::Same),
        (
            AttributeClass::Bool,
            Encoding::Int {
                bits: 8 | 16,
                signed: true,
                normalized: false,
                ..
            },
        ) => Ok(ClassMatch::Same),
        _ => Err(Error::InvalidDescriptor(DescriptorError::VertexAttribute {
            attribute,
        })),
    }
}

/// The encoding of `format`, whose bytes are those of its Vulkan format
/// ([`vk_vertex_format`]). Err: `Invalid`, a placeholder and not a format.
pub fn encoding(format: VertexFormat) -> Result<Encoding, Error> {
    use VertexFormat as V;
    Ok(match format {
        V::UChar4NormalizedBGRA => Encoding::Bgra8Unorm,
        V::Int1010102Normalized => Encoding::Rgb10A2 { signed: true },
        V::UInt1010102Normalized => Encoding::Rgb10A2 { signed: false },
        V::FloatRG11B10 => Encoding::Rg11B10Float,
        V::FloatRGB9E5 => Encoding::Rgb9E5Float,
        _ => {
            let own = vk_vertex_format(format)?;
            in_order(own).ok_or_else(|| {
                crate::error::invariant(format!("vertex format {format:?} maps to {own:?}"))
            })?
        }
    })
}

/// The encoding of `own`, a format of one to four components of one width in the order `x`, `y`,
/// `z`, `w`; `None` for a format of no such encoding.
fn in_order(own: vk::Format) -> Option<Encoding> {
    use vk::NumericFormat as N;
    let block = own.block()?;
    let bits = u8::try_from(block.component_bits?).ok()?;
    let count = u8::try_from(block.color_components.as_raw().count_ones()).ok()?;
    let int = |signed, normalized| Encoding::Int {
        bits,
        count,
        signed,
        normalized,
    };
    Some(match (block.color?, bits) {
        (N::Uint, _) => int(false, false),
        (N::Sint, _) => int(true, false),
        (N::Unorm, _) => int(false, true),
        (N::Snorm, _) => int(true, true),
        (N::Sfloat, 16) => Encoding::Half { count },
        (N::Sfloat, 32) => Encoding::Float { count },
        _ => return None,
    })
}

/// The element index of a pulled attribute's step.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Step {
    /// `VertexIndex`, the stage-IO object `index`.
    PerVertex { index: usize },
    /// `InstanceIndex` (object `index`) divided by `rate` from `base` (`None` for rate 1).
    PerInstance {
        index: usize,
        rate: u32,
        base: Option<usize>,
    },
    /// The attribute's offset alone.
    Constant,
    /// A kernel stage-in step by thread position in the grid on `axis` (0 `x`, 1 `y`): the stage-in
    /// region's origin plus the position divided by `rate`, clamped to the region's last element
    /// (`PushField::StageInRegionAddress`).
    Grid { axis: u8, rate: u32 },
    /// A kernel stage-in step through the index buffer on `axis`: the index at the thread position
    /// divided by `rate` and clamped to the region's last element, plus the region's origin.
    Indexed {
        axis: u8,
        rate: u32,
        index: IndexRead,
    },
}

/// The index read of an indexed kernel stage-in step: `bytes` (2 or 4) at the stepped and clamped
/// thread position times `bytes` in the index buffer at Metal kernel buffer index `buffer`, an
/// unsigned integer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct IndexRead {
    pub buffer: u32,
    pub bytes: u32,
}

impl IndexRead {
    /// The leaf the index is read as, on the byte path (a bind offset has no alignment the
    /// shader may assume).
    fn leaf(self) -> Leaf {
        Leaf {
            form: Form {
                held: Held::Int {
                    bits: (self.bytes * 8) as u8,
                    container: 32,
                },
                lanes: 1,
            },
            bytes: self.bytes,
            path: Path::Bytes,
            on_word: false,
        }
    }
}

/// Where a pulled read's layout stride comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Stride {
    /// The `u32` push field the consumer writes, the one each bind sets: a vertex layout's
    /// (`PushField::VertexBufferStride`) or a kernel stage-in layout's
    /// (`PushField::StageInStride`).
    Push(PushField),
    /// The layout's fixed one, from the descriptor.
    Static(u32),
}

impl Stride {
    /// The stride as a `u32` value.
    pub fn value(self, cx: &mut EmitCx<'_>, fb: &mut FunctionBuilder<'_>) -> BResult<SValue> {
        match self {
            Stride::Push(field) => cx.push_field(fb, field),
            Stride::Static(s) => fb.u32_value(s),
        }
    }
}

/// One planned pulled read: a parameter's value, fetched once at entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PulledRead {
    pub attribute: u32,
    pub encoding: Encoding,
    /// The Metal buffer index of the source buffer.
    pub buffer: u32,
    /// The attribute's byte offset in an element.
    pub offset: u32,
    pub step: Step,
    pub stride: Stride,
    /// The format's components are words, and every element lies a multiple of 4 bytes past the
    /// bind's address: whole words are loaded, from that address rounded down to a multiple of 4,
    /// as vertex input fetches them.
    pub aligned: bool,
    /// The parameter's form.
    pub form: Form,
}

impl PulledRead {
    /// An upper estimate of the SPIR-V words the fetch emits, once per attribute at entry (its uses
    /// read the held value and add nothing): the byte-path leaf, the offset and containment
    /// (through a view or the root entry of a device address, whichever the access family chooses),
    /// and the decode of four lanes at the cost of the bound on a half's decode (the dearest one)
    /// plus the conversion to the parameter's form.
    pub fn words(&self) -> u32 {
        let lane =
            64 + narrow::bits_words(Form {
                held: Held::Float(FloatFmt::Half),
                lanes: 1,
            }) + narrow::round_words(Form {
                lanes: 1,
                ..self.form
            });
        // A kernel step derives the thread position in the grid (the region arithmetic), divides
        // it by the step rate, clamps it to the stage-in region, reads its index the way it reads
        // the attribute, and adds the region's origin. Every step with an element checks its
        // reach.
        let element = match self.step {
            Step::Grid { .. } => GRID_POSITION_WORDS + REGION_AXIS_WORDS + REACH_WORDS + 16,
            Step::Indexed { index, .. } => {
                GRID_POSITION_WORDS + REGION_AXIS_WORDS + REACH_WORDS + index.leaf().cost() + 192
            }
            Step::PerVertex { .. } | Step::PerInstance { .. } => REACH_WORDS,
            Step::Constant => 0,
        };
        self.encoding.leaf().cost() + 4 * lane + 160 + element
    }
}

/// An upper bound of the words that derive the thread position in the grid in a kernel: the
/// `DispatchRegion` read and unpacking, the threadgroup position, and the position in the
/// threadgroup, unflattened in the flattened tiers (`dispatch::KernelDecl::value`).
const GRID_POSITION_WORDS: u32 = 400;

/// An upper bound of the words of a pulled read's reach (`within_reach` and
/// `pulled::prepare_within`): the product and its halves, the comparisons and their conjunction,
/// the select, and their constants.
const REACH_WORDS: u32 = 96;

/// An upper bound of the words of a step's clamp to the stage-in region (`region_axis`): the
/// region's push-field read, its origin and size, the size less 1, the `UMin`, and the origin's
/// add, with their constants.
const REGION_AXIS_WORDS: u32 = 64;

/// The Metal slot of source buffer `buffer` of a function of `stage`: a vertex buffer of a
/// vertex function (post-tessellation ones included), a kernel buffer of a kernel.
pub fn slot(stage: Stage, buffer: u32) -> SlotRef {
    SlotRef {
        stage,
        class: SlotClass::Buffer,
        index: buffer,
    }
}

/// The stride a pulled attribute of the layout of vertex buffer `buffer` is fetched at: `fixed`,
/// the descriptor's, or the one each bind sets, which the consumer pushes.
pub fn layout_stride(cx: &mut SelectCx<'_>, buffer: u32, fixed: Option<u32>) -> Stride {
    match fixed {
        Some(stride) => Stride::Static(stride),
        None => {
            let field = PushField::VertexBufferStride(buffer);
            cx.push.insert(field);
            Stride::Push(field)
        }
    }
}

/// Plan the pulled read of attribute `attribute` (fetched by `fetch`) into a parameter of form
/// `form`: its step and the push fields it needs. Its source buffer is recorded
/// in [`super::StageIoPlan::buffers`]; the access family chooses that buffer's slot.
pub(super) fn select(
    cx: &mut SelectCx<'_>,
    attribute: u32,
    fetch: VertexFetch,
    form: Form,
) -> Result<PulledRead, Error> {
    let VertexFetch::Pulled {
        format,
        buffer_index: buffer,
        offset,
        step_function,
        step_rate,
        stride,
    } = fetch
    else {
        return Err(cx.invariant("a fixed-function attribute planned as pulled"));
    };
    let encoding = encoding(format)?;
    class_match(encoding, AttributeClass::of(form), attribute)?;
    decode_notes(cx, encoding, form);
    let s = slot(Stage::Vertex, buffer);
    let divided = step_function == VertexStepFunction::PerInstance && step_rate > 1;
    if divided {
        draw_bases_enabled(cx)?;
    }
    let sp = &mut cx.families.stage_io;
    let step = match step_function {
        VertexStepFunction::PerVertex => Step::PerVertex {
            index: builtin(
                sp,
                crate::spv::BuiltIn::VertexIndex,
                IoDir::Input,
                Shape::U32,
                StageBuiltin::VertexIndex,
            ),
        },
        VertexStepFunction::PerInstance => {
            if step_rate == 0 {
                return Err(Error::InvalidDescriptor(DescriptorError::VertexStepRate {
                    step_rate,
                }));
            }
            let index = builtin(
                sp,
                crate::spv::BuiltIn::InstanceIndex,
                IoDir::Input,
                Shape::U32,
                StageBuiltin::InstanceIndex,
            );
            let base = divided.then(|| {
                builtin(
                    sp,
                    crate::spv::BuiltIn::BaseInstance,
                    IoDir::Input,
                    Shape::U32,
                    StageBuiltin::BaseInstance,
                )
            });
            Step::PerInstance {
                index,
                rate: step_rate,
                base,
            }
        }
        VertexStepFunction::Constant => Step::Constant,
        VertexStepFunction::PerPatch | VertexStepFunction::PerPatchControlPoint => {
            return Err(Unsupported::tessellation(TessellationCause::PatchStep).into())
        }
    };
    let stride = layout_stride(cx, buffer, stride);
    // A view's read adds the bind residual; `access::finish_slots` drops the field for a source
    // buffer it reaches by device address, as for any slot.
    cx.push.insert(PushField::SlotBindOffset(s));
    // The fetch reads at the vertex's or instance's offset, which is not a translation-time
    // constant, or at a constant step's, which is checked too (`access::pulled`).
    crate::lower::access::note_variable(cx, s, false, true);
    // The access family chooses the source buffer's slot and its descriptor.
    let sp = &mut cx.families.stage_io;
    sp.buffers.insert(buffer);
    // Link checks the projection it pipelines against this record.
    if let Err(at) = sp
        .interface
        .pulled
        .binary_search_by_key(&attribute, |p| p.index)
    {
        let input = PulledInput::new(attribute, super::plan::io_type(form), fetch);
        sp.interface.pulled.insert(at, input);
    }
    Ok(PulledRead {
        attribute,
        encoding,
        buffer,
        offset,
        step,
        stride,
        aligned: matches!(stride, Stride::Static(s) if s % 4 == 0)
            && offset % 4 == 0
            && vertex_alignment(format)? == 4,
        form,
    })
}

/// The element index `base + (instance - base) / rate` (wrapping `u32`; `rate > 0`).
pub fn divided(
    fb: &mut FunctionBuilder<'_>,
    instance: SValue,
    base: SValue,
    rate: u32,
) -> BResult<SValue> {
    let d = fb.binary(BinOp::ISub, instance, base)?;
    let r = fb.u32_value(rate)?;
    let q = fb.binary(BinOp::UDiv, d, r)?;
    fb.binary(BinOp::IAdd, base, q)
}

/// The Metal displacement `element · stride + offset` from the bind offset (wrapping `u32`); the
/// offset alone without an element.
pub fn displacement(
    fb: &mut FunctionBuilder<'_>,
    element: Option<(SValue, SValue)>,
    offset: u32,
) -> BResult<SValue> {
    let at = match element {
        Some((e, stride)) => fb.binary(BinOp::IMul, e, stride)?,
        None => return fb.u32_value(offset),
    };
    if offset == 0 {
        return Ok(at);
    }
    let o = fb.u32_value(offset)?;
    fb.binary(BinOp::IAdd, at, o)
}

/// Fetch `encoding` through `read` (a source-buffer read of the format's store size,
/// `access::pulled`) and decode it into form `form` (see the module docs).
pub fn fetch_from(
    fb: &mut FunctionBuilder<'_>,
    read: SourceRead,
    encoding: Encoding,
    form: Form,
) -> BResult<SValue> {
    let raw = read.load(fb, &encoding.leaf())?;
    decode(fb, encoding, form, raw)
}

pub(super) fn u32_scalar() -> Form {
    Form {
        held: Held::Int {
            bits: 32,
            container: 32,
        },
        lanes: 1,
    }
}

fn f32_scalar() -> Form {
    Form {
        held: Held::Float(FloatFmt::F32),
        lanes: 1,
    }
}

/// Bits `[at, at + width)` of the `u32` `w`.
fn field(fb: &mut FunctionBuilder<'_>, w: SValue, at: u32, width: u32) -> BResult<SValue> {
    let x = if at == 0 {
        w
    } else {
        let s = fb.u32_value(at)?;
        fb.binary(BinOp::ShiftRightLogical, w, s)?
    };
    if at + width >= 32 {
        return Ok(x);
    }
    let m = fb.u32_value((1u32 << width) - 1)?;
    fb.binary(BinOp::BitwiseAnd, x, m)
}

/// What a normalized `bits`-bit field's code is multiplied by before its conversion to `float`:
/// `m`, for which [`normalized`]'s one product is the correctly rounded quotient `c / d` at every code
/// `c` of largest code `d`.
///
/// `m · d` is less than `2^24`, so `float(m · c)` is exact, and the product before its rounding is
/// off the quotient by the constant's own error alone. The `f32` nearest `1 / (m · d)` lies nearer
/// to it, relatively, than any quotient lies to a midpoint between two `f32`s, so the product's
/// one rounding to nearest is the quotient's:
///
/// | field | `m` | the constant's error | a quotient's distance from a midpoint |
/// |---|---|---|---|
/// | unsigned 8-bit | 341 | `2^-40` | at least `2^-32` |
/// | signed 8-bit | 31 | `2^-35` | at least `2^-32` |
/// | unsigned 10-bit | 1025 | `2^-40` | at least `2^-35` |
/// | signed 16-bit | 73 | `2^-45` | at least `2^-41` |
///
/// The others take their code as it is (1). A 2-bit field's product is exact at every code, and Metal
/// computes a signed 10-bit field as that product. An unsigned 16-bit field has no such `m`: of the
/// 256 that keep `m · d` below `2^24`, none gives a constant whose products are all the quotients.
const fn multiplier(bits: u8, signed: bool) -> u32 {
    match (bits, signed) {
        (8, false) => 341,
        (8, true) => 31,
        (10, false) => 1025,
        (16, true) => 73,
        _ => 1,
    }
}

/// The float of a normalized `bits`-bit field `c` (zero-extended in a `u32`, `bits <= 16`, as in
/// every normalized vertex format), whose largest code is `d` (`2^b - 1`, signed `2^(b-1) - 1`): the
/// device's product `float(m · c) · float(1 / (m · d))`, `m` the field's [`multiplier`], of the
/// sign-extended code and at least `-1` where signed, rounded once to `float`. Metal's fetch
/// answers the correctly rounded quotient `c / d` (signed `max(c / d, -1)`), and so does the product,
/// but at 512 codes of an unsigned 16-bit field, one `f32` ulp low ([`decode_notes`] records
/// `PrecisionNote::DeviceVertexConversion`); an `Int1010102Normalized` 10-bit field is Metal's own
/// product `float(c) · float(1 / 511)`.
///
/// It is one `OpFMul` decorated `NoContraction`. Vulkan rounds `OpFMul` correctly (to nearest even
/// under `RoundingModeRTE`, else in the device's rounding mode) and `OpFDiv` only within 2.5 ulp
/// (the specification's "Precision and Operation of SPIR-V Instructions"), so a division is not
/// exact. A sum of the code's products with two parts of `1 / d` is the quotient too, but Intel's
/// Windows driver for the UHD Graphics 630 (101.2140) joins the products into one, whose rounding
/// is the miss, whatever their `NoContraction`; one product leaves nothing to join.
fn normalized(fb: &mut FunctionBuilder<'_>, c: SValue, bits: u8, signed: bool) -> BResult<SValue> {
    let (v, d, op) = if signed {
        let field = u32_scalar().with(Held::Int {
            bits,
            container: 32,
        });
        let v = ops::sext(fb, field, c)?;
        (v, (1u32 << (bits - 1)) - 1, ConvOp::ConvertSToF)
    } else {
        (c, (1u32 << bits) - 1, ConvOp::ConvertUToF)
    };
    let m = multiplier(bits, signed);
    let v = if m == 1 {
        v
    } else {
        let k = fb.u32_value(m)?;
        fb.binary(BinOp::IMul, v, k)?
    };
    let ft = ops::ty(fb, f32_scalar())?;
    let f = fb.convert(op, v, ft)?;
    let r = u64::from((1.0f32 / (m * d) as f32).to_bits());
    let r = ops::splat(fb, f32_scalar(), r)?;
    let q = fb.binary_with(BinOp::FMul, f, r, Contraction::Forbidden)?;
    if !signed {
        return Ok(q);
    }
    let minus_one = ops::fsplat(fb, f32_scalar(), -1.0)?;
    fb.glsl(GlslOp::FMax, &[q, minus_one])
}

/// The `f32` of half bits `h`: the device's widening of them (`narrow::from_bits`), the `half`'s
/// value but for a NaN's bits and, on a device that may flush 16-bit denormals, a denormal, which
/// the module records (`PrecisionNote::NativeNanEncoding`, `NativeHalfConversion`).
fn half(fb: &mut FunctionBuilder<'_>, h: SValue) -> BResult<SValue> {
    narrow::from_bits(
        fb,
        Form {
            held: Held::Float(FloatFmt::Half),
            lanes: 1,
        },
        h,
    )
}

/// One decoded component: a `u32` (integer formats) or an `f32` (float formats).
fn components(fb: &mut FunctionBuilder<'_>, e: Encoding, raw: SValue) -> BResult<Vec<SValue>> {
    let lanes = usize::from(e.raw().lanes);
    let mut lane = Vec::with_capacity(lanes);
    for i in 0..lanes {
        lane.push(if lanes == 1 {
            raw
        } else {
            fb.composite_extract(raw, &[i as u32])?
        });
    }
    let mut out = Vec::with_capacity(4);
    match e {
        Encoding::Int {
            bits,
            signed,
            normalized: norm,
            ..
        } => {
            for c in lane {
                out.push(if norm {
                    normalized(fb, c, bits, signed)?
                } else if signed {
                    let f = u32_scalar().with(Held::Int {
                        bits,
                        container: 32,
                    });
                    ops::sext(fb, f, c)?
                } else {
                    c
                });
            }
        }
        Encoding::Half { .. } => {
            for c in lane {
                out.push(half(fb, c)?);
            }
        }
        Encoding::Float { .. } => {
            let ft = ops::ty(fb, f32_scalar())?;
            for c in lane {
                out.push(fb.convert(ConvOp::Bitcast, c, ft)?);
            }
        }
        Encoding::Bgra8Unorm => {
            for i in [2usize, 1, 0, 3] {
                let c = *lane
                    .get(i)
                    .ok_or(BuildError::Dangling(Dangling::Value(raw)))?;
                out.push(normalized(fb, c, 8, false)?);
            }
        }
        Encoding::Rgb10A2 { signed } => {
            for (at, width) in [(0, 10u8), (10, 10), (20, 10), (30, 2)] {
                let c = field(fb, raw, at, u32::from(width))?;
                out.push(normalized(fb, c, width, signed)?);
            }
        }
        Encoding::Rg11B10Float => {
            // An unsigned 11-bit (10-bit) float is the half whose bits are it shifted left by 4
            // (5): the same exponent field and bias, the mantissa's low bits zero.
            for (at, width, up) in [(0, 11, 4), (11, 11, 4), (22, 10, 5)] {
                let c = field(fb, raw, at, width)?;
                let s = fb.u32_value(up)?;
                let h = fb.binary(BinOp::ShiftLeftLogical, c, s)?;
                out.push(half(fb, h)?);
            }
        }
        Encoding::Rgb9E5Float => {
            // `2^(e - 24)` is the normal `f32` with biased exponent `e + 103`; the product with
            // a 9-bit mantissa is exact.
            let e = field(fb, raw, 27, 5)?;
            let k = fb.u32_value(103)?;
            let e = fb.binary(BinOp::IAdd, e, k)?;
            let k = fb.u32_value(23)?;
            let e = fb.binary(BinOp::ShiftLeftLogical, e, k)?;
            let ft = ops::ty(fb, f32_scalar())?;
            let scale = fb.convert(ConvOp::Bitcast, e, ft)?;
            for at in [0, 9, 18] {
                let m = field(fb, raw, at, 9)?;
                let m = fb.convert(ConvOp::ConvertUToF, m, ft)?;
                out.push(fb.binary_with(BinOp::FMul, m, scale, Contraction::Forbidden)?);
            }
        }
    }
    Ok(out)
}

/// Record the precision notes of the module's decode ([`decode`]) of an attribute of `encoding`
/// read into `form`, at every pulled read: a vertex function's ([`select`]), a kernel's
/// `[[stage_in]]` attribute's (`super::stage_in`) and a post-tessellation function's
/// (`lower::tessellation`), on every profile.
///
/// - `PrecisionNote::DeviceNanEncoding` where the encoding is a narrow float's
///   ([`Encoding::widens_narrow_float`]) read as `float` lanes: Metal's fetch answers its
///   canonical NaN, sign and payload dropped, where the decode, the device's widening of the 16-,
///   11- or 10-bit field as a half's bits, answers a NaN of the device's bits. A `half` read
///   stored unchanged keeps the field's own bits, as Metal's does.
/// - `PrecisionNote::DeviceVertexConversion` where the decode's normalized product
///   ([`normalized`]) differs from Metal's fetch at some code ([`product_differs`]): the product
///   is the module's arithmetic, not the fixed-function conversion.
pub(crate) fn decode_notes(cx: &mut SelectCx<'_>, encoding: Encoding, form: Form) {
    use crate::pipeline::artifact::PrecisionNote;
    if encoding.widens_narrow_float() && form.float_fmt() == Some(FloatFmt::F32) {
        cx.precision.insert(PrecisionNote::DeviceNanEncoding);
    }
    if product_differs(encoding, form) {
        cx.precision.insert(PrecisionNote::DeviceVertexConversion);
    }
}

/// Whether the normalized product ([`normalized`]) of a field of `encoding`, read into `form`,
/// differs from Metal's fetch at some code. Into a `float`, an unsigned 16-bit field's alone, one
/// ulp low at 512 of its 65,536 codes; every other field's is Metal's value. Into a `half`, a
/// 16-bit field's, its `float` rounded to `half` again, one `half` ulp from Metal's quotient rounded
/// once at codes 65455 and 65519 unsigned, 32759 and -32759 signed; an 8-, 10- or 2-bit field's
/// product rounds to Metal's `half` at every code.
fn product_differs(encoding: Encoding, form: Form) -> bool {
    match form.float_fmt() {
        Some(FloatFmt::F32) => matches!(
            encoding,
            Encoding::Int {
                bits: 16,
                signed: false,
                normalized: true,
                ..
            }
        ),
        Some(FloatFmt::Half) => matches!(
            encoding,
            Encoding::Int {
                bits: 16,
                normalized: true,
                ..
            }
        ),
        // A `bfloat`'s product rounds to the quotient's `bfloat` at every code.
        _ => false,
    }
}

/// The value of form `form` of the raw bytes `raw` of `encoding` (see the module docs).
pub fn decode(
    fb: &mut FunctionBuilder<'_>,
    encoding: Encoding,
    form: Form,
    raw: SValue,
) -> BResult<SValue> {
    let mut comps = components(fb, encoding, raw)?;
    // An integer format read into a float parameter (`ClassMatch::IntToFloat`): each extended
    // component's value as an `f32`, exact for the 8- and 16-bit formats.
    if let (Encoding::Int { signed, .. }, true) =
        (encoding, !encoding.is_float() && form.is_float())
    {
        let op = if signed {
            ConvOp::ConvertSToF
        } else {
            ConvOp::ConvertUToF
        };
        let ft = ops::ty(fb, f32_scalar())?;
        for c in &mut comps {
            *c = fb.convert(op, *c, ft)?;
        }
    }
    let scalar = Form { lanes: 1, ..form };
    let exact_half =
        matches!(encoding, Encoding::Half { .. }) && form.float_fmt() == Some(FloatFmt::Half);
    let mut lanes = Vec::with_capacity(usize::from(form.lanes));
    for i in 0..usize::from(form.lanes) {
        let v = if form.is_float() {
            let v = match comps.get(i) {
                Some(v) => *v,
                None => ops::fsplat(fb, f32_scalar(), if i == 3 { 1.0 } else { 0.0 })?,
            };
            // A half component read into a half parameter is already a half value.
            if exact_half {
                v
            } else {
                narrow::round(fb, scalar, v)?
            }
        } else {
            let v = match comps.get(i) {
                Some(v) => *v,
                None => fb.u32_value(u32::from(i == 3))?,
            };
            if form.is_bool() {
                let one = fb.u32_value(1)?;
                let bit = fb.binary(BinOp::BitwiseAnd, v, one)?;
                let zero = fb.u32_value(0)?;
                fb.binary(BinOp::INotEqual, bit, zero)?
            } else {
                ops::mask(fb, scalar, v)?
            }
        };
        lanes.push(v);
    }
    if form.lanes == 1 {
        return lanes
            .first()
            .copied()
            .ok_or(BuildError::Dangling(Dangling::Value(raw)));
    }
    let t = ops::ty(fb, form)?;
    fb.composite_construct(t, &lanes)
}

/// The `u32` builtin of stage-IO object `index` as Metal states it: the command's, where the
/// function reads its draw's from a command's record (`super::record`), else the draw's own.
pub(super) fn load_builtin(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    index: usize,
) -> BResult<SValue> {
    match super::record::builtin_value(cx, fb, index)? {
        Some(v) => Ok(v),
        None => load_raw_builtin(cx, fb, index),
    }
}

/// Load the `u32` builtin of stage-IO object `index`, the Vulkan draw's.
pub(super) fn load_raw_builtin(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    index: usize,
) -> BResult<SValue> {
    let g = super::global(cx, index)?;
    let p = fb.module().global_value(g)?;
    fb.load(p, MemAccess::default())
}

/// Component `axis` of the kernel's thread position in the grid divided by step rate `rate`
/// (`rate > 0`; a rate of 0 is an invalid descriptor, `super::stage_in`).
fn stepped_position(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    axis: u8,
    rate: u32,
) -> BResult<SValue> {
    let p = dispatch::grid_position(cx, fb)?;
    let at = fb.composite_extract(p, &[u32::from(axis)])?;
    match rate {
        1 => Ok(at),
        rate => {
            let r = fb.u32_value(rate)?;
            fb.binary(BinOp::UDiv, at, r)
        }
    }
}

/// The stage-in region's origin on `axis` and its last element's position from it, its size
/// less 1: the step's position clamps to it, and a size of 0 wraps to `u32::MAX`, which clamps
/// nothing, as Metal reads such a region.
fn region_axis(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    axis: u8,
) -> BResult<(SValue, SValue)> {
    let origin = super::stage_in::region_word(cx, fb, u32::from(axis))?;
    let size = super::stage_in::region_word(cx, fb, 3 + u32::from(axis))?;
    let one = fb.u32_value(1)?;
    Ok((origin, fb.binary(BinOp::ISub, size, one)?))
}

/// The value of pulled read `r`, fetched in the open block.
pub(super) fn emit(
    cx: &mut EmitCx<'_>,
    fb: &mut FunctionBuilder<'_>,
    r: &PulledRead,
) -> BResult<SValue> {
    let element = match r.step {
        Step::Grid { axis, rate } => {
            let stepped = stepped_position(cx, fb, axis, rate)?;
            let (origin, last) = region_axis(cx, fb, axis)?;
            let within = fb.glsl(GlslOp::UMin, &[stepped, last])?;
            Some(fb.binary(BinOp::IAdd, origin, within)?)
        }
        Step::Indexed { axis, rate, index } => {
            let stepped = stepped_position(cx, fb, axis, rate)?;
            let (origin, last) = region_axis(cx, fb, axis)?;
            let within = fb.glsl(GlslOp::UMin, &[stepped, last])?;
            let n = fb.u32_value(index.bytes)?;
            let m = fb.binary(BinOp::IMul, within, n)?;
            let read = pulled::prepare(cx, fb, index.buffer, m, index.bytes)?;
            let element = read.load(fb, &index.leaf())?;
            Some(fb.binary(BinOp::IAdd, element, origin)?)
        }
        Step::PerVertex { index }
        | Step::PerInstance {
            index, base: None, ..
        } => Some(load_builtin(cx, fb, index)?),
        Step::PerInstance {
            index,
            rate,
            base: Some(base),
        } => {
            let instance = load_builtin(cx, fb, index)?;
            let base = load_builtin(cx, fb, base)?;
            Some(divided(fb, instance, base, rate)?)
        }
        Step::Constant => None,
    };
    let element = match element {
        Some(e) => Some((e, r.stride.value(cx, fb)?)),
        None => None,
    };
    let n = r.encoding.bytes();
    if r.aligned {
        let fits = match (element, r.stride) {
            (Some((e, _)), Stride::Static(s)) => within_buffers(fb, e, s, r.offset, n)?,
            _ => None,
        };
        let m = displacement(fb, element, r.offset)?;
        let read = pulled::prepare_words(cx, fb, r.buffer, m, fits, n)?;
        let leaf = Leaf {
            path: Path::Aligned,
            on_word: true,
            ..r.encoding.leaf()
        };
        let raw = read.load(fb, &leaf)?;
        return decode(fb, r.encoding, r.form, raw);
    }
    // An element reads Metal's 64-bit displacement, which the `u32` one below wraps.
    let fits = match element {
        Some((e, s)) => within_reach(fb, e, s, r.stride, r.offset, n)?,
        None => None,
    };
    let m = displacement(fb, element, r.offset)?;
    let read = match fits {
        Some(fits) => pulled::prepare_within(cx, fb, r.buffer, m, fits, n)?,
        None => pulled::prepare(cx, fb, r.buffer, m, n)?,
    };
    fetch_from(fb, read, r.encoding, r.form)
}

/// Whether the `n` bytes of a pulled read at element `e` of stride `s` (the value of
/// `stride`) and attribute offset `offset` lie in the first `2^32` bytes from the bind offset,
/// as Metal's 64-bit displacement `e · s + offset` places them: `e · s + offset + n <= 2^32`,
/// exactly, which the `u32` displacement's wrap cannot say. `None` where every element's do (a
/// fixed stride of 0).
fn within_reach(
    fb: &mut FunctionBuilder<'_>,
    e: SValue,
    s: SValue,
    stride: Stride,
    offset: u32,
    n: u32,
) -> BResult<Option<SValue>> {
    // `e · s` may take `room` bytes; an offset and size past `2^32` leave none, so no element fits.
    let Some(room) = (1u64 << 32).checked_sub(u64::from(offset) + u64::from(n)) else {
        let ty = fb.module().ty(Type::Bool)?;
        let c = fb.module().scalar_const(ty, 0)?;
        return fb.module().const_value(c).map(Some);
    };
    // At most `2^32 - 1`: a format takes at least one byte.
    let room = room as u32;
    match stride {
        Stride::Static(0) => Ok(None),
        // `e · s <= room` exactly when `e <= floor(room / s)`.
        Stride::Static(s) => {
            let most = fb.u32_value(room / s)?;
            fb.binary(BinOp::ULessThanEqual, e, most).map(Some)
        }
        Stride::Push(_) => {
            // By the 64-bit product, and not as `e <= room / s`: with a room of `2^32 - 1`, a
            // one-byte format's at offset 0, that is a test for the product's overflow by a
            // division, for which NVIDIA's compiler gives up on the whole function ("NVVM
            // compilation failed: 3", driver 615.71.09 on an RTX 5080).
            let product = fb.binary(BinOp::UMulExtended, e, s)?;
            let (low, high) = (
                fb.composite_extract(product, &[0])?,
                fb.composite_extract(product, &[1])?,
            );
            let (zero, room) = (fb.u32_value(0)?, fb.u32_value(room)?);
            let narrow = fb.binary(BinOp::IEqual, high, zero)?;
            let within = fb.binary(BinOp::ULessThanEqual, low, room)?;
            fb.binary(BinOp::LogicalAnd, narrow, within).map(Some)
        }
    }
}

/// Whether the `n` bytes at element `e` of the fixed stride `s` and attribute offset `offset` end
/// within the first `2^31` bytes from the bind offset, which no buffer the runtime makes passes:
/// where they do not, the read is outside its buffer, and the `u32` displacement may have wrapped.
/// `None` where every element's do.
fn within_buffers(
    fb: &mut FunctionBuilder<'_>,
    e: SValue,
    s: u32,
    offset: u32,
    n: u32,
) -> BResult<Option<SValue>> {
    let room = (1u64 << 31).saturating_sub(u64::from(offset) + u64::from(n)) as u32;
    match room.checked_div(s) {
        None => Ok(None),
        Some(most) => {
            let most = fb.u32_value(most)?;
            fb.binary(BinOp::ULessThanEqual, e, most).map(Some)
        }
    }
}

/// A reference decoder for the tests: the component values the decode answers for `bytes` of
/// `encoding` (missing ones `(0, 0, 0, 1)`), each as an `f64` for a float format or the
/// sign-extended `u32` bits for an integer one. They are Metal's, a normalized field's the correctly
/// rounded quotient of its code and its maximum, but an unsigned 16-bit field's, the product of its
/// code and its maximum's reciprocal ([`normalized`]), within one `f32` ulp of that quotient. Metal
/// computes a signed 10-bit field as such a product.
#[cfg(test)]
pub(crate) fn reference(encoding: Encoding, bytes: &[u8]) -> [f64; 4] {
    use crate::lower::arith::legal::f16_to_f64;
    let byte = |i: usize| u32::from(bytes.get(i).copied().unwrap_or(0));
    let word = |i: usize| byte(i) | byte(i + 1) << 8 | byte(i + 2) << 16 | byte(i + 3) << 24;
    let sx = |v: u32, bits: u32| -> i64 {
        if bits >= 32 {
            i64::from(v as i32)
        } else {
            let s = 32 - bits;
            i64::from(((v << s) as i32) >> s)
        }
    };
    let norm = |v: u32, bits: u32, signed: bool| -> f64 {
        let (c, d) = if signed {
            (sx(v, bits), (1u32 << (bits - 1)) - 1)
        } else {
            (i64::from(v), (1u32 << bits) - 1)
        };
        f64::from(match (bits, signed) {
            (16, false) | (10, true) => (c as f32 * (1.0 / d as f32)).max(-1.0),
            // The `f64` quotient's rounding to `f32` is the correctly rounded one.
            _ => (c as f64 / f64::from(d)).max(-1.0) as f32,
        })
    };
    let small_float = |v: u32, mbits: u32| -> f64 {
        let e = (v >> mbits) & 0x1F;
        let m = f64::from(v & ((1 << mbits) - 1));
        let scale = f64::from(1u32 << mbits);
        match e {
            0 => m / scale * 2f64.powi(-14),
            31 if m == 0.0 => f64::INFINITY,
            31 => f64::NAN,
            _ => (1.0 + m / scale) * 2f64.powi(e as i32 - 15),
        }
    };
    let mut out = [0.0, 0.0, 0.0, 1.0];
    match encoding {
        Encoding::Int {
            bits,
            count,
            signed,
            normalized: n,
        } => {
            let w = u32::from(bits / 8);
            for (i, o) in out.iter_mut().enumerate().take(usize::from(count)) {
                let mut v = 0u32;
                for b in 0..w {
                    v |= byte(i * w as usize + b as usize) << (8 * b);
                }
                *o = if n {
                    norm(v, u32::from(bits), signed)
                } else if signed {
                    f64::from(sx(v, u32::from(bits)) as u32)
                } else {
                    f64::from(v)
                };
            }
        }
        Encoding::Half { count } => {
            for (i, o) in out.iter_mut().enumerate().take(usize::from(count)) {
                *o = f16_to_f64((byte(2 * i) | byte(2 * i + 1) << 8) as u16);
            }
        }
        Encoding::Float { count } => {
            for (i, o) in out.iter_mut().enumerate().take(usize::from(count)) {
                *o = f64::from(f32::from_bits(word(4 * i)));
            }
        }
        Encoding::Bgra8Unorm => {
            for (o, i) in out.iter_mut().zip([2usize, 1, 0, 3]) {
                *o = norm(byte(i), 8, false);
            }
        }
        Encoding::Rgb10A2 { signed } => {
            let w = word(0);
            for (o, (at, width)) in out.iter_mut().zip([(0, 10), (10, 10), (20, 10), (30, 2)]) {
                *o = norm((w >> at) & ((1 << width) - 1), width, signed);
            }
        }
        Encoding::Rg11B10Float => {
            let w = word(0);
            out[0] = small_float(w & 0x7FF, 6);
            out[1] = small_float((w >> 11) & 0x7FF, 6);
            out[2] = small_float(w >> 22, 5);
        }
        Encoding::Rgb9E5Float => {
            let w = word(0);
            let e = (w >> 27) as i32;
            for (i, o) in out.iter_mut().take(3).enumerate() {
                *o = f64::from((w >> (9 * i)) & 0x1FF) * 2f64.powi(e - 24);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests;
