//! `stencil-cleared-where-freed-targets-lay`: a stencil target made after two others of its size were
//! let go of, whose memory a device may hand it: a `Stencil8` target a pass cleared, then a colour one
//! a white triangle covered. The last is a `Stencil8` one again, which a pass clears to 0. A row, one
//! for each format of the colour target, states every value the last holds.
//!
//! Metal holds 0 alone, the only value a command wrote: `MTLLoadActionClear` gives every sample of an
//! attachment its clear value at the start of the pass, whatever its memory held, and
//! `MTLStoreActionStore` keeps it. A blit reads it back.
//!
//! `stencil-cleared-over-white-targets-of-its-heap`: the same with both targets at the start of a
//! placement heap: the colour one let go of before the stencil one is placed; both alive, the
//! stencil one cleared before the colour one is drawn and after, in a command buffer each and in
//! one. Metal's documentation does not say what a texture holds once another's bytes were written
//! over its own; the clear defines every sample: 0 alone.
//!
//! # Why this family is safe
//!
//! Each row is three passes over targets of 256 by 256 texels, of one draw in all. The heap's
//! hazards are tracked.

use crate::case::{Abort, Handle};
use crate::function_facts::{ConstantAt, ConstantValue};
use crate::heap_query::HeapSpec;
use crate::render::{
    ColorState, PassColor, PassStencil, Released, RenderPass, RenderPipelineSpec, RenderStep,
    RenderWork, StageFunction, TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::transcript::{Element, Value};
use crate::values::HazardTrackingMode;
use crate::values::StoreAction;
use crate::work::Storage;
use metal2vulkan::metal::{DataType, PixelFormat, PrimitiveType};
use std::collections::BTreeSet;

const FIXTURE: &str = "forms/option_pairs_transfer";
const SIZE: [u32; 2] = [256; 2];

/// The heap's bytes: past a target of four bytes a texel and what a device adds to it.
const HEAP: u64 = 1 << 20;

/// The code the fixture draws white for: the top four bits of its hash are ones.
const WHITE: u32 = 8;

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    let freed = Scene::new("stencil-cleared-where-freed-targets-lay", |b| {
        for (name, format) in [
            ("after-r8", PixelFormat::R8Unorm),
            ("after-rg8", PixelFormat::RG8Unorm),
            ("after-rgba8", PixelFormat::RGBA8Unorm),
        ] {
            b.row(name, |b| after_freed(b, format));
        }
    });
    let heap = Scene::new("stencil-cleared-over-white-targets-of-its-heap", |b| {
        for (name, format, how) in [
            ("after-r8-let-go", PixelFormat::R8Unorm, How::LetGo),
            ("after-rgba8-let-go", PixelFormat::RGBA8Unorm, How::LetGo),
            ("over-r8", PixelFormat::R8Unorm, How::Apart),
            ("over-rgba8", PixelFormat::RGBA8Unorm, How::Apart),
            ("over-r8-in-one", PixelFormat::R8Unorm, How::Together),
            ("over-rgba8-in-one", PixelFormat::RGBA8Unorm, How::Together),
        ] {
            b.row(name, |b| in_heap(b, format, how));
        }
    });
    vec![freed, heap]
}

/// How the two targets at the start of a heap follow one another.
#[derive(Clone, Copy, PartialEq, Eq)]
enum How {
    /// The colour one is let go of before the stencil one is placed.
    LetGo,
    /// Both alive, each pass in a command buffer of its own.
    Apart,
    /// Both alive, the three passes in one command buffer.
    Together,
}

/// A pass that clears `target`, a stencil one, to 0 and keeps it.
fn cleared(target: Handle) -> RenderWork {
    let stencil = PassStencil::cleared(target, 0).stored(StoreAction::Store);
    RenderWork::Pass(RenderPass::clearing(Vec::new()).with_stencil(stencil))
}

/// The pipeline that draws white into a target of `format`.
fn whitening(b: &mut Bench<'_>, format: PixelFormat) -> Result<Handle, Abort> {
    // One code for the whole target, of no volume.
    let word = |index, value: u32| ConstantValue {
        at: ConstantAt::Index(index),
        data_type: DataType::UInt,
        bytes: value.to_le_bytes().to_vec(),
    };
    let constants = [
        ConstantValue::bool_at(8, false),
        word(9, 0),
        word(10, SIZE[0]),
    ];
    let colors = [Some(ColorState::new(format))];
    let whitening = RenderPipelineSpec::of(
        StageFunction::named("pick_whole"),
        Some(StageFunction::named("pick_float").specialized(&constants)),
        &colors,
    );
    b.pipeline(FIXTURE, &whitening)
}

/// A pass that clears `target`, a colour one, to 0 and covers it with a triangle by `whitening`.
fn whitened(b: &mut Bench<'_>, target: Handle, whitening: Handle) -> Result<RenderWork, Abort> {
    let pass = RenderPass::clearing(vec![PassColor::cleared(target, [0.0; 4])]);
    Ok(RenderWork::Pass(pass.drawing(vec![
        RenderStep::Pipeline(whitening),
        RenderStep::fragment_buffer(b.words(&[WHITE])?, 0),
        draw(PrimitiveType::Triangle, 3),
    ])))
}

/// A colour target of `format` that shaders may write.
fn written(format: PixelFormat) -> TargetSpec {
    TargetSpec {
        shader_write: true,
        ..TargetSpec::read(format, SIZE)
    }
}

/// Every value `target`, a stencil one, holds.
fn shows(b: &mut Bench<'_>, target: Handle) -> Result<(), Abort> {
    let held = b.texels(target, SIZE, Element::U8, 1)?;
    let values: BTreeSet<u8> = held.into_iter().collect();
    let values = values.into_iter().map(|value| Value::Uint(value.into()));
    b.shows_value("values of the stencil", Value::List(values.collect()));
    Ok(())
}

fn after_freed(b: &mut Bench<'_>, format: PixelFormat) -> Result<(), Abort> {
    let whitening = whitening(b, format)?;
    // Each target is made once the work of the one before it has ended and that one was let go of.
    let first = b.target(&TargetSpec::plain(PixelFormat::Stencil8, SIZE))?;
    b.render(&[cleared(first)])?;
    b.render(&[RenderWork::Release(Released::Texture(first))])?;
    let color = b.target(&written(format))?;
    let white = whitened(b, color, whitening)?;
    b.render(&[white])?;
    b.render(&[RenderWork::Release(Released::Texture(color))])?;
    let last = b.target(&TargetSpec::plain(PixelFormat::Stencil8, SIZE))?;
    b.render(&[cleared(last)])?;
    shows(b, last)
}

fn in_heap(b: &mut Bench<'_>, format: PixelFormat, how: How) -> Result<(), Abort> {
    let heap = HeapSpec::placement(HEAP, Storage::Private).tracked(HazardTrackingMode::Tracked);
    let heap = b.heap(&heap)?;
    let stencil = TargetSpec::plain(PixelFormat::Stencil8, SIZE).placed(heap, 0);
    let first = b.target(&stencil)?;
    let mut works = vec![cleared(first)];
    if how == How::LetGo {
        b.render(&works)?;
        works = vec![RenderWork::Release(Released::Texture(first))];
        b.render(&works)?;
        works.clear();
    }
    let color = b.target(&written(format).placed(heap, 0))?;
    let whitening = whitening(b, format)?;
    works.push(whitened(b, color, whitening)?);
    let last = match how {
        How::LetGo => {
            b.render(&works)?;
            b.render(&[RenderWork::Release(Released::Texture(color))])?;
            works.clear();
            b.target(&stencil)?
        }
        How::Apart | How::Together => first,
    };
    works.push(cleared(last));
    match how {
        How::Together => b.render(&works)?,
        How::LetGo | How::Apart => {
            for work in works {
                b.render(&[work])?;
            }
        }
    }
    shows(b, last)
}
