//! `stencil-cleared-where-freed-targets-lay`: a stencil target made after two others of its size were
//! let go of, whose memory a device may hand it: a `Stencil8` target a pass cleared, then a colour one
//! a white triangle covered. The last is a `Stencil8` one again, which a pass clears to 0. A row, one
//! for each format of the colour target, states every value the last holds.
//!
//! Metal holds 0 alone, the only value a command wrote: `MTLLoadActionClear` gives every sample of an
//! attachment its clear value at the start of the pass, whatever its memory held, and
//! `MTLStoreActionStore` keeps it. A blit reads it back.
//!
//! # Why this family is safe
//!
//! Each row is three passes over targets of 256 by 256 texels, of one draw in all.

use crate::case::Abort;
use crate::function_facts::{ConstantAt, ConstantValue};
use crate::render::{
    ColorState, PassColor, PassStencil, Released, RenderPass, RenderPipelineSpec, RenderStep,
    RenderWork, StageFunction, TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::transcript::{Element, Value};
use crate::values::StoreAction;
use metal2vulkan::metal::{DataType, PixelFormat, PrimitiveType};
use std::collections::BTreeSet;

const FIXTURE: &str = "forms/option_pairs_transfer";
const SIZE: [u32; 2] = [256; 2];

/// The code the fixture draws white for: the top four bits of its hash are ones.
const WHITE: u32 = 8;

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![Scene::new("stencil-cleared-where-freed-targets-lay", |b| {
        for (name, format) in [
            ("after-r8", PixelFormat::R8Unorm),
            ("after-rg8", PixelFormat::RG8Unorm),
            ("after-rgba8", PixelFormat::RGBA8Unorm),
        ] {
            b.row(name, |b| row(b, format));
        }
    })]
}

fn row(b: &mut Bench<'_>, format: PixelFormat) -> Result<(), Abort> {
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
    let whitening = b.pipeline(FIXTURE, &whitening)?;
    let cleared = |target| {
        let stencil = PassStencil::cleared(target, 0).stored(StoreAction::Store);
        RenderWork::Pass(RenderPass::clearing(Vec::new()).with_stencil(stencil))
    };
    // Each target is made once the work of the one before it has ended and that one was let go of.
    let first = b.target(&TargetSpec::plain(PixelFormat::Stencil8, SIZE))?;
    b.render(&[cleared(first)])?;
    b.render(&[RenderWork::Release(Released::Texture(first))])?;
    let color = b.target(&TargetSpec {
        shader_write: true,
        ..TargetSpec::read(format, SIZE)
    })?;
    let pass = RenderPass::clearing(vec![PassColor::cleared(color, [0.0; 4])]).drawing(vec![
        RenderStep::Pipeline(whitening),
        RenderStep::fragment_buffer(b.words(&[WHITE])?, 0),
        draw(PrimitiveType::Triangle, 3),
    ]);
    b.render(&[RenderWork::Pass(pass)])?;
    b.render(&[RenderWork::Release(Released::Texture(color))])?;
    let last = b.target(&TargetSpec::plain(PixelFormat::Stencil8, SIZE))?;
    b.render(&[cleared(last)])?;

    let held = b.texels(last, SIZE, Element::U8, 1)?;
    let values: BTreeSet<u8> = held.into_iter().collect();
    let values = values.into_iter().map(|value| Value::Uint(value.into()));
    b.shows_value("values of the stencil", Value::List(values.collect()));
    Ok(())
}
