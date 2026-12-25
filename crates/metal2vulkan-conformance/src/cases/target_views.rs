//! `target-views-*`: what a pass and a copy reach through views of some of a texture's slices.
//!
//! - `target-views-multisample-array`: two slices of a four-slice multisample array viewed as an
//!   array of two. A pass that clears a slice of the view and one that loads and resolves it reach
//!   the parent's slice under it, and no other.
//! - `target-views-one-dimensional-array`: one slice of a 1D array viewed as a 1D texture, and two
//!   as an array, each copied out.
//!
//! Every colour is a code of its format and every sample of a resolved texel is alike, so no answer
//! rests on a device's rounding. A target made with a swizzle is not here: Metal's validation takes
//! no swizzle beside `RenderTarget` usage. Nothing here can fault a GPU: 8 by 8 textures, no loop.

use crate::case::{Case, Handle};
use crate::render::{
    AttachmentPlace, PassColor, Plane, ReadAt, RenderPass, RenderWork, TargetShape, TargetSpec,
};
use crate::scene::{Bench, Scene};
use crate::texture::{TextureRequest, Upload};
use crate::texture_views::{ViewCall, ViewRequest};
use crate::transcript::Element;
use metal2vulkan::metal::{PixelFormat, TextureSwizzleChannels, TextureType};

/// Every case of the family.
pub fn all() -> Vec<Box<dyn Case>> {
    vec![
        Box::new(Scene::new(
            "target-views-multisample-array",
            multisample_array,
        )),
        Box::new(Scene::new(
            "target-views-one-dimensional-array",
            one_dimensional_array,
        )),
    ]
}

/// Every 2D texture's side.
const SIDE: u32 = 8;
const SIZE: [u32; 2] = [SIDE; 2];

/// A color each channel of which is `code` in 255ths, or a neighbour of it.
fn slice_color(code: u32) -> [f64; 4] {
    [code, code + 1, code + 2, 255].map(|code| f64::from(code) / 255.0)
}

fn view_of(format: PixelFormat, texture_type: TextureType, slices: [u64; 2]) -> ViewRequest {
    ViewRequest {
        call: ViewCall::LevelsSlices,
        format,
        texture_type,
        first_level: 0,
        level_count: 1,
        first_slice: slices[0],
        slice_count: slices[1],
        swizzle: TextureSwizzleChannels::DEFAULT,
    }
}

fn multisample_array(b: &mut Bench<'_>) {
    const FORMAT: PixelFormat = PixelFormat::RGBA8Unorm;
    const SLICES: u32 = 4;
    const SAMPLES: u32 = 4;
    // The view: the parent's slices 1 and 2.
    const FIRST: u32 = 1;
    b.row("slices-1-and-2-of-4", |b| {
        let samples = TargetSpec::plain(FORMAT, SIZE)
            .multisampled(SAMPLES)
            .shaped(TargetShape::multisample_array(SLICES));
        let parent = b.target(&samples)?;
        let kind = TextureType::Type2DMultisampleArray;
        let view = b.view(parent, &view_of(FORMAT, kind, [u64::from(FIRST), 2]))?;
        let place = |slice| AttachmentPlace {
            slice,
            ..AttachmentPlace::BASE
        };
        let cleared = |texture: Handle, slice, code| {
            let color = PassColor::cleared(texture, slice_color(code)).placed(place(slice));
            RenderWork::Pass(RenderPass::clearing(vec![color]))
        };
        // Every slice of the parent, then the view's second alone: the parent's slice 2.
        let mut work: Vec<_> = (0..SLICES)
            .map(|slice| cleared(parent, slice, 10 * (slice + 1)))
            .collect();
        work.push(cleared(view, 1, 200));
        b.render(&work)?;
        for (name, texture, slices) in [("parent", parent, SLICES), ("view", view, 2)] {
            for slice in 0..slices {
                let resolve = b.target(&TargetSpec::plain(FORMAT, SIZE))?;
                let color = PassColor::loaded(texture)
                    .placed(place(slice))
                    .resolving(resolve);
                b.render(&[RenderWork::Pass(RenderPass::clearing(vec![color]))])?;
                b.shows_texels(&format!("{name}-{slice}"), resolve, SIZE, Element::U8, 4)?;
            }
        }
        Ok(())
    });
}

fn one_dimensional_array(b: &mut Bench<'_>) {
    const FORMAT: PixelFormat = PixelFormat::RGBA8Unorm;
    const SLICES: u32 = 4;
    const ROW: u32 = SIDE * 4;
    b.row("of-four-slices", |b| {
        let bytes: Vec<Vec<u8>> = (0..SLICES)
            .map(|slice| (0..ROW).map(|at| (64 * slice + at) as u8).collect())
            .collect();
        let uploads: Vec<Upload<'_>> = (0..)
            .zip(&bytes)
            .map(|(slice, bytes)| Upload {
                slice,
                ..Upload::level_0([SIDE, 1], ROW, 1, bytes)
            })
            .collect();
        let mut request = TextureRequest::read_2d(FORMAT.as_raw(), SIDE, 1).loaded(&uploads);
        request.texture_type = TextureType::Type1DArray;
        request.slices = SLICES;
        let parent = b.texture(&request)?;
        let line = b.view(parent, &view_of(FORMAT, TextureType::Type1D, [2, 1]))?;
        let pair = b.view(parent, &view_of(FORMAT, TextureType::Type1DArray, [1, 2]))?;
        for (name, texture, slice) in [
            ("parent-3", parent, 3),
            ("line", line, 0),
            ("pair-0", pair, 0),
            ("pair-1", pair, 1),
        ] {
            let at = (
                ReadAt {
                    slice,
                    ..ReadAt::BASE
                },
                Plane::Whole,
            );
            let texels = b.texels_at(texture, at, [SIDE, 1], Element::U8, 4)?;
            b.shows(name, texels, Element::U8, ROW);
        }
        Ok(())
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recording::only_outcome;
    use crate::transcript::Value;

    fn bytes(case: &str, site: &str) -> Vec<u8> {
        let root = only_outcome(case).root;
        let node = (site.split('/')).try_fold(&root, |node, name| node.child(name));
        match node.map(|node| &node.observed.value) {
            Some(Value::Bytes(bytes)) => bytes.clone(),
            _ => panic!("{case}: {site} holds no bytes"),
        }
    }

    /// Metal's recording: the view's slices are the parent's 1 and 2, and the clear through the
    /// view reached the second alone.
    #[test]
    fn metal_resolved_the_parents_slices_through_the_view() {
        let codes = [10, 20, 200, 40];
        for (name, slices, first) in [("parent", 4, 0), ("view", 2, 1)] {
            for slice in 0..slices {
                let site = format!("slices-1-and-2-of-4/{name}-{slice}");
                let code: u8 = codes[first + slice];
                let texel = [code, code + 1, code + 2, 255];
                let want = texel.repeat((SIDE * SIDE) as usize);
                assert_eq!(
                    bytes("target-views-multisample-array", &site),
                    want,
                    "{site}"
                );
            }
        }
    }

    /// Metal's recording: each view copies the parent's slices it covers.
    #[test]
    fn metal_copied_the_slices_under_each_view() {
        for (name, slice) in [("parent-3", 3), ("line", 2), ("pair-0", 1), ("pair-1", 2)] {
            let want: Vec<u8> = (0..SIDE * 4).map(|at| (64 * slice + at) as u8).collect();
            let site = format!("of-four-slices/{name}");
            assert_eq!(
                bytes("target-views-one-dimensional-array", &site),
                want,
                "{site}"
            );
        }
    }
}
