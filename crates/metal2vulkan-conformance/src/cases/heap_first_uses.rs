//! Two textures at one place of a heap, the second used first by a draw of a pass whose earlier draw
//! read the first: what the pass's target holds, and what a copy behind the pass changes.
//!
//! A Vulkan image over bytes another resource wrote moves from the undefined layout before its first
//! use, and the move may write those bytes. So a runtime has to put it behind the earlier draw, in the
//! middle of the pass.
//!
//! - `heap-textures-first-used-in-a-pass`: the first draw reads the first texture over the whole
//!   target; then the second is bound to a draw that writes no color, or its heap is declared
//!   (`useHeap:`), with the target in memory of its own or in the same heap; then a rectangle is drawn
//!   over a corner. A row reads the first texture through an argument buffer, behind a `useHeap:`.
//! - `copies-behind-a-heap-textures-first-use`: the same pass, whose last draw reads its color from a
//!   buffer; a copy behind the pass writes another color there, for a second pass's rectangle.
//!
//! What the second texture holds is undefined, so no target shows it. Every color is a code of 8 bits,
//! and each rectangle's edges lie between pixels. The functions are the owned fixtures `tob_renders`
//! and `resident_draws`.
//!
//! # Why this family is safe
//!
//! Each command is a copy of 16 bytes or at most four rectangles over textures of 512 by 512 texels at
//! most, and every read lies inside its texture.

use crate::case::{Abort, ArgumentSlot, Handle, SamplerSpec};
use crate::degradation::Degradation;
use crate::heap_query::HeapSpec;
use crate::render::{
    ColorState, PassColor, RenderPass, RenderPipelineSpec, RenderStep, RenderWork, StageFunction,
    TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::transcript::Element;
use crate::values::HazardTrackingMode;
use crate::work::Storage;
use metal2vulkan::metal::{ColorWriteMask, PixelFormat, PrimitiveType};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("heap-textures-first-used-in-a-pass", first_uses)
            .announcing(&[Degradation::ArgumentPixelSamplerScaling]),
        Scene::new("copies-behind-a-heap-textures-first-use", copied_behind),
    ]
}

/// The fixture of the rectangles, and the one that reads an argument buffer.
const FIXTURE: &str = "tob_renders";
const ARGUMENTS: &str = "resident_draws";
/// The format of the first texture and of every target, and that of the texture over its bytes.
const FORMAT: PixelFormat = PixelFormat::RGBA8Unorm;
const OVER: PixelFormat = PixelFormat::RGBA16Float;
/// The sides of the first texture, which a driver compresses, those of the one over it, of as many
/// bytes, and those of a target.
const FIRST: [u32; 2] = [512, 512];
const SECOND: [u32; 2] = [512, 256];
const SIZE: [u32; 2] = [64, 64];
/// The heap's bytes, and where a target of the heap lies: past both textures.
const HEAP: u64 = 4 << 20;
const TARGET_AT: u64 = 3 << 20;
/// The rectangles drawn into the first texture, and their codes; the last holds its middle.
const DRAWN: [([u32; 4], [u32; 4]); 3] = [
    ([0, 0, 32, 32], [200, 10, 30, 255]),
    ([8, 40, 16, 16], [5, 250, 90, 128]),
    ([32, 32, 480, 480], [70, 60, 220, 255]),
];
/// The codes the first texture is cleared to.
const CLEARED: [u32; 4] = [40, 80, 120, 255];
/// The rectangle of a pass's last draw, and its codes; and those of the pass behind the copy.
const LAST: ([u32; 4], [u32; 4]) = ([40, 8, 16, 16], [255, 128, 0, 255]);
const BEHIND: ([u32; 4], [u32; 4]) = ([40, 40, 16, 16], [0, 90, 255, 64]);

/// `codes` as the values of a color.
fn color(codes: [u32; 4]) -> [f32; 4] {
    codes.map(|code| code as f32 / 255.0)
}

fn bytes(values: [f32; 4]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// The rectangle `at` (its corner, its width and its height) of a target of `size`, drawn.
fn rectangle([x, y, width, height]: [u32; 4], size: [u32; 2]) -> [RenderStep; 2] {
    let across = |edge: u32| 2.0 * edge as f32 / size[0] as f32 - 1.0;
    let up = |edge: u32| 1.0 - 2.0 * edge as f32 / size[1] as f32;
    let corners = [across(x), up(y + height), across(x + width), up(y)];
    [
        RenderStep::VertexBytes {
            bytes: bytes(corners),
            index: 0,
        },
        draw(PrimitiveType::Triangle, 6),
    ]
}

/// What a row draws with.
struct Row {
    heap: Handle,
    /// The two textures at the heap's start: the first drawn, the second used by nothing yet.
    first: Handle,
    second: Handle,
    target: Handle,
    solid: Handle,
    reads: Handle,
    /// `reads`, with no color written.
    masked: Handle,
}

impl Row {
    /// The row's objects, its target in the heap where `in_heap`, and the first texture drawn.
    fn made(b: &mut Bench<'_>, in_heap: bool) -> Result<Self, Abort> {
        let tracked = HeapSpec::placement(HEAP, Storage::Private);
        let heap = b.heap(&tracked.tracked(HazardTrackingMode::Tracked))?;
        let first = b.target(&TargetSpec::read(FORMAT, FIRST).placed(heap, 0))?;
        let second = b.target(&TargetSpec::read(OVER, SECOND).placed(heap, 0))?;
        let target = TargetSpec::read(FORMAT, SIZE);
        let target = b.target(&match in_heap {
            true => target.placed(heap, TARGET_AT),
            false => target,
        })?;
        let written = [Some(ColorState::new(FORMAT))];
        let masked = [Some(ColorState::new(FORMAT).masked(ColorWriteMask::NONE))];
        let mut state = |fragment, colors: &[Option<ColorState>]| {
            b.pipeline(
                FIXTURE,
                &RenderPipelineSpec::new("tob_rect", fragment, colors),
            )
        };
        let row = Self {
            heap,
            first,
            second,
            target,
            solid: state("tob_solid", &written)?,
            reads: state("tob_read", &written)?,
            masked: state("tob_read", &masked)?,
        };
        let mut steps = vec![RenderStep::Pipeline(row.solid)];
        for (at, codes) in DRAWN {
            steps.push(RenderStep::FragmentBytes {
                bytes: bytes(color(codes)),
                index: 0,
            });
            steps.extend(rectangle(at, FIRST));
        }
        let clear = PassColor::cleared(first, color(CLEARED).map(f64::from));
        let pass = RenderPass::clearing(vec![clear]).drawing(steps);
        b.render(&[RenderWork::Pass(pass)])?;
        Ok(row)
    }

    /// The first texture read over the whole target.
    fn read_whole(&self) -> Vec<RenderStep> {
        let texture = self.first;
        let mut steps = vec![
            RenderStep::Pipeline(self.reads),
            RenderStep::FragmentTexture { texture, index: 0 },
        ];
        steps.extend(rectangle([0, 0, SIZE[0], SIZE[1]], SIZE));
        steps
    }

    /// The second texture read over the whole target, by a draw that writes nothing.
    fn use_second(&self) -> Vec<RenderStep> {
        let texture = self.second;
        let mut steps = vec![
            RenderStep::Pipeline(self.masked),
            RenderStep::FragmentTexture { texture, index: 0 },
        ];
        steps.extend(rectangle([0, 0, SIZE[0], SIZE[1]], SIZE));
        steps
    }

    /// The pass's last draw.
    fn last(&self) -> Vec<RenderStep> {
        let mut steps = vec![
            RenderStep::Pipeline(self.solid),
            RenderStep::FragmentBytes {
                bytes: bytes(color(LAST.1)),
                index: 0,
            },
        ];
        steps.extend(rectangle(LAST.0, SIZE));
        steps
    }

    /// One pass of `steps` over the target cleared to zeros, and the target emitted.
    fn shows(&self, b: &mut Bench<'_>, steps: Vec<RenderStep>) -> Result<(), Abort> {
        let clear = PassColor::cleared(self.target, [0.0; 4]);
        let pass = RenderPass::clearing(vec![clear]).drawing(steps);
        b.render(&[RenderWork::Pass(pass)])?;
        b.shows_texels("target", self.target, SIZE, Element::U8, 4)
    }
}

fn first_uses(b: &mut Bench<'_>) {
    for (name, declared, in_heap) in [
        ("bound-to-a-draw", false, false),
        ("declared-by-its-heap", true, false),
        ("beside-a-target-of-the-heap", false, true),
        ("declared-beside-a-target-of-the-heap", true, true),
    ] {
        b.row(name, |b| {
            let row = Row::made(b, in_heap)?;
            let mut steps = row.read_whole();
            match declared {
                true => steps.push(RenderStep::UseHeap(row.heap)),
                false => steps.extend(row.use_second()),
            }
            steps.extend(row.last());
            row.shows(b, steps)
        });
    }
    // The heap is declared before the first draw here, as a program declares it: the first texture's
    // middle texel, over the target's upper half.
    b.row("the-first-through-an-argument-buffer", |b| {
        let row = Row::made(b, false)?;
        let library = b.library(ARGUMENTS)?;
        let colors = [Some(ColorState::new(FORMAT))];
        let mut spec = RenderPipelineSpec::new("tob_rect", "", &colors);
        spec.fragment = Some(StageFunction::of(library, "rd_entry_fragment"));
        let reads = b.pipeline(FIXTURE, &spec)?;
        let mut sampler = SamplerSpec::new();
        sampler.support_argument_buffers = true;
        let sampler = b.sampler(&sampler)?;
        let arguments = b.arguments(&[
            ArgumentSlot::Plain(0),
            ArgumentSlot::Texture(row.first),
            ArgumentSlot::Sampler(sampler),
        ])?;
        let mut steps = vec![
            RenderStep::UseHeap(row.heap),
            RenderStep::Pipeline(reads),
            RenderStep::fragment_buffer(arguments, 0),
        ];
        steps.extend(rectangle([0, 0, SIZE[0], SIZE[1] / 2], SIZE));
        steps.extend(row.use_second());
        steps.extend(row.last());
        row.shows(b, steps)
    });
}

fn copied_behind(b: &mut Bench<'_>) {
    b.row("the-color-of-its-last-draw", |b| {
        let row = Row::made(b, false)?;
        let held = b.floats(&color(LAST.1))?;
        let next = b.floats(&color(BEHIND.1))?;
        let drawn = |at| {
            let mut steps = vec![
                RenderStep::Pipeline(row.solid),
                RenderStep::fragment_buffer(held, 0),
            ];
            steps.extend(rectangle(at, SIZE));
            steps
        };
        let mut steps = row.read_whole();
        steps.extend(row.use_second());
        steps.extend(drawn(LAST.0));
        let clear = PassColor::cleared(row.target, [0.0; 4]);
        let loaded = PassColor::loaded(row.target);
        b.render(&[
            RenderWork::Pass(RenderPass::clearing(vec![clear]).drawing(steps)),
            RenderWork::CopyBuffer {
                from: next,
                from_offset: 0,
                into: held,
                into_offset: 0,
                length: 16,
            },
            RenderWork::Pass(RenderPass::clearing(vec![loaded]).drawing(drawn(BEHIND.0))),
        ])?;
        b.shows_texels("target", row.target, SIZE, Element::U8, 4)
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recording::only_outcome;
    use crate::transcript::Value;

    /// The recorded target of `row` of `case`.
    fn recorded(case: &str, row: &str) -> Vec<u8> {
        let transcript = only_outcome(case);
        let site = (transcript.root.child(row)).and_then(|row| row.child("target"));
        match &site.expect("the row's target").observed.value {
            Value::Bytes(bytes) => bytes.clone(),
            other => panic!("{case}: {row}: {other:?}"),
        }
    }

    /// The codes of texel (`x`, `y`) of the first texture.
    fn first([x, y]: [u32; 2]) -> [u32; 4] {
        (DRAWN.iter().rev().find(|(at, _)| holds(*at, [x, y]))).map_or(CLEARED, |(_, codes)| *codes)
    }

    fn holds([left, top, width, height]: [u32; 4], [x, y]: [u32; 2]) -> bool {
        (left..left + width).contains(&x) && (top..top + height).contains(&y)
    }

    /// The bytes of a target whose texels are `of` their places.
    fn target(of: impl Fn([u32; 2]) -> [u32; 4]) -> Vec<u8> {
        (0..SIZE[0] * SIZE[1])
            .flat_map(|at| of([at % SIZE[0], at / SIZE[0]]).map(|code| code as u8))
            .collect()
    }

    /// Metal's targets are the first texture's texels with the last rectangle over them, whatever the
    /// second texture's first use is.
    #[test]
    fn metal_reads_the_first_texture_as_it_was_drawn() {
        let over = |under: [u32; 4], place| match holds(LAST.0, place) {
            true => LAST.1,
            false => under,
        };
        for row in [
            "bound-to-a-draw",
            "declared-by-its-heap",
            "beside-a-target-of-the-heap",
            "declared-beside-a-target-of-the-heap",
        ] {
            let held = recorded("heap-textures-first-used-in-a-pass", row);
            assert_eq!(held, target(|place| over(first(place), place)), "{row}");
        }
        let row = "the-first-through-an-argument-buffer";
        let middle = |place: [u32; 2]| match place[1] < SIZE[1] / 2 {
            true => first([FIRST[0] / 2, FIRST[1] / 2]),
            false => [0; 4],
        };
        let held = recorded("heap-textures-first-used-in-a-pass", row);
        assert_eq!(held, target(|place| over(middle(place), place)), "{row}");
    }

    /// The pass's last draw has the color its buffer held before the copy, and the pass behind the
    /// copy the one it wrote.
    #[test]
    fn metal_copies_behind_the_pass_that_reads() {
        let held = recorded(
            "copies-behind-a-heap-textures-first-use",
            "the-color-of-its-last-draw",
        );
        let expected = target(|place| match place {
            place if holds(LAST.0, place) => LAST.1,
            place if holds(BEHIND.0, place) => BEHIND.1,
            place => first(place),
        });
        assert_eq!(held, expected);
    }
}
