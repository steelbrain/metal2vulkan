//! `heap-used-and-reached-by-pointers`: words and texels of two placement heaps that a command
//! reaches through an argument buffer's address and texture handle alone, under each `useHeap`
//! form.
//!
//! - A kernel writes both, the texture's first use, in memory a blit filled as a buffer's before,
//!   and blits read them back.
//! - A kernel reads both into a buffer of its own.
//! - A draw whose vertex function reads its corners and whose fragment function reads its colour
//!   from them, with and without stages.
//!
//! `heap-resources-declared-one-by-one`: the same two resources under `useResources` instead: a
//! kernel writes both and, behind a barrier, another of the encoder reads both; and two draws of a
//! pass read them.
//!
//! The words are in one heap and the texture in the other, so a form that names one heap is encoded
//! twice. Everything is 32-bit integers.
//!
//! # Why this family is safe
//!
//! Every heap or resource a command reaches is used in its encoder, each access lies inside its resource, and
//! each command buffer is waited for before the next.

use crate::case::{Abort, ArgumentSlot, Handle};
use crate::compute_pass::{
    ComputeStep, PassResource, SCOPE_BUFFERS, SCOPE_TEXTURES, USAGE_READ, USAGE_WRITE,
};
use crate::heap_query::HeapSpec;
use crate::render::{
    ColorState, PassColor, RenderPass, RenderPipelineSpec, RenderStep, RenderWork, ScissorBox,
    StepResource, TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::texture_query::Storage;
use crate::transcript::Element;
use metal2vulkan::metal::{PixelFormat, PrimitiveType, RenderStages, ResourceUsage};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("heap-used-and-reached-by-pointers", reached),
        Scene::new("heap-resources-declared-one-by-one", declared),
    ]
}

const FIXTURE: &str = "shader_programs/heap_pointers";
const FORMAT: PixelFormat = PixelFormat::RGBA32Uint;
const SIZE: [u32; 2] = [8, 8];
const TEXELS: u64 = 8 * 8 * 16;
/// The words the functions reach: eight of four each.
const WORDS: u64 = 8 * 16;
const HEAP: u64 = 1 << 20;
/// Where in its heap each resource lies, a multiple of every size Metal aligns one to.
const PLACE: u64 = 1 << 18;
/// A draw's corners, which cover the target, its tint, and four words its colour adds.
#[rustfmt::skip]
const DRAWN: [u32; 32] = [
    0, 0, 0, 0,  64, 0, 0, 0,  0, 64, 0, 0,  1, 2, 3, 4,
    100, 0, 0, 7,  0, 200, 0, 7,  0, 0, 300, 7,  400, 400, 400, 7,
];

struct Held {
    /// The words' heap and the texture's.
    heaps: [Handle; 2],
    words: Handle,
    texture: Handle,
    /// The argument buffer that names both.
    named: Handle,
}

impl Held {
    fn new(b: &mut Bench<'_>) -> Result<Self, Abort> {
        let mut heap = || b.heap(&HeapSpec::placement(HEAP, Storage::Private));
        let heaps = [heap()?, heap()?];
        let words = b.heap_buffer(heaps[0], PLACE, WORDS)?;
        let before = b.heap_buffer(heaps[1], PLACE, TEXELS)?;
        let stale = b.words(&[0xdead_beef; TEXELS as usize / 4])?;
        b.render(&[copied(stale, before, TEXELS)])?;
        let spec = TargetSpec::read(FORMAT, SIZE).written();
        let texture = b.target(&spec.placed(heaps[1], PLACE))?;
        let named = b.arguments(&[
            ArgumentSlot::Address {
                buffer: words,
                offset: 0,
            },
            ArgumentSlot::Texture(texture),
        ])?;
        Ok(Self {
            heaps,
            words,
            texture,
            named,
        })
    }

    /// One dispatch of `entry` over the texels under each of `uses`, its second buffer `beside`.
    fn dispatched(
        &self,
        b: &mut Bench<'_>,
        entry: &str,
        beside: Handle,
        uses: Vec<ComputeStep>,
    ) -> Result<(), Abort> {
        let mut steps = vec![ComputeStep::Pipeline(b.kernel(FIXTURE, entry)?)];
        steps.extend(uses);
        for (index, buffer) in [(0, self.named), (1, beside)] {
            steps.push(ComputeStep::Buffer {
                buffer,
                offset: 0,
                index,
            });
        }
        steps.push(ComputeStep::DispatchThreads {
            grid: [SIZE[0], SIZE[1], 1],
            threads: [4, 4, 1],
        });
        b.compute(&steps)
    }

    /// A target drawn into by a pass of `steps`, whose functions read this.
    fn drawn(&self, b: &mut Bench<'_>, steps: Vec<RenderStep>) -> Result<Handle, Abort> {
        let colors = [Some(ColorState::new(FORMAT))];
        let spec = RenderPipelineSpec::new("hp_vertex", "hp_fragment", &colors);
        let target = b.target(&TargetSpec::read(FORMAT, SIZE))?;
        let mut all = vec![
            RenderStep::Pipeline(b.pipeline(FIXTURE, &spec)?),
            RenderStep::vertex_buffer(self.named, 0),
            RenderStep::fragment_buffer(self.named, 0),
        ];
        all.extend(steps);
        let color = PassColor::cleared(target, [9.0; 4]);
        let pass = RenderPass::clearing(vec![color]).drawing(all);
        b.render(&[RenderWork::Pass(pass)])?;
        Ok(target)
    }
}

fn copied(from: Handle, into: Handle, length: u64) -> RenderWork {
    RenderWork::CopyBuffer {
        from,
        from_offset: 0,
        into,
        into_offset: 0,
        length,
    }
}

fn reached(b: &mut Bench<'_>) {
    for (name, plural) in [("use-heap", false), ("use-heaps", true)] {
        let uses = move |[words, texels]: [Handle; 2]| match plural {
            true => vec![ComputeStep::UseHeaps {
                heaps: vec![words, texels],
            }],
            false => vec![
                ComputeStep::UseHeap { heap: words },
                ComputeStep::UseHeap { heap: texels },
            ],
        };
        b.row(&format!("a-kernel-writes/{name}"), |b| {
            let held = Held::new(b)?;
            let seed = b.words(&[10, 2000, 30_000, 0xffff_fff0])?;
            held.dispatched(b, "hp_write", seed, uses(held.heaps))?;
            let back = b.zeroed(WORDS as usize)?;
            b.render(&[copied(held.words, back, WORDS)])?;
            let words = b.read(back, WORDS as usize)?;
            b.shows("words", words, Element::U32, 4);
            b.shows_texels("texels", held.texture, SIZE, Element::U32, 4)
        });
        b.row(&format!("a-kernel-reads/{name}"), |b| {
            let held = filled(b)?;
            let out = b.zeroed(TEXELS as usize)?;
            held.dispatched(b, "hp_read", out, uses(held.heaps))?;
            let read = b.read(out, TEXELS as usize)?;
            b.shows("words", read, Element::U32, 4);
            Ok(())
        });
    }
    let stages = RenderStages::VERTEX | RenderStages::FRAGMENT;
    type Uses = fn([Handle; 2], RenderStages) -> Vec<RenderStep>;
    let forms: [(&str, Uses); 4] = [
        ("use-heap", |heaps, _| {
            heaps.map(RenderStep::UseHeap).to_vec()
        }),
        ("use-heap-in-stages", |heaps, stages| {
            heaps
                .map(|heap| RenderStep::UseHeapInStages { heap, stages })
                .to_vec()
        }),
        ("use-heaps", |heaps, _| {
            vec![RenderStep::UseHeaps(heaps.to_vec())]
        }),
        ("use-heaps-in-stages", |heaps, stages| {
            vec![RenderStep::UseHeapsInStages {
                heaps: heaps.to_vec(),
                stages,
            }]
        }),
    ];
    for (name, uses) in forms {
        b.row(&format!("a-draw-reads/{name}"), |b| {
            let held = filled(b)?;
            let mut steps = uses(held.heaps, stages);
            steps.push(draw(PrimitiveType::Triangle, 3));
            let target = held.drawn(b, steps)?;
            b.shows_texels("drawn", target, SIZE, Element::U32, 4)
        });
    }
}

/// The two resources, the texture written by the kernel and the words by a blit.
fn filled(b: &mut Bench<'_>) -> Result<Held, Abort> {
    let held = Held::new(b)?;
    let seed = b.words(&[1, 2, 3, 4])?;
    let uses = held.heaps.map(|heap| ComputeStep::UseHeap { heap });
    held.dispatched(b, "hp_write", seed, uses.to_vec())?;
    let words = b.words(&DRAWN)?;
    b.render(&[copied(words, held.words, WORDS)])?;
    Ok(held)
}

fn declared(b: &mut Bench<'_>) {
    b.row("two-kernels", |b| {
        let held = Held::new(b)?;
        let seed = b.words(&[5, 60, 700, 8000])?;
        let out = b.zeroed(TEXELS as usize)?;
        let buffer = |buffer, index| ComputeStep::Buffer {
            buffer,
            offset: 0,
            index,
        };
        let each = ComputeStep::DispatchThreads {
            grid: [SIZE[0], SIZE[1], 1],
            threads: [4, 4, 1],
        };
        let steps = [
            ComputeStep::UseResources {
                resources: vec![
                    PassResource::Buffer(held.words),
                    PassResource::Texture(held.texture),
                ],
                usage: USAGE_READ | USAGE_WRITE,
            },
            ComputeStep::Pipeline(b.kernel(FIXTURE, "hp_write")?),
            buffer(held.named, 0),
            buffer(seed, 1),
            each.clone(),
            ComputeStep::BarrierScope {
                scope: SCOPE_BUFFERS | SCOPE_TEXTURES,
            },
            ComputeStep::Pipeline(b.kernel(FIXTURE, "hp_read")?),
            buffer(out, 1),
            each,
        ];
        b.compute(&steps)?;
        let read = b.read(out, TEXELS as usize)?;
        b.shows("words", read, Element::U32, 4);
        Ok(())
    });
    b.row("two-draws", |b| {
        let held = filled(b)?;
        let steps = vec![
            RenderStep::UseResourcesInStages {
                resources: vec![
                    StepResource::Buffer(held.words),
                    StepResource::Texture(held.texture),
                ],
                usage: ResourceUsage::READ,
                stages: RenderStages::VERTEX | RenderStages::FRAGMENT,
            },
            RenderStep::Scissor(ScissorBox::new(0, 0, 4, 8)),
            draw(PrimitiveType::Triangle, 3),
            RenderStep::Scissor(ScissorBox::new(5, 1, 3, 6)),
            draw(PrimitiveType::Triangle, 3),
        ];
        let target = held.drawn(b, steps)?;
        b.shows_texels("drawn", target, SIZE, Element::U32, 4)
    });
}
