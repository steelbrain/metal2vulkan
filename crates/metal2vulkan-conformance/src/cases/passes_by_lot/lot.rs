//! What a row draws with and its draws, all from one chance order that is the same each time.

use super::super::by_lot::{self, Lot};
use super::answers::Targets;
use super::{DEPTH, DRAWS, NAMES, QUARTERS, SIDE};
use crate::render::{Blend, ColorState, ScissorBox, ViewportRect};
use metal2vulkan::metal::state::{DepthStencilDescriptor, StencilDescriptor};
use metal2vulkan::metal::{
    BlendFactor, BlendOperation, ColorWriteMask, CompareFunction, CullMode, DepthClipMode,
    IndexType, PixelFormat, PrimitiveType, StencilOperation, Winding,
};

/// The pipelines and the depth and stencil states a row draws with.
const STATES: usize = 4;
/// The vertices of a row, and the instances.
const VERTICES: u32 = 48;
const INSTANCES: u32 = 8;
/// The most vertices a draw takes.
const COUNT: u32 = 12;
/// The indices of a row: this many a draw.
pub(super) const PLACES: u32 = COUNT;
/// The types of the indices, and an index's bytes.
pub(super) const WIDTHS: [(IndexType, u64); 2] = [(IndexType::UInt16, 2), (IndexType::UInt32, 4)];

/// The formats of the target of thirds, with their channels.
const THIRDS: [(PixelFormat, usize); 4] = [
    (PixelFormat::RGBA8Unorm, 4),
    (PixelFormat::BGRA8Unorm, 4),
    (PixelFormat::RG8Unorm, 2),
    (PixelFormat::R8Unorm, 1),
];
const BLENDS: [BlendOperation; 5] = [
    BlendOperation::Add,
    BlendOperation::Subtract,
    BlendOperation::ReverseSubtract,
    BlendOperation::Min,
    BlendOperation::Max,
];
/// Factors that are 0 or 1 whatever was drawn before: the source's alpha is one of the two, and so is
/// each channel of the blend colour.
const FACTORS: [BlendFactor; 8] = [
    BlendFactor::Zero,
    BlendFactor::One,
    BlendFactor::SourceAlpha,
    BlendFactor::OneMinusSourceAlpha,
    BlendFactor::BlendColor,
    BlendFactor::OneMinusBlendColor,
    BlendFactor::BlendAlpha,
    BlendFactor::OneMinusBlendAlpha,
];
const MASKS: [u32; 4] = [0xff, 0x0f, 0xf0, 0x5a];

/// A row's vertices and instances, by the numbers their buffers hold: a vertex's place in 128ths of
/// the viewport's half, an odd number, and an instance's offset, an even one, with its depth in
/// eighths.
pub(super) struct Shapes {
    vertices: Vec<[i32; 2]>,
    instances: Vec<([i32; 2], i32)>,
}

impl Shapes {
    fn new(lot: &mut Lot) -> Shapes {
        let vertices = (0..VERTICES).map(|_| [0; 2].map(|_: i32| 2 * lot.below(112) as i32 - 111));
        let vertices = vertices.collect();
        let instances = (0..INSTANCES).map(|_| {
            let shift = [0; 2].map(|_: i32| 2 * lot.below(17) as i32 - 16);
            // Two in eleven lie outside the depths a viewport keeps.
            (shift, lot.below(11) as i32 - 1)
        });
        Shapes {
            vertices,
            instances: instances.collect(),
        }
    }

    pub(super) fn vertex_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::new();
        for (number, place) in (0u32..).zip(&self.vertices) {
            for along in [place[0] as f32 / 128.0, place[1] as f32 / 128.0, 0.0, 1.0] {
                bytes.extend(along.to_le_bytes());
            }
            bytes.extend(Self::number(number).to_le_bytes());
        }
        bytes
    }

    pub(super) fn instance_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::new();
        for (number, (shift, depth)) in (0u32..).zip(&self.instances) {
            let [x, y] = shift.map(|along| along as f32 / 128.0);
            for value in [x, y, *depth as f32 / 8.0, 0.0] {
                bytes.extend(value.to_le_bytes());
            }
            bytes.extend(number.to_le_bytes());
        }
        bytes
    }

    /// The number the vertex at place `at` holds.
    pub(super) fn number(at: u32) -> u32 {
        7 * at % 64
    }

    /// The depth of the instance at place `at`, in eighths of the viewport's depths.
    pub(super) fn depth(&self, at: u32) -> i32 {
        self.instances[at as usize].1
    }
}

/// What a fragment function does beside its colours.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Fragment {
    Plain,
    /// It lets every other primitive go.
    EveryOther,
    /// It states a depth of its own.
    Deep,
    /// It states which samples it covers.
    SomeSamples,
}

impl Fragment {
    pub(super) fn entry(self) -> &'static str {
        match self {
            Fragment::Plain => "lit_by_lot",
            Fragment::EveryOther => "lit_every_other",
            Fragment::Deep => "lit_at_a_depth",
            Fragment::SomeSamples => "lit_in_some_samples",
        }
    }
}

/// What a pipeline draws in place of triangles: patches of three control points.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Patches {
    /// The factor of each edge and of the inside: 1 draws one triangle and 2 several in its place.
    pub(super) factor: usize,
    /// The type of the control points' indices, where they have some.
    pub(super) indexed: Option<usize>,
    /// The way about its triangles go where the control points go counter-clockwise.
    pub(super) winding: Winding,
}

/// A pipeline of a row.
#[derive(Clone, Debug)]
pub(super) struct Pipeline {
    pub(super) patches: Option<Patches>,
    /// It sends each instance to one of two viewports.
    pub(super) two: bool,
    pub(super) fragment: Fragment,
    /// The target of quarters and the one of thirds.
    pub(super) colors: [ColorState; 2],
    pub(super) alpha_to_coverage: bool,
}

/// A blend of a chance equation for each of colour and alpha, or none.
fn blend(lot: &mut Lot) -> Option<Blend> {
    let mut equation = || (lot.of(&FACTORS), lot.of(&FACTORS), lot.of(&BLENDS));
    let blend = Blend::separate(equation(), equation());
    (!lot.one_in(4)).then_some(blend)
}

fn mask(lot: &mut Lot) -> ColorWriteMask {
    let channels = [
        ColorWriteMask::RED,
        ColorWriteMask::GREEN,
        ColorWriteMask::BLUE,
        ColorWriteMask::ALPHA,
    ];
    if lot.one_in(2) {
        return ColorWriteMask::ALL;
    }
    let some = channels.into_iter().filter(|_| lot.one_in(2));
    some.fold(ColorWriteMask::NONE, |mask, channel| mask | channel)
}

fn face(lot: &mut Lot) -> StencilDescriptor {
    let mut face = StencilDescriptor::default();
    face.stencil_compare_function = match lot.one_in(2) {
        true => CompareFunction::Always,
        false => lot.of(CompareFunction::ALL),
    };
    face.stencil_failure_operation = lot.of(StencilOperation::ALL);
    face.depth_failure_operation = lot.of(StencilOperation::ALL);
    face.depth_stencil_pass_operation = lot.of(StencilOperation::ALL);
    face.read_mask = lot.of(&MASKS);
    face.write_mask = lot.of(&MASKS);
    face
}

fn tests(lot: &mut Lot) -> DepthStencilDescriptor {
    let mut state = DepthStencilDescriptor::default();
    state.depth_compare_function = match lot.one_in(3) {
        true => CompareFunction::Always,
        false => lot.of(CompareFunction::ALL),
    };
    state.depth_write_enabled = !lot.one_in(3);
    state.front_face_stencil = face(lot);
    state.back_face_stencil = match lot.one_in(3) {
        true => state.front_face_stencil,
        false => face(lot),
    };
    state
}

/// What a row draws with.
pub(super) struct Kit {
    pub(super) samples: u32,
    pub(super) thirds: (PixelFormat, usize),
    pub(super) pipelines: Vec<Pipeline>,
    pub(super) tests: Vec<DepthStencilDescriptor>,
    pub(super) shapes: Shapes,
}

impl Kit {
    /// Every other pipeline of a row with `patches` draws them.
    pub(super) fn new(lot: &mut Lot, samples: u32, patches: bool) -> Kit {
        let thirds = lot.of(&THIRDS);
        let color = |lot: &mut Lot, format| {
            let color = ColorState::new(format).masked(mask(lot));
            match blend(lot) {
                Some(blend) => color.blended(blend),
                None => color,
            }
        };
        let pipelines = (0..STATES).map(|at| {
            let fragment = lot.of(&[
                Fragment::Plain,
                Fragment::Plain,
                Fragment::EveryOther,
                Fragment::Deep,
                Fragment::SomeSamples,
            ]);
            let patches = (patches && at % 2 == 0).then(|| Patches {
                factor: 1 + lot.below(2) as usize,
                indexed: lot.of(&[None, Some(0), Some(1)]),
                winding: lot.of(&[Winding::Clockwise, Winding::CounterClockwise]),
            });
            Pipeline {
                patches,
                two: at == 1,
                fragment,
                colors: [color(lot, QUARTERS), color(lot, thirds.0)],
                // Beside a depth output it is `tests-of-samples-left-out`'s question.
                alpha_to_coverage: fragment != Fragment::Deep && lot.one_in(3),
            }
        });
        Kit {
            samples,
            thirds,
            pipelines: pipelines.collect(),
            tests: (0..STATES).map(|_| tests(lot)).collect(),
            shapes: Shapes::new(lot),
        }
    }

    /// Whether some of the row's draws are patches.
    pub(super) fn with_patches(&self) -> bool {
        (self.pipelines.iter()).any(|pipeline| pipeline.patches.is_some())
    }

    /// The formats of the targets: quarters, names, thirds, then depth with stencil.
    pub(super) fn formats(&self) -> [PixelFormat; 4] {
        [QUARTERS, NAMES, self.thirds.0, DEPTH]
    }

    /// Where the samples of a pixel lie, in 256ths of it: Metal's places for the count.
    pub(super) fn places(&self) -> &'static [[i64; 2]] {
        match self.samples {
            1 => &[[128, 128]],
            _ => &[[96, 32], [224, 96], [32, 160], [160, 224]],
        }
    }
}

/// The state an encoder holds, Metal's defaults where it set none.
#[derive(Clone)]
pub(super) struct Held {
    pub(super) pipeline: Option<usize>,
    pub(super) tests: Option<usize>,
    pub(super) references: [u32; 2],
    pub(super) cull: CullMode,
    pub(super) winding: Winding,
    pub(super) clip: DepthClipMode,
    /// The constant bias, in the last places of a depth's own exponent.
    pub(super) bias: i32,
    pub(super) viewports: Vec<ViewportRect>,
    pub(super) scissors: Vec<ScissorBox>,
    pub(super) blend: [u32; 4],
    /// The first vertex and the first instance of the buffers' offsets, `None` for a buffer not set.
    pub(super) offsets: [Option<u32>; 2],
}

impl Held {
    pub(super) fn defaults() -> Held {
        let side = f64::from(SIDE);
        Held {
            pipeline: None,
            tests: None,
            references: [0; 2],
            cull: CullMode::None,
            winding: Winding::Clockwise,
            clip: DepthClipMode::Clip,
            bias: 0,
            viewports: vec![ViewportRect::new([0.0; 2], [side; 2])],
            scissors: vec![ScissorBox::new(0, 0, SIDE.into(), SIDE.into())],
            blend: [0; 4],
            offsets: [None; 2],
        }
    }
}

/// A setter of an encoder.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Set {
    Pipeline(usize),
    DepthStencilState(usize),
    /// One reference for both faces where they are equal, else the call for two.
    References([u32; 2]),
    Cull(CullMode),
    FrontFacing(Winding),
    DepthClip(DepthClipMode),
    /// The constant bias and a slope's, which is none: every triangle lies at one depth.
    DepthBias(i32, f32),
    Viewports(Vec<ViewportRect>),
    Scissors(Vec<ScissorBox>),
    BlendColor([u32; 4]),
    /// The vertices' buffer (0) or the instances' (1), from its first byte on.
    Buffer(usize),
    /// Its offset, in vertices or instances.
    Offset(usize, u32),
}

impl Set {
    pub(super) fn apply(&self, held: &mut Held) {
        match self {
            Set::Pipeline(at) => held.pipeline = Some(*at),
            Set::DepthStencilState(at) => held.tests = Some(*at),
            Set::References(both) => held.references = *both,
            Set::Cull(cull) => held.cull = *cull,
            Set::FrontFacing(winding) => held.winding = *winding,
            Set::DepthClip(clip) => held.clip = *clip,
            Set::DepthBias(bias, _) => held.bias = *bias,
            Set::Viewports(all) => held.viewports.clone_from(all),
            Set::Scissors(all) => held.scissors.clone_from(all),
            Set::BlendColor(color) => held.blend = *color,
            Set::Buffer(at) => held.offsets[*at] = Some(0),
            Set::Offset(at, first) => held.offsets[*at] = Some(*first),
        }
    }

    /// Whether `held` holds its value already.
    fn stands(&self, held: &Held) -> bool {
        match self {
            Set::Pipeline(at) => held.pipeline == Some(*at),
            Set::DepthStencilState(at) => held.tests == Some(*at),
            Set::References(both) => held.references == *both,
            Set::Cull(cull) => held.cull == *cull,
            Set::FrontFacing(winding) => held.winding == *winding,
            Set::DepthClip(clip) => held.clip == *clip,
            Set::DepthBias(bias, _) => held.bias == *bias,
            Set::Viewports(all) => held.viewports == *all,
            Set::Scissors(all) => held.scissors == *all,
            Set::BlendColor(color) => held.blend == *color,
            Set::Buffer(_) => false,
            Set::Offset(at, first) => held.offsets[*at] == Some(*first),
        }
    }

    /// The setter of the same state to another value.
    fn other(&self) -> Set {
        match self {
            Set::Pipeline(at) => Set::Pipeline(at ^ 1),
            Set::DepthStencilState(at) => Set::DepthStencilState(at ^ 1),
            Set::References(both) => Set::References(both.map(|reference| reference ^ 1)),
            Set::Cull(CullMode::None) => Set::Cull(CullMode::Back),
            Set::Cull(_) => Set::Cull(CullMode::None),
            Set::FrontFacing(Winding::Clockwise) => Set::FrontFacing(Winding::CounterClockwise),
            Set::FrontFacing(_) => Set::FrontFacing(Winding::Clockwise),
            Set::DepthClip(DepthClipMode::Clip) => Set::DepthClip(DepthClipMode::Clamp),
            Set::DepthClip(_) => Set::DepthClip(DepthClipMode::Clip),
            Set::DepthBias(0, slope) => Set::DepthBias(1 << 20, *slope),
            Set::DepthBias(_, slope) => Set::DepthBias(0, *slope),
            Set::Viewports(_) => Set::Viewports(vec![ViewportRect::new([1.0; 2], [2.0; 2])]),
            Set::Scissors(_) => Set::Scissors(vec![ScissorBox::new(1, 1, 2, 2)]),
            Set::BlendColor(color) => Set::BlendColor(color.map(|channel| 1 - channel)),
            Set::Buffer(at) => Set::Buffer(*at),
            Set::Offset(at, first) => Set::Offset(*at, (first + 1) % 3),
        }
    }
}

/// A draw of a row.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Drawn {
    /// Its triangles are patches, whose first is numbered from the draw's first.
    pub(super) patches: Option<Patches>,
    pub(super) primitive: PrimitiveType,
    /// The first vertex, or the base vertex under indices.
    pub(super) first: u32,
    /// The vertices, or the indices with `None` where a strip starts again.
    pub(super) vertices: Vec<Option<u32>>,
    /// 16-bit or 32-bit indices, or the vertices in a row.
    pub(super) indexed: Option<usize>,
    /// Its counts lie in a buffer.
    pub(super) indirect: bool,
    pub(super) instances: u32,
    pub(super) first_instance: u32,
}

/// A triangle on the target.
pub(super) struct Triangle {
    /// Its corners in 256ths of a pixel, which every place is a whole number of, and twice its area
    /// with a sign: positive where they go clockwise.
    corners: [[i64; 2]; 3],
    area: i64,
    /// The primitive's number, and the number its first vertex holds.
    pub(super) primitive: u32,
    pub(super) number: u32,
}

impl Triangle {
    /// Which side of the line from `a` to `b` the point `p` lies on: 0 on it.
    fn side([a, b]: [[i64; 2]; 2], p: [i64; 2]) -> i64 {
        (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
    }

    fn sides(&self, p: [i64; 2]) -> [i64; 3] {
        let [a, b, c] = self.corners;
        [[a, b], [b, c], [c, a]].map(|edge| Self::side(edge, p) * self.area.signum())
    }

    /// Whether `p` lies two 256ths of a pixel or more from each edge. An edge's middle, which a patch of
    /// several triangles has a corner at, may lie between two of those.
    fn clear(&self, p: [i64; 2]) -> bool {
        let [a, b, c] = self.corners;
        [[a, b], [b, c], [c, a]].into_iter().all(|edge| {
            let [across, down] = [0, 1].map(|axis| edge[1][axis] - edge[0][axis]);
            let side = Self::side(edge, p);
            side * side >= 4 * (across * across + down * down)
        })
    }

    pub(super) fn holds(&self, p: [i64; 2]) -> bool {
        self.sides(p).iter().all(|&side| side > 0)
    }

    pub(super) fn clockwise(&self) -> bool {
        self.area > 0
    }
}

/// Every sample of the target: its place in the target's list, and in 256ths of a pixel.
pub(super) fn samples(kit: &Kit) -> impl Iterator<Item = (usize, [i64; 2])> + '_ {
    let pixels = (0..SIDE * SIDE).map(|at| [at % SIDE, at / SIDE].map(|at| 256 * i64::from(at)));
    let all = pixels.flat_map(|[x, y]| kit.places().iter().map(move |at| [x + at[0], y + at[1]]));
    all.enumerate()
}

impl Drawn {
    fn new(lot: &mut Lot) -> Drawn {
        let strip = lot.one_in(2);
        let indexed = (!lot.one_in(3)).then(|| lot.below(2) as usize);
        let count = match strip {
            true => 3 + lot.below(COUNT - 2),
            false => 3 * (1 + lot.below(COUNT / 3)),
        };
        // Past the buffers' offsets, of up to 4 vertices and 2 instances, all lie in the buffers.
        let span = VERTICES - 4;
        let first = lot.below(span - COUNT);
        let vertices = (0..count).map(|at| match indexed {
            None => Some(at),
            Some(_) if strip && at > 1 && at + 1 < count && lot.one_in(5) => None,
            Some(_) => Some(lot.below(span - first)),
        });
        let vertices = vertices.collect();
        let instances = 1 + lot.below(3);
        let indirect = lot.one_in(3);
        // Metal's call for vertices in a row that names a first instance has no step here: the
        // buffer's words name it.
        let from = if indexed.is_some() || indirect {
            INSTANCES - 2 - instances
        } else {
            1
        };
        Drawn {
            patches: None,
            primitive: match strip {
                true => PrimitiveType::TriangleStrip,
                false => PrimitiveType::Triangle,
            },
            first,
            vertices,
            indexed,
            indirect,
            instances,
            first_instance: lot.below(from),
        }
    }

    /// A draw of patches, which take three vertices each.
    fn of(lot: &mut Lot, patches: Patches) -> Drawn {
        let count = 3 * (1 + lot.below(COUNT / 3));
        let span = VERTICES - 4;
        let instances = 1 + lot.below(3);
        Drawn {
            patches: Some(patches),
            primitive: PrimitiveType::Triangle,
            first: match patches.indexed {
                None => 3 * lot.below((span - COUNT) / 3),
                Some(_) => 0,
            },
            vertices: (0..count)
                .map(|at| Some(patches.indexed.map_or(at, |_| lot.below(span))))
                .collect(),
            indexed: patches.indexed,
            indirect: lot.one_in(3),
            instances,
            first_instance: lot.below(INSTANCES - 2 - instances),
        }
    }

    /// The vertices of each triangle, its first one first, by their places behind the draw's first:
    /// every other triangle of a strip takes its last two the other way about.
    fn threes(&self) -> Vec<[u32; 3]> {
        let mut all = Vec::new();
        let mut take = |three: &[Option<u32>], turned: bool| {
            if let [Some(a), Some(b), Some(c)] = *three {
                all.push(if turned { [a, c, b] } else { [a, b, c] });
            }
        };
        if self.primitive == PrimitiveType::Triangle {
            self.vertices.chunks(3).for_each(|three| take(three, false));
            return all;
        }
        for strip in self.vertices.split(Option::is_none) {
            for (at, three) in strip.windows(3).enumerate() {
                take(three, at % 2 == 1);
            }
        }
        all
    }

    /// The places of the draw's instances in their buffer.
    pub(super) fn instances(&self, held: &Held) -> std::ops::Range<u32> {
        let first = self.first_instance + held.offsets[1].unwrap_or(0);
        first..first + self.instances
    }

    /// The triangles the instance at place `instance` puts in `viewport`.
    pub(super) fn triangles(
        &self,
        kit: &Kit,
        held: &Held,
        (instance, viewport): (u32, &ViewportRect),
    ) -> Vec<Triangle> {
        let (shift, _) = kit.shapes.instances[instance as usize];
        let first = self.first + held.offsets[0].unwrap_or(0);
        let threes = (0u32..).zip(self.threes()).map(|(primitive, three)| {
            let corners = three.map(|vertex| {
                let [x, y] = kit.shapes.vertices[(first + vertex) as usize];
                let along = |to: i32, origin: f64, size: f64| {
                    i64::from(to + 128) * size as i64 + 256 * origin as i64
                };
                [
                    along(x + shift[0], viewport.origin[0], viewport.size[0]),
                    along(-(y + shift[1]), viewport.origin[1], viewport.size[1]),
                ]
            });
            let numbered = self.patches.map_or(0, |_| self.first / 3);
            Triangle {
                corners,
                area: Triangle::side([corners[0], corners[1]], corners[2]),
                primitive: numbered + primitive,
                number: Shapes::number(first + three[0]),
            }
        });
        threes.collect()
    }

    /// Whether every device draws the same of it under `held`: state enough to draw at all, no
    /// triangle without an area and no edge through a sample, and no bias of a depth that is 0 or
    /// that leaves the viewport's.
    pub(super) fn exact(&self, kit: &Kit, held: &Held) -> bool {
        let Some(pipeline) = held.pipeline.map(|at| &kit.pipelines[at]) else {
            return false;
        };
        if pipeline.patches != self.patches {
            return false;
        }
        let areas = if pipeline.two { 2 } else { 1 };
        let (viewports, scissors) = (held.viewports.len(), held.scissors.len());
        // Metal takes one scissor rectangle or as many as viewports.
        if held.offsets.contains(&None)
            || viewports < areas
            || scissors < areas
            || scissors > 1 && scissors != viewports
        {
            return false;
        }
        self.instances(held).all(|instance| {
            let viewport = held.viewport(kit, instance);
            let depth = kit.shapes.depth(instance);
            // `depths-past-both-ends-of-a-viewport`'s question: what is clamped to a depth other than
            // 0 or 1 where the fragment may leave samples out.
            let [near, far] = viewport.depth;
            let leaves_out = pipeline.alpha_to_coverage
                || matches!(
                    pipeline.fragment,
                    Fragment::EveryOther | Fragment::SomeSamples
                );
            let clamped = match depth {
                ..0 => near,
                0..=8 => 0.0,
                _ => far,
            };
            if held.clip == DepthClipMode::Clamp && leaves_out && clamped != 0.0 && clamped != 1.0 {
                return false;
            }
            if held.bias != 0 && pipeline.fragment != Fragment::Deep {
                let kept = held.depth(depth, viewport);
                let within = near.min(far)..=near.max(far);
                if !(1..=8).contains(&depth) || held.unbiased(depth, viewport) <= 0.0 {
                    return false;
                }
                if !within.contains(&kept) {
                    return false;
                }
            }
            let triangles = self.triangles(kit, held, (instance, viewport));
            triangles.iter().all(|triangle| {
                let one = self.patches.is_none_or(|patches| patches.factor == 1);
                let clear = |at| match one {
                    true => !triangle.sides(at).contains(&0),
                    false => triangle.clear(at),
                };
                triangle.area != 0 && samples(kit).all(|(_, at)| clear(at))
            })
        })
    }

    /// The words of the draw's counts, of indices from the row's `at`th place on.
    pub(super) fn arguments(&self, at: u32) -> [u32; 5] {
        let count = self.vertices.len() as u32;
        if self.patches.is_some() {
            return [
                count / 3,
                self.instances,
                self.first / 3,
                self.first_instance,
                0,
            ];
        }
        match self.indexed {
            None => [count, self.instances, self.first, self.first_instance, 0],
            Some(_) => [
                count,
                self.instances,
                at * PLACES,
                self.first,
                self.first_instance,
            ],
        }
    }
}

impl Held {
    /// The viewport's number, and the scissor rectangle's, of the instance at place `instance`.
    pub(super) fn area(&self, kit: &Kit, instance: u32) -> usize {
        let two = (self.pipeline).is_some_and(|at| kit.pipelines[at].two);
        if two {
            instance as usize & 1
        } else {
            0
        }
    }

    fn viewport(&self, kit: &Kit, instance: u32) -> &ViewportRect {
        &self.viewports[self.area(kit, instance)]
    }

    fn unbiased(&self, eighths: i32, viewport: &ViewportRect) -> f64 {
        let [near, far] = viewport.depth;
        near + f64::from(eighths) / 8.0 * (far - near)
    }

    /// The depth a primitive at `eighths` of the viewport's depths has behind the bias.
    pub(super) fn depth(&self, eighths: i32, viewport: &ViewportRect) -> f64 {
        let depth = self.unbiased(eighths, viewport);
        match self.bias {
            0 => depth,
            // The last place of a depth of 32 bits, by its own exponent.
            bias => depth + f64::from(bias) * (depth.log2().floor() - 23.0).exp2(),
        }
    }
}

/// A rectangle at a chance place, which may reach `past` the target's edges.
fn rectangle(lot: &mut Lot, past: u32) -> ([i64; 2], [u32; 2]) {
    let mut along = || {
        // A viewport's side is a multiple of 4, so each vertex lies on a whole 256th of a pixel.
        let size = 4 * (2 + lot.below((SIDE + past) / 4 - 1));
        let room = SIDE + 2 * past - size;
        (i64::from(lot.below(room + 1)) - i64::from(past), size)
    };
    let ((x, width), (y, height)) = (along(), along());
    ([x, y], [width, height])
}

/// The setters before a draw behind `held`: some of the state anew. Every other one to the value that
/// stands comes behind one to another value. The first of an encoder sets what a draw can't do without.
/// No buffer or offset is set again before a draw used it. Beside patches no setter at all sets the
/// value that stands, or anything again that no draw used. Metal's validation layer warns of each.
fn sets(lot: &mut Lot, kit: &Kit, held: &Held, begins: bool) -> Vec<Set> {
    let mut sets = Vec::new();
    if begins {
        sets.extend([Set::Buffer(0), Set::Buffer(1)]);
    }
    let mut pipeline = held.pipeline;
    if begins || lot.one_in(2) {
        let at = lot.below(STATES as u32) as usize;
        pipeline = Some(at);
        sets.push(Set::Pipeline(at));
    }
    let two = pipeline.is_some_and(|at| kit.pipelines[at].two);
    let count = if two || lot.one_in(4) { 2 } else { 1 };
    if lot.one_in(3) || held.viewports.len() < count {
        let viewports = (0..count).map(|_| {
            let (origin, size) = rectangle(lot, 4);
            ViewportRect {
                origin: origin.map(|at| at as f64),
                size: size.map(f64::from),
                depth: lot.of(&[[0.0, 1.0], [0.0, 1.0], [0.25, 0.75], [1.0, 0.0], [0.0, 0.5]]),
            }
        });
        sets.push(Set::Viewports(viewports.collect()));
    }
    if lot.one_in(3) || held.scissors.len() < count {
        let scissors = (0..count).map(|_| {
            let (origin, size) = rectangle(lot, 0);
            let [x, y] = origin.map(|at| at as u64);
            ScissorBox::new(x, y, size[0].into(), size[1].into())
        });
        sets.push(Set::Scissors(scissors.collect()));
    }
    if lot.one_in(2) {
        sets.push(Set::DepthStencilState(lot.below(STATES as u32) as usize));
    }
    if lot.one_in(3) {
        let mut reference = || lot.of(&[0u32, 1, 0x0f, 0x5a, 0xff]);
        let (front, back) = (reference(), reference());
        sets.push(Set::References(match lot.one_in(2) {
            true => [front; 2],
            false => [front, back],
        }));
    }
    if lot.one_in(3) {
        sets.push(Set::Cull(lot.of(&[
            CullMode::None,
            CullMode::Front,
            CullMode::Back,
        ])));
    }
    if lot.one_in(3) {
        let windings = [Winding::Clockwise, Winding::CounterClockwise];
        sets.push(Set::FrontFacing(lot.of(&windings)));
    }
    if lot.one_in(4) {
        let clips = [DepthClipMode::Clip, DepthClipMode::Clamp];
        sets.push(Set::DepthClip(lot.of(&clips)));
    }
    if lot.one_in(4) {
        let bias = lot.of(&[0, 1 << 20, -(1 << 20), 1 << 21]);
        sets.push(Set::DepthBias(bias, lot.of(&[0.0, 1.0])));
    }
    if lot.one_in(3) {
        sets.push(Set::BlendColor([0; 4].map(|_: u32| lot.below(2))));
    }
    for (at, end) in [5, 3].into_iter().enumerate() {
        if lot.one_in(3) {
            let first = lot.below(end);
            if !begins {
                sets.push(Set::Offset(at, first));
            }
        }
    }
    let mut now = held.clone();
    let mut all = Vec::new();
    for set in sets {
        if set.stands(&now) {
            if kit.with_patches() || matches!(set, Set::Offset(..)) {
                continue;
            }
            if lot.one_in(2) {
                all.push(set.other());
            }
        }
        set.apply(&mut now);
        all.push(set);
    }
    all
}

/// A draw of a row and the setters before it.
pub(super) type Turn = by_lot::Turn<Set, Drawn>;

/// The state each of `turns` is drawn under, with its draw.
pub(super) fn drawn(turns: &[Turn]) -> Vec<(u32, Held, &Drawn)> {
    let mut held = Held::defaults();
    let mut all = Vec::new();
    for turn in turns {
        if turn.begins {
            held = Held::defaults();
        }
        turn.sets.iter().for_each(|set| set.apply(&mut held));
        if let Some(drawn) = &turn.drawn {
            all.push((turn.at, held.clone(), drawn));
        }
    }
    all
}

/// The row's draws. Each is drawn again until every device answers it alike and it changes a texel;
/// one in eight may change none, and so may one that four hundred tries found no texel for.
pub(super) fn turns(lot: &mut Lot, kit: &Kit) -> Vec<Turn> {
    let mut all: Vec<Turn> = Vec::new();
    let mut held = Held::defaults();
    let mut targets = Targets::cleared(kit);
    for at in 0..DRAWS {
        let begins = at == 0 || lot.one_in(5);
        let quiet = lot.one_in(8);
        if begins {
            held = Held::defaults();
        }
        for again in 0.. {
            let sets = sets(lot, kit, &held, begins);
            let mut now = held.clone();
            sets.iter().for_each(|set| set.apply(&mut now));
            let patches = now.pipeline.and_then(|at| kit.pipelines[at].patches);
            let drawn = match patches {
                Some(patches) => Drawn::of(lot, patches),
                None => Drawn::new(lot),
            };
            if !drawn.exact(kit, &now) {
                continue;
            }
            let mut after = targets.clone();
            after.draw(kit, &now, (at, &drawn));
            if quiet || again > 400 || after != targets {
                (held, targets) = (now, after);
                all.push(Turn {
                    at,
                    begins,
                    sets,
                    drawn: Some(drawn),
                });
                break;
            }
        }
    }
    all
}
