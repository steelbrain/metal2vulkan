//! What Metal's documentation says a row's draws leave in its targets, worked out a sample at a time.
//!
//! The recording is Metal's own answer and the only one a replay is held to. This one picks the draws
//! that change a texel, and tells which draws and setters a wrong answer needs.

use super::lot::{drawn, samples, Drawn, Fragment, Held, Kit, Set, Triangle, Turn};
use super::SIDE;
use crate::cases::extended_range_targets::half_bits;
use crate::render::{Blend, ColorState};
use metal2vulkan::metal::state::StencilDescriptor;
use metal2vulkan::metal::{
    BlendFactor, BlendOperation, ColorWriteMask, CompareFunction, CullMode, DepthClipMode,
    PixelFormat, StencilOperation, Winding,
};

/// One sample of every target. A quarter is its value, a third its code, of 255.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Sample {
    quarters: [f64; 4],
    names: [u32; 4],
    thirds: [f64; 4],
    depth: f64,
    stencil: u32,
}

/// The targets of a row.
#[derive(Clone, PartialEq)]
pub(super) struct Targets(Vec<Sample>);

/// The bytes of each plane a row reads: quarters, names, thirds, depth, stencil.
pub(super) type Planes = [Vec<u8>; 5];

fn passes(compare: CompareFunction, new: f64, kept: f64) -> bool {
    match compare {
        CompareFunction::Never => false,
        CompareFunction::Less => new < kept,
        CompareFunction::Equal => new == kept,
        CompareFunction::LessEqual => new <= kept,
        CompareFunction::Greater => new > kept,
        CompareFunction::NotEqual => new != kept,
        CompareFunction::GreaterEqual => new >= kept,
        CompareFunction::Always => true,
        other => unreachable!("Metal has no {other:?} here"),
    }
}

/// What `operation` leaves of a stencil of `kept`.
fn stencil(face: &StencilDescriptor, operation: StencilOperation, kept: u32, to: u32) -> u32 {
    let new = match operation {
        StencilOperation::Keep => kept,
        StencilOperation::Zero => 0,
        StencilOperation::Replace => to,
        StencilOperation::IncrementClamp => (kept + 1).min(0xff),
        StencilOperation::DecrementClamp => kept.saturating_sub(1),
        StencilOperation::Invert => !kept,
        StencilOperation::IncrementWrap => kept + 1,
        StencilOperation::DecrementWrap => kept.wrapping_sub(1),
        other => unreachable!("Metal has no {other:?} here"),
    };
    (kept & !face.write_mask | new & face.write_mask) & 0xff
}

/// `source` over `kept` through the target's blend and mask. `whole` is what 1 is in it; its alpha
/// is a source's alpha of 0 or `whole`.
fn color(
    state: &ColorState,
    [source, kept]: [[f64; 4]; 2],
    constant: [u32; 4],
    whole: f64,
) -> [f64; 4] {
    let alpha = source[3] / whole;
    let factor = |factor: BlendFactor, channel: usize| match factor {
        BlendFactor::Zero => 0.0,
        BlendFactor::One => 1.0,
        BlendFactor::SourceAlpha => alpha,
        BlendFactor::OneMinusSourceAlpha => 1.0 - alpha,
        BlendFactor::BlendColor => f64::from(constant[channel]),
        BlendFactor::OneMinusBlendColor => 1.0 - f64::from(constant[channel]),
        BlendFactor::BlendAlpha => f64::from(constant[3]),
        BlendFactor::OneMinusBlendAlpha => 1.0 - f64::from(constant[3]),
        other => unreachable!("the lot has no {other:?}"),
    };
    let blended = |blend: Blend, channel: usize| {
        let (to, from, operation) = match channel {
            3 => (blend.source_alpha, blend.destination_alpha, blend.alpha),
            _ => (blend.source_rgb, blend.destination_rgb, blend.rgb),
        };
        let (new, old) = (source[channel], kept[channel]);
        let (scaled, under) = (new * factor(to, channel), old * factor(from, channel));
        match operation {
            BlendOperation::Add => scaled + under,
            BlendOperation::Subtract => scaled - under,
            BlendOperation::ReverseSubtract => under - scaled,
            BlendOperation::Min => new.min(old),
            BlendOperation::Max => new.max(old),
            other => unreachable!("the lot has no {other:?}"),
        }
    };
    let masks = [
        ColorWriteMask::RED,
        ColorWriteMask::GREEN,
        ColorWriteMask::BLUE,
        ColorWriteMask::ALPHA,
    ];
    std::array::from_fn(|channel| {
        if state.write_mask.as_raw() & masks[channel].as_raw() == 0 {
            return kept[channel];
        }
        let value = match state.blend {
            None => source[channel],
            Some(blend) => blended(blend, channel),
        };
        // A target of codes keeps what lies between 0 and 1.
        match state.format {
            PixelFormat::RGBA16Float => value,
            _ => value.clamp(0.0, whole),
        }
    })
}

impl Targets {
    /// What the first pass clears to.
    pub(super) fn cleared(kit: &Kit) -> Targets {
        let sample = Sample {
            quarters: [0.25, 0.5, 0.75, 1.0],
            names: [255, 0, 0, 0],
            thirds: [85.0, 0.0, 255.0, 255.0],
            depth: 0.5,
            stencil: 0x3c,
        };
        Targets(vec![sample; (SIDE * SIDE * kit.samples) as usize])
    }

    /// The targets behind `turns`.
    pub(super) fn behind(kit: &Kit, turns: &[Turn]) -> Targets {
        let mut targets = Targets::cleared(kit);
        for (at, held, draw) in drawn(turns) {
            targets.draw(kit, &held, (at, draw));
        }
        targets
    }

    /// The row's draw `at` under `held`.
    pub(super) fn draw(&mut self, kit: &Kit, held: &Held, (at, drawn): (u32, &Drawn)) {
        for instance in drawn.instances(held) {
            let area = held.area(kit, instance);
            let viewport = &held.viewports[area];
            let eighths = kit.shapes.depth(instance);
            if held.clip == DepthClipMode::Clip && !(0..=8).contains(&eighths) {
                continue;
            }
            let depth = held.depth(eighths, viewport);
            for triangle in drawn.triangles(kit, held, (instance, viewport)) {
                self.triangle(kit, held, (at, instance, area), &triangle, depth);
            }
        }
    }

    fn triangle(
        &mut self,
        kit: &Kit,
        held: &Held,
        (at, instance, area): (u32, u32, usize),
        triangle: &Triangle,
        depth: f64,
    ) {
        let pipeline = &kit.pipelines[held.pipeline.expect("a draw has a pipeline")];
        let front = triangle.clockwise() == (held.winding == Winding::Clockwise);
        let culled = match held.cull {
            CullMode::None => false,
            CullMode::Front => front,
            CullMode::Back => !front,
        };
        let gone = pipeline.fragment == Fragment::EveryOther && triangle.primitive % 2 == 1;
        if culled || gone {
            return;
        }
        // The fragment function's words.
        let k = triangle.number + 11 * instance + 5 * at;
        let digits = [k & 3, k >> 2 & 3, k >> 4 & 3].map(f64::from);
        let opaque = f64::from(k >> 1 & 1);
        let [x, y, z] = digits;
        let quarters = [x * 0.25, y * 0.25, z * 0.25, opaque];
        let thirds = [z * 85.0, x * 85.0, y * 85.0, opaque * 255.0];
        let names = [at, triangle.primitive, k, u32::from(front)];
        if pipeline.alpha_to_coverage && opaque == 0.0 {
            return;
        }
        let mut depth = match pipeline.fragment {
            Fragment::Deep => f64::from(1 + (k & 7)) * 0.125,
            _ => depth,
        };
        if held.clip == DepthClipMode::Clamp {
            let [near, far] = held.viewports[area].depth;
            depth = depth.clamp(near.min(far), near.max(far));
        }
        let scissor = &held.scissors[area];
        let tests = held.tests.map(|at| &kit.tests[at]);
        let reference = held.references[usize::from(!front)];
        for (place, p) in samples(kit) {
            let within = |at: i64, origin: u64, size: u64| {
                let pixel = (at >> 8) as u64;
                (origin..origin + size).contains(&pixel)
            };
            let covered = pipeline.fragment != Fragment::SomeSamples
                || k >> (place as u32 % kit.samples) & 1 == 1;
            if !covered
                || !within(p[0], scissor.x, scissor.width)
                || !within(p[1], scissor.y, scissor.height)
                || !triangle.holds(p)
            {
                continue;
            }
            let sample = &mut self.0[place];
            if let Some(tests) = tests {
                let face = match front {
                    true => &tests.front_face_stencil,
                    false => &tests.back_face_stencil,
                };
                let masked = |stencil: u32| f64::from(stencil & face.read_mask & 0xff);
                let stands = passes(
                    face.stencil_compare_function,
                    masked(reference),
                    masked(sample.stencil),
                );
                let near = passes(tests.depth_compare_function, depth, sample.depth);
                let operation = match (stands, near) {
                    (false, _) => face.stencil_failure_operation,
                    (true, false) => face.depth_failure_operation,
                    (true, true) => face.depth_stencil_pass_operation,
                };
                sample.stencil = stencil(face, operation, sample.stencil, reference);
                if !stands || !near {
                    continue;
                }
                if tests.depth_write_enabled {
                    sample.depth = depth;
                }
            }
            let [of_quarters, of_thirds] = &pipeline.colors;
            let under = [quarters, sample.quarters];
            sample.quarters = color(of_quarters, under, held.blend, 1.0);
            sample.names = names;
            sample.thirds = color(of_thirds, [thirds, sample.thirds], held.blend, 255.0);
        }
    }

    pub(super) fn planes(&self, kit: &Kit) -> Planes {
        let mut planes = [const { Vec::new() }; 5];
        for sample in &self.0 {
            for value in sample.quarters {
                // Zero of either sign is zero.
                planes[0].extend(half_bits(value as f32 + 0.0).to_le_bytes());
            }
            planes[1].extend(sample.names.into_iter().flat_map(u32::to_le_bytes));
            let mut codes = sample.thirds.map(|code| code as u8);
            if kit.thirds.0 == PixelFormat::BGRA8Unorm {
                codes.swap(0, 2);
            }
            planes[2].extend(&codes[..kit.thirds.1]);
            planes[3].extend((sample.depth as f32).to_le_bytes());
            planes[4].push(sample.stencil as u8);
        }
        planes
    }
}

/// Whether every draw of `turns` is one all devices answer alike ([`Drawn::exact`]), there is one, and
/// no setter moves the offset of a buffer its encoder has not set, which Metal refuses.
pub(super) fn sound(kit: &Kit, turns: &[Turn]) -> bool {
    let mut set = [false; 2];
    for turn in turns {
        if turn.begins {
            set = [false; 2];
        }
        for setter in &turn.sets {
            match setter {
                Set::Buffer(at) => set[*at] = true,
                Set::Offset(at, _) if !set[*at] => return false,
                _ => {}
            }
        }
    }
    let all = drawn(turns);
    !all.is_empty() && all.iter().all(|(_, held, drawn)| drawn.exact(kit, held))
}
