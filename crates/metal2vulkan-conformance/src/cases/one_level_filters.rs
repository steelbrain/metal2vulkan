//! Which of a sampler's two filters Metal applies to a texture of **one level**, at an explicit
//! level and at a kernel's bias.
//!
//! A sampler whose minifying and magnifying filters differ names its filter by the level: the
//! magnifying one at a level of 0 or below, the minifying one above it. On a texture of one level
//! the clamp into the texture's levels takes every level to 0, so whether Metal reads the level
//! before or after that clamp is the whole question: after it, every sample would magnify. A Metal
//! probe of a one-level `rgba8Unorm` texture through samplers without a mip filter (job
//! m3-max-87718, the Apple M3 Max on macOS 27.0.1) read the choice before the clamp, and
//! `metal2vulkan`'s `lower::sampler::level` states the rule so. This case puts the question to
//! Metal under every mip filter and through clamps that move the level across 0 from either side,
//! and compares the runtime's answer, the device's own sampler, with Metal's.
//!
//! **The texture** is 16 by 4 `R32Float` of one level, texel `(x, y)` holding `1 + x + 16 y`, so a
//! sample names the texel it read and how it read it. **The lanes** sample a quarter of a texel
//! past each texel's centre toward its right neighbour, in each row (60 positions, the probe's), at
//! each of the probe's nine levels: -2, -0.5, 0, 1/64, 1/4, 1/2, 1, 2 and 5. There a nearest filter
//! reads texel `(x, y)` and a linear one `3/4` of it and `1/4` of `(x + 1, y)`, its value plus
//! `1/4`, exact in `float` on every device; a level is a value a `half` holds, so Metal's rounding
//! of it moves nothing.
//!
//! **The rows** are every `MTLSamplerMipFilter`, crossed with the two `(min, mag)` pairs whose
//! filters differ, crossed with three clamps: Metal's defaults `[0, FLT_MAX]`, `lodMinClamp` 1
//! (which raises every level above 0) and `lodMaxClamp` 0 (which lowers every level to 0). The
//! two clamps tell the sampler's clamp apart from the texture's: a choice read after the
//! sampler's clamp minifies at every level of the first and magnifies at every level of the
//! second.
//!
//! **`sampler-one-level-filters-level`**: the owned fixture `unv_runtime_levels`' `unv_rpos2d`
//! samples at `(p.x, p.y)` at `level(p.z)` through the runtime sampler at `[[sampler(0)]]` and
//! writes the first channel. **`sampler-one-level-filters-bias`**: `mip_level_sampling`'s
//! `mip_bias_kernel` samples at `bias(p.z)`, a kernel's level `p.z`, and writes the `float4`.
//!
//! **What Metal answered** (the Apple M3 Max on macOS 27.0.1, job m3-max-87749), alike in both
//! cases and under all three mip filters, every lane of a cell one filter (`mag` the magnifying
//! filter, `min` the minifying one):
//!
//! | clamp | -2 | -0.5 | 0 | 1/64 | 1/4 | 1/2 | 1 | 2 | 5 |
//! |---|---|---|---|---|---|---|---|---|---|
//! | `[0, FLT_MAX]` | mag | mag | mag | min | min | min | min | min | min |
//! | `lodMinClamp` 1 | min | min | min | min | min | min | min | min | min |
//! | `lodMaxClamp` 0 | mag | mag | mag | mag | mag | mag | mag | mag | mag |
//!
//! So Metal reads its choice after the sampler's clamp and before the clamp into the texture's
//! one level, the rule `tests` holds every recorded lane to. The device's own sampler takes
//! Vulkan's choice, which reads `λ` after the sampler's `[minLod, maxLod]` and before the view's
//! levels, so the runtime's answer is expected to be Metal's on every device.
//!
//! Nothing here can fault a GPU: one compute dispatch of 540 threads a row, one read-only 16 by 4
//! texture, no loop.

use crate::allowance::Allowance;
use crate::case::{
    call, made, Abort, Bindings, Case, Failure, Input, MetalSource, SamplerSpec, Side,
};
use crate::fixture::{Fixture, METAL_TEXT, RUNTIME_TEXT};
use crate::recording::ShaderRef;
use crate::texture::{TextureRequest, Upload};
use crate::transcript::{ByteLayout, Digest, Element, Gaps, Node, Observed, Region, Sites, Value};
use metal2vulkan::metal::{PixelFormat, SamplerMinMagFilter, SamplerMipFilter};

/// The texture's width and height.
const WIDTH: u32 = 16;
const HEIGHT: u32 = 4;

/// The levels every position is sampled at: the probe's nine, each a value a `half` holds.
const LEVELS: [f32; 9] = [-2.0, -0.5, 0.0, 0.015_625, 0.25, 0.5, 1.0, 2.0, 5.0];

/// The byte every output buffer holds before a row runs.
const FILL: u8 = 0xab;

/// The threads a group: the 540 lanes are nine groups of 60, so the grid is whole groups on every
/// device.
const GROUP: u32 = 60;

/// Every `MTLSamplerMipFilter`.
const MIP_FILTERS: [(&str, SamplerMipFilter); 3] = [
    ("not-mipmapped", SamplerMipFilter::NotMipmapped),
    ("nearest", SamplerMipFilter::Nearest),
    ("linear", SamplerMipFilter::Linear),
];

/// The two `(min, mag)` pairs whose filters differ.
const FILTER_PAIRS: [(&str, SamplerMinMagFilter, SamplerMinMagFilter); 2] = [
    (
        "nearest-min-linear-mag",
        SamplerMinMagFilter::Nearest,
        SamplerMinMagFilter::Linear,
    ),
    (
        "linear-min-nearest-mag",
        SamplerMinMagFilter::Linear,
        SamplerMinMagFilter::Nearest,
    ),
];

/// The `(lodMinClamp, lodMaxClamp)` pairs: Metal's defaults, a lower bound above 0 and an upper
/// bound of 0.
const CLAMPS: [(&str, f32, f32); 3] = [
    ("clamp-default", 0.0, f32::MAX),
    ("clamp-from-1", 1.0, f32::MAX),
    ("clamp-to-0", 0.0, 0.0),
];

/// What the kernel reads the level as.
#[derive(Clone, Copy, Debug)]
enum Kind {
    /// `level(p.z)`, through `unv_rpos2d`, which writes the first channel.
    Level,
    /// `bias(p.z)`, through `mip_bias_kernel`, which writes the `float4`.
    Bias,
}

/// One case of this module.
#[derive(Clone, Copy, Debug)]
pub struct OneLevelFilters {
    name: &'static str,
    kind: Kind,
}

/// Every case of this module.
pub fn all() -> Vec<Box<dyn Case>> {
    [
        ("sampler-one-level-filters-level", Kind::Level),
        ("sampler-one-level-filters-bias", Kind::Bias),
    ]
    .into_iter()
    .map(|(name, kind)| Box::new(OneLevelFilters { name, kind }) as Box<dyn Case>)
    .collect()
}

/// Texel `(x, y)`: `1 + x + 16 y`, a small integer exact in `float`.
fn texel(x: u32, y: u32) -> f32 {
    (1 + x + WIDTH * y) as f32
}

/// The texture's texels, row by row.
fn texture_bytes() -> Vec<u8> {
    (0..HEIGHT)
        .flat_map(|y| (0..WIDTH).map(move |x| texel(x, y)))
        .flat_map(f32::to_le_bytes)
        .collect()
}

/// The texels each lane samples beside: every texel but a row's last, row by row.
fn positions() -> Vec<(u32, u32)> {
    (0..HEIGHT)
        .flat_map(|y| (0..WIDTH - 1).map(move |x| (x, y)))
        .collect()
}

/// The lanes: every position at each level, level by level.
fn lanes() -> u32 {
    (LEVELS.len() * positions().len()) as u32
}

/// The parameter buffer: `(s, t, level, 0)` a lane, a quarter of a texel past the texel's centre
/// toward its right neighbour.
fn params() -> Vec<u8> {
    let mut out = Vec::new();
    for &level in &LEVELS {
        for (x, y) in positions() {
            let s = (x as f32 + 0.75) / WIDTH as f32;
            let t = (y as f32 + 0.5) / HEIGHT as f32;
            for word in [s, t, level, 0.0] {
                out.extend(word.to_le_bytes());
            }
        }
    }
    out
}

/// Every row: its name and the sampler state it makes.
fn rows() -> Vec<(String, SamplerSpec)> {
    let mut out = Vec::new();
    for (mip_name, mip) in MIP_FILTERS {
        for (pair, min, mag) in FILTER_PAIRS {
            for (clamp, lo, hi) in CLAMPS {
                let mut spec = SamplerSpec::new().mipped(mip).clamped_from(lo);
                spec.lod_max_clamp = hi;
                spec.min_filter = min;
                spec.mag_filter = mag;
                out.push((format!("{mip_name}-{pair}-{clamp}"), spec));
            }
        }
    }
    out
}

impl OneLevelFilters {
    /// The fixture and entry point the case runs.
    fn fixture(&self) -> Fixture {
        match self.kind {
            Kind::Level => Fixture {
                name: "unv_runtime_levels",
                entry: "unv_rpos2d",
            },
            Kind::Bias => Fixture {
                name: "mip_level_sampling",
                entry: "mip_bias_kernel",
            },
        }
    }

    /// The `float`s a lane writes.
    fn lane_floats(&self) -> u32 {
        match self.kind {
            Kind::Level => 1,
            Kind::Bias => 4,
        }
    }

    /// The bytes a row's output buffer takes.
    fn output_bytes(&self) -> usize {
        (lanes() * self.lane_floats() * 4) as usize
    }

    /// The layout a row's output is read under: one row of the layout a level, its positions'
    /// results in order, so a diff names the level and the position.
    fn layout(&self) -> ByteLayout {
        let row_elements = positions().len() as u32 * self.lane_floats();
        let rows = LEVELS.len() as u32;
        ByteLayout {
            region: Region::Buffer {
                offset: 0,
                length: self.output_bytes() as u64,
            },
            element: Element::F32,
            row_offset: 0,
            row_elements,
            row_pitch: row_elements * 4,
            rows,
            image_pitch: rows * row_elements * 4,
            images: 1,
            gaps: Gaps::Compared,
        }
    }
}

impl Case for OneLevelFilters {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let fixture = self.fixture();
        let mut shaders = Vec::new();
        for extension in [RUNTIME_TEXT, METAL_TEXT] {
            shaders.push(ShaderRef {
                fixture: format!("{}{extension}", fixture.name),
                entry: fixture.entry.to_owned(),
                source_sha256: crate::sha256_hex(fixture.text(extension)?.as_bytes()),
            });
        }
        Ok(shaders)
    }

    fn allowances(&self) -> Vec<Allowance> {
        // Nothing is loosened: every sample of every row compares exactly. Every row samples
        // through the runtime sampler at `[[sampler(0)]]`, which the runtime's pipelines note as
        // scaled (`crate::replay::pixel_sampler_scaling_notice` holds why); the declaration sits
        // at the notices site alone.
        vec![crate::replay::pixel_sampler_scaling_notice()]
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let fixture = self.fixture();
        let mut inputs = vec![
            Input {
                name: "air".to_owned(),
                digest: Digest::sha256(fixture.text(RUNTIME_TEXT)?.as_bytes()),
            },
            Input {
                name: "air-typed".to_owned(),
                digest: Digest::sha256(fixture.text(METAL_TEXT)?.as_bytes()),
            },
            Input::bytes("entry", fixture.entry.as_bytes()),
            Input::bytes("buffer:params", &params()),
            Input::bytes("buffer:out", &vec![FILL; self.output_bytes()]),
            Input::bytes("texture:level-0", &texture_bytes()),
        ];
        for (name, spec) in rows() {
            inputs.push(Input::bytes(format!("sampler:{name}"), &spec.words()));
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let fixture = self.fixture();
        let loaded = fixture.loaded().map_err(|why| Abort {
            at: "library".to_owned(),
            failure: Failure::named("FixtureNotRead", why),
        })?;
        let library = made(sites, "library", side.library(&loaded.source()))?;
        let pipeline = made(
            sites,
            "pipeline",
            side.compute_pipeline(library, fixture.entry),
        )?;
        let bytes = texture_bytes();
        let uploads = [Upload::level_0([WIDTH, HEIGHT], WIDTH * 4, HEIGHT, &bytes)];
        let request =
            TextureRequest::read_2d(PixelFormat::R32Float.as_raw(), WIDTH, HEIGHT).loaded(&uploads);
        let texture = made(sites, "texture", side.texture(&request))?;
        let parameters = made(sites, "buffer/params", side.buffer(&params()))?;

        for (name, spec) in rows() {
            let at = |site: &str| format!("{name}/{site}");
            let sampler = made(sites, &at("sampler"), side.sampler(&spec))?;
            let output = made(
                sites,
                &at("buffer/out"),
                side.buffer(&vec![FILL; self.output_bytes()]),
            )?;
            let command_buffer = made(
                sites,
                &at("dispatch"),
                side.dispatch_threads(
                    pipeline,
                    &Bindings::new(&[texture], &[parameters, output]).sampled(&[sampler]),
                    &[],
                    [lanes(), 1, 1],
                    [GROUP, 1, 1],
                ),
            )?;
            call(
                sites,
                &at("status"),
                side.wait(command_buffer),
                Clone::clone,
            )?;
            let read = call(
                sites,
                &at("read-back"),
                side.read_buffer(output, 0, self.output_bytes()),
                |_| Value::Absent,
            )?;
            sites.push(
                Node::branch(name.clone(), Vec::new())
                    .with(Node::leaf("sampled", Observed::bytes(read, self.layout()))),
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The bytes the committed recording of `case` holds at row `row`, over every outcome of every
    /// answer, or `None` where the tree holds no recording of the case yet. A recording that holds
    /// no bytes at the row is a failure: that is a renamed site.
    fn recorded(case: &str, row: &str) -> Option<Vec<Vec<u8>>> {
        let recording = crate::recording::read(case).ok()?;
        let mut out = Vec::new();
        for answer in &recording.answers {
            for outcome in &answer.outcomes {
                let held = outcome
                    .transcript
                    .root
                    .child(row)
                    .and_then(|node| node.child("sampled"))
                    .map(|node| &node.observed.value);
                match held {
                    Some(Value::Bytes(bytes)) => out.push(bytes.clone()),
                    _ => panic!("{case}: the recording holds no bytes at {row}/sampled"),
                }
            }
        }
        assert!(!out.is_empty(), "{case}: a recording with no outcome");
        Some(out)
    }

    /// Whether a sample at `level` through a sampler clamping the level into `[lo, hi]` minifies:
    /// where `L + q` of the level clamped into the sampler's clamp is above 0, `L` its floor and
    /// `q` its fraction truncated onto sixty-fourths (`lower::sampler::level`). `last`, where
    /// given, also clamps the level into the texture's levels `[0, last]` first, the reading that
    /// module stated before job m3-max-87718: on this texture of one level it magnifies everywhere.
    fn minifies(level: f32, (lo, hi): (f32, f32), last: Option<f32>) -> bool {
        let mut h = level.max(lo).min(hi);
        if let Some(last) = last {
            h = h.max(0.0).min(last);
        }
        let l = h.floor();
        let q = ((h - l) * 64.0).floor() / 64.0;
        l + q > 0.0
    }

    /// What `filter` reads at position `(x, y)`'s lane: the texel, or a linear filter's `3/4` of
    /// it and `1/4` of its right neighbour, which is one more.
    fn sampled(filter: SamplerMinMagFilter, (x, y): (u32, u32)) -> f32 {
        match filter {
            SamplerMinMagFilter::Linear => texel(x, y) + 0.25,
            _ => texel(x, y),
        }
    }

    /// Every lane of every recorded row is the filter Metal's rule names: the minifying one where
    /// the level clamped into the sampler's clamp is above 0 on Metal's grid, before the clamp
    /// into the texture's one level, and the magnifying one elsewhere. The reading that took the
    /// choice after the texture's clamp names the other filter at every lane where the two
    /// readings part, and the case holds such lanes: under the default clamp, at the six levels
    /// above 0, and every level of `lodMinClamp` 1.
    #[test]
    fn the_recorded_filters_are_chosen_before_the_texture_levels_clamp() {
        let mut parted = 0;
        for case in all() {
            let floats = match case.name() {
                "sampler-one-level-filters-level" => 1,
                _ => 4,
            };
            for (row, spec) in rows() {
                let Some(outcomes) = recorded(case.name(), &row) else {
                    return;
                };
                let clamp = (spec.lod_min_clamp, spec.lod_max_clamp);
                let filter = |minify: bool| match minify {
                    true => spec.min_filter,
                    false => spec.mag_filter,
                };
                for bytes in outcomes {
                    for (i, &level) in LEVELS.iter().enumerate() {
                        let before = filter(minifies(level, clamp, None));
                        let after = filter(minifies(level, clamp, Some(0.0)));
                        for (p, &position) in positions().iter().enumerate() {
                            let at = (i * positions().len() + p) * floats * 4;
                            let got = f32::from_le_bytes(
                                bytes[at..at + 4].try_into().expect("four bytes"),
                            );
                            let want = sampled(before, position);
                            assert_eq!(
                                got,
                                want,
                                "{} {row}: level {level} at {position:?} read {got}, where the \
                                 {before:?} filter reads {want}",
                                case.name()
                            );
                            if sampled(after, position) != got {
                                parted += 1;
                            }
                        }
                    }
                }
            }
        }
        // Per case and outcome: 6 rows (3 mip filters, 2 pairs) at 6 levels under the default
        // clamp, and at all 9 under `lodMinClamp` 1, 60 positions each.
        assert!(parted >= 2 * 6 * (6 + 9) * 60, "{parted} lanes parted");
    }
}
