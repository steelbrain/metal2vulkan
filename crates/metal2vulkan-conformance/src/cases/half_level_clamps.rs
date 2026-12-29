//! The level a nearest mip filter reads where a sampler's clamp puts the level at a half, and beside
//! it.
//!
//! **`clamps-at-a-half-level`**: a texture of five levels, every texel of level `l` holding `l + 1`,
//! so a sample names the level it read. The owned fixture `unv_runtime_levels`' `unv_rpos2d` samples
//! it at levels 0 to 7 through the sampler at `[[sampler(0)]]`, whose clamp holds one bound of
//! `bounds`: as `lodMinClamp` (`from-`), as `lodMaxClamp` (`to-`), as both (`at-`), and as both of
//! a pair the sampler is bound with (`bound-at-`).
//!
//! Metal puts a clamped level on a grid of sixty-fourths and reads the level above only past the
//! half (`tests` holds the recording to it), so 1.5 reads level 1, and so does each bound up to
//! the next sixty-fourth past it. Vulkan lets a device round a half either way.
//!
//! Nothing here can fault a GPU: a pass a row, six dispatches of eight threads each, no loop, one
//! read-only texture.

use crate::case::{Abort, Handle, SamplerSpec};
use crate::compute_pass::ComputeStep;
use crate::degradation::Degradation;
use crate::scene::{Bench, Scene};
use crate::texture::{TextureRequest, Upload};
use crate::transcript::Element;
use metal2vulkan::metal::{PixelFormat, SamplerMipFilter};

/// The case's name.
const NAME: &str = "clamps-at-a-half-level";

/// The texture's side, and its levels: 16, 8, 4, 2 and 1 texels a side.
const SIDE: u32 = 16;
const LEVELS: u32 = 5;

/// The levels the kernel's threads sample at, below, at and past every bound.
const AT: [f32; 8] = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];

/// The whole levels a bound lies half a level past: the first, one inside and the last but one.
const WHOLES: [f32; 3] = [0.0, 1.0, 3.0];

/// The bounds half a level past `whole`: the sixty-fourth below the half, 1/256 below the half, the
/// half, 1/256 above it, the last `float` below the sixty-fourth above it, and that sixty-fourth.
fn bounds(whole: f32) -> [f32; 6] {
    [
        whole + 31.0 / 64.0,
        whole + 0.5 - 1.0 / 256.0,
        whole + 0.5,
        whole + 0.5 + 1.0 / 256.0,
        (whole + 33.0 / 64.0).next_down(),
        whole + 33.0 / 64.0,
    ]
}

/// What a row clamps with its bound.
#[derive(Clone, Copy, Debug)]
enum Clamp {
    /// The sampler's `lodMinClamp`.
    From,
    /// The sampler's `lodMaxClamp`.
    To,
    /// Both of the sampler's.
    At,
    /// Both of the pair a sampler of no clamp of its own is bound with.
    BoundAt,
}

const CLAMPS: [(&str, Clamp); 4] = [
    ("from", Clamp::From),
    ("to", Clamp::To),
    ("at", Clamp::At),
    ("bound-at", Clamp::BoundAt),
];

impl Clamp {
    /// The levels a sample is clamped into at `bound`.
    fn range(self, bound: f32) -> (f32, f32) {
        match self {
            Self::From => (bound, f32::MAX),
            Self::To => (0.0, bound),
            Self::At | Self::BoundAt => (bound, bound),
        }
    }

    /// The step that binds a sampler of this clamp at `bound`.
    fn step(self, b: &mut Bench<'_>, bound: f32) -> Result<ComputeStep, Abort> {
        let (lod_min, lod_max) = self.range(bound);
        let spec = SamplerSpec::new().mipped(SamplerMipFilter::Nearest);
        Ok(match self {
            Self::BoundAt => ComputeStep::ClampedSampler {
                sampler: b.sampler(&spec)?,
                lod_min,
                lod_max,
                index: 0,
            },
            Self::From | Self::To | Self::At => {
                let mut spec = spec.clamped_from(lod_min);
                spec.lod_max_clamp = lod_max;
                ComputeStep::Sampler {
                    sampler: b.sampler(&spec)?,
                    index: 0,
                }
            }
        })
    }
}

/// The row of `clamp` past `whole`.
fn row(clamp: &str, whole: f32) -> String {
    format!("{clamp}-{whole}-and-a-half")
}

/// The mipmapped texture.
fn texture(b: &mut Bench<'_>) -> Result<Handle, Abort> {
    let chain: Vec<Vec<u8>> = (0..LEVELS)
        .map(|level| {
            let texels = (SIDE >> level) * (SIDE >> level);
            ((level + 1) as f32).to_le_bytes().repeat(texels as usize)
        })
        .collect();
    let uploads: Vec<Upload<'_>> = (0..LEVELS)
        .zip(&chain)
        .map(|(level, bytes)| {
            let side = SIDE >> level;
            Upload {
                level,
                ..Upload::level_0([side, side], side * 4, side, bytes)
            }
        })
        .collect();
    let request = TextureRequest::read_2d(PixelFormat::R32Float.as_raw(), SIDE, SIDE)
        .levels(LEVELS)
        .loaded(&uploads);
    b.texture(&request)
}

fn clamped(b: &mut Bench<'_>) {
    for (name, clamp) in CLAMPS {
        for whole in WHOLES {
            b.row(&row(name, whole), |b| {
                let bounds = bounds(whole);
                let params: Vec<f32> = (AT.iter()).flat_map(|&at| [0.3, 0.6, at, 0.0]).collect();
                let bytes = 4 * AT.len();
                let out = b.zeroed(bytes * bounds.len())?;
                let mut steps = vec![
                    ComputeStep::Pipeline(b.kernel("unv_runtime_levels", "unv_rpos2d")?),
                    ComputeStep::Texture {
                        texture: texture(b)?,
                        index: 0,
                    },
                    ComputeStep::Buffer {
                        buffer: b.floats(&params)?,
                        offset: 0,
                        index: 0,
                    },
                ];
                for (i, bound) in bounds.into_iter().enumerate() {
                    steps.extend([
                        clamp.step(b, bound)?,
                        ComputeStep::Buffer {
                            buffer: out,
                            offset: (i * bytes) as u64,
                            index: 1,
                        },
                        ComputeStep::DispatchThreadgroups {
                            groups: [1, 1, 1],
                            threads: [AT.len() as u32, 1, 1],
                        },
                    ]);
                }
                b.compute(&steps)?;
                let read = b.read(out, bytes * bounds.len())?;
                b.shows("levels", read, Element::F32, AT.len() as u32);
                Ok(())
            });
        }
    }
}

/// Every case of this module.
pub fn all() -> Vec<Scene> {
    vec![Scene::new(NAME, clamped).announcing(&[Degradation::PixelSamplerScaling])]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transcript::Value;

    /// The level a sample at `level` reads: clamped, onto sixty-fourths, and the level above only
    /// past the half.
    fn metals(level: f32, (from, to): (f32, f32)) -> f32 {
        let clamped = level.max(from).min(to).min((LEVELS - 1) as f32);
        let part = (clamped.fract() * 64.0).floor() / 64.0;
        clamped.floor() + f32::from(u8::from(part > 0.5))
    }

    /// Metal's recording is that rule's at every bound, and a device that rounds every half up
    /// differs from it in each row.
    #[test]
    fn metal_reads_the_level_above_only_past_the_half() {
        let recording = crate::recording::read(NAME).expect("Metal's recording");
        let mut read = 0;
        for outcome in recording.answers.iter().flat_map(|a| &a.outcomes) {
            for (name, clamp) in CLAMPS {
                for whole in WHOLES {
                    let row = row(name, whole);
                    let held = (outcome.transcript.root.child(&row))
                        .and_then(|node| node.child("levels"))
                        .map(|node| &node.observed.value);
                    let Some(Value::Bytes(bytes)) = held else {
                        panic!("{row} holds {held:?}");
                    };
                    let (words, _) = bytes.as_chunks::<4>();
                    let got: Vec<f32> = words.iter().map(|w| f32::from_le_bytes(*w)).collect();
                    let by = |level: fn(f32, (f32, f32)) -> f32| -> Vec<f32> {
                        (bounds(whole).iter())
                            .flat_map(|&bound| AT.map(|at| level(at, clamp.range(bound)) + 1.0))
                            .collect()
                    };
                    assert_eq!(got, by(metals), "{row}");
                    let up = by(|at, (from, to)| {
                        let clamped = at.max(from).min(to).min((LEVELS - 1) as f32);
                        (clamped + 0.5).floor()
                    });
                    assert_ne!(got, up, "{row} holds nothing");
                    read += 1;
                }
            }
        }
        assert!(read >= CLAMPS.len() * WHOLES.len(), "{read} rows");
    }
}
