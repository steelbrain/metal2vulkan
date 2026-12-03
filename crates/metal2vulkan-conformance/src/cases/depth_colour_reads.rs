//! What a kernel reads of a `Depth32Float` texture bound to a `texture2d<float>` slot: its
//! samples, its gathers of green and alpha, and the same reads through a view swizzled
//! `(Green, Red, One, Zero)`, beside the texture's `depth2d` sample and comparison.
//!
//! The owned fixture `dvw_depth_views` holds the five kernels. Each reads slot 0 through the
//! runtime sampler at slot 0 at lane `i`'s normalized coordinate (buffer 1) and writes one
//! `float4` (buffer 0): the sample, the gather of green (`component::y`) or of alpha
//! (`component::w`), the `depth2d` sample in red, or the `depth2d` comparison against 0.5 in red.
//! The texture is 8 by 5, columns 0 to 3 holding 0.25 and columns 4 to 7 holding 0.75, and the
//! five lanes sit on row 2's centre at texel-space `x` 1.5, 3.75, 4.25, 6.5 and -3: two texel
//! centres, a quarter texel each side of the edge between the values, and one past the left edge.
//! Every coordinate is exact in `float`, and so is every weight they make. The M3 Max filters a
//! comparison at a quarter exactly; at 7/32 its sum is 0.2188725 (a recording at other lanes),
//! where a device of exact weights answers 0.21875.
//!
//! **Metal's GPU families answer the colour channels three ways.** Metal states no channels for a
//! depth texture read as a colour texture. Probed with the same kernels on a 6 by 5 texture of the
//! same halves at `x` 1.5, 2.75, 3.25, 4.5 and -3 (`d` is the texel's depth):
//!
//! | Read | Apple M3 Max | AMD Radeon Pro 5300M | Intel UHD Graphics 630 |
//! |---|---|---|---|
//! | sample | `(d, d, d, 1)` | `(d, d, d, d)` | `(d, 0, 0, 1)` |
//! | sample past the edge, opaque white border | `(1, 1, 1, 1)` | `(1, 1, 1, 1)` | `(1, 0, 0, 1)` |
//! | gather of green | `d` | `d` | `0` |
//! | gather of alpha | `1` | `d` | `1` |
//! | sample through the swizzled view | `(d, d, 1, 0)` | `(d, d, 1, 0)` | `(0, d, 1, 0)` |
//! | gather of green through the swizzled view | `d` | `d` | `d` |
//!
//! The M3 Max under macOS 27.0.1 (job m3-max-84755), the 5300M and the 630 in one MacBook Pro
//! under macOS 26.7.1 (job m3-max-84762); `Depth16Unorm` read the same way on each. The red channel
//! is the depth on every Mac, and each composes a view's swizzle over its own answer. The
//! `depth2d` sample and comparison answered alike on all three.
//!
//! **What is compared.** The recording is the M3 Max's. Every element compares exactly, except
//! where the 630's answer differs from the M3 Max's: there the element may hold the 630's value as
//! well, under docs/API.md's accepted difference `DEPTH_AS_COLOUR`. The runtime's answer is the
//! device's view of the depth aspect, Vulkan's `(D, 0, 0, 1)` (the specification's conversion to
//! RGBA and component substitution), which is the 630's. The `depth2d` reads compare exactly.
//!
//! Nothing here can fault a GPU: thirteen compute passes of five threads each, one sample a
//! thread.

use crate::allowance::{Allowance, Justification, Loosening};
use crate::case::{
    call, made, Abort, Bindings, Case, Failure, Input, MetalSource, SamplerSpec, Side,
};
use crate::degradation::Degradation;
use crate::fixture::{Fixture, METAL_TEXT, RUNTIME_TEXT};
use crate::recording::ShaderRef;
use crate::replay::notice_allowance;
use crate::texture::{TextureRequest, Upload};
use crate::transcript::{ByteLayout, Digest, Element, FloatWidth, Node, Observed, Sites, Value};
use metal2vulkan::metal::{
    CompareFunction, PixelFormat, SamplerAddressMode, SamplerBorderColor, SamplerMinMagFilter,
    TextureSwizzle, TextureSwizzleChannels, TextureUsage,
};

/// The fixture the five kernels live in.
const FIXTURE: &str = "dvw_depth_views";

/// The accepted difference the colour channels' allowances name, by its slug.
const DEPTH_AS_COLOUR: &str = "a-depth-texture-read-through-a-colour-texture-slot-reads-d-0-0-1";

/// The texture's width and height.
const SIZE: [u32; 2] = [8, 5];

/// Each lane's texel-space `x` on row 2's centre.
const LANES: [f32; 5] = [1.5, 3.75, 4.25, 6.5, -3.0];

/// The byte every output word holds before the pass.
const BLANK: u8 = 0xab;

/// The depth of column `x`.
fn depth(x: u32) -> f32 {
    if x >= 4 {
        0.75
    } else {
        0.25
    }
}

/// The texture a read takes: the parent, or the view swizzled `(Green, Red, One, Zero)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Through {
    Plain,
    Swizzled,
}

/// A sampler state the reads take.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Sampler {
    Nearest,
    Linear,
    NearestWhiteBorder,
    LinearWhiteBorder,
    NearestLess,
    LinearLess,
}

impl Sampler {
    const ALL: [Sampler; 6] = [
        Sampler::Nearest,
        Sampler::Linear,
        Sampler::NearestWhiteBorder,
        Sampler::LinearWhiteBorder,
        Sampler::NearestLess,
        Sampler::LinearLess,
    ];

    fn name(self) -> &'static str {
        match self {
            Sampler::Nearest => "nearest",
            Sampler::Linear => "linear",
            Sampler::NearestWhiteBorder => "nearest-white-border",
            Sampler::LinearWhiteBorder => "linear-white-border",
            Sampler::NearestLess => "nearest-less",
            Sampler::LinearLess => "linear-less",
        }
    }

    fn spec(self) -> SamplerSpec {
        let filter = match self {
            Sampler::Nearest | Sampler::NearestWhiteBorder | Sampler::NearestLess => {
                SamplerMinMagFilter::Nearest
            }
            Sampler::Linear | Sampler::LinearWhiteBorder | Sampler::LinearLess => {
                SamplerMinMagFilter::Linear
            }
        };
        let spec = SamplerSpec::filtered(filter);
        match self {
            Sampler::NearestWhiteBorder | Sampler::LinearWhiteBorder => spec
                .addressed(SamplerAddressMode::ClampToBorderColor)
                .bordered(SamplerBorderColor::OpaqueWhite),
            Sampler::NearestLess | Sampler::LinearLess => spec.comparing(CompareFunction::Less),
            Sampler::Nearest | Sampler::Linear => spec,
        }
    }
}

/// One read of the case: its site, its kernel, its sampler, the texture it reads, and the
/// components (0 red to 3 alpha) where the 630's answer differs from the M3 Max's, which hold
/// 0 there.
struct Read {
    site: &'static str,
    kernel: &'static str,
    sampler: Sampler,
    through: Through,
    unlike: &'static [usize],
}

/// The reads, in order.
const READS: [Read; 13] = [
    Read {
        site: "sample/nearest",
        kernel: "dvw_sample",
        sampler: Sampler::Nearest,
        through: Through::Plain,
        unlike: &[1, 2],
    },
    Read {
        site: "sample/linear",
        kernel: "dvw_sample",
        sampler: Sampler::Linear,
        through: Through::Plain,
        unlike: &[1, 2],
    },
    Read {
        site: "sample/nearest-white-border",
        kernel: "dvw_sample",
        sampler: Sampler::NearestWhiteBorder,
        through: Through::Plain,
        unlike: &[1, 2],
    },
    Read {
        site: "sample/linear-white-border",
        kernel: "dvw_sample",
        sampler: Sampler::LinearWhiteBorder,
        through: Through::Plain,
        unlike: &[1, 2],
    },
    Read {
        site: "gather-green/nearest",
        kernel: "dvw_gather_green",
        sampler: Sampler::Nearest,
        through: Through::Plain,
        unlike: &[0, 1, 2, 3],
    },
    Read {
        site: "gather-alpha/nearest",
        kernel: "dvw_gather_alpha",
        sampler: Sampler::Nearest,
        through: Through::Plain,
        unlike: &[],
    },
    Read {
        site: "swizzled-sample/nearest",
        kernel: "dvw_sample",
        sampler: Sampler::Nearest,
        through: Through::Swizzled,
        unlike: &[0],
    },
    Read {
        site: "swizzled-sample/nearest-white-border",
        kernel: "dvw_sample",
        sampler: Sampler::NearestWhiteBorder,
        through: Through::Swizzled,
        unlike: &[0],
    },
    Read {
        site: "swizzled-gather-green/nearest",
        kernel: "dvw_gather_green",
        sampler: Sampler::Nearest,
        through: Through::Swizzled,
        unlike: &[],
    },
    Read {
        site: "depth/nearest",
        kernel: "dvw_depth",
        sampler: Sampler::Nearest,
        through: Through::Plain,
        unlike: &[],
    },
    Read {
        site: "depth/linear",
        kernel: "dvw_depth",
        sampler: Sampler::Linear,
        through: Through::Plain,
        unlike: &[],
    },
    Read {
        site: "compare/nearest",
        kernel: "dvw_compare",
        sampler: Sampler::NearestLess,
        through: Through::Plain,
        unlike: &[],
    },
    Read {
        site: "compare/linear",
        kernel: "dvw_compare",
        sampler: Sampler::LinearLess,
        through: Through::Plain,
        unlike: &[],
    },
];

/// The kernels, each once.
const KERNELS: [&str; 5] = [
    "dvw_sample",
    "dvw_gather_green",
    "dvw_gather_alpha",
    "dvw_depth",
    "dvw_compare",
];

/// The view's swizzle: `(Green, Red, One, Zero)`.
fn swizzle() -> TextureSwizzleChannels {
    TextureSwizzleChannels::new(
        TextureSwizzle::Green,
        TextureSwizzle::Red,
        TextureSwizzle::One,
        TextureSwizzle::Zero,
    )
}

/// The texture's texels, row major, four bytes each.
fn texels() -> Vec<u8> {
    (0..SIZE[1])
        .flat_map(|_| (0..SIZE[0]).flat_map(|x| depth(x).to_le_bytes()))
        .collect()
}

/// The coordinates the kernels read at buffer 1: each lane's normalized `(x, y)`.
fn coords() -> Vec<u8> {
    let [w, h] = SIZE.map(|s| s as f32);
    LANES
        .iter()
        .flat_map(|x| [x / w, 2.5 / h])
        .flat_map(f32::to_le_bytes)
        .collect()
}

/// The output buffer before a pass: one `float4` a lane.
fn blank() -> Vec<u8> {
    vec![BLANK; LANES.len() * 16]
}

/// The layout a read-back is read under: one row a lane, its four `float`s.
fn layout() -> ByteLayout {
    let row = 16u32;
    ByteLayout {
        region: crate::transcript::Region::Buffer {
            offset: 0,
            length: u64::from(row) * LANES.len() as u64,
        },
        element: Element::F32,
        row_offset: 0,
        row_elements: 4,
        row_pitch: row,
        rows: LANES.len() as u32,
        image_pitch: row * LANES.len() as u32,
        images: 1,
        gaps: crate::transcript::Gaps::Ignored,
    }
}

/// The parent texture: `Depth32Float`, shader-read, and viewable as another texture, as the
/// probe made it.
fn texture() -> TextureRequest<'static> {
    let mut request = TextureRequest::read_2d(PixelFormat::Depth32Float.as_raw(), SIZE[0], SIZE[1]);
    request.usage = TextureUsage::SHADER_READ.union(TextureUsage::PIXEL_FORMAT_VIEW);
    request
}

/// The case.
pub struct DepthColourReads;

/// The one case of the family.
pub fn all() -> Vec<DepthColourReads> {
    vec![DepthColourReads]
}

impl Case for DepthColourReads {
    fn name(&self) -> &'static str {
        "depth-colour-reads"
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn allowances(&self) -> Vec<Allowance> {
        // The samples are through a runtime sampler slot, which the runtime's pipelines note as
        // scaled (`crate::replay::pixel_sampler_scaling_notice` holds why).
        let mut allowances = vec![crate::replay::pixel_sampler_scaling_notice()];
        // The comparing stage records that its texels hold no value outside [0, 1]
        // (`restricted-depth-range`), and the upload into a 32-bit float depth carries its note
        // (`restricted-depth-upload`). Every texel is 0.25 or 0.75, so neither moves a value:
        // measured through the rt side on lavapipe, the notices site was the whole of their
        // difference (job m3-max-84879).
        allowances.push(notice_allowance(Degradation::RestrictedDepthRange.code()));
        allowances.push(notice_allowance(Degradation::RestrictedDepthUpload.code()));
        let zero = Value::Float {
            bits: 0,
            width: FloatWidth::Single,
        };
        for read in &READS {
            for lane in 0..LANES.len() {
                for &component in read.unlike {
                    let at = (lane * 4 + component) * 4;
                    allowances.push(Allowance::new(
                        format!("case/{}/words/{at}", read.site),
                        Loosening::AnyOf(vec![zero.clone()]),
                        Justification::accepted(DEPTH_AS_COLOUR),
                    ));
                }
            }
        }
        allowances
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let mut shaders = Vec::new();
        for kernel in KERNELS {
            let fixture = Fixture {
                name: FIXTURE,
                entry: kernel,
            };
            for extension in [RUNTIME_TEXT, METAL_TEXT] {
                shaders.push(ShaderRef {
                    fixture: format!("{FIXTURE}{extension}"),
                    entry: kernel.to_owned(),
                    source_sha256: crate::sha256_hex(fixture.text(extension)?.as_bytes()),
                });
            }
        }
        Ok(shaders)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let fixture = Fixture::new(FIXTURE);
        let bytes = texels();
        let uploads = [Upload::level_0(SIZE, SIZE[0] * 4, SIZE[1], &bytes)];
        let parent = texture().loaded(&uploads);
        let mut view = parent;
        view.swizzle = swizzle();
        let mut inputs = vec![
            Input {
                name: "air".to_owned(),
                digest: Digest::sha256(fixture.text(RUNTIME_TEXT)?.as_bytes()),
            },
            Input {
                name: "air-typed".to_owned(),
                digest: Digest::sha256(fixture.text(METAL_TEXT)?.as_bytes()),
            },
            Input::bytes("buffer:coords", &coords()),
            Input::bytes("buffer:blank", &blank()),
            Input::bytes("texture", &parent.words()),
            Input::bytes("texture:swizzled-view", &view.words()),
        ];
        for sampler in Sampler::ALL {
            inputs.push(Input::bytes(
                format!("sampler:{}", sampler.name()),
                &sampler.spec().words(),
            ));
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let stop = |at: &str, why: String| Abort {
            at: at.to_owned(),
            failure: Failure::named("FixtureNotRead", why),
        };
        let loaded = Fixture::new(FIXTURE)
            .loaded()
            .map_err(|why| stop("library", why))?;
        let library = made(sites, "library", side.library(&loaded.source()))?;
        let mut pipelines = Vec::with_capacity(KERNELS.len());
        for kernel in KERNELS {
            let at = format!("pipeline/{kernel}");
            pipelines.push(made(sites, &at, side.compute_pipeline(library, kernel))?);
        }
        let bytes = texels();
        let uploads = [Upload::level_0(SIZE, SIZE[0] * 4, SIZE[1], &bytes)];
        let parent = made(sites, "texture", side.texture(&texture().loaded(&uploads)))?;
        let mut view = texture().viewing(parent);
        view.swizzle = swizzle();
        let swizzled = made(sites, "texture/swizzled-view", side.texture(&view))?;
        let mut samplers = Vec::with_capacity(Sampler::ALL.len());
        for sampler in Sampler::ALL {
            let at = format!("sampler/{}", sampler.name());
            samplers.push(made(sites, &at, side.sampler(&sampler.spec()))?);
        }
        let coords = made(sites, "buffer/coords", side.buffer(&coords()))?;
        for read in &READS {
            let at = |site: &str| format!("{}/{site}", read.site);
            let Some(index) = KERNELS.iter().position(|k| *k == read.kernel) else {
                return Err(stop(read.site, format!("no kernel {}", read.kernel)));
            };
            let Some(sampler) = Sampler::ALL.iter().position(|s| *s == read.sampler) else {
                return Err(stop(read.site, "no sampler".to_owned()));
            };
            let texture = match read.through {
                Through::Plain => parent,
                Through::Swizzled => swizzled,
            };
            let out = made(sites, &at("buffer/out"), side.buffer(&blank()))?;
            let command_buffer = made(
                sites,
                &at("dispatch"),
                side.dispatch_threads(
                    pipelines[index],
                    &Bindings::new(&[texture], &[out, coords]).sampled(&[samplers[sampler]]),
                    &[],
                    [LANES.len() as u32, 1, 1],
                    [LANES.len() as u32, 1, 1],
                ),
            )?;
            call(
                sites,
                &at("status"),
                side.wait(command_buffer),
                Clone::clone,
            )?;
            let words = call(
                sites,
                &at("read-back"),
                side.read_buffer(out, 0, blank().len()),
                |_| Value::Absent,
            )?;
            sites.push(
                Node::branch(read.site, Vec::new())
                    .with(Node::leaf("words", Observed::bytes(words, layout()))),
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A Mac family's answer to a read of the case: the probes' table (module docs), as rules of
    /// the texel's depth `d`.
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Mac {
        M3Max,
        Radeon5300M,
        Uhd630,
    }

    impl Mac {
        /// The texel a sample of depth `d` reads, before a view's swizzle; past the edge under
        /// an opaque white border, `d` is 1.
        fn texel(self, d: f32) -> [f32; 4] {
            match self {
                Mac::M3Max => [d, d, d, 1.0],
                Mac::Radeon5300M => [d; 4],
                Mac::Uhd630 => [d, 0.0, 0.0, 1.0],
            }
        }
    }

    /// The `(Green, Red, One, Zero)` swizzle of `t`.
    fn swizzled(t: [f32; 4]) -> [f32; 4] {
        [t[1], t[0], 1.0, 0.0]
    }

    /// The components where the 630's sample differs from the M3 Max's are the ones each read
    /// lets hold 0, and 0 is the 630's value there, at any depth and past the edge under the
    /// white border: the allowances admit the 630's answer and no other.
    #[test]
    fn the_allowed_components_are_where_the_630_differs_from_the_m3_max() {
        for read in &READS {
            let unlike: Vec<usize> = match (read.kernel, read.through) {
                ("dvw_sample", Through::Plain) => {
                    let (m3, intel) = (Mac::M3Max.texel(0.25), Mac::Uhd630.texel(0.25));
                    (0..4).filter(|&c| m3[c] != intel[c]).collect()
                }
                ("dvw_sample", Through::Swizzled) => {
                    let m3 = swizzled(Mac::M3Max.texel(0.25));
                    let intel = swizzled(Mac::Uhd630.texel(0.25));
                    (0..4).filter(|&c| m3[c] != intel[c]).collect()
                }
                // A gather of green reads each tap's green: the 630's is 0, the M3 Max's the
                // depth; through the view, green is red, the depth on both.
                ("dvw_gather_green", Through::Plain) => vec![0, 1, 2, 3],
                ("dvw_gather_green", Through::Swizzled) => vec![],
                // A gather of alpha reads 1 on both; the `depth2d` reads agree on all three.
                _ => vec![],
            };
            assert_eq!(read.unlike, unlike.as_slice(), "{}", read.site);
            for &c in &unlike {
                let intel = match read.through {
                    Through::Plain => Mac::Uhd630.texel(0.75),
                    Through::Swizzled => swizzled(Mac::Uhd630.texel(0.75)),
                };
                if read.kernel == "dvw_sample" {
                    assert_eq!(intel[c], 0.0, "{} component {c}", read.site);
                }
            }
        }
    }

    /// The 5300M answers a sample's alpha with the depth, where the M3 Max and the 630 answer 1:
    /// no one answer of the colour channels is every Mac's.
    #[test]
    fn no_one_answer_is_every_macs() {
        let answers = [Mac::M3Max, Mac::Radeon5300M, Mac::Uhd630].map(|m| m.texel(0.25));
        assert_ne!(answers[0], answers[1]);
        assert_ne!(answers[0], answers[2]);
        assert_ne!(answers[1], answers[2]);
        assert!(
            answers.iter().all(|t| t[0] == 0.25),
            "red is the depth on every Mac"
        );
    }

    /// Every coordinate is exact in `float`, so a linear weight is the same on every device.
    #[test]
    fn the_coordinates_are_exact() {
        for x in LANES {
            let u = x / SIZE[0] as f32;
            assert_eq!(u * SIZE[0] as f32, x, "lane {x}");
        }
    }
}
