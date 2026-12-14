//! Render passes into a texture of `RGB8_420_2P` or `RGB8_444_2P` over a full-range surface's two
//! planes (`420f`, `444f`), made with render-target usage, and every byte of the surface after the
//! pass: what a `Clear` and a `Load` leave in the planes, with and without a draw, beside a
//! smaller attachment and beside none.
//!
//! | case | what it asks |
//! |---|---|
//! | `ycbcr-plane-targets-420-clear` | an 8 x 4 `420f` texture cleared and stored |
//! | `ycbcr-plane-targets-420-load` | the same loaded and stored, with no draw |
//! | `ycbcr-plane-targets-420-draw` | the same loaded, then a solid draw through a 3 x 2 scissor at (1, 1), so some 2 x 2 groups mix the draw's colour and the codes loaded |
//! | `ycbcr-plane-targets-420-clamp` | the same cleared, then draws of a colour past `[0, 1]` (red 4, green -1, blue -4) over one, two, three and four texels of the first row's 2 x 2 groups |
//! | `ycbcr-plane-targets-420-load-beside-444` | the 8 x 4 texture loaded beside a 64 x 64 `444f` texture cleared, with no draw |
//! | `ycbcr-plane-targets-420-clear-beside-small` | the 8 x 4 texture cleared beside a 3 x 3 `RGBA8Unorm` target cleared |
//! | `ycbcr-plane-targets-420-load-beside-small` | the 8 x 4 texture loaded beside the 3 x 3 target cleared, with no draw |
//! | `ycbcr-plane-targets-420-wide-clear-beside-small` | a 40 x 36 `420f` texture cleared beside the 3 x 3 target cleared |
//! | `ycbcr-plane-targets-420-wide-load-beside-small` | the 40 x 36 texture loaded beside the 3 x 3 target cleared, with no draw |
//! | `ycbcr-plane-targets-444-wide-clear-beside-small` | a 40 x 36 `444f` texture cleared beside the 3 x 3 target cleared |
//! | `ycbcr-plane-targets-odd-makes` | whether Metal makes a texture over a `420f` surface of an odd width, an odd height or both, of shader-read usage, of render-target usage too and of Metal's unknown usage, and one over a `444f` surface of an odd size of render-target usage: each answer, no pass |
//!
//! Each surface's codes are stated in its buffer, which the Metal side lays out as an IOSurface of
//! the same plane offsets and pitches (`Side::plane_target`), the bytes between the rows `0xee`.
//! The case reads every byte of the surface after the pass (`Side::read_plane`), the luma plane and
//! the chroma plane each a site of its own (`target-planes/luma`, `target-planes/chroma`), the
//! bytes between the rows compared too. The draws are
//! the owned fixture `psb_reads`' rectangle over the whole target and its solid colour, cut by a
//! scissor; every colour a draw or a clear writes but the clamp case's is on a code's grid. The
//! chroma codes the loads and draws give were chosen so that, read as the runtime's load and store
//! compute them (the texel read's 9, 3, 3 and 1 filter of the four nearest chroma pairs, then the
//! mean of each 2 x 2 group), no mean but the draw case's two falls halfway between two codes.
//! Those two, 151.5 and 183.5, are read at sites of their own (`target-planes/ties/151.5` and
//! `/183.5`), `0xee` in their places in `target-planes/chroma`: a device's conversion of a mean
//! to its code may store either code at a tie (`device-color-conversion`, which the case asserts
//! its pass announces), and a known-gaps row of such a site covers that code alone.
//!
//! One pass a case, no loop: nothing here can fault a GPU.

use crate::allowance::Allowance;
use crate::case::{
    call, made, Abort, Case, Failure, Input, MetalSource, PlaneTexture, Side, TargetUsage,
};
use crate::degradation::Degradation;
use crate::fixture::{Fixture, METAL_TEXT, RUNTIME_TEXT};
use crate::recording::ShaderRef;
use crate::render::{
    ColorState, PassColor, RenderPass, RenderPipelineSpec, RenderStep, RenderWork, ScissorBox,
    TargetSpec,
};
use crate::transcript::{ByteLayout, Digest, Element, Gaps, Node, Observed, Region, Sites, Value};
use crate::values::LoadAction;
use metal2vulkan::metal::format::{YCbCrMatrix, YCbCrRange};
use metal2vulkan::metal::{PixelFormat, PrimitiveType};

use super::extended_range_targets::program;

/// The owned fixture of the rectangle and the solid colour.
const FIXTURE: &str = "psb_reads";

/// `psb_rect`: a rectangle from a buffer's two clip-space corners.
const RECT: &str = "psb_rect";

/// `psb_solid`: the colour at fragment buffer 0.
const SOLID: &str = "psb_solid";

/// The rectangle's corners: the whole target, which a draw's scissor cuts.
const CORNERS: [f32; 4] = [-1.0, -1.0, 1.0, 1.0];

/// The byte between the rows of either plane, and past the last.
const PAD: u8 = 0xee;

/// A full-range OSType's conversion with no matrix attachment, which Metal reads as BT.601.
const CONVERSION: (YCbCrRange, YCbCrMatrix) = (YCbCrRange::Full, YCbCrMatrix::Bt601);

/// The small sibling's format and side, and its clear.
const SMALL_FORMAT: PixelFormat = PixelFormat::RGBA8Unorm;
const SMALL: [u32; 2] = [3, 3];
const SMALL_CLEAR: [f64; 4] = [0.25, 0.5, 0.75, 1.0];

/// What fills a surface's planes.
#[derive(Clone, Copy, Debug)]
enum Codes {
    /// Luma `20 + 8x + 3y` at texel `(x, y)`; Cb `16 + 32x + 64y` and Cr `224 - 48x - 32y` at
    /// chroma pair `(x, y)`.
    Ramp,
    /// Luma `30 + (7x + 13y) mod 200`; Cb `16 + 4 ((x + y) mod 3)` and Cr `48 + 4 ((x + 2y) mod
    /// 3)` at pair `(x, y)`.
    Wide,
    /// Every texel the codes red, green and blue: luma green, Cb blue, Cr red.
    Solid([u8; 3]),
}

/// A surface a case renders: its OSType, the format of the texture over it, its extent, the bytes
/// between the rows of either plane, and its codes. The luma plane lies at byte 0 and the chroma
/// plane right after the luma plane's last row.
#[derive(Clone, Copy, Debug)]
struct Surface {
    ostype: [u8; 4],
    format: PixelFormat,
    size: [u32; 2],
    row: u64,
    codes: Codes,
}

impl Surface {
    /// Whether the chroma plane holds a pair for each 2 x 2 group of texels.
    fn halved(&self) -> bool {
        self.format == PixelFormat::RGB84202P
    }

    /// The chroma plane's extent in pairs.
    fn pairs(&self) -> [u32; 2] {
        match self.halved() {
            true => self.size.map(|n| n.div_ceil(2)),
            false => self.size,
        }
    }

    /// The chroma plane's first byte.
    fn chroma_at(&self) -> u64 {
        self.row * u64::from(self.size[1])
    }

    /// The surface's bytes: both planes, every row whole.
    fn len(&self) -> u64 {
        self.chroma_at() + self.row * u64::from(self.pairs()[1])
    }

    /// Luma code `(x, y)`.
    fn luma(&self, x: u32, y: u32) -> u8 {
        match self.codes {
            Codes::Ramp => (20 + 8 * x + 3 * y) as u8,
            Codes::Wide => (30 + (7 * x + 13 * y) % 200) as u8,
            Codes::Solid([_, g, _]) => g,
        }
    }

    /// Chroma pair `(x, y)`: Cb, then Cr.
    fn pair(&self, x: u32, y: u32) -> [u8; 2] {
        match self.codes {
            Codes::Ramp => [(16 + 32 * x + 64 * y) as u8, (224 - 48 * x - 32 * y) as u8],
            Codes::Wide => [
                (16 + 4 * ((x + y) % 3)) as u8,
                (48 + 4 * ((x + 2 * y) % 3)) as u8,
            ],
            Codes::Solid([r, _, b]) => [b, r],
        }
    }

    /// The buffer the case states for the surface.
    fn bytes(&self) -> Vec<u8> {
        let mut bytes = vec![PAD; self.len() as usize];
        let [width, height] = self.size;
        for y in 0..height {
            for x in 0..width {
                bytes[(u64::from(y) * self.row + u64::from(x)) as usize] = self.luma(x, y);
            }
        }
        let [columns, rows] = self.pairs();
        for y in 0..rows {
            for x in 0..columns {
                let at = (self.chroma_at() + u64::from(y) * self.row + 2 * u64::from(x)) as usize;
                bytes[at..at + 2].copy_from_slice(&self.pair(x, y));
            }
        }
        bytes
    }

    /// The texture the case makes over the surface's buffer.
    fn texture(&self) -> PlaneTexture {
        PlaneTexture {
            ostype: Some(self.ostype),
            format: self.format.as_raw(),
            size: self.size,
            plane: 0,
            planes: [(0, self.row), (self.chroma_at(), self.row)],
            conversion: Some(CONVERSION),
        }
    }

    /// The words the input fingerprint covers beside the bytes: the OSType, format, extent and
    /// row.
    fn words(&self) -> Vec<u8> {
        let mut words = self.ostype.to_vec();
        words.extend(self.format.as_raw().to_le_bytes());
        words.extend(self.size.iter().flat_map(|n| n.to_le_bytes()));
        words.extend(self.row.to_le_bytes());
        words
    }

    /// Each plane's bytes of `surface`, as a site `at` of two: `luma` and `chroma`, every row
    /// whole, the bytes between the rows compared too. Each of `ties` is read at a site of its
    /// own, `ties/<mean>`, its code's place in `chroma` holding [`PAD`].
    fn planes(&self, at: &str, surface: &[u8], ties: &[Tie]) -> Result<Node, Abort> {
        let row = self.row as u32;
        let [width, height] = self.size;
        let [columns, rows] = self.pairs();
        let mut node = Node::branch(at, Vec::new());
        for (name, offset, elements, rows) in [
            ("luma", 0, width, height),
            ("chroma", self.chroma_at(), 2 * columns, rows),
        ] {
            let length = u64::from(rows) * self.row;
            let held = surface
                .get(offset as usize..(offset + length) as usize)
                .ok_or_else(|| Abort {
                    at: format!("{at}/{name}"),
                    failure: Failure::named(
                        "SurfaceTooShort",
                        format!(
                            "{} bytes for a plane of {length} at {offset}",
                            surface.len()
                        ),
                    ),
                })?;
            let layout = ByteLayout {
                region: Region::Buffer { offset, length },
                element: Element::U8,
                row_offset: 0,
                row_elements: elements,
                row_pitch: row,
                rows,
                image_pitch: row * rows,
                images: 1,
                gaps: Gaps::Compared,
            };
            let mut held = held.to_vec();
            if name == "chroma" {
                for tie in ties {
                    let byte = tie.row as usize * self.row as usize + tie.byte as usize;
                    held[byte] = PAD;
                }
            }
            node = node.with(Node::leaf(name, Observed::bytes(held, layout)));
        }
        if !ties.is_empty() {
            let mut held = Node::branch("ties", Vec::new());
            for tie in ties {
                let byte = self.chroma_at() + u64::from(tie.row) * self.row + u64::from(tie.byte);
                let code = surface.get(byte as usize).copied().ok_or_else(|| Abort {
                    at: format!("{at}/ties/{}", tie.mean),
                    failure: Failure::named(
                        "SurfaceTooShort",
                        format!("{} bytes for a code at {byte}", surface.len()),
                    ),
                })?;
                let value = Observed::value(Value::Uint(u64::from(code)));
                held = held.with(Node::leaf(tie.mean, value));
            }
            node = node.with(held);
        }
        Ok(node)
    }
}

/// The 8 x 4 `420f` surface of the ramp.
const NARROW: Surface = Surface {
    ostype: *b"420f",
    format: PixelFormat::RGB84202P,
    size: [8, 4],
    row: 64,
    codes: Codes::Ramp,
};

/// The 40 x 36 `420f` surface, past one 32-pixel step each way.
const WIDE_420: Surface = Surface {
    ostype: *b"420f",
    format: PixelFormat::RGB84202P,
    size: [40, 36],
    row: 128,
    codes: Codes::Wide,
};

/// The 40 x 36 `444f` surface.
const WIDE_444: Surface = Surface {
    ostype: *b"444f",
    format: PixelFormat::RGB84442P,
    size: [40, 36],
    row: 128,
    codes: Codes::Wide,
};

/// The 64 x 64 `444f` surface, every texel red 7, green 8 and blue 9.
const LARGE_444: Surface = Surface {
    ostype: *b"444f",
    format: PixelFormat::RGB84442P,
    size: [64, 64],
    row: 256,
    codes: Codes::Solid([7, 8, 9]),
};

/// The second attachment of a case's pass.
#[derive(Clone, Copy, Debug)]
enum Sibling {
    /// None.
    Alone,
    /// A [`SMALL`] target of [`SMALL_FORMAT`], render-target usage alone, cleared to
    /// [`SMALL_CLEAR`].
    Small,
    /// A texture over a second surface, cleared to the codes red, green and blue, whose planes the
    /// case reads too.
    Planes(Surface, [u8; 3]),
}

/// One draw of the solid colour: its scissor and its colour.
#[derive(Clone, Copy, Debug)]
struct Draw {
    scissor: ScissorBox,
    color: [f32; 4],
}

impl Draw {
    /// The draw through `scissor` of the colour of codes red, green and blue, opaque.
    const fn coded(scissor: ScissorBox, [r, g, b]: [u8; 3]) -> Self {
        Self {
            scissor,
            color: [r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0, 1.0],
        }
    }

    /// The colour's bytes, as `psb_solid` reads them.
    fn color_bytes(&self) -> Vec<u8> {
        self.color.iter().flat_map(|c| c.to_le_bytes()).collect()
    }
}

/// The draw case's: blue through a 3 x 2 scissor at (1, 1).
const BLUE: [Draw; 1] = [Draw::coded(ScissorBox::new(1, 1, 3, 2), [0, 0, 255])];

/// A chroma code whose 2 x 2 group's mean, in exact codes, is a half code, which a device's
/// conversion to the code (`device-color-conversion`) may store either way: its row and byte in
/// the chroma plane, and that mean.
#[derive(Clone, Copy, Debug)]
struct Tie {
    row: u32,
    byte: u32,
    mean: &'static str,
}

/// The draw case's ties: in each row, the blue of the second pair, whose group holds two texels
/// of the draw's blue (code 255) and two loaded ones whose blues sum to 96 in the first row and
/// to 224 in the second, means of 151.5 and 183.5.
const BLUE_TIES: [Tie; 2] = [
    Tie {
        row: 0,
        byte: 2,
        mean: "151.5",
    },
    Tie {
        row: 1,
        byte: 2,
        mean: "183.5",
    },
];

/// The clamp case's colour: red 4, green -1 and blue -4, opaque.
const PAST: [f32; 4] = [4.0, -1.0, -4.0, 1.0];

/// The clamp case's draws: one texel of the first 2 x 2 group, two of the second, three of the
/// third and the whole fourth.
const CLAMPED: [Draw; 5] = [
    Draw {
        scissor: ScissorBox::new(0, 0, 1, 1),
        color: PAST,
    },
    Draw {
        scissor: ScissorBox::new(2, 0, 2, 1),
        color: PAST,
    },
    Draw {
        scissor: ScissorBox::new(4, 0, 2, 1),
        color: PAST,
    },
    Draw {
        scissor: ScissorBox::new(4, 1, 1, 1),
        color: PAST,
    },
    Draw {
        scissor: ScissorBox::new(6, 0, 2, 2),
        color: PAST,
    },
];

/// The clear of every case that clears its texture, but the clamp case's.
const CLEAR: [u8; 3] = [204, 102, 51];

/// The clamp case's clear: no 2 x 2 group of its draws is a tie, clamped or not.
const CLAMP_CLEAR: [u8; 3] = [151, 102, 48];

/// One case: a pass into `target`, loaded or cleared, beside `sibling`, drawing `draws`, the
/// target's chroma codes of `ties` read at sites of their own.
pub struct YCbCrPlaneTarget {
    name: &'static str,
    target: Surface,
    load: LoadAction,
    clear: [u8; 3],
    sibling: Sibling,
    draws: &'static [Draw],
    ties: &'static [Tie],
}

/// A case's draws, and the chroma codes of theirs that meet a tie.
type Drawn = (&'static [Draw], &'static [Tie]);

/// No draw, and so no tie.
const NO_DRAWS: Drawn = (&[], &[]);

/// Every case of the family.
pub fn all() -> Vec<Box<dyn Case>> {
    let case = |name, target, load, clear, sibling, (draws, ties): Drawn| {
        Box::new(YCbCrPlaneTarget {
            name,
            target,
            load,
            clear,
            sibling,
            draws,
            ties,
        }) as Box<dyn Case>
    };
    use LoadAction::{Clear, Load};
    use Sibling::{Alone, Planes, Small};
    vec![
        case(
            "ycbcr-plane-targets-420-clear",
            NARROW,
            Clear,
            CLEAR,
            Alone,
            NO_DRAWS,
        ),
        case(
            "ycbcr-plane-targets-420-load",
            NARROW,
            Load,
            CLEAR,
            Alone,
            NO_DRAWS,
        ),
        case(
            "ycbcr-plane-targets-420-draw",
            NARROW,
            Load,
            CLEAR,
            Alone,
            (&BLUE[..], &BLUE_TIES[..]),
        ),
        case(
            "ycbcr-plane-targets-420-clamp",
            NARROW,
            Clear,
            CLAMP_CLEAR,
            Alone,
            (&CLAMPED[..], &[]),
        ),
        case(
            "ycbcr-plane-targets-420-load-beside-444",
            NARROW,
            Load,
            CLEAR,
            Planes(LARGE_444, [90, 100, 110]),
            NO_DRAWS,
        ),
        case(
            "ycbcr-plane-targets-420-clear-beside-small",
            NARROW,
            Clear,
            CLEAR,
            Small,
            NO_DRAWS,
        ),
        case(
            "ycbcr-plane-targets-420-load-beside-small",
            NARROW,
            Load,
            CLEAR,
            Small,
            NO_DRAWS,
        ),
        case(
            "ycbcr-plane-targets-420-wide-clear-beside-small",
            WIDE_420,
            Clear,
            CLEAR,
            Small,
            NO_DRAWS,
        ),
        case(
            "ycbcr-plane-targets-420-wide-load-beside-small",
            WIDE_420,
            Load,
            CLEAR,
            Small,
            NO_DRAWS,
        ),
        case(
            "ycbcr-plane-targets-444-wide-clear-beside-small",
            WIDE_444,
            Clear,
            CLEAR,
            Small,
            NO_DRAWS,
        ),
        Box::new(OddMakes),
    ]
}

/// The clear colour of codes red, green and blue, opaque.
fn coded([r, g, b]: [u8; 3]) -> [f64; 4] {
    let value = |code: u8| f64::from(code) / 255.0;
    [value(r), value(g), value(b), 1.0]
}

impl YCbCrPlaneTarget {
    /// The pipeline's colour attachments: the target's format, and the sibling's.
    fn colors(&self) -> Vec<Option<ColorState>> {
        let mut colors = vec![Some(ColorState::new(self.target.format))];
        match self.sibling {
            Sibling::Alone => {}
            Sibling::Small => colors.push(Some(ColorState::new(SMALL_FORMAT))),
            Sibling::Planes(surface, _) => colors.push(Some(ColorState::new(surface.format))),
        }
        colors
    }

    /// The target's attachment, the texture `texture`.
    fn attachment(&self, texture: crate::case::Handle) -> PassColor {
        let mut color = PassColor::loaded(texture);
        color.load = self.load;
        color.clear = coded(self.clear);
        color
    }

    /// The sibling's attachment, the texture `texture`, cleared and stored.
    fn sibling_attachment(&self, texture: crate::case::Handle) -> Option<PassColor> {
        match self.sibling {
            Sibling::Alone => None,
            Sibling::Small => Some(PassColor::cleared(texture, SMALL_CLEAR)),
            Sibling::Planes(_, clear) => Some(PassColor::cleared(texture, coded(clear))),
        }
    }

    /// The corners' bytes, as `psb_rect` reads them.
    fn corners() -> Vec<u8> {
        CORNERS.iter().flat_map(|c| c.to_le_bytes()).collect()
    }
}

impl Case for YCbCrPlaneTarget {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn allowances(&self) -> Vec<Allowance> {
        // Metal announces nothing. A texture held as its planes states `plane-sample-conversion`
        // (`Texture::precision_note`), which the rt side announces for every such texture it
        // makes, a declaration at the notices site alone: every byte still compares exactly.
        vec![crate::replay::notice_allowance(
            Degradation::PlaneSampleConversion.code(),
        )]
    }

    fn asserted_notices(&self) -> Vec<Degradation> {
        // The ledger's rows of the ties rest on the device's conversion of the group's mean to
        // its code, which every pass that stores the target announces
        // (`RenderPassDescriptor::precision_notes`).
        match self.ties.is_empty() {
            true => Vec::new(),
            false => vec![Degradation::DeviceColorConversion],
        }
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        if self.draws.is_empty() {
            return Ok(Vec::new());
        }
        let fixture = Fixture::new(FIXTURE);
        let mut shaders = Vec::new();
        for extension in [RUNTIME_TEXT, METAL_TEXT] {
            shaders.push(ShaderRef {
                fixture: format!("{FIXTURE}{extension}"),
                entry: format!("{RECT}+{SOLID}"),
                source_sha256: crate::sha256_hex(fixture.text(extension)?.as_bytes()),
            });
        }
        Ok(shaders)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = Vec::new();
        if !self.draws.is_empty() {
            let fixture = Fixture::new(FIXTURE);
            inputs.push(Input {
                name: "air".to_owned(),
                digest: Digest::sha256(fixture.text(RUNTIME_TEXT)?.as_bytes()),
            });
            inputs.push(Input {
                name: "air-typed".to_owned(),
                digest: Digest::sha256(fixture.text(METAL_TEXT)?.as_bytes()),
            });
            let colors = self.colors();
            let pipeline = RenderPipelineSpec::new(RECT, SOLID, &colors);
            inputs.push(Input::bytes("pipeline", &pipeline.words()));
            inputs.push(Input::bytes("corners", &Self::corners()));
            for (at, draw) in self.draws.iter().enumerate() {
                let mut words = draw.scissor.words();
                words.extend(draw.color_bytes());
                inputs.push(Input::bytes(format!("draw:{at}"), &words));
            }
        }
        inputs.push(Input::bytes("target", &self.target.words()));
        inputs.push(Input::bytes("target:surface", &self.target.bytes()));
        let handle = crate::case::Handle(0);
        inputs.push(Input::bytes(
            "target:attachment",
            &self.attachment(handle).words(),
        ));
        match self.sibling {
            Sibling::Alone => {}
            Sibling::Small => {
                let spec = TargetSpec::plain(SMALL_FORMAT, SMALL);
                inputs.push(Input::bytes("sibling", &spec.words()));
            }
            Sibling::Planes(surface, _) => {
                inputs.push(Input::bytes("sibling", &surface.words()));
                inputs.push(Input::bytes("sibling:surface", &surface.bytes()));
            }
        }
        if let Some(sibling) = self.sibling_attachment(handle) {
            inputs.push(Input::bytes("sibling:attachment", &sibling.words()));
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let mut steps = Vec::new();
        if !self.draws.is_empty() {
            let loaded = Fixture::new(FIXTURE).loaded().map_err(|why| Abort {
                at: "library".to_owned(),
                failure: Failure::named("FixtureNotRead", why),
            })?;
            let library = made(sites, "library", side.library(&loaded.source()))?;
            let colors = self.colors();
            let pipeline = made(
                sites,
                "pipeline",
                side.render_pipeline(library, &RenderPipelineSpec::new(RECT, SOLID, &colors)),
            )?;
            steps.push(RenderStep::Pipeline(pipeline));
            steps.push(RenderStep::VertexBytes {
                bytes: Self::corners(),
                index: 0,
            });
            for draw in self.draws {
                steps.push(RenderStep::Scissor(draw.scissor));
                steps.push(RenderStep::FragmentBytes {
                    bytes: draw.color_bytes(),
                    index: 0,
                });
                // The fixture's rectangle is two triangles, six vertices of one instance.
                steps.push(RenderStep::Draw {
                    primitive: PrimitiveType::Triangle,
                    first: 0,
                    count: 6,
                    instances: 1,
                });
            }
        }
        let buffer = made(sites, "buffer/target", side.buffer(&self.target.bytes()))?;
        let target = made(
            sites,
            "target",
            side.plane_target(buffer, &self.target.texture(), TargetUsage::RenderTarget),
        )?;
        let sibling = match self.sibling {
            Sibling::Alone => None,
            Sibling::Small => Some(made(
                sites,
                "sibling",
                side.target(&TargetSpec::plain(SMALL_FORMAT, SMALL)),
            )?),
            Sibling::Planes(surface, _) => {
                let buffer = made(sites, "buffer/sibling", side.buffer(&surface.bytes()))?;
                Some(made(
                    sites,
                    "sibling",
                    side.plane_target(buffer, &surface.texture(), TargetUsage::RenderTarget),
                )?)
            }
        };
        let mut colors = vec![self.attachment(target)];
        colors.extend(sibling.and_then(|texture| self.sibling_attachment(texture)));
        let work = vec![RenderWork::Pass(
            RenderPass::clearing(colors).drawing(steps),
        )];
        let outcome = call(sites, "render", side.render(&work), |outcome| {
            outcome.status.clone()
        })?;
        program(sites, "program", &outcome, &work);
        // A refused pass stops the case at the site `program` recorded its refusal at.
        let refused = (work.iter().zip(&outcome.refused))
            .find_map(|(piece, refused)| Some((piece, refused.as_ref()?)));
        if let Some((piece, failure)) = refused {
            return Err(Abort {
                at: format!("program/{}", piece.call()),
                failure: failure.clone(),
            });
        }
        let bytes = call(sites, "read/target", side.read_plane(target), |_| {
            crate::transcript::Value::Absent
        })?;
        sites.push(self.target.planes("target-planes", &bytes, self.ties)?);
        if let (Sibling::Planes(surface, _), Some(sibling)) = (self.sibling, sibling) {
            let bytes = call(sites, "read/sibling", side.read_plane(sibling), |_| {
                crate::transcript::Value::Absent
            })?;
            sites.push(surface.planes("sibling-planes", &bytes, &[])?);
        }
        Ok(())
    }
}

/// The usage of one make of [`OddMakes`].
#[derive(Clone, Copy, Debug)]
enum Usage {
    /// Shader read alone ([`Side::plane_texture`]).
    Read,
    /// Render target beside shader read ([`TargetUsage::RenderTarget`]).
    Render,
    /// Metal's unknown usage ([`TargetUsage::Unknown`]).
    Unknown,
}

impl Usage {
    /// The site's word for it.
    const fn word(self) -> &'static str {
        match self {
            Self::Read => "read",
            Self::Render => "render",
            Self::Unknown => "unknown",
        }
    }

    /// Its byte among the make's inputs: 0 and 1 the bytes the read and render makes were first
    /// recorded with.
    const fn byte(self) -> u8 {
        match self {
            Self::Read => 0,
            Self::Render => 1,
            Self::Unknown => 2,
        }
    }
}

/// The surfaces of odd sizes [`OddMakes`] asks for, each with its usage: a `420f` surface 7 x 5,
/// 7 x 4 and 8 x 5, of each usage, and a `444f` one 7 x 5 of render-target usage.
const ODD_MAKES: [(Surface, Usage); 10] = {
    const fn odd(ostype: [u8; 4], format: PixelFormat, size: [u32; 2]) -> Surface {
        Surface {
            ostype,
            format,
            size,
            row: 64,
            codes: Codes::Wide,
        }
    }
    const F420: [u8; 4] = *b"420f";
    const F444: [u8; 4] = *b"444f";
    let rgb420 = PixelFormat::RGB84202P;
    [
        (odd(F420, rgb420, [7, 5]), Usage::Read),
        (odd(F420, rgb420, [7, 5]), Usage::Render),
        (odd(F420, rgb420, [7, 4]), Usage::Read),
        (odd(F420, rgb420, [7, 4]), Usage::Render),
        (odd(F420, rgb420, [8, 5]), Usage::Read),
        (odd(F420, rgb420, [8, 5]), Usage::Render),
        (odd(F444, PixelFormat::RGB84442P, [7, 5]), Usage::Render),
        (odd(F420, rgb420, [7, 5]), Usage::Unknown),
        (odd(F420, rgb420, [7, 4]), Usage::Unknown),
        (odd(F420, rgb420, [8, 5]), Usage::Unknown),
    ]
};

/// `ycbcr-plane-targets-odd-makes`: whether a texture over each surface of [`ODD_MAKES`] is made,
/// each answer at a site of its own, `make/<format>-<width>x<height>-<usage>`, and nothing past it:
/// true where the side made it, false where it answered as Metal does a make it does not take
/// ([`OddMakes::not_made`]), and any other failure as itself. Each surface holds [`Codes::Wide`]'
/// codes.
pub struct OddMakes;

/// The variant the Metal side records `newTextureWithDescriptor:iosurface:plane:`'s nil under.
const METAL_NIL: &str = "NewTextureWithIOSurfacePlane";

impl OddMakes {
    /// Whether `failure` is a side's answer of a make Metal does not take: the Metal side's nil,
    /// or the runtime's refusal of this make for Metal's reason (`Refusal::YCbCrTargetExtent` of
    /// its format and size, as [`Failure::of_rt`] records it), the one fact each side words its
    /// own way. Any other failure is a refusal of ours, and stays one; so does a venue's gap.
    fn not_made((surface, _): &(Surface, Usage), failure: &Failure) -> bool {
        if failure.lacks.is_some() {
            return false;
        }
        let [width, height] = surface.size;
        let ours = Failure::of_rt(&metal2vulkan_runtime::Error::Refused(
            metal2vulkan_runtime::Refusal::YCbCrTargetExtent {
                pixel_format: surface.format,
                width,
                height,
            },
        ));
        let recorded = failure.recorded();
        let metal = match &recorded {
            Value::Variant { payload, .. } => {
                matches!(&**payload, Value::Variant { name, .. } if name == METAL_NIL)
            }
            _ => false,
        };
        metal || recorded == ours.recorded()
    }

    /// The site of one make.
    fn site((surface, usage): &(Surface, Usage)) -> String {
        let [width, height] = surface.size;
        let format = match surface.format {
            PixelFormat::RGB84202P => "420",
            _ => "444",
        };
        format!("make/{format}-{width}x{height}-{}", usage.word())
    }
}

impl Case for OddMakes {
    fn name(&self) -> &'static str {
        "ycbcr-plane-targets-odd-makes"
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn allowances(&self) -> Vec<Allowance> {
        // As the family's other cases: the rt side announces `plane-sample-conversion` for every
        // texture held as its planes it makes, a declaration at the notices site alone.
        vec![crate::replay::notice_allowance(
            Degradation::PlaneSampleConversion.code(),
        )]
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = Vec::new();
        for make in &ODD_MAKES {
            let (surface, usage) = make;
            let mut words = surface.words();
            words.push(usage.byte());
            inputs.push(Input::bytes(Self::site(make), &words));
            inputs.push(Input::bytes(
                format!("{}:surface", Self::site(make)),
                &surface.bytes(),
            ));
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        for make in &ODD_MAKES {
            let (surface, usage) = make;
            let at = Self::site(make);
            let buffer = made(
                sites,
                &format!("buffer/{at}"),
                side.buffer(&surface.bytes()),
            )?;
            let texture = surface.texture();
            let answer = match usage {
                Usage::Read => side.plane_texture(buffer, &texture),
                Usage::Render => side.plane_target(buffer, &texture, TargetUsage::RenderTarget),
                Usage::Unknown => side.plane_target(buffer, &texture, TargetUsage::Unknown),
            };
            let made = match answer {
                Ok(_) => Ok(true),
                Err(failure) if Self::not_made(make, &failure) => Ok(false),
                Err(failure) => Err(failure),
            };
            crate::case::probe(sites, &at, made, |made| Value::Bool(*made));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each case has a name of its own, and every scissor lies inside its pass's smallest
    /// attachment, where Metal's validation holds it.
    #[test]
    fn every_case_is_named_once_and_every_scissor_is_inside_its_pass() {
        let names: std::collections::BTreeSet<_> = all().iter().map(|case| case.name()).collect();
        assert_eq!(names.len(), all().len());
        for draw in BLUE.iter().chain(&CLAMPED) {
            assert!(!draw.scissor.past(NARROW.size), "{draw:?}");
        }
    }

    /// Every surface's planes fit their rows: a luma row and a chroma row of pairs are at most
    /// the row's bytes, and the chroma plane begins past the luma plane.
    #[test]
    fn every_surface_s_planes_fit_their_rows() {
        let odd = ODD_MAKES.map(|(surface, _)| surface);
        for surface in [NARROW, WIDE_420, WIDE_444, LARGE_444].iter().chain(&odd) {
            let [columns, _] = surface.pairs();
            assert!(u64::from(surface.size[0]) <= surface.row, "{surface:?}");
            assert!(2 * u64::from(columns) <= surface.row, "{surface:?}");
            assert_eq!(surface.bytes().len() as u64, surface.len(), "{surface:?}");
        }
    }

    /// A make reads as not made where Metal's side answered its nil, or the runtime refused that
    /// very make for Metal's reason; the runtime's refusal of another size, and a gap of ours,
    /// stay failures.
    #[test]
    fn only_metal_s_nil_and_the_same_refusal_read_as_not_made() {
        use metal2vulkan_runtime as rt;
        let make = ODD_MAKES[1];
        let [width, height] = make.0.size;
        let refusal = |width, height| {
            Failure::of_rt(&rt::Error::Refused(rt::Refusal::YCbCrTargetExtent {
                pixel_format: PixelFormat::RGB84202P,
                width,
                height,
            }))
        };
        let nil = Failure::named(METAL_NIL, "returned nil".to_owned());
        assert!(OddMakes::not_made(&make, &nil));
        assert!(OddMakes::not_made(&make, &refusal(width, height)));
        assert!(!OddMakes::not_made(&make, &refusal(width + 1, height)));
        let gap = Failure::of_rt(&rt::Error::Unsupported(rt::Gap::YCbCrPlanes {
            pixel_format: PixelFormat::RGB84202P,
            cause: rt::YCbCrPlanesGap::RenderTarget,
        }));
        assert!(!OddMakes::not_made(&make, &gap));
    }
}
