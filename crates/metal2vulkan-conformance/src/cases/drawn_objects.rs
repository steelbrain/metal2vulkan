//! What draws read of the objects a program binds: ones it lets go of before it commits, a texture it
//! writes between two draws, and a texture seen at an angle through an anisotropic sampler.
//!
//! - `drawn-objects-released`: an encoded command buffer keeps what it names. The program lets go of
//!   its one reference to each object of a draw after the encoder ended and before the commit, and
//!   makes another object of the kind in its place: the vertex and the index buffer, the arguments of
//!   an indirect draw, the texture, the sampler state, the pipeline state and the depth/stencil state,
//!   each alone and all at once.
//! - `drawn-textures-replaced`: a texture one draw read, written by the host with `replaceRegion:` and
//!   read by another draw, in shared and in managed storage: whole and in part, between the two draws'
//!   command buffers and between the second one's encoding and its commit, and in part after a pass
//!   drew the texture or a blit filled it, whose other texels stay.
//! - `drawn-buffer-textures-replaced`: the same of a texture over a shared and over a managed buffer,
//!   whose copy on the device takes the host's texels with no `didModifyRange:`.
//! - `anisotropic-filtering`: a texture 16 times as long across a pixel as it is wide, whose levels
//!   each hold one code: the level each `maxAnisotropy` reads is finer than the one a sampler of
//!   `maxAnisotropy` 1 reads, which is the longer side's; and at 16 the texels along the longer side
//!   are averaged while those across it stay apart. How many samples a device takes, and so the very
//!   level, is its own: the sites say only what holds of each.
//!
//! # Why this family is safe
//!
//! Each command is a rectangle over 8 by 8 pixels or fewer or a blit of as many texels. Every object a
//! command names lives until its command buffer completed, as Metal states, whoever let go of it.

use crate::case::{Abort, Handle, SamplerSpec};
use crate::degradation::Degradation;
use crate::render::{
    ColorState, PassColor, PassDepth, Released, RenderPass, RenderPipelineSpec, RenderStep,
    RenderWork, StageFunction, TargetSpec,
};
use crate::scene::{draw, Bench, Scene};
use crate::texture::{Over, TextureRequest, Upload};
use crate::transcript::{Element, Value};
use metal2vulkan::metal::state::DepthStencilDescriptor;
use metal2vulkan::metal::{
    CompareFunction, IndexType, PixelFormat, PrimitiveType, SamplerAddressMode,
    SamplerMinMagFilter, SamplerMipFilter, TextureUsage,
};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![
        Scene::new("drawn-objects-released", released)
            .announcing(&[Degradation::PixelSamplerScaling]),
        Scene::new("drawn-textures-replaced", replaced),
        Scene::new("drawn-buffer-textures-replaced", buffer_replaced),
        Scene::new("anisotropic-filtering", anisotropic)
            .announcing(&[Degradation::PixelSamplerScaling]),
    ]
}

/// The fixture whose rectangle every draw is.
const FIXTURE: &str = "tob_renders";
const FORMAT: PixelFormat = PixelFormat::RGBA8Unorm;
/// The sides of the targets of the first two cases.
const SIZE: [u32; 2] = [8, 8];
/// The corners of the whole target.
const WHOLE: [f32; 4] = [-1.0, -1.0, 1.0, 1.0];

/// `size` texels of [`FORMAT`], no two alike, of a pattern of its own for each `seed`.
fn pattern([width, height]: [u32; 2], seed: u8) -> Vec<u8> {
    let texel = |x: u32, y: u32| [(16 * y + x) as u8, seed, 255 - (x as u8), 255];
    (0..height)
        .flat_map(|y| (0..width).flat_map(move |x| texel(x, y)))
        .collect()
}

// ---- The objects a draw names --------------------------------------------------------------------

/// The objects of one draw.
struct Named {
    corners: Handle,
    indices: Handle,
    arguments: Handle,
    texture: Handle,
    sampler: Handle,
    pipeline: Handle,
    /// Another pipeline state, which draws one color.
    other: Handle,
    depth_state: Handle,
    color: Handle,
    depth: Handle,
}

/// The sides of the texture, half the target's, which its sampler state repeats.
const TILE: [u32; 2] = [4, 4];

impl Named {
    fn made(b: &mut Bench<'_>) -> Result<Self, Abort> {
        let colors = [Some(ColorState::new(FORMAT))];
        let depth_format = Some(PixelFormat::Depth32Float);
        let spec = |fragment| {
            RenderPipelineSpec::new("tob_rect", fragment, &colors).depth_stencil(depth_format, None)
        };
        let texels = pattern(TILE, 7);
        let uploads = [Upload::level_0(TILE, 4 * TILE[0], TILE[1], &texels)];
        let texture = TextureRequest::read_2d(FORMAT.as_raw(), TILE[0], TILE[1]).loaded(&uploads);
        let mut sampler = SamplerSpec::new();
        sampler.s_address_mode = SamplerAddressMode::Repeat;
        sampler.t_address_mode = SamplerAddressMode::Repeat;
        // The rectangle lies at depth 0, where the depth attachment is cleared to 0 too.
        let mut never_less = DepthStencilDescriptor::default();
        never_less.depth_compare_function = CompareFunction::Less;
        Ok(Self {
            corners: b.floats(&WHOLE)?,
            indices: b.words(&[0, 1, 2, 3, 4, 5])?,
            arguments: b.words(&[6, 1, 0, 0])?,
            texture: b.texture(&texture)?,
            sampler: b.sampler(&sampler)?,
            pipeline: b.pipeline(FIXTURE, &spec("tob_sample"))?,
            other: b.pipeline(FIXTURE, &spec("tob_solid"))?,
            depth_state: b.depth_state(&never_less)?,
            color: b.target(&TargetSpec::plain(FORMAT, SIZE))?,
            depth: b.target(&TargetSpec::plain(PixelFormat::Depth32Float, SIZE))?,
        })
    }

    /// The pass that draws `draw`, under the depth/stencil state where `tested`.
    fn pass(&self, draw: RenderStep, tested: bool) -> RenderWork {
        let mut steps = vec![RenderStep::Pipeline(self.pipeline)];
        if tested {
            steps.push(RenderStep::DepthStencilState(self.depth_state));
        }
        steps.extend([
            RenderStep::vertex_buffer(self.corners, 0),
            RenderStep::FragmentTexture {
                texture: self.texture,
                index: 0,
            },
            RenderStep::FragmentSampler {
                sampler: self.sampler,
                index: 0,
            },
            draw,
        ]);
        RenderWork::Pass(
            RenderPass::clearing(vec![PassColor::cleared(self.color, [0.0, 0.0, 1.0, 1.0])])
                .with_depth(PassDepth::cleared(self.depth, 0.0))
                .drawing(steps),
        )
    }
}

fn released(b: &mut Bench<'_>) {
    let plain = |_: &Named| draw(PrimitiveType::Triangle, 6);
    let indexed = |named: &Named| RenderStep::DrawIndexedPlain {
        primitive: PrimitiveType::Triangle,
        count: 6,
        index_type: IndexType::UInt32,
        indices: named.indices,
        offset: 0,
    };
    let indirect = |named: &Named| RenderStep::DrawIndirect {
        primitive: PrimitiveType::Triangle,
        arguments: named.arguments,
        offset: 0,
    };
    type Drawn = fn(&Named) -> RenderStep;
    type Let = fn(&Named) -> Vec<Released>;
    let pipeline: Let = |named| {
        vec![Released::Pipeline {
            released: named.pipeline,
            other: named.other,
        }]
    };
    let shared: Let = |named| {
        vec![
            Released::Buffer(named.corners),
            Released::Texture(named.texture),
            Released::Sampler(named.sampler),
            Released::Pipeline {
                released: named.pipeline,
                other: named.other,
            },
            Released::DepthState(named.depth_state),
            Released::Buffer(named.indices),
            Released::Buffer(named.arguments),
        ]
    };
    let rows: [(&str, Drawn, bool, Let); 10] = [
        ("nothing", plain, false, |_| Vec::new()),
        ("vertex-buffer", plain, false, |named| {
            vec![Released::Buffer(named.corners)]
        }),
        ("index-buffer", indexed, false, |named| {
            vec![Released::Buffer(named.indices)]
        }),
        ("indirect-arguments", indirect, false, |named| {
            vec![Released::Buffer(named.arguments)]
        }),
        ("texture", plain, false, |named| {
            vec![Released::Texture(named.texture)]
        }),
        ("sampler-state", plain, false, |named| {
            vec![Released::Sampler(named.sampler)]
        }),
        ("pipeline-state", plain, false, pipeline),
        ("depth-stencil-state", plain, true, |named| {
            vec![Released::DepthState(named.depth_state)]
        }),
        ("every-object-of-an-indexed-draw", indexed, false, shared),
        ("every-object-of-an-indirect-draw", indirect, false, shared),
    ];
    for (name, draw, tested, let_go) in rows {
        b.row(name, |b| {
            let named = Named::made(b)?;
            let mut work = vec![named.pass(draw(&named), tested)];
            work.extend(let_go(&named).into_iter().map(RenderWork::Release));
            b.render(&work)?;
            b.shows_texels("drawn", named.color, SIZE, Element::U8, 4)
        });
    }
}

// ---- A texture written between two draws ---------------------------------------------------------

/// A texture and two draws of its texels, each into a target of its own.
struct Replaced {
    texture: Handle,
    corners: Handle,
    pipeline: Handle,
    targets: [Handle; 2],
}

/// Where a texture's texels lie.
#[derive(Clone, Copy)]
enum Lies {
    Shared,
    Managed,
    OverShared,
    OverManaged,
}

/// The bytes from one row of a texture over a buffer to the next: a multiple of the alignment every
/// device states for the format.
const ROW: usize = 256;

impl Replaced {
    fn made(b: &mut Bench<'_>, lies: Lies) -> Result<Self, Abort> {
        let texels = pattern(SIZE, 1);
        let uploads = [Upload::level_0(SIZE, 4 * SIZE[0], SIZE[1], &texels)];
        let request = TextureRequest::read_2d(FORMAT.as_raw(), SIZE[0], SIZE[1])
            .used(TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET);
        let mut rows = vec![0; ROW * SIZE[1] as usize];
        for (row, texels) in rows
            .chunks_mut(ROW)
            .zip(texels.chunks(4 * SIZE[0] as usize))
        {
            row[..texels.len()].copy_from_slice(texels);
        }
        let over = |buffer| {
            let mut request = request;
            request.over = Some(Over::Buffer {
                buffer,
                offset: 0,
                bytes_per_row: ROW as u64,
            });
            request
        };
        let request = match lies {
            Lies::Shared => request.loaded(&uploads),
            Lies::Managed => request.managed().loaded(&uploads),
            Lies::OverShared => over(b.buffer(&rows)?),
            Lies::OverManaged => over(b.managed(&rows)?),
        };
        let colors = [Some(ColorState::new(FORMAT))];
        let spec = RenderPipelineSpec::new("tob_rect", "tob_read", &colors);
        let target = TargetSpec::plain(FORMAT, SIZE);
        Ok(Self {
            texture: b.texture(&request)?,
            corners: b.floats(&WHOLE)?,
            pipeline: b.pipeline(FIXTURE, &spec)?,
            targets: [b.target(&target)?, b.target(&target)?],
        })
    }

    /// The draw into target `at`.
    fn draw(&self, at: usize) -> RenderWork {
        let clear = PassColor::cleared(self.targets[at], [0.0; 4]);
        RenderWork::Pass(RenderPass::clearing(vec![clear]).drawing(vec![
            RenderStep::Pipeline(self.pipeline),
            RenderStep::vertex_buffer(self.corners, 0),
            RenderStep::FragmentTexture {
                texture: self.texture,
                index: 0,
            },
            draw(PrimitiveType::Triangle, 6),
        ]))
    }

    /// The host's write of `size` texels at `origin`.
    fn write(&self, origin: [u32; 2], size: [u32; 2], seed: u8) -> RenderWork {
        RenderWork::ReplaceRegion {
            texture: self.texture,
            origin,
            size,
            row_pitch: 4 * size[0],
            bytes: pattern(size, seed),
        }
    }
}

fn replaced(b: &mut Bench<'_>) {
    replacing(b, [("shared", Lies::Shared), ("managed", Lies::Managed)]);
}

fn buffer_replaced(b: &mut Bench<'_>) {
    replacing(
        b,
        [("shared", Lies::OverShared), ("managed", Lies::OverManaged)],
    );
}

fn replacing(b: &mut Bench<'_>, textures: [(&str, Lies); 2]) {
    /// The part of the texture a partial write names.
    const PART: ([u32; 2], [u32; 2]) = ([3, 2], [4, 5]);
    const OTHER: ([u32; 2], [u32; 2]) = ([0, 1], [5, 3]);
    for (storage, lies) in textures {
        let mut row = |name: &str, run: &dyn Fn(&mut Bench<'_>, &Replaced) -> Result<(), Abort>| {
            b.row(&format!("{storage}-{name}"), |b| {
                let made = Replaced::made(b, lies)?;
                run(b, &made)?;
                for (name, target) in ["first", "second"].into_iter().zip(made.targets) {
                    b.shows_texels(name, target, SIZE, Element::U8, 4)?;
                }
                Ok(())
            });
        };
        row("written-between-command-buffers", &|b, made| {
            b.render(&[made.draw(0)])?;
            b.render(&[made.write([0, 0], SIZE, 2), made.draw(1)])
        });
        row("written-before-the-commit", &|b, made| {
            b.render(&[made.draw(0)])?;
            b.render(&[made.draw(1), made.write([0, 0], SIZE, 2)])
        });
        row("written-in-part", &|b, made| {
            b.render(&[made.draw(0)])?;
            b.render(&[made.write(PART.0, PART.1, 2), made.draw(1)])
        });
        row("written-in-two-parts", &|b, made| {
            b.render(&[made.draw(0)])?;
            b.render(&[
                made.write(PART.0, PART.1, 2),
                made.write(OTHER.0, OTHER.1, 3),
                made.draw(1),
            ])
        });
        row("written-in-part-after-a-pass", &|b, made| {
            let green = PassColor::cleared(made.texture, [0.0, 1.0, 0.0, 1.0]);
            b.render(&[
                made.draw(0),
                RenderWork::Pass(RenderPass::clearing(vec![green])),
            ])?;
            b.render(&[made.write(PART.0, PART.1, 2), made.draw(1)])
        });
        row("written-in-part-after-a-copy", &|b, made| {
            let copy = RenderWork::WriteTexture {
                from: b.buffer(&pattern(SIZE, 4))?,
                offset: 0,
                row_pitch: 4 * SIZE[0],
                size: SIZE,
                texture: made.texture,
            };
            b.render(&[made.draw(0), copy])?;
            b.render(&[made.write(PART.0, PART.1, 2), made.draw(1)])
        });
    }
}

// ---- Anisotropy ----------------------------------------------------------------------------------

/// The target: four quads across, the `q`th of which steps `2^q / 16` of the texture a pixel.
const QUADS: [u32; 2] = [8, 2];
/// The texture's longer and shorter side, so a pixel of quad `q` spans `8 * 2^q` texels by
/// `2^q / 2`.
const LONG: u32 = 128;
const SHORT: u32 = 8;
const LEVELS: u32 = 8;
/// The code a level's number is multiplied by.
const LEVEL_CODE: u8 = 30;

/// The red codes `mip_implicit_fragment` samples over [`QUADS`] of a texture of `size` whose level
/// `level` holds `code(level, x, y)`, through a sampler of `anisotropy`.
fn sampled(
    b: &mut Bench<'_>,
    size: [u32; 2],
    code: &dyn Fn(u32, u32, u32) -> u8,
    anisotropy: u32,
) -> Result<Vec<u8>, Abort> {
    let extent = |level: u32| size.map(|side| (side >> level).max(1));
    let levels: Vec<Vec<u8>> = (0..LEVELS)
        .map(|level| {
            let [width, height] = extent(level);
            (0..height)
                .flat_map(|y| (0..width).map(move |x| (x, y)))
                .flat_map(|(x, y)| [code(level, x, y), 0, 0, 255])
                .collect()
        })
        .collect();
    let uploads: Vec<Upload<'_>> = (0..LEVELS)
        .zip(&levels)
        .map(|(level, texels)| {
            let [width, height] = extent(level);
            let mut upload = Upload::level_0([width, height], 4 * width, height, texels);
            upload.level = level;
            upload
        })
        .collect();
    let request = TextureRequest::read_2d(FORMAT.as_raw(), size[0], size[1])
        .levels(LEVELS)
        .loaded(&uploads);
    let texture = b.texture(&request)?;
    let mut spec = SamplerSpec::new();
    spec.min_filter = SamplerMinMagFilter::Linear;
    spec.mag_filter = SamplerMinMagFilter::Linear;
    spec.mip_filter = SamplerMipFilter::Nearest;
    spec.max_anisotropy = anisotropy;
    let sampler = b.sampler(&spec)?;
    let colors = [Some(ColorState::new(FORMAT))];
    let fragment = StageFunction::of(b.library("mip_level_sampling")?, "mip_implicit_fragment");
    let spec = RenderPipelineSpec::of(StageFunction::named("tob_rect"), Some(fragment), &colors);
    let pipeline = b.pipeline(FIXTURE, &spec)?;
    let corners = b.floats(&WHOLE)?;
    let target = b.target(&TargetSpec::plain(FORMAT, QUADS))?;
    let clear = PassColor::cleared(target, [0.0; 4]);
    b.render(
        &[RenderWork::Pass(RenderPass::clearing(vec![clear]).drawing(
            vec![
                RenderStep::Pipeline(pipeline),
                RenderStep::vertex_buffer(corners, 0),
                RenderStep::FragmentTexture { texture, index: 0 },
                RenderStep::FragmentSampler { sampler, index: 0 },
                draw(PrimitiveType::Triangle, 6),
            ],
        ))],
    )?;
    let texels = b.texels(target, QUADS, Element::U8, 4)?;
    Ok(texels
        .as_chunks::<4>()
        .0
        .iter()
        .map(|texel| texel[0])
        .collect())
}

fn anisotropic(b: &mut Bench<'_>) {
    let numbered = |level: u32, _: u32, _: u32| level as u8 * LEVEL_CODE;
    for (name, size) in [("long-across", [LONG, SHORT]), ("long-down", [SHORT, LONG])] {
        b.row(&format!("{name}-levels"), |b| {
            let levels = |codes: Vec<u8>| -> Vec<u8> {
                let level = |code: u8| (code + LEVEL_CODE / 2) / LEVEL_CODE;
                codes.into_iter().map(level).collect()
            };
            let one = levels(sampled(b, size, &numbered, 1)?);
            b.shows("one", one.clone(), Element::U8, QUADS[0]);
            let mut last = one.clone();
            for maximum in [2, 4, 8, 16] {
                let read = levels(sampled(b, size, &numbered, maximum)?);
                let finer = read.iter().zip(&one).all(|(read, one)| read < one);
                let falls = read.iter().zip(&last).all(|(read, last)| read <= last);
                b.shows_value(&format!("finer-at-{maximum}"), Value::Bool(finer));
                b.shows_value(&format!("no-coarser-at-{maximum}"), Value::Bool(falls));
                last = read;
            }
            Ok(())
        });
        // The texels of the finest levels alternate along the longer side, a quarter of the second
        // quad's step apart, or from one texel to the next along the shorter one.
        let across = size[0] == LONG;
        let along = move |level: u32, x: u32, y: u32| {
            let at = if across { x } else { y };
            u8::from(level < 3 && ((at << level) / 4) % 2 == 1) * 255
        };
        b.row(&format!("{name}-averaged"), |b| {
            let codes = sampled(b, size, &along, 16)?;
            let averaged = [2, 3, 10, 11].iter().all(|&at| {
                let code = codes.get(at).copied().unwrap_or_default();
                (64..192).contains(&code)
            });
            b.shows_value("the-second-quad", Value::Bool(averaged));
            Ok(())
        });
        let apart = move |level: u32, x: u32, y: u32| {
            let at = if across { y } else { x };
            match level {
                0 => u8::from(at % 2 == 1) * 255,
                _ => 128,
            }
        };
        b.row(&format!("{name}-apart"), |b| {
            let codes = sampled(b, size, &apart, 16)?;
            // A pixel of the second quad lies on a texel's center along the shorter side.
            let lit = |x: usize, y: usize| if across { y == 1 } else { x == 3 };
            let held = [(2, 0), (3, 0), (2, 1), (3, 1)].iter().all(|&(x, y)| {
                let code = codes.get(8 * y + x).copied().unwrap_or_default();
                match lit(x, y) {
                    true => code > 223,
                    false => code < 32,
                }
            });
            b.shows_value("the-second-quad", Value::Bool(held));
            Ok(())
        });
    }
}
