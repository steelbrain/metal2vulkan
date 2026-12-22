//! A texture bound at a texture slot, sampled through a sampler an argument buffer holds.
//!
//! The two halves of one sampling come from two places: the texture from its slot, the sampler
//! from the argument buffer at `[[buffer(2)]]`, which holds nothing else. The owned fixture
//! `sas_slot_argument_sampler` has a kernel a form: `sas_sample` samples texture 0, `sas_gather`
//! gathers its green component, and `sas_chosen` samples texture 0 on even threads and texture 1
//! on odd ones.
//!
//! **The rows** are both filters, crossed with normalized and pixel coordinates, each through the
//! three kernels. The address modes are clamp to edge on `s` and clamp to zero on `t`, two that a
//! pixel-coordinate sampler may have, so a row also names the axis each mode was read for.
//!
//! **The textures** are 4 by 4 `RGBA16Float` of one level, channel `c` of texel `(x, y)` of texture
//! `n` holding `1 + x + 4 y + 16 c + 64 n`, so a value names its texel, its channel and its texture.
//! **The lanes** sample at a quarter and three quarters of each texel, one texel past each edge, on
//! each axis (144 positions). There no filter is at a tie, a linear filter's weights are quarters,
//! and every value is exact in `float`, so the answers of every device compare exactly.
//!
//! Nothing here can fault a GPU: twelve compute dispatches of 144 threads, two read-only textures,
//! no loop. The coordinates reach outside the texture, which is what the address modes are for.

use crate::allowance::Allowance;
use crate::case::{
    call, made, Abort, ArgumentSlot, Bindings, Case, Failure, Input, MetalSource, SamplerSpec, Side,
};
use crate::degradation::Degradation;
use crate::fixture::{Fixture, METAL_TEXT, RUNTIME_TEXT};
use crate::recording::ShaderRef;
use crate::replay::notice_allowance;
use crate::texture::{TextureRequest, Upload};
use crate::transcript::{ByteLayout, Digest, Element, Gaps, Node, Observed, Region, Sites, Value};
use metal2vulkan::metal::{PixelFormat, SamplerAddressMode, SamplerMinMagFilter};

/// The fixture whose kernels sample bound textures through the sampler at `[[buffer(2)]]`.
const FIXTURE: &str = "sas_slot_argument_sampler";

/// Its kernels, each with the textures it binds.
const KERNELS: [(&str, usize); 3] = [("sas_sample", 1), ("sas_gather", 1), ("sas_chosen", 2)];

/// The textures' side.
const SIDE: u32 = 4;

/// The bytes of one `RGBA16Float` texel.
const TEXEL: u32 = 8;

/// The positions along an axis: two a texel, from one texel before the texture to one past it.
const POSITIONS: u32 = 2 * (SIDE + 2);

/// The lanes: every pair of positions.
const LANES: u32 = POSITIONS * POSITIONS;

/// The threads a group: a row of positions.
const GROUP: u32 = POSITIONS;

/// The bytes a row's output takes, a `float4` a lane.
const OUTPUT: usize = (LANES * 16) as usize;

/// The byte every output buffer holds before a row runs.
const FILL: u8 = 0xab;

/// The case.
#[derive(Clone, Copy, Debug)]
pub struct SlotArgumentSamplers;

/// Every case of this module.
pub fn all() -> Vec<Box<dyn Case>> {
    vec![Box::new(SlotArgumentSamplers)]
}

/// Channel `c` of texel `(x, y)` of texture `n`.
fn texel(n: u32, x: u32, y: u32, c: u32) -> u32 {
    1 + x + SIDE * y + 16 * c + 64 * n
}

/// The `half` bits of integer `v` of 1 to 1024.
fn half_bits(v: u32) -> u16 {
    let exponent = v.ilog2();
    (((exponent + 15) << 10) | ((v - (1 << exponent)) << (10 - exponent))) as u16
}

/// Texture `n`'s texels, row by row.
fn texture_bytes(n: u32) -> Vec<u8> {
    (0..SIDE)
        .flat_map(|y| (0..SIDE).map(move |x| (x, y)))
        .flat_map(|(x, y)| (0..4).map(move |c| half_bits(texel(n, x, y, c))))
        .flat_map(u16::to_le_bytes)
        .collect()
}

/// The positions along an axis, in texels.
fn positions() -> Vec<f32> {
    (0..POSITIONS)
        .map(|k| 0.5 * k as f32 + 0.25 - 1.0)
        .collect()
}

/// The coordinate buffer: `(x, y)` a lane, `x` fastest, over the side where `normalized`.
fn coordinates(normalized: bool) -> Vec<u8> {
    let scale = if normalized { SIDE as f32 } else { 1.0 };
    let at = positions();
    (at.iter())
        .flat_map(|y| at.iter().map(move |x| [x / scale, y / scale]))
        .flatten()
        .flat_map(f32::to_le_bytes)
        .collect()
}

/// The sampler states, by name, and whether each takes normalized coordinates.
fn states() -> Vec<(&'static str, SamplerSpec, bool)> {
    let state = |filter, normalized| {
        let mut spec = SamplerSpec::new().for_argument_buffer();
        spec.min_filter = filter;
        spec.mag_filter = filter;
        spec.s_address_mode = SamplerAddressMode::ClampToEdge;
        spec.t_address_mode = SamplerAddressMode::ClampToZero;
        spec.normalized_coordinates = normalized;
        spec
    };
    use SamplerMinMagFilter::{Linear, Nearest};
    vec![
        ("nearest", state(Nearest, true), true),
        ("linear", state(Linear, true), true),
        ("nearest-pixel", state(Nearest, false), false),
        ("linear-pixel", state(Linear, false), false),
    ]
}

/// The layout a row's output is read under: a row of the layout a row of positions.
fn layout() -> ByteLayout {
    ByteLayout {
        region: Region::Buffer {
            offset: 0,
            length: OUTPUT as u64,
        },
        element: Element::F32,
        row_offset: 0,
        row_elements: 4 * POSITIONS,
        row_pitch: 16 * POSITIONS,
        rows: POSITIONS,
        image_pitch: OUTPUT as u32,
        images: 1,
        gaps: Gaps::Compared,
    }
}

impl Case for SlotArgumentSamplers {
    fn name(&self) -> &'static str {
        "slot-argument-samplers"
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let mut shaders = Vec::new();
        for (entry, _) in KERNELS {
            let fixture = Fixture {
                name: FIXTURE,
                entry,
            };
            for extension in [RUNTIME_TEXT, METAL_TEXT] {
                shaders.push(ShaderRef {
                    fixture: format!("{FIXTURE}{extension}"),
                    entry: entry.to_owned(),
                    source_sha256: crate::sha256_hex(fixture.text(extension)?.as_bytes()),
                });
            }
        }
        Ok(shaders)
    }

    fn allowances(&self) -> Vec<Allowance> {
        // Nothing a sample answers is loosened. The state of an argument buffer's sampler is not
        // known where the shader is made, so each kernel announces the pixel sampler's scaling
        // whatever the state is; the declaration sits at the notices site alone.
        vec![notice_allowance(
            Degradation::ArgumentPixelSamplerScaling.code(),
        )]
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let fixture = Fixture {
            name: FIXTURE,
            entry: KERNELS[0].0,
        };
        let mut inputs = vec![
            Input {
                name: "air".to_owned(),
                digest: Digest::sha256(fixture.text(RUNTIME_TEXT)?.as_bytes()),
            },
            Input {
                name: "air-typed".to_owned(),
                digest: Digest::sha256(fixture.text(METAL_TEXT)?.as_bytes()),
            },
            Input::bytes("coordinates:normalized", &coordinates(true)),
            Input::bytes("coordinates:pixel", &coordinates(false)),
            Input::bytes("buffer:out", &vec![FILL; OUTPUT]),
            Input::bytes("texture:0", &texture_bytes(0)),
            Input::bytes("texture:1", &texture_bytes(1)),
        ];
        for (name, spec, _) in states() {
            inputs.push(Input::bytes(format!("sampler:{name}"), &spec.words()));
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let loaded = Fixture {
            name: FIXTURE,
            entry: KERNELS[0].0,
        }
        .loaded()
        .map_err(|why| Abort {
            at: "library".to_owned(),
            failure: Failure::named("FixtureNotRead", why),
        })?;
        let library = made(sites, "library", side.library(&loaded.source()))?;
        let mut pipelines = Vec::new();
        for (entry, textures) in KERNELS {
            let pipeline = made(
                sites,
                &format!("pipeline/{entry}"),
                side.compute_pipeline(library, entry),
            )?;
            pipelines.push((entry, textures, pipeline));
        }
        let mut textures = Vec::new();
        for n in 0..2 {
            let bytes = texture_bytes(n);
            let uploads = [Upload::level_0([SIDE; 2], SIDE * TEXEL, SIDE, &bytes)];
            let request = TextureRequest::read_2d(PixelFormat::RGBA16Float.as_raw(), SIDE, SIDE)
                .loaded(&uploads);
            textures.push(made(
                sites,
                &format!("texture/{n}"),
                side.texture(&request),
            )?);
        }
        let normalized = made(
            sites,
            "coordinates/normalized",
            side.buffer(&coordinates(true)),
        )?;
        let pixel = made(sites, "coordinates/pixel", side.buffer(&coordinates(false)))?;

        for (name, spec, is_normalized) in states() {
            let sampler = made(sites, &format!("{name}/sampler"), side.sampler(&spec))?;
            let argument = made(
                sites,
                &format!("{name}/argument-buffer"),
                side.argument_buffer(&[ArgumentSlot::Sampler(sampler)]),
            )?;
            let uv = if is_normalized { normalized } else { pixel };
            let mut row = Node::branch(name, Vec::new());
            for &(entry, bound, pipeline) in &pipelines {
                let at = |site: &str| format!("{name}/{entry}/{site}");
                let output = made(sites, &at("buffer"), side.buffer(&vec![FILL; OUTPUT]))?;
                let command_buffer = made(
                    sites,
                    &at("dispatch"),
                    side.dispatch_threads(
                        pipeline,
                        &Bindings::new(&textures[..bound], &[uv, output, argument]),
                        &[],
                        [LANES, 1, 1],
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
                    side.read_buffer(output, 0, OUTPUT),
                    |_| Value::Absent,
                )?;
                row = row.with(Node::leaf(entry, Observed::bytes(read, layout())));
            }
            sites.push(row);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Channel `c` of texture `n` at texel `(x, y)`, any integers: `s` clamped to the edge, zero
    /// past `t`'s edges.
    fn tap(n: u32, x: i64, y: i64, c: u32) -> f32 {
        let last = i64::from(SIDE) - 1;
        match u32::try_from(y) {
            Ok(y) if y < SIDE => texel(n, x.clamp(0, last) as u32, y, c) as f32,
            _ => 0.0,
        }
    }

    /// The linear footprint at position `p` along an axis: its first texel and the second's weight.
    fn footprint(p: f32) -> (i64, f32) {
        let q = p - 0.5;
        (q.floor() as i64, q - q.floor())
    }

    /// What `entry` answers at lane `g` under a linear or a nearest filter.
    fn answer(entry: &str, linear: bool, g: u32) -> [f32; 4] {
        let at = positions();
        let (px, py) = (at[(g % POSITIONS) as usize], at[(g / POSITIONS) as usize]);
        let ((x, u), (y, v)) = (footprint(px), footprint(py));
        if entry == "sas_gather" {
            // Metal's order: bottom left, bottom right, top right, top left.
            return [(0, 1), (1, 1), (1, 0), (0, 0)].map(|(i, j)| tap(0, x + i, y + j, 1));
        }
        let n = if entry == "sas_chosen" { g & 1 } else { 0 };
        std::array::from_fn(|c| {
            let c = c as u32;
            if !linear {
                return tap(n, px.floor() as i64, py.floor() as i64, c);
            }
            let row = |j| tap(n, x, y + j, c) * (1.0 - u) + tap(n, x + 1, y + j, c) * u;
            row(0) * (1.0 - v) + row(1) * v
        })
    }

    /// Every recorded lane is the filter, the address modes, the gather's order and the texture the
    /// rows state.
    #[test]
    fn metal_reads_the_slots_texture_through_the_argument_buffers_sampler() {
        let recording = crate::recording::read(SlotArgumentSamplers.name()).expect("the recording");
        let mut held = 0;
        for outcome in recording.answers.iter().flat_map(|a| &a.outcomes) {
            for (state, spec, _) in states() {
                for (entry, _) in KERNELS {
                    let node = (outcome.transcript.root.child(state))
                        .and_then(|node| node.child(entry))
                        .unwrap_or_else(|| panic!("no site {state}/{entry}"));
                    let Value::Bytes(bytes) = &node.observed.value else {
                        panic!("{state}/{entry}: no bytes");
                    };
                    assert_eq!(bytes.len(), OUTPUT, "{state}/{entry}");
                    let linear = spec.min_filter == SamplerMinMagFilter::Linear;
                    for (g, lane) in (0..).zip(bytes.as_chunks::<16>().0) {
                        let words = lane.as_chunks::<4>().0;
                        let got: Vec<f32> = words.iter().map(|w| f32::from_le_bytes(*w)).collect();
                        assert_eq!(got, answer(entry, linear, g), "{state}/{entry} lane {g}");
                    }
                    held += 1;
                }
            }
        }
        assert!(held >= 12, "{held} rows held");
    }

    /// The bits of the integers the textures hold are `half`'s.
    #[test]
    fn the_textures_hold_their_integers() {
        assert_eq!(half_bits(1), 0x3c00);
        assert_eq!(half_bits(2), 0x4000);
        assert_eq!(half_bits(3), 0x4200);
        assert_eq!(half_bits(128), 0x5800);
        assert_eq!(texel(1, SIDE - 1, SIDE - 1, 3), 128);
    }
}
