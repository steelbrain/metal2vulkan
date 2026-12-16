//! `storage-alias-writes`: what a kernel's and a fragment function's `access::write` store into a
//! texture of each format the runtime writes through a storage alias.
//!
//! Metal writes `BGRA8Unorm`, `A8Unorm`, `BGR10A2Unorm`, `BGR10_XR` and `BGRA10_XR` from a shader
//! on every Metal 3 device (the feature set tables' Apple7 column gives each "Write"), and Apple's
//! RGBX formats as their RGBA twins with X the green field's bits (measured on an Apple M4,
//! `metal::format::x_channel`). A device the runtime runs on may store none of
//! them through a view of the format itself: `B8G8R8A8_UNORM` and `A2R10G10B10_UNORM_PACK32`
//! without the storage write without a format, no `A8_UNORM` image, `BGR10_XR` and `BGRA10_XR`
//! held as the UNORM codes of their bits, the RGBX formats in their RGBA twin. The runtime writes
//! such a texture through a view of another format at the slot, converting there (its README,
//! known gaps of textures), so what lands in the texture's bytes is what this case compares: the
//! channel order, the field a channel lands in, the X field, the alpha byte, and the
//! extended-range codes. `RGB9E5Float`'s word is the `shared-exponent-*` cases' subject.
//!
//! The functions are the owned fixtures' `fpv_srgb_write` and `fpv_srgb_write_half` (kernels, one
//! thread a texel) and `fpv_srgb_fragment_write` and `fpv_srgb_fragment_write_half` (drawn behind
//! `fpv_srgb_cover`, one fragment a texel): each writes buffer 0's `float4` or `half4` at its
//! texel of a [`WIDTH`] by [`HEIGHT`] texture (buffer 1 holds the width). The case records the
//! texture's bytes by `getBytes:`.
//!
//! The values ([`texels`]) are chosen per format so that what is compared is where a value lands,
//! not how a device rounds between two codes (rule 1 gives that to the device): a normalized
//! channel's value is a code's own (`k / (2^b - 1)`), a `half` channel's a value `half` holds,
//! each in its own order across the channels; row 1 starts with values past either end, which
//! every side clamps. An extended-range channel's value is converted by the shader on every device
//! (`metal::format::ExtendedRange`), so its row 1 also holds values a half code past a code's own
//! in `f32` and a NaN, which Metal stores as code 384. Metal stores the code nearest the exact
//! `v * 510 + 384` of such a value, which lies just past the tie; the shader rounds the `f32`
//! product, to the tie, then to even (`PrecisionNote::DevicePackConversion`). No
//! device-converted channel is given a NaN.
//!
//! One pass a sweep, one thread or fragment a texel, no loop and no sampling: nothing here can
//! fault a GPU.

use super::extended_range_targets::half_bits;
use crate::case::{call, made, Abort, Bindings, Case, Failure, Input, MetalSource, Side};
use crate::fixture::{Fixture, METAL_TEXT, RUNTIME_TEXT};
use crate::recording::ShaderRef;
use crate::render::{
    ColorState, PassColor, RenderPass, RenderPipelineSpec, RenderStep, RenderWork, TargetSpec,
};
use crate::texture::TextureRequest;
use crate::transcript::{
    Aspect, ByteLayout, Digest, Element, Gaps, Node, Observed, Region, Sites, Value,
};
use metal2vulkan::metal::{PixelFormat, PrimitiveType, TextureUsage};

/// The fixture the kernels live in.
const KERNEL_FIXTURE: &str = "fpv_srgb_storage";

/// The fixture the vertex and fragment functions live in.
const DRAW_FIXTURE: &str = "fpv_srgb_draw_storage";

/// The kernels: a `float4` write and a `half4` write.
const KERNELS: [&str; 2] = ["fpv_srgb_write", "fpv_srgb_write_half"];

/// The vertex function: one triangle over the whole viewport.
const COVER: &str = "fpv_srgb_cover";

/// The fragment functions: a `float4` write and a `half4` write.
const FRAGMENTS: [&str; 2] = ["fpv_srgb_fragment_write", "fpv_srgb_fragment_write_half"];

/// The attachment's format, which the fragments' returned colour lands in and nothing reads.
const ATTACHMENT: PixelFormat = PixelFormat::RGBA8Unorm;

/// The one colour attachment every render pipeline carries.
const COLORS: [Option<ColorState>; 1] = [Some(ColorState::new(ATTACHMENT))];

/// The formats written, each with its texel's bytes.
pub(crate) const FORMATS: [(PixelFormat, u32); 7] = [
    (PixelFormat::BGRA8Unorm, 4),
    (PixelFormat::A8Unorm, 1),
    (PixelFormat::BGR10A2Unorm, 4),
    (PixelFormat::RGBX8Unorm, 4),
    (PixelFormat::RGBX16Float, 8),
    (PixelFormat::BGR10XR, 4),
    (PixelFormat::BGRA10XR, 8),
];

/// The texture's width, which buffer 1 holds.
pub const WIDTH: u32 = 64;

/// The texture's height.
pub const HEIGHT: u32 = 2;

/// The values past either end that start row 1, a texel each, for a normalized or `half` format:
/// every side clamps a normalized channel to `[0, 1]`, and a `half` channel holds each.
const CLAMPED: [[f32; 4]; 4] = [
    [-1.0, 2.0, 0.0, 1.0],
    [-0.0, 1.0, f32::INFINITY, -0.5],
    [f32::NEG_INFINITY, 1.5, 1.0, 2.0],
    [0.0, -0.25, 1e6, 0.0],
];

/// The values that start a `half` format's row 1, a texel each: [`CLAMPED`]'s with `half`'s
/// largest finite value in place of one past it, so every value is one `half` holds.
const HALF_ENDS: [[f32; 4]; 4] = [
    [-1.0, 2.0, 0.0, 1.0],
    [-0.0, 1.0, f32::INFINITY, -0.5],
    [f32::NEG_INFINITY, 1.5, 1.0, 2.0],
    [0.0, -0.25, 65504.0, 0.0],
];

/// The values that start an extended-range format's row 1, a texel each: the codes' ends
/// (`-0.752941` and `1.252941`), past them, a NaN (code 384), infinities, and values a half code
/// past a code's own in `f32`, which Metal rounds by their exact product (the module's doc).
const EXTENDED: [[f32; 4]; 6] = [
    [-0.752_941_2, 1.252_941_2, 0.0, 1.0],
    [-1.0, 2.0, f32::NAN, -0.5],
    [f32::INFINITY, f32::NEG_INFINITY, 1.5, 2.0],
    [0.5 / 510.0, 1.5 / 510.0, -0.5 / 510.0, 0.5],
    [100.5 / 510.0, -100.5 / 510.0, 255.5 / 510.0, 0.25],
    [-0.0, 1e-9, -1e-9, f32::NAN],
];

/// How a format's channels hold values: a normalized code of `bits` bits for its color channels
/// (and `alpha` bits for alpha), a `half`, or an extended-range code.
#[derive(Clone, Copy)]
enum Channels {
    Unorm { bits: u32, alpha: u32 },
    Half,
    Extended,
}

/// How `format`'s channels hold values.
fn channels(format: PixelFormat) -> Channels {
    match format {
        PixelFormat::BGR10A2Unorm => Channels::Unorm { bits: 10, alpha: 2 },
        PixelFormat::RGBX16Float => Channels::Half,
        PixelFormat::BGR10XR | PixelFormat::BGRA10XR => Channels::Extended,
        _ => Channels::Unorm { bits: 8, alpha: 8 },
    }
}

/// Code `k` (taken modulo the codes) of a `bits`-bit normalized channel as the value that is its
/// own: `k / (2^bits - 1)`.
fn unorm(k: u32, bits: u32) -> f32 {
    let max = (1u32 << bits) - 1;
    (k % (max + 1)) as f32 / max as f32
}

/// Every texel's `float4` for `format`, row by row: row 0 a code (or a value) in each channel in
/// its own order, row 1 the clamped or special values first and more codes after.
pub fn texels(format: PixelFormat) -> Vec<[f32; 4]> {
    let mut out = Vec::new();
    for row in 0..HEIGHT {
        for i in 0..WIDTH {
            let k = i * 4 + row;
            let texel = match channels(format) {
                Channels::Unorm { bits, alpha } => match CLAMPED.get(i as usize) {
                    Some(&texel) if row == 1 => texel,
                    _ => [
                        unorm(k * 7 + 1, bits),
                        unorm(1000 - k * 3, bits),
                        unorm(k * 37 + 11, bits),
                        unorm(k * 5 + row, alpha),
                    ],
                },
                // Values `half` holds exactly: steps of a sixteenth across `[-8, 8)`, and its
                // largest finite magnitude.
                Channels::Half => match HALF_ENDS.get(i as usize) {
                    Some(&texel) if row == 1 => texel,
                    _ => [
                        (k as f32 - 128.0) / 16.0,
                        (64.0 - k as f32) / 4.0,
                        if k % 17 == 0 {
                            65504.0
                        } else {
                            k as f32 / 256.0
                        },
                        -((k % 9) as f32) / 8.0,
                    ],
                },
                // A code's own value, `(c - 384) / 510`, each channel a code of its own order.
                Channels::Extended => match EXTENDED.get(i as usize) {
                    Some(&texel) if row == 1 => texel,
                    _ => {
                        let code = |c: u32| ((c % 1024) as f32 - 384.0) / 510.0;
                        [
                            code(k * 13 + 5),
                            code(1023 - (k * 7) % 1024),
                            code(k * 29 + 300),
                            code(384 + (k * 11) % 511),
                        ]
                    }
                },
            };
            out.push(texel);
        }
    }
    out
}

/// Whether `function` writes `half4` values.
fn half(function: &str) -> bool {
    function.ends_with("_half")
}

/// Buffer 0's bytes for `function` writing `format`: [`texels`], each channel a `float`, or for
/// a `half` function rounded to `half` (nearest, ties to even).
pub fn values(format: PixelFormat, function: &str) -> Vec<u8> {
    let mut bytes = Vec::new();
    for value in texels(format).into_iter().flatten() {
        match half(function) {
            true => bytes.extend(half_bits(value).to_le_bytes()),
            false => bytes.extend(value.to_bits().to_le_bytes()),
        }
    }
    bytes
}

/// Buffer 1's bytes: the row's width, as the functions' `constant uint &width`.
fn width_bytes() -> Vec<u8> {
    WIDTH.to_le_bytes().to_vec()
}

/// The texture a sweep writes: shared storage, written by shaders alone.
fn request(format: PixelFormat) -> TextureRequest<'static> {
    TextureRequest::read_2d(format.as_raw(), WIDTH, HEIGHT).used(TextureUsage::SHADER_WRITE)
}

/// The layout the stored bytes are read under: one row a texel row of `bytes` a texel.
fn stored_layout(bytes: u32) -> ByteLayout {
    let pitch = WIDTH * bytes;
    ByteLayout {
        region: Region::Texture {
            level: 0,
            slice: 0,
            aspect: Aspect::Color,
            sample: 0,
            origin: [0, 0, 0],
            size: [WIDTH, HEIGHT, 1],
        },
        element: Element::U8,
        row_offset: 0,
        row_elements: pitch,
        row_pitch: pitch,
        rows: HEIGHT,
        image_pitch: pitch * HEIGHT,
        images: 1,
        // A texel's bytes cover every byte of a row, so there is no gap.
        gaps: Gaps::Ignored,
    }
}

/// The attachment: [`WIDTH`] by [`HEIGHT`], so a fragment is a texel of the written texture.
fn attachment() -> TargetSpec {
    TargetSpec::read(ATTACHMENT, [WIDTH, HEIGHT])
}

/// The case.
pub struct StorageAliasWrites;

impl StorageAliasWrites {
    /// Record the bytes `texture` of `format` holds at `at`'s `stored` site.
    fn stored(
        side: &mut dyn Side,
        sites: &mut Sites,
        at: &dyn Fn(&str) -> String,
        texture: crate::case::Handle,
        bytes: u32,
    ) -> Result<(), Abort> {
        let stored = call(
            sites,
            &at("texels"),
            side.read_texture(texture, [WIDTH, HEIGHT], WIDTH * bytes),
            |_| Value::Absent,
        )?;
        sites.push(Node::leaf(
            at("stored"),
            Observed::bytes(stored, stored_layout(bytes)),
        ));
        Ok(())
    }
}

impl Case for StorageAliasWrites {
    fn name(&self) -> &'static str {
        "storage-alias-writes"
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let mut shaders = Vec::new();
        let functions = (KERNELS.iter().map(|&k| (KERNEL_FIXTURE, k)))
            .chain(std::iter::once((DRAW_FIXTURE, COVER)))
            .chain(FRAGMENTS.iter().map(|&f| (DRAW_FIXTURE, f)));
        for (name, entry) in functions {
            let fixture = Fixture { name, entry };
            for extension in [RUNTIME_TEXT, METAL_TEXT] {
                shaders.push(ShaderRef {
                    fixture: format!("{name}{extension}"),
                    entry: entry.to_owned(),
                    source_sha256: crate::sha256_hex(fixture.text(extension)?.as_bytes()),
                });
            }
        }
        Ok(shaders)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = Vec::new();
        for name in [KERNEL_FIXTURE, DRAW_FIXTURE] {
            let fixture = Fixture::new(name);
            inputs.push(Input {
                name: format!("{name}/air"),
                digest: Digest::sha256(fixture.text(RUNTIME_TEXT)?.as_bytes()),
            });
            inputs.push(Input {
                name: format!("{name}/air-typed"),
                digest: Digest::sha256(fixture.text(METAL_TEXT)?.as_bytes()),
            });
        }
        inputs.push(Input::bytes("buffer:1", &width_bytes()));
        for (format, _) in FORMATS {
            inputs.push(Input::bytes(format.name(), &request(format).words()));
            for function in [KERNELS[0], KERNELS[1]] {
                inputs.push(Input::bytes(
                    format!("{}/{function}/buffer:0", format.name()),
                    &values(format, function),
                ));
            }
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let load = |name: &'static str| {
            Fixture::new(name).loaded().map_err(|why| Abort {
                at: format!("{name}/library"),
                failure: Failure::named("FixtureNotRead", why),
            })
        };
        let kernels = load(KERNEL_FIXTURE)?;
        let draws = load(DRAW_FIXTURE)?;
        let kernels = made(sites, "kernels/library", side.library(&kernels.source()))?;
        let draws = made(sites, "draws/library", side.library(&draws.source()))?;
        let shape = made(sites, "buffer/width", side.buffer(&width_bytes()))?;
        for kernel in KERNELS {
            let pipeline = made(
                sites,
                &format!("{kernel}/pipeline"),
                side.compute_pipeline(kernels, kernel),
            )?;
            for (format, bytes) in FORMATS {
                let at = |site: &str| format!("{}/{kernel}/{site}", format.name());
                let values = made(sites, &at("buffer/0"), side.buffer(&values(format, kernel)))?;
                let texture = made(sites, &at("texture"), side.texture(&request(format)))?;
                let command_buffer = made(
                    sites,
                    &at("dispatch"),
                    side.dispatch(
                        pipeline,
                        &Bindings::new(&[texture], &[values, shape]),
                        [WIDTH / 16, HEIGHT, 1],
                        [16, 1, 1],
                    ),
                )?;
                call(
                    sites,
                    &at("status"),
                    side.wait(command_buffer),
                    Clone::clone,
                )?;
                Self::stored(side, sites, &at, texture, bytes)?;
            }
        }
        for fragment in FRAGMENTS {
            let pipeline = made(
                sites,
                &format!("{fragment}/pipeline"),
                side.render_pipeline(draws, &RenderPipelineSpec::new(COVER, fragment, &COLORS)),
            )?;
            for (format, bytes) in FORMATS {
                let at = |site: &str| format!("{}/{fragment}/{site}", format.name());
                // A fragment function's values are its kernel twin's.
                let kernel = KERNELS[usize::from(half(fragment))];
                let values = made(sites, &at("buffer/0"), side.buffer(&values(format, kernel)))?;
                let texture = made(sites, &at("texture"), side.texture(&request(format)))?;
                let into = made(sites, &at("attachment"), side.target(&attachment()))?;
                let steps = vec![
                    RenderStep::Pipeline(pipeline),
                    RenderStep::FragmentTexture { texture, index: 0 },
                    RenderStep::FragmentBuffer {
                        buffer: values,
                        offset: 0,
                        index: 0,
                    },
                    RenderStep::FragmentBuffer {
                        buffer: shape,
                        offset: 0,
                        index: 1,
                    },
                    RenderStep::Draw {
                        primitive: PrimitiveType::Triangle,
                        first: 0,
                        count: 3,
                        instances: 1,
                    },
                ];
                let pass = RenderWork::Pass(
                    RenderPass::clearing(vec![PassColor::cleared(into, [0.0; 4])]).drawing(steps),
                );
                let outcome = call(sites, &at("draw"), side.render(&[pass]), |outcome| {
                    outcome.status.clone()
                })?;
                let refused = outcome.refused.first().and_then(Option::as_ref);
                sites.push(Node::leaf(
                    at("pass"),
                    Observed::value(match refused {
                        Some(failure) => failure.recorded(),
                        None => Value::ok(Value::Absent),
                    }),
                ));
                if let Some(failure) = refused {
                    return Err(Abort {
                        at: at("pass"),
                        failure: failure.clone(),
                    });
                }
                Self::stored(side, sites, &at, texture, bytes)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// No normalized channel's value lies near a tie between two codes, in `float` or through its
    /// `half`, so a device's rounding (rule 1) never moves a code the case compares: each is
    /// within a quarter of a code of a code, and the clamped values are past either end.
    #[test]
    fn every_normalized_value_is_a_codes_own() {
        for (format, _) in FORMATS {
            let Channels::Unorm { bits, alpha } = channels(format) else {
                continue;
            };
            for (at, texel) in texels(format).into_iter().enumerate() {
                for (lane, value) in texel.into_iter().enumerate() {
                    let b = if lane == 3 { alpha } else { bits };
                    let max = f64::from((1u32 << b) - 1);
                    let half = half_value(half_bits(value));
                    for v in [f64::from(value), half] {
                        if !(0.0..=1.0).contains(&v) {
                            continue;
                        }
                        let code = v * max;
                        let off = (code - code.round()).abs();
                        assert!(
                            off < 0.25,
                            "{format:?} texel {at} lane {lane}: {v} is {code}"
                        );
                    }
                }
            }
        }
    }

    /// Every `half` format's value is one `half` holds, so a `float` write stores it unrounded.
    #[test]
    fn every_half_value_is_a_halfs() {
        for value in texels(PixelFormat::RGBX16Float).into_iter().flatten() {
            let held = half_value(half_bits(value));
            assert!(
                held == f64::from(value) || (value.is_infinite() && held.is_infinite()),
                "{value}"
            );
        }
    }

    /// The `f64` of `half` bits `bits`.
    fn half_value(bits: u16) -> f64 {
        let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
        let exponent = i32::from((bits >> 10) & 0x1f);
        let significand = f64::from(bits & 0x3ff);
        sign * match exponent {
            0 => significand * 2f64.powi(-24),
            31 if significand == 0.0 => f64::INFINITY,
            31 => f64::NAN,
            e => (1.0 + significand / 1024.0) * 2f64.powi(e - 15),
        }
    }
}
