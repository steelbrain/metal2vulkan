//! `block-writes-only-writes`: what a kernel's `access::write` stores into a texture whose usage
//! holds the private bit `BlockWritesOnly` (`0x10000`) and no `ShaderWrite`.
//!
//! The public `MTLTexture.h` of macOS 27.0.1 does not define the bit. On an Apple M3 Max under
//! macOS 27.0.1 (job m3-max-83917), a kernel's write to an `RGBA8Unorm` texture of `ShaderRead |
//! RenderTarget | BlockWritesOnly` (`0x10005`) lands, in Shared and Private storage, plain and
//! under Metal's validation layer, which passes it, where it stops the same write to a texture of
//! `ShaderRead | RenderTarget` (`0x5`): `writes texture (t[1]) whose usage (0x05) doesn't specify
//! MTLTextureUsageShaderWrite (0x02)`. This case records the write's texels for that usage and for
//! the bit alone (`0x10000`).
//!
//! The kernel is the owned fixture `fpv_srgb_storage`'s `fpv_srgb_write`, which writes buffer 0's
//! `float4` at the thread's texel of a row [`WIDTH`] texels wide (buffer 1). Each value is a code
//! over 255, so the stored byte is that code exactly, away from where a device's conversion rounds.
//!
//! One compute pass a usage, one thread a texel, no loop and no sampling: nothing here can fault a
//! GPU.

use crate::case::{call, made, Abort, Bindings, Case, Failure, Input, MetalSource, Side};
use crate::fixture::{Fixture, METAL_TEXT, RUNTIME_TEXT};
use crate::recording::ShaderRef;
use crate::texture::TextureRequest;
use crate::transcript::{Aspect, ByteLayout, Digest, Element, Gaps, Node, Observed, Region, Sites};
use metal2vulkan::metal::{PixelFormat, TextureUsage};

/// The fixture the kernel lives in.
const FIXTURE: &str = "fpv_srgb_storage";

/// The kernel the case runs.
const KERNEL: &str = "fpv_srgb_write";

/// The texture's width, which buffer 1 holds.
pub const WIDTH: u32 = 16;

/// The texture's height.
pub const HEIGHT: u32 = 1;

/// The usages the case writes a texture of: the guest's `ShaderRead | RenderTarget |
/// BlockWritesOnly`, and the bit alone.
pub fn usages() -> [TextureUsage; 2] {
    let block = TextureUsage::BLOCK_WRITES_ONLY;
    [
        TextureUsage::SHADER_READ | TextureUsage::RENDER_TARGET | block,
        block,
    ]
}

/// Texel `i`'s four codes.
pub fn codes(i: u32) -> [u32; 4] {
    [i * 16, 255 - i * 16, (i * 37) & 255, 255 - i]
}

/// Buffer 0's bytes: each texel's codes over 255, as `float4`s.
fn values() -> Vec<u8> {
    (0..WIDTH * HEIGHT)
        .flat_map(codes)
        .flat_map(|code| (code as f32 / 255.0).to_bits().to_le_bytes())
        .collect()
}

/// Buffer 1's bytes: the row's width, as the kernel's `constant uint &width`.
fn width_bytes() -> Vec<u8> {
    WIDTH.to_le_bytes().to_vec()
}

/// The texture a write of `usage` reaches: shared storage, so the host reads it back.
fn request(usage: TextureUsage) -> TextureRequest<'static> {
    TextureRequest::read_2d(PixelFormat::RGBA8Unorm.as_raw(), WIDTH, HEIGHT).used(usage)
}

/// The layout the stored bytes are read under: one row a texel row, one code a channel.
fn stored_layout() -> ByteLayout {
    let pitch = WIDTH * 4;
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
        // Four codes a texel cover every byte of a row, so there is no gap.
        gaps: Gaps::Ignored,
    }
}

/// The case.
pub struct BlockWritesOnlyWrites;

impl Case for BlockWritesOnlyWrites {
    fn name(&self) -> &'static str {
        "block-writes-only-writes"
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let fixture = Fixture {
            name: FIXTURE,
            entry: KERNEL,
        };
        let mut shaders = Vec::new();
        for extension in [RUNTIME_TEXT, METAL_TEXT] {
            shaders.push(ShaderRef {
                fixture: format!("{FIXTURE}{extension}"),
                entry: KERNEL.to_owned(),
                source_sha256: crate::sha256_hex(fixture.text(extension)?.as_bytes()),
            });
        }
        Ok(shaders)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let fixture = Fixture::new(FIXTURE);
        let mut inputs = vec![
            Input {
                name: "air".to_owned(),
                digest: Digest::sha256(fixture.text(RUNTIME_TEXT)?.as_bytes()),
            },
            Input {
                name: "air-typed".to_owned(),
                digest: Digest::sha256(fixture.text(METAL_TEXT)?.as_bytes()),
            },
            Input::bytes("buffer:0", &values()),
            Input::bytes("buffer:1", &width_bytes()),
        ];
        for usage in usages() {
            inputs.push(Input::bytes(
                format!("usage-{:#x}", usage.as_raw()),
                &request(usage).words(),
            ));
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let loaded = Fixture::new(FIXTURE).loaded().map_err(|why| Abort {
            at: "library".to_owned(),
            failure: Failure::named("FixtureNotRead", why),
        })?;
        let library = made(sites, "library", side.library(&loaded.source()))?;
        let pipeline = made(sites, "pipeline", side.compute_pipeline(library, KERNEL))?;
        let values = made(sites, "buffer/0", side.buffer(&values()))?;
        let shape = made(sites, "buffer/width", side.buffer(&width_bytes()))?;
        for usage in usages() {
            let at = |site: &str| format!("usage-{:#x}/{site}", usage.as_raw());
            let texture = made(sites, &at("texture"), side.texture(&request(usage)))?;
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
            let stored = call(
                sites,
                &at("texels"),
                side.read_texture(texture, [WIDTH, HEIGHT], WIDTH * 4),
                |_| crate::transcript::Value::Absent,
            )?;
            sites.push(Node::leaf(
                at("stored"),
                Observed::bytes(stored, stored_layout()),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every code's value lands on the code itself: its product with 255 is within a hundredth of
    /// it, far from the half-code where a conversion rounds.
    #[test]
    fn every_value_stores_its_code() {
        for i in 0..WIDTH * HEIGHT {
            for code in codes(i) {
                assert!(code <= 255, "texel {i}: {code}");
                let back = f64::from(code as f32 / 255.0) * 255.0;
                assert!((back - f64::from(code)).abs() < 0.01, "{code}: {back}");
            }
        }
    }
}
