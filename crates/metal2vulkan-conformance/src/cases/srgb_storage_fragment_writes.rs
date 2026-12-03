//! `srgb-storage-fragment-writes`: what a fragment function's `access::write` stores into an 8-bit
//! sRGB texture, the fragment twin of [`srgb_storage_writes`](super::srgb_storage_writes).
//!
//! The promise is that case's: Metal writes `RGBA8Unorm_sRGB` and `BGRA8Unorm_sRGB` on every Metal
//! 3 device, and the Metal Shading Language specification (8.7.7) encodes the write from linear to
//! sRGB, alpha linear. `read_write` access is not promised for either format, so this case writes
//! only.
//!
//! The functions are the owned fixture `fpv_srgb_draw_storage`'s `fpv_srgb_fragment_write` and
//! `fpv_srgb_fragment_write_half`, drawn behind `fpv_srgb_cover`, one triangle over the whole of
//! a [`WIDTH`] by [`HEIGHT`] `RGBA8Unorm` attachment: each pixel's fragment writes buffer 0's
//! `float4` or `half4` of its pixel, element `y * WIDTH + x`, at its own texel of the texture at
//! fragment texture slot 0. The values, the formats, the texture and the layout its bytes are read
//! under are the kernel case's, so the two cases' stored bytes compare one to one: the case
//! records the texture's bytes by `getBytes:`, one code a channel.
//!
//! One pass a sweep, one fragment a texel, no loop and no sampling: nothing here can fault a GPU.

use super::srgb_storage_writes::{
    request, stored_layout, values, width_bytes, FORMATS, HEIGHT, WIDTH,
};
use crate::case::{call, made, Abort, Case, Failure, Input, MetalSource, Side};
use crate::fixture::{Fixture, METAL_TEXT, RUNTIME_TEXT};
use crate::recording::ShaderRef;
use crate::render::{
    ColorState, PassColor, RenderPass, RenderPipelineSpec, RenderStep, RenderWork, TargetSpec,
};
use crate::transcript::{Digest, Node, Observed, Sites, Value};
use metal2vulkan::metal::{PixelFormat, PrimitiveType};

/// The fixture the functions live in.
const FIXTURE: &str = "fpv_srgb_draw_storage";

/// The vertex function: one triangle over the whole viewport.
const COVER: &str = "fpv_srgb_cover";

/// The fragment functions the case draws: a `float4` write and a `half4` write.
const FRAGMENTS: [&str; 2] = ["fpv_srgb_fragment_write", "fpv_srgb_fragment_write_half"];

/// The attachment's format, which the fragments' returned colour lands in and nothing reads.
const ATTACHMENT: PixelFormat = PixelFormat::RGBA8Unorm;

/// The one colour attachment every pipeline carries.
const COLORS: [Option<ColorState>; 1] = [Some(ColorState::new(ATTACHMENT))];

/// The attachment: [`WIDTH`] by [`HEIGHT`], so a fragment is a texel of the written texture.
fn attachment() -> TargetSpec {
    TargetSpec::read(ATTACHMENT, [WIDTH, HEIGHT])
}

/// The case.
pub struct SrgbStorageFragmentWrites;

impl Case for SrgbStorageFragmentWrites {
    fn name(&self) -> &'static str {
        "srgb-storage-fragment-writes"
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let fixture = Fixture::new(FIXTURE);
        let mut shaders = Vec::new();
        for fragment in FRAGMENTS {
            for extension in [RUNTIME_TEXT, METAL_TEXT] {
                shaders.push(ShaderRef {
                    fixture: format!("{FIXTURE}{extension}"),
                    entry: format!("{COVER}+{fragment}"),
                    source_sha256: crate::sha256_hex(fixture.text(extension)?.as_bytes()),
                });
            }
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
            Input::bytes("buffer:1", &width_bytes()),
            Input::bytes("attachment", &attachment().words()),
        ];
        for fragment in FRAGMENTS {
            let pipeline = RenderPipelineSpec::new(COVER, fragment, &COLORS);
            inputs.push(Input::bytes(
                format!("{fragment}/pipeline"),
                &pipeline.words(),
            ));
            inputs.push(Input::bytes(
                format!("{fragment}/buffer:0"),
                &values(fragment),
            ));
        }
        for format in FORMATS {
            inputs.push(Input::bytes(format.name(), &request(format).words()));
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let loaded = Fixture::new(FIXTURE).loaded().map_err(|why| Abort {
            at: "library".to_owned(),
            failure: Failure::named("FixtureNotRead", why),
        })?;
        let library = made(sites, "library", side.library(&loaded.source()))?;
        let shape = made(sites, "buffer/width", side.buffer(&width_bytes()))?;
        for fragment in FRAGMENTS {
            let pipeline = made(
                sites,
                &format!("{fragment}/pipeline"),
                side.render_pipeline(library, &RenderPipelineSpec::new(COVER, fragment, &COLORS)),
            )?;
            let values = made(
                sites,
                &format!("{fragment}/buffer/0"),
                side.buffer(&values(fragment)),
            )?;
            for format in FORMATS {
                let at = |site: &str| format!("{}/{fragment}/{site}", format.name());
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
                let stored = call(
                    sites,
                    &at("texels"),
                    side.read_texture(texture, [WIDTH, HEIGHT], WIDTH * 4),
                    |_| Value::Absent,
                )?;
                sites.push(Node::leaf(
                    at("stored"),
                    Observed::bytes(stored, stored_layout()),
                ));
            }
        }
        Ok(())
    }
}
