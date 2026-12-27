//! The level an implicit sample reads through a constexpr sampler with a bias of its own, beside the
//! sample's `bias(...)`, on every device: the sampler's bias is added.
//!
//! The levels come from the Metal Shading Language specification, whose table of sampler states
//! calls a constexpr sampler's `bias(value)` "the level-of-detail (LOD) bias to apply before
//! sampling", and from the footprint: a sample whose pixels lie `n` texels apart has the level
//! `log2(n)`, one of a sampler of eight anisotropic samples the level of its narrower axis, and the
//! biases are added to it before it is clamped to the texture's levels. Metal's feature set tables
//! give "Sampler LOD bias" from the Apple10 family on, so no conformance case, whose answers are an
//! Apple9 GPU's, holds these levels, and this test does.
//!
//! The functions are the owned fixtures `shader_programs/seldom_loads`' and
//! `shader_programs/device_ends`' `de_biased`, drawn behind `shader_programs/attachment_texels`'
//! `at_box`. Each level holds one colour.

#[cfg(any(m2v_gpu, m2v_cpu_icd))]
mod on_device {
    use crate::tests::command::on_device::{each_device, ran};
    use crate::tests::draw::on_device::{floats, library, pass, put, read, stage, target};
    use crate::{
        ColorAttachmentDescriptor, Error, IndexClass, Library, PixelFormat, PrimitiveType,
        RenderPipelineDescriptor, StorageMode, TextureDescriptor, TextureType, TextureUsage,
    };
    use metal2vulkan::error::Feature;
    use metal2vulkan_devtools::fixtures_dir;

    const FORMAT: PixelFormat = PixelFormat::RGBA8Unorm;
    /// The first index of the test's textures and of its constexpr samplers.
    const FIRST: u32 = 4096;
    const SAMPLER: u32 = 1;

    /// One function of the fixtures.
    struct Biased {
        entry: &'static str,
        /// The sampler's own bias.
        own: f32,
        /// The sample's, where the function states it: the others take it from buffer 1.
        operand: Option<f32>,
        /// Whether the sampler takes eight anisotropic samples.
        anisotropic: bool,
    }

    const fn biased(
        entry: &'static str,
        own: f32,
        operand: Option<f32>,
        anisotropic: bool,
    ) -> Biased {
        Biased {
            entry,
            own,
            operand,
            anisotropic,
        }
    }

    const FUNCTIONS: [Biased; 6] = [
        biased("sl_wide", 0.0, None, true),
        biased("sl_both", 1.0, None, false),
        biased("sl_fixed", 0.0, Some(-1.0), false),
        biased("sl_leaning", 0.0625, None, true),
        biased("sl_set", 0.0625, Some(-1.0), false),
        biased("sl_far", 0.0625, Some(15.984375), false),
    ];

    /// The code of a level's red.
    fn red(level: u32) -> u8 {
        10 + 30 * level as u8
    }

    /// Draws `entry` of `fragments` over an 8x8 target, reading a texture of `side` texels and
    /// `levels` levels with `bytes` at its buffers, and gives the level each pixel read; `None`
    /// where the device refuses the sampler's bias.
    fn levels_read(
        name: &str,
        device: &crate::Device,
        [vertices, fragments]: [&Library; 2],
        entry: &str,
        [side, levels]: [u32; 2],
        bytes: &[Vec<u8>],
    ) -> Option<Vec<u8>> {
        let mut d = RenderPipelineDescriptor::new(stage(vertices, "at_box"));
        d.fragment = Some(stage(fragments, entry));
        d.color_attachments[0] = Some(ColorAttachmentDescriptor::new(FORMAT));
        let made = device.new_render_pipeline_state(&d, |samplers| {
            Ok((SAMPLER..).take(samplers.len()).collect())
        });
        let state = match made {
            Ok(state) => state,
            Err(Error::Translation {
                error: metal2vulkan::error::Error::Unsupported(u),
                ..
            }) if u.feature == Feature::SamplerLodBias => return None,
            Err(error) => panic!("{name}: {entry}: {error}"),
        };
        let mut td = TextureDescriptor::new(TextureType::Type2D, FORMAT, side, side);
        td.mipmap_level_count = levels;
        td.usage = TextureUsage::SHADER_READ;
        td.storage_mode = StorageMode::Shared;
        let texture = (device.new_texture(&td, Some(FIRST)))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        for level in 0..levels {
            let texels = ((side >> level) * (side >> level)) as usize;
            put(&texture, level, 0, &[red(level), 0, 0, 255].repeat(texels));
        }
        let color = target(device, FORMAT, TextureUsage::RENDER_TARGET);
        let queue = device.new_command_queue(4).expect("a queue");
        let command_buffer = queue.command_buffer().expect("a command buffer");
        let ok = |result: Result<(), Error>| {
            result.unwrap_or_else(|error| panic!("{name}: {entry}: {error}"));
        };
        let mut encoder = (command_buffer.render_command_encoder(&pass(&color, None)))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        ok(encoder.set_render_pipeline_state(&state));
        let corners = [-1.0, -1.0, 1.0, 1.0, 0.5, 0.5, 0.0, 0.0];
        ok(encoder.set_vertex_bytes(&floats(&corners), 0));
        for (at, bytes) in (0..).zip(bytes) {
            ok(encoder.set_fragment_bytes(bytes, at));
        }
        ok(encoder.set_fragment_texture(Some(&texture), 0));
        ok(encoder.draw_primitives(PrimitiveType::TriangleStrip, 0, 4, 1, 0));
        encoder.end_encoding();
        ran(name, &command_buffer);
        Some(
            read(&color, 4)
                .as_chunks::<4>()
                .0
                .iter()
                .map(|texel| texel[0])
                .collect(),
        )
    }

    /// Over 64 texels a side and seven levels, pixels four texels apart each way, or four across
    /// and one down: every function's level under operands of -1, 0, 1 and 2. A sixteenth of a level
    /// moves none of them. And over eight texels and four levels, a sampler's own bias of -15.5:
    /// level 0, at a footprint of one texel and of four, where the device takes the bias
    /// (`maxSamplerLodBias`), and elsewhere the state's refusal by `SamplerLodBias`.
    #[test]
    fn every_device_adds_a_constexpr_sampler_s_own_bias_to_the_level() {
        let programs = fixtures_dir().join("shader_programs");
        let [boxes, loads, ends] = ["attachment_texels", "seldom_loads", "device_ends"]
            .map(|name| library(&programs.join(format!("{name}.ll"))));
        each_device(|name, _, device| {
            for (class, first) in [(IndexClass::Texture, FIRST), (IndexClass::Sampler, SAMPLER)] {
                (device.grant_indices(class, first, 2))
                    .unwrap_or_else(|error| panic!("{name}: {error}"));
            }
            for (texels_down, scale) in [(4.0_f32, [0.0625, 0.0625]), (1.0, [0.0625, 0.015_625])] {
                for function in &FUNCTIONS {
                    for more in [-1.0, 0.0, 1.0, 2.0] {
                        let narrow = if function.anisotropic {
                            texels_down
                        } else {
                            4.0
                        };
                        let level = narrow.log2() + function.own + function.operand.unwrap_or(more);
                        let level = (level.clamp(0.0, 6.0) + 0.5) as u32;
                        let got = levels_read(
                            name,
                            &device,
                            [&boxes, &loads],
                            function.entry,
                            [64, 7],
                            &[floats(&scale), floats(&[more])],
                        );
                        assert_eq!(
                            got,
                            Some(vec![red(level); 64]),
                            "{name}: {}, {texels_down} texels a pixel down, an operand of {more}: \
                             level {level}",
                            function.entry
                        );
                    }
                }
            }
            let limits = device.core().translator.profile().limits();
            let limit = f32::from_bits(limits.max_sampler_lod_bias_bits);
            for scale in [0.125, 0.5] {
                let got = levels_read(
                    name,
                    &device,
                    [&boxes, &ends],
                    "de_biased",
                    [8, 4],
                    &[floats(&[scale])],
                );
                let want = (limit >= 15.5).then(|| vec![red(0); 64]);
                assert_eq!(
                    got, want,
                    "{name}: a bias of -15.5 at {scale}, the limit {limit}"
                );
            }
        });
    }
}
