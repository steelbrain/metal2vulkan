//! What integer writes store in textures whose channels are narrower than the written ones: a
//! kernel's writes through a texture slot and through an argument buffer, one case each, a site a
//! format. A fragment function's colour outputs of the same words are
//! [`super::integer_color_outputs`]'s.
//!
//! The Metal shading language says a texture write saturates for 8- and 16-bit integer channels
//! (4.1, table 8.8), and does not list `RGB10A2Uint`. Vulkan states no saturation for a value past
//! a channel's range, so a device may keep its low bits instead.
//!
//! The owned fixture `integer_channel_writes` writes buffer 0's element at the thread's column, a
//! `uint4` for an unsigned format and an `int4` for a signed one: `icw_uint` and `icw_int` to the
//! texture at slot 0, `icw_held_uint` and `icw_held_int` to the one an argument buffer at buffer 1
//! holds.
//!
//! A texture is 32 texels of one row. Texel `i`'s channel `c` is written [`WORDS`]' word
//! `i + 8 c`, wrapping, so each channel takes every word and no two channels of a texel the same.
//! Every texel holds [`FILL`] before the dispatch, so one the kernel did not reach is recorded.
//!
//! Nothing here can fault a GPU: one compute pass a format, one thread a texel inside it.

use crate::case::{
    call, made, Abort, ArgumentSlot, Bindings, Case, Failure, Handle, Input, MetalSource, Side,
    TextureRole, TextureSpec,
};
use crate::recording::ShaderRef;
use crate::transcript::{Aspect, ByteLayout, Element, Gaps, Node, Observed, Region, Sites, Value};
use metal2vulkan::metal::PixelFormat;

use super::extended_range_targets::{fixture, fixture_inputs, not_read, shader_refs};

/// The fixture of the family's functions.
pub(super) const FIXTURE: &str = "integer_channel_writes";

/// The words the functions write, read as `uint` or as `int`: on both sides of each channel width's
/// ends, 8, 10 and 16 bits, signed and unsigned.
const WORDS: [u32; 32] = [
    0,
    1,
    3,
    4,
    5,
    126,
    127,
    128,
    129,
    254,
    255,
    256,
    300,
    1022,
    1023,
    1024,
    32_767,
    32_768,
    65_534,
    65_535,
    65_536,
    70_000,
    0x7fff_ffff,
    0x8000_0000,
    0x8000_0001,
    0xffff_7fff, // -32769
    0xffff_8000, // -32768
    0xffff_ff00, // -256
    0xffff_ff7f, // -129
    0xffff_ff80, // -128
    0xffff_ff81, // -127
    0xffff_ffff, // -1
];

/// The texels of a texture's one row.
pub(super) const WIDTH: u32 = WORDS.len() as u32;

/// The byte every texel holds before the write.
const FILL: u8 = 0xab;

/// The word written to channel `channel` of texel `texel`.
fn word(texel: usize, channel: usize) -> u32 {
    WORDS[(texel + 8 * channel) % WORDS.len()]
}

/// Buffer 0's bytes: four words a texel.
pub(super) fn value_bytes() -> Vec<u8> {
    (0..WORDS.len())
        .flat_map(|texel| (0..4).map(move |channel| word(texel, channel)))
        .flat_map(u32::to_le_bytes)
        .collect()
}

/// A format of the family: its sites' name, and its channels.
pub(super) struct Format {
    pub(super) name: &'static str,
    pub(super) format: PixelFormat,
    /// The functions write `int4`, else `uint4`.
    pub(super) signed: bool,
    /// What a texel is read as, and how many of them it holds.
    pub(super) element: Element,
    pub(super) elements: u32,
}

pub(super) const fn format(
    name: &'static str,
    format: PixelFormat,
    signed: bool,
    element: Element,
    elements: u32,
) -> Format {
    Format {
        name,
        format,
        signed,
        element,
        elements,
    }
}

/// The formats each form of write stores to.
pub(super) const NARROW: [Format; 6] = [
    format("r8u", PixelFormat::R8Uint, false, Element::U8, 1),
    format("r8i", PixelFormat::R8Sint, true, Element::I8, 1),
    format("rgba8u", PixelFormat::RGBA8Uint, false, Element::U8, 4),
    format("r16u", PixelFormat::R16Uint, false, Element::U16, 1),
    format("rg16i", PixelFormat::RG16Sint, true, Element::I16, 2),
    format("rgb10a2u", PixelFormat::RGB10A2Uint, false, Element::U32, 1),
];

impl Format {
    /// The bytes of a texel.
    pub(super) fn texel_bytes(&self) -> u32 {
        self.element.size() * self.elements
    }

    /// The bytes of a texture's row.
    pub(super) fn pitch(&self) -> u32 {
        WIDTH * self.texel_bytes()
    }

    /// The layout the stored texels are compared under: a row a texel, so the element a diff names
    /// is the texel and the channel in it.
    pub(super) fn layout(&self) -> ByteLayout {
        ByteLayout {
            region: Region::Texture {
                level: 0,
                slice: 0,
                aspect: Aspect::Color,
                sample: 0,
                origin: [0, 0, 0],
                size: [WIDTH, 1, 1],
            },
            element: self.element,
            row_offset: 0,
            row_elements: self.elements,
            row_pitch: self.texel_bytes(),
            rows: WIDTH,
            image_pitch: self.pitch(),
            images: 1,
            gaps: Gaps::Ignored,
        }
    }
}

/// A case: every format written through the slot, or through the argument buffer (`held`).
pub struct IntegerStorageWrites {
    name: &'static str,
    held: bool,
}

/// Both forms.
pub fn all() -> Vec<IntegerStorageWrites> {
    let case = |name, held| IntegerStorageWrites { name, held };
    vec![
        case("integer-storage-writes-slot", false),
        case("integer-storage-writes-held", true),
    ]
}

impl IntegerStorageWrites {
    /// The kernels that write unsigned and signed formats.
    fn kernels(&self) -> [&'static str; 2] {
        match self.held {
            false => ["icw_uint", "icw_int"],
            true => ["icw_held_uint", "icw_held_int"],
        }
    }
}

impl Case for IntegerStorageWrites {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        shader_refs(FIXTURE, &self.kernels())
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = fixture_inputs("kernels", FIXTURE)?;
        inputs.push(Input::bytes("held", &[u8::from(self.held)]));
        inputs.push(Input::bytes("buffer:0", &value_bytes()));
        inputs.push(Input::bytes("texture:fill", &[FILL]));
        for format in &NARROW {
            inputs.push(Input::bytes(
                format!("format:{}", format.name),
                &format.format.as_raw().to_le_bytes(),
            ));
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let loaded = fixture(FIXTURE, self.kernels()[0])
            .loaded()
            .map_err(|why| not_read("library", why))?;
        let library = made(sites, "library", side.library(&loaded.source()))?;
        let values = made(sites, "buffer/0", side.buffer(&value_bytes()))?;
        let mut stored = Node::branch("stored", Vec::new());
        for format in &NARROW {
            let at = |what: &str| format!("{what}/{}", format.name);
            let kernel = self.kernels()[usize::from(format.signed)];
            let pipeline = made(
                sites,
                &at("pipeline"),
                side.compute_pipeline(library, kernel),
            )?;
            let pitch = format.pitch();
            let spec = TextureSpec::new(format.format, [WIDTH, 1], pitch, TextureRole::Write);
            let texture = made(
                sites,
                &at("texture"),
                side.texture_2d_in_role(&spec, &vec![FILL; pitch as usize]),
            )?;
            let (textures, buffers): (Vec<Handle>, Vec<Handle>) = match self.held {
                true => {
                    let held = made(
                        sites,
                        &at("argument-buffer"),
                        side.argument_buffer(&[ArgumentSlot::Texture(texture)]),
                    )?;
                    (Vec::new(), vec![values, held])
                }
                false => (vec![texture], vec![values]),
            };
            let command_buffer = made(
                sites,
                &at("dispatch"),
                side.dispatch_threads(
                    pipeline,
                    &Bindings::new(&textures, &buffers),
                    &[],
                    [WIDTH, 1, 1],
                    [WIDTH, 1, 1],
                ),
            )?;
            let status = call(
                sites,
                &at("status"),
                side.wait(command_buffer),
                Clone::clone,
            )?;
            if status != Value::unit_variant("Completed") {
                return Err(Abort {
                    at: at("status"),
                    failure: Failure::named("CommandBufferStatus", crate::diff::print(&status)),
                });
            }
            let texels = call(
                sites,
                &at("read-back"),
                side.read_texture(texture, [WIDTH, 1], pitch),
                |_| Value::Absent,
            )?;
            stored = stored.with(Node::leaf(
                format.name,
                Observed::bytes(texels, format.layout()),
            ));
        }
        sites.push(stored);
        Ok(())
    }
}
