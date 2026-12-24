//! A texture **buffer**'s views of its own format, and texture buffers made over the same bytes,
//! read through each swizzle that leaves the format's read unchanged, and through one that changes
//! it.
//!
//! Metal applies a texture buffer's swizzle to every read, past its width included, and a view's
//! swizzle replaces its parent's (`texel_swizzles`). A swizzle that leaves the format's read
//! unchanged at every texel takes each channel from itself, or, where the format lacks the channel,
//! from a source that reads the same constant (`metal::format::swizzle_reads_unchanged`): for
//! `R32Sint`, red from red, green and blue each from zero, green or blue, alpha from one or alpha,
//! 18 swizzles; for `RGBA8Sint`, the identity alone. The cases record what Metal reads through
//! each, which the runtime reads through the texture buffer's own buffer view, and last through
//! one that changes the read (`rrr1` of `R32Sint`, `rgb1` of `RGBA8Sint`), which the runtime
//! refuses (`Gap::TextureBufferSwizzle`): the recording states what Metal reads there. Both
//! formats are integers, whose reads are exact on every device.
//!
//! The parent is made as an OpenGL game client's layer makes one: over a buffer, to be read,
//! written and viewed in another format (`ShaderRead | ShaderWrite | PixelFormatView`); its views
//! are of its own format as a texture buffer, its one level and slice. The texture buffers made
//! with a swizzle are made to be read and viewed alone, as Metal refuses a swizzle beside writes.
//!
//! [`TexelFormatViews`] reads views of a texture buffer in **another** format of its texel's bytes: a
//! 32-bit one viewed as two 16-bit channels and as four 8-bit ones, and a four-channel one viewed
//! as one 32-bit channel. Each reads the texel's bytes in the view's own channels.
//!
//! The kernel is the owned fixture `tbv_read_int`: thread `t` reads texel `t` of its
//! `[[texture(0)]]` texture buffer whole, an `int4`, into `out[t]`. The texture buffers hold
//! [`TEXELS`] texels and the grid [`GRID`] threads, so half the reads lie past them, where Metal
//! reads `(0, 0, 0, 0)`, alpha 1 where the format has none, swizzled alike. Each dispatch's buffer
//! holds a fill byte beforehand (`BLANK`).
//!
//! Nothing here can fault a GPU: one compute pass a dispatch, eight threads, no loop and no
//! sampling; the reads past the texture buffer are the texel-buffer containment form, whose
//! results MSL 4.1 defines.

use crate::case::{call, made, Abort, Bindings, Case, Failure, Handle, Input, MetalSource, Side};
use crate::fixture::Fixture;
use crate::recording::ShaderRef;
use crate::texture::TextureRequest;
use crate::transcript::{ByteLayout, Element, Node, Observed, Sites, Value};
use metal2vulkan::metal::{PixelFormat, TextureSwizzle, TextureSwizzleChannels, TextureUsage};

/// The texels of each texture buffer.
pub const TEXELS: u32 = 4;

/// The threads of each grid, one threadgroup: the indices from [`TEXELS`] on read past it.
pub const GRID: u32 = 8;

/// The byte every answer buffer holds before a dispatch.
const BLANK: u8 = 0x5a;

/// The answer's bytes: one four-channel texel a thread.
const OUT_BYTES: usize = GRID as usize * 16;

/// The parent's usage: read, written and viewed in another format.
const PARENT_USAGE: TextureUsage = TextureUsage::SHADER_READ
    .union(TextureUsage::SHADER_WRITE)
    .union(TextureUsage::PIXEL_FORMAT_VIEW);

/// A texture buffer made with a swizzle: read and viewed, never written.
const MADE_USAGE: TextureUsage = TextureUsage::SHADER_READ.union(TextureUsage::PIXEL_FORMAT_VIEW);

/// The fixture whose kernel reads an `int` texture buffer whole.
const FIXTURE: Fixture = Fixture::new("tbv_read_int");

/// One case's format: its texels' bytes, the swizzles that read it unchanged and the one that does
/// not.
pub struct Source {
    pub name: &'static str,
    pub format: PixelFormat,
    pub bytes: Vec<u8>,
    /// Each texel's four channels as Metal reads them unswizzled, each `int` as its bits.
    pub texels: Vec<[u32; 4]>,
    /// Whether the format has alpha: past the texture buffer it reads 0 where it has, 1 where not.
    pub alpha: bool,
    /// The swizzles, each by a name of its channels, that read as the identity.
    pub unchanged: Vec<(String, TextureSwizzleChannels)>,
    /// The swizzle that changes the read, by its name.
    pub changed: (&'static str, TextureSwizzleChannels),
}

/// A swizzle's name: a letter for each channel's source (`0`, `1`, `r`, `g`, `b`, `a`).
pub fn swizzle_name(s: TextureSwizzleChannels) -> String {
    [s.red, s.green, s.blue, s.alpha]
        .map(|source| match source {
            TextureSwizzle::Zero => '0',
            TextureSwizzle::One => '1',
            TextureSwizzle::Red => 'r',
            TextureSwizzle::Green => 'g',
            TextureSwizzle::Blue => 'b',
            _ => 'a',
        })
        .iter()
        .collect()
}

/// The 18 swizzles of a one-channel format that read as the identity, from the channels' own
/// constants rather than from the runtime's rule: red from red, green and blue each from zero,
/// green or blue, alpha from one or alpha.
fn one_channel_unchanged() -> Vec<(String, TextureSwizzleChannels)> {
    use TextureSwizzle::{Alpha, Blue, Green, One, Red, Zero};
    let mut out = Vec::new();
    for green in [Zero, Green, Blue] {
        for blue in [Zero, Green, Blue] {
            for alpha in [One, Alpha] {
                let s = TextureSwizzleChannels::new(Red, green, blue, alpha);
                out.push((swizzle_name(s), s));
            }
        }
    }
    out
}

/// The cases' formats: `R32Sint`, one channel, and `RGBA8Sint`, four.
pub fn sources() -> Vec<Source> {
    use TextureSwizzle::{Blue, Green, One, Red};
    let values = [-7i32, 0x1234_5678, i32::MIN, 1];
    let codes: Vec<i8> = (0..4 * TEXELS)
        .map(|i| i8::from_le_bytes([((37 * i + 5) & 0xff) as u8]))
        .collect();
    vec![
        Source {
            name: "texel-views-r32sint",
            format: PixelFormat::R32Sint,
            bytes: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            texels: (values.iter())
                .map(|&v| [u32::from_le_bytes(v.to_le_bytes()), 0, 0, 1])
                .collect(),
            alpha: false,
            unchanged: one_channel_unchanged(),
            changed: ("rrr1", TextureSwizzleChannels::new(Red, Red, Red, One)),
        },
        Source {
            name: "texel-views-rgba8sint",
            format: PixelFormat::RGBA8Sint,
            bytes: codes.iter().flat_map(|c| c.to_le_bytes()).collect(),
            texels: (codes.as_chunks::<4>().0.iter())
                .map(|c| c.map(|code| u32::from_le_bytes(i32::from(code).to_le_bytes())))
                .collect(),
            alpha: true,
            unchanged: vec![("rgba".to_owned(), TextureSwizzleChannels::DEFAULT)],
            changed: ("rgb1", TextureSwizzleChannels::new(Red, Green, Blue, One)),
        },
    ]
}

impl Source {
    /// The channels Metal reads at `index` through `swizzle`, past the texels too, each `int` as
    /// its bits.
    pub fn read(&self, index: usize, swizzle: TextureSwizzleChannels) -> [u32; 4] {
        let texel = match self.texels.get(index) {
            Some(&texel) => texel,
            None => [0, 0, 0, u32::from(!self.alpha)],
        };
        [swizzle.red, swizzle.green, swizzle.blue, swizzle.alpha].map(|source| {
            match source.as_raw() {
                0 => 0,
                1 => 1,
                raw => texel[(raw - 2) as usize],
            }
        })
    }

    /// The parent texture buffer over `buffer`.
    fn parent(&self, buffer: Handle) -> TextureRequest<'static> {
        self.over(buffer, TextureSwizzleChannels::DEFAULT, PARENT_USAGE)
    }

    /// A texture buffer over `buffer` made with `swizzle` and `usage`.
    fn over(
        &self,
        buffer: Handle,
        swizzle: TextureSwizzleChannels,
        usage: TextureUsage,
    ) -> TextureRequest<'static> {
        TextureRequest::texel_buffer(
            self.format.as_raw(),
            TEXELS,
            buffer,
            0,
            self.bytes.len() as u64,
        )
        .used(usage)
        .swizzled(swizzle)
    }

    /// A view of `parent`: its own format as a texture buffer, through `swizzle`.
    fn view(&self, parent: Handle, swizzle: TextureSwizzleChannels) -> TextureRequest<'static> {
        view_in(self.format, parent).swizzled(swizzle)
    }
}

/// A view of the texture buffer `parent` in `format`, a texture buffer too.
fn view_in(format: PixelFormat, parent: Handle) -> TextureRequest<'static> {
    TextureRequest::texel_buffer(format.as_raw(), TEXELS, Handle(0), 0, 0)
        .used(PARENT_USAGE)
        .viewing(parent)
}

/// The formats [`TexelFormatViews`] views each of [`sources`]' texture buffers in, by its name.
const OTHER_FORMATS: [&[(&str, PixelFormat)]; 2] = [
    &[
        ("r32sint-as-rg16sint", PixelFormat::RG16Sint),
        ("r32sint-as-rgba8sint", PixelFormat::RGBA8Sint),
    ],
    &[("rgba8sint-as-r32sint", PixelFormat::R32Sint)],
];

/// The views in another format.
pub struct TexelFormatViews;

impl Case for TexelFormatViews {
    fn name(&self) -> &'static str {
        "texel-views-other-formats"
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        FIXTURE.shaders(&[FIXTURE.entry])
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut inputs = FIXTURE.inputs()?;
        inputs.push(Input::bytes("buffer:out", &[BLANK; OUT_BYTES]));
        for (source, formats) in sources().iter().zip(OTHER_FORMATS) {
            let parent = source.parent(Handle(0)).words();
            inputs.push(Input::bytes(format!("texture:{}", source.name), &parent));
            inputs.push(Input::bytes(
                format!("buffer:{}", source.name),
                &source.bytes,
            ));
            for (name, format) in formats {
                let view = view_in(*format, Handle(0)).words();
                inputs.push(Input::bytes(format!("texture:{name}"), &view));
            }
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let library = FIXTURE.library(side, sites, "library")?;
        let pipeline = side.compute_pipeline(library, FIXTURE.entry);
        let pipeline = made(sites, "pipeline", pipeline)?;
        for (source, formats) in sources().iter().zip(OTHER_FORMATS) {
            let at = |site: &str| format!("{}/{site}", source.name);
            let bytes = made(sites, &at("buffer"), side.buffer(&source.bytes))?;
            let parent = side.texture(&source.parent(bytes));
            let parent = made(sites, &at("texture"), parent)?;
            for (name, format) in formats {
                let view = side.texture(&view_in(*format, parent));
                let view = made(sites, &format!("{name}/texture"), view)?;
                read(name, (view, pipeline), side, sites)?;
            }
        }
        Ok(())
    }
}

/// The answers' layout: one row a thread, of its four channels' `int`s.
fn layout() -> ByteLayout {
    ByteLayout {
        row_elements: 4,
        row_pitch: 16,
        rows: GRID,
        ..ByteLayout::buffer(0, OUT_BYTES as u64, Element::I32)
    }
}

/// One format's views and swizzled texture buffers.
pub struct TexelViews {
    at: usize,
}

/// Each format's case.
pub fn all() -> Vec<Box<dyn Case>> {
    (0..sources().len())
        .map(|at| Box::new(TexelViews { at }) as Box<dyn Case>)
        .chain([Box::new(TexelFormatViews) as Box<dyn Case>])
        .collect()
}

impl TexelViews {
    fn source(&self) -> Source {
        sources().swap_remove(self.at)
    }
}

/// One dispatch of `pipeline` reading `texture` into a fresh answer buffer, recorded at `name`'s
/// sites.
fn read(
    name: &str,
    (texture, pipeline): (Handle, Handle),
    side: &mut dyn Side,
    sites: &mut Sites,
) -> Result<(), Abort> {
    let at = |site: &str| format!("{name}/{site}");
    let out = made(sites, &at("buffer/out"), side.buffer(&[BLANK; OUT_BYTES]))?;
    let command_buffer = made(
        sites,
        &at("dispatch"),
        side.dispatch_threads(
            pipeline,
            &Bindings::new(&[texture], &[out]),
            &[],
            [GRID, 1, 1],
            [GRID, 1, 1],
        ),
    )?;
    call(
        sites,
        &at("status"),
        side.wait(command_buffer),
        Clone::clone,
    )?;
    let got = call(
        sites,
        &at("read-back"),
        side.read_buffer(out, 0, OUT_BYTES),
        |_| Value::Absent,
    )?;
    sites.push(Node::leaf(at("read"), Observed::bytes(got, layout())));
    Ok(())
}

impl Case for TexelViews {
    fn name(&self) -> &'static str {
        sources()[self.at].name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        FIXTURE.shaders(&[FIXTURE.entry])
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let source = self.source();
        let mut inputs = FIXTURE.inputs()?;
        inputs.extend([
            Input::bytes("buffer:source", &source.bytes),
            Input::bytes("buffer:out", &[BLANK; OUT_BYTES]),
            Input::bytes("texture:parent", &source.parent(Handle(0)).words()),
        ]);
        let changed = std::iter::once((source.changed.0.to_owned(), source.changed.1));
        for (name, swizzle) in source.unchanged.iter().cloned().chain(changed) {
            let view = source.view(Handle(0), swizzle).words();
            inputs.push(Input::bytes(format!("texture:view/{name}"), &view));
            let over = source.over(Handle(0), swizzle, MADE_USAGE).words();
            inputs.push(Input::bytes(format!("texture:made/{name}"), &over));
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let source = self.source();
        let loaded = FIXTURE.loaded().map_err(|why| Abort {
            at: "library".to_owned(),
            failure: Failure::named("FixtureNotRead", why),
        })?;
        let library = made(sites, "library", side.library(&loaded.source()))?;
        let pipeline = made(
            sites,
            "pipeline",
            side.compute_pipeline(library, loaded.entry),
        )?;
        let bytes = made(sites, "buffer/source", side.buffer(&source.bytes))?;
        let parent = made(sites, "texture/parent", side.texture(&source.parent(bytes)))?;
        read("parent", (parent, pipeline), side, sites)?;
        for (name, swizzle) in &source.unchanged {
            let view = made(
                sites,
                &format!("view/{name}/texture"),
                side.texture(&source.view(parent, *swizzle)),
            )?;
            read(&format!("view/{name}"), (view, pipeline), side, sites)?;
            let over = made(
                sites,
                &format!("made/{name}/texture"),
                side.texture(&source.over(bytes, *swizzle, MADE_USAGE)),
            )?;
            read(&format!("made/{name}"), (over, pipeline), side, sites)?;
        }
        // Last, the swizzle that changes the read: Metal's answer is recorded, the runtime's is
        // its refusal.
        let (name, swizzle) = source.changed;
        let view = made(
            sites,
            &format!("view/{name}/texture"),
            side.texture(&source.view(parent, swizzle)),
        )?;
        read(&format!("view/{name}"), (view, pipeline), side, sites)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every word each committed recording holds is the rule's: a view's or a swizzled texture
    /// buffer's read through a swizzle that reads unchanged is the texture buffer's own, past its
    /// width included, and the changing swizzle's is the swizzle over the texels. A difference is
    /// a finding of the release or the chip, not something to edit away.
    #[test]
    fn every_recorded_word_is_the_swizzle_rule() {
        let mut checked = 0usize;
        let mut differ = Vec::new();
        let mut unrecorded = Vec::new();
        for source in sources() {
            let Ok(recording) = crate::recording::read(source.name) else {
                unrecorded.push(source.name);
                continue;
            };
            let changed = (source.changed.0.to_owned(), source.changed.1);
            let mut reads = vec![("parent".to_owned(), TextureSwizzleChannels::DEFAULT)];
            for (name, swizzle) in source.unchanged.iter().cloned().chain([changed]) {
                reads.push((format!("view/{name}"), swizzle));
            }
            for (name, swizzle) in &source.unchanged {
                reads.push((format!("made/{name}"), *swizzle));
            }
            for (site, swizzle) in reads {
                let site = format!("{site}/read");
                let outcomes = (recording.answers.iter()).flat_map(|answer| &answer.outcomes);
                for outcome in outcomes {
                    let Some(node) = outcome.transcript.root.child(&site) else {
                        continue;
                    };
                    let Value::Bytes(bytes) = &node.observed.value else {
                        continue;
                    };
                    for index in 0..GRID as usize {
                        let wanted = source.read(index, swizzle);
                        for (channel, wanted) in wanted.into_iter().enumerate() {
                            let at = index * 16 + channel * 4;
                            let got =
                                u32::from_le_bytes(bytes[at..at + 4].try_into().expect("a word"));
                            checked += 1;
                            if got != wanted && differ.len() < 24 {
                                differ.push(format!(
                                    "{}/{site} texel {index} channel {channel}: Metal \
                                     {got:#010x}, the rule's {wanted:#010x}",
                                    source.name
                                ));
                            }
                        }
                    }
                }
            }
        }
        assert!(
            differ.is_empty(),
            "{checked} words checked; Metal's recorded words differ from the rule:\n{}",
            differ.join("\n")
        );
        assert!(
            unrecorded.is_empty(),
            "no recording yet for {unrecorded:?}: run `conformance record` on a Mac"
        );
        assert!(checked > 0, "the recordings held no word to check");
    }

    /// The unchanged swizzles read as the identity under the runtime's rule and the changing one
    /// does not, each name is distinct, and the one-channel set is 18.
    #[test]
    fn the_swizzles_are_the_rule_s() {
        use metal2vulkan::metal::format::swizzle_reads_unchanged;
        for source in sources() {
            for (name, swizzle) in &source.unchanged {
                let unchanged = swizzle_reads_unchanged(source.format, *swizzle);
                assert!(unchanged, "{}: {name}", source.name);
                assert_eq!(*name, swizzle_name(*swizzle));
            }
            let (name, changed) = source.changed;
            let unchanged = swizzle_reads_unchanged(source.format, changed);
            assert!(!unchanged, "{}: {name}", source.name);
            let mut names: Vec<&str> = (source.unchanged.iter()).map(|(n, _)| n.as_str()).collect();
            names.push(name);
            names.sort_unstable();
            names.dedup();
            assert_eq!(names.len(), source.unchanged.len() + 1, "{}", source.name);
        }
        assert_eq!(sources()[0].unchanged.len(), 18);
        assert_eq!(sources()[1].unchanged.len(), 1);
    }
}
