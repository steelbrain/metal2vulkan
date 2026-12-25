//! What a thread reads of its own writes to a read-write texture behind `texture.fence()`.
//!
//! MSL 6.13.17: the fence "ensures that writes to the texture by a thread become visible to
//! subsequent reads from that texture by the same thread". Each thread of the owned fixture
//! `texture_fence_turns` owns one texel and takes 16 turns at it: in each, the threads of one
//! parity write new channels and fence, the others do neither, and every thread reads its texel
//! back and compares it with its last write. The threads of a group part at the fence, so a fence
//! that needs them all, or that orders nothing, shows. The case holds one word a thread: how many
//! of its 16 reads were wrong, and the first channel of the last.
//!
//! The rows are the four texture types a kernel may read and write (2D, a 2D array, 3D and a texture
//! buffer), each in four formats of `float` texels and three of `uint`. A thread's channels are
//! whole bytes, which each format holds exactly or within a rounding the kernel undoes, so no
//! row depends on a conversion's last bit. A device that has no storage access of a format refuses
//! its row.
//!
//! No row reads a texture through a second texture or a view: the fence names one texture, and
//! Metal states nothing of another's.

use crate::case::{call, made, Abort, Bindings, Case, Input, MetalSource, Side};
use crate::fixture::{Fixture, RUNTIME_TEXT};
use crate::recording::ShaderRef;
use crate::texture::TextureRequest;
use crate::transcript::{ByteLayout, Element, Node, Observed, Sites, Value};
use metal2vulkan::metal::{PixelFormat, TextureType, TextureUsage};

const FIXTURE: &str = "texture_fence_turns";

/// The threads of a row, one a texel.
const TEXELS: usize = 1024;

/// A texture type: the kernels' part of its name, the type, its texels, and a threadgroup's.
struct Shape {
    name: &'static str,
    kind: TextureType,
    grid: [u32; 3],
    group: [u32; 3],
}

const SHAPES: [Shape; 4] = [
    Shape {
        name: "2d",
        kind: TextureType::Type2D,
        grid: [32, 32, 1],
        group: [8, 8, 1],
    },
    Shape {
        name: "2d_array",
        kind: TextureType::Type2DArray,
        grid: [16, 16, 4],
        group: [8, 8, 1],
    },
    Shape {
        name: "3d",
        kind: TextureType::Type3D,
        grid: [16, 8, 8],
        group: [8, 8, 1],
    },
    Shape {
        name: "buffer",
        kind: TextureType::TextureBuffer,
        grid: [1024, 1, 1],
        group: [64, 1, 1],
    },
];

/// A format: the kernels' texel type, a texel's bytes, and the channels it holds.
struct Format {
    pf: PixelFormat,
    texel: &'static str,
    bytes: u32,
    channels: usize,
}

const FORMATS: [Format; 7] = [
    Format {
        pf: PixelFormat::RGBA8Unorm,
        texel: "float",
        bytes: 4,
        channels: 4,
    },
    Format {
        pf: PixelFormat::R32Float,
        texel: "float",
        bytes: 4,
        channels: 1,
    },
    Format {
        pf: PixelFormat::RGBA16Float,
        texel: "float",
        bytes: 8,
        channels: 4,
    },
    Format {
        pf: PixelFormat::RGBA32Float,
        texel: "float",
        bytes: 16,
        channels: 4,
    },
    Format {
        pf: PixelFormat::RGBA8Uint,
        texel: "uint",
        bytes: 4,
        channels: 4,
    },
    Format {
        pf: PixelFormat::R32Uint,
        texel: "uint",
        bytes: 4,
        channels: 1,
    },
    Format {
        pf: PixelFormat::RGBA32Uint,
        texel: "uint",
        bytes: 16,
        channels: 4,
    },
];

impl Format {
    /// Buffer 1: 255 for each channel the format holds.
    fn mask(&self) -> Vec<u8> {
        (0..4)
            .map(|channel| if channel < self.channels { 255u32 } else { 0 })
            .flat_map(u32::to_le_bytes)
            .collect()
    }
}

/// The kernel of a row.
fn kernel(shape: &Shape, format: &Format) -> String {
    format!("fence_{}_{}", shape.name, format.texel)
}

/// Every kernel of the fixture.
const KERNELS: [&str; 8] = [
    "fence_2d_float",
    "fence_2d_uint",
    "fence_2d_array_float",
    "fence_2d_array_uint",
    "fence_3d_float",
    "fence_3d_uint",
    "fence_buffer_float",
    "fence_buffer_uint",
];

pub struct TextureFenceTurns;

impl Case for TextureFenceTurns {
    fn name(&self) -> &'static str {
        "texture-fence-turns"
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let mut shaders = Vec::new();
        for entry in KERNELS {
            let fixture = Fixture {
                name: FIXTURE,
                entry,
            };
            shaders.extend(fixture.shaders(&[entry])?);
        }
        Ok(shaders)
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let mut rows = Vec::new();
        for shape in &SHAPES {
            for format in &FORMATS {
                rows.extend(kernel(shape, format).into_bytes());
                rows.extend(format.pf.as_raw().to_le_bytes());
                rows.extend(shape.grid.iter().flat_map(|n| n.to_le_bytes()));
                rows.extend(shape.group.iter().flat_map(|n| n.to_le_bytes()));
                rows.extend(format.mask());
            }
        }
        Ok(vec![
            Input::bytes(
                "library",
                Fixture::new(FIXTURE).text(RUNTIME_TEXT)?.as_bytes(),
            ),
            Input::bytes("rows", &rows),
        ])
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let library = Fixture::new(FIXTURE).library(side, sites, "library")?;
        let usage = TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE;
        for entry in KERNELS {
            let pipeline = made(
                sites,
                &format!("{entry}/pipeline"),
                side.compute_pipeline(library, entry),
            )?;
            let rows = (SHAPES.iter())
                .flat_map(|shape| FORMATS.iter().map(move |format| (shape, format)))
                .filter(|(shape, format)| kernel(shape, format) == entry);
            for (shape, format) in rows {
                let at = |site: &str| format!("{entry}/{:?}/{site}", format.pf);
                let [width, height, depth] = shape.grid;
                let plain = TextureRequest {
                    texture_type: shape.kind,
                    ..TextureRequest::read_2d(format.pf.as_raw(), width, height).used(usage)
                };
                let request = match shape.kind {
                    TextureType::TextureBuffer => {
                        let row = u64::from(width * format.bytes);
                        let texels = made(
                            sites,
                            &at("buffer/texels"),
                            side.zeroed_buffer(row as usize),
                        )?;
                        TextureRequest::texel_buffer(format.pf.as_raw(), width, texels, 0, row)
                            .used(usage)
                    }
                    TextureType::Type2DArray => TextureRequest {
                        slices: depth,
                        ..plain
                    },
                    TextureType::Type3D => TextureRequest {
                        size: shape.grid,
                        ..plain
                    },
                    _ => plain,
                };
                let texture = made(sites, &at("texture"), side.texture(&request))?;
                let out = made(sites, &at("buffer/out"), side.zeroed_buffer(4 * TEXELS))?;
                let mask = made(sites, &at("buffer/mask"), side.buffer(&format.mask()))?;
                let command_buffer = made(
                    sites,
                    &at("dispatch"),
                    side.dispatch_threads(
                        pipeline,
                        &Bindings::new(&[texture], &[out, mask]),
                        &[],
                        shape.grid,
                        shape.group,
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
                    side.read_buffer(out, 0, 4 * TEXELS),
                    |_| Value::Absent,
                )?;
                sites.push(Node::leaf(
                    at("threads"),
                    Observed::bytes(
                        words,
                        ByteLayout::buffer(0, 4 * TEXELS as u64, Element::U32),
                    ),
                ));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The first channel thread `at` holds at the end: its write in the last turn its parity takes.
    fn held(at: u32) -> u32 {
        let k = if at & 1 == 0 { 15 } else { 14 };
        (at * 37 + k * 101 + 1) & 255
    }

    /// Metal answers every read of every row with the thread's last write, and the rows are every
    /// texture type in every format.
    #[test]
    fn metal_reads_every_thread_s_own_write() {
        let recording = crate::recording::read("texture-fence-turns").expect("the recording");
        let root = &recording.answers[0].outcomes[0].transcript.root;
        let mut rows = 0;
        for shape in &SHAPES {
            assert_eq!(
                shape.grid.iter().product::<u32>() as usize,
                TEXELS,
                "{}",
                shape.name
            );
            for format in &FORMATS {
                let entry = kernel(shape, format);
                assert!(KERNELS.contains(&entry.as_str()), "{entry}");
                let name = format!("{entry}/{:?}/threads", format.pf);
                let node = (root.child(&name)).unwrap_or_else(|| panic!("no site {name}"));
                let Value::Bytes(bytes) = &node.observed.value else {
                    panic!("{name} holds no bytes");
                };
                assert_eq!(bytes.len(), 4 * TEXELS, "{name}");
                for (at, word) in (0..).zip(bytes.chunks_exact(4)) {
                    let word = u32::from_le_bytes(word.try_into().expect("four bytes"));
                    assert_eq!(word, held(at), "{name}: thread {at}");
                }
                rows += 1;
            }
        }
        assert_eq!(rows, 28);
    }
}
