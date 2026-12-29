//! Two kernels of one concurrent encoder that hand a place of memory over while both run.
//!
//! `two-kernels-side-by-side`: a kernel reads a place it never writes, tells the other kernel,
//! waits until that one has written the place and told it back, and reads it again. In the row
//! `words` the place is a word of a `coherent(device)` buffer; in `texels` and `read-only-texels` it
//! is a texel of a `memory_coherence_device` texture that the reading kernel declares
//! `access::read_write` and `access::read`. Four times over, the reading kernel dispatched first by
//! turns. Both look at their flags with an atomic or of 0, which writes them, so the place is the
//! only memory a kernel reads and never writes.
//!
//! Metal does not say that two dispatches run at the same time, so no thread waits for the other
//! for more than 65,536 looks at its flag, and a pair that never met is owed nothing: the reader
//! writes 1 for the first reading, whatever happens after it. Where it did see the flag, behind an
//! acquire fence that answers the writer's release, Metal promises the later number ("When the
//! atomic load completes, thread B is guaranteed to see everything thread A wrote to memory", the
//! Metal Shading Language specification, 6.16.1.2; the fences and their `thread_scope_device` are
//! 6.16.3's, and `coherent(device)` 4.8's). The first reading stands before the reader's release and
//! the write behind the writer's acquire, so it is the earlier number.
//!
//! A wrong answer is a 3, the flag seen and the earlier number read again, or a 0, the later number
//! read at first, which is also the word of a thread that did not run: a side that reads the place
//! once for both readings gives one or the other wherever two threads met. The writers' words are 4.
//!
//! # Why this family is safe
//!
//! Twenty-four dispatches of eight threads, whose only loops end after 65,536 turns.

use crate::case::Handle;
use crate::compute_pass::{ComputeStep, Dispatching, SCOPE_BUFFERS, SCOPE_TEXTURES};
use crate::scene::{Bench, Scene};
use crate::texture::{TextureRequest, Upload};
use crate::transcript::Element;
use metal2vulkan::metal::{PixelFormat, TextureUsage};

/// Every case of the family.
pub fn all() -> Vec<Scene> {
    vec![Scene::new("two-kernels-side-by-side", side_by_side)]
}

const FIXTURE: &str = "shader_programs/side_by_side";
/// The threads of each kernel, and the places they share.
const THREADS: u32 = 8;
/// The pairs of dispatches of a row.
const ROUNDS: u32 = 4;
/// What place 0 holds before the writer comes.
const EARLIER: u32 = 1000;

fn side_by_side(b: &mut Bench<'_>) {
    for (name, texels, read, write) in [
        ("words", false, "sbs_read_words", "sbs_write_words"),
        ("texels", true, "sbs_read_texels", "sbs_write_texels"),
        (
            "read-only-texels",
            true,
            "sbs_read_only_texels",
            "sbs_write_texels",
        ),
    ] {
        b.row(name, |b| {
            let read = b.kernel(FIXTURE, read)?;
            let write = b.kernel(FIXTURE, write)?;
            let places: Vec<u32> = (0..THREADS).map(|i| EARLIER + i).collect();
            let bytes: Vec<u8> = places.iter().flat_map(|word| word.to_le_bytes()).collect();
            let mut steps = Vec::new();
            let mut outs = Vec::new();
            let mut set = None;
            for round in 0..ROUNDS {
                steps.push(match texels {
                    false => bound(b.words(&places)?, 0),
                    true => ComputeStep::Texture {
                        texture: b.texture(&TextureRequest {
                            usage: TextureUsage::SHADER_READ | TextureUsage::SHADER_WRITE,
                            uploads: &[Upload::level_0([THREADS, 1], 4 * THREADS, 1, &bytes)],
                            ..TextureRequest::read_2d(PixelFormat::R32Uint.as_raw(), THREADS, 1)
                        })?,
                        index: 0,
                    },
                });
                for index in [1, 2] {
                    steps.push(bound(b.zeroed(4 * THREADS as usize)?, index));
                }
                let out = b.zeroed(8 * THREADS as usize)?;
                steps.push(bound(out, 3));
                outs.push(out);
                let pair = match round % 2 {
                    0 => [read, write],
                    _ => [write, read],
                };
                for kernel in pair {
                    // Set again it would be redundant, as Metal's validation layer says.
                    if set.replace(kernel) != Some(kernel) {
                        steps.push(ComputeStep::Pipeline(kernel));
                    }
                    steps.push(ComputeStep::DispatchThreads {
                        grid: [THREADS, 1, 1],
                        threads: [THREADS, 1, 1],
                    });
                }
                steps.push(ComputeStep::BarrierScope {
                    scope: SCOPE_BUFFERS | SCOPE_TEXTURES,
                });
            }
            b.compute_as(Dispatching::Concurrent, &steps)?;
            for (round, out) in outs.into_iter().enumerate() {
                let words = b.read(out, 8 * THREADS as usize)?;
                b.shows(&format!("pair-{round}"), words, Element::U32, THREADS);
            }
            Ok(())
        });
    }
}

/// `buffer` bound at `index`, from its start.
fn bound(buffer: Handle, index: u32) -> ComputeStep {
    ComputeStep::Buffer {
        buffer,
        offset: 0,
        index,
    }
}
