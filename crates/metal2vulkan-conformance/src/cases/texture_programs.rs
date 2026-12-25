//! Textures that share memory with something else, and the copies and views that reach them.
//!
//! Every case is one copy-and-fill program ([`crate::work`]): textures are written by blits or by
//! the host, and every texel the program could have changed is read back, the ones it must not
//! change included. Every read-back buffer holds one fixed byte past the texels, so a copy that
//! ran long shows. Each case holds several behaviours of one kind.
//!
//! - `texture-heap-neighbours`: colour, depth, stencil, a mip chain and an array, each placed in one
//!   Private heap at the first offset the size query gives after the one before it
//!   ([`Resource::PackedHeap`]). Each is written whole and every texel of every one read back, so
//!   a texture whose memory reaches past its queried size shows in its neighbour.
//! - `texture-heap-shared`: the same placement in a Shared heap, where the host's `replaceRegion:`
//!   and `getBytes:` and the GPU's copies reach the same texels.
//! - `texture-heap-older-read-first`: two textures over the same bytes of a heap. The older one
//!   keeps its texels until the newer one is written, though the newer one is made before the read;
//!   the newer one then takes its own writes, and the older one its next.
//! - `texture-heap-written-by-two-queues`: a command buffer clears one of two textures over the
//!   same bytes of a heap, signals an event and waits for its next value; another queue's clears
//!   the other in between; and the first goes on. The texture written last keeps its texels,
//!   whichever of the two each queue cleared: around a part the next command buffer writes, and
//!   around a part written after the wait of the texture the other queue cleared.
//! - `texture-heap-host-written`: a texture of a Shared heap whose bytes another texture was
//!   written over takes the host's `replaceRegion:`, and the GPU's next write of a part of it keeps
//!   the host's other texels.
//! - `texture-heap-memoryless`: Memoryless textures made in a placement heap at its start, inside
//!   it and past its end: each is made, and the heap's other texture keeps its texels.
//! - `texture-over-buffer-shared`, `-managed`, `-private`: two textures over one range of a buffer
//!   at two pitches, 256 bytes and 64. Each sees what the other, a fill of the buffer and a copy
//!   into it wrote, and the buffer holds what the textures wrote. Of the Shared and the Private
//!   buffer the steps are encoders of one command buffer. Of the Managed one each is a command
//!   buffer of its own, waited for; `texture-uses-managed-in-turn` asks the same of commands of one.
//!   The Managed case ends with `synchronizeResource:` of the
//!   **texture**, after which the host reads the texels in the buffer's contents.
//! - `texture-host-writes-between`: `replaceRegion:` of a part of a Shared and of a Managed texture
//!   between two GPU writes of other parts keeps both.
//! - `texture-host-one-row`: one row handed to `replaceRegion:` and taken by `getBytes:` at a
//!   `bytesPerRow` of 0, of two 1D textures, of a row of a 2D texture and of one over a buffer, each
//!   Shared and Managed: the texels arrive and come back, and the rows beside them stay.
//! - `texture-copies-texture-buffer`: copies between a texture buffer, over a buffer and in a heap,
//!   and a buffer, a 2D texture and another texture buffer, both ways.
//! - `texture-copies-multisample`: `copyFromTexture:` between two 4-sample textures: a region of one
//!   slice into another, a stencil's, and into a view of some of the slices.
//! - `texture-copies-across-types`: a 3D texture's image, a slice of a 2D array and a face of a cube
//!   array copied into one another, and one slice of a 1D array into another.
//! - `texture-views-by-copy`: what a copy reads and writes through a view of the texture's sRGB
//!   sibling and an `A8Unorm` view of an `R8Unorm` texture, both made without `PixelFormatView`, of
//!   one slice of a 1D array as a 1D texture, and of a cube array's second cube as a cube and some
//!   of its faces as a 2D array.
//!
//! # Why every case here is safe
//!
//! Every command is a blit, a clear or a dispatch of the committed per-sample read-back, every
//! region lies inside its level (`every_region_lies_inside_its_texture`), there is no loop, every
//! wait is bounded, and nothing allocates more than a few mebibytes. Where two textures lie over the
//! same bytes, neither is read after the other was written until it is written whole again: Metal
//! states nothing about what it would hold.

use crate::case::{made, Abort, Case, Failure, Input, MetalSource, Side};
use crate::cases::compressed_moves::fingerprint;
use crate::fixture::{Fixture, METAL_TEXT, RUNTIME_TEXT};
use crate::recording::ShaderRef;
use crate::transcript::{ByteLayout, Element, Node, Observed, Sites, Value};
use crate::work::{Clear, Plane, Rect, Resource, Step, Storage, TextureKind, TextureSpec, Work};
use metal2vulkan::metal::{PixelFormat, TextureUsage};

/// The byte a read-back buffer holds where no copy may write.
const GUARD: u8 = 0x7e;

/// The guard bytes after each read-back's texels.
const TAIL: u64 = 16;

/// The committed kernels that read a multisample texture's samples.
const KERNELS: &str = "rt6_samples";

/// The kernel that reads the four bytes of a colour sample, through an `RGBA8Uint` view.
const COLOR_SAMPLES: &str = "rt6_read_bytes4";

/// The kernel that reads a stencil sample.
const STENCIL_SAMPLES: &str = "rt6_read_stencil";

const RGBA8: u32 = PixelFormat::RGBA8Unorm.as_raw();
const RGBA8_SRGB: u32 = PixelFormat::RGBA8UnormSRGB.as_raw();
const RGBA8_UINT: u32 = PixelFormat::RGBA8Uint.as_raw();
const R8: u32 = PixelFormat::R8Unorm.as_raw();
const A8: u32 = PixelFormat::A8Unorm.as_raw();
const R16: u32 = PixelFormat::R16Uint.as_raw();
const DEPTH16: u32 = PixelFormat::Depth16Unorm.as_raw();
const STENCIL8: u32 = PixelFormat::Stencil8.as_raw();

/// `length` bytes that count up from `seed` with a period no power of two divides, so that a texel
/// at the wrong place holds the wrong value.
fn counting(seed: u8, length: u64) -> Vec<u8> {
    (0..length)
        .map(|at| ((at * 7 + u64::from(seed)) % 251) as u8)
        .collect()
}

/// Texels of one level of one slice of a texture: where a copy reads or writes.
#[derive(Clone, Copy)]
struct Part {
    texture: usize,
    slice: u64,
    level: u64,
    origin: [u64; 3],
    size: [u64; 3],
    /// The bytes of one texel.
    texel: u64,
}

impl Part {
    /// `width` by `height` texels from the origin of level 0 of slice 0, `texel` bytes each.
    const fn new(texture: usize, width: u64, height: u64, texel: u64) -> Self {
        Self {
            texture,
            slice: 0,
            level: 0,
            origin: [0; 3],
            size: [width, height, 1],
            texel,
        }
    }

    const fn slice(mut self, slice: u64) -> Self {
        self.slice = slice;
        self
    }

    const fn level(mut self, level: u64) -> Self {
        self.level = level;
        self
    }

    const fn at(mut self, x: u64, y: u64) -> Self {
        self.origin[0] = x;
        self.origin[1] = y;
        self
    }

    /// The same texels of the image `z` of a 3D texture.
    const fn image(mut self, z: u64) -> Self {
        self.origin[2] = z;
        self
    }

    /// `depth` images in place of one.
    const fn deep(mut self, depth: u64) -> Self {
        self.size[2] = depth;
        self
    }

    fn row(&self) -> u64 {
        self.size[0] * self.texel
    }

    fn bytes(&self) -> u64 {
        self.row() * self.size[1] * self.size[2]
    }

    /// `destinationBytesPerImage:`, which Metal takes as 0 where one image is copied.
    fn per_image(&self) -> u64 {
        match self.size[2] {
            1 => 0,
            _ => self.row() * self.size[1],
        }
    }

    fn rect(&self) -> Rect {
        Rect::new_3d(self.origin, self.size)
    }
}

/// A program as a case builds it, with the name of each read it asks for.
struct Program {
    work: Work,
    names: Vec<String>,
    /// The read-backs of the open command buffer: each one's name, buffer and length.
    taken: Vec<(String, usize, usize)>,
}

impl Program {
    fn new() -> Self {
        let mut work = Work::new();
        work.kernels = Some(KERNELS);
        Self {
            work,
            names: Vec::new(),
            taken: Vec::new(),
        }
    }

    fn texture(&mut self, spec: TextureSpec) -> usize {
        self.work.add(Resource::Texture { spec })
    }

    /// A blit's write of texels counting from `seed`.
    fn put(&mut self, part: Part, seed: u8) {
        let buffer = self.work.buffer(counting(seed, part.bytes()));
        self.work.step(Step::CopyBufferToTexture {
            buffer,
            offset: 0,
            bytes_per_row: part.row(),
            bytes_per_image: part.per_image(),
            size: part.size,
            texture: part.texture,
            slice: part.slice,
            level: part.level,
            origin: part.origin,
            plane: Plane::Whole,
        });
    }

    /// A render pass that clears an `RGBA8Unorm` texture to the little-endian bytes of `texel`.
    fn clear(&mut self, texture: usize, texel: u32) {
        self.work.step(Step::ClearPass {
            texture,
            slice: 0,
            clear: Clear::Color(texel.to_le_bytes().map(|code| f64::from(code) / 255.0)),
        });
    }

    /// The host's write of texels counting from `seed`.
    fn replace(&mut self, part: Part, seed: u8) {
        self.replace_at(part, seed, part.row());
    }

    /// The same, its rows `bytes_per_row` apart as the call states them.
    fn replace_at(&mut self, part: Part, seed: u8, bytes_per_row: u64) {
        self.work.step(Step::ReplaceRegion {
            texture: part.texture,
            level: part.level,
            slice: part.slice,
            region: part.rect(),
            bytes: counting(seed, part.bytes()),
            rows: part.size[1],
            bytes_per_row,
            bytes_per_image: 0,
        });
    }

    /// A blit's read of `part`, answered as the site `name` once its command buffer completes.
    fn take(&mut self, name: impl Into<String>, part: Part) {
        let length = (part.bytes() + TAIL) as usize;
        let buffer = self.work.buffer(vec![GUARD; length]);
        self.work.step(Step::CopyTextureToBuffer {
            texture: part.texture,
            slice: part.slice,
            level: part.level,
            origin: part.origin,
            size: part.size,
            buffer,
            offset: 0,
            bytes_per_row: part.row(),
            bytes_per_image: part.per_image(),
            plane: Plane::Whole,
        });
        self.taken.push((name.into(), buffer, length));
    }

    /// A blit's read of a buffer's first `length` bytes, answered as [`Program::take`]'s is.
    fn take_buffer(&mut self, name: impl Into<String>, from: usize, length: u64) {
        let into = self.work.buffer(vec![GUARD; (length + TAIL) as usize]);
        self.work.step(Step::CopyBufferToBuffer {
            from,
            from_offset: 0,
            to: into,
            to_offset: 0,
            length,
        });
        self.taken
            .push((name.into(), into, (length + TAIL) as usize));
    }

    /// The host's read of `part`, of a texture it reaches.
    fn get(&mut self, name: impl Into<String>, part: Part) {
        self.get_at(name, part, part.row());
    }

    /// The same, its rows `bytes_per_row` apart as the call states them.
    fn get_at(&mut self, name: impl Into<String>, part: Part, bytes_per_row: u64) {
        self.work.step(Step::GetBytes {
            texture: part.texture,
            level: part.level,
            slice: part.slice,
            region: part.rect(),
            bytes_per_row,
            bytes_per_image: 0,
            length: (part.bytes() + TAIL) as usize,
            before: GUARD,
        });
        self.names.push(name.into());
    }

    /// The host's read of a buffer's first `length` bytes.
    fn read(&mut self, name: impl Into<String>, buffer: usize, length: usize) {
        self.work.step(Step::ReadBuffer {
            buffer,
            offset: 0,
            length,
        });
        self.names.push(name.into());
    }

    /// `copyFromTexture:` of the texels of `from` to the origin of `to`.
    fn copy(&mut self, from: Part, to: Part) {
        self.work.step(Step::CopyTextureToTexture {
            from: from.texture,
            from_slice: from.slice,
            from_level: from.level,
            from_origin: from.origin,
            size: from.size,
            to: to.texture,
            to_slice: to.slice,
            to_level: to.level,
            to_origin: to.origin,
        });
    }

    /// End the encoder, so that what follows it runs in the next.
    fn end(&mut self) {
        self.work.step(Step::EndEncoder);
    }

    /// End the encoder and hand `fence` from it to the next, as a heap's resources, whose hazards
    /// Metal does not track, need between two uses of the same bytes.
    fn fenced(&mut self, fence: usize) {
        self.work.step(Step::UpdateFence { fence });
        self.end();
        self.work.step(Step::WaitForFence { fence });
    }

    /// Commit, wait, and answer the command buffer's read-backs.
    fn commit(&mut self) {
        self.work.step(Step::Commit);
        for (name, buffer, length) in self.taken.drain(..) {
            self.work.step(Step::ReadBuffer {
                buffer,
                offset: 0,
                length,
            });
            self.names.push(name);
        }
    }
}

/// The textures of `texture-heap-neighbours`. The depth texture and the mip chain are wide enough
/// that a device may keep state beside their texels.
static NEIGHBOURS: [TextureSpec; 6] = [
    TextureSpec::texture_2d(RGBA8, 7, 5),
    TextureSpec::texture_2d(DEPTH16, 32, 32).used(TARGET),
    TextureSpec::texture_2d(RGBA8, 32, 32)
        .used(TARGET)
        .levels(3),
    TextureSpec::texture_2d(STENCIL8, 32, 32).used(TARGET),
    TextureSpec::texture_2d(R16, 9, 6).array(3),
    TextureSpec::texture_2d(RGBA8, 5, 3),
];

/// `ShaderRead | RenderTarget`.
const TARGET: u32 = TextureUsage::SHADER_READ.as_raw() | TextureUsage::RENDER_TARGET.as_raw();

/// Every level of every slice of `spec`, as the texture resource `texture`, `texel` bytes a texel.
fn every_part(texture: usize, spec: &TextureSpec, texel: u64) -> Vec<Part> {
    let mut parts = Vec::new();
    for slice in 0..spec.faces() {
        for level in 0..spec.levels {
            let (width, height) = ((spec.width >> level).max(1), (spec.height >> level).max(1));
            parts.push(
                Part::new(texture, width, height, texel)
                    .slice(slice)
                    .level(level),
            );
        }
    }
    parts
}

/// The bytes of one texel of the formats the packed heaps hold.
fn texel_of(format: u32) -> u64 {
    match format {
        STENCIL8 => 1,
        DEPTH16 | R16 => 2,
        _ => 4,
    }
}

/// The textures of `specs` packed in one heap of `storage`, by their resource.
fn packed_heap(p: &mut Program, specs: &'static [TextureSpec], storage: Storage) -> Vec<usize> {
    let heap = p.work.add(Resource::PackedHeap { specs, storage });
    (0..specs.len())
        .map(|at| p.work.add(Resource::PackedTexture { heap, specs, at }))
        .collect()
}

fn heap_neighbours() -> Program {
    let mut p = Program::new();
    let placed = packed_heap(&mut p, &NEIGHBOURS, Storage::Private);
    let parts: Vec<(usize, Part)> = (placed.iter().zip(&NEIGHBOURS).enumerate())
        .flat_map(|(at, (&texture, spec))| {
            every_part(texture, spec, texel_of(spec.format))
                .into_iter()
                .map(move |part| (at, part))
        })
        .collect();
    // Forward, then the odd ones again, so that each texture has a neighbour written after it on
    // both sides.
    for again in [false, true] {
        for (seed, (at, part)) in parts.iter().enumerate() {
            if !again || at % 2 == 1 {
                p.put(*part, seed as u8 * 11 + u8::from(again));
            }
        }
        p.commit();
    }
    for (at, part) in &parts {
        p.take(
            format!("texture-{at}/slice-{}/level-{}", part.slice, part.level),
            *part,
        );
    }
    p.commit();
    p
}

/// The textures of `texture-heap-shared`.
static SHARED: [TextureSpec; 3] = [
    TextureSpec::texture_2d(RGBA8, 16, 8).shared(),
    TextureSpec::texture_2d(R16, 9, 6).array(2).shared(),
    TextureSpec::texture_2d(RGBA8, 16, 8).shared(),
];

fn heap_shared() -> Program {
    let mut p = Program::new();
    let placed = packed_heap(&mut p, &SHARED, Storage::Shared);
    let first = Part::new(placed[0], 16, 8, 4);
    let array = Part::new(placed[1], 9, 6, 2);
    let last = Part::new(placed[2], 16, 8, 4);
    p.replace(first, 3);
    p.replace(array.slice(1), 5);
    p.get("host-written", first);
    p.put(array, 9);
    p.copy(first, last);
    p.commit();
    p.replace(Part::new(placed[0], 5, 3, 4).at(4, 2), 17);
    p.get("gpu-copied", last);
    p.get("gpu-written/slice-0", array);
    p.get("host-written/slice-1", array.slice(1));
    p.take("host-rewritten", first);
    p.commit();
    p
}

/// The texture the two textures over one place of a heap are each made as.
const ALIASED: TextureSpec = TextureSpec::texture_2d(RGBA8, 32, 16);

fn heap_older_read_first() -> Program {
    let spec = ALIASED.used(TARGET);
    let mut p = Program::new();
    let heap = p.work.add(Resource::HeapForTexture {
        spec,
        storage: Storage::Private,
    });
    let placed = Resource::HeapTexture {
        heap,
        spec,
        offset: 0,
    };
    let older = p.work.add(placed.clone());
    let newer = p.work.add(placed);
    let fence = p.work.add(Resource::Fence);
    let (old, new) = (Part::new(older, 32, 16, 4), Part::new(newer, 32, 16, 4));
    p.work.step(Step::Release { resource: newer });
    p.put(old, 3);
    p.commit();
    p.work.step(Step::Make { resource: newer });
    p.take("older-before", old);
    p.fenced(fence);
    p.put(new, 101);
    p.fenced(fence);
    p.take("newer", new);
    p.fenced(fence);
    p.put(old, 57);
    p.fenced(fence);
    p.take("older-again", old);
    p.commit();
    p.take("older-later", old);
    p.commit();
    p
}

/// Two textures over one place of a heap that render passes clear, large enough that a device keeps
/// what a pass writes compressed: a write that forgets the texels before it shows.
const CLEARED: TextureSpec = TextureSpec::texture_2d(RGBA8, 512, 512).used(TARGET);

fn heap_written_by_two_queues() -> Program {
    let spec = CLEARED;
    let mut p = Program::new();
    let heap = p.work.add(Resource::HeapForTexture {
        spec,
        storage: Storage::Private,
    });
    let placed = Resource::HeapTexture {
        heap,
        spec,
        offset: 0,
    };
    let kept = p.work.add(placed.clone());
    let other = p.work.add(placed);
    let event = p.work.add(Resource::SharedEvent);
    // The part a copy writes, and the texels read back, the last 16 of the part each way and 16
    // past it.
    let part = Part::new(kept, 64, 64, 4);
    let around = Part::new(kept, 32, 32, 4).at(48, 48);
    // The first clear, then on the other queue the second, and the first command buffer goes on.
    let between = |p: &mut Program, value, first: (usize, u32), second: (usize, u32)| {
        p.clear(first.0, first.1);
        p.work.step(Step::SignalEvent { event, value });
        let next = value + 1;
        p.work.step(Step::WaitEvent { event, value: next });
        move |p: &mut Program| {
            p.work.step(Step::OtherQueue);
            p.work.step(Step::WaitEvent { event, value });
            p.clear(second.0, second.1);
            p.work.step(Step::SignalEvent { event, value: next });
            p.commit();
        }
    };
    let on_the_other_queue = between(&mut p, 1, (kept, 0x4030_2010), (other, 0x8070_6050));
    p.clear(kept, 0xc0b0_a090);
    on_the_other_queue(&mut p);
    p.put(part, 130);
    p.commit();
    p.take("written-around-the-other", around);
    p.commit();
    let on_the_other_queue = between(&mut p, 3, (other, 0x1121_3141), (kept, 0x5161_7181));
    p.put(part, 77);
    on_the_other_queue(&mut p);
    p.take("written-between-and-after", around);
    p.commit();
    p
}

fn heap_host_written() -> Program {
    let spec = ALIASED.shared();
    let mut p = Program::new();
    let heap = p.work.add(Resource::HeapForTexture {
        spec,
        storage: Storage::Shared,
    });
    let placed = Resource::HeapTexture {
        heap,
        spec,
        offset: 0,
    };
    let kept = p.work.add(placed.clone());
    let other = p.work.add(placed);
    let whole = Part::new(kept, 32, 16, 4);
    p.put(whole, 3);
    p.commit();
    p.put(Part::new(other, 32, 16, 4), 41);
    p.commit();
    p.replace(whole, 77);
    p.put(Part::new(kept, 9, 5, 4).at(6, 4), 130);
    p.commit();
    p.take("copied", whole);
    p.commit();
    p.get("read", whole);
    p
}

fn heap_memoryless() -> Program {
    /// The heap's bytes, past every device's size of its one texture.
    const HEAP: u64 = 1 << 20;
    let mut p = Program::new();
    let heap = p.work.add(Resource::Heap {
        size: HEAP,
        storage: Storage::Private,
    });
    let spec = TextureSpec::texture_2d(RGBA8, 16, 8);
    let kept = p.work.add(Resource::HeapTexture {
        heap,
        spec,
        offset: 0,
    });
    for offset in [0, HEAP / 2, HEAP] {
        p.work.add(Resource::HeapTexture {
            heap,
            spec: spec
                .used(TextureUsage::RENDER_TARGET.as_raw())
                .stored(Storage::Memoryless),
            offset,
        });
    }
    let whole = Part::new(kept, 16, 8, 4);
    p.put(whole, 3);
    p.take("beside-memoryless", whole);
    p.commit();
    p
}

/// The bytes of the buffer the two textures lie over, and its rows for each: 8 rows of 16 texels 256
/// bytes apart, and 32 rows of 16 texels 64 bytes apart.
const OVER: u64 = 2048;
const WIDE_PITCH: u64 = 256;
const TIGHT_PITCH: u64 = 64;

fn over_buffer(storage: Storage) -> Program {
    let mut p = Program::new();
    // `texture-uses-managed-in-turn` has a Managed buffer's steps in one command buffer.
    let end = |p: &mut Program| match storage {
        Storage::Managed => p.commit(),
        _ => p.end(),
    };
    let buffer = p.work.unwritten(OVER, storage);
    let over = |p: &mut Program, height, bytes_per_row| {
        p.work.add(Resource::TextureOverBuffer {
            buffer,
            spec: TextureSpec::texture_2d(RGBA8, 16, height).stored(storage),
            offset: 0,
            bytes_per_row,
        })
    };
    let wide = over(&mut p, 8, WIDE_PITCH);
    let tight = over(&mut p, 32, TIGHT_PITCH);
    let source = p.work.buffer(counting(3, OVER));
    let (wides, tights) = (Part::new(wide, 16, 8, 4), Part::new(tight, 16, 32, 4));
    let both = |p: &mut Program, when: &str| {
        p.take(format!("{when}/pitch-256"), wides);
        p.take(format!("{when}/pitch-64"), tights);
        end(p);
    };
    p.work.step(Step::CopyBufferToBuffer {
        from: source,
        from_offset: 0,
        to: buffer,
        to_offset: 0,
        length: OVER,
    });
    end(&mut p);
    both(&mut p, "copied");
    p.put(Part::new(tight, 7, 6, 4).at(5, 3), 60);
    end(&mut p);
    p.take("tight-written/pitch-256", wides);
    end(&mut p);
    p.put(Part::new(wide, 6, 3, 4).at(2, 4), 90);
    end(&mut p);
    p.take("wide-written/pitch-64", tights);
    end(&mut p);
    p.work.step(Step::FillBuffer {
        buffer,
        offset: 768,
        length: 300,
        value: 0xa5,
    });
    end(&mut p);
    p.work.step(Step::CopyBufferToBuffer {
        from: source,
        from_offset: 256,
        to: buffer,
        to_offset: 1536,
        length: 260,
    });
    end(&mut p);
    both(&mut p, "filled");
    p.put(Part::new(tight, 16, 2, 4).at(0, 7), 120);
    p.put(Part::new(wide, 3, 1, 4).at(12, 0), 150);
    end(&mut p);
    p.take_buffer("buffer", buffer, OVER);
    if storage == Storage::Managed {
        // Of the texture whose rows are the whole of the buffer.
        p.work.step(Step::SynchronizeResource { resource: tight });
    }
    p.commit();
    if storage != Storage::Private {
        p.read("contents", buffer, OVER as usize);
    }
    // A later command buffer's: the texture's write, then the other's read.
    p.put(Part::new(tight, 4, 4, 4).at(1, 16), 200);
    p.commit();
    p.take("later/pitch-256", wides);
    p.take_buffer("later/buffer", buffer, OVER);
    p.commit();
    p
}

/// One row of a texture, at a `bytesPerRow` of 0: with no second row there is no distance to state.
fn host_one_row() -> Program {
    const RGBA32: u32 = PixelFormat::RGBA32Float.as_raw();
    let mut p = Program::new();
    for storage in [Storage::Shared, Storage::Managed] {
        let buffer = p.work.unwritten(4 * WIDE_PITCH, storage);
        let over = p.work.add(Resource::TextureOverBuffer {
            buffer,
            spec: TextureSpec::texture_2d(RGBA8, 16, 4).stored(storage),
            offset: 0,
            bytes_per_row: WIDE_PITCH,
        });
        let line = |format| {
            let mut spec = TextureSpec::texture_2d(format, 16, 1).stored(storage);
            spec.kind = TextureKind::Type1D;
            spec
        };
        let (bytes, floats) = (p.texture(line(R8)), p.texture(line(RGBA32)));
        let plain = p.texture(TextureSpec::texture_2d(RGBA8, 16, 4).stored(storage));
        for (at, (what, texture, height, texel)) in [
            ("1d-r8", bytes, 1, 1),
            ("1d-rgba32", floats, 1, 16),
            ("2d", plain, 4, 4),
            ("over-buffer", over, 4, 4),
        ]
        .into_iter()
        .enumerate()
        {
            let name = |part: &str| format!("{}/{what}/{part}", storage.word());
            let whole = Part::new(texture, 16, height, texel);
            let row = Part::new(texture, 16, 1, texel).at(0, height / 2);
            let seed = at as u8 * 40;
            p.put(whole, seed);
            p.commit();
            p.replace_at(row, seed + 13, 0);
            p.take(name("copied"), whole);
            p.commit();
            p.put(row, seed + 27);
            if storage == Storage::Managed {
                p.work.step(Step::SynchronizeResource { resource: texture });
            }
            p.commit();
            p.get_at(name("read"), row, 0);
        }
    }
    p
}

fn host_writes_between() -> Program {
    let mut p = Program::new();
    for storage in [Storage::Shared, Storage::Managed] {
        let spec = TextureSpec::texture_2d(RGBA8, 12, 9)
            .levels(2)
            .array(2)
            .stored(storage);
        let texture = p.texture(spec);
        let name = |what: &str| format!("{}/{what}", storage.word());
        let whole = Part::new(texture, 12, 9, 4);
        let small = Part::new(texture, 6, 4, 4).level(1);
        p.put(whole, 3);
        p.put(whole.slice(1), 21);
        p.put(small, 33);
        p.commit();
        p.replace(Part::new(texture, 5, 4, 4).at(2, 1), 140);
        p.put(Part::new(texture, 4, 6, 4).at(5, 3), 180);
        p.commit();
        p.replace(Part::new(texture, 3, 2, 4).level(1).at(1, 1), 70);
        p.replace(Part::new(texture, 12, 1, 4).at(0, 8), 220);
        p.take(name("copied/slice-0"), whole);
        p.take(name("copied/slice-1"), whole.slice(1));
        p.take(name("copied/level-1"), small);
        if storage == Storage::Managed {
            p.work.step(Step::SynchronizeResource { resource: texture });
        }
        p.commit();
        p.get(name("read/slice-0"), whole);
        p.get(name("read/slice-1"), whole.slice(1));
        p.get(name("read/level-1"), small);
    }
    p
}

fn copies_texture_buffer() -> Program {
    /// The texels of each texture buffer.
    const WIDTH: u64 = 48;
    let mut p = Program::new();
    let buffer = p.work.unwritten(512, Storage::Private);
    let mut spec = TextureSpec::texture_2d(RGBA8, WIDTH, 1);
    spec.kind = TextureKind::TextureBuffer;
    let over = p.work.add(Resource::TextureOverBuffer {
        buffer,
        spec,
        offset: 256,
        bytes_per_row: WIDTH * 4,
    });
    let heap = p.work.add(Resource::Heap {
        size: 1 << 16,
        storage: Storage::Private,
    });
    let placed = p.work.add(Resource::HeapTexture {
        heap,
        spec,
        offset: 256,
    });
    let image = p.texture(TextureSpec::texture_2d(RGBA8, 16, 4));
    let (overs, placeds) = (Part::new(over, WIDTH, 1, 4), Part::new(placed, WIDTH, 1, 4));
    let images = Part::new(image, 16, 4, 4);
    p.work.step(Step::FillBuffer {
        buffer,
        offset: 0,
        length: 512,
        value: 0x33,
    });
    p.end();
    p.put(placeds, 11);
    p.put(images, 23);
    p.end();
    p.put(Part::new(over, 20, 1, 4).at(5, 0), 40);
    p.commit();
    p.take("from-buffer/over-buffer", overs);
    p.take("from-buffer/in-heap", placeds);
    p.commit();
    p.copy(
        Part::new(over, 9, 1, 4).at(7, 0),
        Part::new(placed, 9, 1, 4).at(30, 0),
    );
    p.copy(
        Part::new(over, 12, 1, 4).at(3, 0),
        Part::new(image, 12, 1, 4).at(2, 1),
    );
    p.commit();
    p.take("from-texture-buffer/in-heap", placeds);
    p.take("from-texture-buffer/2d", images);
    p.commit();
    p.copy(
        Part::new(image, 10, 1, 4).at(4, 3),
        Part::new(over, 10, 1, 4).at(35, 0),
    );
    p.copy(
        Part::new(image, 8, 1, 4).at(0, 2),
        Part::new(placed, 8, 1, 4),
    );
    p.commit();
    p.take("from-2d/in-heap", placeds);
    p.take_buffer("from-2d/buffer", buffer, 512);
    p.commit();
    p
}

/// The side of the multisample textures, their samples and their slices.
const SAMPLED: u64 = 8;
const SAMPLES: u64 = 4;
const LAYERS: u64 = 4;

/// Every sample of `texture`, a 2D multisample one.
fn read_samples(p: &mut Program, name: String, texture: usize, kernel: &'static str, bytes: usize) {
    p.work.step(Step::ReadSamples {
        texture,
        kernel,
        width: SAMPLED as u32,
        height: SAMPLED as u32,
        samples: SAMPLES as u32,
        texel_bytes: bytes,
        words: 1,
    });
    p.names.push(name);
}

fn copies_multisample() -> Program {
    let mut p = Program::new();
    let spec = TextureSpec::texture_2d(RGBA8, SAMPLED, SAMPLED).multisample(SAMPLES, LAYERS);
    let (from, to) = (p.texture(spec), p.texture(spec));
    for (texture, first) in [(from, 10), (to, 130)] {
        for slice in 0..LAYERS {
            // Each channel a whole code of the format, so nothing rounds.
            let code = |channel: u64| (first + slice * 23 + channel * 5) as f64 / 255.0;
            p.work.step(Step::ClearPass {
                texture,
                slice,
                clear: Clear::Color([code(0), code(1), code(2), code(3)]),
            });
        }
    }
    // A region of one slice into another, and a whole slice through a view of slices 1 to 3.
    let some = p.work.add(Resource::View {
        texture: to,
        format: RGBA8,
        level: 0,
        level_count: 1,
        slice: 1,
        slice_count: 3,
        kind: Some(TextureKind::Type2DMultisampleArray),
    });
    p.copy(
        Part::new(from, 3, 4, 4).at(1, 2).slice(1),
        Part::new(to, 3, 4, 4).at(4, 3).slice(0),
    );
    p.copy(
        Part::new(from, SAMPLED, SAMPLED, 4).slice(3),
        Part::new(some, SAMPLED, SAMPLED, 4).slice(1),
    );
    p.copy(
        Part::new(some, 2, 2, 4).at(5, 5).slice(2),
        Part::new(from, 2, 2, 4),
    );
    for (name, texture, slices) in [("to", to, 0..LAYERS), ("from", from, 0..1)] {
        for slice in slices {
            let view = p.work.add(Resource::View {
                texture,
                format: RGBA8_UINT,
                level: 0,
                level_count: 1,
                slice,
                slice_count: 1,
                kind: Some(TextureKind::Type2DMultisample),
            });
            let name = format!("{name}/slice-{slice}");
            read_samples(&mut p, name, view, COLOR_SAMPLES, 4);
        }
    }
    let spec = TextureSpec::texture_2d(STENCIL8, SAMPLED, SAMPLED).multisample(SAMPLES, 1);
    let (from, to) = (p.texture(spec), p.texture(spec));
    for (texture, stencil) in [(from, 0x5a), (to, 0x21)] {
        p.work.step(Step::ClearPass {
            texture,
            slice: 0,
            clear: Clear::Stencil(stencil),
        });
    }
    p.copy(
        Part::new(from, SAMPLED, SAMPLED, 1),
        Part::new(to, SAMPLED, SAMPLED, 1),
    );
    read_samples(&mut p, "stencil".to_owned(), to, STENCIL_SAMPLES, 1);
    p.commit();
    p
}

fn copies_across_types() -> Program {
    let mut p = Program::new();
    let volume = p.texture(TextureSpec::texture_2d(RGBA8, 8, 4).volume(3));
    let array = p.texture(TextureSpec::texture_2d(RGBA8, 8, 4).array(3));
    let lines = p.texture(TextureSpec::texture_2d(RGBA8, 8, 1).line_array(4));
    let cubes = p.texture(TextureSpec::texture_2d(RGBA8, 4, 4).cube_array(4, 2));
    let volumes = Part::new(volume, 8, 4, 4).deep(3);
    let slices = Part::new(array, 8, 4, 4);
    let line = Part::new(lines, 8, 1, 4);
    let faces = Part::new(cubes, 4, 4, 4);
    p.put(volumes, 3);
    for slice in 0..3 {
        p.put(slices.slice(slice), 40 + slice as u8 * 20);
    }
    for slice in 0..4 {
        p.put(line.slice(slice), 110 + slice as u8 * 20);
    }
    for slice in 0..12 {
        p.put(faces.slice(slice), 5 + slice as u8 * 17);
    }
    p.commit();
    // A 3D image into an array's slice, and part of a slice into an image.
    p.copy(Part::new(volume, 8, 4, 4).image(1), slices.slice(2));
    p.copy(
        Part::new(array, 5, 2, 4).at(1, 1),
        Part::new(volume, 5, 2, 4).at(3, 2).image(2),
    );
    // Part of one slice of a 1D array into another.
    p.copy(
        Part::new(lines, 4, 1, 4).at(3, 0).slice(1),
        Part::new(lines, 4, 1, 4).at(1, 0).slice(3),
    );
    // A face of the second cube both ways.
    p.copy(Part::new(array, 4, 4, 4).at(4, 0), faces.slice(7));
    p.copy(faces.slice(11), Part::new(array, 4, 4, 4).slice(1));
    p.commit();
    p.take("3d", volumes);
    for slice in 0..3 {
        p.take(format!("2d-array/slice-{slice}"), slices.slice(slice));
    }
    for slice in 0..4 {
        p.take(format!("1d-array/slice-{slice}"), line.slice(slice));
    }
    for slice in 6..12 {
        p.take(format!("cube-array/slice-{slice}"), faces.slice(slice));
    }
    p.commit();
    p
}

fn views_by_copy() -> Program {
    let mut p = Program::new();
    let view = |p: &mut Program, texture, format, slice, slice_count, kind| {
        p.work.add(Resource::View {
            texture,
            format,
            level: 0,
            level_count: 1,
            slice,
            slice_count,
            kind: Some(kind),
        })
    };
    let plain = p.texture(TextureSpec::texture_2d(RGBA8, 9, 5));
    let sibling = view(&mut p, plain, RGBA8_SRGB, 0, 1, TextureKind::Type2D);
    let red = p.texture(TextureSpec::texture_2d(R8, 9, 5));
    let alpha = view(&mut p, red, A8, 0, 1, TextureKind::Type2D);
    let lines = p.texture(TextureSpec::texture_2d(RGBA8, 9, 1).line_array(3));
    let line = view(&mut p, lines, RGBA8, 1, 1, TextureKind::Type1D);
    let cubes = p.texture(TextureSpec::texture_2d(RGBA8, 4, 4).cube_array(4, 2));
    let cube = view(&mut p, cubes, RGBA8, 6, 6, TextureKind::Cube);
    let some = view(&mut p, cubes, RGBA8, 4, 4, TextureKind::Type2DArray);
    let faces = Part::new(cubes, 4, 4, 4);
    p.put(Part::new(plain, 9, 5, 4), 3);
    p.put(Part::new(red, 9, 5, 1), 15);
    for slice in 0..3 {
        p.put(
            Part::new(lines, 9, 1, 4).slice(slice),
            30 + slice as u8 * 40,
        );
    }
    for slice in 0..12 {
        p.put(faces.slice(slice), 5 + slice as u8 * 17);
    }
    p.commit();
    p.take("srgb-sibling", Part::new(sibling, 9, 5, 4));
    p.take("alpha-of-red", Part::new(alpha, 9, 5, 1));
    p.take("1d-slice", Part::new(line, 9, 1, 4));
    p.take("second-cube/face-2", Part::new(cube, 4, 4, 4).slice(2));
    p.take("faces-4-to-7/slice-3", Part::new(some, 4, 4, 4).slice(3));
    p.commit();
    p.put(Part::new(sibling, 4, 2, 4).at(3, 1), 160);
    p.put(Part::new(alpha, 4, 2, 1).at(3, 1), 165);
    p.put(Part::new(line, 5, 1, 4).at(2, 0), 170);
    p.put(Part::new(cube, 3, 2, 4).at(1, 1).slice(5), 180);
    p.put(Part::new(some, 2, 3, 4).slice(0), 190);
    p.commit();
    p.take("through/2d", Part::new(plain, 9, 5, 4));
    p.take("through/red", Part::new(red, 9, 5, 1));
    for slice in 0..3 {
        p.take(
            format!("through/1d-array/slice-{slice}"),
            Part::new(lines, 9, 1, 4).slice(slice),
        );
    }
    for slice in [3, 4, 5, 10, 11] {
        p.take(
            format!("through/cube-array/slice-{slice}"),
            faces.slice(slice),
        );
    }
    p.commit();
    p
}

/// A case of the family: its name and the program it runs.
pub struct TextureProgram {
    name: &'static str,
    program: fn() -> Program,
}

/// Every case of the family.
const CASES: [TextureProgram; 15] = [
    TextureProgram {
        name: "texture-heap-neighbours",
        program: heap_neighbours,
    },
    TextureProgram {
        name: "texture-heap-shared",
        program: heap_shared,
    },
    TextureProgram {
        name: "texture-heap-older-read-first",
        program: heap_older_read_first,
    },
    TextureProgram {
        name: "texture-heap-written-by-two-queues",
        program: heap_written_by_two_queues,
    },
    TextureProgram {
        name: "texture-heap-host-written",
        program: heap_host_written,
    },
    TextureProgram {
        name: "texture-heap-memoryless",
        program: heap_memoryless,
    },
    TextureProgram {
        name: "texture-over-buffer-shared",
        program: || over_buffer(Storage::Shared),
    },
    TextureProgram {
        name: "texture-over-buffer-managed",
        program: || over_buffer(Storage::Managed),
    },
    TextureProgram {
        name: "texture-over-buffer-private",
        program: || over_buffer(Storage::Private),
    },
    TextureProgram {
        name: "texture-host-writes-between",
        program: host_writes_between,
    },
    TextureProgram {
        name: "texture-host-one-row",
        program: host_one_row,
    },
    TextureProgram {
        name: "texture-copies-texture-buffer",
        program: copies_texture_buffer,
    },
    TextureProgram {
        name: "texture-copies-multisample",
        program: copies_multisample,
    },
    TextureProgram {
        name: "texture-copies-across-types",
        program: copies_across_types,
    },
    TextureProgram {
        name: "texture-views-by-copy",
        program: views_by_copy,
    },
];

/// Every case of the family.
pub fn all() -> Vec<Box<dyn Case>> {
    crate::cases::boxed(CASES)
}

/// The kernels a program's sample reads run, each once.
fn kernels(work: &Work) -> Vec<&'static str> {
    let mut held = Vec::new();
    for step in &work.steps {
        if let Step::ReadSamples { kernel, .. } = step {
            if !held.contains(kernel) {
                held.push(*kernel);
            }
        }
    }
    held
}

impl Case for TextureProgram {
    fn name(&self) -> &'static str {
        self.name
    }

    fn metal_source(&self) -> MetalSource {
        MetalSource::Run
    }

    fn shaders(&self) -> Result<Vec<ShaderRef>, String> {
        let fixture = Fixture::new(KERNELS);
        kernels(&(self.program)().work)
            .into_iter()
            .map(|kernel| {
                Ok(ShaderRef {
                    fixture: KERNELS.to_owned(),
                    entry: kernel.to_owned(),
                    source_sha256: crate::sha256_hex(fixture.text(RUNTIME_TEXT)?.as_bytes()),
                })
            })
            .collect()
    }

    fn inputs(&self) -> Result<Vec<Input>, String> {
        let work = (self.program)().work;
        // The storage modes and the views' types, which the program's own words leave out.
        let mut shapes = String::new();
        for resource in &work.resources {
            match resource {
                Resource::Texture { spec } => shapes += spec.storage.word(),
                Resource::View { kind, .. } => shapes += &format!("{kind:?}"),
                _ => {}
            }
            shapes.push(';');
        }
        let mut inputs = vec![
            Input::bytes("program", &fingerprint(&work)),
            Input::bytes("shapes", shapes.as_bytes()),
        ];
        if !kernels(&work).is_empty() {
            let fixture = Fixture::new(KERNELS);
            for (name, text) in [("kernels-ll", RUNTIME_TEXT), ("kernels-air-ll", METAL_TEXT)] {
                inputs.push(Input::bytes(name, fixture.text(text)?.as_bytes()));
            }
        }
        Ok(inputs)
    }

    fn run(&self, side: &mut dyn Side, sites: &mut Sites) -> Result<(), Abort> {
        let program = (self.program)();
        let done = made(sites, "work", side.work(&program.work))?;
        for (at, name) in program.names.iter().enumerate() {
            let bytes = done.read(at).map_err(|why| Abort {
                at: name.clone(),
                failure: Failure::named("UnansweredRead", why),
            })?;
            let layout = ByteLayout::buffer(0, bytes.len() as u64, Element::U8);
            sites.push(Node::leaf(
                name.clone(),
                Observed::bytes(bytes.to_vec(), layout),
            ));
        }
        sites.value("statuses", Value::Lines(done.statuses));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    /// The texture `at` of `work`, through its views and its heap.
    fn spec(work: &Work, at: usize) -> TextureSpec {
        match &work.resources[at] {
            Resource::Texture { spec }
            | Resource::HeapTexture { spec, .. }
            | Resource::TextureOverBuffer { spec, .. } => *spec,
            Resource::PackedTexture { specs, at, .. } => specs[*at],
            Resource::View {
                texture,
                slice,
                slice_count,
                kind,
                ..
            } => {
                let mut viewed = spec(work, *texture);
                assert!(slice + slice_count <= viewed.faces());
                viewed.kind = kind.unwrap_or(viewed.kind);
                viewed.slices = match viewed.kind {
                    TextureKind::Cube => 1,
                    TextureKind::CubeArray => slice_count / 6,
                    _ => *slice_count,
                };
                viewed
            }
            other => panic!("resource {at} is {other:?}, no texture"),
        }
    }

    /// Metal's process ends on a region past its texture under its validation, and what plain Metal
    /// does with one is undefined: every region a case names lies inside its level and slice.
    #[test]
    fn every_region_lies_inside_its_texture() {
        for case in &CASES {
            let program = (case.program)();
            let work = &program.work;
            let inside = |texture, slice, level: u64, origin: [u64; 3], size: [u64; 3]| {
                let spec = spec(work, texture);
                let extent = [
                    (spec.width >> level).max(1),
                    (spec.height >> level).max(1),
                    (spec.depth >> level).max(1),
                ];
                assert!(
                    level < spec.levels && slice < spec.faces(),
                    "{}: level {level} of slice {slice} of {spec:?}",
                    case.name
                );
                for axis in 0..3 {
                    assert!(
                        size[axis] > 0 && origin[axis] + size[axis] <= extent[axis],
                        "{}: {origin:?} {size:?} in {spec:?}",
                        case.name
                    );
                }
            };
            for step in &work.steps {
                match *step {
                    Step::CopyBufferToTexture {
                        texture,
                        slice,
                        level,
                        origin,
                        size,
                        ..
                    }
                    | Step::CopyTextureToBuffer {
                        texture,
                        slice,
                        level,
                        origin,
                        size,
                        ..
                    } => inside(texture, slice, level, origin, size),
                    Step::ReplaceRegion {
                        texture,
                        slice,
                        level,
                        region,
                        ..
                    }
                    | Step::GetBytes {
                        texture,
                        slice,
                        level,
                        region,
                        ..
                    } => inside(texture, slice, level, region.origin, region.size),
                    Step::CopyTextureToTexture {
                        from,
                        from_slice,
                        from_level,
                        from_origin,
                        size,
                        to,
                        to_slice,
                        to_level,
                        to_origin,
                    } => {
                        inside(from, from_slice, from_level, from_origin, size);
                        inside(to, to_slice, to_level, to_origin, size);
                    }
                    Step::CopyBufferToBuffer {
                        from,
                        from_offset,
                        to,
                        to_offset,
                        length,
                    } => {
                        for (buffer, offset) in [(from, from_offset), (to, to_offset)] {
                            let held = match &work.resources[buffer] {
                                Resource::Buffer { bytes } => bytes.len() as u64,
                                Resource::UnwrittenBuffer { length, .. } => *length,
                                other => panic!("{}: {other:?} is no buffer", case.name),
                            };
                            assert!(offset + length <= held, "{}: {step:?}", case.name);
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    /// Every read a program asks for is a site of its own, and none is left in an open command
    /// buffer.
    #[test]
    fn every_read_is_a_site() {
        for case in &CASES {
            let program = (case.program)();
            assert!(program.taken.is_empty(), "{}", case.name);
            assert_eq!(program.names.len(), program.work.reads(), "{}", case.name);
            let mut names = program.names.clone();
            names.sort();
            names.dedup();
            assert_eq!(names.len(), program.names.len(), "{}", case.name);
        }
    }

    /// No command buffer waits for ever: the two command buffers each commit commits reach their
    /// ends in turn, every value one waits for signalled by then.
    #[test]
    fn every_wait_is_signalled() {
        for case in &CASES {
            let steps = (case.program)().work.steps;
            let mut held = BTreeMap::new();
            for committed in steps.split(|step| *step == Step::Commit) {
                let mut left: Vec<&[Step]> =
                    committed.split(|step| *step == Step::OtherQueue).collect();
                assert!(left.len() <= 2, "{}: {} queues", case.name, left.len());
                while left.iter().any(|steps| !steps.is_empty()) {
                    let before: usize = left.iter().map(|steps| steps.len()).sum();
                    for steps in &mut left {
                        while let Some((step, rest)) = steps.split_first() {
                            match *step {
                                Step::SignalEvent { event, value } => {
                                    held.insert(event, value);
                                }
                                Step::WaitEvent { event, value }
                                    if held.get(&event).is_none_or(|held| *held < value) =>
                                {
                                    break;
                                }
                                _ => {}
                            }
                            *steps = rest;
                        }
                    }
                    let after: usize = left.iter().map(|steps| steps.len()).sum();
                    assert!(after < before, "{}: a wait no signal meets", case.name);
                }
            }
        }
    }

    /// The textures of a packed heap lie one behind the other at their alignment.
    #[test]
    fn packed_textures_do_not_meet() {
        let (offsets, end) = crate::work::packed(&[(100, 16), (40, 64), (1, 256), (300, 256)]);
        assert_eq!(offsets, [0, 128, 256, 512]);
        assert_eq!(end, 812);
    }
}
