//! Probes of heaps, argument buffers and a compute encoder's state: programs of a few dispatches
//! whose answers are the words their kernels wrote.
//!
//! As [`crate::api_probes`], whose [`Facts`] they answer in: each side writes the program out, and
//! the two sides state the same names. Every dispatch is at most 1,024 threads, no kernel loops,
//! and every wait has a bound.

use crate::api_probes::{Encoders, Facts};

/// The probes, one a case.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResourceProbe {
    /// Two textures and a buffer apart in one placement heap, at the program's offsets.
    HeapPlaces,
    /// Two textures and a buffer over the same bytes of an untracked placement heap, each written
    /// and read before the next, twice around.
    HeapAliases(InTurn),
    /// A heap, its buffer, a buffer and a texture the program releases while a command buffer that
    /// uses them waits.
    ReleasedInUse,
    /// An argument buffer of pointers and textures the host wrote, one a kernel wrote from it, and
    /// one a blit copied from it.
    ArgumentBuffers,
    /// 4 KiB of constants, a slot that turns from bytes to a buffer and back, and 256 dispatches
    /// that each set their own constants.
    ConstantsSet,
    /// Threadgroup memory of another length for each dispatch of one encoder.
    ThreadgroupLengths,
    /// The SIMD groups of threadgroups no multiple of a SIMD group's width.
    RaggedGroups,
    /// A threadgroup of 1,024 threads along z.
    DeepThreadgroup,
    /// A texture read and written by concurrent dispatches with a barrier between each two.
    TextureBarriers,
    /// A kernel's texture arguments set to nil and never set.
    UnboundTextures,
    /// The deallocator of a no-copy buffer.
    Deallocator,
    /// A Managed buffer the host and the GPU write in turn.
    ManagedInTurn,
    /// Creations that answer nil.
    Nils,
}

/// Where the steps of [`ResourceProbe::HeapAliases`] lie.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InTurn {
    /// In encoders of one queue, a fence between each two.
    OneQueue(Encoders),
    /// In command buffers of two queues in turn, an event between each two.
    TwoQueues,
}

/// The side of the probes' textures, in texels, each a word, and the words of one.
pub const SIDE: u32 = 8;
pub const TEXELS: usize = (SIDE * SIDE) as usize;

/// The factor and the addend resource `at` of a heap is written with in round `round`.
pub fn written(round: usize, at: usize) -> [u32; 2] {
    [
        3 + 2 * at as u32,
        1000 * (round as u32 + 1) + 100 * at as u32,
    ]
}

/// How often the aliased resources are gone around.
pub const ROUNDS: usize = 2;

/// The words [`ResourceProbe::ReleasedInUse`] writes over fresh memory while the command buffer
/// waits, and how many buffers of them.
pub const OVERWRITTEN: u32 = 0xdead_beef;
pub const OVERWRITERS: usize = 8;

/// The numbers of [`ResourceProbe::ArgumentBuffers`]: each link's value, the texel factors, and the
/// number of each argument buffer the host writes.
pub const LINKS: [u32; 3] = [11, 22, 33];
pub const READ_TEXELS: [u32; 2] = [2, 5];
pub const ADDED: [u32; 3] = [100, 200, 300];
/// The ways an argument buffer is filled, in the order of [`ADDED`].
pub const FILLED: [&str; 3] = ["by-the-host", "by-a-kernel", "by-a-blit"];
/// An argument buffer's bytes: four 8-byte members, a word, and the padding after it.
pub const HELD_BYTES: usize = 40;

/// The bytes of [`ResourceProbe::ArgumentBuffers`]'s argument buffer.
pub fn held_bytes(members: [u64; 4], added: u32) -> Vec<u8> {
    let mut bytes: Vec<u8> = members.iter().flat_map(|m| m.to_le_bytes()).collect();
    bytes.extend(added.to_le_bytes());
    bytes.resize(HELD_BYTES, 0);
    bytes
}

/// The bytes of the chain of links at `address`, 16 a link, the last one's pointer nil.
pub fn link_bytes(address: u64) -> Vec<u8> {
    let mut bytes = Vec::new();
    for (at, value) in LINKS.into_iter().enumerate() {
        let next = match at + 1 < LINKS.len() {
            true => address + 16 * (at as u64 + 1),
            false => 0,
        };
        bytes.extend(next.to_le_bytes());
        bytes.extend(u64::from(value).to_le_bytes());
    }
    bytes
}

/// The words of [`ResourceProbe::ConstantsSet`]'s constants, and its short dispatches.
pub const CONSTANTS: usize = 1024;
pub const SHORT_DISPATCHES: usize = 256;
/// The words each of its dispatches over one slot reads, the first word of each, and the bytes the
/// buffer's second range starts at: the constant address space's own alignment on every Mac GPU.
pub const SLOT_WORDS: usize = 64;
pub const SLOT_FIRST: [u32; 4] = [10_000, 20_000, 30_000, 40_000];
pub const SLOT_NAMES: [&str; 4] = [
    "bytes",
    "a-buffer-after-bytes",
    "its-other-offset",
    "bytes-after-a-buffer",
];
pub const SECOND_RANGE: usize = 256;

/// The threads of each threadgroup of [`ResourceProbe::ThreadgroupLengths`]'s dispatches and the
/// bytes of threadgroup memory each sets: the bytes the threads use, then more than they use.
pub const LENGTHS: [(u32, u32); 4] = [(4, 16), (16, 64), (64, 256), (8, 4096)];

/// The threads a threadgroup of [`ResourceProbe::RaggedGroups`] has past a SIMD group's width, and
/// the threads of the grid's last, partial one.
pub const PAST_A_WIDTH: u32 = 3;
pub const LAST_THREADS: u32 = 5;

/// The depth of [`ResourceProbe::DeepThreadgroup`].
pub const DEPTH: u32 = 1024;

/// The factors and addends of [`ResourceProbe::TextureBarriers`]'s three dispatches.
pub const STEPS: [[u32; 2]; 3] = [[1, 1], [3, 1], [5, 2]];

/// The bytes of [`ResourceProbe::UnboundTextures`]'s one bound texel.
pub const BOUND_TEXEL: [u8; 4] = [255, 128, 64, 255];
/// The words its kernel writes, by what each says.
pub const UNBOUND_WORDS: [&str; 8] = [
    "bound/read",
    "nil/read",
    "nil/sampled",
    "never-set/read",
    "never-set/sampled",
    "bound/is-null",
    "nil/is-null",
    "never-set/is-null",
];

/// The words of [`ResourceProbe::ManagedInTurn`]'s buffer and what the GPU does to them, a round.
pub const MANAGED_WORDS: usize = 64;
pub const MANAGED_ROUNDS: [[u32; 2]; 3] = [[2, 1], [3, 5], [7, 11]];

/// The bytes of [`ResourceProbe::Nils`]'s placement heap.
pub const HEAP_BYTES: u64 = 1 << 20;

/// What the threads of [`ResourceProbe::RaggedGroups`] read, four words a thread (the sum of 1 over
/// the thread's SIMD group, `threads_per_simdgroup`, `thread_index_in_simdgroup` and
/// `simdgroup_index_in_threadgroup`), in threadgroups of `per_group` threads and a last of what is
/// left, on a pipeline of SIMD groups `width` wide. The width is each GPU's own, so what is told is
/// what holds whatever it is.
pub fn ragged(width: u32, per_group: u32, words: &[u32]) -> Facts {
    let threads = words.as_chunks::<4>().0;
    let (mut summed, mut whole_first, mut lanes, mut own) = (true, true, true, true);
    for group in threads.chunks(per_group as usize) {
        let mut sizes: Vec<u32> = Vec::new();
        for thread in group {
            let at = thread[3] as usize;
            if sizes.len() <= at {
                sizes.resize(at + 1, 0);
            }
            sizes[at] += 1;
        }
        let whole = (0..group.len() as u32).step_by(width as usize);
        let expected: Vec<u32> = whole.map(|at| width.min(group.len() as u32 - at)).collect();
        whole_first &= sizes == expected;
        for (at, size) in sizes.iter().enumerate() {
            let of_one: Vec<&[u32; 4]> = group.iter().filter(|t| t[3] as usize == at).collect();
            summed &= of_one.iter().all(|t| t[0] == *size);
            own &= of_one.iter().all(|t| t[1] == *size);
            let mut places: Vec<u32> = of_one.iter().map(|t| t[2]).collect();
            places.sort_unstable();
            lanes &= places.into_iter().eq(0..*size);
        }
    }
    Facts::new()
        .truth("a-sum-counts-its-groups-threads", summed)
        .truth("whole-groups-come-first", whole_first)
        .truth("lanes-count-up-from-0", lanes)
        .truth("a-partial-group-reads-its-own-size", own)
}

/// What a no-copy buffer's deallocator did: called while the GPU still held the buffer, how often
/// by the end, and whether it was handed the pages.
pub fn deallocated(while_held: bool, calls: u64, handed_the_pages: bool) -> Facts {
    Facts::new()
        .truth("called-while-the-gpu-holds-it", while_held)
        .count("calls", calls)
        .truth("handed-the-pages", handed_the_pages)
}
