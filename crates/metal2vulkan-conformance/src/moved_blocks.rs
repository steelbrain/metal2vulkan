//! Every recorded case replayed with the memory of its Shared buffers moved ahead of each commit.
//!
//! `Device::move_blocks` binds blocks of dma-bufs into one other dma-buf over the same pages, and says
//! a moved block is what it was: so a case whose buffers lie in such blocks must answer the same
//! wherever they were moved. Here each Shared buffer a case makes, and the bytes of each Managed one,
//! lie in pages of the test's own, imported through `/dev/udmabuf` as a virtual machine's memory is;
//! and ahead of the commits of a case's command buffers one call moves every such block that lives into
//! a new dma-buf, at another offset than the one it had. The runtime refuses a move while work of its
//! own runs, as it says; the case then goes on where it was, and the refusal is counted.
//!
//! Private memory, a heap's block, which the runtime takes from its pool alone, and a buffer longer
//! than [`LARGEST`] stay as they are. A test that moved nothing fails, and one whose device binds no
//! dma-buf into a sparse buffer, or whose host makes none, is skipped by name.

use crate::case::{Answer, Failure};
use crate::cut_work::{cases_of, named, PARTS, VENUE};
use crate::known_gaps;
use crate::part::Part;
use crate::replay::replay;
use crate::rt_side::{RtDevice, RtSide};
use metal2vulkan_runtime as rt;
use std::cell::RefCell;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::ptr::NonNull;
use std::sync::Arc;

/// The longest buffer that moves: a udmabuf holds 64 MiB at most, as the kernel ships it.
const LARGEST: u64 = 16 << 20;

/// The most bytes one call's blocks have together.
const TOGETHER: u64 = 48 << 20;

/// The cases that nothing moves for: the CPU writes or reads a texture over a buffer in them
/// (`replaceRegion`, `getBytes`), which the runtime refuses in an import, as it maps none. A consumer
/// does it in its own mapping.
const LEFT_OUT: [&str; 7] = [
    "buffer-textures-cpu-access",
    "drawn-buffer-textures-replaced",
    "read-write-srgb-unorm-views",
    "surface-plane-host-texels",
    "texture-forms-read",
    "texture-host-one-row",
    "ycbcr-plane-bytes",
];

/// The most ranges a udmabuf is made of, as the kernel ships it.
const RANGES: usize = 1024;

/// Pages of this process that a block lies over, unmapped once nothing holds them.
struct Pages {
    memfd: OwnedFd,
    mapped: NonNull<u8>,
    bytes: u64,
}

// SAFETY: the mapping is this value's alone, which gives its address and unmaps it as it drops.
unsafe impl Send for Pages {}
// SAFETY: as above.
unsafe impl Sync for Pages {}

impl Drop for Pages {
    fn drop(&mut self) {
        // SAFETY: the mapping `Pages::new` made, of so many bytes, which nothing uses any more.
        unsafe { libc::munmap(self.mapped.as_ptr().cast(), self.bytes as usize) };
    }
}

impl Pages {
    /// `bytes` bytes of zeroes, a multiple of the host's page.
    fn new(bytes: u64) -> std::io::Result<Self> {
        let failed = |did: bool| match did {
            true => Ok(()),
            false => Err(std::io::Error::last_os_error()),
        };
        // SAFETY: a new memfd, owned at once, of the length its mapping then has.
        unsafe {
            let flags = libc::MFD_ALLOW_SEALING | libc::MFD_CLOEXEC;
            let fd = libc::memfd_create(c"m2v-moved".as_ptr(), flags);
            failed(fd >= 0)?;
            let memfd = OwnedFd::from_raw_fd(fd);
            failed(libc::ftruncate(fd, bytes as libc::off_t) == 0)?;
            failed(libc::fcntl(fd, libc::F_ADD_SEALS, libc::F_SEAL_SHRINK) == 0)?;
            let access = libc::PROT_READ | libc::PROT_WRITE;
            let null = std::ptr::null_mut();
            let at = libc::mmap(null, bytes as usize, access, libc::MAP_SHARED, fd, 0);
            failed(at != libc::MAP_FAILED)?;
            Ok(Self {
                memfd,
                mapped: NonNull::new(at.cast()).expect("a mapping"),
                bytes,
            })
        }
    }
}

/// One dma-buf of all of `pages`, in their order.
fn dma_buf(pages: &[&Pages]) -> std::io::Result<OwnedFd> {
    // `_IOW('u', 0x43, struct udmabuf_create_list)`, the list's 8-byte head.
    const UDMABUF_CREATE_LIST: libc::c_ulong = 0x4008_7543;
    const UDMABUF_FLAGS_CLOEXEC: u64 = 1;
    let device = (std::fs::OpenOptions::new().read(true).write(true)).open("/dev/udmabuf")?;
    // The head (flags, count) and then each item (memfd, padding, offset, size), in u64s laid out as
    // the kernel's structs on a little-endian host.
    let mut words = vec![UDMABUF_FLAGS_CLOEXEC | ((pages.len() as u64) << 32)];
    for pages in pages {
        words.extend([pages.memfd.as_raw_fd() as u64, 0, pages.bytes]);
    }
    // SAFETY: the ioctl reads the head and its `count` items, which `words` holds through it, and
    // returns a new fd where it does not fail.
    unsafe {
        match libc::ioctl(device.as_raw_fd(), UDMABUF_CREATE_LIST, words.as_ptr()) {
            fd if fd >= 0 => Ok(OwnedFd::from_raw_fd(fd)),
            _ => Err(std::io::Error::last_os_error()),
        }
    }
}

/// A block of a case, over pages the block's release holds too: once only this does, it is gone.
struct Moved {
    block: rt::BlockId,
    address: u64,
    pages: Arc<Pages>,
}

/// The blocks of the case that this thread replays.
struct Moves {
    granule: u64,
    /// Pages of a granule ahead of the blocks in the dma-buf they move into, and behind them.
    apart: Pages,
    blocks: Vec<Moved>,
    /// How often a block was moved, how many calls work in flight had refused, and how many buffers
    /// were longer than [`LARGEST`].
    moved: u32,
    in_flight: u32,
    longer: u32,
}

thread_local! {
    /// What the case this thread replays has moved, where a test has it moved.
    static MOVES: RefCell<Option<Moves>> = const { RefCell::new(None) };
}

fn of_rt(error: rt::Error) -> Failure {
    Failure::of_rt(&error)
}

fn of_the_host(error: std::io::Error) -> Failure {
    Failure::named("NoDmaBuf", error.to_string())
}

/// A Shared block of `length` bytes that will move, all zeroes, and whether there is one: none where
/// nothing moves on this thread, or for a longer buffer than moves.
pub(crate) fn taken(device: &rt::Device, length: u64) -> Answer<Option<rt::Block>> {
    MOVES.with_borrow_mut(|moves| {
        let Some(moves) = moves else { return Ok(None) };
        if length > LARGEST {
            moves.longer += 1;
            return Ok(None);
        }
        let bytes = length.next_multiple_of(moves.granule);
        let pages = Arc::new(Pages::new(bytes).map_err(of_the_host)?);
        let chunk = (dma_buf(&[&pages]).map_err(of_the_host)?, bytes);
        let held = Arc::clone(&pages);
        let release: Box<dyn FnOnce() + Send> = Box::new(move || drop(held));
        let (block, _) =
            (device.import_dma_bufs(vec![chunk], length, Some(release))).map_err(of_rt)?;
        let address = block.gpu_address.expect("an import's address");
        // One that lay there is gone, whether or not its release has run.
        (moves.blocks).retain(|gone| {
            gone.address + gone.pages.bytes <= address || address + bytes <= gone.address
        });
        moves.blocks.push(Moved {
            block: block.id,
            address,
            pages,
        });
        Ok(Some(block))
    })
}

/// Where the host reaches `buffer`, which lies in a block that moves: `None` for another.
pub(crate) fn contents(buffer: &rt::Buffer) -> Option<NonNull<u8>> {
    MOVES.with_borrow(|moves| {
        // By its block: a Managed buffer's address is its device copy's where it has one.
        let of = (moves.as_ref()?.blocks.iter()).find(|moved| moved.block == buffer.block())?;
        assert!(buffer.offset() + buffer.length() <= of.pages.bytes);
        // SAFETY: a byte of the mapping, checked just above.
        Some(unsafe { of.pages.mapped.add(buffer.offset() as usize) })
    })
}

/// Ahead of the commits of a case's command buffers: every block that lives moves into a new dma-buf.
pub(crate) fn ahead_of_the_commits(device: &rt::Device) -> Answer<()> {
    MOVES.with_borrow_mut(|moves| match moves {
        Some(moves) => moves.all(device),
        None => Ok(()),
    })
}

impl Moves {
    fn new(granule: u64) -> std::io::Result<Self> {
        Ok(Self {
            granule,
            apart: Pages::new(granule)?,
            blocks: Vec::new(),
            moved: 0,
            in_flight: 0,
            longer: 0,
        })
    }

    fn all(&mut self, device: &rt::Device) -> Answer<()> {
        self.blocks
            .retain(|moved| Arc::strong_count(&moved.pages) > 1);
        let mut from = 0;
        while from < self.blocks.len() {
            let mut together = 0;
            let next = (self.blocks[from..].iter().take(RANGES - 2))
                .take_while(|moved| {
                    together += moved.pages.bytes;
                    together <= TOGETHER
                })
                .count();
            match self.together(device, from..from + next) {
                Ok(()) => from += next,
                Err(rt::Error::Refused(rt::Refusal::BlockMove { block, cause })) => match cause {
                    // Its release has not run yet.
                    rt::BlockMoveRefused::Gone => self.blocks.retain(|moved| moved.block != block),
                    rt::BlockMoveRefused::InFlight => {
                        self.in_flight += 1;
                        return Ok(());
                    }
                    _ => {
                        return Err(of_rt(rt::Error::Refused(rt::Refusal::BlockMove {
                            block,
                            cause,
                        })))
                    }
                },
                Err(error) => return Err(of_rt(error)),
            }
        }
        Ok(())
    }

    /// Moves the blocks at `range`, the last first, so that each lies at another offset than in the
    /// dma-buf it came from.
    fn together(
        &mut self,
        device: &rt::Device,
        range: std::ops::Range<usize>,
    ) -> Result<(), rt::Error> {
        let mut pages = vec![&self.apart];
        let mut moves = Vec::new();
        let mut at = self.granule;
        for moved in self.blocks[range].iter().rev() {
            pages.push(&moved.pages);
            moves.push((moved.block, at));
            at += moved.pages.bytes;
        }
        pages.push(&self.apart);
        let bytes = at + self.granule;
        let onto = dma_buf(&pages).expect("a dma-buf of pages that each have one");
        let (onto, _) = device.import_dma_buf((onto, bytes), bytes, None)?;
        device.move_blocks(&onto, &moves)?;
        self.moved += moves.len() as u32;
        Ok(())
    }
}

/// Replays the cases of the part `part` with their blocks moved.
fn replayed_moved(part: usize) {
    let device = RtDevice::open(VENUE).unwrap_or_else(|why| panic!("{why}"));
    let lacks = match device.device().dma_buf_granule() {
        None => Some("a device that binds dma-bufs into a sparse buffer".to_owned()),
        Some(granule) => (Pages::new(granule).and_then(|pages| dma_buf(&[&pages])))
            .err()
            .map(|why| format!("/dev/udmabuf ({why})")),
    };
    if let Some(lacks) = lacks {
        println!("M2V-SKIPPED conformance/moved-blocks {lacks}");
        return;
    }
    let granule = device.device().dma_buf_granule().expect("asked above");
    let ledger = known_gaps::ledger().unwrap_or_else(|why| panic!("{why}"));
    let mut held = Part::default();
    let mut all = 0;
    for (_, case) in cases_of(part, &ledger, &device) {
        if LEFT_OUT.contains(&case.name()) {
            println!(
                "{} is left out: the CPU reaches a texture in it",
                case.name()
            );
            continue;
        }
        println!("{}", case.name());
        let mut moved = || {
            MOVES.set(Some(Moves::new(granule).expect("a page")));
            let replayed = replay(case.as_ref(), &mut RtSide::new(&device));
            let moves = MOVES.take().expect("set above");
            println!(
                "    {} moved, {} calls refused in flight, {} longer",
                moves.moved, moves.in_flight, moves.longer
            );
            all += moves.moved;
            replayed
        };
        let replayed = moved();
        held.takes(replayed, &ledger, moved);
    }
    println!("part {part}: {all} blocks moved");
    held.holds(&ledger);
    assert!(all != 0 || named().is_some(), "nothing was moved");
}

/// A test of each part of the cases.
macro_rules! parts {
    ($($part:ident = $at:expr),+) => {
        $(#[test]
        fn $part() {
            replayed_moved($at);
        })+

        #[test]
        fn every_part_has_a_test() {
            assert_eq!([$($at),+], std::array::from_fn::<usize, PARTS, _>(|at| at));
        }
    };
}

parts!(
    part_0 = 0,
    part_1 = 1,
    part_2 = 2,
    part_3 = 3,
    part_4 = 4,
    part_5 = 5,
    part_6 = 6,
    part_7 = 7,
    part_8 = 8,
    part_9 = 9,
    part_10 = 10,
    part_11 = 11,
    part_12 = 12,
    part_13 = 13,
    part_14 = 14,
    part_15 = 15
);
