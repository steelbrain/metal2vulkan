//! What a program's functions may reach through a handle, counted by program.
//!
//! In Metal each process has its own `MTLDevice`, and an argument buffer's handle or a resource ID
//! names only what that process made. A consumer that serves many processes of a guest by one
//! [`Device`](crate::Device) gives each a handle of its own
//! ([`Device::for_program`](crate::Device::for_program)): what is made through it counts for that
//! program alone, and a draw or dispatch of its queues looks at that program's counts as it chooses
//! a content for the textures its functions may meet ([`crate::kernel_map::Kinds`]).
//!
//! What is made through the device's own handle counts for every program, and what is made through
//! the consumer's own ([`Device::for_host`](crate::Device::for_host)) for none.

use crate::counters::{Counters, Gauge};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};

/// A kind of object a function may reach through a handle that decides what its draws and
/// dispatches run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Lives {
    /// The textures of every kind that asks a content of its own of a function that reaches one
    /// through a handle, once for each kind: all the kinds below down to
    /// [`Rg10X12`](Self::Rg10X12). While none lives, a draw or dispatch looks at no other count
    /// (`Kinds::asked`).
    Asking,
    /// Textures of `GBGR422` or `BGRG422`, held as their bytes: a stage that reaches a `float`
    /// colour texture through a handle (`PipelineInterface::handle_float_images`) runs the content
    /// lowered under `LoweringInputs::chroma_handles`.
    Chroma,
    /// Textures of a format Metal holds in two planes, whose second plane is their element of set
    /// 2: such a stage runs the content lowered under `LoweringInputs::two_plane_handles`.
    TwoPlane,
    /// Textures of an `_sRGB` two-plane format that shaders may read through an index of their
    /// own: such a stage runs the content lowered under `LoweringInputs::two_plane_srgb` too.
    SrgbPlane,
    /// Textures and views of `RGB10A8_2P_XR10` held in two planes that shaders may read through an
    /// index of their own: they, [`Coded`](Self::Coded) and [`XrSrgb`](Self::XrSrgb) are those past
    /// whose edge the device blends a border in as a code.
    ExtendedPlane,
    /// Textures and views of `BGR10_XR_sRGB` and `BGRA10_XR_sRGB` that shaders may read through an
    /// index of their own: such a stage runs the content lowered under
    /// `LoweringInputs::xr_srgb_handles`.
    XrSrgb,
    /// Textures and views whose codes a function maps to Metal's values only in a content with the
    /// map of extended-range textures (`TextureInner::holds_codes`): such a stage runs such a
    /// content (`Kinds::maps`).
    Coded,
    /// Texture buffers, and views of them, that read through a swizzle
    /// (`TextureInner::texel_swizzle`): a stage that may read a texture buffer through a handle
    /// (`PipelineInterface::handle_texel_reads`) runs the content lowered under
    /// `LoweringInputs::texel_swizzles`.
    SwizzledBuffer,
    /// `R10UnormX6` textures and views that shaders may reach through an index of their own
    /// (`crate::texture::live_padded_plane`): a stage that reads or writes a plain 2D `float`
    /// texture through a handle (`PipelineInterface::handle_float_images`, `handle_float_writes`)
    /// runs the content lowered under `LoweringInputs::padded_handles`.
    R10X6,
    /// As [`R10X6`](Self::R10X6), of `RG10UnormX12`.
    Rg10X12,
    /// Sampler states with an address mode that reads the border: while one lives beside an
    /// extended-range texture, a stage that may sample through a handle's sampler
    /// (`PipelineInterface::handle_samplers`) runs the content lowered under
    /// `LoweringInputs::extended_borders`.
    BorderSampler,
    /// Texture buffers held as words: a stage that reaches a texture buffer through a handle runs
    /// its words twin (`crate::pipeline::WordsRun`).
    WordBuffer,
    /// Indirect command buffers that keep something the CPU set of their commands apart from the
    /// records (`CommandStates::kept`): while one lives, a function whose encoder declares no buffer
    /// of draws written copies no command (`crate::command_functions`).
    KeptCommands,
}

/// How many kinds [`Lives`] names.
const KINDS: usize = Lives::KeptCommands as usize + 1;

impl Lives {
    /// Whether a texture of it asks a content of its own, and so counts in [`Lives::Asking`] too.
    fn asks(self) -> bool {
        !matches!(
            self,
            Lives::Asking | Lives::BorderSampler | Lives::WordBuffer | Lives::KeptCommands
        )
    }

    /// The device's gauge of it, whichever program made it, where it has one.
    fn gauge(self) -> Option<Gauge> {
        match self {
            Lives::Chroma => Some(Gauge::ChromaTextures),
            Lives::TwoPlane => Some(Gauge::TwoPlaneTextures),
            Lives::WordBuffer => Some(Gauge::WordTextureBuffers),
            _ => None,
        }
    }
}

/// One number for each of [`Lives`].
#[derive(Debug, Default)]
struct Counts([AtomicU64; KINDS]);

impl Counts {
    /// One more of `kind`: [`Lives::Asking`] first, so a thread that finds the kind's finds it.
    fn rise(&self, kind: Lives) {
        if kind.asks() {
            self.0[Lives::Asking as usize].fetch_add(1, Relaxed);
        }
        self.0[kind as usize].fetch_add(1, Relaxed);
    }

    /// One fewer, [`Lives::Asking`] last.
    fn fall(&self, kind: Lives) {
        self.0[kind as usize].fetch_sub(1, Relaxed);
        if kind.asks() {
            self.0[Lives::Asking as usize].fetch_sub(1, Relaxed);
        }
    }

    /// These counts as they stand, in counts of their own.
    fn taken(&self) -> Counts {
        Counts(std::array::from_fn(|kind| {
            self.0[kind].load(Relaxed).into()
        }))
    }
}

/// The counts a handle's objects raise, and those its draws and dispatches look at. A handle of the
/// device, each object that counts and each queue hold it, so an object outlives its program's last
/// handle and lowers what it raised.
#[derive(Debug)]
pub(crate) struct Program {
    /// What may be met through a handle by the functions a queue of it runs.
    live: Counts,
    kind: Kind,
}

/// Whose a [`Program`] is.
#[derive(Debug)]
enum Kind {
    /// The device's own handle's: its objects count for every program, and its counts hold every
    /// program's objects beside them.
    Everyone(Mutex<Common>),
    /// One program's, with [`Everyone`](Self::Everyone)'s.
    One(Arc<Program>),
    /// The consumer's own, whose objects no handle of any program names, with
    /// [`Everyone`](Self::Everyone)'s.
    Host(Arc<Program>),
}

/// What every program counts.
#[derive(Debug, Default)]
struct Common {
    /// The objects made through the device's own handle alone, which a program made later starts
    /// from.
    counts: Counts,
    /// The programs made. Those gone leave it as the next is made, so it holds at most one more
    /// than the most that lived at once.
    programs: Vec<Weak<Program>>,
}

impl Program {
    /// The device's own handle's, of a new device.
    pub(crate) fn everyone() -> Arc<Program> {
        Arc::new(Program {
            live: Counts::default(),
            kind: Kind::Everyone(Mutex::default()),
        })
    }

    /// The consumer's own, where `self` is [`everyone`](Self::everyone)'s.
    pub(crate) fn host(self: &Arc<Program>) -> Arc<Program> {
        Arc::new(Program {
            live: Counts::default(),
            kind: Kind::Host(Arc::clone(self)),
        })
    }

    /// A new program's, where `self` is [`everyone`](Self::everyone)'s: it starts from what lives of
    /// every program's.
    pub(crate) fn one(self: &Arc<Program>) -> Arc<Program> {
        let mut common = self.common().expect("the device's own counts");
        let program = Arc::new(Program {
            live: common.counts.taken(),
            kind: Kind::One(Arc::clone(self)),
        });
        common.programs.retain(|of| of.strong_count() > 0);
        common.programs.push(Arc::downgrade(&program));
        program
    }

    /// What every program counts, locked, where these are [`everyone`](Self::everyone)'s.
    fn common(&self) -> Option<MutexGuard<'_, Common>> {
        match &self.kind {
            Kind::Everyone(common) => Some(common.lock().unwrap_or_else(PoisonError::into_inner)),
            Kind::One(_) | Kind::Host(_) => None,
        }
    }

    /// The live objects of `kind` a function of the program may reach through a handle.
    #[inline]
    pub(crate) fn live(&self, kind: Lives) -> u64 {
        self.live.0[kind as usize].load(Relaxed)
    }

    /// Whether the content of a state of the program made now holds the map of extended-range
    /// textures ([`Kinds::maps`](crate::kernel_map::Chroma)): while a texture that needs it lives
    /// ([`Lives::Coded`]), and always where the state cannot be lowered again for a draw or dispatch
    /// that may read one (not `lowers`).
    pub(crate) fn extended(&self, lowers: bool) -> bool {
        !lowers || self.live(Lives::Coded) != 0
    }

    /// One more live object of `kind`, made through a handle of this program, and in the device's
    /// gauge of it.
    pub(crate) fn rise(&self, counters: &Counters, kind: Lives) {
        if let Some(gauge) = kind.gauge() {
            counters.rise(gauge);
        }
        self.each(|counts| counts.rise(kind));
    }

    /// One fewer that [`rise`](Self::rise) counted.
    pub(crate) fn fall(&self, counters: &Counters, kind: Lives) {
        if let Some(gauge) = kind.gauge() {
            counters.fall(gauge);
        }
        self.each(|counts| counts.fall(kind));
    }

    /// Runs `count` on each of the counts an object of this program is in: its program's and the
    /// device's own, or, of the device's own, every program's too. The lock is what has a program
    /// made meanwhile count it once.
    fn each(&self, count: impl Fn(&Counts)) {
        match &self.kind {
            Kind::Host(_) => {}
            Kind::One(everyone) => {
                count(&self.live);
                count(&everyone.live);
            }
            Kind::Everyone(_) => {
                let common = self.common().expect("the device's own counts");
                count(&common.counts);
                count(&self.live);
                for program in common.programs.iter().filter_map(Weak::upgrade) {
                    count(&program.live);
                }
            }
        }
    }

    /// Whose an indirect command buffer made through a handle of this program is, and whose a
    /// function of its queues that copies commands looks at: every program's for the consumer's own.
    pub(crate) fn of_commands(self: &Arc<Program>) -> &Arc<Program> {
        match &self.kind {
            Kind::Host(everyone) => everyone,
            Kind::Everyone(_) | Kind::One(_) => self,
        }
    }

    /// For the tests: the programs the device's own counts still list.
    #[cfg(test)]
    pub(crate) fn listed(&self) -> usize {
        self.common().map_or(0, |common| common.programs.len())
    }
}

/// What a texture counts for a program that did not make it and took a handle of it
/// ([`Texture::in_program`](crate::Texture::in_program)), whose functions may name it from then on,
/// until the texture goes or the program has. No gauge of the device counts it: its maker's does.
#[derive(Debug)]
pub(crate) struct Lent {
    to: Weak<Program>,
    /// The device's own handle's counts, which hold it too and outlive the program's.
    everyone: Arc<Program>,
    kinds: Vec<Lives>,
}

impl Lent {
    /// A texture of `kinds`, to `program`; `None` for the consumer's own, which counts nothing.
    pub(crate) fn new(program: &Arc<Program>, kinds: Vec<Lives>) -> Option<Lent> {
        let everyone = match &program.kind {
            Kind::Everyone(_) => program,
            Kind::One(everyone) => everyone,
            Kind::Host(_) => return None,
        };
        for &kind in &kinds {
            program.each(|counts| counts.rise(kind));
        }
        Some(Lent {
            to: Arc::downgrade(program),
            everyone: Arc::clone(everyone),
            kinds,
        })
    }

    /// Whether it is to `program`.
    pub(crate) fn is_to(&self, program: &Arc<Program>) -> bool {
        std::ptr::eq(self.to.as_ptr(), Arc::as_ptr(program))
    }

    /// Whether the program it is to has gone, with every handle, queue and object of it.
    pub(crate) fn ended(&self) -> bool {
        self.to.strong_count() == 0
    }
}

impl Drop for Lent {
    fn drop(&mut self) {
        let program = self.to.upgrade();
        for &kind in &self.kinds {
            match &program {
                Some(program) => program.each(|counts| counts.fall(kind)),
                None => self.everyone.live.fall(kind),
            }
        }
    }
}
