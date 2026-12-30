//! Visibility results (`setVisibilityResultMode:offset:`): the occlusion queries a render encoder
//! counts its draws in, the writes of their results into the pass's visibility result buffer,
//! and the pools the queries come from.
//!
//! Each `Boolean` or `Counting` mode set starts a segment, which the next mode set or the
//! encoder's end ends. A segment counts its draws in occlusion queries, a `Counting` one's precise
//! (`VK_QUERY_CONTROL_PRECISE_BIT`, the floor's `occlusionQueryPrecise`), each begun in the pass's
//! rendering before a draw and ended in the same rendering: Vulkan's query begins and ends inside
//! one render pass instance. Its first query begins at its first draw; where the rendering ends
//! while a query counts (a memory barrier after draws that wrote memory, a move to the feedback
//! layout, a copy the encoder records between two draws), the query ends first, and the segment's
//! next draw begins the next query in the rendering begun again
//! (`Metrics::visibility_queries_split`). Before a by-region barrier the encoder records inside
//! the rendering, which orders a read at the fragments' own pixels, the query that counts ends too,
//! and the reading draw begins the next, so no query spans a barrier inside the rendering. The last query ends as the segment ends; a segment with
//! no draw begins and ends its query as it ends, which counts no sample. In a pass that goes on in
//! another rendering behind commands recorded later (`crate::render_encoder::chosen_states`), each
//! piece writes its own queries' sum, the first in the word's place and the others added to it.
//!
//! The segment's result is the sum of its queries' counts, which Metal's one count is; a
//! `Boolean` segment's queries, which are not precise, each give 0 where no sample passed and else
//! a nonzero word of the device's choice, and so does their sum. After the
//! pass's rendering ends, once each query is available (`VK_QUERY_RESULT_WAIT_BIT`):
//!
//! - **In place**, a segment of one query in a pass whose `visibilityResultType` is `Reset`:
//!   `vkCmdCopyQueryPoolResults` writes its 64-bit count into the visibility result buffer at its
//!   offset, one copy for each run of such segments whose offsets follow each other by 8 bytes
//!   and whose queries follow each other in one pool. A mode with no draw writes 0, as Metal
//!   writes it.
//! - **Summed**, every other segment: a segment of several queries, and each segment of an
//!   `Accumulate` pass. Its queries' counts are copied into the ring, one barrier follows, and the
//!   device's sum kernel (`metal2vulkan::pipeline::OwnKernel::VisibilityResults`) adds them and
//!   puts the sum into the word at the segment's offset: in place of it in a `Reset` pass; in an
//!   `Accumulate` pass a `Counting` sum into its low 32 bits, which wrap, its high 32 bits kept,
//!   and a `Boolean` one ORed into it, as an Apple M3 Max does (macOS 27.0.1). The records and the
//!   counts lie in pages of the ring ([`PAGE`] bytes each, [`Sums`]), one dispatch a page, taken
//!   as the segments' queries are taken, so the encoder's end, which cannot fail, takes no memory;
//!   a segment whose counts outgrow a page goes on in the next, its later record adding to the
//!   word, a barrier between the two dispatches (`Metrics::visibility_results_summed`).
//!
//! Two copies whose results lie in one line of memory ([`LINE`]), one of them of several results,
//! have a barrier between them ([`Lines`]), though Vulkan asks none for bytes apart: a driver may
//! make the copy of many results in a shader and that of a few on the command processor, and on an
//! Iris Xe (Mesa 26.2.6) the words of the second were lost where the first had written the same
//! line. A pass of one copy has none, and neither have copies of one result each beside others of
//! one.
//!
//! The pass's second barrier, recorded or owed, reaches every later command, and the segment's
//! end barrier the host where the buffer is Shared. An offset no mode of the encoder took keeps
//! its bytes.
//!
//! A command buffer takes its queries in order from pools of its own ([`Queries`]),
//! [`POOL_QUERIES`] a pool, which the device lends it ([`OcclusionPools`]); it gives them back as
//! it retires, or as it drops uncommitted, each query it took reset on the host first
//! (`hostQueryReset`, the floor's), so no command the GPU runs resets a query, and no work that
//! names a pool is pending while it is reset.

use crate::bound::Size;
use crate::command::Building;
use crate::counters::{Counters, Gauge, Metric};
use crate::device::{lock, Core};
use crate::error::Error;
use crate::pipeline::PUSH_STAGES;
use crate::record::Reach;
use crate::ring::{Reserved, CHUNK};
use crate::times;
use ash::vk;
use metal2vulkan::pipeline::{OwnKernel, VisibilityResults};
use std::collections::{HashMap, HashSet};
use std::sync::{Mutex, PoisonError};

#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
thread_local! {
    /// For the device tests: the control flags of each occlusion query the thread began.
    pub(crate) static BEGINS: std::cell::RefCell<Vec<vk::QueryControlFlags>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// The queries of an occlusion query pool.
pub(crate) const POOL_QUERIES: u32 = 256;

/// The most pools the device keeps free: a pool given back past them is destroyed.
pub(crate) const FREE_POOLS: usize = 16;

/// The bytes of a page of [`Sums`]: a chunk of the ring.
pub(crate) const PAGE: u64 = CHUNK;

/// How near each other the results of two copies may lie before a barrier stands between them:
/// inside one aligned set of these bytes. A bound of the source, the same on every device: Vulkan
/// states no size of a cache's line, and 256 is the greatest it lets a device's
/// `nonCoherentAtomSize` be, the bytes two ways to memory may take for one.
const LINE: u64 = 256;

/// An occlusion query: its pool and its index there.
#[derive(Clone, Copy)]
pub(crate) struct Query {
    pool: vk::QueryPool,
    index: u32,
}

/// The device's occlusion query pools that no command buffer holds: at most [`FREE_POOLS`], every
/// query of each reset. Every pool alive is counted ([`Gauge::OcclusionPools`]).
pub(crate) struct OcclusionPools {
    free: Mutex<Vec<vk::QueryPool>>,
}

impl OcclusionPools {
    pub(crate) fn new() -> OcclusionPools {
        OcclusionPools {
            free: Mutex::new(Vec::new()),
        }
    }

    /// A pool, every query reset: a free one, else a new one.
    ///
    /// Err: [`Error::Vulkan`] where the device makes none.
    fn take(&self, core: &Core) -> Result<vk::QueryPool, Error> {
        if let Some(pool) = lock(&self.free).pop() {
            return Ok(pool);
        }
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::OCCLUSION)
            .query_count(POOL_QUERIES);
        // SAFETY: the info is complete.
        let pool = unsafe { core.device.create_query_pool(&info, None) }
            .map_err(Error::vulkan("vkCreateQueryPool"))?;
        times::reset(&core.device, pool, 0, POOL_QUERIES);
        core.counters.rise(Gauge::OcclusionPools);
        Ok(pool)
    }

    /// Takes back `pool`, whose first `used` queries a command buffer took, once no work that
    /// names it is pending: those queries reset on the host, and the pool kept free, or destroyed
    /// where [`FREE_POOLS`] are.
    fn give_back(&self, core: &Core, pool: vk::QueryPool, used: u32) {
        times::reset(&core.device, pool, 0, used);
        let mut free = lock(&self.free);
        if free.len() < FREE_POOLS {
            free.push(pool);
            return;
        }
        drop(free);
        // SAFETY: no pending work names the pool, and no call reads it.
        unsafe { core.device.destroy_query_pool(pool, None) };
        core.counters.fall(Gauge::OcclusionPools);
    }

    /// At the device's teardown, once it is idle: destroys every free pool.
    pub(crate) fn destroy(&mut self, device: &ash::Device, counters: &Counters) {
        let free = self.free.get_mut().unwrap_or_else(PoisonError::into_inner);
        for pool in free.drain(..) {
            // SAFETY: the device is idle, and no call reads the pool.
            unsafe { device.destroy_query_pool(pool, None) };
            counters.fall(Gauge::OcclusionPools);
        }
    }
}

/// A command buffer's occlusion queries: the pools it took, in order, and how many of the last
/// one's queries it took.
#[derive(Default)]
pub(crate) struct Queries {
    pools: Vec<vk::QueryPool>,
    next: u32,
}

impl Queries {
    /// The next query: of the last pool taken, or the first of a pool taken now where every one
    /// of that pool's is taken.
    ///
    /// Err: [`Error::Vulkan`] where the device makes no pool.
    pub(crate) fn take(&mut self, core: &Core) -> Result<Query, Error> {
        let pool = match self.pools.last() {
            Some(&pool) if self.next < POOL_QUERIES => pool,
            _ => {
                let pool = core.occlusion.take(core)?;
                self.pools.push(pool);
                self.next = 0;
                pool
            }
        };
        self.next += 1;
        Ok(Query {
            pool,
            index: self.next - 1,
        })
    }

    /// As its command buffer retires, or drops uncommitted: gives every pool back to the device,
    /// each query it took reset.
    pub(crate) fn give_back(self, core: &Core) {
        let last = self.pools.len().saturating_sub(1);
        for (at, pool) in self.pools.into_iter().enumerate() {
            let used = match at == last {
                true => self.next,
                false => POOL_QUERIES,
            };
            core.occlusion.give_back(core, pool, used);
        }
    }
}

/// A render encoder's visibility results: the segment of the mode set last, the segments ended
/// whose one count the pass copies in place, and the sums of the others.
#[derive(Default)]
pub(crate) struct Results {
    /// Whether the pass's `visibilityResultType` is `Accumulate`: every segment's result is
    /// summed into its word.
    accumulate: bool,
    /// The `Boolean` or `Counting` mode set last, where no mode set or end of the encoder ended
    /// it.
    segment: Option<Segment>,
    /// The segments ended that the pass copies in place, each its offset and its one query, in
    /// order.
    copied: Vec<(u64, Query)>,
    /// The summed segments' records and counts, from the first: none in an encoder that sums
    /// nothing, which keeps the encoder small.
    sums: Option<Box<Sums>>,
    /// The offsets the encoder's modes took.
    taken: HashSet<u64>,
}

/// An open segment.
struct Segment {
    offset: u64,
    /// Whether its mode is `Counting`, whose result each draw's passing samples add to.
    counted: bool,
    /// Its query that the next draw begins, or that one began and the segment's end ends; none
    /// since the rendering's end ended its last, until its next draw.
    query: Option<(Query, bool)>,
    /// Whether its result is summed: its record is the last of [`Sums`], every query it took
    /// counted there.
    summed: bool,
}

impl Results {
    /// The visibility results of a pass whose `visibilityResultType` is `Accumulate` where
    /// `accumulate`, else `Reset`.
    pub(crate) fn new(accumulate: bool) -> Results {
        Results {
            accumulate,
            ..Results::default()
        }
    }

    /// Whether the pass's `visibilityResultType` is `Accumulate`: its results read the buffer's
    /// words as well as writing them.
    pub(crate) fn accumulates(&self) -> bool {
        self.accumulate
    }

    /// Whether a mode of the encoder took `offset`.
    pub(crate) fn taken(&self, offset: u64) -> bool {
        self.taken.contains(&offset)
    }

    /// Whether no mode of the encoder started a segment in its command buffer: one started is
    /// open, or ended to be copied, or summed.
    pub(crate) fn is_empty(&self) -> bool {
        self.segment.is_none() && self.copied.is_empty() && self.sums.is_none()
    }

    /// The results of an encoder that goes on in another rendering behind this one's end: none yet,
    /// every offset taken still taken. The mode set, whose result this one's end writes summed
    /// ([`split`](Self::split)), goes on: its next draw takes a query, whose count is added to the
    /// word.
    pub(crate) fn continued(&self) -> Results {
        Results {
            accumulate: self.accumulate,
            segment: (self.segment.as_ref()).map(|segment| Segment {
                offset: segment.offset,
                counted: segment.counted,
                query: None,
                summed: true,
            }),
            taken: self.taken.clone(),
            ..Results::default()
        }
    }

    /// Whether a mode's segment is open, its query to end inside the rendering
    /// ([`end`](Self::end)).
    pub(crate) fn open(&self) -> bool {
        self.segment.is_some()
    }

    /// Whether a query counts the draws: begun in the rendering, it ends there, before the
    /// rendering ends ([`pause`](Self::pause)).
    pub(crate) fn counting(&self) -> bool {
        matches!(&self.segment, Some(s) if matches!(s.query, Some((_, true))))
    }

    /// Whether the open segment's next draw takes a query: the rendering's end ended its last.
    pub(crate) fn paused(&self) -> bool {
        matches!(&self.segment, Some(s) if s.query.is_none())
    }

    /// How a segment's sum goes into its word (`VisibilityResults`'s codes): in an `Accumulate`
    /// pass (`accumulate`) a `Counting` one (`counted`) into the word's low 32 bits and a
    /// `Boolean` one ORed; in a `Reset` pass in place of the word, or, `continued` past a page,
    /// added to what the record before wrote.
    fn how(accumulate: bool, counted: bool, continued: bool) -> u32 {
        match (accumulate, counted, continued) {
            (true, true, _) => VisibilityResults::ADD_LOW,
            (true, false, _) => VisibilityResults::OR,
            (false, _, false) => VisibilityResults::WRITE,
            (false, _, true) => VisibilityResults::ADD,
        }
    }

    /// A segment of `query` at `offset` starts, of mode `Counting` where `counted`, the segment
    /// before ended first ([`end`](Self::end)); in an `Accumulate` pass its record is made, before
    /// anything ends, so a failure leaves the encoder's modes as they were.
    ///
    /// Err: [`Error::Translation`] or [`Error::Vulkan`] where the sum kernel cannot be made;
    /// [`Error::Vulkan`] where the ring takes no page.
    ///
    /// # Safety
    ///
    /// As [`end`](Self::end).
    pub(crate) unsafe fn start(
        &mut self,
        building: &mut Building,
        core: &Core,
        command: vk::CommandBuffer,
        (offset, query, counted): (u64, Query, bool),
    ) -> Result<(), Error> {
        if self.accumulate {
            let how = Results::how(true, counted, false);
            (self.sums.get_or_insert_default()).open(building, core, (offset, how), query)?;
        }
        // SAFETY: by the caller.
        unsafe { self.end(&core.device, command) };
        self.taken.insert(offset);
        self.segment = Some(Segment {
            offset,
            counted,
            query: Some((query, false)),
            summed: self.accumulate,
        });
        Ok(())
    }

    /// Before the rendering ends while a query counts ([`counting`](Self::counting)): the segment's
    /// result summed from here, its record made with its query's count, begun or not, where it was
    /// to be copied in place. Nothing where it has no query or is summed.
    ///
    /// Err: as [`start`](Self::start).
    pub(crate) fn split(&mut self, building: &mut Building, core: &Core) -> Result<(), Error> {
        let Some(segment) = &mut self.segment else {
            return Ok(());
        };
        let (Some((query, _)), false) = (segment.query, segment.summed) else {
            return Ok(());
        };
        let how = Results::how(self.accumulate, segment.counted, false);
        (self.sums.get_or_insert_default()).open(building, core, (segment.offset, how), query)?;
        segment.summed = true;
        Ok(())
    }

    /// After [`split`](Self::split): ends the query that counts the draws, counted in
    /// [`Metrics::visibility_queries_split`](crate::Metrics::visibility_queries_split), as the
    /// rendering ends. The segment's next draw begins the next query
    /// ([`resume`](Self::resume)). Nothing where no query counts.
    ///
    /// # Safety
    ///
    /// `command` is inside the pass's rendering, and keeps the query's pool until it retires.
    pub(crate) unsafe fn pause(
        &mut self,
        building: &mut Building,
        device: &ash::Device,
        command: vk::CommandBuffer,
    ) {
        let Some(segment) = &mut self.segment else {
            return;
        };
        let Some((query, true)) = segment.query else {
            return;
        };
        debug_assert!(
            segment.summed,
            "a query split only once its segment is summed"
        );
        // SAFETY: by the caller; the query is active.
        unsafe { device.cmd_end_query(command, query.pool, query.index) };
        segment.query = None;
        building.count(Metric::VisibilityQueriesSplit);
    }

    /// Before the draw that a paused segment's next query counts ([`paused`](Self::paused)):
    /// `query`, its count summed, for the draw to begin.
    ///
    /// Err: [`Error::Vulkan`] where the ring takes no page.
    pub(crate) fn resume(
        &mut self,
        building: &mut Building,
        core: &Core,
        query: Query,
    ) -> Result<(), Error> {
        let Some(segment) = &mut self.segment else {
            return Ok(());
        };
        let continued = Results::how(self.accumulate, segment.counted, true);
        let place = (segment.offset, continued);
        (self.sums.get_or_insert_default()).count(building, core, place, query)?;
        segment.query = Some((query, false));
        Ok(())
    }

    /// Before a draw: begins the segment's query where no draw of it began it.
    ///
    /// # Safety
    ///
    /// `command` is inside the pass's rendering, and keeps the query's pool until it retires.
    pub(crate) unsafe fn draw(&mut self, device: &ash::Device, command: vk::CommandBuffer) {
        if let Some(Segment {
            query: Some((query, begun @ false)),
            counted,
            ..
        }) = &mut self.segment
        {
            // SAFETY: by the caller; the query was reset on the host before any submission of it,
            // and no other query is active.
            unsafe { begin(device, command, *query, *counted) };
            *begun = true;
        }
    }

    /// Ends the segment, where one is: its query, begun first where no draw began it, so it
    /// counts no sample; nothing where the rendering's end ended its last query and no draw took
    /// another.
    ///
    /// # Safety
    ///
    /// As [`draw`](Self::draw).
    pub(crate) unsafe fn end(&mut self, device: &ash::Device, command: vk::CommandBuffer) {
        let Some(segment) = self.segment.take() else {
            return;
        };
        let Some((query, begun)) = segment.query else {
            return;
        };
        // SAFETY: by the caller; a query no draw began is reset, and no other is active.
        unsafe {
            if !begun {
                begin(device, command, query, segment.counted);
            }
            device.cmd_end_query(command, query.pool, query.index);
        }
        if !segment.summed {
            self.copied.push((segment.offset, query));
        }
    }

    /// After the pass's rendering: writes each segment's result into the visibility result
    /// buffer, `buffer` from byte `at` of it, as the module's documentation says: one
    /// `vkCmdCopyQueryPoolResults` for each run of segments copied in place whose offsets and
    /// queries follow each other; then each page of sums its records and its counts' copies, one
    /// barrier, and one dispatch of the sum kernel a page, a barrier between two.
    ///
    /// # Safety
    ///
    /// Every segment ended ([`end`](Self::end)); `command` is the current segment's, records
    /// outside any rendering and keeps the buffer until it retires; `at` plus each offset is a
    /// multiple of 8 whose 8 bytes lie in `buffer`, whose device address is `address`.
    pub(crate) unsafe fn write(
        &self,
        building: &mut Building,
        core: &Core,
        command: vk::CommandBuffer,
        (buffer, at, address): (vk::Buffer, u64, u64),
    ) {
        // SAFETY: by the caller; the queries are ended.
        unsafe { copy(building, &core.device, command, (buffer, at), &self.copied) };
        if let Some(sums) = &self.sums {
            // SAFETY: by the caller.
            unsafe { sums.write(building, core, command, address) };
        }
    }
}

/// The runs of `results` (an offset and its query each, in order) whose offsets follow each other
/// by 8 bytes and whose queries follow each other in one pool: each run's first query, its
/// queries and its first offset.
fn runs(results: &[(u64, Query)]) -> impl Iterator<Item = (Query, u32, u64)> + '_ {
    let mut results = results.iter().peekable();
    std::iter::from_fn(move || {
        let &(offset, first) = results.next()?;
        let mut count = 1;
        while let Some(&&(next, query)) = results.peek() {
            let follows = query.pool == first.pool
                && query.index == first.index + count
                && next == offset + 8 * u64::from(count);
            if !follows {
                break;
            }
            count += 1;
            results.next();
        }
        Some((first, count, offset))
    })
}

/// Copies the counts of `results` into `buffer`, each at its offset from byte `at`, one
/// `vkCmdCopyQueryPoolResults` for each of their runs ([`runs`]), a barrier between two whose
/// results share a line ([`Lines`]).
///
/// # Safety
///
/// Every query of `results` is ended; `command` is `building`'s current segment's, records outside
/// any rendering and keeps the pools and the buffer until it retires; `at` plus each offset is a
/// multiple of 8 whose 8 bytes lie in `buffer`.
unsafe fn copy(
    building: &mut Building,
    device: &ash::Device,
    command: vk::CommandBuffer,
    (buffer, at): (vk::Buffer, u64),
    results: &[(u64, Query)],
) {
    let flags = vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT;
    let mut lines = Lines::default();
    let mut runs = runs(results).peekable();
    while let Some((first, count, offset)) = runs.next() {
        let to = at + offset;
        if lines.shares(to, count) {
            building.barrier(command, Reach::Commands, Metric::OtherBarriers);
            lines = Lines::default();
        }
        // SAFETY: by the caller; the run lies in its pool.
        unsafe {
            device.cmd_copy_query_pool_results(
                command,
                first.pool,
                first.index,
                count,
                buffer,
                to,
                8,
                flags,
            )
        };
        building.wrote_memory();
        if runs.peek().is_some() {
            lines.wrote(to, count);
        }
    }
}

/// The lines of memory ([`LINE`]) the copies since the last barrier wrote, and whether one of
/// several results did.
#[derive(Default)]
struct Lines(HashMap<u64, bool>);

impl Lines {
    /// The lines of `count` results from byte `at`.
    fn of(at: u64, count: u32) -> std::ops::RangeInclusive<u64> {
        at / LINE..=(at + 8 * u64::from(count) - 1) / LINE
    }

    /// Whether a copy of `count` results to byte `at` needs a barrier before it: one before wrote
    /// into a line of its, and either is of several results.
    fn shares(&self, at: u64, count: u32) -> bool {
        !self.0.is_empty()
            && Lines::of(at, count)
                .any(|line| (self.0.get(&line)).is_some_and(|&several| several || count > 1))
    }

    /// Notes such a copy.
    fn wrote(&mut self, at: u64, count: u32) {
        for line in Lines::of(at, count) {
            *self.0.entry(line).or_default() |= count > 1;
        }
    }
}

/// The summed segments of a pass ([`VisibilityResults`]'s records): pages of the ring, each its
/// records and their counts' queries, every query a record counts taken and ended.
#[derive(Default)]
struct Sums {
    pages: Vec<Page>,
    /// The queries the records count, in order: each record's are a run of them.
    queries: Vec<Query>,
    /// The sum kernel's pipeline, made at the first record.
    pipeline: Option<vk::Pipeline>,
}

/// A page of sums: its ring bytes, its records, and how many bytes they and their counts take.
struct Page {
    reserved: Reserved,
    records: Vec<Record>,
    used: u64,
}

/// A record: the offset of its result's word, how the sum goes into it, and its counts' queries,
/// `Sums::queries[first..first + count]`.
struct Record {
    offset: u64,
    how: u32,
    first: usize,
    count: u32,
}

/// The bytes a record and one count take of a page.
const RECORD: u64 = VisibilityResults::RECORD as u64;
const COUNT: u64 = 8;

impl Sums {
    /// A record of the word at `offset`, `how`, whose first count is `query`'s: in the last page,
    /// or in a page taken now where it has no room.
    fn open(
        &mut self,
        building: &mut Building,
        core: &Core,
        (offset, how): (u64, u32),
        query: Query,
    ) -> Result<(), Error> {
        if self.pipeline.is_none() {
            self.pipeline = Some(core.own.pipeline(core, OwnKernel::VisibilityResults)?);
        }
        let room = (self.pages.last()).is_some_and(|page| page.used + RECORD + COUNT <= PAGE);
        if !room {
            self.pages.push(Page {
                reserved: building.reserve_ring(PAGE)?,
                records: Vec::new(),
                used: 0,
            });
        }
        let page = (self.pages.last_mut()).expect("a page");
        page.used += RECORD + COUNT;
        page.records.push(Record {
            offset,
            how,
            first: self.queries.len(),
            count: 1,
        });
        self.queries.push(query);
        Ok(())
    }

    /// `query`'s count for the last record: in a new page where the last has no room, in a record
    /// there of the same word, `continued`.
    fn count(
        &mut self,
        building: &mut Building,
        core: &Core,
        (offset, continued): (u64, u32),
        query: Query,
    ) -> Result<(), Error> {
        match self.pages.last_mut() {
            Some(page) if page.used + COUNT <= PAGE => {
                page.used += COUNT;
                (page.records.last_mut()).expect("a record").count += 1;
                self.queries.push(query);
                Ok(())
            }
            _ => self.open(building, core, (offset, continued), query),
        }
    }

    /// After the pass's rendering, where it has pages: writes each page's records and copies its
    /// counts ([`copy`]), then one barrier, and one dispatch a page with a barrier between two, each
    /// record naming the word at its offset from the buffer's `address`.
    ///
    /// # Safety
    ///
    /// As [`Results::write`].
    unsafe fn write(
        &self,
        building: &mut Building,
        core: &Core,
        command: vk::CommandBuffer,
        address: u64,
    ) {
        let Some(pipeline) = self.pipeline.filter(|_| !self.pages.is_empty()) else {
            return;
        };
        let device = &core.device;
        for page in &self.pages {
            // The records from byte 0, then their counts, in order.
            let mut at = RECORD * page.records.len() as u64;
            let mut held = Vec::new();
            for (n, record) in page.records.iter().enumerate() {
                let mut bytes = Vec::with_capacity(RECORD as usize);
                bytes.extend((address + record.offset).to_le_bytes());
                bytes.extend((page.reserved.placed.address + at).to_le_bytes());
                bytes.extend(record.count.to_le_bytes());
                bytes.extend(record.how.to_le_bytes());
                // SAFETY: the record lies in the page, whose records and counts `open` and
                // `count` kept within it, and the command buffer still records.
                unsafe { page.reserved.write(RECORD * n as u64, &bytes) };
                let queries = &self.queries[record.first..][..record.count as usize];
                held.extend(
                    (queries.iter().enumerate()).map(|(k, &query)| (at + COUNT * k as u64, query)),
                );
                at += COUNT * u64::from(record.count);
            }
            let to = (page.reserved.placed.buffer, page.reserved.placed.offset);
            // SAFETY: by the caller; the queries are ended, and their counts lie in the page,
            // which the command buffer keeps until it retires.
            unsafe { copy(building, device, command, to, &held) };
        }
        building.barrier(command, Reach::Commands, Metric::OtherBarriers);
        for (n, page) in self.pages.iter().enumerate() {
            if n > 0 {
                building.barrier(
                    command,
                    Reach::Dispatches { indirect: false },
                    Metric::OtherBarriers,
                );
            }
            let push = page.reserved.placed.address.to_le_bytes();
            // SAFETY: by the caller; the pipeline is the device's, of its layout, the kernel's
            // push field lies in the layout's one push range, of `PUSH_STAGES`, and its block in
            // the ring, which the command buffer keeps until it retires.
            unsafe {
                building.bind_compute(core, command, (pipeline, Size::Whole, false));
                if building.push_needed(&push) {
                    device.cmd_push_constants(command, core.layout, PUSH_STAGES, 0, &push);
                }
                device.cmd_dispatch(command, page.records.len() as u32, 1, 1);
            }
            building.wrote_memory();
            building.count_by(Metric::VisibilityResultsSummed, page.records.len() as u64);
        }
    }
}

/// Begins `query`, precise for a mode that is `Counting` (`counted`): a `Boolean` mode asks
/// whether a sample passed, which a query that is not precise answers, at the least cost the
/// device has for it.
///
/// # Safety
///
/// `command` is inside a rendering, and keeps the query's pool until it retires; the query is
/// reset, and no other occlusion query is active.
unsafe fn begin(device: &ash::Device, command: vk::CommandBuffer, query: Query, counted: bool) {
    let control = match counted {
        true => vk::QueryControlFlags::PRECISE,
        false => vk::QueryControlFlags::empty(),
    };
    #[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
    BEGINS.with(|begins| begins.borrow_mut().push(control));
    // SAFETY: by the caller; the floor enables `occlusionQueryPrecise`.
    unsafe { device.cmd_begin_query(command, query.pool, query.index, control) };
}
