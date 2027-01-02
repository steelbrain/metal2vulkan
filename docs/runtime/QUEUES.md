# Queues, command buffers and events

- `Device::new_command_queue(max)` is `newCommandQueueWithMaxCommandBufferCount:`
  (`newCommandQueue` is 64). Every queue submits to the device's one `VkQueue`.
  `CommandQueue::command_buffer` waits, as Metal does, while `max` of the queue's command buffers
  are made and not yet completed. Whatever `max` is, a queue keeps the emptied lists of at most 64
  retired command buffers for its next ones.
- A `CommandBuffer` records at once, with no replay log. Event waits and signals split it into
  segments, one `VkCommandBuffer` each where it has commands. Each ends with one global memory
  barrier: its writes are visible to every later command, and later commands run after its own,
  as Metal orders a queue's command buffers. The barrier also reaches the host where the segment
  wrote Shared memory (a Shared buffer bound or declared for writing, a write through an address
  outside the dispatch's resources, or a blit copy or fill into a Shared buffer) or signals an
  event, so the host reads those writes once the
  command buffer completes or it sees the event, after the flushes and invalidates of [Shared
  memory's coherence](MEMORY.md#shared-memorys-coherence) ([Memory blocks and buffers](MEMORY.md)); a segment that wrote only Private memory leaves
  the host out. No segment starts with a barrier of its own; a blit copy records its own two
  (see [Blit encoders](BLIT-ENCODERS.md)).
  `enqueue` takes the command buffer's place in its queue, which one dropped with no commit keeps,
  as Metal keeps it, holding no handle of the device: what is behind it waits until an `abandon`
  or the device's teardown ends it. `commit` hands a command buffer to the submit
  thread and returns. A commit ends its command buffer's commands before it takes the device's
  work lock, which it holds only to take its number in the commit order and to capture the
  ranges named of the Managed buffers its encoders name; a commit refused after that end (the
  device quiesced, or its copy-in not made) leaves the command buffer refusing encoders as a
  committed one does, and a commit again submits it as it is. A committed command buffer holds no
  device handle.
- `CommandBuffer::reached_end` says whether the GPU has passed a command buffer's end, before its
  status can read completed: that waits for the completed handlers of its queue's earlier command
  buffers to return. It asks the driver by a host wait of no time, and waits for no thread of the
  runtime's to be done with a handler. Once it answers true, the host may read what the command
  buffer wrote to Shared memory, as at its completion. Metal has no counterpart.
- The submit thread passes what is ready to `vkQueueSubmit2` in the device's commit order, each
  queue's command buffers in groups: a submission holds at most sixteen command buffers of one
  queue, ahead of them the uploads of their commits (zero fills, texture copies and new textures'
  moves to their home layouts), and only its last submit info signals the progress semaphore. The
  calls made between two commits record into an upload of their own, which goes in the first
  submission whose last command buffer was committed after them: ahead of every command buffer
  committed after the call, and not in a submission whose command buffers were all committed before
  it, whenever the submit thread runs, but for one that goes after the host raised an event's value
  behind the call (`SharedEvent::set_signaled_value`): a command buffer that waits for that value
  runs after the call, whichever came first, its commit or the call, and the commands the CPU set of
  indirect command buffers go ahead of it with the uploads. A commit only takes its number; the
  first call after it begins the next upload, and the submission ends the last upload it carries
  with the one barrier that makes their writes visible and records the moves home of every texture
  they keep in one barrier, off the work lock. Consecutive command buffers that no event signal
  separates share one submit info, the uploads with the first: the GPU runs them in order either
  way, and a driver may pay for each info (the UHD 630's paid about 160 us apiece). `Metrics::submit_infos`
  counts the infos. The uploads not yet submitted record at most 4,096 calls and keep at most 64 MiB on their own account:
  the textures and blocks released while they held them. A call that finds them past either submits
  them and waits for them to complete before recording, so nothing grows without a commit. The
  release of a texture or a block they hold submits them at once, with no wait, so its memory goes
  back once they complete, with no later call, as Metal frees a released resource once no work uses
  it: at most one submission more for
  each upload that holds a released object. A block they hold for a Managed buffer's device copy
  goes so where that buffer is gone at the block's release; where it lives, the release submits
  nothing, the block goes back with a later submission, and its bytes count against the 64 MiB.
  `Metrics::held_releases` and `held_release_bytes` count every release they held, and
  `held_release_starts` those that were the first since they came to hold the object, each a
  submission it started. While a queue has room on the device's `VkQueue`,
  each of its command buffers goes at once, in one submission with the command buffers of its
  queue already committed behind it whose waits are all met, each the next in commit order over
  every queue, as many as a group takes (below; no more than four while none of the queue's
  command buffers retires); none waits for a commit that has not come. It has room while fewer than
  two of its submissions are not yet seen complete, and while fewer than three are whose expected
  GPU runs (below) behind the oldest, with the next's, sum to 16 ms or less; a run not yet known
  counts as past 16 ms. So a queue whose run is not yet known (none of its command buffers has
  retired with its GPU times) has room for two submissions, and its third command buffer waits for
  one seen complete. A queue keeps on the `VkQueue` no more than about 16 ms of work behind what
  runs, and one behind it always, and a command buffer of another queue committed later waits behind
  no more of it: for work within the 16 ms bound, about 16 ms of it; behind longer command buffers,
  up to two whole command buffers of it (Known gaps, below). Without room, the ones committed
  meanwhile are held in one group of at most sixteen, each scheduled as it joins; one the group does
  not take is held too, not yet in a group, scheduled as it would be in one (its waits met, in its
  queue's order, its scheduled handlers run: `Metrics::held_for_room`), and so are its queue's later
  command buffers. The held work goes when a completion leaves room (the completion thread wakes the
  submit thread as it retires; no commit or wait is needed), when the host is to wait for one of
  them (`wait_until_completed`, or `CommandQueue::send_now`, the hint for a wait the runtime does
  not see), or at teardown. Where nothing on the device completes for 15 s while a queue holds work
  so, the held work committed first goes without room, and more of it after each further 15 s: a
  driver may tell a lost device to a later submission alone (Known gaps, below).
  Waiting for a place in the queue sends nothing. A segment that signals
  an event ends its group, which goes at once as it is staged, and so does a presenting command
  buffer's last (see [Presenting](PRESENTING.md)); so a command buffer that signals an event, in any segment, is
  staged only once its queue has room for it, as one held for room behind it is, and a wait for its
  signal waits with it, while a presenting one has its queue go at once, through to it. The driver
  runs a submission's command buffers as one kernel job, which a job timeout ends as a whole
  (Linux's amdgpu ends a job past its timeout and resets the ring), so a group is bounded by its
  expected GPU run: a queue's expected run follows its command buffers' own GPU times as each
  retires (a longer one raises it at once, a shorter one halves the way toward it), and a command
  buffer joins a group only while the group's expected runs, summed, stay within 16 ms. One whose
  queue has no run yet, or that would take the sum past the bound, goes alone, the group held going
  first. The copies a commit makes into Managed buffers' device copies ([Memory blocks and buffers](MEMORY.md))
  are in no command buffer's GPU times, so their bytes add to the run expected of the command buffer
  they go ahead of, 16 MiB as 16 ms, here and in the room above (a fixed bound, Known gaps,
  below). The bound is tested again as the group goes, with the expected run as it then stands: a
  group past it goes member by member, one `vkQueueSubmit2` each, each signalling its own progress
  value, so each completes at its own end, not the last's. At most four command buffers join a group
  while none of the queue's retires, since they join on an expected run no completion has updated:
  in a replay stream on an RTX 3090, the most GPU time over four consecutive command buffers of a
  queue was 385.1 ms, within a quarter of amdgpu's default job timeout of 2,000 ms, and over sixteen
  1,536.6 ms. The thread holds a segment whose event waits are not met, and its queue's later
  command buffers behind it, while the segments before it run, so the host can see a signal the
  command buffer makes before its wait. Other queues go on. Each queue groups on its own count: a
  command buffer of a queue with nothing running is submitted at once, ahead of every command buffer
  committed after it on any queue, its part before an event wait included (of the groups that go at
  once, the one committed first goes first: on an M3 Max, a copy on another queue, committed after a
  command buffer that fills, waits for the event the copy then signals, and fills again, read the
  first fill and not the second), while one its queue holds, in a group or for room, may be passed
  by another queue's command buffer committed after it, which only a fence or an event then orders
  after it. Metal's hazard tracking orders such a pair against work already submitted, and no more.
  Recorded on an M3 Max with macOS 27.0.1, with tracked buffers and no fence, a blit fill on one
  queue and a copy of what it filled on another, committed after it, five runs each: where the
  fill's queue had nothing ahead of it, the copy read the fill, starting 0.004 to 0.065 ms after the
  fill ended (and likewise with compute dispatches); where the fill was committed behind one command
  buffer of long work on its queue or three, the copy read none of it, and behind one it reached the
  GPU about 1 ms before any of that queue's work. On a 2019 MacBook Pro, on its Radeon Pro 5300M, a
  second process's unrelated read completed 0.99 to 1.97 ms after its commit, beside about 160 ms of
  another process's work already submitted (8 busy command buffers, and a ninth committed by the
  call that submitted them), about 167 ms before that ninth; and a read of that process's shared
  surface completed after the surface's writer and 19.06 to 19.26 ms before the first of 4 command
  buffers the writer's process had committed after its write (committed: their `commit` had
  returned, which does not show Metal had submitted them). On the same Mac's Intel UHD 630 the two
  processes' command buffers ran first in, first out in all 18 rounds, controls included, so a read
  after its writer there is not told apart from that order (its busy command buffers ran 16.6
  falling to 10.8 ms, short of the 20 ms aimed at). The room above follows the 5300M's order, which
  these two GPUs alone were measured for: where Macs differ, the runtime takes the faster.
  `Scheduled` means the last segment is in a submission: passed to `vkQueueSubmit2`, or held, in a
  group or for room; a command buffer that presents a drawable is never held, and is scheduled once
  its submission has passed `vkQueueSubmit2` (see [Presenting](PRESENTING.md)). One that waits for an event's value
  whose signal is submitted, of an `Event` or a `SharedEvent`, is scheduled so too, while its
  commands wait on the GPU for the signaller's: every queue submits on the device's one `VkQueue`,
  so the signal's submission is earlier in its submission order, and the barrier ending each segment
  orders every later command after the signaller's, so no semaphore wait is submitted for an event's
  value. Apple's MTLCommandBuffer.h describes `Scheduled` as "All dependencies have been resolved
  and the command buffer has been scheduled for execution" (lines 47-48), and
  `encodeWaitForEvent:value:` as a command that "pauses execution of this command buffer until the
  specified event reaches a given value" (lines 405-406): execution pauses after scheduling. The M3
  Max does more for a shared event: recorded there, a command buffer behind a signal still running
  reads `Committed` with no handler where it waits for an `MTLSharedEvent`, and its queue's next
  command buffer with it, and `Scheduled` with its handler run where it waits for an `MTLEvent`. No
  documented Metal states that hold, and rt keeps none, so do not bring it back from a recording: it is an [accepted difference](../ACCEPTED-DIFFERENCES.md). A wait for a value that neither the host has set nor a
  submitted signal promises is held by the submit thread, its command buffer `Committed`, until one
  does: on the one `VkQueue` every queue submits to, a wait submitted ahead of its signal would hold
  the signal too. `Metrics::event_holds` counts those holds by length. A command buffer whose
  segments hold no commands, no event wait and no event signal takes no submission: the submit
  thread schedules it as it reaches it, and it completes with its queue's command buffer before it,
  in flight, or at once where that one has completed. Where that one is in a group held, it joins
  the group, which goes at once, so its completion waits only on submitted work. One that a Managed
  buffer's copy-in waits for as it reaches it ([Memory blocks and buffers](MEMORY.md)) takes the copy-in
  as its submission instead, and completes after it.
- `CommandBuffer::add_submitted_handler` has no Metal counterpart. A consumer that wants
  to commit a read on another queue can use it to learn when a writer's last segment has
  passed `vkQueueSubmit2`. The device has one Vulkan queue and each segment ends with a
  barrier that orders all it wrote before every later command of that queue. A scheduled
  writer can still be held for room. A submitted writer may still be running, so host reads
  still need completion.
  The submit thread runs submitted handlers itself, as the call returns, before the completed
  handlers and in no line (below): a handler of the queue that stays holds back none of them, and
  the command buffer's scheduled handlers may run before, beside or after them. Nothing of the
  device is submitted before one returns, so it does little: a signal, a wake, a commit. It may
  commit to any queue. A call of the device's in it that would wait, for any queue, is
  `Refusal::WaitOnOwnThread`, and one with nothing to wait for answers as elsewhere. An upload waits
  only where the uploads not yet submitted are full, a readback always. A buffer without GPU work
  runs these handlers as the submit thread reaches it, or as the group its queue holds goes. One
  that ends before its final segment is submitted drops them uncalled.
- What a program may count on of a command buffer's scheduled handlers: they run once it is
  scheduled, in the queue's commit order, one at a time, before its completed handlers; its status
  is `Scheduled` in them and its kernel times are set; and `wait_until_scheduled` returns once they
  have returned, as Metal's does (Apple's page for `waitUntilScheduled` names both events, the
  command buffer scheduled and its scheduled handlers invoked). They do not hold its submission
  back, so its work may already run on the GPU as they do, as on Metal. One that presents a drawable
  is scheduled once its submission has passed `vkQueueSubmit2`; one that ends without a submission
  runs them as it retires.
- The completion side retires command buffers as the progress semaphore reaches them, a submission's
  in commit order: each one's status, the blocks it kept and its place in the queue, then its
  completed handlers, then what it used goes back: its timestamp queries are reset, and its
  parameter ring chunks, occlusion query pools and descriptor sets go back. A wait for its
  completion (`wait_until_completed`) returns after that, before the handlers of the queue's later
  ones begin. The round's command pools, those of the runtime's own uploads and copy-ins too, are
  reset once its last handler and listener returned, but one that stays: the reset of a long command buffer's takes as
  long as its commands are many (with 2 MiB of them 0.15 to 0.18 ms on a Radeon 780M and 0.06 to
  0.09 ms on an RX 7900 XTX, RADV, Mesa 26.3.2), and no wait and no handler of the round stands
  behind it. The next round begins after it. So a program that commits one command buffer at a time
  and waits for each takes two recorders in turn, where a later commit finds the earlier one's pool
  not yet reset.
- One thread of the completion side leads: at first the completion thread. With work in flight it
  waits for the progress semaphore to reach the oldest of it, one semaphore in one
  `vkWaitSemaphores`, a tenth of a second at a time: a wait for any of several, which could end for
  the host too, spins in a driver that has no such wait of its own. What the host makes due
  meanwhile (a scheduled handler, a listener a host value reaches, a command buffer with nothing for
  the GPU and nothing ahead of it, a loss) a standby, at first the host thread `m2v-host`, runs at
  once in its place.
- Scheduled and completed handlers of one queue run one at a time, in one line, as on Metal: a
  scheduled handler where the command buffer is scheduled, a completed one where it completed. A handler that
  does not return holds back its own queue alone: the queue's later command buffers still run on the
  GPU, keep their status (`Committed` for one not yet scheduled as the handler began), run no
  handler, and give nothing back, their places in the queue included, until it returns; every other
  queue's go on. The device's listeners are one line of their own, where Metal gives each
  `MTLSharedEventListener` its own dispatch queue: a listener that does not return holds back the
  other listeners of the device, and no handler. Between two queues' handlers no order is kept, as
  Metal keeps none, a command buffer that waited on the GPU for the other queue's included: that one
  reads `Completed` in its handlers, and may have its own still to run. Behind a handler of its own
  queue that still runs it reads short of `Completed` there too, as a command buffer behind a handler
  does on Metal. A handler no longer runs once a wait for its command buffer returned.
- A handler runs on the thread that has it due, without waking another, but for a scheduled handler
  while the leading thread waits on the GPU or is inside the driver, reading what completed work
  left, which wakes the standby. Where the leading thread's own
  handler runs on for 10 to 20 ms with something else due, in flight or handed in, the standby leads
  from then on, so what another queue completes meanwhile is seen up to that much later. It sleeps
  that time once, asked as the handler begins or as the other work comes, and not at all while
  nothing can be held back. The thread the handler was on ends its queue's line and stands by. There
  is always a standby while handlers run: one is started (`m2v-standby`) where none is left, and
  ends once another has slept beside it for a second. The completion side has at most 64 threads
  (`complete::COMPLETION_THREADS`), so with 64 handlers inside at once that do not return nothing of
  the device completes until one does: a known gap. In this section "the completion thread" is
  whichever thread runs the round.
- A scheduled or a completed handler, and a listener, may make every call a program makes elsewhere,
  as on Metal (the conformance cases `calls-inside-a-scheduled-handler`, `calls-inside-a-completed-handler` and
  `calls-inside-a-listener-block`): a commit on any queue, an upload, a readback, and a wait for what
  another queue does or for a shared event's value, a signal of its own queue's later command buffer
  included. As such a wait begins, a standby leads at once, not 10 to 20 ms later.
- What a handler's own queue does only once it returned, no wait inside it ends for: a completion of
  that queue, its later command buffers' scheduled handlers, and a place in it where its maximum
  count are made and not yet completed. Metal's wait never returns there; the runtime's is
  `Refusal::WaitOnOwnThread` at once, and one already met answers at once (`wait_until_completed` for
  the handler's own command buffer in its completed handler, which on Metal never returns).
  `Device::wait_idle`, while a command buffer is in flight, and `Device::settle_managed_copies`, which
  have no Metal counterpart, are refused the same way in any handler or listener. Two handlers of two queues that each wait for
  the other's command buffer never return, as on Metal.
- A command buffer of a group is seen complete with the group's last: up to the GPU time of the
  fifteen after it late. Only a queue without room holds a group; one with room sends its next
  command buffer with those already committed and ready behind it, at most four while none of
  its command buffers retires. Without a wait or a hint, the lateness grows only while the queue
  has no room, and the completion that leaves room sends the group (the measured lateness is
  under "Known gaps"). A command buffer ended while its queue holds a group joins it, and retires in
  its place; the group goes at once.
- A command buffer's times, its GPU times included, are nanoseconds of one host clock,
  `host_time()`: `CLOCK_MONOTONIC` on Linux and other Unix systems, `CLOCK_MONOTONIC_RAW` on
  macOS and the performance counter on Windows, each the host time domain a device with clock
  calibration reads with its own clock (`HOST_DOMAIN`). On macOS that clock counts while the system sleeps, where
  Metal's (`mach_absolute_time`) does not. Metal gives seconds. `kernel_start_time` is the commit, or
  the `kernel_end_time` of its queue's command buffer before it where that is later, as Metal
  schedules a queue's command buffers in order, and reads 0 until the command buffer is scheduled,
  as Metal's does; `kernel_end_time` is the time it was scheduled: as its last segment joined a
  submission, or for one that presents a drawable, just before the `vkQueueSubmit2` calls that
  schedule it. `gpu_start_time` and `gpu_end_time` are two timestamp queries, one written where
  its first commands begin (its first segment's copies that go ahead of its commands, where it has
  any: [Render encoders](RENDER-ENCODERS.md)) and one as the last command of its last segment, after the copies back of
  the images its commands wrote and its end barrier,
  so the two span all the GPU work done for it, read once it completes with no wait, and placed
  on the host clock by the device's last pairing of a GPU tick with a host time. A device with
  clock calibration (`VK_KHR_calibrated_timestamps`, else `VK_EXT_calibrated_timestamps`, whose
  query holds both time domains: Floor, [Chosen by a query](FLOOR.md#chosen-by-a-query)) pairs by one calibrated timestamps call
  reading the GPU's clock and the host's together, made as the device starts and again at a
  completion once 100 ms have passed since the last, never for each command buffer. A device
  without it pairs by the completion itself: the latest end timestamp of the command buffers the
  completion thread saw complete together, at the host time it saw them, taken at its first
  completion, whose command buffers it places, and again at a completion once 100 ms have passed;
  the tests run the GPU times' tests on each device a second time through a view without it
  (`DeviceOptions`'s test-only `without`). Neither time is ever later than the host
  time the completion thread observed the command buffer complete: where the pairing would place
  the end after it, the pairing's host time moves earlier by the excess, for that command buffer
  and every later one, so the two times move together and `gpu_end_time - gpu_start_time` stays
  the two timestamps' own span. The pairing moves so by the latest end of all the command buffers
  the completion thread saw complete together before it places any of them, so those keep the
  GPU's order and the gaps between them. Nor is `gpu_end_time` ever earlier than
  `kernel_end_time`, after which the last of the command buffer's work goes to the GPU, or
  `gpu_start_time` than `kernel_start_time`, before which none does, nor than `kernel_end_time`
  where its commands are one segment (an event's wait or signal parts them, and so does a texture
  placed over heap memory the commands before used): where the pairing would place either
  earlier, the pairing's host time moves later by the deficit, in the same way. Metal's
  documentation states no order between the kernel times and the GPU times. An Apple M3 Max
  (macOS 27.0.1) reported this one for each of 7,840 command buffers, 80 of them presenting, and
  began the 40 whose commands an event's wait parted before their `kernelEndTime` (probe
  `command_buffer_time_order.m` in the conformance crate). A span longer than the host time from
  the earliest such start to the completion observed, which no run between the two takes on the
  host clock, fits neither bound: its start is that earliest one and its end that completion.
  Mesa's drivers read the two clocks of a calibration in turn, in
  the order asked, the GPU's first, so a calibration's host time trails its GPU tick by the time
  between the reads; a pairing by a completion trails it by the time the thread took to see the
  completion; and each completion bounds either from above. A command buffer placed before a move
  keeps its times, so a later one keeps its order against it only where the move is no larger
  than the gap between them on the GPU, or where the two were seen complete together: with clock
  calibration a move needs a calibration that trails its tick by more than a completion's
  latency, and without it each later completion seen sooner after its end than the pairing's makes
  one (Known gaps). Over 2,000 calibrated timestamps
  calls on each card, read as the runtime reads them, the GPU's domain first, 1,000 of them 1 ms
  apart with the GPU idle and 1,000 right after a completion, the host clock read around the calls
  showed the host value taken after the GPU tick it pairs in 557 of them on an Iris Xe with Mesa
  26.2.6 (i915), in one at least 142.6 µs after it, and the call's median maxDeviation was 7.2 µs
  on an RTX 3090 (NVIDIA 620.70.06), 2.6 µs on an RTX 5080 Laptop GPU (NVIDIA 615.71.09) and
  72.6 µs on the Iris Xe with its GPU idle. A command
  buffer with nothing for the GPU, whether it took no submission or a Managed copy-in's, writes no
  query: its `gpu_start_time` and `gpu_end_time` are one time, never 0: the latest `gpu_end_time`
  of its queue's command buffers before it, or its `kernel_end_time` where that is later, the shape Metal
  reports for a command buffer that does no work. A command buffer's GPU times so fall between its
  `kernel_start_time`, so `host_time()` before its commit, and `host_time()` in its completed
  handlers. A GPU time is placed to within the calibration's deviation plus the GPU tick's drift
  since the pairing, so it can sit up to that much before a host time read after its commit, just
  before its work began or ended. The two queries, and a third for the start of copies that go ahead
  of its commands, are from the device's timestamp pools, which a command buffer takes as it records
  its first commands and gives back as they are read at its completion, or as it is dropped
  uncommitted. A pool holds 4,096 queries, those of 1,365 command buffers; the device makes one only
  once all of its pools' are taken, and
  keeps it until the device drops (`Gauges::timestamp_pools`), so a queue makes no Vulkan object
  and `new_command_queue` fails on nothing but a count of 0. Each pool is reset on the host as it
  is made (`hostQueryReset`), and a command buffer's as it retires, those its submissions wrote, so
  no command buffer the GPU runs resets a query. A command buffer with no
  commands, or whose last segment has none, records a `VkCommandBuffer` for its timestamps. One
  that ends with an error after the GPU ran it (a command of it used a memoryless texture) has the
  times its timestamps place, as Metal reports the run of a command buffer that ended with an
  error: observed on an Apple M3 Max under macOS 27.0.1, and on a Radeon Pro 5300M and a UHD
  Graphics 630 under macOS 26.7.1, for command buffers that ended with an error (a protection
  violation, or an invalid input) after the GPU ran some or all of their encoders, whose
  `GPUStartTime` and `GPUEndTime` were positive and spanned the work that ran (`MTLCommandBuffer.h`:
  `GPUStartTime` "Returns zero if it has not started"). One that ends with
  `CommandBufferError::InvalidResource` with nothing else for the GPU has the times of a command
  buffer that does no work (above). One that ends with any other error before its timestamps are
  read (the device lost, out of memory, or ended before its work was submitted) has GPU times of 0.
  The runtime's own command buffers, which no Metal
  command buffer is (the uploads that lead a submission or go alone, and the Managed buffers'
  copy-ins), write no timestamps, and no Metal command buffer's GPU times hold their run:
  `Metrics::runtime_command_buffers` counts them.
- `Event` and `SharedEvent` have no semaphore of their own. A GPU signal goes in the submission that
  ends its segment, and the event keeps the signal's Metal value with that submission's value of the
  device's one progress timeline until it completes, so Metal's value may jump any distance: no
  limit of the device's, `maxTimelineSemaphoreValueDifference` among them, bears on it. A host set
  (`SharedEvent::set_signaled_value`) raises a floor beside the GPU's signals. A wait submits no
  semaphore wait: it is held until the floor meets it or a signal of its value is submitted, earlier
  on the one `VkQueue`, whose segment's end barrier orders the waiter's commands after the
  signaller's. A GPU signal not above the highest value submitted or set is left out (Metal keeps
  the higher of two signals in either order: the conformance case `event-highest-signal`), so it
  never races a host set. No event is exported: another process or API has none to wait on.
  `SharedEvent::new_shared_event_handle` names a shared event within this process, and
  `Device::new_shared_event_with_handle` opens that very event from it.
  `signaled_value` is the higher of the value of the last signal whose submission completed and the
  floor. `notify_listener` runs its
  listener on the completion thread when the value is reached, at a signal in the middle of a
  command buffer as well as at its end; `wait_until_signaled_value` wakes then too, by a wait
  of its own on that submission's progress value, so no completed handler or listener still running
  holds it back; while the GPU has that submission it looks each 10 ms for the host's own set of
  the value and for a loss. A value the
  host sees that a GPU signal raised (`signaled_value`, `wait_until_signaled_value`, a
  listener's value) is one a host wait on the progress timeline (`vkWaitSemaphores`) confirmed,
  never its counter read alone; a read with no signal pending makes no Vulkan call.
- `Fence` is `MTLFence`, and `update_fence` and `wait_for_fence` on compute and blit encoders are
  `updateFence:` and `waitForFence:`, on one queue or across queues. They record nothing: every
  queue's command buffers go to the device's one `VkQueue`, and each encoder's writes reach every
  command submitted after it through the barrier at its end or at its segment's end, so a wait
  sees every update submitted before it. A render encoder's wait has its pass run behind every
  earlier one, whatever they touch. A command buffer the submit thread holds in a group while
  its queue's submissions run is submitted before a command buffer of another queue that waits on
  a fence it updates, as Metal would have submitted it at its commit. Metal evaluates a wait at
  its kernel submission against the updates already submitted: an update in a command buffer held
  at an event wait, or behind one held so or enqueued and not committed, is not waited for, and a
  waiter on another queue runs at once, without its writes, as on an M3 Max (the conformance
  crate's `probes/cross_queue_fence_held_update.m`, untracked buffers). A waiter with nothing for
  the GPU (an encoder that only waits) completes no sooner than the last submission that updates its
  fence, as Metal's does; its GPU times are one time, as for any command buffer with nothing for the
  GPU, where Metal reports a span over the update's run. Work with no fence between it is ordered as
  well, where Metal may run it at once.
- `barrier_after_queue_stages` on compute, render and blit encoders is
  `barrierAfterQueueStages:beforeStages:`, taking no stages. It closes a blit encoder's run of
  fills or of copies between buffers and has a render pass wait that would have run beside the
  passes before it (see [Render encoders](RENDER-ENCODERS.md)); it adds no other barrier. Every other encoder already runs
  after all the queue's earlier work, all stages after all stages. An encoder that wrote owes a
  barrier at its end. A `Serial` dispatch takes one at a hazard and a `Concurrent` encoder begins
  with one. A render pass, a run of fills or of copies between buffers and each other blit command
  that reads or writes memory run after every earlier command that touched what they do and before
  every later one that does, through
  barriers of their own or a command buffer's end barrier. Each Vulkan command buffer ends with a
  barrier, which orders it before the later ones on the device's one `VkQueue`.
- If `commit` refuses a command buffer and the consumer will not retry it, the consumer can call
  `CommandBuffer::give_up` before dropping it. This retires that command buffer in queue order
  without running its commands or signalling its events. Its handlers run and its waiters return.
  It keeps its enqueued place until retirement, or takes a place at the tail if never enqueued.
  The error is `NotRun` unless the device or queue already ended it. Other command buffers keep
  their work. The caller must still arrange any signals they depend on. End an open encoder first.
- `CommandQueue::abandon` ends every command buffer of the queue held at an event wait or not yet
  scheduled with `NotRun` and runs its handlers, as a Mac drops a dead process's held work, each
  retiring in the queue's order. Segments already submitted still complete, and so does a group
  held, which those it ended join and which goes at once; the queue stays usable.
- A `vkQueueSubmit2` that answers out of host or device memory leaves everything it names as it
  was (Vulkan 1.4, `vkQueueSubmit2`), and the device lives. The submit thread drops the queue's
  lock, waits for the work submitted before the part that failed (a host wait on the progress
  semaphore, polled for a loss as the completion thread's waits are), frees every idle allocation
  itself, as an allocation short of memory does ([Memory blocks and buffers](MEMORY.md)), and calls once more
  for that part and each after it (`Metrics::submit_retries`).
  Where a call of the retry answers out of memory too, that part and each after it go with rt's
  work alone: the uploads, the copy-ins, the makings and hand-overs of memory another API shares,
  the moves of heap textures from undefined that the command buffers' checks found owed, and every
  progress value. Each command buffer of the guest's with a segment there ends
  `CommandBufferError::OutOfMemory` (`Metrics::command_buffers_out_of_memory`), and those segments
  and its later ones never run: no commands, no GPU times (they stay 0), no signal. Its event
  signals are withdrawn, so each event keeps its value and the submit thread holds its waiters
  until a later signal; a presenting one is never scheduled and signals nothing, its drawable left
  acquired (see [Presenting](PRESENTING.md)). Its segments in an earlier submission ran. Where its commands moved
  heap textures from undefined in place, a command buffer of rt's makes those moves in its place,
  so the next use finds each in its home layout; such a texture's bytes are undefined. A texture
  over a buffer in an image of its own that one was to write whole still holds the buffer's bytes:
  its next use copies them in. Any other failed result, or a failure of that last call of rt's
  work or of recording its moves, is a loss.
- A recording of rt's own command buffers on the submit thread whose `vkCreateCommandPool`,
  `vkAllocateCommandBuffers`, `vkBeginCommandBuffer` or `vkEndCommandBuffer` answers out of host
  or device memory is made again once, from a new begin: the submit thread frees every idle
  allocation at once, as before a `vkQueueSubmit2`'s retry, and records the same commands into a
  new command buffer
  (`Metrics::record_retries`), never ending one command buffer twice (a failed end leaves it
  invalid, Vulkan 1.4, `vkEndCommandBuffer`). Its sites: an upload begun for the copies of
  textures over a buffer in an image of their own, the hand-overs and makings of memory another
  API shares, and the moves of heap textures a withdrawn command buffer made in place. What
  a recording thrown away recorded counts in no metric. A second failure, or any other failed result,
  is a loss. Two recordings are not made again, so their first failure is a loss (Known
  gaps): an upload's `vkEndCommandBuffer`, whose commands came from many earlier calls, which the
  submit thread does not hold; and the moves a segment's checks find owed as it is staged, which
  the submit thread records under the work lock, which the free of idle allocations takes.
- At a loss of the device (or a submission that failed other than for want of memory, or a
  recording of rt's own that failed, either of which the runtime takes as one), the submit thread ends what it holds, the completion thread ends what is in flight once the device is idle
  (at once on a lost device), and what waited for that work goes as at its completion (memory given
  back is freed, and an import's release runs), host waits for pending signals end false, and every
  later commit ends at once. Idle is the driver's answer: its idle wait returning, a call that
  fails for want of memory made again, never the loss alone, since a loss the runtime only learned
  of leaves the driver running what it was given. A host wait for the runtime's own work, such as
  a read's copy, ends the same way once the submit thread has ended its work: as the loss where
  that work was dropped or its submission failed, so no call answers bytes no copy wrote. Once an
  upload is dropped that a call recorded into, or that only a texture's making waits for, every
  such wait begun after it fails, that of a call whose own upload ran before the loss among them:
  as the loss, or on a device that stopped and is not lost as `Error::Quiesced`.
  `Device::wait_idle` and `Device::quiesce` end then too, once the completion thread has ended what
  was in flight, whatever time they were given. `CommandBufferError::DeviceLost { in_flight }`
  tells the command buffers that had passed `vkQueueSubmit2` from the rest. `Device::loss()` names
  the first loss's cause, a `DeviceLoss` of the Vulkan call that failed and its `VkResult`, from
  before any command buffer ends `DeviceLost`; a later loss does not change it. A lost device's
  driver may answer a wait with success and read any value from a semaphore's counter (2^64-1, on
  one driver): a value above every one rt's submissions were given is a loss too, not progress, so
  work that never ran ends `DeviceLost`, an event it signals keeps its value, and a host wait for
  it answers the loss.
  A loss that the consumer's own Vulkan
  call on the device returns (an acquire, a present or another swapchain call) can come before any
  call of the runtime's meets it: the consumer reports it with `Device::report_loss`, a
  `DeviceLoss` of its call's name and result, which the runtime takes as given and which ends the
  device's work by the same path at once, rather than at the runtime's next submission or wait;
  `Device::loss()` then names the reported call, unless a loss came first. Teardown then completes,
  and a new device can be made on the same instance.

## Quiesce and exit

`Device::quiesce(timeout)` is for a process that must end while a handle of the device is still
out. With every wait bounded by the timeout, it stops the submit thread (ready work is submitted,
held work ends `NotRun`) and the block-maker, waits for the GPU to complete what was submitted, lets the
completion thread retire it and end, lets the cache thread write the pipeline cache's open part where it
changed since its last write and end, and then runs `BlockMappings::unmap` on the calling
thread for every allocation still mapped. The cache thread's write waits for a pipeline creation still
running until the same deadline, and no write begins past it, whether a creation or quiesce's
earlier waits took the time: it is skipped (`Metrics::pipeline_cache_writes_skipped`). A write
begun before the deadline runs to its end, and where it ends past it quiesce answers false. The
imported and exported blocks given back before it are freed in it, and the imports' `release`s run
on the calling thread, before that `unmap`. It frees nothing else: every other block's memory and
mapping stays valid until the process ends. After it, no runtime thread touches a block; later
calls that need a thread return `Error::Quiesced`, and so does a thread waiting in
`CommandQueue::command_buffer` for a place in its queue. It answers true once the GPU went idle and
every thread ended in time, and false at once in a handler or a listener, whose thread cannot wait
for itself. A second call returns at once, with the first call's answer, or false while the first
still runs. After a true answer, the last handle dropped on the consumer's thread tears the device
down in that drop: every gauge reads zero as it returns. After a false answer a runtime thread can
still be in the driver (the completion
thread in its `vkWaitSemaphores` for the GPU where that did not go idle, which on NVIDIA's
driver lasts until a later submission, the thread's own each 5 s among them, or in its
retirement calls once a handler that held it returns, and the cache thread or the block-maker in a
pipeline creation or a memory call that outlasted the timeout). Quiesce leaves such a thread
running and keeps its handle: the device's last handle joins it, with no deadline, before it
destroys anything the thread can reach, so a drop after a false answer waits for that thread.
After a false answer the consumer keeps the device and ends with `_exit`, or drops its last handle
on its own thread, which joins with no deadline; a handle still held by a handler is then freed
only by the process's end, as the reaper that would tear the device down may have ended.

The consumer drops the device's last handle before the process exits. A process that cannot,
because a handle is still out, quiesces and ends with `_exit`, whatever quiesce answered: `exit()`
with a live device is supported on no device. The evidence: on an RTX 3090 (driver 620.70.06), 3 of
9 of a consumer's power-offs that called `exit()` after quiesce answered true ended in a
segmentation fault inside `exit()`, in a thread of the driver's own reading near a null pointer
while the driver's exit handler waited on a lock, with every runtime thread already ended (an RTX
2080: 0 of 4).

## Known gaps

- On a UHD Graphics 630 under Intel's driver for Windows, 101.2140, a submission now and then reads
  another 4 KiB page's bytes for a page, from some point to its end: a shader gets them, and a copy
  leaves them in its target. So by the driver-bug row `floor::DriverBug::WrongPages` each submit info
  the runtime gives that driver waits, on the GPU, for the one before it, over all its queues, on a
  timeline semaphore of the runtime's (`turns`).
  - What it does was measured by a plain Vulkan program whose eight threads share one queue and only
    read. Without the wait 52 turns read a wrong page in 4,805 million pages (4.69 million
    submissions), with it none in 3,623 million (3.54 million), which puts its rate at a tenth or less
    (95 %). It is no proof of a cure. The runs with the wait were a lighter load too, and one
    submission at a time by fences met one wrong page in 785 million. The cause is not known: the
    chip, the driver's page tables or Windows' remapping of the device's memory.
  - Its price is the GPU's pause between two submissions: that program, which does little else than
    submit, read 2.0 million pages a second with the wait and 8.0 million without. In a macOS guest,
    a loop of small draws made 15% fewer a second at 1,000 draws a command buffer and 14% fewer at
    10,000, against the build before the row, which differs from it in more than the row (two boots
    of each); a full-screen shader and a dragged window kept their frame rates within the boots'
    spread.
  - The row covers the driver branch of the 6th to 10th generation chips, 101.2111 to below 101.3000.
    Of it 101.2140 is measured, on one machine; no other version or chip is, and no fixed version is
    known. Intel's newer chips have drivers of higher numbers, which take no row.
  - It does not reach what the consumer submits to the device's queue itself, its presents among it
    (`Device::with_present_queue`), nor the GPU work of other programs on the machine; whether a wrong
    page comes beside those is not measured.
  - The device was lost there seven times in programs with several submissions waiting, once in one
    whose shaders only read. That the wrong pages are its cause is not shown, and neither is that the
    wait prevents it.
- Where several queues have handlers due at once, one queue's can begin later than on Metal, which
  runs them beside each other; none is out of its queue's order. The thread that leads runs handlers
  one behind another until one has run for 10 ms. So behind one queue's run of 20 handlers of 5 ms
  each another queue's begins up to 100 ms late, and where each of ten queues has a handler that
  runs on, the tenth's begins 90 to 180 ms late, 10 to 20 ms for each one before it. Both figures
  are the bound's arithmetic, not a measurement.
- A lost device whose driver answers every wait with success can have the command buffers of a
  submission alone in flight end `Completed` though their work never ran: those that have no
  timestamps (`Metrics::untimed_command_buffers`), and all of them where that driver also answers
  the read of their timestamps with success. The next submission meets the loss.
- A lost device is not recovered. After a loss, the device and everything made on it stay dead:
  its buffers, textures, heaps, pipeline states, queues and events, and every device address and
  resource ID it handed out. Every later commit ends `DeviceLost`. The consumer may make a new device
  on the same instance and make its resources again there; nothing carries over by itself, and an
  address or resource ID from the lost device names nothing on the new one. The one way to take a
  block at a recorded address is a device's capture and replay ([Replaying a block's address](MEMORY.md#replaying-a-blocks-address)), for
  the blocks that hold a `Block::capture_info`. A failed `vkQueueSubmit2` ends the
  device, but for an out-of-memory one whose retry or rt's own call after it goes, and so does a
  failed recording of rt's own, but for one out of memory once where rt records it again (see
  Queues, command buffers and events); `Device::loss()` names the call and result, and, at the
  runtime's own `ERROR_DEVICE_LOST` on a device that lists `VK_EXT_device_fault`, the driver's
  fault report as given (`DeviceLoss::fault`), each address placed among the runtime's own
  ranges (`DeviceFault::places`, under Fault reports), with each queue's last command buffers, how
  each retired and the pipeline states they set (`DeviceFault::recent`; on any device,
  `Device::recent_command_buffers`), and the consumer places the addresses among its own blocks and
  buffers. `Device::loss_timing` names when the loss came against the completion thread's last
  completion before it, how long the failing call was inside the driver where the runtime timed
  it, the frees in flight, and the ranges freed in the second before it, with or without a fault
  report.
- A recording call of rt's own command buffers that fails for want of memory twice still loses the
  device, and two do at their first such failure, where Metal would end one command buffer
  `OutOfMemory`: an upload's `vkEndCommandBuffer`, since rt holds no record of an upload's
  commands, which earlier calls recorded, to record them again, or to end only the command buffers
  they serve; and a call recording the moves a segment's checks find owed as the submit thread
  stages it, since it runs under the work lock, which the free of idle allocations takes, so the
  free cannot run before a retry.
- Command buffers of one queue that go in one submission, those committed while an earlier one of
  their queue runs and those committed and ready together as the submit thread stages the first,
  are reported complete together, at the last one's end, where Metal reports each at its own.
  Measured with the harness row `long_4cb` (four command buffers committed together, two runs in
  flight): on an RTX 2080, at about 12 ms of GPU time each, the third was reported with the fourth,
  about 12 ms after its own end, and the second 0.8 ms after its own at the median (25 ms at the
  90th percentile); on an RX 550, at about 7 ms each, the third about 7.7 ms late and the second
  0.9-1.4 ms at the median (15 ms at the 90th). The last command buffer's own report is not late: on
  the 2080 it came 97.2-97.5 ms after its commit. The harness prints each command buffer's lateness,
  from its `gpu_end_time` to its completed handler (`late_us`).
- Every queue's command buffers go to the device's one `VkQueue`, which takes one
  `vkQueueSubmit2` call at a time (Vulkan requires a queue's host access to be externally
  synchronized), all of them made by the device's one submit thread. A command buffer is
  scheduled (its status, its scheduled handlers, `wait_until_scheduled`) by that thread once it
  is free: its earlier calls have returned, whichever queue they were for. So one long driver call
  delays every queue's scheduling by its length ([Accepted differences](../ACCEPTED-DIFFERENCES.md)). Measured on an Iris Xe
  (RPL-P, Mesa's ANV): the device's first submission, one command buffer filling a new 256 MiB block
  192 times, spent 27 to 30 ms in the call, and another queue's command buffer whose wait that
  submission's signal met, committed 0.05 ms after it, was scheduled 0.02 ms after the call
  returned, where an Apple M3 Max schedules it while the signalling command buffer still runs. The
  call's time grows with the new block it is the first to use: 2.1 and 2.5 ms with a 1 MiB block,
  9.1 ms with 64 MiB and 28.4 ms with 256 MiB; the probe's later submissions spent at most 0.18 ms
  each.
- On the Mac host (KosmicKrisp, Mesa 26.3.1, on an Apple M3 Max under macOS 27.0.1), the first
  command buffer committed after an idle pause starts later the more memory the device holds,
  and the time it adds is spent in the driver's `vkQueueSubmit2`. Measured with a bare Vulkan
  program on a device of its own (no runtime code), one 256-byte fill committed after a 2 s pause,
  arms alternating, as p50 / p90 / max of commit to GPU start: with nothing held beyond its own
  objects, 8.49 / 10.74 / 11.06 ms, 0.18 / 0.31 / 0.71 ms of it in the call; holding 6
  allocations of 64 MiB, 18.45 / 23.88 / 24.44 ms, 12.32 / 14.66 / 14.68 ms of it in the call
  (14 each). An earlier run read 5.75 / 8.62 / 9.32 ms with nothing held, 8.12 to 9.43 ms at the
  median with 48 MiB held as 6 x 8, 48 x 1 or 1 x 48 MiB, and 20.55 / 25.73 / 28.43 ms with 6 x 64
  MiB, 14.03 / 20.80 / 22.27 ms of it in the call (12 each). After a 0.1 s pause the held 6 x 64 MiB
  cost nothing measurable: 0.77 / 0.85 / 0.86 ms against 0.79 / 0.86 / 0.87 ms with nothing held (12
  each). Read from the driver's source, not instrumented: each `VkDeviceMemory` is a Metal heap in
  one residency set of the device, added to the device's Metal queue, and every `vkQueueSubmit2`
  commits that set and calls its `requestResidency`. Metal itself pays a like delay for 384 MiB in a
  residency set added to a queue. In the same job, a Metal program holding 6 x 64 MiB in such a set,
  committed once and never requested, started the same fill 19.44 / 26.15 / 26.25 ms after its
  commit, whose call took 0.03 ms; requesting residency before each commit put 13.18 / 15.53 / 17.49
  ms in the calls and left the start at 20.96 / 23.74 / 26.46 ms; the same buffers in no set read
  7.85 / 9.29 / 11.52 ms, and an empty set 8.37 / 10.07 / 10.12 ms (14 each). A Metal 4 queue, the
  kind the driver uses, read alike: 18.86 / 23.09 / 23.35 ms with the set added, and 19.96 / 21.44 /
  25.25 ms with the request, 12.94 ms of it in the calls at the median. So at this size and pause
  the delay is Metal's own for bytes in a queue's residency set, where the driver keeps all of a
  device's memory; the driver's request in each submission moves it into `vkQueueSubmit2`, on the
  runtime's one submit thread (above). The machine was shared during every run: other sessions were
  active on it.
- A command buffer committed while another queue's long command buffers run waits behind up to
  two whole command buffers of that queue. A queue always has room for two submissions, whatever
  their GPU runs (Queues, above), and the runtime never cuts a command buffer, so the room's 16 ms
  bounds only work shorter than that. Counted, not timed, on lavapipe: a queue that commits three
  command buffers of 30 ms each holds two of them, 60 ms, on the `VkQueue` when an idle queue's
  command buffer is committed. The runtime takes no queue priority. On an Intel Mac (macOS 26.7.1),
  Metal's UHD 630 also runs the later command buffer after the running ones in commit order (167 to
  222 ms later) when no queue is marked, and starts it 0.4 ms after its commit beside the running
  command buffer when the busy queue is marked to a lower GPU priority (8 of 8); its Radeon Pro
  5300M ran both queues' work at once.
- A commit copies the ranges named of Managed buffers, and new buffers' first bytes, into their
  device copies in pieces of at most 16 MiB, on every device: a fixed bound. Each piece but the last
  is a submission of its own ahead of the command buffer, two of them in flight, and counts as 16 ms
  of GPU run; the last goes with the command buffer. So another queue's command buffer waits on the
  GPU behind two pieces at most, but for one that names a buffer of the copy, or waits on a fence
  that the copying queue updates: ahead of that one the whole copy goes. A command buffer of another
  queue that reaches such a buffer at its address and names it to no encoder (`use_resource`) may run
  before the bytes arrive. A 1 ms frame committed every 16 ms waited, from its commit to its end on
  the GPU, at worst, and the copies ran beside it and with no frame beside them (the middle of 12
  blocks, with the lowest and the highest):

  | 256 MiB named again and again, two command buffers in flight | the frame's worst wait | the copies beside frames | the copies alone |
  |---|---|---|---|
  | RTX 2080 (NVIDIA 620.85.02), whole | 203.3 ms (202.8 to 330.6) | 2.64 GB/s (2.49 to 2.65) | 2.65 GB/s (2.64 to 2.65) |
  | the same, pieces of 16 MiB | 13.9 ms (13.5 to 54.6) | 2.51 GB/s (2.29 to 2.52) | 2.63 GB/s (2.63 to 2.64) |
  | RX 7900 XTX (RADV, Mesa 26.3.2), whole | 75.7 ms (73.9 to 75.8) | 7.11 GB/s (7.10 to 7.12) | 7.15 GB/s (7.15 to 7.16) |
  | the same, pieces of 16 MiB | 5.5 ms (5.0 to 6.3) | 6.84 GB/s (6.77 to 6.91) | 7.06 GB/s (6.98 to 7.12) |

  So for the frame's shorter wait a large copy alone pays about one percent of its speed (0.7 on the
  RTX 2080, 1.3 on the RX 7900 XTX), and one beside frames four to five percent (4.9 and 3.8), on
  the two cards measured. The longest waits on the RTX 2080 are all in the first copies after four
  seconds without any: 54 ms behind pieces and 307 to 331 ms behind whole copies, for a cause not
  found. In a program that cuts its copies itself, three or four pieces in flight, two of 32 MiB or
  one of 64 MiB copied at most 2.6 percent faster than two of 16 MiB, and the frame waited at least
  1.4 times as long.
- A command buffer that waits for an event's value runs after the whole command buffer that
  signals it, not just after the signal. The signaller's later segments reach the one `VkQueue`
  ahead of the waiter, and the barrier ending each segment orders every later command after them.
  So a wait that a signal early in another queue's long command buffer meets, or that a host set
  meets while such a command buffer runs, stalls for the rest of that command buffer. Metal's
  documented order asks only that the waiter run after the signal. Measured with a command
  buffer on one queue that runs a short dispatch, signals an `Event` and then dispatches for about
  100 ms, and a command buffer on another queue, committed after it, that waits for the signal
  and then runs one short dispatch over buffers of its own, five rounds each. The waiter started
  this long after the signal, in every round within 0.11 ms of the signalling command buffer's
  end:
  - 99.2 to 100.8 ms on an RTX 2080;
  - 99.6 to 99.7 ms on a Radeon 780M with RADV;
  - 28.8 to 46.0 ms on an Iris Xe with ANV, where the signalling command buffer ran 28 to 46 ms;
  - 110.5 to 110.9 ms on lavapipe, with the waiter over the signaller's buffers.

  Waiting instead for a `SharedEvent` that the host set just after both commits, the waiter
  started when the other command buffer ended: 100.9 to 101.0 ms after the set on the RTX 2080,
  100.5 to 101.4 ms on the 780M, 28.5 to 29.0 ms on the Iris Xe and 110.3 to 111.0 ms on lavapipe.

  An Apple M3 Max (macOS 27.0.1) runs the waiter beside the signalling command buffer instead. In
  the same two shapes, with about 100 ms of spins after the signal, the waiter ended 0.01 to 0.08
  ms after the signalling command buffer started, and 0.13 to 0.15 ms after the host's set
  (`crates/metal2vulkan-conformance/probes/cross_queue_event_stall.m`).
- A `set_signaled_value` that cannot allocate the memory for them does not send the commands the CPU
  set of indirect command buffers since the last commit: a command buffer committed before they were set, which the value lets go,
  runs the commands as they stood at its commit. They go with the next commit.
- On NVIDIA each submission pays the driver's latency per submission. The runtime submits each
  command buffer as soon as it can, with those of its queue already committed and ready behind
  it, so short command buffers committed back to back reach the GPU in several submissions where
  the submit thread stages one before the next is committed, and each submission boundary leaves
  the GPU idle for about 20-25 µs on an RTX 2080 (harness row `frame_5cb`: five short command
  buffers a run, two runs in flight).
- One command buffer whose own GPU run passes the driver's job timeout still ends there: the
  runtime does not cut a command buffer's work into shorter jobs, and joins none to it (the
  grouping bound above). Linux's amdgpu ends a job past its timeout, 2 s by default (Linux 7.3.3),
  and resets the ring, where Metal runs the command buffer within its own watchdog's longer bound.
- Counter sample buffers are not built (`newCounterSampleBufferWithDescriptor:error:`, a pass
  descriptor's `sampleBufferAttachments`, `resolveCounters:inRange:destinationBuffer:destinationOffset:`
  and `sampleTimestamps:gpuTimestamp:`), as no program is known to ask for them. They would be
  timestamp queries written where a pass starts and ends, whose ticks the resolve copies, and no
  device that runs a pass's vertex and fragment work at once has an exact start of the fragments.
- On a device without clock calibration, GPU times are placed by its completions, each later than
  the GPU's own by up to the time the completion thread took to see a completion, and earlier by
  no more than the clocks' drift over 100 ms, never before the command buffer's kernel times allow
  (Queues, command buffers and events). Two command buffers of one queue that the runtime saw
  complete apart can then be reported overlapping, or a later one starting before an earlier one's
  end, though the GPU ran them in turn, by up to the difference of two completions' latencies; each
  span is exact (`gpu_end_time - gpu_start_time`).
- With clock calibration, too, two command buffers of one queue that the runtime saw complete apart
  can be reported so, by up to the error of the pairing that placed the earlier one: a completion
  that shows the pairing late moves it for the command buffers placed from then on alone. On a
  Radeon 780M (Mesa 26.3.2) one of three command buffers of one submission, which each signal a
  progress value of its own, was reported starting 114.9 µs before the one ahead of it ended. On
  the GPU's own counter each starts no earlier than the one before it ends. Metal's headers state
  no order between two command buffers' `GPUStartTime` and `GPUEndTime`. An Apple M3 Max (macOS
  27.0.1) reported none of 2,760 neighbours on one queue that wrote one buffer overlapping, and
  1,255 of 1,840 that shared no resource, by up to 3.4 ms (probe `command_buffer_time_order.m` in
  the conformance crate); it ran a queue's later command buffer, which shared nothing with the 64
  before it, ahead of 34 of them (probe `cross_queue_burst_turns.m`, `same-queue`).
- Metal skips what a queue has already committed behind a command buffer that fails. On an Apple M3
  Max (macOS 27.0.1, probe `error_then_next.m` in the conformance crate), behind a command buffer
  that copied out of a `Memoryless` texture, those committed before the failure came through ended
  with its error, `MTLCommandBufferErrorInvalidResource`: nothing of theirs ran, their event signals
  were not made, and their completed handlers ran before those of the work ahead of them. Here they
  run and complete, and their handlers run in commit order. Apple documents no such skip, and how
  many are skipped depends on when the failure comes through. One committed once the failure is
  known, and another queue's, run on both.
- A command buffer that ends with `CommandBufferError::InvalidResource` and has nothing for the
  GPU (its commands are those the runtime records nothing for, with no event wait and no event
  signal) reports the GPU times of a command buffer that does no work: its start and end one time,
  the later of its queue's last GPU end and its kernel end. Metal's answer for such a command
  buffer is not measured: every command buffer measured to end with an error reported positive,
  ordered GPU times (a protection violation and an invalid input, after the GPU ran some or all of
  their encoders; a memoryless texture's blit, none of whose command buffer's fills landed, in the
  conformance case `command-buffer-error-times`), and `MTLCommandBuffer.h` gives 0 for one that
  "has not started".
- A command buffer can complete with no GPU times, its `gpu_start_time` and `gpu_end_time` 0,
  where Metal reports the times of every command buffer that completes.
  `Metrics::stamps_not_available` counts those whose timestamps are not available when the
  submission signals: one the device cancelled at a reset, or a driver that makes timestamps
  available only after the signal. A signal says nothing about a query's availability: Vulkan
  defines a dependency on the timestamp writes only for a read with `VK_QUERY_RESULT_WAIT_BIT`,
  and the completion thread reads without it, so it never waits on a query.
  `Metrics::untimed_command_buffers` counts those that found every pair of the device's
  timestamp pools taken where the device then refused a new pool; once it refuses one the
  runtime asks for none for a second. A caller that reads no GPU time of a command buffer can make it
  so itself (`CommandQueue::untimed_command_buffer`, which has no Metal counterpart), and spares
  the two timestamps' cost (below). Its queue learns no expected GPU run from an untimed command
  buffer (Queues, command buffers and events): it counts at the run the queue last learned, or
  at 4 ms where the queue has learned none, and at most four join one submission while no timed
  one of the queue retires. The device tests, the harness and the replay player report both
  counts. Vulkan states no most queries a pool may hold or most pools a device may make; the
  runtime's 4,096 a pool is the smallest met: Mesa's Apple-GPU driver makes each pool a Metal
  counter heap, of at most 4,096 entries and at most 32 live in a process, so there at most
  43,680 command buffers of a process are timed at once, fewer where other devices of the
  process hold heaps.
- GPU start and end times are the device's timestamps. On Mesa's Apple-GPU driver a timestamp
  reads the end of the Metal encoder that holds it: the driver writes it with Metal's relaxed
  timestamp granularity into the compute encoder open there, which holds the compute and blit
  work up to the next render pass. So a command buffer's `gpu_start_time` is the end of its
  compute and blit work before its first render pass: one with no render pass reports
  `gpu_start_time` equal to its `gpu_end_time`, a length of zero, and one that dispatches before
  its first render pass reports a start after those dispatches; so too does one whose copies go
  ahead of its first render pass ([Render encoders](RENDER-ENCODERS.md)). Its `gpu_end_time` is its work's end. Measured
  on an M3 Max with Mesa 26.3.1, in Vulkan alone, around a 16 ms dispatch: two timestamps read one
  value with a pipeline barrier or a buffer fill between them too, 43-56 µs apart with an empty
  render pass after the dispatch, and the end one came 51-213 µs before the host's calibration
  after its fence wait. Vulkan allows it: a timestamp may be latched at any logically later stage.
  The two timestamps
  also cost each committed command buffer about 93 µs there: on an M3 Max with Mesa 26.3.1, a
  burst of command buffers of two dispatches each took 122-124 µs a command buffer with them and
  29.5-29.8 µs without. The driver writes a timestamp outside a render pass with a one-thread
  dispatch in a compute encoder, making the encoder where none is open, and resolves each on the
  GPU as the encoder ends. On NVIDIA's driver 620.70.06 the start timestamp costs a command
  buffer about 2.6 µs and the end one about 0.3 µs: on an RTX 2080, a burst of 2,000 command
  buffers of one dispatch each took 23.88 µs a command buffer with the start alone, 21.57 with
  the end alone and 21.29 with neither, medians of 40 runs. Writing the start at the
  bottom-of-pipe stage costs the same, 23.68.
- On NVIDIA's driver a command buffer's `gpu_start_time` is sometimes late, after part of its work
  has run, so its GPU run reads short; its `gpu_end_time` is its work's end. Vulkan allows it: a
  timestamp may be latched at any logically later stage, and nothing recorded after it waits for
  it. In plays of one recorded game on an RTX 3090 (620.85.02), of the command buffers that ran
  200 µs or more, about 3 in 100 reported a start up to 1.4 ms late, each judged against the same
  command buffer's run in the other plays. Written at the bottom of the pipe, or with a barrier
  after it, the start was late as often: 2 to 4 in 100. None was seen in a program of short command
  buffers on an RTX 3090, an RTX 5080 Laptop, a Radeon 780M and an Iris Xe.
- On lavapipe a command buffer's completion waits for all the device's later work, of every
  queue: the driver's read of query results waits for the whole device to idle
  (`lvp_GetQueryPoolResults`, with or without `VK_QUERY_RESULT_WAIT_BIT`), and the completion
  thread reads each command buffer's two timestamps before its completed handlers run, and each
  upload's and copy-in's as it retires. Scheduled handlers do not wait for that read, on any
  device: the thread that reads holds nothing they need, and a standby runs them meanwhile. A short
  command buffer committed beside another queue's long one completes once the long one ends.
  Measured with Vulkan alone on Mesa 26.2.6: a read of a completed submission's timestamps
  returned 500.4 ms later, once a later batch that waited on the host could run. It delays and
  never hangs: the runtime submits no wait that only the host can meet (it holds such a segment
  on the host), so the device always reaches idle. A command buffer waiting on an event that
  another queue's completed handler set completed 2.2 ms after its commit there.
- A command buffer retires only once a host wait has seen its submission's progress value: with one
  value pending the completion thread asks only that wait, and with more, where the semaphore's
  counter read runs ahead of the wait, `Metrics::waits_behind_counter` counts the round, and nothing
  retires until the wait agrees.
- On NVIDIA's Linux driver 620.70.06 (an RTX 3090), a process that makes and destroys a Vulkan
  instance and a device over and over gets `VK_ERROR_INCOMPATIBLE_DRIVER` from its 27th
  `vkCreateInstance`, with no runtime in the process: a bare loop made and destroyed 26, twice
  alike. `Instance::new` fails there too. The runtime destroys each instance and device it makes:
  under the validation layer on lavapipe, 36 device tests in one process made 34 instances and
  destroyed 34, made 36 devices, and left no object undestroyed.
- Values the runtime reads back from GPU-written memory decide nothing beyond the reading command
  buffer's own results (`src/readback.rs`; a rule test holds every such read there). The sites:
  the two timestamp queries of a command buffer, which decide only its `gpu_start_time`, through
  arithmetic defined for every value and never later than its `gpu_end_time`, read with no wait
  once a host wait has seen its submission's progress value, so a pair the device never
  wrote (a submission it cancelled at a reset) reads as no times at once;
  `Texture::get_bytes`'s copy out of its staging span, whose bytes reach only the caller's
  buffer, at offsets and lengths from the call's checked region; the words that name the
  pipeline states a function gave the commands of an indirect command buffer, each looked up among
  the states the device keeps for functions to name, which decide only which of them a command of
  that execution draws with, or that it draws nothing; the records of its commands that may be
  indexed strips a function gave, of which each one's primitive type is one of Metal's and the
  address, count and type of its indices decide only which of the device's buffers in use that one
  command's draw reads them in, one that holds them all, or that it draws nothing; and the records of an indirect command
  buffer's dispatches, whose states are looked up the same way, and whose threadgroup sizes and
  memory lengths are checked against the limits an encoder's own are before a pipeline is made for
  them, which decide what a command of that execution runs, or that the execution is refused; and
  the first byte of Private memory on an integrated GPU or a CPU, read so that the driver gathers
  the memory's pages, whose value is dropped. The parameter ring
  and an indirect dispatch's arguments are read only by the GPU: the runtime writes the ring and
  never reads it back, and never reads the arguments.
- Guest processes are not isolated from each other. One device serves every guest process, and
  shaders use raw device addresses, so a guest shader can read and write any memory on the
  device: other processes' buffers and textures, and the host's own resources there. The runtime
  does not isolate processes: one guest process can read and overwrite another's Shared buffer,
  Private buffer and texture through addresses and resource IDs it makes up, with no fault. The
  consumer treats every byte on the device as
  guest-writable and keeps nothing there that it parses or trusts.
- On NVIDIA, a GPU fault in a guest's kernel hangs that command buffer's completion, where Metal
  ends it with an error. A fault (an access to an address nothing maps) loses the device on NVIDIA's
  driver and on RADV, and one device serves every guest process, so every guest's later work ends
  `DeviceLost`; a second Vulkan device, such as another process's, keeps running. NVIDIA's driver
  (620.70.06; an RTX 2080 and an RTX 3090) tells only a later submission or `vkDeviceWaitIdle`: the
  faulting submission's semaphore never signals, and an unbounded wait for it had not returned after
  60 s. A wait on the faulting work returns only after something submits on the device: a later
  submission meets the loss, the completion thread wakes, and everything ends as a loss, so every
  guest process sees the device lost. A submission soon after the fault may still succeed: where
  the fault leaves a context hung, a submission can succeed until the driver's own context-switch
  timeout, which on an RTX 3090 came 4.3 s after the fault in one play and 10.1 s in another. The
  runtime does not leave that to the guests. When the oldest work in flight has completed nothing
  for 5 s, the completion thread sends one command buffer that does no work (one barrier), and
  another each 5 s until something completes; while the device completes work it sends none. A loss
  its call answers ends the work as any other does. `Metrics::loss_asks` counts them, and work that
  runs longer than 5 s takes one behind it for each. This is the one check that runs beside the
  program's work (ruled 12-23), on every device. Work a queue holds for room goes too, after
  15 s with nothing completed (Queues, above). RADV (a 780M and an RX 7900 XTX)
  signals the semaphore within about 2 s and refuses the next submission; Intel's Windows driver (a
  UHD 630) does so at once; ANV (an Iris Xe) takes the store with no fault. On RADV (a 780M), the
  command buffers of the submission a reset cut can report completed, since the reset signals its
  semaphore before any call reports the loss: the loss is reported by the next call, where Metal
  ends the faulting command buffer with an error. On a device whose driver reports no loss for
  such a read, it can stall the device with no error, and the runtime's waits end only on a loss
  the driver reports: on an RTX 3090 a read of freed memory hung its context (Xid 109) for 10
  minutes with no loss reported until its process was killed. The runtime refuses a kernel that
  stores through a pointer to an address nothing maps, and took a store 64 TiB past a buffer without
  a fault. A bad address that faults ends the GPU's work for every guest process on NVIDIA and RADV:
  the consequence of one device and direct addresses.
- A pointer the guest supplies, loaded from memory or made from an integer, is a device address
  used as given: no binding bounds its accesses. A null pointer, and a member of one up to 64 KiB
  past it, is the exception on every device ([docs/API.md section 5](../API.md#5-the-interface)): a load there reads zeros
  and a store or an atomic does nothing (an atomic answers 0). Its measured cost, frame GPU time
  of two card replays alternated with the form before it, is -0.33% to +0.88% a stream (+1.80%
  the worst run, an Iris Xe) on an RTX 3090, an Iris Xe, a Radeon 780M and an RX 7900 XTX. Metal
  leaves an access through one that names no live buffer undefined; past 64 KiB here it reads or
  writes whatever the device holds at that address, or faults, and a fault ends as the device
  ends it, up to a device loss that every guest process shares (above). What is bounded is a
  buffer argument's access at a byte offset that is not a translation-time constant, and a load
  the translator makes where the program did not run it: outside its buffer a load reads zero and
  a store does nothing (below). Any other access at a constant offset is not checked.
- No guest word indexes a set 1 array past its length. A slot's texture or sampler, and a
  constexpr sampler, are read at the runtime's own placement (texture indices 1 to 65,535, sampler
  indices 1 to 3,999; a placement outside them is refused). An argument buffer's texture is read at
  its resource ID's index masked to its low 16 bits, read or sampled, and an argument buffer's
  sampler at its resource ID's index where that is below 4,000 and at element 0 (the default
  sampler) otherwise, so a bad ID reads an element of the arrays, never one past them. Metal leaves
  a resource ID that names no live resource of the access undefined: an index within an array that
  no live object owns reads its null descriptor or default sampler, with no fault.
- A Vulkan command buffer holds at most 1,024 indirect dispatches, a program's own and the commands
  of indirect command buffers together: at the next one the recording goes on in another Vulkan
  command buffer of the same submission, with no barrier between the two, and binds its state again.
  Vulkan states no limit there. Intel's driver for Windows keeps the indirect dispatches of a command
  buffer in a block of 64 KiB and writes past its end without a check, which ends the process: on a
  UHD Graphics 630 at 101.2140, in a program of plain Vulkan calls, 2,723 ran and the 2,724th did
  not, 1,360 and the 1,361st in a command buffer that holds a direct dispatch too, and 65,536 direct
  ones ran. It keeps the multi-draws whose counts a buffer holds in another such block, and 409 ran:
  where an execution of an indirect command buffer draws over the commands' records ([Draws over the
  records](INDIRECT-COMMAND-BUFFERS.md#draws-over-the-records)), a Vulkan command buffer holds at most 256 of those, and at the next one the pass
  ends, stores, and goes on in another, loading what it stored. The bounds are the same on every
  device.
- A `Serial` encoder whose dispatches come in pairs, the second of each reading what the first
  wrote, takes a barrier a pair, and the pairs run one after another where two that share nothing
  could run together. Recording later dispatches that wait for nothing ahead of those that wait,
  so that many pairs share one barrier, was built and is left out: it is slower for some kernels
  on some GPUs, and nothing Vulkan reports tells which. In untimed runs of a program's own
  encoder, whose second kernels are large and hold threadgroup memory, the RTX 5080 Laptop was
  slower with it and the RTX 2080, the RX 7900 XTX, the Radeon 780M and the Iris Xe were faster;
  with small kernels of a test program the RTX 5080 was faster too, and the Radeon 780M was slower
  where the second kernel indexes arrays in its thread memory by a value. Why is not known.
- An indirect dispatch's threadgroup counts are the GPU's to read, so a count above the device's
  `maxComputeWorkGroupCount` is not refused; Vulkan leaves such a dispatch undefined. A direct
  dispatch past it is split into dispatches of at most that many, each told its first
  threadgroup, all recorded in the call. One of more than 1,048,576 such pieces is
  `Limit::DispatchPieces`, before anything of it is recorded: without a bound, a grid of 32-bit
  counts along two axes is 4.3 × 10^9 of them. Any count along one axis is within it (65,537
  pieces at 65,535 threadgroups each, the least Vulkan lets a device take), and so is a kernel
  whose private arena leaves one threadgroup a piece (below), up to 1,048,576 threadgroups. Metal
  states no limit there.
- `setBytes` data up to 64 KiB is copied into one ring chunk. Metal documents the call for data
  under 4 KB; an Apple M3 Max takes 16 KiB and ends the process from 32 KiB on. Here longer data
  works too, and past 64 KiB takes a block of the ring's memory type of its own, allocated in the
  call (`Metrics::ring_block_allocations`) and freed by the block-maker thread once its command
  buffer retired; a kernel on a device that binds constant buffers reads such a copy through its
  storage-buffer variant, as it reads any copy past 64 KiB. Data longer than a buffer
  (`MAX_BUFFER_LENGTH`) is `Refusal::BufferTooLong`.
- A buffer argument bound to nothing reads the nil buffer: 64 KiB of zeros, one ring chunk the
  device keeps from its first such dispatch or draw, its address the argument's pushed value, as
  Metal's nil buffer reads zeros. Its pushed buffer is 0 bytes long, so every checked access of
  it (below) is outside. Reads past the 64 KiB and writes through a nil argument at a constant
  offset aren't covered, but for a load the translator makes where the program did not run it
  (below), which is checked.
- A buffer argument's access at a byte offset that is not a translation-time constant is checked
  against its buffer, from the buffer's start to its end, as Metal's domain is the buffer: a
  dispatch or draw pushes, beside the argument's address, the bind offset and the buffer's length
  (a draw's `set_bytes` copy: 0 and its length; a kernel's: 0 and its bound, [Bound kernel buffers](FLOOR.md#bound-kernel-buffers);
  nil, and a bind offset past `MAX_BUFFER_LENGTH`: 0 and 0). An offset before the bind offset reads
  and writes the buffer's bytes there. Outside the buffer, a load reads zero, from zeros the
  device keeps in a ring chunk of their own, taken at the first dispatch or draw that checks a
  load, which nothing is bound to and nothing writes; a store or an atomic does nothing, and an
  atomic answers 0. The offset checked and reached is the access's low 32 bits, read as signed, so
  one that does not fit them may reach another byte of the buffer, and none outside it. This holds
  on every device, but not for the buffer slots an indirect command holds of its own, whose accesses
  are checked against nothing, as those through a pointer loaded from memory are (below). A load the
  translator makes where the program did not run it is checked too, at any offset: a kernel's load
  of a `constant T&` argument's object made in its entry block, ahead of the branch it stood behind,
  and a load of a branch's arm that Metal's backend speculates, each of which a thread may run where
  the guest bound the argument short or not at all. Any other access at a constant offset is not
  checked, before the bind offset or past it: a draw or dispatch that binds a buffer shorter than
  the function's constant-offset accesses to it meets the device's own out-of-bounds behaviour, and
  where nothing maps there that is a fault, which loses the device on NVIDIA's driver and on RADV
  (above). An access through a pointer loaded from memory or made from an integer is not checked
  against a binding either: no binding bounds it, and only the null floor (above) holds it. The
  check's measured cost, in GPU time and in cold pipeline makes, is in [docs/API.md section 5](../API.md#5-the-interface)
  (`PushField::SlotBounds`). A kernel on a device that binds its buffers ([Bound kernel buffers](FLOOR.md#bound-kernel-buffers))
  carries no such check on its views, which its pipeline's robust buffer access 2 contains; the
  check stays, by structure and not by device, on four kinds of its slots, which keep their
  addresses: one a wide pointer may reach, one a typed atomic reaches, one the stage-in fetch reads,
  and one the dispatch binds at a multiple of 4 below its argument's alignment, and on its views'
  atomics. Every render stage pays it, and so does every kernel on a device without the form:
  lavapipe, the UHD 630's Windows driver and the 780M under AMDVLK 2025.Q2.1 among the lab's.
- A dispatch's threadgroup memory, the kernel's own and the lengths set, each rounded up to 16
  bytes, is at most the device's `maxComputeSharedMemorySize` (`Limit::ThreadgroupMemory`), where
  Metal's is its `maxThreadgroupMemoryLength`, which `Device::max_threadgroup_memory_length`
  answers with room for a partial threadgroup's vote word. A kernel's access past its threadgroup
  memory stays inside the module's workgroup memory: a store past it meets the arena's sink, or,
  past a local array the translator holds as a typed object, that object's, and a load's value is
  unspecified ("Threadgroup memory" in [What a compile makes of the code](../FORMS.md#other-compute-features) and in [Accepted differences](../ACCEPTED-DIFFERENCES.md)).
- Each threadgroup memory length set is then rounded up to a multiple of 512 bytes, where the
  device's limit holds every one so rounded, and else none is; 0 stays 0. A program may set a
  threadgroup memory length a little below what its kernel reaches. AMD's GFX7 to GFX12 hand the
  memory out in steps of 512 bytes (LLVM 23.1.5, `LDS_SIZE`), so there the kernel reaches the rest
  of the step, where past the length it would meet the sink here. The rounding changes no refusal,
  as the limit above counts the lengths rounded to 16, and no answer of an access inside its
  argument's length; one past it, which Metal leaves undefined, may stay in the rest of the step here.
  A length whose step passes the limit
  runs at its own bytes, and a function's own threadgroup variables are not rounded, as no call sets
  their sizes. Tests: `tests::threadgroup_step`.
- A threadgroup access whose index the translation does not prove in range at the dispatch's
  threadgroup size and threadgroup memory lengths ("Threadgroup memory" in [What a compile makes of the code](../FORMS.md#other-compute-features) names what
  it reads the proof from) is contained, and the containment costs GPU time. A typed threadgroup
  object's flat index takes one `umin` to the object's sink leaf, and an arena access one `umin` to
  the arena's sink; a proven index stays bare. Against
  the same kernels without containment, on the harness's `threadgroup_scan` row (`block_scan`'s
  `sums[256]`, a typed object) and its `group_sums` kernel run as a one-off row at a 1,024-byte
  `[[threadgroup(0)]]` length (the arena), GPU p50 over three alternated rounds: the RTX 2080
  +1.1 to +2.0% and -8.5 to -9.2%, the Radeon 780M within 0.1% in two rounds and +5.4% in one,
  whose p10 is +0.3%, and within 0.1%, the Iris Xe +4.0 to +4.3% and +13.3 to +13.4%, and the
  RX 7900 XTX +5.2 to +8.3% and +16.9 to +19.6%. On the `threadgroup_scan` row alone, against
  the build before containment, the lower GPU p50 of two harness processes each: the RTX 3090
  +3.2% (NVIDIA 620.70.06, Linux) and the RX 550 +5.3% (RADV, Mesa 26.2.6, Linux). The XTX's
  compiled code shows the cause: the clamp sits in each access's address chain, and the arena's
  clamped loads no longer pair into the driver's two-address LDS loads.
- Threadgroup memory, a function's declared threadgroup variables and its `[[threadgroup(n)]]`
  arguments, reads zero in every threadgroup until the program writes it, as an Apple GPU reads it
  (the translator's null initializers, "Threadgroup memory before the program writes it" in [What a compile makes of the code](../FORMS.md#other-compute-features)).
- On the Intel UHD 630 under Windows (driver 101.2145), a kernel whose thread memory is in the
  private arena can return 1 or 2 wrong results in 512 from one long dispatch of its whole grid,
  intermittently: 2 failing runs of 31 alone at one build and 0 of 31 at the next, and 1 failing
  suite run of 11. No other device the suites run on shows it, no split dispatch has shown it, and a
  kernel that checks each of its reads met no wrong one in 5 runs. The cause is not found.
