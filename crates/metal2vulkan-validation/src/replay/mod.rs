//! Replay streams (`docs/REPLAY-STREAM.md`): their reader and writer, the address map the player
//! moves address arguments by, the player, and its backend over the runtime.

mod addresses;
mod args;
mod binds;
mod covers;
mod dumps;
mod handover;
mod heaps;
mod held_words;
mod managed;
mod new_runtime;
mod player;
mod prepass;
mod range;
mod snippets;
mod stream;
mod translator;
mod value;

pub use covers::SlotStage;
pub use dumps::{compare_dumps, CommandBufferList, Comparison, Difference, Part};
pub use managed::{
    recorded_managed, ManagedCopies, ManagedRefusal, ManagedRow, ManagedSetting, ManagedSource,
    RECORDED_MANAGED,
};
pub use new_runtime::{gauge_records, judged_records, Ended, NewRuntime, VideoHandle, HELD};
pub use player::{
    Backend, Check, CounterRead, Counters, Counts, End, Gauges, IdDiffers, Made, PlayError, Player,
    ReadCopy, Relaid, Report, Shape, Shown,
};
pub use player::{GAUGE_FRAMES, WAIT_COMPLETED};
pub use prepass::{Ahead, AheadGrid};
pub use range::{display_library, recording_range, sidecar, RangeSource, RecordingRange};
pub use snippets::{video_picture, video_surfaces, VIDEO_PICTURES};
pub use stream::{
    segments, Call, StreamError, StreamReader, StreamWriter, FLAG_ANNOUNCED_BYTES_RECORDED,
    FLAG_COMPLETION_BYTES_RECORDED,
};
pub use value::{hex, Hash, Name, Value};

// Under the validation layer, which the candidate's platform gives on Linux and macOS alone.
#[cfg(all(
    test,
    any(m2v_gpu, m2v_cpu_icd),
    any(target_os = "linux", target_os = "macos")
))]
mod rt_replay;
#[cfg(test)]
mod tests;
