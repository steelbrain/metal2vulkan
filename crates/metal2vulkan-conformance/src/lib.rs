//! The Metal conformance suite: one case, written once, run on Metal and on the runtime, and
//! compared field by field.
//!
//! The claim under test is that any difference from Metal is a bug unless we announced it. The
//! suite makes that sentence executable:
//!
//! - A case emits a **transcript** ([`transcript`]): a tree of named sites holding what a Metal
//!   program can observe — bytes the GPU wrote with their layout, the answer or typed error of
//!   every call, command buffer statuses, the notices our side announced, and explicit facts about
//!   what did not happen.
//! - Comparison is **exact by default** ([`compare`]). A loosened field names either a degrade
//!   notice's code or an entry of `docs/API.md`'s accepted differences, and the comparison fails
//!   where that entry is gone or the notice did not fire ([`allowance`]).
//! - **Every notice we announce is named by the case**, or the case is divergent. Metal announces
//!   none, so a notice of ours that no declaration of the case names is a difference reaching a
//!   consumer with nothing said about it. The declarations are a set and the announced notices
//!   must be a subset of it: declaring one code never excuses another's.
//! - The **verdicts** stay apart ([`verdict`]): exact, announced, divergent, refused, unrecorded,
//!   and per venue "lacks the device feature".
//! - **Two Metal oracles** ([`validated`]). Plain Metal is the behavioural oracle, because that is
//!   how a consumer runs the runtime. The same case under Metal's own API validation layer is a
//!   second recorded fact, taken in a child process so no assertion of Apple's can end a record
//!   run, and it is the only thing that may justify our refusing a call plain Metal answered.
//! - **Record mode** ([`record`]) takes Metal's answer on this Mac and writes one recording per
//!   case, keyed by chip, macOS build and the release whose Metal it is, with the runs behind it
//!   and the set of outcomes where behaviour varies. **Replay** ([`mod@replay`]) reads the
//!   recording, runs our side and compares, and needs no Metal at all.
//! - A **report** ([`report`]) over a selection gives the verdict counts and the matrix of case
//!   against venue.
//! - A **known-gaps ledger** ([`known_gaps`]) holds the gaps we have written down — a refusal or a
//!   difference nobody announced, optionally scoped to a venue — so one case that keeps an open bug
//!   visible does not make every run red. It changes the exit status and nothing else: the row
//!   still reads `Refused` or `Divergent`, with both answers, and still counts. It is an
//!   expectation, not an allowlist — a gap it does not list fails the run, and a row it lists that
//!   the run no longer holds fails the run too, so a row cannot outlive the bug it stands for.
//!
//! What stays out, because Metal has no counterpart and a host without Metal can have no answer:
//! internal counters, and which variant or pipeline the implementation chose. Those stay device
//! lanes. The closed-vocabulary notice census stays a lane too, and reads the suite's runs through
//! [`transcript::Transcript::announced_notices`].
//!
//! A case that blocks takes the shape the queue and handler lanes take: every make that can block
//! runs on its own thread and is answered within the wait bound, so no wait in a case can hang.

pub mod allowance;
pub mod api_probes;
pub mod archives;
pub mod argument_encoders;
pub mod attribute_coding;
pub mod authored_names;
pub mod beside_writes;
pub mod buffer_texture;
pub mod call_frames;
pub mod case;
pub mod cases;
pub mod chain_probes;
pub mod command_buffer_facts;
pub mod compare;
pub mod compute_descriptors;
pub mod compute_pass;
pub mod consumers_calls;
pub mod degradation;
mod descriptor_reads;
pub mod device;
pub mod device_queries;
pub mod diagnosis;
pub mod diff;
pub mod empty_command_buffers;
pub mod event_orders;
pub mod fence_orders;
pub mod fixture;
pub mod float_columns;
pub mod function_bindings;
pub mod function_facts;
pub mod go_on;
pub mod gpu_fault;
pub mod handler_probes;
pub mod handler_waits;
pub mod heap_query;
pub mod held_memory;
pub mod host_detach;
pub mod host_pages;
pub mod host_writes;
pub mod indirect_commands;
pub mod known_gaps;
pub mod lacked_features;
pub mod late;
pub mod layer_says;
pub mod library_facts;
pub mod linked_runs;
pub mod lost_writes;
pub mod managed_naming;
pub mod measured;
pub mod memory_probes;
pub mod mesh_descriptors;
pub mod metal_tools;
pub mod opencl_arguments;
pub mod order_probes;
pub mod pass_descriptors;
pub mod pipeline_facts;
pub mod pipeline_functions;
pub mod pipeline_handlers;
pub mod pipeline_limits;
pub mod pipeline_option_reflection;
pub mod pipeline_options;
pub mod program_probes;
pub mod queue_orders;
pub mod queue_slots;
pub mod rate_map_space;
pub mod ray_tracing;
pub mod record;
pub mod recording;
pub mod reflected_programs;
pub mod refusals;
pub mod render;
pub mod render_descriptors;
pub mod repeat;
pub mod replay;
pub mod report;
pub mod residency;
pub mod resource_probes;
pub mod rt_side;
pub mod run;
pub mod scene;
pub mod scheduled_handlers;
pub mod shader_programs;
pub mod shared_events;
pub mod sparse_mapping;
pub mod sparse_query;
pub mod stability;
pub mod steps;
pub mod surface;
pub mod surface_turns;
pub mod table_draws;
pub mod texture;
pub mod texture_query;
pub mod texture_views;
pub mod tile_descriptors;
pub mod tiled_textures;
pub mod transcript;
pub mod validated;
pub mod values;
pub mod verdict;
pub mod visible_tables;
pub mod watch;
pub mod work;

#[cfg(target_os = "macos")]
pub mod metal_side;
#[cfg(target_os = "macos")]
mod metal_surface;
#[cfg(target_os = "macos")]
pub mod metal_work;

#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
mod cut_work;
#[cfg(all(test, target_os = "linux", any(m2v_gpu, m2v_cpu_icd)))]
mod moved_blocks;
#[cfg(test)]
mod part;
#[cfg(all(test, any(m2v_gpu, m2v_cpu_icd)))]
mod second_process;
#[cfg(test)]
mod tests;

pub use allowance::{Allowance, Justification, Loosening};
pub use case::{Case, Input, MetalSource, ReRecord, Side, Venue};
pub use recording::{Recording, SUITE_VERSION};
pub use replay::{replay, replay_against, Replayed};
pub use report::Report;
pub use transcript::{Node, Observed, Sites, Transcript, Value};
pub use verdict::Verdict;

/// The SHA-256 of `bytes`, lowercase hexadecimal: the one digest the suite takes.
pub fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::Digest as _;
    let digest = sha2::Sha256::digest(bytes);
    let mut hex = String::with_capacity(digest.len() * 2);
    for byte in digest {
        hex.push_str(&format!("{byte:02x}"));
    }
    hex
}

/// Bytes in a recording, as Base64: a JSON file a reader can diff, with the bytes not spread over
/// one line per element.
pub mod base64_bytes {
    use base64::Engine as _;
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(bytes: &[u8], out: S) -> Result<S::Ok, S::Error> {
        out.serialize_str(&base64::engine::general_purpose::STANDARD.encode(bytes))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(input: D) -> Result<Vec<u8>, D::Error> {
        let text = String::deserialize(input)?;
        base64::engine::general_purpose::STANDARD
            .decode(text.as_bytes())
            .map_err(serde::de::Error::custom)
    }
}
