//! The committed case and observation shards are in the layout the store writes.
//!
//! The store sorts every shard it writes through one key per row type (`ShardRow::order_key`):
//! cases by AIR then case name, Metal and candidate rows by case then environment. The store's
//! writers (`put_case`, `delete_named_case`, the upserts) are the only ones; no script or other
//! tool writes these shards. Each key is one slot, so a shard so written has
//! strictly increasing keys, and every row sits in the shard its AIR's hash selects. The readers
//! check slots and placement but not order, so a tool that appends rows instead of installing them
//! through the store leaves a shard the store would never write: 23b3bbbc did that to three
//! MoltenVK shards. Byte-level canonical form is not part of this check: rows of executor v34 still
//! carry the legacy `containment.device_addresses` field that a rewrite drops.

use metal2vulkan_validation::store::CorpusStore;

#[test]
fn committed_shards_keep_the_store_layout() {
    let root = metal2vulkan_devtools::validation_dir().join("corpus");
    let store = CorpusStore::new(&root);
    let errors = store.layout_errors().expect("read the committed shards");
    assert!(
        errors.is_empty(),
        "{} committed shard row(s) leave the layout the store writes; install rows through \
         CorpusStore instead of appending them:\n{}",
        errors.len(),
        errors.join("\n")
    );
}

/// The readers' own checks over the whole store: every case's identity is its computed one and
/// unique, and every committed observation and refusal record names a committed case, with that
/// case's AIR (an observation with its inputs and output too), in a slot of its own. A case
/// re-keyed or deleted on one branch while another committed rows or refusals of its old id leaves
/// records that name no case: `corpus-status --c3` then refuses the whole store (a case was once
/// re-keyed while six refusals of it were recorded on another branch).
#[test]
fn every_committed_observation_and_refusal_names_a_committed_case() {
    let root = metal2vulkan_devtools::validation_dir().join("corpus");
    let store = CorpusStore::new(&root);
    let cases = store.read_all_cases().expect("committed cases");
    let read = [
        (
            "Metal observations",
            store.read_metal(&cases).map(|rows| rows.len()),
        ),
        (
            "vulkan observations",
            store.read_candidates(&cases).map(|rows| rows.len()),
        ),
        (
            "vulkan refusals",
            store.read_refusals(&cases).map(|rows| rows.len()),
        ),
    ];
    let errors: Vec<String> = read
        .iter()
        .filter_map(|(kind, rows)| Some(format!("{kind}: {}", rows.as_ref().err()?)))
        .collect();
    assert!(
        errors.is_empty(),
        "committed records that name no committed case (delete or re-key them with it):\n{}",
        errors.join("\n")
    );
    // The store holds some of each, so the reads checked something.
    assert!(
        !cases.is_empty() && read.iter().all(|(_, rows)| *rows != Ok(0)),
        "{read:?}"
    );
}
