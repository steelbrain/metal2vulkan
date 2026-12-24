use metal2vulkan_validation::index::{
    default_index_path, evidence_status, select_queue, status_counts, EvidenceState, QueueState,
};
use metal2vulkan_validation::reference::References;
use metal2vulkan_validation::source::corpus_root;
use std::collections::BTreeSet;
use std::path::PathBuf;

fn main() {
    if let Err(error) = run() {
        eprintln!("corpus-status: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let mut root = corpus_root();
    let mut index = None;
    let mut limit = 20usize;
    let mut case_ids = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--corpus" => root = PathBuf::from(required(&mut args, "--corpus")?),
            "--private-corpus" => metal2vulkan_validation::source::use_private_corpus_root(
                PathBuf::from(required(&mut args, "--private-corpus")?),
            )?,
            "--index" => index = Some(PathBuf::from(required(&mut args, "--index")?)),
            "--limit" => {
                limit = required(&mut args, "--limit")?
                    .parse()
                    .map_err(|error| format!("invalid --limit: {error}"))?
            }
            "--case-id" => case_ids.push(required(&mut args, "--case-id")?),
            "-h" | "--help" => {
                println!(
                    "usage: corpus-status [--corpus DIR] [--private-corpus DIR] [--index PATH] [--limit N]\n\
                     \x20                    [--case-id HASH]...\n\n\
                     Counts the indexed AIR identities by state, lists the first --limit authored\n\
                     identities that wait for a Metal row (action), and each case whose evidence is\n\
                     not current (evidence, with a slot line for each stored row). --case-id lists\n\
                     the named cases instead, current or not. A row is current for the build that\n\
                     recorded it (its product, executor and oracle); each case's Metal row is the\n\
                     reference environment's (references/metal.json)."
                );
                return Ok(());
            }
            _ => return Err(format!("unknown argument {arg:?}")),
        }
    }
    let index = index.unwrap_or_else(|| default_index_path(&root));
    for (state, count) in status_counts(&index)? {
        println!("{state}\t{count}");
    }
    for row in select_queue(&index, QueueState::Authored, limit)? {
        println!(
            "action\t{}\t{}\t{}\t{}",
            row.state.as_str(),
            row.air_sha256,
            row.entry,
            row.label,
        );
    }
    // The engine slots (`ENV@engine`), the only candidate evidence: a case
    // the executor has not run yet is not a problem, a failed, noted or stale row is.
    let candidate_problem = |state: EvidenceState| {
        matches!(
            state,
            EvidenceState::Failed | EvidenceState::NotedDifference | EvidenceState::Stale
        )
    };
    // Each case's Metal dependency is its one reference row.
    let references = References::load(&References::committed_path())?;
    // Named cases are each listed, current or not; otherwise those of the first `limit` cases whose
    // evidence is not all current.
    let named = case_ids.iter().map(String::as_str).collect::<BTreeSet<_>>();
    let mut listed = BTreeSet::new();
    for row in evidence_status(&root, &references)?
        .into_iter()
        .filter(|row| named.is_empty() || named.contains(row.case_id.as_str()))
        .take(if named.is_empty() { limit } else { usize::MAX })
    {
        if !named.is_empty() {
            listed.insert(row.case_id.clone());
        }
        if !named.is_empty() || row.metal != EvidenceState::Current || candidate_problem(row.vulkan)
        {
            println!(
                "evidence\t{}\tmetal={}\tvulkan={}\t{}",
                row.case_id,
                row.metal.as_str(),
                row.vulkan.as_str(),
                row.translation_error.as_deref().unwrap_or(&row.name)
            );
            for slot in row.slots {
                println!(
                    "slot\t{}\t{}\t{}\t{}",
                    row.case_id,
                    slot.backend,
                    slot.environment_id,
                    slot.state.as_str()
                );
            }
        }
    }
    if let Some(unknown) = named.iter().find(|case_id| !listed.contains(**case_id)) {
        return Err(format!("case_id {unknown} not found"));
    }
    Ok(())
}

fn required(args: &mut impl Iterator<Item = String>, flag: &str) -> Result<String, String> {
    args.next()
        .ok_or_else(|| format!("{flag} requires a value"))
}
