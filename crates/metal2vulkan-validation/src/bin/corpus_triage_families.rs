//! `corpus-triage`'s focused audits: one structural family each, its rows selected by their cached
//! facts ([`AuditTarget`], independent of any requirement) and classified again from their
//! sources.

use metal2vulkan_validation::executor_contract::{
    layoutless_handles::Unplaced, ulong_texture_calls,
};
use metal2vulkan_validation::library_module::{defined_function_names, public_library_modules};
use metal2vulkan_validation::requirement::ToolingRequirement;
use metal2vulkan_validation::source::{
    for_each_indexed_source_analysis, public_source_path, SourceRow,
};
use metal2vulkan_validation::triage::{
    audit_rasterization_rate_map, classify, layoutless_handles, layoutless_untraced_steps,
    select_cached_audit_target_after, AuditTarget, StructuralTriage,
};
use std::collections::BTreeMap;
use std::path::Path;

/// The families an audit names, each by its `--audit` value.
pub(crate) const FAMILIES: [(&str, AuditTarget); 10] = [
    ("indirect-commands", AuditTarget::IndirectCommands),
    (
        "rasterization-rate-maps",
        AuditTarget::RasterizationRateMaps,
    ),
    ("sample-rate", AuditTarget::SampleRate),
    ("ulong-textures", AuditTarget::UlongTextures),
    (
        "layoutless-buffer-handles",
        AuditTarget::LayoutlessBufferHandles,
    ),
    ("fragment-varyings", AuditTarget::FragmentVaryings),
    ("linked-functions", AuditTarget::LinkedFunctions),
    ("tile-functions", AuditTarget::TileFunctions),
    ("mesh-draws", AuditTarget::MeshDraws),
    ("barriers", AuditTarget::Barriers),
];

/// What a row has of its family.
struct Shape {
    /// The row's own fields.
    fields: String,
    /// What the summary counts rows by: a kind, and what the row has of it.
    counted: Vec<(&'static str, String)>,
}

/// The shape of `source`, classified as `row`, in the family `target`; `None` where it is not of
/// the family.
fn shape(
    target: AuditTarget,
    source: &SourceRow,
    row: &StructuralTriage,
) -> Result<Option<Shape>, String> {
    let each = |kind: &'static str, names: &mut dyn Iterator<Item = String>| -> Vec<_> {
        names.map(|name| (kind, name)).collect()
    };
    let one = |fields: String| Shape {
        counted: vec![("shape", fields.clone())],
        fields,
    };
    Ok(match target {
        AuditTarget::IndirectCommands => row
            .uses_indirect_commands
            .then(|| one(format!("stage={}", source.stage))),
        AuditTarget::RasterizationRateMaps => {
            audit_rasterization_rate_map(source)?.map(|map| one(map.shape()))
        }
        AuditTarget::SampleRate => {
            let features = (row.sample_rate.iter())
                .map(|feature| {
                    (serde_json::to_value(feature).ok())
                        .and_then(|value| value.as_str().map(str::to_owned))
                        .unwrap_or_else(|| format!("{feature:?}"))
                })
                .collect::<Vec<_>>();
            (!features.is_empty()).then(|| one(features.join("+")))
        }
        AuditTarget::UlongTextures => {
            let calls = ulong_texture_calls(&row.air_calls)
                .map(str::to_owned)
                .collect::<Vec<_>>();
            (row.ulong_texture && !calls.is_empty()).then(|| Shape {
                fields: format!("operations={}", calls.len()),
                counted: each("operation", &mut calls.into_iter()),
            })
        }
        AuditTarget::LayoutlessBufferHandles => {
            if !row.layoutless_buffer_handles {
                return Ok(None);
            }
            let handles = layoutless_handles(source)?.unwrap_or_default();
            let unplaced =
                (row.tooling_requirements).contains(&ToolingRequirement::LayoutlessBufferHandle);
            if unplaced != handles.unplaced() {
                return Err(format!(
                    "{}: the requirement and the trace's reasons disagree",
                    source.key()
                ));
            }
            let reasons = handles.reasons().collect::<Vec<_>>();
            let steps = match reasons.contains(&Unplaced::Untraced) {
                true => layoutless_untraced_steps(source)?,
                false => Default::default(),
            };
            let named = reasons.iter().map(|reason| reason.as_str().to_owned());
            let mut counted = each("reason", &mut named.clone());
            // Where the trace gave up on the row's handles, apart for a row raised for that alone.
            counted.extend(each("untraced-step", &mut steps.iter().cloned()));
            if reasons == [Unplaced::Untraced] {
                counted.push(("untraced-only", "rows".into()));
                counted.extend(each("untraced-only-step", &mut steps.iter().cloned()));
            }
            Some(Shape {
                fields: format!(
                    "unplaced={unplaced}\treasons={}\tsteps={}",
                    listed(named),
                    listed(steps)
                ),
                counted,
            })
        }
        AuditTarget::FragmentVaryings => (!row.fragment_varyings.is_empty()).then(|| Shape {
            fields: format!("types={}", row.fragment_varyings.join(",")),
            counted: each("type", &mut row.fragment_varyings.iter().cloned()),
        }),
        AuditTarget::LinkedFunctions => (!row.linked_functions.is_empty()).then(|| Shape {
            fields: format!("symbols={}", row.linked_functions.join(",")),
            counted: each("symbol", &mut row.linked_functions.iter().cloned()),
        }),
        AuditTarget::TileFunctions => {
            let calls = (row.air_calls.keys())
                .filter(|name| name.contains(".implicit_imageblock."))
                .cloned()
                .collect::<Vec<_>>();
            row.tile_function.then(|| Shape {
                fields: format!("operations={}", calls.len()),
                counted: each("operation", &mut calls.into_iter()),
            })
        }
        AuditTarget::Barriers => {
            let calls = ["air.wg.barrier", "air.simdgroup.barrier"]
                .map(|name| (name, row.air_calls.get(name).copied().unwrap_or(0)));
            let called = calls.iter().filter(|(_, count)| *count > 0);
            (called.clone().count() > 0).then(|| Shape {
                fields: format!("wg={}\tsimdgroup={}", calls[0].1, calls[1].1),
                counted: each("call", &mut called.map(|(name, _)| (*name).to_owned())),
            })
        }
        AuditTarget::MeshDraws => row.mesh_draw.as_ref().map(|draw| {
            let stage = draw.stage.entry_list().to_string();
            // The stages a row of it needs that nothing supplies: which generated stage would let
            // a case draw it.
            let missing = || {
                draw.missing
                    .iter()
                    .map(|stage| stage.entry_list().to_string())
            };
            let mut counted = vec![
                ("stage", stage.clone()),
                ("needs", format!("{stage}:{}", listed(missing()))),
            ];
            counted.extend(each("missing", &mut missing()));
            let payload = match (draw.payload, draw.payload_size) {
                (false, _) => "none".to_string(),
                (true, Some(size)) => size.to_string(),
                (true, None) => "unsized".to_string(),
            };
            Shape {
                fields: format!(
                    "stage={stage}\tpayload={payload}\tmissing={}",
                    listed(missing())
                ),
                counted,
            }
        }),
    })
}

/// `names` joined by commas, `none` where there are none.
fn listed(names: impl IntoIterator<Item = String>) -> String {
    let names = names.into_iter().collect::<Vec<_>>();
    match names.is_empty() {
        true => "none".into(),
        false => names.join(","),
    }
}

/// The focused audit of the family `name`: at most `limit` of its rows after `after`, each
/// classified again from its source, and an error where one is no longer of the family. Prints a
/// line a row unless `summary_only`: `NAME`, the row's key (its second field begins with the row's
/// SHA-256, so the rows feed `--audit translation --hash-file`), its stage, its entry, its label
/// where it is a public fixture's, else `private`, its shape and its requirements; then a summary,
/// and the rows by requirement and by each kind its shapes count. A linked symbol names the public
/// linked modules (`fixtures/public/linked/`) that define it.
pub(crate) fn audit(
    (name, target): (&str, AuditTarget),
    (root, index): (&Path, &Path),
    after: Option<&str>,
    limit: usize,
    summary_only: bool,
) -> Result<(), String> {
    let hashes = select_cached_audit_target_after(index, target, after, limit)?;
    let mut requirements = BTreeMap::<&str, usize>::new();
    let mut counted = BTreeMap::<(&str, String), usize>::new();
    let (mut public, mut required) = (0usize, 0usize);
    for_each_indexed_source_analysis(root, index, &hashes, |source| {
        let row = classify(&source)?;
        let shape = shape(target, &source, &row)?.ok_or_else(|| {
            format!(
                "{}: its cached facts put it in {name}, its source does not",
                source.key()
            )
        })?;
        let label = public_source_path(&source.label).map(|_| source.label.as_str());
        public += usize::from(label.is_some());
        required += usize::from(!row.tooling_requirements.is_empty());
        let named = || (row.tooling_requirements.iter()).map(|requirement| requirement.as_str());
        if !summary_only {
            println!(
                "{name}\t{}\t{}\t{}\t{}\t{}\trequirements={}",
                source.key(),
                source.stage,
                source.entry,
                label.unwrap_or("private"),
                shape.fields,
                listed(named().map(str::to_owned))
            );
        }
        for requirement in named() {
            *requirements.entry(requirement).or_default() += 1;
        }
        for has in shape.counted {
            *counted.entry(has).or_default() += 1;
        }
        Ok(())
    })?;
    println!(
        "{name}-summary\tselected={}\tpublic={public}\tprivate={}\trequired={required}\tfirst={}\tlast={}",
        hashes.len(),
        hashes.len() - public,
        hashes.first().map_or("none", String::as_str),
        hashes.last().map_or("none", String::as_str),
    );
    for (requirement, count) in requirements {
        println!("{name}-requirement\t{count}\t{requirement}");
    }
    let definers = match target {
        AuditTarget::LinkedFunctions => definers()?,
        _ => BTreeMap::new(),
    };
    for ((kind, what), count) in counted {
        let modules = match kind {
            "symbol" => {
                let modules = definers.get(&what).cloned().unwrap_or_default();
                format!("\tpublic_modules={}", listed(modules))
            }
            _ => String::new(),
        };
        println!("{name}-{kind}\t{count}\t{what}{modules}");
    }
    Ok(())
}

/// The labels of the public linked modules that define each function.
fn definers() -> Result<BTreeMap<String, Vec<String>>, String> {
    let mut definers = BTreeMap::<String, Vec<String>>::new();
    for module in public_library_modules()? {
        for function in defined_function_names(&module.air_ll) {
            definers
                .entry(function)
                .or_default()
                .push(module.label.clone());
        }
    }
    Ok(definers)
}
