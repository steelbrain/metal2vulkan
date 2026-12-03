//! What a need of a state's variant reports (`pipeline::Lowered::kernel`), by what the
//! variant's lowering gave, with no device: the translator's refusal as the variant's own gap
//! (`Gap::PartialSimdgroups` for the emulated-SIMD-group variant), and every other failure as
//! itself, so a translator bug, a limit or an input the compute encoder does not supply never
//! reads as that gap.

use crate::pipeline::{Lowered, VariantRefusal};
use crate::{Error, Gap, KernelInputKind};
use metal2vulkan::error::{Error as TranslationError, InternalError, InternalKind};

/// The emulated variant's gap, as the compute encoder's need of it states it.
fn partial_simdgroups(_: VariantRefusal) -> Error {
    Error::Unsupported(Gap::PartialSimdgroups {
        threads_per_threadgroup: [30, 1, 1],
        width: 32,
    })
}

/// What a need of the variant reports, in words.
fn reported(lowered: &Lowered) -> String {
    match lowered.kernel(partial_simdgroups) {
        Ok(_) => "a module".to_owned(),
        Err(error) => format!("{error:?}"),
    }
}

/// The builder's rejection of the variant, a translator bug, reaches the need as the translator's
/// own error, and the variant's read of an input the encoder does not supply as that gap; only
/// the translator's refusal is the partial-SIMD-group gap.
#[test]
fn a_lowering_error_is_not_reported_as_the_variant_s_gap() {
    let internal = TranslationError::Internal(InternalError::new(
        InternalKind::Build,
        "a constant of a type the builder takes no null of",
    ));
    assert!(
        matches!(
            Lowered::Translation(internal.clone()).kernel(partial_simdgroups),
            Err(Error::Translation { ref error, .. }) if *error == internal
        ),
        "a builder error: {}",
        reported(&Lowered::Translation(internal))
    );
    assert!(
        matches!(
            Lowered::Unsupplied(KernelInputKind::Slot).kernel(partial_simdgroups),
            Err(Error::Unsupported(Gap::KernelInput {
                kind: KernelInputKind::Slot
            }))
        ),
        "an input the encoder does not supply, of its kind: {}",
        reported(&Lowered::Unsupplied(KernelInputKind::Slot))
    );
    assert!(
        matches!(
            Lowered::Refused(VariantRefusal::Translator).kernel(partial_simdgroups),
            Err(Error::Unsupported(Gap::PartialSimdgroups { .. }))
        ),
        "the translator's refusal: {}",
        reported(&Lowered::Refused(VariantRefusal::Translator))
    );
}

/// The translator's refusal of the partial-threadgroups variant keeps its cause
/// (`VariantRefusal::of`): the vote word, each structure of the kernel's the translator names
/// (`PartialThreadgroupsCause`), and any other refusal, which names none. The cache directory
/// keeps each under a marker of its own (`cache::REFUSALS`), no two alike and none the observer's
/// answer, so a refusal read back from it names the same cause. The causes are read from the
/// translator's source ([`partial_threadgroups_causes`]), so a cause the translator adds without
/// a marker here fails the test.
#[test]
fn a_variant_refusal_keeps_the_translator_s_cause() {
    use crate::cache::{refusal_marker, OBSERVES, REFUSALS};
    use metal2vulkan::error::{Cause, Feature, PartialThreadgroupsCause, Unsupported};
    use std::collections::BTreeSet;
    let of = |cause: Option<Cause>| {
        let mut refused = Unsupported::not_implemented(Feature::PartialThreadgroups);
        refused.cause = cause;
        VariantRefusal::of(&refused)
    };
    let vote = Cause::PartialThreadgroups(PartialThreadgroupsCause::VoteWord);
    assert_eq!(of(Some(vote)), VariantRefusal::VoteWord);
    assert_eq!(of(None), VariantRefusal::Translator);
    // Each cause the translator declares is kept under exactly one marker: the vote word's, or
    // its structure's.
    let causes = partial_threadgroups_causes();
    assert!(causes.iter().any(|name| name == "VoteWord"), "{causes:?}");
    for name in &causes {
        let kept: Vec<VariantRefusal> = (REFUSALS.iter())
            .map(|&(why, _)| why)
            .filter(|why| match why {
                VariantRefusal::VoteWord => name == "VoteWord",
                VariantRefusal::Structure(cause) => format!("{cause:?}") == *name,
                VariantRefusal::Translator => false,
            })
            .collect();
        assert_eq!(kept.len(), 1, "{name}: kept under {kept:?}");
    }
    let structures: Vec<PartialThreadgroupsCause> = (REFUSALS.iter())
        .filter_map(|&(why, _)| match why {
            VariantRefusal::Structure(cause) => Some(cause),
            VariantRefusal::VoteWord | VariantRefusal::Translator => None,
        })
        .collect();
    assert_eq!(structures.len() + 1, causes.len(), "{causes:?}");
    let mut kept = vec![VariantRefusal::VoteWord, VariantRefusal::Translator];
    for cause in structures {
        let why = of(Some(Cause::PartialThreadgroups(cause)));
        assert_eq!(why, VariantRefusal::Structure(cause));
        kept.push(why);
    }
    for why in kept {
        let marker = refusal_marker(why);
        let back: Vec<VariantRefusal> = (REFUSALS.iter())
            .filter(|&&(_, m)| m == marker)
            .map(|&(w, _)| w)
            .collect();
        assert_eq!(back, [why], "{why:?}");
    }
    let markers: BTreeSet<&[u8]> = REFUSALS.iter().map(|&(_, marker)| marker).collect();
    assert_eq!(markers.len(), REFUSALS.len());
    assert!(!markers.contains(OBSERVES));
}

/// The variants of the translator's `PartialThreadgroupsCause`, in declaration order, read from
/// its source (`error/mod.rs`): each line of the enum's body that is not a comment or an
/// attribute names one.
fn partial_threadgroups_causes() -> Vec<String> {
    let path = crate::tests::crate_dir().join("../metal2vulkan/src/error/mod.rs");
    let text = (std::fs::read_to_string(&path))
        .unwrap_or_else(|error| panic!("reading {}: {error}", path.display()));
    let start = (text.find("pub enum PartialThreadgroupsCause {"))
        .unwrap_or_else(|| panic!("{}: no PartialThreadgroupsCause", path.display()));
    let body = &text[start..];
    let body = &body[body.find('{').expect("the body") + 1..body.find("\n}").expect("its end")];
    (body.lines().map(str::trim))
        .filter(|line| !(line.is_empty() || line.starts_with("//") || line.starts_with("#[")))
        .map(|line| line.trim_end_matches(',').to_owned())
        .collect()
}
