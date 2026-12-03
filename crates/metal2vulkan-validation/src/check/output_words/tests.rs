//! The output-word scan over public fixtures: placed stores and the families that feed each word.

use super::*;
use crate::check::loop_free::DecodedModule;
use metal2vulkan_devtools::{
    fixtures_dir, llvm_assemble, validation_dir, workspace_dir, AssembleError,
};

/// The committed public case named `name`.
fn public_case(name: &str) -> AuthoredCase {
    let cases = validation_dir().join("corpus").join("cases");
    let mut shards = std::fs::read_dir(&cases)
        .expect("the committed cases")
        .map(|entry| entry.expect("a shard").path())
        .collect::<Vec<_>>();
    shards.sort();
    shards
        .iter()
        .flat_map(|shard| {
            std::fs::read_to_string(shard)
                .expect("a committed shard")
                .lines()
                .map(|line| serde_json::from_str::<AuthoredCase>(line).expect("a case"))
                .collect::<Vec<_>>()
        })
        .find(|case| case.name == name)
        .unwrap_or_else(|| panic!("no committed case {name}"))
}

/// The output words of the committed case `name` over its public fixture, or `None` where `llvm-as`
/// is missing.
fn public_words(name: &str) -> Option<OutputWords> {
    let case = public_case(name);
    let source = case.public_source.clone().expect("a public source");
    let fixture = workspace_dir().join(&source);
    assert!(fixture.starts_with(fixtures_dir()), "{source}");
    let bitcode = match llvm_assemble(&fixture) {
        Ok(bitcode) => bitcode,
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            return None;
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected {source}: {why}"),
    };
    let decoded = DecodedModule::from_bitcode(name, &bitcode).expect("a decoded module");
    let abi = decoded.abi().expect("the AIR ABI");
    let interface = AirInterface::new(decoded.module(), abi, &case.entry, &BTreeMap::new())
        .expect("the interface");
    Some(interface.output_words(&case))
}

fn fed(families: &[Family]) -> Families {
    Families::of(families)
}

/// Every thread of `float-products-flushed-before-rounding` stores three `float4`s at
/// `48 * tid`, `+ 16` and `+ 32`: the words repeat every 12, each a `float`, the first eight fed by
/// products alone and the last four by `dot`; no word is another thread's, so the access-order note
/// reaches none, and past the 64 threads' words nothing is written.
#[test]
fn placed_stores_give_each_word_its_own_operations() {
    let Some(words) = public_words("float-products-flushed-before-rounding") else {
        return;
    };
    let product = WordFacts {
        shape: WordShape::Float,
        fed_by: fed(&[Family::FloatArithmetic]),
    };
    let dot = WordFacts {
        shape: WordShape::Float,
        fed_by: fed(&[Family::Dot]),
    };
    let mut expected = vec![product; 8];
    expected.extend([dot; 4]);
    assert_eq!(words.words, expected);
    assert_eq!(words.written_words, Some(64 * 12));
    assert_eq!(words.word(64 * 12), WordFacts::UNWRITTEN);
}

/// `fused-multiply-add-rounding-and-fmuladd-without-fast-math` stores one 16-byte vector a thread:
/// two `float` fused multiply-adds, a word of two `half` ones packed by `zext`, `shl` and `or`, and
/// a `float` product. Only the `half` word is fed by `half` arithmetic: its bitcasts and packing
/// keep the family of the `half` operations, and the `float` words, whose operands are loaded and
/// never `half`, take none.
#[test]
fn packed_halves_keep_their_lanes_and_operations() {
    let Some(words) = public_words("fused-multiply-add-rounding-and-fmuladd-without-fast-math")
    else {
        return;
    };
    let fma = fed(&[Family::Fma]);
    let half_fma = fed(&[Family::Fma, Family::HalfArithmetic]);
    let float = |fed_by| WordFacts {
        shape: WordShape::Float,
        fed_by,
    };
    let halves = WordFacts {
        shape: WordShape::Halves {
            low: true,
            high: true,
        },
        fed_by: half_fma,
    };
    assert_eq!(
        words.words,
        vec![
            float(fma),
            float(fma),
            halves,
            float(fed(&[Family::FloatArithmetic]))
        ]
    );
    assert_eq!(words.written_words, Some(1024 * 4));
}

/// An output that is no buffer argument's range takes its lanes from its declared format and is
/// fed by anything: every note reaches it.
#[test]
fn an_output_no_store_describes_is_reached_by_every_note() {
    use crate::case::{RenderTargetResource, TextureFormat};
    let mut case = crate::case::attachmentless_fragment_test_case("11".repeat(32), "main".into());
    case.render_targets = vec![RenderTargetResource {
        index: 0,
        format: TextureFormat::Rgba16Float,
        dimensions: [1, 1],
        initial_bytes_b64: String::new(),
    }];
    case.output = OutputSelection::RenderTarget {
        index: 0,
        origin: [0, 0],
        dimensions: [1, 1],
    };
    let words = output_words_by_format(&case);
    assert_eq!(
        words.word(5),
        WordFacts::unknown(WordShape::Halves {
            low: true,
            high: true,
        })
    );
}

/// `unclamped-and-clamped-lod-of-a-texture-selected-per-quad` returns a `float4` to its
/// `rgba32_float` target: red and green the two level-of-detail queries of a texture its position
/// selects, blue and alpha constants. Each texel's first two words are fed by the texture's
/// operations and the position, its last two by nothing: a texture's note reaches the first two
/// alone, and the dot product's note none.
#[test]
fn a_render_targets_words_take_the_returned_colours_operations() {
    use crate::observation_contract::words::{reach, Reach};
    use metal2vulkan::pipeline::PrecisionNote;
    let Some(words) = public_words("unclamped-and-clamped-lod-of-a-texture-selected-per-quad")
    else {
        return;
    };
    let lod = WordFacts {
        shape: WordShape::Float,
        fed_by: fed(&[Family::FloatArithmetic, Family::Texture, Family::StageInput]),
    };
    let constant = WordFacts {
        shape: WordShape::Float,
        fed_by: Families::NONE,
    };
    assert_eq!(words.words, vec![lod, lod, constant, constant]);
    assert_eq!(words.written_words, None);
    let reaches = |note, word: usize| match reach(note) {
        Reach::Every => true,
        Reach::Families(families) => words.word(word).fed_by.meets(families),
    };
    let texture = PrecisionNote::DeviceSampleLevel;
    let dot = PrecisionNote::NativeDot;
    // Texel 5's words: 20 to 23.
    assert!(reaches(texture, 20) && reaches(texture, 21));
    assert!(!reaches(texture, 22) && !reaches(texture, 23));
    assert!((20..24).all(|word| !reaches(dot, word)));
}

/// `helper-threads-in-a-fragment-function-over-full-quads` returns a `uint4` of helper queries
/// and quad ballots: every word is fed by group operations alone. Its twin after a discard
/// (`helper-threads-after-a-discard-over-full-quads`) discards where its position decides, so each
/// word is also fed by the branch that decides it: the position and the arithmetic on it.
#[test]
fn a_helper_query_and_a_discard_feed_a_render_targets_words() {
    let Some(whole) = public_words("helper-threads-in-a-fragment-function-over-full-quads") else {
        return;
    };
    let group = WordFacts {
        shape: WordShape::Opaque,
        fed_by: fed(&[Family::Group]),
    };
    assert_eq!(whole.words, vec![group; 4]);
    let Some(discarding) = public_words("helper-threads-after-a-discard-over-full-quads") else {
        return;
    };
    let decided = WordFacts {
        shape: WordShape::Opaque,
        fed_by: fed(&[Family::FloatArithmetic, Family::Group, Family::StageInput]),
    };
    assert_eq!(discarding.words, vec![decided; 4]);
}
