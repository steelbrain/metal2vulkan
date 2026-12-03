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

/// More values than the scan's analyses answer in any module below, where each answers each of
/// the entry's instructions once (each module has fewer than 100), and far fewer than a walk that
/// answers a shared operand again for each of its uses answers (2^40 and more).
const BOUND: u64 = 1_000;

/// The stores the scan finds in entry `k` of `ll`, and how many values its analyses answered
/// (past [`BOUND`] the scan panics); `None` (a visible skip) without `llvm-as`.
fn bounded_scan(test: &str, ll: &str) -> Option<(Stores, u64)> {
    use crate::check::interface::tests::of_text;
    VISITS.with(|visits| visits.set((0, BOUND)));
    let interface = match of_text(ll, "k", &BTreeMap::new()) {
        Ok(interface) => interface,
        Err(why) if why.contains("unavailable") => {
            eprintln!("SKIP {test}: {why}");
            return None;
        }
        Err(why) => panic!("{test}: {why}"),
    };
    let visits = VISITS.with(|visits| visits.get().0);
    Some((interface.stores.expect("a scanned entry"), visits))
}

/// A kernel `k` over `out` (buffer 0, `float`) and the grid position `tid` (`uint`), with `body`
/// after an `entry:` label.
fn kernel(body: &str) -> String {
    format!(
        r#"
target datalayout = "e-p:64:64:64-i64:64:64-f32:32:32-v64:64:64-v128:128:128"
target triple = "air64-apple-macosx14.0.0"
define void @k(ptr addrspace(1) %out, i32 %tid) {{
entry:
{body}
}}
!air.kernel = !{{!0}}
!0 = !{{ptr @k, !1, !2}}
!1 = !{{}}
!2 = !{{!3, !4}}
!3 = !{{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}}
!4 = !{{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"tid"}}
"#
    )
}

/// A store the scan cannot place of one word-aligned `float` that `float` arithmetic feeds.
fn float_store() -> StoreFacts {
    StoreFacts {
        place: None,
        bytes: (0..4)
            .map(|at| ByteFact {
                kind: ByteKind::Float(at),
                fed: fed(&[Family::FloatArithmetic]),
            })
            .collect(),
        word_aligned: true,
    }
}

/// The index of a store is a chain of 40 `add`s, each adding the last to itself: `2^40 * tid`
/// floats from `out`. Each link is answered once, not once for each path to it, and the store is
/// placed at `2^42 * tid` bytes, its word a `float` product.
#[test]
fn an_index_whose_links_share_an_operand_is_answered_once_a_link() {
    let test = "an_index_whose_links_share_an_operand_is_answered_once_a_link";
    let mut body = String::from("%x0 = zext i32 %tid to i64\n");
    for link in 1..=40 {
        body += &format!("%x{link} = add i64 %x{0}, %x{0}\n", link - 1);
    }
    body += "%p = getelementptr inbounds float, ptr addrspace(1) %out, i64 %x40
%f = uitofp i32 %tid to float
%g = fmul float %f, %f
store float %g, ptr addrspace(1) %p, align 4
ret void";
    let Some((stores, visits)) = bounded_scan(test, &kernel(&body)) else {
        return;
    };
    assert!(visits <= BOUND, "{visits} visits");
    let mut store = float_store();
    store.place = Some(Place {
        axis: 0,
        period: 1 << 42,
        offset: 0,
    });
    assert_eq!(
        stores,
        Stores {
            buffers: BTreeMap::from([(
                0,
                BufferWrites {
                    stores: vec![store],
                    opaque: false,
                }
            )]),
            ..Stores::default()
        }
    );
}

/// A pointer through `links` `select`s, each choosing the last one on both arms, from `out`.
fn select_chain(links: usize) -> String {
    let mut body = String::from(
        "%f = uitofp i32 %tid to float
%c = icmp eq i32 %tid, 0
%p0 = getelementptr inbounds float, ptr addrspace(1) %out, i64 0
",
    );
    for link in 1..=links {
        body += &format!(
            "%p{link} = select i1 %c, ptr addrspace(1) %p{0}, ptr addrspace(1) %p{0}\n",
            link - 1
        );
    }
    body += &format!("store float %f, ptr addrspace(1) %p{links}, align 4\nret void");
    kernel(&body)
}

/// A store through a chain of 40 `select`s of one pointer into `out` writes `out` (the scan
/// cannot place it); through a chain of 70, longer than the 64 links the scan follows, it writes
/// a pointer no buffer argument roots. Each link is answered once, not once for each path to it.
#[test]
fn a_pointer_whose_links_share_an_operand_is_answered_once_a_link() {
    let test = "a_pointer_whose_links_share_an_operand_is_answered_once_a_link";
    let Some((stores, visits)) = bounded_scan(test, &select_chain(40)) else {
        return;
    };
    assert!(visits <= BOUND, "{visits} visits");
    assert_eq!(
        stores,
        Stores {
            buffers: BTreeMap::from([(
                0,
                BufferWrites {
                    stores: vec![float_store()],
                    opaque: false,
                }
            )]),
            ..Stores::default()
        }
    );
    let Some((stores, visits)) = bounded_scan(test, &select_chain(70)) else {
        return;
    };
    assert!(visits <= BOUND, "{visits} visits");
    assert_eq!(
        stores,
        Stores {
            unrooted_device_write: true,
            ..Stores::default()
        }
    );
}

/// A loop steps a pointer into `out` by one float or by two, as `tid` decides, loading and
/// storing through it: the `phi` that carries it lists both steps, each reaching the `phi` again,
/// before `out`. A pointer on such a cycle roots in no buffer argument, so the store writes an
/// unrooted pointer, and each value of the cycle is answered once.
#[test]
fn a_pointer_a_loop_carries_on_two_paths_is_answered_once() {
    let test = "a_pointer_a_loop_carries_on_two_paths_is_answered_once";
    let body = "%f = uitofp i32 %tid to float
br label %loop
loop:
%p = phi ptr addrspace(1) [ %q1, %one ], [ %q2, %two ], [ %out, %entry ]
%i = phi i32 [ 0, %entry ], [ %next, %one ], [ %next, %two ]
%v = load float, ptr addrspace(1) %p, align 4
%g = fmul float %v, %f
store float %g, ptr addrspace(1) %p, align 4
%next = add i32 %i, 1
%done = icmp eq i32 %next, 4
br i1 %done, label %exit, label %step
step:
%c = icmp ult i32 %next, %tid
br i1 %c, label %one, label %two
one:
%q1 = getelementptr inbounds float, ptr addrspace(1) %p, i64 1
br label %loop
two:
%q2 = getelementptr inbounds float, ptr addrspace(1) %p, i64 2
br label %loop
exit:
ret void";
    let Some((stores, visits)) = bounded_scan(test, &kernel(body)) else {
        return;
    };
    assert!(visits <= BOUND, "{visits} visits");
    assert_eq!(
        stores,
        Stores {
            unrooted_device_write: true,
            ..Stores::default()
        }
    );
}
