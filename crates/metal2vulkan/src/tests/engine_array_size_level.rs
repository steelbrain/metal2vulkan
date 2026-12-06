//! An array-size query declared with a trailing `i32` level operand
//! (`i32 @air.get_array_size_texture_2d_array(ptr addrspace(1), i32)`), end to end.
//!
//! - Of a non-multisampled array (a 1D, 2D or cube array, sampled or read-write, and a depth 2D
//!   or cube array), on every committed profile the query compiles to the module of the same kernel
//!   with the query declared without the operand, word for word, or meets the same typed outcome
//!   (a runtime input the profile needs, or a capability it lacks), whatever level the call passes
//!   (the constant 0, the constant 9, or a value the kernel loads). Every module links and passes
//!   L3 (`G-val`), and each size query in it is at the constant level 0 (`OpImageQuerySizeLod`) or
//!   of a storage view (`OpImageQuerySize`): the operand's value reaches no query.
//! - Of a multisampled array, which has one level, the operand is no form of the query: decode
//!   refuses the call `InvalidInput` (`DeclaredSignatureMismatch`, naming the declaration and the
//!   function that calls it), on every profile.
//!
//! MSL's `get_array_size()` takes no level, so no authored MSL compiles to the operand form; the
//! kernels here are written as IR. `llvm-as` assembles them; without it the tests skip visibly.

use crate::air::error::{DiagName, InputErrorKind, IntrinsicError};
use crate::device::profile::DeviceProfile;
use crate::error::{Error, Needs};
use crate::pipeline::testing::{compile, link_and_validate, llvm_assemble_text, AssembleError};
use crate::spirv::testing::committed_profiles;

const OP_CONSTANT: u32 = 43;
const OP_CONSTANT_NULL: u32 = 46;
const OP_IMAGE_QUERY_SIZE_LOD: u32 = 103;
const OP_IMAGE_QUERY_SIZE: u32 = 104;

/// A kernel `k` that stores the array size of its texture `t` (`[[texture(0)]]`, of type `$TY`
/// and access `$ACCESS`) to word 0 of `out` (`[[buffer(0)]]`), and copies word 1 of `out`, which
/// a call may pass as the query's level, to word 2, so that load is live whatever the call passes.
/// `$DECL` and `$CALL` are the declaration's and the call's trailing level operand, if any.
const KERNEL: &str = r#"target triple = "air64_v28-apple-macosx26.0.0"

define void @k(ptr addrspace(1) %t, ptr addrspace(1) noundef "air-buffer-no-alias" %out) {
entry:
  %lp = getelementptr inbounds i32, ptr addrspace(1) %out, i64 1
  %l = load i32, ptr addrspace(1) %lp, align 4
  %n = tail call i32 @$NAME(ptr addrspace(1) %t$CALL)
  store i32 %n, ptr addrspace(1) %out, align 4
  %kp = getelementptr inbounds i32, ptr addrspace(1) %out, i64 2
  store i32 %l, ptr addrspace(1) %kp, align 4
  ret void
}

declare i32 @$NAME(ptr addrspace(1)$DECL)

!air.kernel = !{!0}
!air.version = !{!4}
!air.language_version = !{!5}
!0 = !{ptr @k, !1, !2}
!1 = !{}
!2 = !{!6, !7}
!6 = !{i32 0, !"air.texture", !"air.location_index", i32 0, i32 1, !"$ACCESS", !"air.arg_type_name", !"$TY", !"air.arg_name", !"t"}
!7 = !{i32 1, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"out"}
!4 = !{i32 2, i32 8, i32 0}
!5 = !{!"Metal", i32 4, i32 0, i32 0}
"#;

/// The non-multisampled arrays: the query's name, the texture's type and its access.
const ARRAYS: [(&str, &str, &str); 8] = [
    (
        "air.get_array_size_texture_1d_array",
        "texture1d_array<float, sample>",
        "air.sample",
    ),
    (
        "air.get_array_size_texture_1d_array",
        "texture1d_array<float, read_write>",
        "air.read_write",
    ),
    (
        "air.get_array_size_texture_2d_array",
        "texture2d_array<float, sample>",
        "air.sample",
    ),
    (
        "air.get_array_size_texture_2d_array",
        "texture2d_array<float, read_write>",
        "air.read_write",
    ),
    (
        "air.get_array_size_texture_cube_array",
        "texturecube_array<float, sample>",
        "air.sample",
    ),
    (
        "air.get_array_size_texture_cube_array",
        "texturecube_array<float, read_write>",
        "air.read_write",
    ),
    (
        "air.get_array_size_depth_2d_array",
        "depth2d_array<float, sample>",
        "air.sample",
    ),
    (
        "air.get_array_size_depth_cube_array",
        "depthcube_array<float, sample>",
        "air.sample",
    ),
];

/// The multisampled arrays, which have one level.
const MS_ARRAYS: [(&str, &str, &str); 2] = [
    (
        "air.get_array_size_texture_2d_ms_array",
        "texture2d_ms_array<float, read>",
        "air.read",
    ),
    (
        "air.get_array_size_depth_2d_ms_array",
        "depth2d_ms_array<float, read>",
        "air.read",
    ),
];

/// A trailing level operand: what the declaration states and what the call passes.
struct Level {
    decl: &'static str,
    call: &'static str,
    what: &'static str,
}

/// The query without a level.
const WITHOUT: Level = Level {
    decl: "",
    call: "",
    what: "without a level",
};

/// The levels a call passes: the constant 0, another constant, and a value the kernel loads. The
/// array length is the same at every level, so each compiles alike: no instruction reads the
/// operand.
const LEVELS: [Level; 3] = [
    Level {
        decl: ", i32",
        call: ", i32 0",
        what: "at level 0",
    },
    Level {
        decl: ", i32",
        call: ", i32 9",
        what: "at level 9",
    },
    Level {
        decl: ", i32",
        call: ", i32 %l",
        what: "at a loaded level",
    },
];

fn assemble((name, ty, access): (&str, &str, &str), level: &Level) -> Option<Vec<u8>> {
    let text = KERNEL
        .replace("$NAME", name)
        .replace("$TY", ty)
        .replace("$ACCESS", access)
        .replace("$DECL", level.decl)
        .replace("$CALL", level.call);
    match llvm_assemble_text(&text) {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected {name}: {why}\n{text}"),
    }
}

/// What a profile makes of a kernel.
enum Outcome {
    /// The linked words, past L3.
    Words(Vec<u32>),
    /// A runtime input the profile needs, or a capability it lacks: the typed outcome's text.
    Gap(String),
}

/// The outcome of `k` in `bc` on `p`; any refusal but a runtime input or a typed device gap fails
/// the test.
fn outcome(bc: &[u8], p: &DeviceProfile, what: &str) -> Outcome {
    match compile(bc, "k", p) {
        Ok(a) => {
            let (_, words) = link_and_validate(&a, p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
            Outcome::Words(words)
        }
        Err(Error::NeedsInput(input)) => Outcome::Gap(format!("{input:?}")),
        Err(Error::Unsupported(u)) if matches!(u.needs, Needs::AnyOf(_)) => {
            Outcome::Gap(format!("{:?} {:?}", u.feature, u.needs))
        }
        Err(e) => panic!("{what}: {e}"),
    }
}

/// The instructions of a SPIR-V module, each with its opcode word.
fn insts(words: &[u32]) -> Vec<&[u32]> {
    let mut out = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let n = ((words[i] >> 16) as usize).max(1);
        out.push(&words[i..(i + n).min(words.len())]);
        i += n;
    }
    out
}

/// `words` holds a size query, and each `OpImageQuerySizeLod` in it is at the constant level 0.
fn queries_at_level_zero(words: &[u32], what: &str) {
    let insts = insts(words);
    let zero = |id: u32| {
        insts.iter().any(|w| match w[0] & 0xFFFF {
            OP_CONSTANT => w[2] == id && w[3..] == [0],
            OP_CONSTANT_NULL => w[2] == id,
            _ => false,
        })
    };
    let mut queries = 0;
    for w in &insts {
        match w[0] & 0xFFFF {
            OP_IMAGE_QUERY_SIZE_LOD => {
                assert!(
                    zero(w[4]),
                    "{what}: a size query at a level not the constant 0"
                );
                queries += 1;
            }
            OP_IMAGE_QUERY_SIZE => queries += 1,
            _ => {}
        }
    }
    assert!(queries > 0, "{what}: no size query");
}

/// Of a non-multisampled array, the query with a level compiles to the module of the query without
/// one on every committed profile, or meets the same typed outcome. Without that form of the
/// declaration, decode refuses the call, so the test fails.
#[test]
fn an_array_size_query_with_a_level_compiles_as_the_query_without() {
    let profiles = committed_profiles().expect("profiles");
    let mut compiled = 0;
    for array in ARRAYS {
        let Some(without) = assemble(array, &WITHOUT) else {
            return;
        };
        let mut levels = Vec::new();
        for level in &LEVELS {
            let Some(bc) = assemble(array, level) else {
                return;
            };
            levels.push((level.what, bc));
        }
        let mut on = 0;
        for (stem, p) in &profiles {
            let what = format!("{stem}: {} of a {}", array.0, array.1);
            let want = outcome(&without, p, &format!("{what} {}", WITHOUT.what));
            if let Outcome::Words(words) = &want {
                queries_at_level_zero(words, &what);
                on += 1;
            }
            for (level, bc) in &levels {
                let what = format!("{what} {level}");
                match (outcome(bc, p, &what), &want) {
                    (Outcome::Words(got), Outcome::Words(want)) => assert!(
                        got == *want,
                        "{what}: {} words, against {} without a level; the first difference at \
                         word {:?}",
                        got.len(),
                        want.len(),
                        got.iter().zip(want).position(|(a, b)| a != b)
                    ),
                    (Outcome::Gap(got), Outcome::Gap(want)) => assert_eq!(&got, want, "{what}"),
                    (Outcome::Words(_), Outcome::Gap(want)) => {
                        panic!("{what}: compiled, and without a level: {want}")
                    }
                    (Outcome::Gap(got), Outcome::Words(_)) => {
                        panic!("{what}: {got}, and without a level compiled")
                    }
                }
            }
        }
        assert!(
            on > 0,
            "{} of a {}: compiled on no profile",
            array.0,
            array.1
        );
        compiled += on;
    }
    eprintln!("{compiled} kernels compiled, each with every level alike");
}

/// Of a multisampled array, the declaration with a level is no form of the query: decode refuses
/// its call `InvalidInput` (`DeclaredSignatureMismatch`), naming the declaration and the kernel,
/// on every profile, where the query without one compiles.
#[test]
fn a_multisampled_array_size_query_with_a_level_is_refused_at_decode() {
    let profiles = committed_profiles().expect("profiles");
    for array in MS_ARRAYS {
        let (name, ty, _) = array;
        let (Some(without), Some(with)) = (assemble(array, &WITHOUT), assemble(array, &LEVELS[0]))
        else {
            return;
        };
        let mut on = 0;
        for (stem, p) in &profiles {
            let what = format!("{stem}: {name} of a {ty}");
            if let Outcome::Words(words) = outcome(&without, p, &format!("{what} without a level"))
            {
                queries_at_level_zero(&words, &what);
                on += 1;
            }
            let e = match compile(&with, "k", p) {
                Err(Error::InvalidInput(e)) => e,
                other => panic!("{what} with a level: {:?}", other.map(|_| ())),
            };
            assert_eq!(
                e.kind,
                InputErrorKind::Intrinsic(IntrinsicError::DeclaredSignatureMismatch {
                    name: DiagName::new(name),
                }),
                "{what}"
            );
            assert_eq!(
                e.at.in_function().map(|(f, b, i)| (f.to_string(), b, i)),
                Some(("k".to_owned(), None, None)),
                "{what}"
            );
        }
        assert!(
            on > 0,
            "{name} of a {ty}: compiled on no profile without a level"
        );
    }
}
