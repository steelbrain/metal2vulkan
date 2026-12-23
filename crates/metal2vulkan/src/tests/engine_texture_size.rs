//! A texture slot's width and height, one pushed word (`PushField::TextureSize`).
//!
//! A query of a slot's width or height reads the word and asks nothing of the image, whatever the
//! texture's type but a 3D texture and a texture buffer, whose size no word holds. The words never
//! make a function's fields spill into its parameter block: a function whose fields fit the push
//! window without them and not with them asks its images.

use std::fmt::Write as _;

use crate::library::FunctionArtifact;
use crate::pipeline::sym::PushField;
use crate::pipeline::testing::{compile, link_and_validate, llvm_assemble_text};
use crate::spirv::testing::committed_profiles;

const OP_IMAGE_QUERY_SIZE_LOD: u32 = 103;
const OP_IMAGE_QUERY_SIZE: u32 = 104;

/// A kernel `k` that adds up the widths of `textures` textures of type `ty` and access `access`
/// at level 0 (`$name(t, 0)`, or `name(t)` where it takes no `level`) and word 0 of each of
/// `buffers` buffers, and stores the sum to word 0 of `[[buffer(0)]]`.
fn kernel(
    (name, level, ty, access): (&str, bool, &str, &str),
    textures: u32,
    buffers: u32,
) -> String {
    let (declared, passed) = match level {
        true => (", i32", ", i32 0"),
        false => ("", ""),
    };
    let (mut params, mut body, mut nodes, mut list) =
        (Vec::new(), String::new(), String::new(), Vec::new());
    let mut sum = "0".to_owned();
    for t in 0..textures {
        params.push(format!("ptr addrspace(1) %t{t}"));
        let n = params.len() - 1;
        writeln!(
            body,
            "  %w{t} = tail call i32 @{name}(ptr addrspace(1) %t{t}{passed})"
        )
        .unwrap();
        writeln!(body, "  %s{t} = add i32 {sum}, %w{t}").unwrap();
        sum = format!("%s{t}");
        list.push(format!("!{}", 10 + n));
        writeln!(nodes, r#"!{} = !{{i32 {n}, !"air.texture", !"air.location_index", i32 {t}, i32 1, !"{access}", !"air.arg_type_name", !"{ty}", !"air.arg_name", !"t{t}"}}"#, 10 + n).unwrap();
    }
    for b in 0..=buffers {
        params.push(format!("ptr addrspace(1) %b{b}"));
        let n = params.len() - 1;
        if b > 0 {
            writeln!(body, "  %l{b} = load i32, ptr addrspace(1) %b{b}, align 4").unwrap();
            writeln!(body, "  %a{b} = add i32 {sum}, %l{b}").unwrap();
            sum = format!("%a{b}");
        }
        list.push(format!("!{}", 10 + n));
        writeln!(nodes, r#"!{} = !{{i32 {n}, !"air.buffer", !"air.location_index", i32 {b}, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"uint", !"air.arg_name", !"b{b}"}}"#, 10 + n).unwrap();
    }
    format!(
        r#"target triple = "air64_v28-apple-macosx26.0.0"

define void @k({params}) {{
entry:
{body}  store i32 {sum}, ptr addrspace(1) %b0, align 4
  ret void
}}

declare i32 @{name}(ptr addrspace(1){declared})

!air.kernel = !{{!0}}
!air.version = !{{!4}}
!air.language_version = !{{!5}}
!0 = !{{ptr @k, !1, !2}}
!1 = !{{}}
!2 = !{{{list}}}
!4 = !{{i32 2, i32 8, i32 0}}
!5 = !{{!"Metal", i32 4, i32 0, i32 0}}
{nodes}"#,
        params = params.join(", "),
        list = list.join(", "),
    )
}

/// How many slots of `a` push their size, and how many size queries `words` holds.
pub(super) fn sizes((a, words): (&FunctionArtifact, &[u32])) -> (usize, usize) {
    let pushed = (a.interface.push.fields.iter())
        .filter(|f| matches!(f.field, PushField::TextureSize(_)))
        .count();
    let (mut at, mut queries) = (5, 0);
    while let Some(first) = words.get(at) {
        let op = first & 0xffff;
        queries += usize::from([OP_IMAGE_QUERY_SIZE_LOD, OP_IMAGE_QUERY_SIZE].contains(&op));
        at += ((first >> 16) as usize).max(1);
    }
    (pushed, queries)
}

/// A slot's width is its pushed word on every committed profile, with no query of the image, and
/// a 3D texture's and a texture buffer's is a query, with no word.
#[test]
fn a_slots_width_is_a_pushed_word_but_for_a_volume_and_a_texel_buffer() {
    let sample = "air.sample";
    let of = [
        (
            (
                "air.get_width_texture_1d",
                true,
                "texture1d<float, sample>",
                sample,
            ),
            (1, false),
        ),
        (
            (
                "air.get_width_texture_2d",
                true,
                "texture2d<float, sample>",
                sample,
            ),
            (1, false),
        ),
        (
            (
                "air.get_width_texture_2d",
                true,
                "texture2d<float, write>",
                "air.write",
            ),
            (1, false),
        ),
        (
            (
                "air.get_width_texture_2d_array",
                true,
                "texture2d_array<float, sample>",
                sample,
            ),
            (1, false),
        ),
        (
            (
                "air.get_width_texture_cube",
                true,
                "texturecube<float, sample>",
                sample,
            ),
            (1, false),
        ),
        (
            (
                "air.get_width_texture_3d",
                true,
                "texture3d<float, sample>",
                sample,
            ),
            (0, true),
        ),
        (
            (
                "air.get_width_texture_buffer_1d",
                false,
                "texture_buffer<float, read>",
                "air.read",
            ),
            (0, true),
        ),
    ];
    let profiles = committed_profiles().expect("profiles");
    for (texture, want) in of {
        let bc = llvm_assemble_text(&kernel(texture, 1, 0));
        for (stem, p) in &profiles {
            let what = format!("{} on {stem}", texture.2);
            let a = compile(&bc, "k", p).unwrap_or_else(|e| panic!("{what}: {e}"));
            let (_, words) = link_and_validate(&a, p).unwrap_or_else(|e| panic!("{what}: {e}"));
            let (pushed, queries) = sizes((&a, &words));
            assert_eq!(
                (pushed, queries > 0),
                want,
                "{what}: pushed sizes, and whether an image is asked"
            );
        }
    }
}

/// Two slots' sizes beside more and more buffers: pushed while every field fits the push window
/// with them, asked of the images where only the words would make the fields spill, and in the
/// parameter block where the function's other fields spill too.
#[test]
fn pushed_sizes_never_make_the_fields_spill() {
    let texture = (
        "air.get_width_texture_2d",
        true,
        "texture2d<float, sample>",
        "air.sample",
    );
    let profiles = committed_profiles().expect("profiles");
    let mut asked = 0;
    for (stem, p) in &profiles {
        // The states met: whether the function has a parameter block, and its pushed sizes.
        let mut met = Vec::new();
        for buffers in 0..31 {
            let bc = llvm_assemble_text(&kernel(texture, 2, buffers));
            let what = format!("{buffers} buffers on {stem}");
            let a = compile(&bc, "k", p).unwrap_or_else(|e| panic!("{what}: {e}"));
            let (_, words) = link_and_validate(&a, p).unwrap_or_else(|e| panic!("{what}: {e}"));
            let state = (
                a.interface.push.argument_table_size > 0,
                sizes((&a, &words)),
            );
            assert!(
                [(false, (2, 0)), (false, (0, 2)), (true, (2, 0))].contains(&state),
                "{what}: {state:?}"
            );
            asked += usize::from(state == (false, (0, 2)));
            if met.last() != Some(&state) {
                met.push(state);
            }
        }
        assert_eq!(met.first(), Some(&(false, (2, 0))), "{stem}: {met:?}");
        assert!(met.is_sorted_by_key(|m| (m.0, m.1 .1)), "{stem}: {met:?}");
    }
    assert!(asked > 0, "no function meets the words' own spill");
}
