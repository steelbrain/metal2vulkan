//! Rows whose kernels call visible functions their pipeline links, beyond
//! [`super::shader_calls`]': functions that recurse in frames of every size, kernels in the calling
//! convention of a framework's linked callbacks, and kernels that keep a large thread-local array.
//!
//! | case | what it holds |
//! |---|---|
//! | `shader-recursion-frames` | visible functions that recurse, alone or in pairs, with 8 or 32 live values or an array of 8 to 64 words, or of 16 or 64 in two dimensions, across the call; each depth from 0 to the deepest `maxCallStackDepth` takes |
//! | `shader-linked-callbacks` | a kernel whose table of buffers lies in thread memory, passed to functions of two linked libraries, one of which stores through its last buffer |
//! | `shader-linked-reach` | a thread's array of 256 KiB, of which the kernel's constants reach a corner, each sum handed to a linked function; and a linked function that reads a texture and a sampler through a `constant void *` |
//! | `shader-linked-bindings` | functions that name at program scope a buffer they read, one they write, a texture, a sampler and threadgroup memory; the first beside the kernel's own name for it, and beside its argument |
//!
//! The Metal Shading Language states the last for "a separately compiled binary function" (4.1, section
//! 5.9): what such a name reads is what the kernel's dispatch binds at its index. Metal's validation layer
//! goes by the kernel's reflection, which does not list the bindings of the functions it links, and
//! stops at the first of them as unused; the recording holds its words beside Metal's answer.
//!
//! A chain of calls past `maxCallStackDepth` has no answer Metal states, so every depth here is
//! under it. The kernel of `private_reach_tiles` that reaches the whole array, `private_reach_rows`,
//! has no row: Metal refuses its pipeline ("Compute function exceeds available stack space"), and
//! the runtime runs it.

use crate::allowance::Allowance;
use crate::degradation::Degradation;
use crate::function_facts::{ConstantAt, ConstantValue};
use crate::replay::{notice_allowance, pixel_sampler_scaling_notice};
use crate::shader_programs::{
    answer, f32s, given, Buffer, Image, Linked, Row, ShaderPrograms, State, Word,
};
use crate::transcript::Element::{F32, U32};
use metal2vulkan::metal::DataType;

/// Every case of this module.
pub fn all() -> [ShaderPrograms; 4] {
    [
        ShaderPrograms {
            name: "shader-recursion-frames",
            rows: frames,
            allowances: Vec::new,
        },
        ShaderPrograms {
            name: "shader-linked-callbacks",
            rows: callbacks,
            allowances: Vec::new,
        },
        ShaderPrograms {
            name: "shader-linked-reach",
            rows: reached,
            allowances: argument_samplers,
        },
        ShaderPrograms {
            name: "shader-linked-bindings",
            rows: bound,
            allowances: || vec![pixel_sampler_scaling_notice()],
        },
    ]
}

/// The notice of a sample through an argument buffer's sampler.
fn argument_samplers() -> Vec<Allowance> {
    vec![notice_allowance(
        Degradation::ArgumentPixelSamplerScaling.code(),
    )]
}

/// A kernel of `fpc_frames`, the functions it links, its `maxCallStackDepth` and the modes it takes.
type Frames = (
    &'static [&'static str],
    &'static [&'static str],
    u32,
    &'static [u32],
);

/// The kernels of `fpc_frames`. The pairs' stacks are made shallower than the lone functions': a device that keeps a
/// thread's stack in its own memory has 16 KiB of it at the least.
const FRAMES: [Frames; 14] = [
    (&["frames_live8"], &["fr_live8"], 8, &[0]),
    (&["frames_live32"], &["fr_live32"], 8, &[0]),
    (&["frames_nest44"], &["fr_nest44"], 8, &[0]),
    (&["frames_nest88"], &["fr_nest88"], 8, &[0]),
    (&["frames_nestv"], &["fr_nestv"], 8, &[0]),
    (&["frames_w8"], &["fr_w8"], 8, &[0]),
    (&["frames_w16"], &["fr_w16"], 8, &[0]),
    (&["frames_w32"], &["fr_w32"], 8, &[0]),
    (&["frames_w64"], &["fr_w64"], 8, &[0]),
    (&["frames_pair"], &["fr_pa", "fr_pb"], 4, &[0, 1, 2]),
    (&["frames_quad"], &["fr_qa", "fr_qb"], 4, &[0]),
    (&["frames_s"], &["fr_sa", "fr_sb"], 3, &[0]),
    (&["frames_t"], &["fr_ta", "fr_tb"], 1, &[0, 1]),
    (&["frames_u"], &["fr_ua", "fr_ub"], 3, &[0]),
];

/// Each kernel over eight threads whose depths run from 0 to one call short of the stack's: the
/// first call takes a place of its own.
fn frames() -> Vec<Row> {
    const FRAMES_OF: &str = "fpc_frames";
    let mut rows =
        vec![Row::new("frames_wide", FRAMES_OF, &["frames_wide"], 8).buffers([answer(0, 8, U32)])];
    for (entries, functions, depth, modes) in FRAMES {
        for mode in modes {
            let linked = Linked {
                fixture: FRAMES_OF,
                functions,
                depth,
            };
            rows.push(
                Row::new(format!("{}/{mode}", entries[0]), FRAMES_OF, entries, 8)
                    .linking(linked)
                    .buffers([
                        answer(0, 8, U32),
                        given(2, (0..8).map(|tid| tid % depth)),
                        given(3, [*mode]),
                    ]),
            );
        }
    }
    rows
}

/// `linked_mps_callbacks` with sources a thread's own place gives, so that each stored value names
/// the buffer and the element it came from.
fn callbacks() -> Vec<Row> {
    const THREADS: u32 = 16;
    let source = |index, first: f32, step: f32| {
        Buffer::of(f32s((0..THREADS).map(|tid| first + step * tid as f32))).at(index, 0)
    };
    let linked = |fixture, functions| Linked {
        fixture,
        functions,
        depth: 1,
    };
    vec![Row::new(
        "callbacks",
        "linked_mps_callbacks",
        &["linked_mps_callbacks"],
        THREADS,
    )
    .linking_both([
        linked(
            "linked/mps_postfix_primary_4xf_to_last_buffer",
            &["postfixPrimary_4xf"],
        ),
        linked(
            "linked/mps_prefix_secondary_tertiary_f_from_buffers",
            &["prefixSecondary_f", "prefixTertiary_f"],
        ),
    ])
    .buffers([
        source(0, 0.0, 1.0),
        source(1, 100.0, 1.0),
        source(2, 1000.0, 2.0),
        answer(3, 4 * THREADS as usize, F32),
        given(4, [0]),
    ])]
}

/// `private_reach_tiles` at the tile sizes 2 and 4, whose other words stay zero; and
/// `ubt_to_visible` over a texture and a sampler.
fn reached() -> Vec<Row> {
    const THREADS: u32 = 4;
    let size = |index, value: u32| ConstantValue {
        at: ConstantAt::Index(index),
        data_type: DataType::UInt,
        bytes: value.to_le_bytes().to_vec(),
    };
    vec![
        Row::new(
            "private_reach_tiles",
            "private_reach_tiles",
            &["private_reach_tiles"],
            THREADS,
        )
        .constants([size(0, 2), size(1, 4)])
        .linking(Linked {
            fixture: "private_reach_functions",
            functions: &["postfix"],
            depth: 1,
        })
        .buffers([
            answer(0, 128 * THREADS as usize, F32),
            Buffer::of(f32s((0..64).map(|at| (at % 7) as f32))).at(1, 0),
        ]),
        Row::new(
            "ubt_to_visible",
            "ubt_untyped_buffer_texture",
            &["ubt_to_visible"],
            1,
        )
        .linking(Linked {
            fixture: "ubt_visible_material",
            functions: &["ubt_shade"],
            depth: 1,
        })
        .buffers([
            Buffer::argument([Word::Texture(Image::Colour(6)), Word::Sampler(State::Clamp)])
                .at(0, 0),
            answer(1, 4, F32),
        ]),
    ]
}

/// The kernels of `linked_bindings`, each over the functions of `linked_binding_functions` it calls.
fn bound() -> Vec<Row> {
    let row = |entry: &'static [&'static str], functions, threads| {
        Row::new(entry[0], "shader_programs/linked_bindings", entry, threads).linking(Linked {
            fixture: "shader_programs/linked_binding_functions",
            functions,
            depth: 1,
        })
    };
    let words = || given(1, (0..8).map(|at| 7 * at + 1));
    let out = || answer(0, 8, U32);
    vec![
        row(&["lb_reads"], &["lb_words", "lb_keeps"], 8).buffers([
            out(),
            words(),
            answer(2, 8, U32),
        ]),
        row(&["lb_both"], &["lb_words"], 8).buffers([out(), words()]),
        row(&["lb_argument"], &["lb_words"], 8).buffers([out(), words()]),
        row(&["lb_texels"], &["lb_samples"], 16)
            .textures([(0, Image::Square)])
            .samplers([(0, State::Clamp)])
            .buffers([answer(0, 64, F32)]),
        row(&["lb_shared"], &["lb_shares"], 8)
            .threadgroup_memory(32)
            .buffers([out()]),
    ]
}
