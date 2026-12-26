//! Heap texture and sampler handles parked in a thread struct, end to end.
//!
//! The owned fixture `engine/parked_heap_handles` loads a sampler and a texture from argument
//! buffers (heap handles), passes them by value to a thread struct's constructor, which stores
//! each as a pointer into its field, and hands the struct by reference to a function the compiler
//! keeps out of line. The struct also holds two arrays a loop writes at an index only the run
//! knows, and the callee reads one of them at such an index. Each access of an array is a GEP into
//! an array field, whose offsets provenance bounds to the array (`memory::provenance`), so once the
//! call is inlined the struct is a forwarding cell whose every access is visible
//! (`memory::provenance::cells`).
//!
//! The kernels' stores and loads of the handle fields are plain, so each field read back is the
//! handle stored and no store of one is left (`canon::forward`). With volatile stores the struct
//! keeps them:
//!
//! - `parked_heap_handles`: no load reads the handle fields, directly or through a copy, so their
//!   stores need no cell encoding and write nothing (`lower::access::cell`); the struct lies in the
//!   private arena, where an access at a run-time array index past its array goes to the sink, a
//!   zero load or no store (`lower::access::local`). The kernel compiles and passes L3 on every
//!   committed profile with the sampled heap; on the others it is refused as every argument-buffer
//!   handle is there, `ArgumentBufferTextures`.
//! - `parked_heap_handles_stepped` reads a weight through the address of another at a run-time
//!   index, offset by a second GEP: that address is no GEP into an array field, its offsets stay
//!   unknown, the struct stays open, and a volatile store of the texture into it is refused,
//!   `Lowering(Access)`.

use crate::error::{Error, Feature, LowerFamily};
use crate::pipeline::testing::{compile, engine_dir, link_and_validate, llvm_assemble_text, uses};
use crate::spirv::testing::committed_profiles;

use super::engine_handles::has_sampled_heap;

/// The fixture, and the fixture with every store of a pointer volatile.
fn fixtures() -> [(bool, Vec<u8>); 2] {
    let text = std::fs::read_to_string(engine_dir().join("parked_heap_handles.ll")).expect("text");
    let held = text.replace("  store ptr ", "  store volatile ptr ");
    assert_ne!(text, held);
    [
        (false, llvm_assemble_text(&text)),
        (true, llvm_assemble_text(&held)),
    ]
}

/// Heap handles stored into fields no load reads compile, write nothing there, and pass L3 where
/// the profile has the sampled heap; the struct's arrays are reached at run-time indices, each
/// access bounded to its array.
#[test]
fn heap_handles_parked_where_nothing_reads_them_compile() {
    let mut compiled = 0;
    for (held, bc) in fixtures() {
        for (stem, p) in committed_profiles().expect("profiles") {
            let what = format!("{stem}, held {held}");
            match compile(&bc, "parked_heap_handles", &p) {
                Ok(a) => {
                    assert!(has_sampled_heap(&p), "{what}");
                    link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
                    // The sampler's store and the texture's.
                    let kept = if held { 2 } else { 0 };
                    assert_eq!(uses(&a, "access.cell.unread"), kept, "{what}");
                    assert_eq!(uses(&a, "access.cell.store"), 0, "{what}");
                    // The row and weight the loop writes, and the weight the callee reads.
                    assert_eq!(uses(&a, "access.private.gep.array"), 3, "{what}");
                    compiled += 1;
                }
                Err(Error::Unsupported(u)) if !has_sampled_heap(&p) => {
                    assert_eq!(u.feature, Feature::ArgumentBufferTextures, "{what}");
                }
                Err(e) => panic!("{what}: {e}"),
            }
        }
    }
    assert!(compiled > 0, "no committed profile has the sampled heap");
}

/// The same handles read back from the struct, or through a copy of all of it into a second one, are
/// the heap handles stored, and the reads and samples through them reach the heap arrays alone:
/// plain stores leave no cell, and volatile ones a store and a load of each handle.
#[test]
fn heap_handles_parked_and_read_back_compile() {
    for (held, bc) in fixtures() {
        let moved = if held { 2 } else { 0 };
        for entry in ["parked_heap_handles_read", "parked_heap_handles_copied"] {
            for (stem, p) in committed_profiles().expect("profiles") {
                if !has_sampled_heap(&p) {
                    continue;
                }
                let what = format!("{stem} {entry}, held {held}");
                let a = compile(&bc, entry, &p).unwrap_or_else(|e| panic!("{what}: {e}"));
                link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{what}: L3: {e}"));
                assert_eq!(uses(&a, "access.cell.store"), moved, "{what}");
                assert_eq!(uses(&a, "access.cell.load"), moved, "{what}");
                assert_eq!(uses(&a, "access.cell.unread"), 0, "{what}");
            }
        }
    }
}

/// A struct one of whose accesses is offset past its GEP into an array field holds data: the
/// texture nothing reads back from it leaves with its plain store, and a volatile store of it stays
/// refused, as the handle no longer has the resource ID its bytes are.
#[test]
fn a_heap_texture_parked_among_data_is_not_kept() {
    let entry = "parked_heap_handles_stepped";
    for (held, bc) in fixtures() {
        for (stem, p) in committed_profiles().expect("profiles") {
            if !has_sampled_heap(&p) {
                continue;
            }
            match compile(&bc, entry, &p) {
                Ok(a) if !held => {
                    link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: L3: {e}"));
                }
                Err(Error::Unsupported(u))
                    if held && u.feature == Feature::Lowering(LowerFamily::Access) => {}
                other => panic!("{stem}, held {held}: {:?}", other.map(|_| ())),
            }
        }
    }
}
