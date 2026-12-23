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
//! - `parked_heap_handles`: no load reads the handle fields, directly or through a copy, so their
//!   stores need no cell encoding and write nothing (`lower::access::cell`); the struct lies in the
//!   private arena, where an access at a run-time array index past its array goes to the sink, a
//!   zero load or no store (`lower::access::local`). The kernel compiles and passes L3 on every committed profile with
//!   the sampled heap; on the others it is refused as every argument-buffer handle is there,
//!   `ArgumentBufferTextures`.
//! - `parked_heap_handles_read` reads the parked handles back from the cell, and
//!   `parked_heap_handles_copied` reads them through a whole-struct copy into a second cell: the
//!   cell holds each as its heap handle, and the loads read it.
//! - `parked_heap_handles_stepped` reads a weight through the address of another at a run-time
//!   index, offset by a second GEP: that address is no GEP into an array field, its offsets stay
//!   unknown, the struct stays open, and the texture's store into it stays `Lowering(Access)`.
//!
//! `llvm-as` assembles the fixture; a missing tool skips visibly.

use crate::error::{Error, Feature, LowerFamily};
use crate::pipeline::testing::{
    compile, engine_dir, link_and_validate, llvm_assemble, AssembleError,
};
use crate::spirv::testing::committed_profiles;

use super::engine_handles::{has_sampled_heap, uses};

fn fixture() -> Option<Vec<u8>> {
    match llvm_assemble(&engine_dir().join("parked_heap_handles.ll")) {
        Ok(b) => Some(b),
        Err(AssembleError::Missing(why)) => {
            eprintln!("SKIPPED: {why}");
            None
        }
        Err(AssembleError::Rejected(why)) => panic!("llvm-as rejected parked_heap_handles: {why}"),
    }
}

/// Heap handles stored into fields no load reads compile, write nothing there, and pass L3 where
/// the profile has the sampled heap; the struct's arrays are reached at run-time indices, each
/// access bounded to its array.
#[test]
fn heap_handles_parked_where_nothing_reads_them_compile() {
    let Some(bc) = fixture() else { return };
    let mut compiled = 0;
    for (stem, p) in committed_profiles().expect("profiles") {
        match compile(&bc, "parked_heap_handles", &p) {
            Ok(a) => {
                assert!(has_sampled_heap(&p), "{stem}");
                link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem}: L3: {e}"));
                // The sampler's store and the texture's.
                assert_eq!(uses(&a, "access.cell.unread"), 2, "{stem}");
                assert_eq!(uses(&a, "access.cell.store"), 0, "{stem}");
                // The row and weight the loop writes, and the weight the callee reads.
                assert_eq!(uses(&a, "access.private.gep.array"), 3, "{stem}");
                compiled += 1;
            }
            Err(Error::Unsupported(u)) if !has_sampled_heap(&p) => {
                assert_eq!(u.feature, Feature::ArgumentBufferTextures, "{stem}");
            }
            Err(e) => panic!("{stem}: {e}"),
        }
    }
    assert!(compiled > 0, "no committed profile has the sampled heap");
}

/// The same handles read back from the cell, or through a copy of the whole struct into a second
/// cell, are the heap handles stored: each store writes its handle, each load reads one, and the
/// reads and samples through them reach the heap arrays alone.
#[test]
fn heap_handles_parked_and_read_back_compile() {
    let Some(bc) = fixture() else { return };
    for entry in ["parked_heap_handles_read", "parked_heap_handles_copied"] {
        for (stem, p) in committed_profiles().expect("profiles") {
            if !has_sampled_heap(&p) {
                continue;
            }
            let a = compile(&bc, entry, &p).unwrap_or_else(|e| panic!("{stem} {entry}: {e}"));
            link_and_validate(&a, &p).unwrap_or_else(|e| panic!("{stem} {entry}: L3: {e}"));
            assert_eq!(uses(&a, "access.cell.store"), 2, "{stem} {entry}");
            assert_eq!(uses(&a, "access.cell.load"), 2, "{stem} {entry}");
            assert_eq!(uses(&a, "access.cell.unread"), 0, "{stem} {entry}");
        }
    }
}

/// A texture parked in a struct one of whose accesses is offset past its GEP into an array field
/// stays refused where the profile has the sampled heap: the struct holds data, and the texture's
/// handle no longer has the resource ID its bytes are.
#[test]
fn a_heap_texture_parked_among_data_stays_refused() {
    let Some(bc) = fixture() else { return };
    let entry = "parked_heap_handles_stepped";
    for (stem, p) in committed_profiles().expect("profiles") {
        if !has_sampled_heap(&p) {
            continue;
        }
        match compile(&bc, entry, &p).map(|_| ()) {
            Err(Error::Unsupported(u)) if u.feature == Feature::Lowering(LowerFamily::Access) => {}
            other => panic!("{stem} {entry}: {other:?}"),
        }
    }
}
