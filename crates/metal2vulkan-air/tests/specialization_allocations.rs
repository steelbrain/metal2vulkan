//! The heap allocations one specialization makes, those of the module's copy it takes among them,
//! counted by an allocator of this test's own: a count that is the same at every run, beside which
//! a time says little.

use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use metal2vulkan_air::budget::{Budget, Meter};
use metal2vulkan_air::canon::{specialize, SpecRequest};

static ALLOCATIONS: AtomicU64 = AtomicU64::new(0);

struct Counting;

// SAFETY: every call is the system allocator's, with the caller's own arguments.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Relaxed);
        // SAFETY: the caller's.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: the caller's.
        unsafe { System.dealloc(pointer, layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Relaxed);
        // SAFETY: the caller's.
        unsafe { System.realloc(pointer, layout, size) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Two of the engine's fixtures without calls to expand, and the most allocations a
/// specialization of each may make.
const ROWS: [(&str, u64); 2] = [("int24_products.ll", 1290), ("simd_votes.ll", 1300)];

/// One test alone in this binary, so no other thread allocates beside it.
#[test]
fn a_specialization_allocates_no_more_than_it_did() {
    let engine = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../metal2vulkan-validation/fixtures/public/engine");
    let mut over = Vec::new();
    for (name, most) in ROWS {
        let text = std::fs::read_to_string(engine.join(name)).expect("the fixture");
        let bitcode = metal2vulkan_devtools::llvm_assemble_text(&text);
        let meter = || Meter::new(&Budget::standard());
        let decoded = metal2vulkan_air::decode(&bitcode, &mut meter()).expect("the module");
        let mut made = 0;
        for entry in &decoded.abi.entries {
            let request = SpecRequest {
                entry: entry.name.to_string(),
                constants: BTreeMap::new(),
                call_stack_depth: 1,
                open_cl_mode: false,
            };
            let before = ALLOCATIONS.load(Relaxed);
            let copy = decoded.code();
            let entry = specialize(copy.module, &copy.abi, &request, &mut meter());
            made += ALLOCATIONS.load(Relaxed) - before;
            entry.expect("the entry");
        }
        println!("{name}: {made} allocations, at most {most}");
        if made > most {
            over.push((name, made, most));
        }
    }
    assert!(over.is_empty(), "(fixture, allocations, most): {over:?}");
}
