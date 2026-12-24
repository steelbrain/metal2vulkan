//! The heap blocks one compile takes for each SPIR-V instruction it writes, counted by an allocator
//! of this test's own: a count that is the same at every run, beside which a time says little.
//!
//! A translation holds many small lists, and one more block an instruction is a cost no other test
//! sees: its bytes are few, and `engine_bounded_growth` measures how the cost grows, not how large
//! it is. The bounds stand a tenth above what the engine takes.

mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use metal2vulkan::device::{Device, DeviceDescription};
use metal2vulkan::library::Library;
use metal2vulkan::pipeline::{
    ComputePipelineDescriptor, FunctionDescriptor, LoweringInputs, StageSource,
};
use metal2vulkan::Budget;

static BLOCKS: AtomicU64 = AtomicU64::new(0);

struct Counting;

// SAFETY: every call is the system allocator's, with the caller's own arguments.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        BLOCKS.fetch_add(1, Relaxed);
        // SAFETY: the caller's.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: the caller's.
        unsafe { System.dealloc(pointer, layout) }
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        BLOCKS.fetch_add(1, Relaxed);
        // SAFETY: the caller's.
        unsafe { System.realloc(pointer, layout, size) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Kernels of the engine's fixtures, and the most blocks a compile of each may take for every
/// thousand instructions of its module: one whose body is large, where each pass's own lists show,
/// and two whose module's tables weigh as much.
const ROWS: [(&str, &str, u64); 3] = [
    ("wps_shuffles.ll", "wps_float_k32_s64", 8_600),
    ("tns_mm_left.ll", "tns_mm_left", 34_000),
    ("simd_votes.ll", "simd_votes", 4_400),
];

/// The instructions of a module: each states its length in its first word, after a header of five.
fn instructions(spirv: &[u32]) -> u64 {
    let mut rest = spirv.get(5..).expect("a header");
    let mut count = 0;
    while let Some(&first) = rest.first() {
        rest = rest.get(first as usize >> 16..).expect("an instruction");
        count += 1;
    }
    count
}

/// One test alone in this binary, so no other thread allocates beside it.
#[test]
fn a_compile_takes_no_more_heap_blocks_than_its_bound() {
    let profile = metal2vulkan_devtools::profiles_dir().join("runtime-floor.json");
    let text = std::fs::read_to_string(profile).expect("the profile");
    let description = DeviceDescription::from_khronos_json(&text, None).expect("runtime-floor");
    let device = Device::from_queries(description).expect("runtime-floor");
    let budget = Budget::default();
    let compile = |bitcode: &[u8], name: &str| {
        let library = Library::from_air(bitcode).expect("the module");
        let entry = library.functions().position(|f| f.name == name);
        let entry = u32::try_from(entry.expect("the kernel")).expect("few");
        let function = FunctionDescriptor::new(library.function_at(entry).expect("the kernel"));
        let compiled = device
            .compile_function(&function, &LoweringInputs::new(), &budget)
            .expect("the kernel compiles");
        let descriptor = ComputePipelineDescriptor::new(StageSource::Compiled(compiled));
        let pipeline = device.compile_compute_pipeline(&descriptor, &budget);
        instructions(&pipeline.expect("the pipeline compiles").stage.spirv)
    };
    let mut over = Vec::new();
    for (fixture, name, most) in ROWS {
        let text = std::fs::read_to_string(metal2vulkan_devtools::engine_dir().join(fixture));
        let bitcode = common::llvm_as(&text.expect("the fixture"));
        // The first compile of a process also makes the tables it makes once.
        compile(&bitcode, name);
        let before = BLOCKS.load(Relaxed);
        let instructions = compile(&bitcode, name);
        let blocks = BLOCKS.load(Relaxed) - before;
        let rate = blocks * 1000 / instructions;
        println!("{name}: {blocks} blocks, {instructions} instructions, {rate} a thousand, at most {most}");
        if rate > most {
            over.push((name, rate, most));
        }
    }
    assert!(
        over.is_empty(),
        "(kernel, blocks a thousand instructions, most): {over:?}"
    );
}
