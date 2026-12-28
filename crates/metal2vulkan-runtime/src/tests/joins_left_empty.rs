//! A join a path reaches with a value it has no use for left out, under a device cfg on every
//! device of the cfg's kind: each kind of `shader_programs/joins_left_empty` stores its own words at
//! its own places, whichever of the kinds the join leaves empty on its path.

use crate::tests::command::on_device::{dispatched, each_device};
use crate::tests::opencl_mode::{words, words_buffer};
use crate::{ComputePipelineDescriptor, FunctionDescriptor, Library, StageSource};
use metal2vulkan_devtools::{fixtures_dir, llvm_assemble};

/// The words a kernel stores over a grid of a side, for a kind.
type Answer = fn(u32, u32) -> Vec<u32>;

/// `texel` of the fixture.
fn texel(kind: u32, [x, y]: [u32; 2]) -> u32 {
    let [r, g, b] = match kind {
        3 => return (x.wrapping_mul(0x9e37_79b1) ^ y).wrapping_mul(0x85eb_ca77),
        0 => [x.wrapping_mul(3), y.wrapping_mul(5), x ^ y].map(|c| c & 255),
        _ => [10, 20, 30],
    };
    r | g << 8 | b << 16 | 0xff00_0000
}

/// The places of a grid of `side`, row after row.
fn places(side: u32) -> impl Iterator<Item = [u32; 2]> {
    (0..side * side).map(move |i| [i % side, i / side])
}

/// `pattern` of the fixture.
fn pattern(side: u32, kind: u32) -> Vec<u32> {
    places(side).map(|at| texel(kind, at)).collect()
}

/// `rows` of the fixture.
fn rows(side: u32, kind: u32) -> Vec<u32> {
    places(side).map(|at| row(kind, at)).collect()
}

/// What `rows` stores at a place.
fn row(kind: u32, at: [u32; 2]) -> u32 {
    let (mut last, mut sum) = (at, 0u32);
    for r in 0..4 {
        let kind = (kind + r * at[1]) & 3;
        sum = sum.wrapping_mul(5).wrapping_add(texel(kind, last));
        if kind != 2 {
            last = [last[1] + kind, last[0] + kind];
        }
    }
    sum
}

/// `trips` of the fixture.
fn trips(side: u32, kind: u32) -> Vec<u32> {
    let mut words = vec![0xDDDD_DDDD; (side * side * 4) as usize];
    for at in places(side) {
        let mut p = at;
        for r in 0..4 {
            let place = ((31 - p[1]) * 32 + 31 - p[0]) * 4 + r;
            words[place as usize] = texel(kind, p);
            p = [(p[1] + r) & 31, (p[0] + r) & 31];
        }
    }
    words
}

#[test]
fn a_store_behind_a_join_a_path_left_empty_lands_at_its_place() {
    let air = llvm_assemble(&fixtures_dir().join("shader_programs/joins_left_empty.ll"));
    let library = Library::from_air(&air).expect("the library");
    let kernels: [(&str, u32, Answer); 3] = [
        ("pattern", 48, pattern),
        ("rows", 48, rows),
        ("trips", 32, trips),
    ];
    each_device(|name, _, device| {
        for (entry, side, answer) in kernels {
            let function = library.function(entry).expect("the kernel");
            let descriptor = ComputePipelineDescriptor::new(StageSource::Function(
                FunctionDescriptor::new(function),
            ));
            let state = (device
                .new_compute_pipeline_state(&descriptor, crate::tests::no_constexpr_samplers))
            .unwrap_or_else(|error| panic!("{name}: {entry}: {error}"));
            // Threadgroups whose sides are powers of two, and ones whose are not.
            for group in [[16, 16, 1], [12, 6, 1]] {
                for kind in 0..4 {
                    let wanted = answer(side, kind);
                    let texels = words_buffer(&device, &vec![0xDDDD_DDDD; wanted.len()]);
                    let of = words_buffer(&device, &[side, kind]);
                    dispatched(name, &device, &state, |encoder| {
                        encoder.set_buffer(Some(&texels), 0, 0)?;
                        encoder.set_buffer(Some(&of), 0, 1)?;
                        encoder.dispatch_threads([side, side, 1], group)
                    });
                    let held = words(&texels);
                    let wrong: Vec<_> = (held.iter().zip(&wanted).enumerate())
                        .filter(|(_, (held, wanted))| held != wanted)
                        .collect();
                    assert!(
                        wrong.is_empty(),
                        "{name}: {entry} of kind {kind} in groups of {group:?}: {} words, \
                         {:x?}",
                        wrong.len(),
                        wrong.first(),
                    );
                }
            }
        }
        println!("{name}: 3 kernels of 4 kinds in 2 sizes of group");
    });
}
