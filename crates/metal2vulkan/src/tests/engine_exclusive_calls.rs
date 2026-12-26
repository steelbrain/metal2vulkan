//! What a kernel weighs whose functions are called from places no thread passes twice
//! (`air::canon::merge`): one body of each such function, and no stack of frames for it.
//!
//! Two shapes. A generated kernel calls one large function from every arm of one switch, which
//! makes one call and one body of it. The kernels of the `shader_programs/exclusive_calls` fixture
//! call functions from the arms of nested switches, one after another and in loops, so that some
//! calls are left: of the one with four loops so many that it goes over a stack of frames instead.
//! The bounds are the entry weights (`spirv::roll::entry_weight`) on every identity profile, rounded
//! up.

use std::fmt::Write as _;

use super::engine_word_phases::identity_profiles;
use crate::pipeline::testing::{
    compile_kept, fixtures_dir, kernel_meta, link_and_validate, llvm_assemble, llvm_assemble_text,
    meter, spirv_insts, HEADER,
};
use crate::spirv::roll::entry_weight;

/// The arms of the generated switch, and the multiplies of the function each calls.
const ARMS: u32 = 160;
const WORK: u32 = 1000;

/// A kernel that calls `work` from each arm of one switch.
fn one_switch() -> String {
    let mut text =
        format!("{HEADER}define internal i32 @work(ptr addrspace(1) %p, i32 %x0) #0 {{\n");
    for n in 0..WORK {
        let _ = writeln!(text, "  %x{} = mul i32 %x{n}, %x{n}", n + 1);
    }
    let _ = writeln!(
        text,
        "  store i32 %x{WORK}, ptr addrspace(1) %p, align 4\n  ret i32 %x7\n}}"
    );
    text.push_str(
        "define void @one_switch(ptr addrspace(1) %p, i32 %t) {\n  %kind = load i32, ptr addrspace(1) %p, align 4\n  switch i32 %kind, label %join [\n",
    );
    for n in 0..ARMS {
        let _ = writeln!(text, "    i32 {n}, label %arm{n}");
    }
    text.push_str("  ]\n");
    let mut phi = String::from("[ 0, %0 ]");
    for n in 0..ARMS {
        let _ = writeln!(
            text,
            "arm{n}:\n  %a{n} = xor i32 %kind, {}\n  %b{n} = call i32 @work(ptr addrspace(1) %p, i32 %a{n})\n  %c{n} = add i32 %b{n}, %a{n}\n  br label %join",
            n * 7 + 3
        );
        let _ = write!(phi, ", [ %c{n}, %arm{n} ]");
    }
    let _ = writeln!(
        text,
        "join:\n  %out = phi i32 {phi}\n  store i32 %out, ptr addrspace(1) %p, align 4\n  ret void\n}}\nattributes #0 = {{ noinline }}\n{}",
        kernel_meta("one_switch", 1)
    );
    text
}

/// `OpLoopMerge`.
const LOOP_MERGE: u32 = 246;

#[test]
fn functions_called_from_exclusive_places_keep_one_body() {
    let made = llvm_assemble_text(&one_switch());
    let fixture = llvm_assemble(&fixtures_dir().join("shader_programs/exclusive_calls.ll"));
    let profiles = identity_profiles();
    assert!(!profiles.is_empty());
    let rows = [
        (&made, "one_switch", 3_500u64, Some(0)),
        (&fixture, "xc_one_after_another", 18_000, None),
        (&fixture, "xc_in_a_loop", 18_000, None),
        (&fixture, "xc_in_four_loops", 12_000, None),
    ];
    let mut over = String::new();
    for (stem, p) in &profiles {
        for (bitcode, entry, bound, loops) in rows {
            let (a, _, module) =
                compile_kept(bitcode, entry, p).unwrap_or_else(|e| panic!("{stem} {entry}: {e}"));
            link_and_validate(&a, p).unwrap_or_else(|e| panic!("{stem} {entry}: L3: {e}"));
            let weight = entry_weight(&module, &mut meter()).expect("a weight");
            let looped = (spirv_insts(&a.module.words).iter())
                .filter(|inst| inst.first().is_some_and(|w| w & 0xffff == LOOP_MERGE))
                .count();
            if weight > bound || loops.is_some_and(|loops| loops != looped) {
                let _ = writeln!(
                    over,
                    "{stem} {entry}: weight {weight} of {bound}, {looped} loops"
                );
            }
        }
    }
    assert!(over.is_empty(), "{over}");
}
