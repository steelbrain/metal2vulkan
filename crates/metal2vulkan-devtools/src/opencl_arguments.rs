//! An OpenCL kernel of any number of buffer-indexed arguments, in the shape Apple's OpenCL
//! compiler writes it (`__entry_many` loads each value from its constant pointer and calls the
//! kernel, an internal function), and what it computes. The translator's, the front end's and the
//! runtime's tests run it.
//!
//! For thread `i` of [`THREADS`], with `x` the word argument `k` holds for it (a pointer's word
//! `i`, or the value): each pointer `k` takes `2 x + k` at word `THREADS + i`, and argument 0, a
//! pointer, the sum of every `(k + 1) x` at word `2 * THREADS + i`.

/// The threads of the kernel's dispatch.
pub const THREADS: u32 = 4;

/// The words a pointer argument's buffer holds.
pub const WORDS: usize = 3 * THREADS as usize;

/// One argument.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Argument {
    /// `__global uint *`.
    Pointer,
    /// `uint`, by value.
    Value,
}

/// `pointers` pointers, then `values` values.
pub fn arguments(pointers: usize, values: usize) -> Vec<Argument> {
    let mut all = vec![Argument::Pointer; pointers];
    all.resize(pointers + values, Argument::Value);
    all
}

/// The kernel's module, LLVM text; its entry is `__entry_many`. The first of `arguments` is a
/// pointer.
///
/// [`typed_module`] is the same module in the text Metal's own assembler reads.
pub fn module(arguments: &[Argument]) -> String {
    use Argument::{Pointer, Value};
    assert_eq!(arguments.first(), Some(&Pointer));
    let list = |of: &dyn Fn(usize, Argument) -> String| {
        let each: Vec<String> = (arguments.iter().enumerate())
            .map(|(k, &a)| of(k, a))
            .collect();
        each.join(", ")
    };
    let entry = list(&|k, a| match a {
        Pointer => format!("ptr addrspace(1) %a{k}"),
        Value => format!("ptr addrspace(2) %a{k}"),
    });
    let inner = list(&|k, a| match a {
        Pointer => format!("ptr addrspace(1) %a{k}"),
        Value => format!("i32 %a{k}"),
    });
    let passed = list(&|k, a| match a {
        Pointer => format!("ptr addrspace(1) %a{k}"),
        Value => format!("i32 %v{k}"),
    });
    let mut out = format!(
        "target datalayout = \"e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32\"\n\
target triple = \"air64_v29-apple-macosx27.0.0\"\n\
define void @__entry_many({entry}) #0 {{\nentry:\n"
    );
    for (k, _) in (arguments.iter().enumerate()).filter(|(_, &a)| a == Value) {
        out += &format!("  %v{k} = load i32, ptr addrspace(2) %a{k}, align 4\n");
    }
    out += &format!(
        "  tail call fastcc void @many({passed})\n  ret void\n}}\n\
define internal fastcc void @many({inner}) #0 {{\nentry:\n\
  %id = tail call i32 @air.get_global_id.i32(i32 0) #1\n\
  %i = zext i32 %id to i64\n\
  %o = add i64 %i, {THREADS}\n\
  %p = add i64 %i, {}\n",
        2 * THREADS
    );
    let mut sum = String::from("0");
    for (k, &a) in arguments.iter().enumerate() {
        let x = match a {
            Pointer => {
                out += &format!(
                    "  %r{k} = getelementptr inbounds i32, ptr addrspace(1) %a{k}, i64 %i\n  \
%x{k} = load i32, ptr addrspace(1) %r{k}, align 4\n  \
%d{k} = shl i32 %x{k}, 1\n  \
%e{k} = add i32 %d{k}, {k}\n  \
%w{k} = getelementptr inbounds i32, ptr addrspace(1) %a{k}, i64 %o\n  \
store i32 %e{k}, ptr addrspace(1) %w{k}, align 4\n"
                );
                format!("%x{k}")
            }
            Value => format!("%a{k}"),
        };
        out += &format!(
            "  %m{k} = mul i32 {x}, {}\n  %s{k} = add i32 {sum}, %m{k}\n",
            k + 1
        );
        sum = format!("%s{k}");
    }
    let o = 5 + arguments.len();
    out += &format!(
        "  %q = getelementptr inbounds i32, ptr addrspace(1) %a0, i64 %p\n  \
store i32 {sum}, ptr addrspace(1) %q, align 4\n  ret void\n}}\n\
declare i32 @air.get_global_id.i32(i32) #1\n\
attributes #0 = {{ nounwind }}\n\
attributes #1 = {{ nounwind readnone willreturn }}\n\
!air.kernel = !{{!0}}\n!air.version = !{{!1}}\n!air.language_version = !{{!2}}\n\
!air.compile_options = !{{!{o}, !{}, !{}}}\n\
!0 = !{{ptr @__entry_many, !3, !4}}\n\
!1 = !{{i32 2, i32 9, i32 0}}\n\
!2 = !{{!\"Metal\", i32 1, i32 1, i32 0}}\n\
!3 = !{{}}\n\
!4 = !{{{}}}\n",
        o + 1,
        o + 2,
        list(&|k, _| format!("!{}", 5 + k)),
    );
    // Metal makes no pipeline of OpenCL mode of a module without its compile options.
    for (at, option) in ["denorms", "fast_math", "framebuffer_fetch"]
        .iter()
        .enumerate()
    {
        out += &format!("!{} = !{{!\"air.compile.{option}_disable\"}}\n", o + at);
    }
    for (k, &a) in arguments.iter().enumerate() {
        let role = match a {
            Pointer => format!(
                "!\"air.buffer\", !\"air.location_index\", i32 {k}, i32 1, !\"air.read_write\", !\"air.address_space\", i32 1"
            ),
            Value => format!("!\"air.constant\", !\"air.location_index\", i32 {k}, i32 1"),
        };
        out += &format!(
            "!{} = !{{i32 {k}, {role}, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"a{k}\"}}\n",
            5 + k
        );
    }
    out
}

/// [`module`] with typed pointers, as Metal's assembler (`xcrun metal-as`) reads it.
pub fn typed_module(arguments: &[Argument]) -> String {
    typed(&module(arguments), arguments)
}

/// [`fold_module`] with typed pointers, as [`typed_module`].
pub fn typed_fold_module(inputs: usize, each: bool) -> String {
    typed(
        &fold_module(inputs, each),
        &vec![Argument::Pointer; inputs + 1],
    )
}

/// `text`, a module here of `arguments`, with typed pointers.
fn typed(text: &str, arguments: &[Argument]) -> String {
    let parameters: Vec<&str> = (arguments.iter())
        .map(|a| match a {
            Argument::Pointer => "i32 addrspace(1)*",
            Argument::Value => "i32 addrspace(2)*",
        })
        .collect();
    text.replace("ptr addrspace(1)", "i32 addrspace(1)*")
        .replace("ptr addrspace(2)", "i32 addrspace(2)*")
        .replace(
            "!{ptr @__entry_many",
            &format!("!{{void ({})* @__entry_many", parameters.join(", ")),
        )
}

/// `text`, one of the modules here, its kernel declared with OpenCL C's
/// `work_group_size_hint(64, 1, 1)` and `vec_type_hint(float4)`, as Apple's OpenCL compiler writes
/// them.
pub fn hinted(text: &str) -> String {
    let entry = "@__entry_many, !3, !4}";
    assert_eq!(text.matches(entry).count(), 1);
    text.replace(entry, "@__entry_many, !3, !4, !90000, !90001}")
        + "!90000 = !{!\"air.vec_type_hint\", !\"float4\"}\n\
!90001 = !{!\"air.work_group_size_hint\", i32 64, i32 1, i32 1}\n"
}

/// What an argument's node states of its type: the type's name, and its size and alignment, which a
/// pointer to `void` states neither of.
pub type Typed<'a> = (&'a str, Option<(u32, u32)>);

/// `text`, one of the modules here, argument `k`'s node naming `types[k]`, as Apple's OpenCL compiler
/// names it for an argument declared so. A value named with no size is a `__constant` pointer. The
/// code still reads each argument as a `uint`.
pub fn retyped(text: &str, types: &[Typed<'_>]) -> String {
    let mut out = text.to_owned();
    for (k, &(name, layout)) in types.iter().enumerate() {
        let own = format!(
            "!\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"a{k}\"}}"
        );
        assert_eq!(out.matches(&own).count(), 1);
        let sized = layout.map_or(String::new(), |(size, align)| {
            format!(
                "!\"air.arg_type_size\", i32 {size}, !\"air.arg_type_align_size\", i32 {align}, "
            )
        });
        let named =
            format!("{sized}!\"air.arg_type_name\", !\"{name}\", !\"air.arg_name\", !\"a{k}\"}}");
        out = out.replace(&own, &named);
        if layout.is_none() {
            let value =
                format!("!{{i32 {k}, !\"air.constant\", !\"air.location_index\", i32 {k}, i32 1, ");
            let pointer = format!(
                "!{{i32 {k}, !\"air.buffer\", !\"air.location_index\", i32 {k}, i32 1, !\"air.read\", !\"air.address_space\", i32 2, "
            );
            out = out.replace(&value, &pointer);
        }
    }
    out
}

/// The word argument `k` holds for thread `thread`, a value every thread's.
pub fn held(arguments: &[Argument], k: usize, thread: u32) -> u32 {
    let own = match arguments[k] {
        Argument::Pointer => thread,
        Argument::Value => 0,
    };
    1000 * (k as u32 + 1) + own
}

/// What pointer argument `k`'s buffer holds before the dispatch, or a value's one word.
pub fn before(arguments: &[Argument], k: usize) -> Vec<u32> {
    match arguments[k] {
        Argument::Value => vec![held(arguments, k, 0)],
        Argument::Pointer => (0..WORDS as u32)
            .map(|word| match word < THREADS {
                true => held(arguments, k, word),
                false => 0xEEEE_EEEE,
            })
            .collect(),
    }
}

/// What pointer argument `k`'s buffer holds after the dispatch, where argument `n` held
/// `held(n, thread)`.
pub fn after(arguments: &[Argument], k: usize, held: impl Fn(usize, u32) -> u32) -> Vec<u32> {
    let mut words = vec![0xEEEE_EEEE; WORDS];
    for i in 0..THREADS {
        let at = i as usize;
        words[at] = held(k, i);
        words[at + THREADS as usize] = held(k, i).wrapping_mul(2).wrapping_add(k as u32);
        if k == 0 {
            words[at + 2 * THREADS as usize] = (0..arguments.len()).fold(0u32, |sum, n| {
                sum.wrapping_add(held(n, i).wrapping_mul(n as u32 + 1))
            });
        }
    }
    words
}

/// The threads of a dispatch of [`fold_module`]'s kernel, and the words each of its inputs holds.
pub const FOLD_THREADS: u32 = 256;

/// A kernel of `inputs` read-only pointers (`__global const uint *restrict`) and, last, the pointer
/// it writes, LLVM text; its entry is `__entry_many`. Thread `i` starts at 0, takes 31 times what it
/// has and word `i` of each input in turn, and stores the last of it at word `i`; where `each`, what
/// it has after input `n` at word `n * FOLD_THREADS + i` in place of that.
pub fn fold_module(inputs: usize, each: bool) -> String {
    let list = |of: &dyn Fn(usize) -> String| (0..=inputs).map(of).collect::<Vec<_>>().join(", ");
    let parameters = list(&|k| match k == inputs {
        true => format!("ptr addrspace(1) %a{k}"),
        false => format!("ptr addrspace(1) noalias readonly %a{k}"),
    });
    let layout = module(&[Argument::Pointer]);
    let layout: String = (layout.lines().take(2))
        .map(|line| format!("{line}\n"))
        .collect();
    let mut out = format!(
        "{layout}define void @__entry_many({parameters}) #0 {{\nentry:\n  \
tail call fastcc void @many({})\n  ret void\n}}\n\
define internal fastcc void @many({parameters}) #0 {{\nentry:\n  \
%id = tail call i32 @air.get_global_id.i32(i32 0) #1\n  \
%i = zext i32 %id to i64\n",
        list(&|k| format!("ptr addrspace(1) %a{k}")),
    );
    let mut has = String::new();
    for k in 0..inputs {
        out += &format!(
            "  %r{k} = getelementptr inbounds i32, ptr addrspace(1) %a{k}, i64 %i\n  \
%x{k} = load i32, ptr addrspace(1) %r{k}, align 4\n"
        );
        // The first is taken alone, as Apple's compiler folds 31 times 0.
        has = match k {
            0 => String::from("%x0"),
            _ => {
                out += &format!("  %m{k} = mul i32 {has}, 31\n  %s{k} = add i32 %m{k}, %x{k}\n");
                format!("%s{k}")
            }
        };
        if each || k + 1 == inputs {
            let at = if each { k * FOLD_THREADS as usize } else { 0 };
            out += &format!(
                "  %o{k} = add i64 %i, {at}\n  \
%w{k} = getelementptr inbounds i32, ptr addrspace(1) %a{inputs}, i64 %o{k}\n  \
store i32 {has}, ptr addrspace(1) %w{k}, align 4\n"
            );
        }
    }
    out += "  ret void\n}\n\
declare i32 @air.get_global_id.i32(i32) #1\n\
attributes #0 = { nounwind }\n\
attributes #1 = { nounwind readnone willreturn }\n\
!air.kernel = !{!0}\n!air.version = !{!1}\n!air.language_version = !{!2}\n\
!air.compile_options = !{!5, !6, !7}\n\
!0 = !{ptr @__entry_many, !3, !4}\n\
!1 = !{i32 2, i32 9, i32 0}\n\
!2 = !{!\"Metal\", i32 1, i32 1, i32 0}\n\
!3 = !{}\n\
!5 = !{!\"air.compile.denorms_disable\"}\n\
!6 = !{!\"air.compile.fast_math_disable\"}\n\
!7 = !{!\"air.compile.framebuffer_fetch_disable\"}\n";
    out += &format!("!4 = !{{{}}}\n", list(&|k| format!("!{}", 8 + k)));
    for k in 0..=inputs {
        let access = if k == inputs { "read_write" } else { "read" };
        out += &format!(
            "!{} = !{{i32 {k}, !\"air.buffer\", !\"air.location_index\", i32 {k}, i32 1, !\"air.{access}\", !\"air.address_space\", i32 1, !\"air.arg_type_size\", i32 4, !\"air.arg_type_align_size\", i32 4, !\"air.arg_type_name\", !\"uint\", !\"air.arg_name\", !\"a{k}\"}}\n",
            8 + k
        );
    }
    out
}

/// Word `i` of input `k` of [`fold_module`]'s kernel.
pub fn fold_word(k: usize, i: u32) -> u32 {
    (k as u32)
        .wrapping_mul(1_000_003)
        .wrapping_add(i * 7919 + 1)
}

/// What thread `i` of [`fold_module`]'s kernel has after its first `inputs` inputs, word `i` of
/// input `k` being `word(k, i)`.
pub fn folded(inputs: usize, i: u32, word: impl Fn(usize, u32) -> u32) -> u32 {
    (0..inputs).fold(0u32, |has, k| has.wrapping_mul(31).wrapping_add(word(k, i)))
}
