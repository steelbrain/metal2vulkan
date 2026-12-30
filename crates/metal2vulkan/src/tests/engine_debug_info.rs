//! Modules built with Metal debug info translate to the words they give without it.
//!
//! Xcode's `MTL_ENABLE_DEBUG_INFO` compiles with `-gline-tables-only`, and at `INCLUDE_SOURCE` (its
//! default for Debug builds) with `-frecord-sources` too: a compile unit, a subprogram per
//! function, a location per instruction, two module flags and, until the linker moves them out of
//! the module, the command line, the working directory and the sources. `FILL` is the kernel
//! Apple's compiler writes with those flags (paths shortened); with its debug info removed it is,
//! up to metadata numbering, the same compiler's output without them. Both spellings compile to the
//! same words on every committed profile, and so do the linked-function fixtures with line tables
//! added to their modules.
//!
//! Full debug info (`xcrun metal -g`) also describes the source's types and locals: each local
//! gets a call to a debug marker, `llvm.dbg.declare` for one kept in memory and `llvm.dbg.value`
//! for one kept in registers, whose operands are metadata, the first naming the local's value or
//! address from the function's own metadata (`LocalAsMetadata`). Decode drops those calls, which
//! execute nothing. The owned fixtures `debug_info/debug_locals` and `debug_info/debug_locals_g`
//! (its source and the line that compiles it with `-g`) hold a kernel and a vertex and fragment
//! pair, each with a local array kept in memory; the `-g` module gives the same stage modules,
//! word for word, as the module without debug info, as Apple's compiler wrote it (the committed
//! `.air`, whose calls the decoded bodies no longer hold) and as `llvm-as` writes its text (the
//! `.ll`, whose markers LLVM's reader turns into debug records).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use crate::air::ir::{Callee, InstKind};
use crate::budget::SPIRV_WORDS;
use crate::device::{Device, DeviceProfile};
use crate::library::{FunctionConstantValues, Library};
use crate::lower::select::LowerInputs;
use crate::metal::PixelFormat;
use crate::pipeline::compile::{compile_bitcode_linked, EntryRef, LinkedSource};
use crate::pipeline::interface::StageInterface;
use crate::pipeline::testing::{
    compile, engine_dir, fixtures_dir, link_and_validate, llvm_assemble, llvm_assemble_text,
    metal_compile, meter, profile, AssembleError,
};
use crate::pipeline::{
    ColorAttachmentDescriptor, ComputePipelineDescriptor, FunctionDescriptor,
    RenderPipelineDescriptor, StageModule, StageSource,
};
use crate::spirv::serialize::RelocatableModule;
use crate::spirv::testing::{committed_descriptions, committed_profiles};
use crate::Budget;

/// `kernel void fill(device float *out [[buffer(0)]], uint id [[thread_position_in_grid]])
/// { out[id] = float(id) * 0.5f; }` compiled with `-gline-tables-only -frecord-sources`.
/// `<d>`…`</d>` marks what the debug info adds.
const FILL: &str = r#"
source_filename = "fill.metal"
target datalayout = "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-v1024:1024:1024-n8:16:32"
target triple = "air64_v29-apple-macosx27.0.0"

define void @fill(ptr addrspace(1) noundef writeonly captures(none) "air-buffer-no-alias" %0, i32 noundef %1) local_unnamed_addr #0<d> !dbg !35</d> {
  %3 = tail call fast float @air.convert.f.f32.u.i32(i32 %1) #2<d>, !dbg !37</d>
  %4 = fmul fast float %3, 5.000000e-01<d>, !dbg !38</d>
  %5 = zext i32 %1 to i64<d>, !dbg !39</d>
  %6 = getelementptr inbounds float, ptr addrspace(1) %0, i64 %5<d>, !dbg !39</d>
  store float %4, ptr addrspace(1) %6, align 4<d>, !dbg !40</d>, !tbaa !41, !alias.scope !45
  ret void<d>, !dbg !48</d>
}

declare float @air.convert.f.f32.u.i32(i32) local_unnamed_addr #1

attributes #0 = { mustprogress nofree nosync nounwind willreturn memory(argmem: write) "approx-func-fp-math"="true" "frame-pointer"="all" "min-legal-vector-width"="0" "no-builtins" "no-infs-fp-math"="true" "no-nans-fp-math"="true" "no-signed-zeros-fp-math"="true" "no-trapping-math"="true" "stack-protector-buffer-size"="8" "unsafe-fp-math"="true" }
attributes #1 = { mustprogress nofree nosync nounwind willreturn memory(none) }
attributes #2 = { nounwind willreturn memory(none) }

!llvm.module.flags = !{!0, <d>!1, !2, </d>!3, !4, !5, !6, !7, !8, !9, !10}
<d>!llvm.dbg.cu = !{!11}
</d>!air.kernel = !{!19}
<d>!llvm_utils.workingdir = !{!24}
!llvm_utils.sources = !{!25}
</d>!air.compile_options = !{!27, !28, !29}
!llvm.ident = !{!30}
<d>!llvm.commandline = !{!31}
</d>!air.version = !{!32}
!air.language_version = !{!33}
!air.source_file_name = !{!34}

!0 = !{i32 2, !"SDK Version", [2 x i32] [i32 27, i32 0]}
<d>!1 = !{i32 7, !"Dwarf Version", i32 4}
!2 = !{i32 2, !"Debug Info Version", i32 3}
</d>!3 = !{i32 1, !"wchar_size", i32 4}
!4 = !{i32 7, !"frame-pointer", i32 2}
!5 = !{i32 7, !"air.max_device_buffers", i32 31}
!6 = !{i32 7, !"air.max_constant_buffers", i32 31}
!7 = !{i32 7, !"air.max_threadgroup_buffers", i32 31}
!8 = !{i32 7, !"air.max_textures", i32 128}
!9 = !{i32 7, !"air.max_read_write_textures", i32 8}
!10 = !{i32 7, !"air.max_samplers", i32 16}
<d>!11 = distinct !DICompileUnit(language: DW_LANG_Metal, file: !12, producer: "metal", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, imports: !13, splitDebugInlining: false, nameTableKind: None, sysroot: "/sdk", sdk: "MacOSX27.0.sdk")
!12 = !DIFile(filename: "fill.metal", directory: "/src")
!13 = !{!14, !17}
!14 = !DIImportedEntity(tag: DW_TAG_imported_declaration, scope: !11, entity: !15, file: !16, line: 1)
!15 = !DIModule(scope: null, name: "metal_types", includePath: "/metal/include")
!16 = !DIFile(filename: "<built-in>", directory: "/src")
!17 = !DIImportedEntity(tag: DW_TAG_imported_declaration, scope: !11, entity: !18, file: !12, line: 1)
!18 = !DIModule(scope: null, name: "metal_stdlib", includePath: "/metal/include")
</d>!19 = !{ptr @fill, !20, !21}
!20 = !{}
!21 = !{!22, !23}
!22 = !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read_write", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_align_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"out"}
!23 = !{i32 1, !"air.thread_position_in_grid", !"air.arg_type_name", !"uint", !"air.arg_name", !"id"}
<d>!24 = !{!"/src"}
!25 = !{!26}
!26 = !{!"/src/fill.metal", !"kernel void fill(device float *out [[buffer(0)]], uint id [[thread_position_in_grid]]) {\0A    out[id] = float(id) * 0.5f;\0A}\0A"}
</d>!27 = !{!"air.compile.denorms_disable"}
!28 = !{!"air.compile.fast_math_enable"}
!29 = !{!"air.compile.framebuffer_fetch_enable"}
!30 = !{!"metal"}
<d>!31 = !{!"metal -c -gline-tables-only -frecord-sources=yes -o fill.air fill.metal"}
</d>!32 = !{i32 2, i32 9, i32 0}
!33 = !{!"Metal", i32 4, i32 1, i32 0}
!34 = !{!"/src/fill.metal"}
<d>!35 = distinct !DISubprogram(name: "fill", scope: !12, file: !12, line: 3, type: !36, scopeLine: 3, flags: DIFlagPrototyped | DIFlagAllCallsDescribed, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !11, retainedNodes: !20)
!36 = !DISubroutineType(types: !20)
!37 = !DILocation(line: 4, column: 21, scope: !35)
!38 = !DILocation(line: 4, column: 25, scope: !35)
!39 = !DILocation(line: 4, column: 5, scope: !35)
!40 = !DILocation(line: 4, column: 13, scope: !35)
</d>!41 = !{!42, !42, i64 0}
!42 = !{!"float", !43, i64 0}
!43 = !{!"omnipotent char", !44, i64 0}
!44 = !{!"Simple C++ TBAA"}
!45 = !{!46}
!46 = distinct !{!46, !47, !"air-alias-scope-arg(0)"}
!47 = distinct !{!47, !"air-alias-scopes(fill)"}
<d>!48 = !DILocation(line: 5, column: 1, scope: !35)
</d>"#;

/// Debug info describes a program-scope constant, a function constant, a threadgroup variable and a
/// function another library defines, each by a record attached to it, and the module decodes.
#[test]
fn a_module_whose_globals_debug_info_describes_decodes() {
    let bitcode = llvm_assemble(&debug_info_dir().join("debug_globals.ll"));
    let library = Library::from_air(&bitcode).expect("the library");
    for name in ["dg_table", "dg_calls"] {
        let function = library.function(name).expect(name);
        let reflected = function.reflection(&Budget::default());
        assert!(reflected.is_ok(), "{name}: {reflected:?}");
    }
}

/// `FILL` with its debug info or without it.
fn fill(debug: bool) -> String {
    let mut out = String::new();
    let mut rest = FILL;
    while let Some((before, after)) = rest.split_once("<d>") {
        let (inside, after) = after.split_once("</d>").expect("an unclosed <d>");
        out.push_str(before);
        if debug {
            out.push_str(inside);
        }
        rest = after;
    }
    out.push_str(rest);
    out
}

#[test]
fn a_kernel_with_line_tables_and_recorded_sources_compiles_to_the_same_words() {
    let (debug, plain) = (
        llvm_assemble_text(&fill(true)),
        llvm_assemble_text(&fill(false)),
    );
    assert_ne!(debug, plain, "the debug info reaches the bitcode");
    let profiles = committed_profiles().expect("profiles");
    assert!(!profiles.is_empty());
    for (stem, p) in &profiles {
        let words = |bitcode: &[u8]| {
            let a = compile(bitcode, "fill", p).unwrap_or_else(|e| panic!("{stem}: {e}"));
            link_and_validate(&a, p)
                .unwrap_or_else(|e| panic!("{stem}: {e}"))
                .1
        };
        assert_eq!(words(&debug), words(&plain), "{stem}");
    }
}

/// `text` with the line tables `-gline-tables-only` writes: a compile unit, the two debug-info
/// module flags, a subprogram per definition and a location per instruction.
fn with_line_tables(text: &str) -> String {
    let flags = "!llvm.module.flags = !{";
    assert!(text.contains(flags), "a module-flags list");
    let mut out = String::new();
    let mut nodes = String::from(concat!(
        "!llvm.dbg.cu = !{!900}\n",
        "!900 = distinct !DICompileUnit(language: DW_LANG_Metal, file: !901, isOptimized: true, ",
        "emissionKind: LineTablesOnly)\n",
        "!901 = !DIFile(filename: \"m.metal\", directory: \"/src\")\n",
        "!902 = !{i32 7, !\"Dwarf Version\", i32 4}\n",
        "!903 = !{i32 2, !\"Debug Info Version\", i32 3}\n",
        "!904 = !DISubroutineType(types: !{})\n",
    ));
    let mut next = 905;
    let mut scope = None;
    for line in text.lines() {
        let line = line.replacen(flags, "!llvm.module.flags = !{!902, !903, ", 1);
        if let Some(head) = line.strip_suffix(" {").filter(|l| l.starts_with("define ")) {
            let name = head
                .split_once('@')
                .and_then(|(_, rest)| rest.split_once('('))
                .expect("a defined name")
                .0;
            nodes += &format!(
                "!{next} = distinct !DISubprogram(name: \"{name}\", scope: !901, file: !901, \
                 line: 1, type: !904, scopeLine: 1, spFlags: DISPFlagDefinition | \
                 DISPFlagOptimized, unit: !900)\n"
            );
            out += &format!("{head} !dbg !{next} {{\n");
            scope = Some(next);
            next += 1;
        } else if line == "}" {
            scope = None;
            out += "}\n";
        } else if let Some(sp) = scope.filter(|_| line.starts_with("  ")) {
            nodes += &format!("!{next} = !DILocation(line: {next}, scope: !{sp})\n");
            out += &format!("{line}, !dbg !{next}\n");
            next += 1;
        } else {
            out += &line;
            out += "\n";
        }
    }
    out + &nodes
}

/// The linked-function fixtures (`engine/linked_visible_caller`, whose kernel calls
/// `linked_scale` and `linked_blend` of `engine/linked_visible_functions` and its own
/// `linked_offset`, all `[[visible]]`) with line tables in both modules link and compile to the
/// words they give without them.
#[test]
fn linked_visible_functions_with_line_tables_compile_to_the_same_words() {
    let read = |stem: &str| {
        std::fs::read_to_string(engine_dir().join(format!("{stem}.ll"))).expect("read")
    };
    let (caller, functions) = (
        read("linked_visible_caller"),
        read("linked_visible_functions"),
    );
    let (caller, functions, debug_caller, debug_functions) = (
        llvm_assemble_text(&caller),
        llvm_assemble_text(&functions),
        llvm_assemble_text(&with_line_tables(&caller)),
        llvm_assemble_text(&with_line_tables(&functions)),
    );
    assert_ne!(debug_caller, caller, "the debug info reaches the bitcode");
    let none = FunctionConstantValues::defaults();
    for (stem, p) in &committed_profiles().expect("profiles") {
        let words = |caller: &[u8], functions: &[u8]| {
            let linked = [
                LinkedSource::new("linked_scale", functions, &none),
                LinkedSource::new("linked_blend", functions, &none),
                LinkedSource::new("linked_offset", caller, &none),
            ];
            let a = compile_bitcode_linked(
                caller,
                EntryRef::Name("linked_visible_caller"),
                (&none, &linked),
                p,
                &LowerInputs::new(),
                &mut meter(),
                SPIRV_WORDS,
            )
            .unwrap_or_else(|e| panic!("{stem}: {e}"));
            link_and_validate(&a, p)
                .unwrap_or_else(|e| panic!("{stem}: {e}"))
                .1
        };
        assert_eq!(
            words(&debug_caller, &debug_functions),
            words(&caller, &functions),
            "{stem}"
        );
    }
}

/// The owned fixtures of full debug info, under the fixtures directory.
fn debug_info_dir() -> PathBuf {
    fixtures_dir().join("debug_info")
}

/// The plain fixture's stem; the `-g` one is this with `_g`.
const LOCALS: &str = "debug_locals";

/// `debug_info/<stem>.<extension>` as text.
fn debug_info_text(stem: &str, extension: &str) -> String {
    let path = debug_info_dir().join(format!("{stem}.{extension}"));
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// The `-g` fixture's source is the plain one's followed by the line that compiles it with `-g`,
/// so the two modules are one program.
#[test]
fn the_debug_fixture_is_the_plain_source_compiled_with_g() {
    assert_eq!(
        debug_info_text(&format!("{LOCALS}_g"), "metal"),
        debug_info_text(LOCALS, "metal") + "// metal-debug-info: full\n"
    );
}

/// The plain and the `-g` module in each spelling at hand: Apple's bitcode, committed (`.air`),
/// and `llvm-as` of the review text (`.ll`).
fn locals_spellings() -> Vec<(&'static str, Vec<u8>, Vec<u8>)> {
    let read = |stem: &str| {
        let path = debug_info_dir().join(format!("{stem}.air"));
        std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
    };
    let debug = format!("{LOCALS}_g");
    let mut out = vec![("xcrun metal", read(LOCALS), read(&debug))];
    let assembled = |stem: &str| llvm_assemble(&debug_info_dir().join(format!("{stem}.ll")));
    out.push(("llvm-as", assembled(LOCALS), assembled(&debug)));
    out
}

/// The `-g` text carries the markers the test is about: Apple's typed text the calls of both
/// debug markers, and `llvm-dis`'s text the debug records LLVM's reader made of them.
#[test]
fn the_debug_fixture_carries_both_debug_markers() {
    let debug = format!("{LOCALS}_g");
    let typed = debug_info_text(&debug, "air.ll");
    for call in ["call void @llvm.dbg.declare(", "call void @llvm.dbg.value("] {
        assert!(typed.contains(call), "{debug}.air.ll has no {call}");
    }
    let records = debug_info_text(&debug, "ll");
    for record in ["#dbg_declare(", "#dbg_value("] {
        assert!(records.contains(record), "{debug}.ll has no {record}");
    }
    let plain = debug_info_text(LOCALS, "air.ll") + &debug_info_text(LOCALS, "ll");
    for debug in ["llvm.dbg", "#dbg_", "!DI"] {
        assert!(!plain.contains(debug), "{LOCALS} carries {debug}");
    }
}

/// Apple's `-g` bitcode declares both debug markers, and no decoded body calls either: decode
/// dropped every call.
#[test]
fn decode_drops_every_debug_marker_call() {
    let (_, _, debug) = locals_spellings().swap_remove(0);
    let decoded = crate::air::decode(&debug, &mut meter()).expect("decode");
    let module = &decoded.module;
    let parts = module.parts();
    let markers: Vec<_> = parts
        .funcs
        .iter()
        .filter(|(_, f)| {
            let name = module.symbols().get(f.name).unwrap_or_default();
            name == b"llvm.dbg.declare" || name == b"llvm.dbg.value"
        })
        .map(|(id, _)| id)
        .collect();
    assert_eq!(markers.len(), 2, "the module declares both markers");
    for (_, f) in parts.funcs.iter() {
        let Some(body) = &f.body else { continue };
        for inst in body.insts.values() {
            if let InstKind::Call(call) = &inst.kind {
                if let Callee::Direct(f) | Callee::UnknownIntrinsic(f) = call.callee {
                    assert!(!markers.contains(&f), "a call to a debug marker was kept");
                }
            }
        }
    }
}

/// The stage modules of `dbg_gather`'s compute pipeline and of the render pipeline of
/// `dbg_corner` and `dbg_tint` over one `RGBA8Unorm` attachment, on `dev`.
fn locals_stages(bitcode: &[u8], dev: &Device) -> Vec<StageModule> {
    let b = Budget::default();
    let lib = Library::from_air(bitcode).expect("library");
    let function = |name: &str| FunctionDescriptor::new(lib.function(name).expect(name));
    let kernel = ComputePipelineDescriptor::new(StageSource::Function(function("dbg_gather")));
    let mut render = RenderPipelineDescriptor::new(StageSource::Function(function("dbg_corner")));
    render.fragment = Some(StageSource::Function(function("dbg_tint")));
    render.color_attachments[0] = Some(ColorAttachmentDescriptor::new(PixelFormat::RGBA8Unorm));
    let mut stages = vec![
        dev.compile_compute_pipeline(&kernel, &b)
            .expect("kernel")
            .stage,
    ];
    stages.extend(
        dev.compile_render_pipeline(&render, &b)
            .expect("render")
            .stages,
    );
    stages
}

/// The kernel and the render pair compiled from the `-g` module give, on every committed profile
/// and in each spelling, the stage modules of the plain module: the same SPIR-V word for word,
/// entry points, specialization constants and notes.
#[test]
fn a_module_with_full_debug_info_compiles_to_the_same_stage_modules() {
    let descriptions = committed_descriptions().expect("profiles");
    assert!(!descriptions.is_empty());
    for (what, plain, debug) in locals_spellings() {
        assert_ne!(plain, debug, "{what}: the debug info reaches the bitcode");
        for (stem, desc) in descriptions {
            let dev = Device::from_queries(desc.clone()).unwrap_or_else(|e| panic!("{stem}: {e}"));
            let plain = locals_stages(&plain, &dev);
            assert_eq!(plain.len(), 3, "{what} on {stem}");
            assert_eq!(locals_stages(&debug, &dev), plain, "{what} on {stem}");
        }
    }
}

/// Compiler settings a library may be built with, and whether a function's module stays the one of
/// a build without them. `-gline-tables-only` is what Xcode's Debug configuration passes, `-Os` the
/// one optimization level its settings offer beside the default, and the last two its math modes.
const SETTINGS: [(&str, bool); 5] = [
    ("-g", true),
    ("-gline-tables-only", true),
    ("-Os", false),
    ("-fmetal-math-mode=safe", false),
    ("-fmetal-math-mode=relaxed", false),
];

/// What the compiler driver says where the compiler itself died, by a signal, on a source.
const COMPILER_DIED: &str = "frontend command failed";

/// A function's compiled module and interface, or the refusal.
type Translated = Result<(RelocatableModule, StageInterface), String>;

/// The folder of sources a Mac compiled, plain and under each of [`SETTINGS`], for a machine without
/// Apple's compiler: beside `NAME.metal` it holds `NAME.SETTING.air`, or `NAME.SETTING.txt` with the
/// compiler's words where it took none, SETTING being `plain` without one.
fn compiled_elsewhere() -> Option<PathBuf> {
    std::env::var_os("M2V_SETTINGS_COMPILED").map(PathBuf::from)
}

/// What Apple's compiler made of `source` with `options`, `setting` the last of them where there is
/// one.
fn made(source: &Path, options: &[&str], setting: Option<&str>) -> Result<Vec<u8>, AssembleError> {
    if compiled_elsewhere().is_none() {
        return metal_compile(source, options);
    }
    let named =
        |kind: &str| source.with_extension(format!("{}.{kind}", setting.unwrap_or("plain")));
    std::fs::read(named("air")).map_err(|_| match std::fs::read_to_string(named("txt")) {
        Ok(why) => AssembleError::Rejected(why),
        Err(e) => AssembleError::Missing(format!("{}: {e}", named("air").display())),
    })
}

/// The line that says why among the words of Apple's compiler, the first with `error:`; all of them
/// where no line has it.
fn said(words: &str) -> &str {
    (words.lines().find(|line| line.contains("error:"))).unwrap_or(words)
}

/// What each function of `source` gives with `options`, or the words of Apple's compiler where it
/// does not take the source.
fn translated(
    source: &Path,
    options: &[&str],
    setting: Option<&str>,
    p: &DeviceProfile,
) -> Result<Vec<(String, Translated)>, String> {
    let bitcode = match made(source, options, setting) {
        Ok(bitcode) => bitcode,
        Err(AssembleError::Missing(why)) => panic!("{why}"),
        Err(AssembleError::Rejected(why)) => return Err(why),
    };
    let library = match Library::from_air(&bitcode) {
        Ok(library) => library,
        Err(e) => return Ok(vec![("the library".to_owned(), Err(e.to_string()))]),
    };
    let compiled = library.functions().map(|f| {
        let name = f.name.to_owned();
        let result = compile(&bitcode, &name, p)
            .map(|a| (a.module.clone(), a.interface.clone()))
            .map_err(|e| e.to_string());
        (name, result)
    });
    Ok(compiled.collect())
}

/// Each of our Metal sources, compiled with each of [`SETTINGS`], keeps every function that
/// translates without the setting. A source on which Apple's compiler dies under one of them says
/// so, `// metal-dies-with: SETTING: why`, and is passed over under it where the compiler did die;
/// whatever else the compiler does not take is a failure in its own words. Ignored: Apple's compiler
/// runs thousands of times, minutes on half the cores of a Mac, which leaves the rest to who sits at
/// it; on a machine of GitHub's, which sets `CI`, it takes them all. With `M2V_SETTINGS_COMPILED`
/// naming a folder ([`compiled_elsewhere`]) it holds that folder's sources, on any machine.
///
///   cargo nextest run -p metal2vulkan --all-features --run-ignored only every_compiler_setting
#[test]
#[ignore]
fn a_function_translates_under_every_compiler_setting() {
    let mut sources = Vec::new();
    let mut folders = vec![compiled_elsewhere().unwrap_or_else(fixtures_dir)];
    while let Some(folder) = folders.pop() {
        for entry in std::fs::read_dir(&folder).expect("a fixtures folder") {
            let path = entry.expect("an entry").path();
            let hidden = (path.file_name()).is_some_and(|n| n.to_string_lossy().starts_with('.'));
            if path.is_dir() {
                folders.push(path);
            } else if !hidden && path.extension().is_some_and(|e| e == "metal") {
                sources.push(path);
            }
        }
    }
    sources.sort();
    let p = profile("amd-780m-radv").expect("profile");
    let (next, held) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let (untaken, broken) = (Mutex::new(Vec::new()), Mutex::new(Vec::new()));
    let cores = std::thread::available_parallelism().map_or(1, usize::from);
    let taken = match std::env::var_os("CI") {
        Some(_) => cores,
        None => cores.div_ceil(2),
    };
    std::thread::scope(|scope| {
        for _ in 0..taken {
            scope.spawn(|| {
                while let Some(source) = sources.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let text = std::fs::read_to_string(source).expect("a source");
                    let stated = |key: &str| {
                        (text.lines()).find_map(|line| line.strip_prefix(key).map(str::trim))
                    };
                    let mut options = Vec::new();
                    let std = stated("// metal-std:").map(|v| format!("-std={v}"));
                    let min =
                        stated("// metal-macos-min:").map(|v| format!("-mmacosx-version-min={v}"));
                    options.extend(std.as_deref());
                    options.extend(min.as_deref());
                    if stated("// metal-fast-math:") == Some("off") {
                        options.push("-fno-fast-math");
                    }
                    let dies = stated("// metal-dies-with:").and_then(|v| v.split(':').next());
                    let mut plain = match translated(source, &options, None, &p) {
                        Ok(plain) => plain,
                        Err(why) => {
                            let line = format!("{}: {}", source.display(), said(&why));
                            eprintln!("not taken without a setting: {line}");
                            untaken.lock().expect("the list").push(line);
                            continue;
                        }
                    };
                    plain.retain(|(_, r)| r.is_ok());
                    if plain.is_empty() {
                        continue;
                    }
                    for (setting, same) in SETTINGS {
                        let mut with = options.clone();
                        with.push(setting);
                        let built = match translated(source, &with, Some(setting), &p) {
                            Ok(built) => built,
                            Err(why) if dies == Some(setting) && why.contains(COMPILER_DIED) => {
                                eprintln!("the compiler dies: {} {setting}", source.display());
                                continue;
                            }
                            Err(why) => {
                                let line = format!(
                                    "{} {setting}: Apple's compiler does not take it: {}",
                                    source.display(),
                                    said(&why)
                                );
                                broken.lock().expect("the list").push(line);
                                continue;
                            }
                        };
                        for (name, plain) in &plain {
                            held.fetch_add(1, Ordering::Relaxed);
                            let built = built.iter().find(|(n, _)| n == name || n == "the library");
                            let why = match built {
                                Some((_, Err(e))) => e,
                                Some((_, built)) if same && built != plain => "another module",
                                Some(_) => continue,
                                None => "no such function",
                            };
                            let line = format!("{} {name} {setting}: {why}", source.display());
                            broken.lock().expect("the list").push(line);
                        }
                    }
                }
            });
        }
    });
    let mut broken = broken.into_inner().expect("the list");
    broken.sort();
    let held = held.into_inner();
    eprintln!(
        "{} sources, {held} functions under a setting",
        sources.len()
    );
    let least = compiled_elsewhere().map_or(5000, |_| 0);
    let untaken = untaken.into_inner().expect("the list");
    assert!(
        held > least,
        "{held} functions compared; {} sources not taken without a setting, the first: {}",
        untaken.len(),
        untaken.first().map_or("none", String::as_str)
    );
    assert!(
        broken.is_empty(),
        "{}:\n{}",
        broken.len(),
        broken.join("\n")
    );
}
