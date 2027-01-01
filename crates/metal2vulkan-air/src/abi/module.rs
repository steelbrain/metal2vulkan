//! Module-level named metadata and entry-point nodes.

use super::args::Cx;
use super::keys::Key;
use super::md::{
    abi_error, diag, kept_bytes, kept_diag, node_ops, saw, saw_str, tok, EntryHead, Ops, Site, Tok,
};
use super::sampler::decode_global;
use super::structs::Structs;
use super::{
    AirAbi, Builtin, CompileOptions, EntryPoint, ExternalInitialization, FunctionConstantDecl,
    GlobalBinding, LanguageVersion, LinkageSignature, LinkageSignatureKind, ModuleLimits,
    ParamRole, PatchInfo, PatchKind, Stage, StaticSampler, Version, VisibleFunctionRef,
    VisibleSymbol, VisibleTarget,
};
use crate::bitcode::PointeeTable;
use crate::budget::Meter;
use crate::error::Error;
use crate::error::{AbiError, DiagName, Location};
use crate::ir::{AddrSpace, Const, FuncId, Md, MdId, Module, Type, TypeId, TypeLayouts};

/// The closed set of named metadata lists.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Named {
    Version,
    LanguageVersion,
    CompileOptions,
    Kernel,
    Vertex,
    Fragment,
    Object,
    Mesh,
    FunctionConstants,
    SamplerStates,
    GlobalBindings,
    ExternalInitializations,
    VisibleFunctionReferences,
    Visible,
    Intersection,
    CoreImage,
    FunctionGroups,
    Signature,
    SourceFileName,
    ModuleFlags,
    Ident,
    CommandLine,
    WorkingDirectory,
    RecordedSources,
    DebugCompileUnits,
    GlPluginInfo,
}

const NAMED: &[(&str, Named)] = &[
    ("air.version", Named::Version),
    ("air.language_version", Named::LanguageVersion),
    ("air.compile_options", Named::CompileOptions),
    ("air.kernel", Named::Kernel),
    ("air.vertex", Named::Vertex),
    ("air.fragment", Named::Fragment),
    ("air.object", Named::Object),
    ("air.mesh", Named::Mesh),
    ("air.function_constants", Named::FunctionConstants),
    ("air.sampler_states", Named::SamplerStates),
    ("air.global_bindings", Named::GlobalBindings),
    (
        "air.external_initializations",
        Named::ExternalInitializations,
    ),
    (
        "air.visible_function_references",
        Named::VisibleFunctionReferences,
    ),
    ("air.visible", Named::Visible),
    (super::intersection::LIST, Named::Intersection),
    (super::core_image::LIST, Named::CoreImage),
    ("air.function_groups", Named::FunctionGroups),
    ("air.signature", Named::Signature),
    ("air.source_file_name", Named::SourceFileName),
    ("llvm.module.flags", Named::ModuleFlags),
    ("llvm.ident", Named::Ident),
    ("llvm.commandline", Named::CommandLine),
    ("llvm_utils.workingdir", Named::WorkingDirectory),
    ("llvm_utils.sources", Named::RecordedSources),
    ("llvm.dbg.cu", Named::DebugCompileUnits),
    ("gld.plugin_info", Named::GlPluginInfo),
];

/// Decode every named list of `m`. Entries are decoded kernel, vertex, fragment, object, mesh,
/// each in list order.
pub(super) fn decode(
    m: &Module,
    pointees: &PointeeTable,
    layouts: Option<&TypeLayouts>,
    meter: &mut Meter,
) -> Result<AirAbi, Error> {
    let mut lists: Vec<(Named, &[MdId])> = Vec::new();
    for named in m.named_md() {
        meter.tick(1)?;
        let name = m.symbols().get(named.name).unwrap_or_default();
        let kind = NAMED
            .iter()
            .find(|(s, _)| s.as_bytes() == name)
            .map(|&(_, k)| k)
            .ok_or_else(|| {
                abi_error(
                    AbiError::UnknownKey,
                    Location::metadata(Some(diag(name)), None, None),
                )
            })?;
        meter.reserve(&mut lists, 1)?;
        lists.push((kind, &named.ops));
    }
    let mut abi = AirAbi {
        air_version: None,
        language: None,
        compile: CompileOptions::default(),
        limits: ModuleLimits::default(),
        entries: Vec::new(),
        function_constants: Vec::new(),
        static_samplers: Vec::new(),
        global_bindings: Vec::new(),
        external_initializations: Vec::new(),
        visible_function_refs: Vec::new(),
        visible_functions: Vec::new(),
        intersection_functions: Vec::new(),
        core_image_kernels: Vec::new(),
        linkage_signature: None,
        structs: Vec::new(),
        producer: None,
    };
    let mut cx = Cx {
        m,
        meter,
        structs: Structs::default(),
        pointees,
        layouts,
    };
    // `agx.allow_mismatched_component_counts` stated as 1: the module's, so its producing
    // functions' (`EntryPoint::mismatched_component_counts`).
    let mut mismatched = false;
    let linked = renderer_linked(m, &lists, &Site::module(), cx.meter)?;
    for &(kind, ops) in &lists {
        let site = Site::module();
        match kind {
            Named::Version => {
                let read = |id| version(Ops::node(m, id, site.clone())?, "air.version");
                abi.air_version = Some(stated(ops, &site, "air.version", cx.meter, read)?);
            }
            Named::LanguageVersion => {
                abi.language = Some(if linked {
                    program_language(m, ops, &site, cx.meter)?
                } else {
                    let read = |id| language(m, id, &site);
                    stated(ops, &site, "air.language_version", cx.meter, read)?
                });
            }
            Named::CompileOptions => {
                abi.compile = compile_options(m, ops, &site, linked, cx.meter)?;
            }
            Named::ModuleFlags => {
                (abi.limits, mismatched) = module_flags(m, ops, &site, cx.meter)?;
            }
            Named::Ident => {
                // Only the first producer is kept, so only it is allocated and charged.
                for &id in ops {
                    cx.meter.tick(1)?;
                    let mut n = Ops::node(m, id, site.clone())?;
                    let producer = n.string(Some("llvm.ident"))?;
                    n.finish()?;
                    if abi.producer.is_none() {
                        abi.producer = Some(kept_diag(producer, cx.meter)?);
                    }
                }
            }
            // What the OpenGL code generator hands back to the OpenGL renderer that called it: a tag
            // and opaque bytes. It states nothing of the function. An empty list is valid.
            Named::GlPluginInfo => {
                let key = Some("gld.plugin_info");
                for &id in ops {
                    cx.meter.tick(1)?;
                    let mut n = Ops::node(m, id, site.clone())?;
                    let tag = n.string(key)?;
                    if tag != b"gld.plugin_return_data" {
                        return Err(site.unknown(key, saw_str(tag)));
                    }
                    n.string(key)?;
                    n.finish()?;
                }
            }
            Named::SourceFileName => strings(m, ops, &site, "air.source_file_name", cx.meter)?,
            // `-frecord-sources` (Xcode's `MTL_ENABLE_DEBUG_INFO=INCLUDE_SOURCE`) records the
            // compiler's command line, its working directory, and each source it read as
            // `!{!"<path>", !"<text>"}`. The linker moves them out of the module, so only an
            // unlinked `.air` carries them.
            Named::CommandLine => strings(m, ops, &site, "llvm.commandline", cx.meter)?,
            Named::WorkingDirectory => {
                strings(m, ops, &site, "llvm_utils.workingdir", cx.meter)?;
            }
            Named::RecordedSources => {
                let key = Some("llvm_utils.sources");
                for &id in ops {
                    cx.meter.tick(1)?;
                    let mut files = Ops::node(m, id, site.clone())?;
                    while !files.is_done() {
                        cx.meter.tick(1)?;
                        let mut file = Ops::node(m, files.child(key)?, site.clone())?;
                        file.string(key)?;
                        file.string(key)?;
                        file.finish()?;
                    }
                }
            }
            // Debug info's compile units (`-gline-tables-only`, which Xcode's
            // `MTL_ENABLE_DEBUG_INFO` passes): debug-info records, which carry nothing the
            // translation reads.
            Named::DebugCompileUnits => {
                for &id in ops {
                    cx.meter.tick(1)?;
                    if !matches!(m.md(id), Some(Md::Debug)) {
                        return Err(site.err(AbiError::BadValue, Some("llvm.dbg.cu")));
                    }
                }
            }
            Named::Kernel | Named::Vertex | Named::Fragment | Named::Object | Named::Mesh => {}
            Named::FunctionConstants => {
                cx.meter.reserve(&mut abi.function_constants, ops.len())?;
                for &id in ops {
                    cx.meter.tick(1)?;
                    abi.function_constants
                        .push(function_constant(m, id, &site, cx.meter)?);
                }
            }
            Named::SamplerStates => {
                cx.meter.reserve(&mut abi.static_samplers, ops.len())?;
                for &id in ops {
                    cx.meter.tick(1)?;
                    let key = Some("air.sampler_state");
                    let mut n = Ops::node(m, id, site.clone())?;
                    let tag = n.string(key)?;
                    if tag != b"air.sampler_state" {
                        return Err(site.unknown(key, saw_str(tag)));
                    }
                    let global = n.global(key)?;
                    n.finish()?;
                    let state = decode_global(m, global, &site)?;
                    abi.static_samplers.push(StaticSampler { global, state });
                }
            }
            Named::GlobalBindings => {
                cx.meter.reserve(&mut abi.global_bindings, ops.len())?;
                for &id in ops {
                    cx.meter.tick(1)?;
                    abi.global_bindings
                        .push(global_binding(&mut cx, id, &site)?);
                }
            }
            Named::ExternalInitializations => {
                cx.meter
                    .reserve(&mut abi.external_initializations, ops.len())?;
                for &id in ops {
                    cx.meter.tick(1)?;
                    abi.external_initializations
                        .push(external_initialization(m, id, &site, cx.meter)?);
                }
            }
            Named::VisibleFunctionReferences => {
                cx.meter
                    .reserve(&mut abi.visible_function_refs, ops.len())?;
                for &id in ops {
                    cx.meter.tick(1)?;
                    let key = Some("air.visible_function_reference");
                    let mut n = Ops::node(m, id, site.clone())?;
                    let tag = n.string(key)?;
                    if tag != b"air.visible_function_reference" {
                        return Err(site.unknown(key, saw_str(tag)));
                    }
                    let target = match n.next(key)? {
                        Tok::Global(g) => VisibleTarget::Global(g),
                        Tok::Func(f) => VisibleTarget::Function(f),
                        _ => return Err(site.err(AbiError::BadValue, key)),
                    };
                    let symbol = VisibleSymbol(kept_bytes(n.string(key)?, cx.meter)?);
                    n.finish()?;
                    abi.visible_function_refs
                        .push(VisibleFunctionRef { target, symbol });
                }
            }
            Named::Visible => {
                cx.meter.reserve(&mut abi.visible_functions, ops.len())?;
                for &id in ops {
                    abi.visible_functions
                        .push(super::visible::function(m, id, cx.meter)?);
                }
            }
            Named::Intersection => {
                cx.meter
                    .reserve(&mut abi.intersection_functions, ops.len())?;
                for &id in ops {
                    abi.intersection_functions
                        .push(super::intersection::function(m, id, cx.meter)?);
                }
            }
            Named::CoreImage => {
                cx.meter.reserve(&mut abi.core_image_kernels, ops.len())?;
                for &id in ops {
                    abi.core_image_kernels
                        .push(super::core_image::kernel(&mut cx, id)?);
                }
            }
            // The names MSL's `[[function_groups]]` gives the functions a call through a pointer may
            // reach: a hint, which the translation has no use for.
            Named::FunctionGroups => {
                let key = Some("air.function_group");
                for &id in ops {
                    cx.meter.tick(1)?;
                    let mut n = Ops::node(m, id, site.clone())?;
                    let tag = n.string(key)?;
                    if tag != b"air.function_group" {
                        return Err(site.unknown(key, saw_str(tag)));
                    }
                    n.string(key)?;
                    n.finish()?;
                }
            }
            Named::Signature => {
                let read = |id| signature(m, id, &site);
                let signature = stated(ops, &site, "air.signature", cx.meter, read)?;
                abi.linkage_signature = Some(signature);
            }
        }
    }
    for stage in [
        Named::Kernel,
        Named::Vertex,
        Named::Fragment,
        Named::Object,
        Named::Mesh,
    ] {
        for &(kind, ops) in &lists {
            if kind != stage {
                continue;
            }
            cx.meter.reserve(&mut abi.entries, ops.len())?;
            for &id in ops {
                abi.entries.push(entry(&mut cx, stage, id, mismatched)?);
            }
        }
    }
    abi.structs = cx.structs.list;
    Ok(abi)
}

/// [`super::by_value_arguments`]'s work.
pub(super) fn by_value_arguments(
    m: &Module,
    func: FuncId,
    meter: &mut Meter,
) -> Result<Vec<u32>, Error> {
    let mut out = Vec::new();
    for named in m.named_md() {
        meter.tick(1)?;
        if m.symbols().get(named.name) != Some(b"air.kernel".as_slice()) {
            continue;
        }
        for &id in &named.ops {
            let head = EntryHead::read(m, id, (Some("air.kernel"), None), meter)?;
            if head.func != func {
                continue;
            }
            for &op in head.inputs {
                meter.tick(1)?;
                let op = op.ok_or_else(|| head.site.err(AbiError::BadValue, None))?;
                let mut n = Ops::node(m, op, head.site.clone())?;
                let param = n.u32(None)?;
                let mut role = n.string(None)?;
                // A gated argument states its predicate before its role.
                if role == Key::FunctionConstant.name().as_bytes() {
                    n.child(Some(Key::FunctionConstant.name()))?;
                    role = n.string(None)?;
                }
                if role == Key::Constant.name().as_bytes() {
                    meter.reserve(&mut out, 1)?;
                    out.push(param);
                }
            }
        }
    }
    Ok(out)
}

/// A list of single-string nodes, which carry nothing the translation reads.
fn strings(
    m: &Module,
    ops: &[MdId],
    site: &Site,
    key: &'static str,
    meter: &mut Meter,
) -> Result<(), Error> {
    for &id in ops {
        meter.tick(1)?;
        let mut n = Ops::node(m, id, site.clone())?;
        n.string(Some(key))?;
        n.finish()?;
    }
    Ok(())
}

/// What the list `key` states, each of its nodes read by `read`. A module Metal links at run time
/// merges its modules' lists, so a list may state its value once for each: a repeat states nothing
/// new. Two values, or a list without a node, are refused: the format gives neither precedence.
fn stated<T: PartialEq>(
    ops: &[MdId],
    site: &Site,
    key: &'static str,
    meter: &mut Meter,
    read: impl Fn(MdId) -> Result<T, Error>,
) -> Result<T, Error> {
    let bad = || site.err(AbiError::BadValue, Some(key));
    let (&first, rest) = ops.split_first().ok_or_else(bad)?;
    let value = read(first)?;
    for &id in rest {
        meter.tick(1)?;
        if read(id)? != value {
            return Err(bad());
        }
    }
    Ok(value)
}

/// Whether Apple's OpenGL renderer linked functions of its own into a program's. It has them in Metal,
/// so the module's lists then state what two compilers say. It is told from any other contradiction by
/// the list of what the renderer's code generator returns ([`Named::GlPluginInfo`]), by its one entry
/// point, which is the program's, and by a language of OpenGL's beside Metal. The entry point is a
/// vertex or fragment function, or the kernel the renderer makes of a vertex or geometry shader to keep
/// what it writes. The list is there without a node in such a kernel and in a post-tessellation vertex
/// function, of which the generator returns nothing.
fn renderer_linked(
    m: &Module,
    lists: &[(Named, &[MdId])],
    site: &Site,
    meter: &mut Meter,
) -> Result<bool, Error> {
    let (mut listed, mut other, mut entries) = (false, false, 0usize);
    let (mut metal, mut opengl) = (false, false);
    for &(kind, ops) in lists {
        meter.tick(1)?;
        match kind {
            Named::GlPluginInfo => listed = true,
            Named::Vertex | Named::Fragment | Named::Kernel => {
                entries = entries.saturating_add(ops.len());
            }
            Named::Object
            | Named::Mesh
            | Named::Visible
            | Named::Intersection
            | Named::CoreImage => other |= !ops.is_empty(),
            Named::LanguageVersion => {
                for &id in ops {
                    meter.tick(1)?;
                    match language(m, id, site)? {
                        LanguageVersion::Metal(_) => metal = true,
                        LanguageVersion::OpenGl(_) | LanguageVersion::OpenGlProgram(_) => {
                            opengl = true;
                        }
                    }
                }
            }
            _ => {}
        }
    }
    Ok(listed && entries == 1 && !other && metal && opengl)
}

/// A node of `!air.language_version`.
fn language(m: &Module, id: MdId, site: &Site) -> Result<LanguageVersion, Error> {
    let key = "air.language_version";
    let mut n = Ops::node(m, id, site.clone())?;
    let language = match n.string(Some(key))? {
        b"Metal" => LanguageVersion::Metal,
        b"OpenGL GLSL" => LanguageVersion::OpenGl,
        b"OpenGL Program" => LanguageVersion::OpenGlProgram,
        _ => return Err(site.err(AbiError::BadValue, Some(key))),
    };
    version(n, key).map(language)
}

/// The language of a [`renderer_linked`] module's one entry point: the program's. Two languages of
/// OpenGL's, or two versions of Metal, contradict each other there as anywhere.
fn program_language(
    m: &Module,
    ops: &[MdId],
    site: &Site,
    meter: &mut Meter,
) -> Result<LanguageVersion, Error> {
    let bad = || site.err(AbiError::BadValue, Some("air.language_version"));
    let (mut metal, mut opengl) = (None, None);
    for &id in ops {
        meter.tick(1)?;
        let stated = language(m, id, site)?;
        let of = match stated {
            LanguageVersion::Metal(_) => &mut metal,
            LanguageVersion::OpenGl(_) | LanguageVersion::OpenGlProgram(_) => &mut opengl,
        };
        if *of.get_or_insert(stated) != stated {
            return Err(bad());
        }
    }
    opengl.ok_or_else(bad)
}

/// The three numbers of a version, the rest of node `n` of the list `key`.
fn version(mut n: Ops<'_>, key: &'static str) -> Result<Version, Error> {
    let key = Some(key);
    let v = Version {
        major: n.u32(key)?,
        minor: n.u32(key)?,
        patch: n.u32(key)?,
    };
    n.finish()?;
    Ok(v)
}

/// `!air.compile_options`: a closed set of single-string nodes. An option may repeat (a module
/// Metal links at run time merges its modules' lists, Core Image's kernels among them); a repeat
/// states nothing new. A module that states fast math both disabled and enabled, as Apple's OpenGL
/// front end does for an assembly program and for fixed-function drawing, is one with it, as Metal
/// takes it (the conformance case `metadata-open-gl-program`: a product of `half`s reaches a 32-bit
/// float attachment unrounded). The option decides which precision notes a color output takes and
/// nothing the module computes, whose instructions carry their own flags. Framebuffer fetch both
/// enabled and disabled is refused: the format gives neither precedence. A [`renderer_linked`]
/// module (`linked`) holds what two compilers state, and no node says whose it is, so there the
/// option stays unstated. A function that reads its color attachment says so by an input of its own.
fn compile_options(
    m: &Module,
    ops: &[MdId],
    site: &Site,
    linked: bool,
    meter: &mut Meter,
) -> Result<CompileOptions, Error> {
    let key = Some("air.compile_options");
    let mut c = CompileOptions::default();
    let (mut fetch, mut no_fetch) = (false, false);
    for &id in ops {
        meter.tick(1)?;
        let mut n = Ops::node(m, id, site.clone())?;
        let option = n.string(key)?;
        n.finish()?;
        match option {
            b"air.compile.fast_math_enable" => c.fast_math = Some(true),
            b"air.compile.fast_math_disable" => {
                c.fast_math.get_or_insert(false);
            }
            b"air.compile.framebuffer_fetch_enable" => fetch = true,
            b"air.compile.framebuffer_fetch_disable" => no_fetch = true,
            b"air.compile.denorms_disable" => c.denorms_disable = true,
            // Older Metal libraries list disabled native types. The IR already gives the types to lower.
            b"air.compile.native_double_disable"
            | b"air.compile.native_long_long_disable"
            | b"air.compile.native_wide_vectors_disable" => {}
            _ => return Err(site.unknown(key, saw_str(option))),
        }
    }
    c.framebuffer_fetch = match (fetch, no_fetch) {
        (true, true) if !linked => return Err(site.err(AbiError::BadValue, key)),
        (true, true) | (false, false) => None,
        (stated, _) => Some(stated),
    };
    Ok(c)
}

/// An `!air.signature` node: `!{!"<kind>", <operands>...}`. A linked-constants or stitching
/// signature is read by its kind and operand count. `air.rename_qualified_function_signature`
/// (Apple's compiler at macOS 14) is `!{!"<kind>", !<signature>, !"<name>"}`: the module was
/// produced as the linked-constants or stitching signature it wraps describes, and a function
/// renamed to the qualified name. The module's entry lists name its functions themselves, so the
/// wrapper is read as the signature it wraps, and the name is not kept.
fn signature(m: &Module, id: MdId, site: &Site) -> Result<LinkageSignature, Error> {
    let key = Some("air.signature");
    let mut n = Ops::node(m, id, site.clone())?;
    let rename: &[u8] = b"air.rename_qualified_function_signature";
    if matches!(n.peek(), Some(Tok::Str(s)) if s == rename) {
        n.string(key)?;
        let inner = n.child(key)?;
        n.string(key)?;
        n.finish()?;
        return plain_signature(&mut Ops::node(m, inner, site.clone())?, site);
    }
    plain_signature(&mut n, site)
}

/// A linked-constants or stitching signature node's kind and operand count; any other kind
/// (a rename wrapped in another) is unknown.
fn plain_signature(n: &mut Ops<'_>, site: &Site) -> Result<LinkageSignature, Error> {
    let key = Some("air.signature");
    let kind = match n.string(key)? {
        b"air.linked_constants_signature" => LinkageSignatureKind::LinkedConstants,
        b"air.stitching_modules_signature" => LinkageSignatureKind::StitchingModules,
        other => return Err(site.unknown(key, saw_str(other))),
    };
    let operands =
        u32::try_from(n.len().saturating_sub(1)).map_err(|_| site.err(AbiError::BadValue, key))?;
    Ok(LinkageSignature { kind, operands })
}

/// `!llvm.module.flags`: `!{i32 <behavior>, !"<key>", <value>}`. The `air.max_*` limits are
/// decoded, and returned with whether `agx.allow_mismatched_component_counts` (an integer, 0 or
/// 1, stated at most once) is 1, which the module's vertex and mesh functions carry
/// (`EntryPoint::mismatched_component_counts`, which says what it changes). `wchar_size`,
/// `frame-pointer`, `SDK Version`, `PIC Level` (an integer: code compiled to run at any address,
/// where AIR holds no address), and debug info's `Dwarf Version` and `Debug Info Version` are
/// LLVM's and carry nothing the translation reads, and neither do `irc.version_major`,
/// `irc.version_minor` and `irc.version_patch` (integers), each stated once: their shapes are
/// checked and nothing is kept (a measured render pipeline linked the same whatever they state).
/// `air.workaround.sampler_state_variable_length_encoding` (an `i1`) names the form of the
/// module's constexpr sampler words, which each `air.sampler_state` global's own type states. Any
/// other flag is unknown.
fn module_flags(
    m: &Module,
    ops: &[MdId],
    site: &Site,
    meter: &mut Meter,
) -> Result<(ModuleLimits, bool), Error> {
    let key = Some("llvm.module.flags");
    let mut l = ModuleLimits::default();
    let (mut mismatch, mut major, mut minor, mut patch) = (false, false, false, false);
    let mut mismatched = false;
    for &id in ops {
        meter.tick(1)?;
        let mut n = Ops::node(m, id, site.clone())?;
        n.u32(key)?;
        let flag = n.string(key)?;
        // The converter's flags: an integer each, stated once; the agx flag 0 or 1.
        let agx = flag == b"agx.allow_mismatched_component_counts";
        let shape = match flag {
            _ if agx => Some((&mut mismatch, 1)),
            b"irc.version_major" => Some((&mut major, u32::MAX)),
            b"irc.version_minor" => Some((&mut minor, u32::MAX)),
            b"irc.version_patch" => Some((&mut patch, u32::MAX)),
            _ => None,
        };
        if let Some((seen, limit)) = shape {
            let repeated = std::mem::replace(seen, true);
            let value = n.u32(key)?;
            if value > limit || repeated {
                return Err(site.err(AbiError::BadValue, key));
            }
            mismatched |= agx && value == 1;
            n.finish()?;
            continue;
        }
        let slot = match flag {
            b"air.max_device_buffers" => &mut l.max_device_buffers,
            b"air.max_constant_buffers" => &mut l.max_constant_buffers,
            b"air.max_threadgroup_buffers" => &mut l.max_threadgroup_buffers,
            b"air.max_textures" => &mut l.max_textures,
            b"air.max_read_write_textures" => &mut l.max_read_write_textures,
            b"air.max_samplers" => &mut l.max_samplers,
            b"wchar_size"
            | b"frame-pointer"
            | b"SDK Version"
            | b"Dwarf Version"
            | b"Debug Info Version" => {
                n.next(key)?;
                n.finish()?;
                continue;
            }
            b"PIC Level" => {
                n.u32(key)?;
                n.finish()?;
                continue;
            }
            // Apple's metalfe-32023.886 sets it (`i1 true`) on an AIR 2.7 module whose constexpr
            // samplers it writes in AIR 2.6's one-word form (bit 63 set) rather than AIR 2.7's two
            // words. `sampler::decode_global` reads either form from the global's type.
            b"air.workaround.sampler_state_variable_length_encoding" => {
                n.bool(key)?;
                n.finish()?;
                continue;
            }
            _ => return Err(site.unknown(key, saw_str(flag))),
        };
        if slot.replace(n.u32(key)?).is_some() {
            return Err(site.err(AbiError::BadValue, key));
        }
        n.finish()?;
    }
    Ok((l, mismatched))
}

/// `!{ptr @init, !"<type>", !"<name>", i32 <index>[, i1 <flag>]}`.
fn function_constant(
    m: &Module,
    id: MdId,
    site: &Site,
    meter: &mut Meter,
) -> Result<FunctionConstantDecl, Error> {
    let key = Some("air.function_constants");
    let mut n = Ops::node(m, id, site.clone())?;
    let global = n.global(key)?;
    // The `CNST` check reads the initializer's value type; reflection reads the MSL type name.
    let type_name = n.diag(key, meter)?;
    let name = n.diag(key, meter)?;
    let index = n.u32(key)?;
    let flag = if n.is_done() {
        None
    } else {
        Some(n.bool(key)?)
    };
    n.finish()?;
    let ty = m
        .global(global)
        .map(|g| g.value_ty)
        .ok_or_else(|| site.err(AbiError::BadValue, key))?;
    Ok(FunctionConstantDecl {
        index,
        global,
        ty,
        flag,
        data_type: None,
        name,
        type_name,
    })
}

/// `!{!"air.global_binding", ptr @g, !<parameter node>}`: a program-scope binding. The global is
/// one Apple's compiler writes for it: a constant of the constant space, externally initialized and
/// `undef`. The node is decoded as a parameter's ([`Cx::global_binding`]).
fn global_binding(cx: &mut Cx<'_, '_>, id: MdId, site: &Site) -> Result<GlobalBinding, Error> {
    let m = cx.m;
    let key = Some("air.global_binding");
    let mut n = Ops::node(m, id, site.clone())?;
    let tag = n.string(key)?;
    if tag != b"air.global_binding" {
        return Err(site.unknown(key, saw_str(tag)));
    }
    let global = n.global(key)?;
    let node = n.child(key)?;
    n.finish()?;
    let bound = m.global(global).is_some_and(|g| {
        g.space == AddrSpace::Constant
            && g.constant
            && g.externally_initialized
            && g.init
                .and_then(|c| m.consts().get(c))
                .is_some_and(|c| c.value == Const::Undef)
    });
    if !bound {
        return Err(site.err(AbiError::BadValue, key));
    }
    cx.global_binding(node, global)
}

/// `!{!"air.externally_initialized", ptr @g, !"<type>", !"<name>"}`: a program-scope constant that
/// takes its value from outside the module. The global states the same of itself
/// (`externally_initialized`).
fn external_initialization(
    m: &Module,
    id: MdId,
    site: &Site,
    meter: &mut Meter,
) -> Result<ExternalInitialization, Error> {
    let key = Some("air.external_initializations");
    let mut n = Ops::node(m, id, site.clone())?;
    let tag = n.string(key)?;
    if tag != b"air.externally_initialized" {
        return Err(site.unknown(key, saw_str(tag)));
    }
    let global = n.global(key)?;
    let type_name = n.diag(key, meter)?;
    let name = n.diag(key, meter)?;
    n.finish()?;
    let given = m
        .global(global)
        .is_some_and(|g| g.space == AddrSpace::Constant && g.constant && g.externally_initialized);
    if !given {
        return Err(site.err(AbiError::BadValue, key));
    }
    Ok(ExternalInitialization {
        global,
        type_name,
        name,
    })
}

/// An entry node: `!{ptr @fn, !outputs, !inputs, <stage attribute>...}`, of a module whose
/// `agx.allow_mismatched_component_counts` is 1 where `mismatched`, which a vertex or mesh
/// function carries.
fn entry(
    cx: &mut Cx<'_, '_>,
    stage: Named,
    id: MdId,
    mismatched: bool,
) -> Result<EntryPoint, Error> {
    let m = cx.m;
    let list = NAMED.iter().find(|(_, k)| *k == stage).map(|&(s, _)| s);
    let EntryHead {
        func,
        name,
        site,
        outputs: output_ids,
        inputs: input_ids,
        rest: mut n,
    } = EntryHead::read(m, id, (list, None), cx.meter)?;
    let mut stage = match stage {
        Named::Kernel => Stage::Kernel {
            max_total_threads: None,
            work_group_size: None,
        },
        Named::Vertex => Stage::Vertex { patch: None },
        Named::Fragment => Stage::Fragment {
            early_fragment_tests: false,
        },
        Named::Object => Stage::Object {
            max_total_threads: None,
            max_mesh_threadgroups: None,
        },
        Named::Mesh => Stage::Mesh {
            max_total_threads: None,
        },
        _ => return Err(Site::module().err(AbiError::BadValue, list)),
    };
    let mut user_annotation = None;
    let mut hints = KernelHints::default();
    while !n.is_done() {
        if !kernel_hint(m, &mut n, &stage, &mut hints, &site)? {
            stage_attribute(m, &mut n, &mut stage, &mut user_annotation, &site, cx.meter)?;
        }
    }
    if let Stage::Kernel {
        work_group_size: size @ None,
        ..
    } = &mut stage
    {
        *size = stated_size(m, func, &site, cx.meter)?;
    }
    // Kernels, object and mesh functions return nothing: a mesh function's outputs are its
    // `air.mesh` argument.
    if matches!(
        stage,
        Stage::Kernel { .. } | Stage::Object { .. } | Stage::Mesh { .. }
    ) && !output_ids.is_empty()
    {
        return Err(site.err(AbiError::SignatureMismatch, None));
    }
    let mut outputs = Vec::new();
    cx.meter.reserve_exact(&mut outputs, output_ids.len())?;
    for (field, &op) in output_ids.iter().enumerate() {
        let op = op.ok_or_else(|| site.err(AbiError::BadValue, None))?;
        let field = u32::try_from(field).map_err(|_| site.err(AbiError::BadValue, None))?;
        outputs.push(cx.output(op, field, &name, &stage)?);
    }
    // The function's parameter types: a buffer node that states no address space takes its
    // pointer's (`Cx::param`).
    let types: &[TypeId] = match m.func(func).and_then(|f| m.types().get(f.ty)) {
        Some(Type::Function { params, .. }) => params,
        _ => &[],
    };
    let mut params = Vec::new();
    cx.meter.reserve_exact(&mut params, input_ids.len())?;
    for &op in input_ids {
        let op = op.ok_or_else(|| site.err(AbiError::BadValue, None))?;
        params.push(cx.param(op, &name, &stage, types, func)?);
    }
    // Metal's compiler requires `[[early_fragment_tests]]` of a function that reads the coverage
    // after the depth test ("'early_fragment_tests' is required ... by attribute
    // 'post_depth_coverage'"): without it the coverage the input names is not defined.
    let post_depth = params
        .iter()
        .any(|p| p.role == ParamRole::Builtin(Builtin::PostDepthCoverage));
    if post_depth
        && stage
            != (Stage::Fragment {
                early_fragment_tests: true,
            })
    {
        return Err(site.err(AbiError::MissingKey, Some("early_fragment_tests")));
    }
    Ok(EntryPoint {
        func,
        stage,
        params,
        outputs,
        name,
        user_annotation,
        mismatched_component_counts: mismatched
            && matches!(stage, Stage::Vertex { .. } | Stage::Mesh { .. }),
    })
}

/// The size MSL's `[[required_threads_per_threadgroup(x, y, z)]]` states of the kernel `func`, which
/// Metal's compiler writes as the function's own attribute `"work-group-size"="x,y,z"` alone: the
/// entry's node holds the product, as `air.max_work_group_size`.
fn stated_size(
    m: &Module,
    func: FuncId,
    site: &Site,
    meter: &mut Meter,
) -> Result<Option<[u32; 3]>, Error> {
    const KEY: &str = "work-group-size";
    let symbol = |sym| m.symbols().get(sym);
    let strings = m.func(func).map_or(&[][..], |f| &f.attrs.strings);
    meter.tick(u32::try_from(strings.len()).unwrap_or(u32::MAX))?;
    let stated = (strings.iter()).find(|&&(key, _)| symbol(key) == Some(KEY.as_bytes()));
    let Some(&(_, value)) = stated else {
        return Ok(None);
    };
    let bad = || site.err(AbiError::BadValue, Some(KEY));
    let text = (symbol(value).and_then(|text| std::str::from_utf8(text).ok())).ok_or_else(bad)?;
    let mut axes = text.split(',').map(|axis| axis.parse::<u32>().ok());
    let mut axis = || axes.next().flatten().filter(|&n| n > 0);
    let size = (|| Some([axis()?, axis()?, axis()?]))().ok_or_else(bad)?;
    match axes.next() {
        None => Ok(Some(size)),
        Some(_) => Err(bad()),
    }
}

/// The OpenCL C hints a kernel stated, each at most once.
#[derive(Default)]
struct KernelHints {
    size: bool,
    vector: bool,
}

/// Reads the next trailing entry attribute where it is one of a kernel's OpenCL C hints, and
/// answers whether it was: `!{"air.work_group_size_hint", i32 X, i32 Y, i32 Z}`
/// (`work_group_size_hint(X, Y, Z)`) or `!{"air.vec_type_hint", !"float4"}`
/// (`vec_type_hint(float4)`), as Apple's OpenCL compiler writes them. OpenCL C defines both as
/// hints to the compiler, which change nothing the kernel computes, and Metal's pipeline answers the
/// same with them as without (its reflection, `maxTotalThreadsPerThreadgroup` and
/// `threadExecutionWidth`, on an M3 Max: the conformance crate's probe `opencl_kernel_forms`), so
/// nothing keeps them. A hint of another shape is refused, and one stated twice is `BadValue`.
fn kernel_hint(
    m: &Module,
    n: &mut Ops<'_>,
    stage: &Stage,
    hints: &mut KernelHints,
    site: &Site,
) -> Result<bool, Error> {
    let Some(Tok::Node(id)) = n.peek().filter(|_| matches!(stage, Stage::Kernel { .. })) else {
        return Ok(false);
    };
    let named = (node_ops(m, id).and_then(|ops| ops.first().copied())).and_then(|op| tok(m, op));
    let (key, stated) = match named {
        Some(Tok::Str(b"air.work_group_size_hint")) => {
            (Some("air.work_group_size_hint"), &mut hints.size)
        }
        Some(Tok::Str(b"air.vec_type_hint")) => (Some("air.vec_type_hint"), &mut hints.vector),
        _ => return Ok(false),
    };
    n.next(None)?;
    let mut a = Ops::node(m, id, site.clone())?;
    a.string(key)?;
    if key == Some("air.vec_type_hint") {
        if a.string(key)?.is_empty() {
            return Err(site.err(AbiError::BadValue, key));
        }
    } else {
        for _ in 0..3 {
            a.u32(key)?;
        }
    }
    a.finish()?;
    if std::mem::replace(stated, true) {
        return Err(site.err(AbiError::BadValue, key));
    }
    Ok(true)
}

/// One trailing entry attribute: `!{"air.max_work_group_size", i32 N}` (kernel, object, mesh),
/// `!{"air.work_group_size", i32 X, i32 Y, i32 Z}` (kernel, OpenCL C's `reqd_work_group_size`),
/// `!{"air.max_mesh_work_groups", i32 N}` (object),
/// `!{"air.patch", !"quad"|"triangle"[, "air.patch_control_point", i32 N]}` (vertex),
/// `!"early_fragment_tests"` (fragment), or `!{"air.user_annotation", !"text"}` (any stage, kept
/// in `annotation`, its text charged to `meter`). Any other attribute, or one of these on another
/// stage, is `UnknownStageAttribute` naming its key; an operand that states no key is
/// `UnknownKey`, its location naming the operand's shape; an attribute stated twice is
/// `BadValue`.
fn stage_attribute(
    m: &Module,
    n: &mut Ops<'_>,
    stage: &mut Stage,
    annotation: &mut Option<DiagName>,
    site: &Site,
    meter: &mut Meter,
) -> Result<(), Error> {
    let attribute = n.next(None)?;
    let key = match attribute {
        Tok::Str(s) => Some(s),
        Tok::Node(id) => node_ops(m, id)
            .and_then(|ops| ops.first().copied())
            .and_then(|op| match tok(m, op) {
                Some(Tok::Str(s)) => Some(s),
                _ => None,
            }),
        _ => None,
    };
    match (attribute, key, &mut *stage) {
        (
            Tok::Str(_),
            Some(b"early_fragment_tests"),
            Stage::Fragment {
                early_fragment_tests,
            },
        ) => {
            if *early_fragment_tests {
                return Err(site.err(AbiError::BadValue, Some("early_fragment_tests")));
            }
            *early_fragment_tests = true;
        }
        (
            Tok::Node(id),
            Some(b"air.max_work_group_size"),
            Stage::Kernel {
                max_total_threads, ..
            }
            | Stage::Object {
                max_total_threads, ..
            }
            | Stage::Mesh { max_total_threads },
        ) => {
            let key = Some("air.max_work_group_size");
            let mut a = Ops::node(m, id, site.clone())?;
            a.string(key)?;
            if max_total_threads.replace(a.u32(key)?).is_some() {
                return Err(site.err(AbiError::BadValue, key));
            }
            a.finish()?;
        }
        (
            Tok::Node(id),
            Some(b"air.work_group_size"),
            Stage::Kernel {
                work_group_size, ..
            },
        ) => {
            let key = Some("air.work_group_size");
            let mut a = Ops::node(m, id, site.clone())?;
            a.string(key)?;
            let size = [a.u32(key)?, a.u32(key)?, a.u32(key)?];
            a.finish()?;
            // OpenCL C requires each dimension to be at least 1.
            if size.contains(&0) || work_group_size.replace(size).is_some() {
                return Err(site.err(AbiError::BadValue, key));
            }
        }
        (
            Tok::Node(id),
            Some(b"air.max_mesh_work_groups"),
            Stage::Object {
                max_mesh_threadgroups,
                ..
            },
        ) => {
            let key = Some("air.max_mesh_work_groups");
            let mut a = Ops::node(m, id, site.clone())?;
            a.string(key)?;
            if max_mesh_threadgroups.replace(a.u32(key)?).is_some() {
                return Err(site.err(AbiError::BadValue, key));
            }
            a.finish()?;
        }
        (Tok::Node(id), Some(b"air.patch"), Stage::Vertex { patch }) => {
            let key = Some("air.patch");
            let mut a = Ops::node(m, id, site.clone())?;
            a.string(key)?;
            let kind = match a.string(key)? {
                b"triangle" => PatchKind::Triangle,
                b"quad" => PatchKind::Quad,
                _ => return Err(site.err(AbiError::BadValue, key)),
            };
            // `[[patch(kind)]]` states no count: the node ends at the kind.
            let control_points = if a.is_done() {
                None
            } else {
                let cp = Some("air.patch_control_point");
                if a.string(cp)? != b"air.patch_control_point" {
                    return Err(site.err(AbiError::MissingKey, cp));
                }
                Some(a.u32(cp)?)
            };
            a.finish()?;
            if patch
                .replace(PatchInfo {
                    kind,
                    control_points,
                })
                .is_some()
            {
                return Err(site.err(AbiError::BadValue, key));
            }
        }
        (Tok::Node(id), Some(b"air.user_annotation"), _) => {
            let key = Some("air.user_annotation");
            let mut a = Ops::node(m, id, site.clone())?;
            a.string(key)?;
            let text = a.diag(key, meter)?;
            a.finish()?;
            if annotation.replace(text).is_some() {
                return Err(site.err(AbiError::BadValue, key));
            }
        }
        (_, Some(key), _) => {
            return Err(abi_error(
                AbiError::UnknownStageAttribute(diag(key)),
                site.at(None),
            ))
        }
        (_, None, _) => return Err(site.unknown(None, saw(m, Some(attribute)))),
    }
    Ok(())
}
