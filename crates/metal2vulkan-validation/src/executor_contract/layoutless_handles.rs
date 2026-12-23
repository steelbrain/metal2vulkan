//! Where an entry's texture and sampler handles come from, for the buffers that bind no argument
//! buffer: whether the module reads handles out of such a buffer (the family,
//! [`LayoutlessHandles::family`]), and whether a case could not place one
//! ([`ToolingRequirement::LayoutlessBufferHandle`]).
//!
//! A case places a handle in a buffer argument as the 8 bytes of its resource ID at a byte offset
//! of the buffer the argument binds (`argument_buffer_textures` or `argument_buffer_samplers`
//! naming that buffer), and each executor writes those bytes. So a handle is placed when the load
//! that reads it reads the bound buffer's own bytes at a constant offset: its address is the
//! buffer argument displaced by `getelementptr`s of constant indices, casts, `select`s and `phi`s,
//! in the entry or in a function the entry module defines and calls directly, or that such a
//! function returns. A buffer argument passed to a
//! visible-function reference (a declared stub the `air.visible_function_reference` metadata or
//! the `air.externally_defined` section names) or through an indirect call (a function table's
//! entry) is placed too: the checker follows it into the case's linked module
//! (`check::interface`), which this text does not hold.
//!
//! What no case places, each of which raises the requirement:
//! - a handle loaded from a plain buffer at an offset that is not a constant (a `getelementptr`
//!   index that is no constant on the way from the buffer argument): an array of handles indexed
//!   at run time, which no Metal record covers yet;
//! - a handle loaded through a pointer itself loaded from memory that may come from a plain
//!   buffer (a buffer nested in the bound one): the case authors no bytes behind a loaded pointer;
//! - a handle loaded from thread memory (an `alloca`) where the module stores a value read out of
//!   a plain buffer to that alloca (a load through an address into the buffer; the buffer's own
//!   address stored there is none), or copies such a buffer's bytes there (`llvm.memcpy`,
//!   `llvm.memmove`), or writes either through an address the trace does not tie to one alloca
//!   while that alloca's address leaves its sight: the handle may be one the copy holds. A value
//!   loaded from an alloca that may hold such a value, and a copy of such an alloca's bytes, count
//!   as such a value and such bytes, through any number of allocas;
//! - a handle made from a plain buffer's bytes by anything the trace does not follow (integer
//!   arithmetic on a loaded resource ID, the result of a call of a function the module does not
//!   define, a value past the trace's bound);
//! - a pointer into a plain buffer passed to a function the module only declares that is neither
//!   an `air.*` or `llvm.*` intrinsic, nor a visible-function reference, nor one of the bodiless
//!   runtime-library routines Metal's compiler links by symbol (`___metal_*`, `__tensorops_impl_*`):
//!   that code may read handles the trace does not see.
//!
//! The trace reads only the functions the entry may run: the entry, the functions the runtime
//! starts itself, and what their text names, through globals' initializers (a function table), as
//! `air::projection` keeps for an entry of a module that declares several. A function nothing the
//! entry runs names (a visible function a module with one entry also defines) is not read.
//!
//! A plain buffer is an entry parameter the reflection binds as a buffer (`ResourceKind::Buffer`)
//! that owns no argument-buffer field. Handles are the `ptr addrspace(1)` and `ptr addrspace(2)`
//! operands of the `air.*` texture and sampler operations (callees naming `texture` or
//! `sampler`). The trace reads the module's text, as classification does, so classification and
//! the checker decide from the same input. It takes an operand's value by its place in LLVM's
//! grammar: the local name after the operand's type, outside any group, so a named type and a
//! constant expression's contents (types and globals) are no local value. It reads a handle, and
//! the address a handle is loaded through, out of an aggregate member by member, through
//! insertions, extractions, `phi`s, a defined callee's `ret`s and a parameter's call sites, as the
//! translator resolves a pointer read out of one; a member of an aggregate made by a `select`, a
//! `freeze` or a load, which the translator's arith family refuses to read, is untraced
//! (`aggregate:select`, `aggregate:freeze`, `aggregate:load`). It errs toward raising,
//! and stops at 4096 steps per question (`TRACE_STEPS`), after which the value may be anything.
//! Each raise names its reason ([`Unplaced`]), which the focused audit counts.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use super::{instruction, split_top_level, ssa_names};
use crate::air::reflect::{ResourceKind, ShaderInterface};
use crate::requirement::ToolingRequirement;

/// The most definitions one backward trace visits before its value may be anything.
const TRACE_STEPS: usize = 4096;

/// Why no case places a handle, or code a plain buffer reaches: the module documentation's list,
/// each item one reason.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Unplaced {
    /// A handle loaded from a plain buffer at an offset that is not a constant.
    DynamicOffset,
    /// A handle loaded through a pointer itself loaded from memory a plain buffer may hold.
    NestedPointer,
    /// A handle loaded from an alloca a plain buffer's word may be stored or copied to.
    ThreadMemory,
    /// A plain buffer handed to a function the module declares and does not define.
    UndefinedCallee,
    /// A handle operand whose value is a plain buffer's pointer itself.
    BufferAsHandle,
    /// A handle that a value the trace does not follow (a call's result, integer arithmetic on a
    /// loaded word, a definition past its bound) may carry out of a plain buffer: raised because
    /// the trace cannot tell, not because it saw the structure.
    Untraced,
}

impl Unplaced {
    /// Every reason, in report order.
    pub const ALL: [Self; 6] = [
        Self::DynamicOffset,
        Self::NestedPointer,
        Self::ThreadMemory,
        Self::UndefinedCallee,
        Self::BufferAsHandle,
        Self::Untraced,
    ];

    /// The reason's report name.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::DynamicOffset => "dynamic_offset",
            Self::NestedPointer => "nested_pointer",
            Self::ThreadMemory => "thread_memory",
            Self::UndefinedCallee => "undefined_callee",
            Self::BufferAsHandle => "buffer_as_handle",
            Self::Untraced => "untraced",
        }
    }

    fn bit(self) -> u8 {
        1 << self as u8
    }
}

/// What a module's entry does with handles of plain buffers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LayoutlessHandles {
    /// Some texture or sampler operation's handle may come out of a plain buffer's memory, or a
    /// plain buffer is handed to code whose handles this module does not show: a linked function
    /// (a visible-function reference or a table's entry) or a function it only declares. Every
    /// entry that raises the requirement holds it, so the focused audit selects each.
    pub family: bool,
    /// The [`Unplaced`] reasons met, one bit each.
    reasons: u8,
}

impl LayoutlessHandles {
    /// Whether some such handle, or some code a plain buffer reaches, is one no case places.
    pub fn unplaced(self) -> bool {
        self.reasons != 0
    }

    /// Why, each reason met once, in [`Unplaced::ALL`]'s order.
    pub fn reasons(self) -> impl Iterator<Item = Unplaced> {
        Unplaced::ALL
            .into_iter()
            .filter(move |reason| self.reasons & reason.bit() != 0)
    }

    fn raise(&mut self, reason: Unplaced) {
        self.reasons |= reason.bit();
    }

    /// [`ToolingRequirement::LayoutlessBufferHandle`] when a handle is not placed.
    pub fn requirement(self) -> Option<ToolingRequirement> {
        self.unplaced()
            .then_some(ToolingRequirement::LayoutlessBufferHandle)
    }
}

/// [`LayoutlessHandles::requirement`] of [`layoutless_handles`].
pub fn layoutless_handle_requirement(
    source_ll: &str,
    reflection: &ShaderInterface,
) -> Option<ToolingRequirement> {
    layoutless_handles(source_ll, reflection).requirement()
}

/// The plain buffers' handles of the entry `reflection` describes in `source_ll` (the module
/// documentation).
pub fn layoutless_handles(source_ll: &str, reflection: &ShaderInterface) -> LayoutlessHandles {
    let owners = reflection
        .argument_buffer_fields
        .iter()
        .map(|field| field.buffer_param_index)
        .collect::<BTreeSet<_>>();
    let plain = reflection
        .bindings
        .iter()
        .filter(|binding| binding.kind == ResourceKind::Buffer)
        .filter_map(|binding| binding.param_index)
        .filter(|param| !owners.contains(param))
        .filter_map(|param| usize::try_from(param).ok())
        .collect::<BTreeSet<_>>();
    let Some(entry) = reflection.entry_point.as_deref() else {
        return LayoutlessHandles::default();
    };
    if plain.is_empty() {
        return LayoutlessHandles::default();
    }
    Text::new(source_ll, entry, plain).decide()
}

/// Where the trace gave up on the handles it raised as [`Unplaced::Untraced`] in the entry
/// `reflection` describes: each step's report name, once. What the focused audit counts, to tell
/// which steps to teach the trace; the same trace as [`layoutless_handles`], which records nothing.
/// - `step_bound`: a trace past `TRACE_STEPS`;
/// - `uncalled_function`: a parameter of a function the module defines that no direct call
///   passes (one reached only through a table or a reference);
/// - `unread_text`: a name with no definition, or an operand the text does not hold;
/// - `call_result:<callee>`: the result of a call the trace does not follow into a body,
///   `<callee>` being `air` or `llvm` for an intrinsic, `recursive` for a function the module
///   defines on a cycle of direct calls, `declared` or `indirect`;
/// - `opcode:<opcode>`: an instruction whose result the trace does not follow, by its LLVM opcode.
pub fn untraced_steps(source_ll: &str, reflection: &ShaderInterface) -> BTreeSet<String> {
    let owners = reflection
        .argument_buffer_fields
        .iter()
        .map(|field| field.buffer_param_index)
        .collect::<BTreeSet<_>>();
    let plain = reflection
        .bindings
        .iter()
        .filter(|binding| binding.kind == ResourceKind::Buffer)
        .filter_map(|binding| binding.param_index)
        .filter(|param| !owners.contains(param))
        .filter_map(|param| usize::try_from(param).ok())
        .collect::<BTreeSet<_>>();
    let Some(entry) = reflection.entry_point.as_deref() else {
        return BTreeSet::new();
    };
    if plain.is_empty() {
        return BTreeSet::new();
    }
    let text = Text::new(source_ll, entry, plain);
    *text.steps.borrow_mut() = Some(vec![BTreeSet::new()]);
    text.decide();
    text.untraced
        .into_inner()
        .into_iter()
        .map(GaveUp::name)
        .collect()
}

/// Where one trace gave up and made a value [`Source::Unknown`] ([`untraced_steps`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum GaveUp<'a> {
    StepBound,
    UncalledFunction,
    UnreadText,
    CallResult(&'static str),
    Opcode(&'a str),
    /// A member asked of an aggregate the member walk has no model for: a `select`, `freeze` or
    /// load of one ([`Text::member_sources`]).
    Aggregate(&'a str),
}

impl GaveUp<'_> {
    fn name(self) -> String {
        match self {
            Self::StepBound => "step_bound".into(),
            Self::UncalledFunction => "uncalled_function".into(),
            Self::UnreadText => "unread_text".into(),
            Self::CallResult(callee) => format!("call_result:{callee}"),
            Self::Opcode(opcode) => format!("opcode:{opcode}"),
            Self::Aggregate(opcode) => format!("aggregate:{opcode}"),
        }
    }
}

/// Where a traced value comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum Source<'a> {
    /// The entry's parameter of this index.
    Param(usize),
    /// A load in function `func` through the address operand `address` (its text).
    Load { func: &'a str, address: &'a str },
    /// Thread memory: the `alloca` in function `func` whose result is `name`.
    Alloca { func: &'a str, name: &'a str },
    /// A call's result in function `func`: the call's text.
    Call { func: &'a str, text: &'a str },
    /// A constant, a global, `null`: nothing a buffer holds.
    Constant,
    /// Anything: a value the trace does not follow, or past its bound.
    Unknown,
}

/// Where a module writes a plain buffer's words or bytes to thread memory
/// ([`Text::thread_writes`]).
#[derive(Default)]
struct ThreadWrites<'a> {
    /// The allocas (function, result name) such a write's address comes from.
    written: HashSet<(&'a str, &'a str)>,
    /// Whether some such write's address may come from something other than an alloca the trace
    /// sees: a loaded pointer, a call's result, a value it does not follow.
    untied: bool,
    /// The allocas whose address leaves the trace's sight, so an untied write may reach them.
    escaped: HashSet<(&'a str, &'a str)>,
}

impl<'a> ThreadWrites<'a> {
    /// Whether the alloca `name` in function `func` may hold a value read out of a plain buffer:
    /// such a value is written to it, or written through an address that may point into it.
    fn hold_plain(&self, func: &'a str, name: &'a str) -> bool {
        self.written.contains(&(func, name))
            || (self.untied && self.escaped.contains(&(func, name)))
    }
}

/// One function the module defines.
struct Function<'a> {
    /// Each parameter's local name (`%name`), by position.
    params: Vec<Option<&'a str>>,
    /// Each named value's instruction text.
    defs: HashMap<&'a str, &'a str>,
    /// Every instruction's text.
    body: Vec<&'a str>,
}

/// The module text, as the trace reads it.
struct Text<'a> {
    entry: &'a str,
    plain: BTreeSet<usize>,
    functions: BTreeMap<&'a str, Function<'a>>,
    /// Each defined function's direct call sites: the caller and its operands' texts.
    sites: HashMap<&'a str, Vec<(&'a str, Vec<&'a str>)>>,
    /// The declared functions that stand for linked visible functions.
    stubs: HashSet<&'a str>,
    /// The defined functions on a cycle of direct calls, whose results are not followed into their
    /// `ret`s ([`Text::returned`]).
    recursive: HashSet<&'a str>,
    /// Where traces gave up, one frame per [`Text::traced`] check under way (the outermost the
    /// whole answer's); `None` when nothing records ([`layoutless_handles`]), `Some` for
    /// [`untraced_steps`].
    steps: RefCell<Option<Vec<BTreeSet<GaveUp<'a>>>>>,
    /// The steps behind every [`Unplaced::Untraced`] raised, where [`Text::steps`] records.
    untraced: RefCell<BTreeSet<GaveUp<'a>>>,
}

impl<'a> Text<'a> {
    fn new(source_ll: &'a str, entry: &'a str, plain: BTreeSet<usize>) -> Text<'a> {
        let mut functions = BTreeMap::new();
        let mut stubs = HashSet::new();
        let mut globals = HashMap::new();
        let mut started = Vec::new();
        let mut lines = source_ll.lines();
        while let Some(line) = lines.next() {
            if line.starts_with('@') {
                if let Some((name, _)) = global_name(line) {
                    globals.insert(name, line);
                }
                continue;
            }
            if let Some(declare) = line.strip_prefix("declare ") {
                if declare.contains("\"air.externally_defined\"") {
                    if let Some((name, _)) =
                        declare.find('@').and_then(|at| global_name(&declare[at..]))
                    {
                        stubs.insert(name);
                    }
                }
                continue;
            }
            if let Some(at) = line.find("!\"air.visible_function_reference\", ptr @") {
                let rest = &line[at + "!\"air.visible_function_reference\", ptr ".len()..];
                if let Some((name, _)) = global_name(rest) {
                    stubs.insert(name);
                }
                continue;
            }
            let Some(define) = line.strip_prefix("define ") else {
                continue;
            };
            let Some((name, rest)) = define.find('@').and_then(|at| global_name(&define[at..]))
            else {
                continue;
            };
            if RUNTIME_STARTED_SECTIONS
                .iter()
                .any(|section| define.contains(section))
            {
                started.push(name);
            }
            let params = parenthesized(rest)
                .map(|(params, _)| {
                    if params.trim().is_empty() {
                        Vec::new()
                    } else {
                        split_top_level(params)
                            .into_iter()
                            .map(|param| ssa_names(param).last())
                            .collect()
                    }
                })
                .unwrap_or_default();
            let mut defs = HashMap::new();
            let mut body = Vec::new();
            for line in lines.by_ref() {
                if line.starts_with('}') {
                    break;
                }
                if let Some((result, text)) = instruction(line) {
                    if let Some(result) = result {
                        defs.insert(result, text);
                    }
                    body.push(text);
                }
            }
            functions.insert(name, Function { params, defs, body });
        }
        let reachable = reachable(entry, &started, &functions, &globals);
        functions.retain(|name, _| reachable.contains(name));
        let mut sites = HashMap::<&str, Vec<(&str, Vec<&str>)>>::new();
        for (&caller, function) in &functions {
            for &text in &function.body {
                if let Some((Callee::Global(callee), args)) = call(text) {
                    if functions.contains_key(callee) {
                        sites.entry(callee).or_default().push((caller, args));
                    }
                }
            }
        }
        let mut callees = HashMap::<&str, Vec<&str>>::new();
        for (&callee, calls) in &sites {
            for (caller, _) in calls {
                callees.entry(caller).or_default().push(callee);
            }
        }
        let recursive = functions
            .keys()
            .copied()
            .filter(|&function| {
                let mut seen = HashSet::new();
                let mut pending = callees.get(function).cloned().unwrap_or_default();
                while let Some(callee) = pending.pop() {
                    if callee == function {
                        return true;
                    }
                    if seen.insert(callee) {
                        pending.extend(callees.get(callee).into_iter().flatten().copied());
                    }
                }
                false
            })
            .collect();
        Text {
            entry,
            plain,
            functions,
            sites,
            stubs,
            recursive,
            steps: RefCell::new(None),
            untraced: RefCell::new(BTreeSet::new()),
        }
    }

    /// Notes that a trace gave up at `step`, where steps are recorded.
    fn gave_up(&self, step: GaveUp<'a>) {
        if let Some(frame) = self.steps.borrow_mut().as_mut().and_then(|f| f.last_mut()) {
            frame.insert(step);
        }
    }

    /// `check`'s answer, with the steps its traces gave up at where steps are recorded (else
    /// none); the enclosing check's frame keeps them too.
    fn traced<T>(&self, check: impl FnOnce() -> T) -> (T, BTreeSet<GaveUp<'a>>) {
        if let Some(frames) = self.steps.borrow_mut().as_mut() {
            frames.push(BTreeSet::new());
        }
        let answer = check();
        let during = (self.steps.borrow_mut().as_mut())
            .and_then(|frames| {
                let during = frames.pop()?;
                if let Some(parent) = frames.last_mut() {
                    parent.extend(during.iter().copied());
                }
                Some(during)
            })
            .unwrap_or_default();
        (answer, during)
    }

    /// The kind of the callee a call's text names, for [`GaveUp::CallResult`]: a call of a function
    /// the module defines off any cycle of calls is followed into its `ret`s ([`Text::returned`]),
    /// so it is never one.
    fn callee_kind(&self, text: &str) -> &'static str {
        match call(text) {
            Some((Callee::Global(callee), _)) if callee.starts_with("air.") => "air",
            Some((Callee::Global(callee), _)) if callee.starts_with("llvm.") => "llvm",
            Some((Callee::Global(callee), _)) if self.recursive.contains(callee) => "recursive",
            Some((Callee::Global(_), _)) => "declared",
            _ => "indirect",
        }
    }

    /// For a call `text` of a function the module defines that is on no cycle of direct calls, the
    /// function and the values its `ret`s hand back (each `ret`'s typed operand); `None` for any
    /// other call (an intrinsic, a declared or indirect callee, a recursive one).
    fn returned(&self, text: &'a str) -> Option<(&'a str, Vec<&'a str>)> {
        let Some((Callee::Global(callee), _)) = call(text) else {
            return None;
        };
        if self.recursive.contains(callee) {
            return None;
        }
        let (&callee, function) = self.functions.get_key_value(callee)?;
        let values = function
            .body
            .iter()
            .copied()
            .filter_map(|line| line.strip_prefix("ret "))
            .filter(|value| *value != "void")
            .collect();
        Some((callee, values))
    }

    /// Raises [`Unplaced::Untraced`] on `answer` where `hit`, keeping the steps behind it.
    fn raise_untraced(
        &self,
        answer: &mut LayoutlessHandles,
        hit: bool,
        steps: BTreeSet<GaveUp<'a>>,
    ) {
        if hit {
            answer.raise(Unplaced::Untraced);
            self.untraced.borrow_mut().extend(steps);
        }
    }

    /// The module's answer: every handle operand's sources, and every call that hands a plain
    /// buffer to code the trace does not follow.
    fn decide(&self) -> LayoutlessHandles {
        let mut answer = LayoutlessHandles::default();
        let mut writes = None;
        for (&func, function) in &self.functions {
            for &text in &function.body {
                let Some((callee, args)) = call(text) else {
                    continue;
                };
                let forwards = |answer: &mut LayoutlessHandles| {
                    answer.family |= args
                        .iter()
                        .any(|arg| arg.starts_with("ptr") && self.reaches_plain(func, arg));
                };
                let Callee::Global(callee) = callee else {
                    forwards(&mut answer);
                    continue;
                };
                if self.stubs.contains(callee) {
                    forwards(&mut answer);
                } else if handle_operation(callee) {
                    for arg in args.iter().filter(|arg| handle_type(arg)) {
                        let handle = self.handle(func, arg, &mut writes);
                        answer.family |= handle.family;
                        answer.reasons |= handle.reasons;
                    }
                } else if self.unfollowed(callee)
                    && args
                        .iter()
                        .any(|arg| arg.starts_with("ptr") && self.reaches_plain(func, arg))
                {
                    answer.raise(Unplaced::UndefinedCallee);
                }
            }
        }
        // A row that raises the requirement is in the family, so the focused audit selects it.
        answer.family |= answer.unplaced();
        answer
    }

    /// Whether `callee` (declared, or not in the module) is code the trace does not follow: not
    /// a function the module defines, not an `air.*` or `llvm.*` intrinsic, not a visible-function
    /// reference, and not a bodiless runtime-library routine.
    fn unfollowed(&self, callee: &str) -> bool {
        !(self.functions.contains_key(callee)
            || callee.starts_with("air.")
            || callee.starts_with("llvm.")
            || callee.starts_with("___metal_")
            || callee.starts_with("__tensorops_impl_")
            || self.stubs.contains(callee))
    }

    /// One handle operand `operand` of function `func`: whether it may come out of a plain
    /// buffer, and why it is one no case places, where it is.
    fn handle(
        &self,
        func: &'a str,
        operand: &'a str,
        writes: &mut Option<ThreadWrites<'a>>,
    ) -> LayoutlessHandles {
        let mut answer = LayoutlessHandles {
            family: self.reaches_plain(func, operand),
            reasons: 0,
        };
        // Member by member, the handle and the address it is loaded through alike: the
        // translator resolves a pointer read out of an aggregate along its member's path
        // (`memory::provenance`), where the arith family has a model for each aggregate on it.
        let (own, own_steps) = self.traced(|| self.member_sources(func, operand));
        for source in own {
            match source {
                Source::Load { func, address } => {
                    let (bases, base_steps) = self.traced(|| self.member_sources(func, address));
                    for base in bases {
                        match base {
                            // The bound buffer's own bytes, placed at a constant offset; or
                            // another parameter's memory: an argument buffer's member, which is
                            // no plain buffer's.
                            Source::Param(index) => {
                                if self.plain.contains(&index)
                                    && !self.constant_offset(func, address)
                                {
                                    answer.raise(Unplaced::DynamicOffset);
                                }
                            }
                            Source::Load { func, address } => {
                                if self.reaches_plain(func, address) {
                                    answer.raise(Unplaced::NestedPointer);
                                }
                            }
                            Source::Alloca { func, name } => {
                                if self.thread_writes(writes).hold_plain(func, name) {
                                    answer.raise(Unplaced::ThreadMemory);
                                }
                            }
                            Source::Call { func, text } => {
                                let (hit, mut steps) =
                                    self.traced(|| self.call_reaches_plain(func, text));
                                steps.insert(GaveUp::CallResult(self.callee_kind(text)));
                                self.raise_untraced(&mut answer, hit, steps);
                            }
                            Source::Constant => {}
                            Source::Unknown => {
                                let (hit, mut steps) =
                                    self.traced(|| self.reaches_plain(func, address));
                                steps.extend(base_steps.iter().copied());
                                self.raise_untraced(&mut answer, hit, steps);
                            }
                        }
                    }
                }
                Source::Param(index) => {
                    if self.plain.contains(&index) {
                        answer.raise(Unplaced::BufferAsHandle);
                    }
                }
                Source::Alloca { func, name } => {
                    if self.thread_writes(writes).hold_plain(func, name) {
                        answer.raise(Unplaced::ThreadMemory);
                    }
                }
                Source::Call { func, text } => {
                    let (hit, mut steps) = self.traced(|| self.call_reaches_plain(func, text));
                    steps.insert(GaveUp::CallResult(self.callee_kind(text)));
                    self.raise_untraced(&mut answer, hit, steps);
                }
                Source::Constant => {}
                Source::Unknown => {
                    let family = answer.family;
                    self.raise_untraced(&mut answer, family, own_steps.clone());
                }
            }
        }
        answer
    }

    /// Whether the address `operand` in function `func` is a constant displacement of what it is
    /// derived from: every `getelementptr` on the way back through casts, `freeze`, `select`s,
    /// `phi`s, the direct calls' parameters and a defined callee's `ret`s indexes by constants
    /// alone. An address read out of an aggregate is followed along its member's path, as
    /// [`Text::member_sources`] follows it.
    fn constant_offset(&self, func: &'a str, operand: &'a str) -> bool {
        let mut visited = HashSet::new();
        // Each value asked for, with the member of it asked for (empty: the whole value).
        let mut pending: Vec<(&'a str, &'a str, Vec<u32>)> = vec![(func, operand, Vec::new())];
        while let Some((func, operand, member)) = pending.pop() {
            if visited.len() >= TRACE_STEPS {
                return false;
            }
            let Some(name) = operand_locals(operand).last() else {
                continue;
            };
            if !visited.insert((func, name, member.clone())) {
                continue;
            }
            let Some(function) = self.functions.get(func) else {
                return false;
            };
            if let Some(index) = function
                .params
                .iter()
                .position(|param| *param == Some(name))
            {
                if func != self.entry {
                    let sites = self.sites.get(func).map(Vec::as_slice).unwrap_or_default();
                    for (caller, args) in sites {
                        match args.get(index) {
                            Some(arg) => pending.push((caller, arg, member.clone())),
                            None => return false,
                        }
                    }
                }
                continue;
            }
            let Some(&text) = function.defs.get(name) else {
                return false;
            };
            let (opcode, rest) = text.split_once(' ').unwrap_or((text, ""));
            match opcode {
                "bitcast" | "addrspacecast" => {
                    pending.push((func, rest.split(" to ").next().unwrap_or(rest), Vec::new()));
                }
                "freeze" => pending.push((func, rest, member.clone())),
                "getelementptr" => {
                    let operands = split_top_level(rest);
                    if (operands.iter().skip(2)).any(|index| operand_locals(index).next().is_some())
                    {
                        return false;
                    }
                    match operands.get(1) {
                        Some(base) => pending.push((func, base, Vec::new())),
                        None => return false,
                    }
                }
                "select" => {
                    for value in split_top_level(rest).into_iter().skip(1) {
                        pending.push((func, value, member.clone()));
                    }
                }
                "phi" => {
                    for value in phi_incoming(rest) {
                        pending.push((func, value, member.clone()));
                    }
                }
                "extractvalue" => {
                    let operands = split_top_level(rest);
                    match (
                        operands.first(),
                        member_indices(operands.get(1..).unwrap_or(&[])),
                    ) {
                        (Some(aggregate), Some(indices)) => {
                            pending.push((func, aggregate, [indices, member].concat()));
                        }
                        _ => return false,
                    }
                }
                "insertvalue" => match inserted(&split_top_level(rest), &member) {
                    Some(asked) => {
                        pending.extend(asked.into_iter().map(|(value, of)| (func, value, of)));
                    }
                    None => return false,
                },
                // A call of a function the module defines: the addresses its `ret`s hand back.
                "call" | "tail" | "musttail" | "notail" => {
                    if let Some((callee, values)) = self.returned(text) {
                        for value in values {
                            pending.push((callee, value, member.clone()));
                        }
                    }
                }
                // A load, an alloca, another call: the address's base, whose own sources decide.
                _ => {}
            }
        }
        true
    }

    /// Whether some operand of the call `text` in function `func` may come out of a plain buffer.
    fn call_reaches_plain(&self, func: &'a str, text: &'a str) -> bool {
        call(text).is_some_and(|(_, args)| args.iter().any(|arg| self.reaches_plain(func, arg)))
    }

    /// Whether the value of `operand` in function `func` may come out of a plain buffer, through
    /// any number of loads.
    fn reaches_plain(&self, func: &'a str, operand: &'a str) -> bool {
        self.sources(func, operand, true)
            .into_iter()
            .any(|source| match source {
                Source::Param(index) => self.plain.contains(&index),
                Source::Unknown => true,
                _ => false,
            })
    }

    /// Whether the value of `operand` in function `func` may be one read out of a plain buffer
    /// ([`Text::thread_writes`]): a load through an address that may point into one, or a value
    /// made of such loads by the steps [`Text::sources`] follows without loads (`select`, `phi`,
    /// casts, a defined callee's `ret`s); the result of a call it does not follow whose operands may
    /// come out of one; or a value the trace does not follow. A plain buffer's own address, or an
    /// address displaced from it by `getelementptr`, is no value read out of it: the translator
    /// holds such an address in thread memory, where it refuses a handle read out of the buffer
    /// (`lower::access::cell`, a pointer cell holding a handle of a dynamic root).
    fn read_out_of_plain(&self, func: &'a str, operand: &'a str) -> bool {
        self.sources(func, operand, false)
            .into_iter()
            .any(|source| self.out_of_plain_memory(source))
    }

    /// Whether a value from `source` (a source without loads) may come out of a plain buffer's
    /// memory: a load through an address that may point into one, the result of a call the trace
    /// does not follow whose operands may come out of one, or a value it does not follow.
    fn out_of_plain_memory(&self, source: Source<'a>) -> bool {
        match source {
            Source::Load { func, address } => self.reaches_plain(func, address),
            Source::Call { func, text } => self.call_reaches_plain(func, text),
            Source::Unknown => true,
            Source::Param(_) | Source::Alloca { .. } | Source::Constant => false,
        }
    }

    /// Where the module writes a plain buffer's words or bytes to thread memory, and which
    /// allocas' addresses leave the trace's sight ([`ThreadWrites`]), computed once per module.
    /// A write is a store of a pointer or 64-bit word read out of a plain buffer
    /// ([`Text::read_out_of_plain`]: never the buffer's own address), or a copy of a
    /// plain buffer's bytes (`llvm.memcpy`, `llvm.memmove`), to thread memory (address space 0,
    /// the one an `alloca` gives); a store or copy into a buffer's memory puts nothing a load from
    /// thread memory reads. A copy within thread memory writes too: a store of a word loaded from
    /// an alloca that may hold such a value ([`ThreadWrites::hold_plain`]), or a copy of such an
    /// alloca's bytes, through any number of allocas (the writes are taken to a fixed point). An
    /// alloca's address leaves the trace's sight where it is stored as a
    /// value, turned into an integer, handed to a function the module does not define (other than
    /// an `air.*` or `llvm.*` intrinsic) or through an indirect call, or returned.
    fn thread_writes<'w>(&self, writes: &'w mut Option<ThreadWrites<'a>>) -> &'w ThreadWrites<'a> {
        writes.get_or_insert_with(|| {
            let mut out = ThreadWrites::default();
            // The stores and copies to thread memory of no plain buffer's value or bytes by
            // themselves: each one's function, address, and the allocas its value is loaded from
            // or its bytes copied from.
            let mut copies = Vec::new();
            for (&func, function) in &self.functions {
                for &text in &function.body {
                    let (opcode, rest) = text.split_once(' ').unwrap_or((text, ""));
                    if opcode == "store" {
                        let operands = split_top_level(rest);
                        let value = operands.first().copied().unwrap_or("");
                        let to = operands.get(1).copied().unwrap_or("");
                        if value.starts_with("ptr") {
                            self.escape(func, value, &mut out);
                        }
                        let word = value.starts_with("ptr") || value.starts_with("i64 ");
                        if word && thread_pointer(to) {
                            if self.read_out_of_plain(func, value) {
                                self.written(func, to, &mut out);
                            } else {
                                let from = self
                                    .sources(func, value, false)
                                    .into_iter()
                                    .flat_map(|source| match source {
                                        Source::Load { func, address } => {
                                            self.allocas(func, address)
                                        }
                                        _ => Vec::new(),
                                    })
                                    .collect::<Vec<_>>();
                                if !from.is_empty() {
                                    copies.push((func, to, from));
                                }
                            }
                        }
                    } else if opcode == "ptrtoint" {
                        self.escape(func, rest.split(" to ").next().unwrap_or(rest), &mut out);
                    } else if opcode == "ret" && rest.starts_with("ptr") {
                        self.escape(func, rest, &mut out);
                    } else if let Some((callee, args)) = call(text) {
                        let followed = match callee {
                            Callee::Global(callee) => {
                                let copy = callee.starts_with("llvm.memcpy")
                                    || callee.starts_with("llvm.memmove");
                                if let (true, Some(&to), Some(&source)) =
                                    (copy, args.first(), args.get(1))
                                {
                                    if thread_pointer(to) {
                                        if self.reaches_plain(func, source) {
                                            self.written(func, to, &mut out);
                                        } else {
                                            let from = self.allocas(func, source);
                                            if !from.is_empty() {
                                                copies.push((func, to, from));
                                            }
                                        }
                                    }
                                }
                                self.functions.contains_key(callee)
                                    || callee.starts_with("air.")
                                    || callee.starts_with("llvm.")
                            }
                            Callee::Local => false,
                        };
                        if !followed {
                            for arg in args.iter().filter(|arg| arg.starts_with("ptr")) {
                                self.escape(func, arg, &mut out);
                            }
                        }
                    }
                }
            }
            // A copy out of an alloca that may hold a plain buffer's value writes it in turn, once
            // every escape and every direct write is known. A round that writes no new alloca and
            // unties nothing ends the rounds; the allocas are finite.
            loop {
                let before = (out.written.len(), out.untied);
                copies.retain(|&(func, to, ref from)| {
                    let holds = from.iter().any(|&(func, name)| out.hold_plain(func, name));
                    if holds {
                        self.written(func, to, &mut out);
                    }
                    !holds
                });
                if (out.written.len(), out.untied) == before {
                    break out;
                }
            }
        })
    }

    /// The allocas the address `operand` in function `func` may point into ([`Text::sources`],
    /// without loads).
    fn allocas(&self, func: &'a str, operand: &'a str) -> Vec<(&'a str, &'a str)> {
        self.sources(func, operand, false)
            .into_iter()
            .filter_map(|source| match source {
                Source::Alloca { func, name } => Some((func, name)),
                _ => None,
            })
            .collect()
    }

    /// Records a write of a plain buffer's word or bytes through the address `to` in function
    /// `func`: at each alloca the address comes from, and as untied where it may come from
    /// anything else (a loaded pointer, a call's result, a value the trace does not follow).
    fn written(&self, func: &'a str, to: &'a str, out: &mut ThreadWrites<'a>) {
        for source in self.sources(func, to, false) {
            match source {
                Source::Alloca { func, name } => {
                    out.written.insert((func, name));
                }
                Source::Constant => {}
                _ => out.untied = true,
            }
        }
    }

    /// Records the allocas the pointer `operand` in function `func` may point into as escaped.
    fn escape(&self, func: &'a str, operand: &'a str, out: &mut ThreadWrites<'a>) {
        for source in self.sources(func, operand, false) {
            if let Source::Alloca { func, name } = source {
                out.escaped.insert((func, name));
            }
        }
    }

    /// The sources the value of `operand` in function `func` may come from: through casts,
    /// `getelementptr` bases, `select`, `phi`, `freeze`, aggregate and vector operations, a
    /// non-entry function's parameters to every direct call site's operand, a call of a function
    /// the module defines to the values its `ret`s hand back, and, where
    /// `through_loads`, a load to its address. A function no direct call reaches, a definition of
    /// another kind (which also hands on its operands' sources), and a trace past
    /// [`TRACE_STEPS`] add [`Source::Unknown`].
    ///
    /// An aggregate is read whole here: an `extractvalue` takes in every member of its aggregate.
    /// [`Text::member_sources`] reads it member by member.
    fn sources(
        &self,
        func: &'a str,
        operand: &'a str,
        through_loads: bool,
    ) -> BTreeSet<Source<'a>> {
        self.trace(func, operand, through_loads, false)
    }

    /// [`Text::sources`] without loads, reading aggregates member by member: an `extractvalue` at
    /// constant indices asks for that member of its aggregate, and an `insertvalue` answers for the
    /// member it writes with the inserted value (the rest of a deeper member's path asked of that
    /// value), for a member apart from it with its base aggregate, and for a member that holds it
    /// with both ([`inserted`]). The member asked for goes through `phi`s, a defined callee's
    /// `ret`s and a parameter's call sites (the translator inlines every function the module
    /// defines). A member of an aggregate made by a `select`, a `freeze` or a load is
    /// [`Source::Unknown`] ([`GaveUp::Aggregate`]): the arith family refuses to read one. Anywhere
    /// else (a vector, a definition the trace does not follow) the whole value is asked for, as a
    /// value without members is.
    fn member_sources(&self, func: &'a str, operand: &'a str) -> BTreeSet<Source<'a>> {
        self.trace(func, operand, false, true)
    }

    /// [`Text::sources`], reading aggregates member by member where `members`
    /// ([`Text::member_sources`]).
    fn trace(
        &self,
        func: &'a str,
        operand: &'a str,
        through_loads: bool,
        members: bool,
    ) -> BTreeSet<Source<'a>> {
        let mut out = BTreeSet::new();
        let mut visited = HashSet::new();
        // Each value asked for, with the member of it asked for (empty: the whole value).
        let mut pending: Vec<(&'a str, &'a str, Vec<u32>)> = vec![(func, operand, Vec::new())];
        while let Some((func, operand, member)) = pending.pop() {
            if visited.len() >= TRACE_STEPS {
                self.gave_up(GaveUp::StepBound);
                out.insert(Source::Unknown);
                break;
            }
            let Some(name) = operand_locals(operand).last() else {
                out.insert(Source::Constant);
                continue;
            };
            if !visited.insert((func, name, member.clone())) {
                continue;
            }
            let Some(function) = self.functions.get(func) else {
                self.gave_up(GaveUp::UnreadText);
                out.insert(Source::Unknown);
                continue;
            };
            if let Some(index) = function
                .params
                .iter()
                .position(|param| *param == Some(name))
            {
                if func == self.entry {
                    out.insert(Source::Param(index));
                    continue;
                }
                let sites = self.sites.get(func).map(Vec::as_slice).unwrap_or_default();
                if sites.is_empty() {
                    self.gave_up(GaveUp::UncalledFunction);
                    out.insert(Source::Unknown);
                }
                for (caller, args) in sites {
                    match args.get(index) {
                        Some(arg) => pending.push((caller, arg, member.clone())),
                        None => {
                            self.gave_up(GaveUp::UnreadText);
                            out.insert(Source::Unknown);
                        }
                    }
                }
                continue;
            }
            let Some(&text) = function.defs.get(name) else {
                self.gave_up(GaveUp::UnreadText);
                out.insert(Source::Unknown);
                continue;
            };
            let (opcode, rest) = text.split_once(' ').unwrap_or((text, ""));
            match opcode {
                // A member of an aggregate made by a `select`, a `freeze` or a load: the arith
                // family has no model for such an aggregate's members and refuses the extraction
                // (`lower::arith::aggregate`), so the member walk gives up. Every aggregate it
                // walks with a member asked for holds a pointer: each walk starts at a pointer
                // and asks for the member that holds it.
                "select" | "freeze" | "load" if members && !member.is_empty() => {
                    self.gave_up(GaveUp::Aggregate(opcode));
                    out.insert(Source::Unknown);
                }
                "bitcast" | "addrspacecast" | "inttoptr" | "ptrtoint" | "freeze" | "trunc"
                | "zext" | "sext" => {
                    let value = rest.split(" to ").next().unwrap_or(rest);
                    pending.push((func, value, Vec::new()));
                }
                "getelementptr" => match split_top_level(rest).get(1) {
                    Some(base) => pending.push((func, base, Vec::new())),
                    None => {
                        self.gave_up(GaveUp::UnreadText);
                        out.insert(Source::Unknown);
                    }
                },
                "select" => {
                    let operands = split_top_level(rest);
                    for value in operands.iter().skip(1) {
                        pending.push((func, value, member.clone()));
                    }
                }
                "phi" => {
                    for value in phi_incoming(rest) {
                        pending.push((func, value, member.clone()));
                    }
                }
                "extractvalue" => {
                    let operands = split_top_level(rest);
                    if let Some(aggregate) = operands.first() {
                        // The member of the extracted value asked for, within the aggregate; the
                        // whole aggregate where the indices are not all constants.
                        let within = member_indices(&operands[1..])
                            .filter(|_| members)
                            .map(|indices| [indices, member.clone()].concat())
                            .unwrap_or_default();
                        pending.push((func, aggregate, within));
                    }
                }
                "insertvalue" => match inserted(&split_top_level(rest), &member) {
                    Some(asked) => {
                        pending.extend(asked.into_iter().map(|(value, of)| (func, value, of)));
                    }
                    None => {
                        self.gave_up(GaveUp::UnreadText);
                        out.insert(Source::Unknown);
                    }
                },
                "extractelement" => {
                    if let Some(aggregate) = split_top_level(rest).first() {
                        pending.push((func, aggregate, Vec::new()));
                    }
                }
                "insertelement" | "shufflevector" => {
                    for value in split_top_level(rest).into_iter().take(2) {
                        pending.push((func, value, Vec::new()));
                    }
                }
                "load" => {
                    let address = split_top_level(rest).get(1).copied();
                    match (address, through_loads) {
                        (Some(address), true) => pending.push((func, address, Vec::new())),
                        (Some(address), false) => {
                            out.insert(Source::Load { func, address });
                        }
                        (None, _) => {
                            self.gave_up(GaveUp::UnreadText);
                            out.insert(Source::Unknown);
                        }
                    }
                }
                "alloca" => {
                    out.insert(Source::Alloca { func, name });
                }
                "call" | "tail" | "musttail" | "notail" => match self.returned(text) {
                    // A function the module defines: its result is what its `ret`s hand back.
                    Some((callee, values)) => {
                        for value in values {
                            pending.push((callee, value, member.clone()));
                        }
                    }
                    None => {
                        out.insert(Source::Call { func, text });
                    }
                },
                "icmp" | "fcmp" => {
                    out.insert(Source::Constant);
                }
                // Anything else (integer arithmetic on a loaded word, among others): its result is
                // not followed, and its operands' sources come with it.
                _ => {
                    self.gave_up(GaveUp::Opcode(opcode));
                    out.insert(Source::Unknown);
                    for part in split_top_level(rest) {
                        for value in operand_locals(part) {
                            pending.push((func, value, Vec::new()));
                        }
                    }
                }
            }
        }
        out
    }
}

/// The values that answer for member `member` (empty: the whole value) of an `insertvalue` whose
/// operands are `operands` (its base aggregate, the inserted value, the indices), each with the
/// member of it asked for: the inserted value for the member it writes or a member within it
/// (the rest of the path asked of that value), the base for a member apart from it, and both
/// for a member that holds it. `None` where the text does not read as one.
fn inserted<'a>(operands: &[&'a str], member: &[u32]) -> Option<Vec<(&'a str, Vec<u32>)>> {
    let (&base, &value) = (operands.first()?, operands.get(1)?);
    Some(match member_indices(&operands[2..]) {
        Some(at) if member.starts_with(&at) => vec![(value, member[at.len()..].to_vec())],
        Some(at) if at.starts_with(member) => vec![(base, member.to_vec()), (value, Vec::new())],
        Some(_) => vec![(base, member.to_vec())],
        None => vec![(base, Vec::new()), (value, Vec::new())],
    })
}

/// The sections of the functions the runtime starts itself, before any entry
/// (`air::projection`'s rule): every entry reaches them.
const RUNTIME_STARTED_SECTIONS: [&str; 2] = [
    "section \"air.static_init\"",
    "section \"air.fc_initializer\"",
];

/// The static-initializer lists every entry reaches (`air::projection`'s rule).
const STATIC_INITIALIZERS: [&str; 2] = ["llvm.global_ctors", "llvm.global_dtors"];

/// The functions the module defines that the entry may run: the entry, the functions the runtime
/// starts itself, and every function their bodies name (`@symbol`: a call's callee, or a function
/// only its address is taken of), through globals' initializers (a function table) too, as
/// `air::projection` cuts a module of several entries down to one. A function nothing the entry
/// runs names cannot load the entry's handles, so the trace reads nothing of it.
fn reachable<'a>(
    entry: &'a str,
    started: &[&'a str],
    functions: &BTreeMap<&'a str, Function<'a>>,
    globals: &HashMap<&'a str, &'a str>,
) -> BTreeSet<&'a str> {
    let mut reached = BTreeSet::new();
    let mut seen_globals = HashSet::new();
    let mut pending: Vec<&'a str> = std::iter::once(entry)
        .chain(started.iter().copied())
        .collect();
    for list in STATIC_INITIALIZERS {
        if let Some(&line) = globals.get(list) {
            seen_globals.insert(list);
            pending.extend(named(line));
        }
    }
    while let Some(name) = pending.pop() {
        if let Some(function) = functions.get(name) {
            if reached.insert(name) {
                for &text in &function.body {
                    pending.extend(named(text));
                }
            }
        } else if let Some(&line) = globals.get(name) {
            if seen_globals.insert(name) {
                pending.extend(named(line.split_once('=').map_or("", |(_, init)| init)));
            }
        }
    }
    reached
}

/// Every global symbol `text` names (`@name`), without its `@`.
fn named(text: &str) -> impl Iterator<Item = &str> {
    text.match_indices('@')
        .filter_map(move |(at, _)| global_name(&text[at..]).map(|(name, _)| name))
}

/// The constant indices an `extractvalue` or `insertvalue` names (its operands after the aggregate,
/// and after the inserted value): each an integer, up to the first operand that is none (a metadata
/// attachment). `None` where there is none.
fn member_indices(operands: &[&str]) -> Option<Vec<u32>> {
    let indices = operands
        .iter()
        .map_while(|operand| operand.trim().parse::<u32>().ok())
        .collect::<Vec<_>>();
    (!indices.is_empty()).then_some(indices)
}

/// The incoming values of a `phi` whose text after the opcode is `rest`
/// (`ty [ %a, %bb ], [ %b, %bb2 ]`).
fn phi_incoming(rest: &str) -> Vec<&str> {
    let mut values = Vec::new();
    for (position, incoming) in split_top_level(rest).into_iter().enumerate() {
        // The first part holds the type and the first incoming pair.
        let pair = match position {
            0 => match incoming.find('[') {
                Some(open) => &incoming[open..],
                None => continue,
            },
            _ => incoming,
        };
        let inner = pair.trim().trim_start_matches('[').trim_end_matches(']');
        if let Some(value) = split_top_level(inner).first() {
            values.push(*value);
        }
    }
    values
}

/// The local values (`%name`) an operand's text `operand` holds: its top-level tokens (split at
/// spaces outside quotes and every parenthesized, bracketed, braced or angled group) that are
/// local names, past the operand's type where it has one (its first token, where more follow).
/// LLVM writes a typed operand as its type, then its attributes, then its value, and a constant
/// expression as a keyword and a group that holds types and globals but never a local: so neither
/// a named type (`%struct.S poison`) nor the type a constant expression indexes
/// (`getelementptr inbounds (%struct.S, ptr addrspace(2) @g, i64 0, i32 1)`) is a local value.
fn operand_locals(operand: &str) -> impl Iterator<Item = &str> {
    let mut tokens = Vec::new();
    let mut depth = 0usize;
    let mut quoted = false;
    let mut start = None;
    for (at, ch) in operand.char_indices() {
        match ch {
            '"' => quoted = !quoted,
            _ if quoted => {}
            '(' | '[' | '{' | '<' => depth += 1,
            ')' | ']' | '}' | '>' => depth = depth.saturating_sub(1),
            _ if ch.is_whitespace() && depth == 0 => {
                if let Some(from) = start.take() {
                    tokens.push(&operand[from..at]);
                }
                continue;
            }
            _ => {}
        }
        start.get_or_insert(at);
    }
    if let Some(from) = start {
        tokens.push(&operand[from..]);
    }
    let past_type = usize::from(tokens.len() > 1);
    tokens
        .into_iter()
        .skip(past_type)
        .filter(|token| ssa_names(token).next() == Some(*token))
}

/// Whether `callee` is an `air.*` texture or sampler operation, whose handle operands the trace
/// reads.
fn handle_operation(callee: &str) -> bool {
    callee.starts_with("air.") && (callee.contains("texture") || callee.contains("sampler"))
}

/// Whether the call operand `operand` is a handle: a texture's `ptr addrspace(1)` or a sampler's
/// `ptr addrspace(2)`.
fn handle_type(operand: &str) -> bool {
    operand.starts_with("ptr addrspace(1)") || operand.starts_with("ptr addrspace(2)")
}

/// A call's callee.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Callee<'a> {
    /// A global, without its `@`.
    Global(&'a str),
    /// A local value (an indirect call).
    Local,
}

/// The call an instruction's text makes: its callee (the first global named right before a
/// parenthesized list, else a local value so named) and its operands' texts.
fn call(text: &str) -> Option<(Callee<'_>, Vec<&str>)> {
    let opcode = text.split_whitespace().next()?;
    if !matches!(opcode, "call" | "tail" | "musttail" | "notail") {
        return None;
    }
    fn operands(args: &str) -> Vec<&str> {
        if args.trim().is_empty() {
            Vec::new()
        } else {
            split_top_level(args)
        }
    }
    let mut from = 0;
    while let Some(at) = text[from..].find('@') {
        let at = from + at;
        let (callee, rest) = global_name(&text[at..])?;
        if let Some((args, _)) = parenthesized(rest) {
            return Some((Callee::Global(callee), operands(args)));
        }
        from = at + 1;
    }
    let mut from = 0;
    while let Some(at) = text[from..].find('%') {
        let at = from + at;
        let name = ssa_names(&text[at..]).next()?;
        if let Some((args, _)) = parenthesized(&text[at + name.len()..]) {
            return Some((Callee::Local, operands(args)));
        }
        from = at + 1;
    }
    None
}

/// The global name at the start of `text` (without its `@` and quotes) and the text after it.
fn global_name(text: &str) -> Option<(&str, &str)> {
    let text = text.strip_prefix('@')?;
    if let Some(quoted) = text.strip_prefix('"') {
        let end = quoted.find('"')?;
        return Some((&quoted[..end], &quoted[end + 1..]));
    }
    let end = text
        .find(|ch: char| !(ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '$' | '-')))
        .unwrap_or(text.len());
    Some((&text[..end], &text[end..]))
}

/// Whether the typed pointer operand `operand` points into thread memory: address space 0, which
/// LLVM's text spells `ptr` with no address space or `ptr addrspace(0)`.
fn thread_pointer(operand: &str) -> bool {
    operand.starts_with("ptr addrspace(0)")
        || (operand.starts_with("ptr ") && !operand.starts_with("ptr addrspace("))
}

/// The text inside the parenthesized list that `text` starts with, and the text after it.
fn parenthesized(text: &str) -> Option<(&str, &str)> {
    let inner = text.strip_prefix('(')?;
    let mut depth = 1usize;
    let mut quoted = false;
    for (index, ch) in inner.char_indices() {
        match ch {
            '"' => quoted = !quoted,
            _ if quoted => {}
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    return Some((&inner[..index], &inner[index + 1..]));
                }
            }
            _ => {}
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::air::reflect::inspect;
    use crate::case::Stage;
    use crate::source::SourceRow;

    /// The owned public fixture `engine/ubh_untyped_buffer_handles.ll`.
    fn fixture() -> String {
        std::fs::read_to_string(
            metal2vulkan_devtools::engine_dir().join("ubh_untyped_buffer_handles.ll"),
        )
        .unwrap()
    }

    /// `module` with the one occurrence of `from` replaced by `to`.
    fn edited(module: &str, from: &str, to: &str) -> String {
        assert_eq!(module.matches(from).count(), 1, "{from}");
        module.replacen(from, to, 1)
    }

    /// The forms of the fixture's entries, as `(name, module, entry, family, reasons)`: each
    /// placeable form (a handle loaded from the buffer's own bytes at a constant offset, in the
    /// entry, the buffer passed to a visible-function reference, and to a table's entry) raises
    /// nothing; a handle loaded at a dynamic offset (no Metal record covers it), one loaded
    /// through a pointer loaded from the buffer (a nested buffer), and the buffer passed to a
    /// function the module only declares raise the requirement, each for its own reason. Every
    /// form is in the family.
    fn forms() -> Vec<(&'static str, String, &'static str, bool, Vec<Unplaced>)> {
        let module = fixture();
        let dynamic = edited(
            &module,
            "  %3 = getelementptr inbounds i8, ptr addrspace(2) %0, i64 8\n",
            "  %dyn = load i64, ptr addrspace(1) %1, align 8\n  %3 = getelementptr inbounds i8, ptr addrspace(2) %0, i64 %dyn\n",
        );
        let nested = edited(
            &module,
            "  %6 = bitcast ptr addrspace(2) %0 to ptr addrspace(2)\n",
            "  %nest = load ptr addrspace(2), ptr addrspace(2) %0, align 8\n  %6 = bitcast ptr addrspace(2) %nest to ptr addrspace(2)\n",
        );
        let unfollowed = edited(
            &edited(
                &module,
                "  tail call void @ubh_shade.MTL_VISIBLE_FN_REF(ptr addrspace(2) noundef %0, ptr addrspace(1) noundef %1) #16\n",
                "  tail call void @ubh_opaque(ptr addrspace(2) noundef %0, ptr addrspace(1) noundef %1) #16\n",
            ),
            "declare void @ubh_shade.MTL_VISIBLE_FN_REF(",
            "declare void @ubh_opaque(ptr addrspace(2), ptr addrspace(1)) local_unnamed_addr\n\ndeclare void @ubh_shade.MTL_VISIBLE_FN_REF(",
        );
        vec![
            (
                "constant offset",
                module.clone(),
                "ubh_sampled",
                true,
                vec![],
            ),
            (
                "constant offset, written",
                module.clone(),
                "ubh_storage",
                true,
                vec![],
            ),
            (
                "dynamic offset",
                dynamic,
                "ubh_sampled",
                true,
                vec![Unplaced::DynamicOffset],
            ),
            (
                "visible reference",
                module.clone(),
                "ubh_visible_sampled",
                true,
                vec![],
            ),
            (
                "visible reference, written",
                module.clone(),
                "ubh_visible_storage",
                true,
                vec![],
            ),
            ("table entry", module, "ubh_table_sampled", true, vec![]),
            (
                "nested pointer",
                nested,
                "ubh_sampled",
                true,
                vec![Unplaced::NestedPointer],
            ),
            (
                "unfollowed call",
                unfollowed,
                "ubh_visible_sampled",
                true,
                vec![Unplaced::UndefinedCallee],
            ),
        ]
    }

    /// Classification (the census's [`crate::triage::classify`] of the source row) and the
    /// checker ([`crate::executor_contract::checked_requirements`] over the entry's text and its
    /// reflection) raise the requirement on the same inputs, and each form raises it as its
    /// placement says, for the form's reason; the family fact holds where the form reads handles
    /// out of a plain buffer or hands one to code the module does not show.
    #[test]
    fn classification_and_the_checker_agree_on_each_form() {
        for (name, module, entry, family, reasons) in forms() {
            let raises = !reasons.is_empty();
            let row = SourceRow {
                air_sha256: "11".repeat(32),
                stage: Stage::Kernel.metadata_label().into(),
                entry: entry.into(),
                air_ll: module.clone(),
                blob_b64: None,
                lib_sha256s: Vec::new(),
                label: "public/ubh_untyped_buffer_handles.ll".into(),
            };
            let classified = crate::triage::classify(&row).unwrap();
            let text = crate::air::entry_text(&module, entry).unwrap().into_owned();
            let reflection = inspect(&text, Stage::Kernel, entry, &[]).unwrap();
            let mut case =
                crate::case::attachmentless_fragment_test_case("11".repeat(32), entry.into());
            case.stage = Stage::Kernel;
            let checked = crate::executor_contract::checked_requirements(&case, &text, &reflection);
            let requirement = ToolingRequirement::LayoutlessBufferHandle;
            assert_eq!(
                classified.tooling_requirements.contains(&requirement),
                raises,
                "{name}: classification"
            );
            assert_eq!(checked.contains(&requirement), raises, "{name}: checker");
            assert_eq!(
                classified.layoutless_buffer_handles, family,
                "{name}: family"
            );
            let handles = layoutless_handles(&text, &reflection);
            assert_eq!(
                (handles.family, handles.unplaced()),
                (family, raises),
                "{name}"
            );
            assert_eq!(
                handles.reasons().collect::<Vec<_>>(),
                reasons,
                "{name}: reasons"
            );
        }
    }

    /// A handle loaded from thread memory raises the requirement where a value read out of a plain
    /// buffer may have been stored there, and not where that value is stored to a buffer's memory
    /// only; a buffer the reflection does not bind as a plain buffer gives no family.
    #[test]
    fn thread_memory_raises_where_a_plain_buffer_s_word_escapes_to_it() {
        let module = fixture();
        let to_device = edited(
            &module,
            "  %6 = bitcast ptr addrspace(2) %0 to ptr addrspace(2)\n",
            "  %6 = alloca ptr addrspace(1), align 8\n  %word = load ptr addrspace(1), ptr addrspace(2) %0, align 8\n  store ptr addrspace(1) %word, ptr addrspace(1) %1, align 8\n",
        );
        let text = crate::air::entry_text(&to_device, "ubh_sampled")
            .unwrap()
            .into_owned();
        let reflection = inspect(&text, Stage::Kernel, "ubh_sampled", &[]).unwrap();
        let handles = layoutless_handles(&text, &reflection);
        assert!(
            handles.family && !handles.unplaced(),
            "a word stored to device memory: {handles:?}"
        );

        let stored = edited(
            &module,
            "  %6 = bitcast ptr addrspace(2) %0 to ptr addrspace(2)\n",
            "  %6 = alloca ptr addrspace(1), align 8\n  %word = load ptr addrspace(1), ptr addrspace(2) %0, align 8\n  store ptr addrspace(1) %word, ptr %6, align 8\n",
        );
        let text = crate::air::entry_text(&stored, "ubh_sampled")
            .unwrap()
            .into_owned();
        let reflection = inspect(&text, Stage::Kernel, "ubh_sampled", &[]).unwrap();
        let handles = layoutless_handles(&text, &reflection);
        assert!(
            handles.family,
            "a word stored to thread memory: {handles:?}"
        );
        assert_eq!(
            handles.reasons().collect::<Vec<_>>(),
            [Unplaced::ThreadMemory],
            "a word stored to thread memory"
        );

        let text = crate::air::entry_text(&module, "ubh_sampled")
            .unwrap()
            .into_owned();
        let mut reflection = inspect(&text, Stage::Kernel, "ubh_sampled", &[]).unwrap();
        reflection
            .bindings
            .retain(|binding| binding.param_index != Some(0));
        assert_eq!(
            layoutless_handles(&text, &reflection),
            LayoutlessHandles::default()
        );
    }

    /// Thread memory raises per alloca. `ubh_sampled` reads its texture handle from an alloca.
    /// The requirement is raised where a plain buffer's word is stored or its bytes are copied to
    /// that alloca, in the entry or through a helper the entry passes the alloca to, or where such
    /// a word is written through a loaded pointer while that alloca's address leaves the trace's
    /// sight. Nothing is raised where the word or bytes go to another alloca, or where the loaded
    /// pointer's write can reach only another alloca whose address escaped.
    #[test]
    fn thread_memory_raises_per_alloca() {
        let module = edited(
            &fixture(),
            "target triple = \"air64_v28-apple-macosx26.0.0\"\n",
            "target triple = \"air64_v28-apple-macosx26.0.0\"\n\ndeclare void @llvm.memcpy.p0.p2.i64(ptr, ptr addrspace(2), i64, i1)\n\ndefine internal void @ubh_put(ptr %slot, ptr addrspace(2) %buf) {\n  %w = load ptr addrspace(1), ptr addrspace(2) %buf, align 8\n  store ptr addrspace(1) %w, ptr %slot, align 8\n  ret void\n}\n",
        );
        let read = "  %6 = bitcast ptr addrspace(2) %0 to ptr addrspace(2)\n";
        let word = "  %word = load ptr addrspace(1), ptr addrspace(2) %0, align 8\n";
        let forms = [
            (
                "a word into the handle's alloca",
                format!("  %6 = alloca ptr addrspace(1), align 8\n{word}  store ptr addrspace(1) %word, ptr %6, align 8\n"),
                vec![Unplaced::ThreadMemory],
            ),
            (
                "a word into another alloca",
                format!("  %6 = alloca ptr addrspace(1), align 8\n  %other = alloca ptr addrspace(1), align 8\n{word}  store ptr addrspace(1) %word, ptr %other, align 8\n"),
                vec![],
            ),
            (
                "bytes into the handle's alloca",
                "  %6 = alloca ptr addrspace(1), align 8\n  call void @llvm.memcpy.p0.p2.i64(ptr %6, ptr addrspace(2) %0, i64 8, i1 false)\n".to_string(),
                vec![Unplaced::ThreadMemory],
            ),
            (
                "bytes into another alloca",
                "  %6 = alloca ptr addrspace(1), align 8\n  %other = alloca ptr addrspace(1), align 8\n  call void @llvm.memcpy.p0.p2.i64(ptr %other, ptr addrspace(2) %0, i64 8, i1 false)\n".to_string(),
                vec![],
            ),
            (
                "a word into the handle's alloca through a helper",
                "  %6 = alloca ptr addrspace(1), align 8\n  call void @ubh_put(ptr %6, ptr addrspace(2) %0)\n".to_string(),
                vec![Unplaced::ThreadMemory],
            ),
            (
                "a word through a loaded pointer, the handle's alloca escaped",
                format!("  %6 = alloca ptr addrspace(1), align 8\n  %slot = alloca ptr, align 8\n  store ptr %6, ptr %slot, align 8\n  %back = load ptr, ptr %slot, align 8\n{word}  store ptr addrspace(1) %word, ptr %back, align 8\n"),
                vec![Unplaced::ThreadMemory],
            ),
            (
                "a word through a loaded pointer, another alloca escaped",
                format!("  %6 = alloca ptr addrspace(1), align 8\n  %other = alloca ptr addrspace(1), align 8\n  %slot = alloca ptr, align 8\n  store ptr %other, ptr %slot, align 8\n  %back = load ptr, ptr %slot, align 8\n{word}  store ptr addrspace(1) %word, ptr %back, align 8\n"),
                vec![],
            ),
        ];
        for (name, edit, reasons) in forms {
            let text = crate::air::entry_text(&edited(&module, read, &edit), "ubh_sampled")
                .unwrap()
                .into_owned();
            let reflection = inspect(&text, Stage::Kernel, "ubh_sampled", &[]).unwrap();
            let handles = layoutless_handles(&text, &reflection);
            assert!(handles.family, "{name}: {handles:?}");
            assert_eq!(handles.reasons().collect::<Vec<_>>(), reasons, "{name}");
        }
    }

    /// The owned public fixture `engine/<stem>.ll`.
    fn engine_fixture(stem: &str) -> String {
        std::fs::read_to_string(metal2vulkan_devtools::engine_dir().join(format!("{stem}.ll")))
            .unwrap()
    }

    /// The thread-memory reason against what the translator refuses, read on two committed
    /// profiles for edits of owned public fixtures:
    /// - a thread struct holding a plain buffer's own address beside a texture parameter, both
    ///   loaded back and used (`a4_query_dynamic_level`, its `lod` buffer read through the loaded
    ///   address and its texture queried through the loaded handle): not raised, compiled. The
    ///   buffer's address is no value read out of it;
    /// - a handle read out of a plain buffer, stored to an alloca and loaded back (`ubh_sampled`'s
    ///   texture): raised, compiled. A known over-raise: the translator reads a load of a field of
    ///   an alloca whose address never escapes as the value of the one store that writes the whole
    ///   field and dominates it (`canon::forward`), before lowering, so the handle is the buffer's
    ///   own load. The direction is safe: the checker refuses a case the translator would lower,
    ///   never the reverse;
    /// - the same word in a field written twice (null, then the word): raised, compiled. The
    ///   over-raise again: thread memory whose every access is a pointer's holds the buffer's
    ///   handle as it is, and the load joins the handles stored (`lower::access::cell`);
    /// - the same word in one of two allocas whose addresses a `select` merges before the load:
    ///   raised, compiled, as the field written twice;
    /// - the same word through the alloca's address stored into a second alloca and loaded back:
    ///   not raised, compiled. The translator forwards both allocas, so the handle is the buffer's
    ///   own load, and the trace reads a handle loaded through a pointer loaded from thread memory as
    ///   placed: the checker does not raise where the translator lowers through a forwarded pointer;
    /// - the same word stored to one alloca, loaded back and stored to a second, from which the
    ///   handle is loaded, each alloca written once: raised, compiled. The over-raise of the
    ///   forwarded word, once per alloca: the translator forwards both;
    /// - the same copy into a field written twice, or out of one, into two allocas whose addresses
    ///   a `select` merges before the load, or twice over through three allocas, the last a field
    ///   written twice: raised, compiled;
    /// - the word's bytes copied by `llvm.memcpy` from its alloca into a second, from which the
    ///   handle is loaded, written once by the copy or written null first: raised, compiled;
    /// - the word in one of two allocas whose addresses a `select` merges before the load, an
    ///   integer in the other, and the word's texture queried as well: raised, and refused as a use
    ///   of a handle (`AccessCause::HandleUse`). Such memory holds data, and the handle of the query
    ///   no longer has the resource ID its bytes would be.
    ///
    /// No shape the translator refuses goes unraised. The refusal's cause is none the authored
    /// compile census names as the trace's to predict (`worker::compile::handle_cause`).
    /// `llvm-as` assembles the modules for the translator; without it that half skips visibly.
    #[test]
    fn thread_memory_raises_where_the_translator_refuses_the_handle() {
        use crate::acceptance::{compile_pipeline, PipelineCompileError, PipelineRequest};
        use crate::worker::compile::handle_cause;
        use metal2vulkan::error::{AccessCause, Cause, Error};

        let address = {
            let module = engine_fixture("a4_query_dynamic_level");
            let module = edited(
                &module,
                "  %4 = load i32, ptr addrspace(2) %1, align 4,",
                "  %s = alloca { ptr addrspace(2), ptr addrspace(1) }, align 8\n  %s.buf = getelementptr inbounds { ptr addrspace(2), ptr addrspace(1) }, ptr %s, i64 0, i32 0\n  store ptr addrspace(2) %1, ptr %s.buf, align 8\n  %s.tex = getelementptr inbounds { ptr addrspace(2), ptr addrspace(1) }, ptr %s, i64 0, i32 1\n  store ptr addrspace(1) %0, ptr %s.tex, align 8\n  %buf = load ptr addrspace(2), ptr %s.buf, align 8\n  %tex = load ptr addrspace(1), ptr %s.tex, align 8\n  %4 = load i32, ptr addrspace(2) %buf, align 4,",
            );
            assert_eq!(module.matches("readonly captures(none) %0").count(), 3);
            module.replace("readonly captures(none) %0", "readonly captures(none) %tex")
        };
        // `ubh_sampled` with its texture's handle read out of the plain buffer into `%word` and
        // reaching its operations through thread memory as `cell` puts it.
        let word = |cell: &str| {
            edited(
                &fixture(),
                "  %7 = load ptr addrspace(1), ptr addrspace(2) %6, align 8,",
                &format!(
                    "  %word = load ptr addrspace(1), ptr addrspace(2) %6, align 8\n{cell}  %7 = load ptr addrspace(1), ptr %at, align 8,"
                ),
            )
        };
        let forwarded = word(
            "  %at = alloca ptr addrspace(1), align 8\n  store ptr addrspace(1) %word, ptr %at, align 8\n",
        );
        let twice = word(
            "  %at = alloca ptr addrspace(1), align 8\n  store ptr addrspace(1) null, ptr %at, align 8\n  store ptr addrspace(1) %word, ptr %at, align 8\n",
        );
        let merged = word(
            "  %cell = alloca ptr addrspace(1), align 8\n  %other = alloca ptr addrspace(1), align 8\n  store ptr addrspace(1) %word, ptr %cell, align 8\n  store ptr addrspace(1) %word, ptr %other, align 8\n  %flag = load i32, ptr addrspace(1) %1, align 4\n  %pick = icmp eq i32 %flag, 0\n  %at = select i1 %pick, ptr %cell, ptr %other\n",
        );
        let stored = word(
            "  %cell = alloca ptr addrspace(1), align 8\n  %ref = alloca ptr, align 8\n  store ptr addrspace(1) %word, ptr %cell, align 8\n  store ptr %cell, ptr %ref, align 8\n  %at = load ptr, ptr %ref, align 8\n",
        );
        // The word stored to `%cell` and loaded back as `%copy`, which reaches the handle's load
        // through thread memory as `rest` puts it.
        let copied = |first: &str, rest: &str| {
            word(&format!(
                "  %cell = alloca ptr addrspace(1), align 8\n{first}  store ptr addrspace(1) %word, ptr %cell, align 8\n  %copy = load ptr addrspace(1), ptr %cell, align 8\n{rest}"
            ))
        };
        let copy_once = copied(
            "",
            "  %at = alloca ptr addrspace(1), align 8\n  store ptr addrspace(1) %copy, ptr %at, align 8\n",
        );
        let copy_into_twice = copied(
            "",
            "  %at = alloca ptr addrspace(1), align 8\n  store ptr addrspace(1) null, ptr %at, align 8\n  store ptr addrspace(1) %copy, ptr %at, align 8\n",
        );
        let copy_out_of_twice = copied(
            "  store ptr addrspace(1) null, ptr %cell, align 8\n",
            "  %at = alloca ptr addrspace(1), align 8\n  store ptr addrspace(1) %copy, ptr %at, align 8\n",
        );
        let copy_merged = copied(
            "",
            "  %one = alloca ptr addrspace(1), align 8\n  %other = alloca ptr addrspace(1), align 8\n  store ptr addrspace(1) %copy, ptr %one, align 8\n  store ptr addrspace(1) %copy, ptr %other, align 8\n  %flag = load i32, ptr addrspace(1) %1, align 4\n  %pick = icmp eq i32 %flag, 0\n  %at = select i1 %pick, ptr %one, ptr %other\n",
        );
        let copy_chain = copied(
            "",
            "  %mid = alloca ptr addrspace(1), align 8\n  store ptr addrspace(1) %copy, ptr %mid, align 8\n  %again = load ptr addrspace(1), ptr %mid, align 8\n  %at = alloca ptr addrspace(1), align 8\n  store ptr addrspace(1) null, ptr %at, align 8\n  store ptr addrspace(1) %again, ptr %at, align 8\n",
        );
        // The word stored to `%cell`, whose bytes `llvm.memcpy` copies into `%at` after `first`.
        let memcpy = |first: &str| {
            word(&format!(
                "  %cell = alloca ptr addrspace(1), align 8\n  store ptr addrspace(1) %word, ptr %cell, align 8\n  %at = alloca ptr addrspace(1), align 8\n{first}  call void @llvm.memcpy.p0.p0.i64(ptr %at, ptr %cell, i64 8, i1 false)\n"
            )) + "declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)\n"
        };
        let memcpy_once = memcpy("");
        let memcpy_into_twice = memcpy("  store ptr addrspace(1) null, ptr %at, align 8\n");
        let beside_data = edited(
            &word(
                "  %cell = alloca ptr addrspace(1), align 8\n  %other = alloca ptr addrspace(1), align 8\n  store ptr addrspace(1) %word, ptr %cell, align 8\n  store i64 0, ptr %other, align 8\n  %flag = load i32, ptr addrspace(1) %1, align 4\n  %pick = icmp eq i32 %flag, 0\n  %at = select i1 %pick, ptr %cell, ptr %other\n",
            ),
            "@air.get_width_texture_2d(ptr addrspace(1) readonly captures(none) %7,",
            "@air.get_width_texture_2d(ptr addrspace(1) readonly captures(none) %word,",
        );
        let handle_use = format!(
            "refused {:?} {:?}",
            Some(Cause::Access(AccessCause::HandleUse)),
            None::<String>
        );
        let raised = vec![Unplaced::ThreadMemory];
        let shapes = [
            (
                "a plain buffer's address",
                "a4_query_dynamic_level",
                address,
                vec![],
                "compiled",
            ),
            (
                "a forwarded word",
                "ubh_sampled",
                forwarded,
                raised.clone(),
                "compiled",
            ),
            (
                "a word in a field written twice",
                "ubh_sampled",
                twice,
                raised.clone(),
                "compiled",
            ),
            (
                "a word behind a select of allocas",
                "ubh_sampled",
                merged,
                raised.clone(),
                "compiled",
            ),
            (
                "a word behind a stored address",
                "ubh_sampled",
                stored,
                vec![],
                "compiled",
            ),
            // A second forwarding over-raise: the translator forwards the copy's load and the
            // handle's, so the handle is the buffer's own load.
            (
                "a word copied, each alloca written once",
                "ubh_sampled",
                copy_once,
                raised.clone(),
                "compiled",
            ),
            (
                "a word copied into a field written twice",
                "ubh_sampled",
                copy_into_twice,
                raised.clone(),
                "compiled",
            ),
            (
                "a word copied out of a field written twice",
                "ubh_sampled",
                copy_out_of_twice,
                raised.clone(),
                "compiled",
            ),
            (
                "a word copied behind a select of allocas",
                "ubh_sampled",
                copy_merged,
                raised.clone(),
                "compiled",
            ),
            (
                "a word copied twice over",
                "ubh_sampled",
                copy_chain,
                raised.clone(),
                "compiled",
            ),
            (
                "a word's bytes copied, each alloca written once",
                "ubh_sampled",
                memcpy_once,
                raised.clone(),
                "compiled",
            ),
            (
                "a word's bytes copied into a field written twice",
                "ubh_sampled",
                memcpy_into_twice,
                raised.clone(),
                "compiled",
            ),
            (
                "a word in memory that holds data",
                "ubh_sampled",
                beside_data,
                raised,
                handle_use.as_str(),
            ),
        ];
        let profiles = ["gate-lavapipe", "amd-780m-radv"];
        let mut seen = Vec::new();
        let mut want = Vec::new();
        for (name, entry, module, reasons, outcome) in &shapes {
            let text = crate::air::entry_text(module, entry).unwrap().into_owned();
            let reflection = inspect(&text, Stage::Kernel, entry, &[]).unwrap();
            let traced = layoutless_handles(&text, &reflection)
                .reasons()
                .collect::<Vec<_>>();
            let bitcode = match metal2vulkan_devtools::llvm_assemble_text(module) {
                Ok(bitcode) => Some(bitcode),
                Err(metal2vulkan_devtools::AssembleError::Missing(why)) => {
                    eprintln!("SKIPPED: the translator's half: {why}");
                    None
                }
                Err(error) => panic!("{name}: llvm-as: {error:?}"),
            };
            let mut outcomes = Vec::new();
            let mut wanted = Vec::new();
            for profile in profiles {
                let Some(bitcode) = &bitcode else { break };
                let device = crate::engine::load_device(profile).unwrap();
                let request = PipelineRequest::Compute {
                    entry: entry.to_string(),
                    constants: Default::default(),
                };
                let got = match compile_pipeline(&[bitcode.as_slice()], &request, &device, None) {
                    Ok(_) => "compiled".to_string(),
                    Err(PipelineCompileError::Product(error)) => match &error {
                        Error::Unsupported(refusal) => {
                            format!("refused {:?} {:?}", refusal.cause, handle_cause(&error))
                        }
                        other => format!("failed {other:?}"),
                    },
                    Err(other) => format!("failed {other:?}"),
                };
                outcomes.push((profile, got));
                wanted.push((profile, outcome.to_string()));
            }
            seen.push((*name, traced, outcomes));
            want.push((*name, reasons.clone(), wanted));
        }
        assert_eq!(seen, want);
        // No shape the translator refuses goes unraised.
        for (name, traced, outcomes) in &seen {
            for (profile, outcome) in outcomes {
                assert!(
                    !outcome.starts_with("refused") || traced.contains(&Unplaced::ThreadMemory),
                    "{name} on {profile}: {outcome}, raised {traced:?}"
                );
            }
        }
    }

    /// A handle read out of an aggregate, against what the translator lowers. A defined helper
    /// packs a handle, a plain buffer's own pointer and a float it multiplies into one struct, and
    /// returns it; the entry extracts a member. The trace reads the member alone, through the
    /// insertions, the helper's `ret`s and its parameters:
    /// - `a4_query_dynamic_level`'s texture parameter, extracted and queried: nothing raised,
    ///   compiled. Read whole, the extraction took in the buffer pointer and the multiply;
    /// - `ubh_sampled`'s texture handle read out of the plain buffer at a constant offset, in that
    ///   pack, in a pack of one member, or in one of two packs a helper returns from two branches
    ///   (two handles of the buffer, at offsets 0 and 16): nothing raised, compiled (the translator
    ///   resolves the handle along its member's path, through the inlined return's `phi`);
    /// - the buffer pointer extracted and used as `ubh_sampled`'s sampler, at once or through its
    ///   nested struct: buffer_as_handle, and the translator refuses it (`HandleAsPointer`);
    /// - the texture handle extracted from an aggregate loaded out of the plain buffer, or from a
    ///   `select` of two packs: untraced (`aggregate:load`, `aggregate:select`), and the translator
    ///   refuses the aggregate's load or `select` (`Lowering(Arith)`, `PointerAggregateLoad` or
    ///   `PointerAggregateSelect`).
    ///
    /// No shape the translator refuses goes unraised. The authored compile census names neither
    /// refusal's cause as the trace's to predict (`worker::compile::handle_cause`). `llvm-as`
    /// assembles the modules for the translator; without it that half skips visibly.
    #[test]
    fn an_aggregate_s_member_is_traced_alone() {
        use crate::acceptance::{compile_pipeline, PipelineCompileError, PipelineRequest};
        use crate::worker::compile::handle_cause;
        use metal2vulkan::error::Error;

        const PACK: &str = "{ ptr addrspace(1), { ptr addrspace(2) }, float }";
        const ONE: &str = "{ ptr addrspace(1) }";
        let triple = "target triple = \"air64_v28-apple-macosx26.0.0\"\n";
        let pack_fn = format!("define internal {PACK} @pack(ptr addrspace(1) %t, ptr addrspace(2) %b, float %f) {{\n  %scaled = fmul float %f, 2.000000e+00\n  %a0 = insertvalue {PACK} undef, ptr addrspace(1) %t, 0\n  %a1 = insertvalue {PACK} %a0, ptr addrspace(2) %b, 1, 0\n  %a2 = insertvalue {PACK} %a1, float %scaled, 2\n  ret {PACK} %a2\n}}\n");
        let one_fn = format!("define internal {ONE} @one(ptr addrspace(1) %t) {{\n  %a0 = insertvalue {ONE} undef, ptr addrspace(1) %t, 0\n  ret {ONE} %a0\n}}\n");
        let pick_fn = format!("define internal {PACK} @pick(i1 %c, ptr addrspace(1) %t, ptr addrspace(1) %u, ptr addrspace(2) %b) {{\n  br i1 %c, label %first, label %second\n\nfirst:\n  %f0 = insertvalue {PACK} undef, ptr addrspace(1) %t, 0\n  %f1 = insertvalue {PACK} %f0, ptr addrspace(2) %b, 1, 0\n  %f2 = insertvalue {PACK} %f1, float 2.000000e+00, 2\n  ret {PACK} %f2\n\nsecond:\n  %s0 = insertvalue {PACK} undef, ptr addrspace(1) %u, 0\n  %s1 = insertvalue {PACK} %s0, ptr addrspace(2) %b, 1, 0\n  %s2 = insertvalue {PACK} %s1, float 6.000000e+00, 2\n  ret {PACK} %s2\n}}\n");
        // `module` with `helper` defined in it.
        let with =
            |module: &str, helper: &str| edited(module, triple, &format!("{triple}\n{helper}"));
        let parameter = {
            let module = with(&engine_fixture("a4_query_dynamic_level"), &pack_fn);
            let module = edited(
                &module,
                "  %4 = load i32, ptr addrspace(2) %1, align 4,",
                &format!("  %pack = call {PACK} @pack(ptr addrspace(1) %0, ptr addrspace(2) %1, float 1.000000e+00)\n  %tex = extractvalue {PACK} %pack, 0\n  %4 = load i32, ptr addrspace(2) %1, align 4,"),
            );
            assert_eq!(module.matches("readonly captures(none) %0").count(), 3);
            module.replace("readonly captures(none) %0", "readonly captures(none) %tex")
        };
        let word = "  %word = load ptr addrspace(1), ptr addrspace(2) %0, align 8\n";
        // A second handle of the buffer at offset 16, and a flag it holds at offset 24.
        let second = "  %at16 = getelementptr inbounds i8, ptr addrspace(2) %0, i64 16\n  %word2 = load ptr addrspace(1), ptr addrspace(2) %at16, align 8\n  %at24 = getelementptr inbounds i8, ptr addrspace(2) %0, i64 24\n  %flag = load i32, ptr addrspace(2) %at24, align 4\n  %which = icmp eq i32 %flag, 0\n";
        let pack = format!("{word}  %pack = call {PACK} @pack(ptr addrspace(1) %word, ptr addrspace(2) %0, float 1.000000e+00)\n");
        let texture_line = "  %7 = load ptr addrspace(1), ptr addrspace(2) %6, align 8, !tbaa !40, !alias.scope !35, !noalias !38\n";
        let texture =
            |helper: &str, lines: &str| edited(&with(&fixture(), helper), texture_line, lines);
        let packed = texture(
            &pack_fn,
            &format!("{pack}  %7 = extractvalue {PACK} %pack, 0\n"),
        );
        let single = texture(
            &one_fn,
            &format!("{word}  %single = call {ONE} @one(ptr addrspace(1) %word)\n  %7 = extractvalue {ONE} %single, 0\n"),
        );
        let returns = texture(
            &pick_fn,
            &format!("{word}{second}  %picked = call {PACK} @pick(i1 %which, ptr addrspace(1) %word, ptr addrspace(1) %word2, ptr addrspace(2) %0)\n  %7 = extractvalue {PACK} %picked, 0\n"),
        );
        let loaded = texture(
            "",
            "  %agg = load { ptr addrspace(1), float }, ptr addrspace(2) %0, align 8\n  %7 = extractvalue { ptr addrspace(1), float } %agg, 0\n",
        );
        let selected = texture(
            &pack_fn,
            &format!("{word}{second}  %p1 = call {PACK} @pack(ptr addrspace(1) %word, ptr addrspace(2) %0, float 1.000000e+00)\n  %p2 = call {PACK} @pack(ptr addrspace(1) %word2, ptr addrspace(2) %0, float 3.000000e+00)\n  %pp = select i1 %which, {PACK} %p1, {PACK} %p2\n  %7 = extractvalue {PACK} %pp, 0\n"),
        );
        let sampler_line = "  %5 = load ptr addrspace(2), ptr addrspace(2) %4, align 8, !tbaa.struct !30, !alias.scope !35, !noalias !38\n";
        let module = with(&fixture(), &pack_fn);
        let sampler = edited(
            &module,
            sampler_line,
            &format!("{pack}  %5 = extractvalue {PACK} %pack, 1, 0\n"),
        );
        let nested = edited(
            &module,
            sampler_line,
            &format!("{pack}  %inner = extractvalue {PACK} %pack, 1\n  %5 = extractvalue {{ ptr addrspace(2) }} %inner, 0\n"),
        );
        let arith_load = "refused Lowering(Arith) Some(Arith(PointerAggregateLoad)) None";
        let arith_select = "refused Lowering(Arith) Some(Arith(PointerAggregateSelect)) None";
        let handle_as_pointer = "refused HandleAsPointer None None";
        let buffer = vec![Unplaced::BufferAsHandle];
        let untraced = vec![Unplaced::Untraced];
        let step = |name: &str| BTreeSet::from([name.to_string()]);
        let shapes = [
            (
                "a parameter's handle",
                "a4_query_dynamic_level",
                parameter,
                vec![],
                BTreeSet::new(),
                "compiled",
            ),
            (
                "a handle read out of the plain buffer",
                "ubh_sampled",
                packed,
                vec![],
                BTreeSet::new(),
                "compiled",
            ),
            (
                "the handle in a pack of one member",
                "ubh_sampled",
                single,
                vec![],
                BTreeSet::new(),
                "compiled",
            ),
            (
                "the handle in one of two packs returned",
                "ubh_sampled",
                returns,
                vec![],
                BTreeSet::new(),
                "compiled",
            ),
            (
                "the buffer pointer as the sampler",
                "ubh_sampled",
                sampler,
                buffer.clone(),
                BTreeSet::new(),
                handle_as_pointer,
            ),
            (
                "the buffer pointer through its struct",
                "ubh_sampled",
                nested,
                buffer,
                BTreeSet::new(),
                handle_as_pointer,
            ),
            (
                "the handle in a loaded aggregate",
                "ubh_sampled",
                loaded,
                untraced.clone(),
                step("aggregate:load"),
                arith_load,
            ),
            (
                "the handle in a select of two packs",
                "ubh_sampled",
                selected,
                untraced,
                step("aggregate:select"),
                arith_select,
            ),
        ];
        let profiles = ["gate-lavapipe", "amd-780m-radv"];
        let mut seen = Vec::new();
        let mut want = Vec::new();
        for (name, entry, module, reasons, steps, outcome) in &shapes {
            let text = crate::air::entry_text(module, entry).unwrap().into_owned();
            let reflection = inspect(&text, Stage::Kernel, entry, &[]).unwrap();
            let traced = layoutless_handles(&text, &reflection)
                .reasons()
                .collect::<Vec<_>>();
            let gave_up = untraced_steps(&text, &reflection);
            let bitcode = match metal2vulkan_devtools::llvm_assemble_text(module) {
                Ok(bitcode) => Some(bitcode),
                Err(metal2vulkan_devtools::AssembleError::Missing(why)) => {
                    eprintln!("SKIPPED: the translator's half: {why}");
                    None
                }
                Err(error) => panic!("{name}: llvm-as: {error:?}"),
            };
            let mut outcomes = Vec::new();
            let mut wanted = Vec::new();
            for profile in profiles {
                let Some(bitcode) = &bitcode else { break };
                let device = crate::engine::load_device(profile).unwrap();
                let request = PipelineRequest::Compute {
                    entry: entry.to_string(),
                    constants: Default::default(),
                };
                let got = match compile_pipeline(&[bitcode.as_slice()], &request, &device, None) {
                    Ok(_) => "compiled".to_string(),
                    Err(PipelineCompileError::Product(error)) => match &error {
                        Error::Unsupported(refusal) => format!(
                            "refused {:?} {:?} {:?}",
                            refusal.feature,
                            refusal.cause,
                            handle_cause(&error)
                        ),
                        other => format!("failed {other:?}"),
                    },
                    Err(other) => format!("failed {other:?}"),
                };
                outcomes.push((profile, got));
                wanted.push((profile, outcome.to_string()));
            }
            seen.push((*name, traced, gave_up, outcomes));
            want.push((*name, reasons.clone(), steps.clone(), wanted));
        }
        assert_eq!(seen, want);
        // No shape the translator refuses goes unraised.
        for (name, traced, _, outcomes) in &seen {
            for (profile, outcome) in outcomes {
                assert!(
                    !outcome.starts_with("refused") || !traced.is_empty(),
                    "{name} on {profile}: {outcome}, raised {traced:?}"
                );
            }
        }
    }

    /// A call of a function the module defines is followed into the values its `ret`s hand back.
    /// `ubh_sampled`'s sampler read through an address a helper returns, and the sampler a helper
    /// loads and returns in an aggregate, raise nothing where the helper reads the buffer at a
    /// constant offset, and raise dynamic_offset where it reads it at an offset its caller passes.
    /// No form records a step. A helper on a cycle of calls is not followed: its result stays
    /// untraced.
    #[test]
    fn a_defined_callee_s_result_is_followed_into_its_returns() {
        let helpers = "define internal ptr addrspace(2) @ubh_at8(ptr addrspace(2) %b) {\n  %g = getelementptr inbounds i8, ptr addrspace(2) %b, i64 8\n  ret ptr addrspace(2) %g\n}\n\ndefine internal ptr addrspace(2) @ubh_atn(ptr addrspace(2) %b, i64 %o) {\n  %g = getelementptr inbounds i8, ptr addrspace(2) %b, i64 %o\n  ret ptr addrspace(2) %g\n}\n\ndefine internal { ptr addrspace(2) } @ubh_wrap8(ptr addrspace(2) %b) {\n  %a = getelementptr inbounds i8, ptr addrspace(2) %b, i64 8\n  %s = load ptr addrspace(2), ptr addrspace(2) %a, align 8\n  %w = insertvalue { ptr addrspace(2) } poison, ptr addrspace(2) %s, 0\n  ret { ptr addrspace(2) } %w\n}\n\ndefine internal { ptr addrspace(2) } @ubh_wrapn(ptr addrspace(2) %b, i64 %o) {\n  %a = getelementptr inbounds i8, ptr addrspace(2) %b, i64 %o\n  %s = load ptr addrspace(2), ptr addrspace(2) %a, align 8\n  %w = insertvalue { ptr addrspace(2) } poison, ptr addrspace(2) %s, 0\n  ret { ptr addrspace(2) } %w\n}\n\ndefine internal ptr addrspace(2) @ubh_loop(ptr addrspace(2) %b, i1 %again) {\n  %g = getelementptr inbounds i8, ptr addrspace(2) %b, i64 8\n  br i1 %again, label %more, label %done\nmore:\n  %r = call ptr addrspace(2) @ubh_loop(ptr addrspace(2) %b, i1 false)\n  ret ptr addrspace(2) %r\ndone:\n  ret ptr addrspace(2) %g\n}\n";
        let module = edited(
            &fixture(),
            "target triple = \"air64_v28-apple-macosx26.0.0\"\n",
            &format!("target triple = \"air64_v28-apple-macosx26.0.0\"\n\n{helpers}"),
        );
        let address = "  %3 = getelementptr inbounds i8, ptr addrspace(2) %0, i64 8\n";
        let sampler = "  %5 = load ptr addrspace(2), ptr addrspace(2) %4, align 8, !tbaa.struct !30, !alias.scope !35, !noalias !38\n";
        let dynamic = "  %dyn = load i64, ptr addrspace(1) %1, align 8\n";
        let forms = [
            (
                "an address returned at a constant offset",
                edited(
                    &module,
                    address,
                    "  %3 = call ptr addrspace(2) @ubh_at8(ptr addrspace(2) %0)\n",
                ),
                vec![],
            ),
            (
                "an address returned at a passed offset",
                edited(
                    &module,
                    address,
                    &format!("{dynamic}  %3 = call ptr addrspace(2) @ubh_atn(ptr addrspace(2) %0, i64 %dyn)\n"),
                ),
                vec![Unplaced::DynamicOffset],
            ),
            (
                "a handle returned in an aggregate, read at a constant offset",
                edited(
                    &module,
                    sampler,
                    "  %wrapped = call { ptr addrspace(2) } @ubh_wrap8(ptr addrspace(2) %0)\n  %5 = extractvalue { ptr addrspace(2) } %wrapped, 0\n",
                ),
                vec![],
            ),
            (
                "a handle returned in an aggregate, read at a passed offset",
                edited(
                    &module,
                    sampler,
                    &format!("{dynamic}  %wrapped = call {{ ptr addrspace(2) }} @ubh_wrapn(ptr addrspace(2) %0, i64 %dyn)\n  %5 = extractvalue {{ ptr addrspace(2) }} %wrapped, 0\n"),
                ),
                vec![Unplaced::DynamicOffset],
            ),
        ];
        for (name, module, reasons) in forms {
            let text = crate::air::entry_text(&module, "ubh_sampled")
                .unwrap()
                .into_owned();
            let reflection = inspect(&text, Stage::Kernel, "ubh_sampled", &[]).unwrap();
            let handles = layoutless_handles(&text, &reflection);
            assert!(handles.family, "{name}: {handles:?}");
            assert_eq!(handles.reasons().collect::<Vec<_>>(), reasons, "{name}");
            assert!(untraced_steps(&text, &reflection).is_empty(), "{name}");
        }

        // A recursive helper's result is not followed: the handle stays untraced at that call.
        let recursive = edited(
            &module,
            address,
            "  %3 = call ptr addrspace(2) @ubh_loop(ptr addrspace(2) %0, i1 true)\n",
        );
        let text = crate::air::entry_text(&recursive, "ubh_sampled")
            .unwrap()
            .into_owned();
        let reflection = inspect(&text, Stage::Kernel, "ubh_sampled", &[]).unwrap();
        let handles = layoutless_handles(&text, &reflection);
        assert_eq!(handles.reasons().collect::<Vec<_>>(), [Unplaced::Untraced]);
        assert_eq!(
            untraced_steps(&text, &reflection),
            BTreeSet::from(["call_result:recursive".to_string()])
        );
    }

    /// A handle whose address integer arithmetic makes is raised as untraced, and the step the
    /// trace gave up at is that arithmetic's opcode; a placed form records no step.
    #[test]
    fn untraced_handles_name_the_step_the_trace_gave_up_at() {
        let module = fixture();
        let arithmetic = edited(
            &module,
            "  %3 = getelementptr inbounds i8, ptr addrspace(2) %0, i64 8\n",
            "  %word = ptrtoint ptr addrspace(2) %0 to i64\n  %moved = add i64 %word, 8\n  %3 = inttoptr i64 %moved to ptr addrspace(2)\n",
        );
        let text = crate::air::entry_text(&arithmetic, "ubh_sampled")
            .unwrap()
            .into_owned();
        let reflection = inspect(&text, Stage::Kernel, "ubh_sampled", &[]).unwrap();
        let handles = layoutless_handles(&text, &reflection);
        assert!(
            handles.reasons().any(|reason| reason == Unplaced::Untraced),
            "{handles:?}"
        );
        assert_eq!(
            untraced_steps(&text, &reflection),
            BTreeSet::from(["opcode:add".to_string()])
        );

        let text = crate::air::entry_text(&module, "ubh_sampled")
            .unwrap()
            .into_owned();
        let reflection = inspect(&text, Stage::Kernel, "ubh_sampled", &[]).unwrap();
        assert!(untraced_steps(&text, &reflection).is_empty());
    }

    /// A function the entry cannot run is not read: `engine/ubt_visible_material`'s kernel names
    /// nothing of the visible function `ubt_shade` the module also defines, whose handles come
    /// from its own parameter, so the kernel raises nothing and is no family row. Once the kernel
    /// takes `ubt_shade`'s address, the function may run with operands no direct call shows, and
    /// its handles raise as untraced, the trace having given up at a function no direct call
    /// passes.
    #[test]
    fn a_function_the_entry_cannot_run_is_not_read() {
        let module = std::fs::read_to_string(
            metal2vulkan_devtools::engine_dir().join("ubt_visible_material.ll"),
        )
        .unwrap();
        let entry = "ubt_visible_material";
        let reflection = inspect(&module, Stage::Kernel, entry, &[]).unwrap();
        assert_eq!(
            layoutless_handles(&module, &reflection),
            LayoutlessHandles::default()
        );
        assert!(untraced_steps(&module, &reflection).is_empty());

        let taken = edited(
            &module,
            "  store <4 x float> zeroinitializer, ptr addrspace(1) %0, align 16, !tbaa !33, !alias.scope !34\n",
            "  store <4 x float> zeroinitializer, ptr addrspace(1) %0, align 16, !tbaa !33, !alias.scope !34\n  store ptr @ubt_shade, ptr addrspace(1) %0, align 8\n",
        );
        let reflection = inspect(&taken, Stage::Kernel, entry, &[]).unwrap();
        let handles = layoutless_handles(&taken, &reflection);
        assert!(handles.family, "{handles:?}");
        assert_eq!(
            handles.reasons().collect::<Vec<_>>(),
            [Unplaced::Untraced],
            "address taken"
        );
        assert_eq!(
            untraced_steps(&taken, &reflection),
            BTreeSet::from(["uncalled_function".to_string()])
        );
    }

    /// A named type is no local value. `ubh_sampled`'s sampler read from a program-scope constant
    /// through a constant expression that indexes a named struct type (nothing a buffer holds),
    /// and one put into and taken out of an aggregate of that type (still the buffer's word at a
    /// constant offset), raise nothing, as the same read through a byte-indexed constant
    /// expression does; the buffer's word indexed through the named type at a dynamic offset
    /// raises it for that offset, so the type hides no local.
    #[test]
    fn a_named_type_is_no_local_value() {
        let module = edited(
            &fixture(),
            "target triple = \"air64_v28-apple-macosx26.0.0\"\n",
            "target triple = \"air64_v28-apple-macosx26.0.0\"\n\n%struct.Held = type { ptr addrspace(2), ptr addrspace(2) }\n\n@ubh_held = internal addrspace(2) constant %struct.Held zeroinitializer, align 8\n",
        );
        let sampler = "  %5 = load ptr addrspace(2), ptr addrspace(2) %4, align 8, !tbaa.struct !30, !alias.scope !35, !noalias !38\n";
        let forms = [
            (
                "named type, constant expression",
                edited(
                    &module,
                    sampler,
                    "  %5 = load ptr addrspace(2), ptr addrspace(2) getelementptr inbounds (%struct.Held, ptr addrspace(2) @ubh_held, i64 0, i32 1), align 8\n",
                ),
                vec![],
            ),
            (
                "byte constant expression",
                edited(
                    &module,
                    sampler,
                    "  %5 = load ptr addrspace(2), ptr addrspace(2) getelementptr inbounds (i8, ptr addrspace(2) @ubh_held, i64 8), align 8\n",
                ),
                vec![],
            ),
            (
                "named type, aggregate",
                edited(
                    &module,
                    sampler,
                    "  %held = load ptr addrspace(2), ptr addrspace(2) %4, align 8\n  %pair = insertvalue %struct.Held poison, ptr addrspace(2) %held, 1\n  %5 = extractvalue %struct.Held %pair, 1\n",
                ),
                vec![],
            ),
            (
                "named type, dynamic offset",
                edited(
                    &module,
                    "  %3 = getelementptr inbounds i8, ptr addrspace(2) %0, i64 8\n",
                    "  %dyn = load i64, ptr addrspace(1) %1, align 8\n  %3 = getelementptr inbounds %struct.Held, ptr addrspace(2) %0, i64 %dyn, i32 1\n",
                ),
                vec![Unplaced::DynamicOffset],
            ),
        ];
        for (name, module, reasons) in forms {
            let text = crate::air::entry_text(&module, "ubh_sampled")
                .unwrap()
                .into_owned();
            let reflection = inspect(&text, Stage::Kernel, "ubh_sampled", &[]).unwrap();
            let handles = layoutless_handles(&text, &reflection);
            assert!(handles.family, "{name}: {handles:?}");
            assert_eq!(handles.reasons().collect::<Vec<_>>(), reasons, "{name}");
            assert!(untraced_steps(&text, &reflection).is_empty(), "{name}");
        }
    }

    /// The trace reads calls, global names, parenthesized lists and pointer address spaces as
    /// LLVM's text spells them.
    #[test]
    fn calls_read_their_callee_and_operands() {
        assert!(thread_pointer("ptr %6") && thread_pointer("ptr addrspace(0) %6"));
        assert!(thread_pointer("ptr noundef align 8 %6"));
        assert!(!thread_pointer("ptr addrspace(1) %1") && !thread_pointer("i64 %1"));
        assert_eq!(
            call("tail call void @\"a b\"(ptr addrspace(2) noundef %0, i32 1) #3"),
            Some((
                Callee::Global("a b"),
                vec!["ptr addrspace(2) noundef %0", "i32 1"]
            ))
        );
        assert_eq!(
            call("tail call void %5(ptr addrspace(2) noundef %0) #17"),
            Some((Callee::Local, vec!["ptr addrspace(2) noundef %0"]))
        );
        assert_eq!(call("load i64, ptr %0"), None);
        assert_eq!(phi_incoming("ptr [ %a, %bb ], [ %b, %c ]"), ["%a", "%b"]);
        let locals = |operand| operand_locals(operand).collect::<Vec<_>>();
        assert_eq!(
            locals("ptr addrspace(1) readonly captures(none) %7"),
            ["%7"]
        );
        assert_eq!(locals("%a"), ["%a"]);
        assert_eq!(locals("{ <4 x float>, i8 } %8"), ["%8"]);
        assert_eq!(locals("%struct.S %pair"), ["%pair"]);
        assert_eq!(locals("i64 %new seq_cst"), ["%new"]);
        assert_eq!(locals("ptr %\"a b\""), ["%\"a b\""]);
        assert!(locals("%struct.S poison").is_empty());
        assert!(locals(
            "ptr addrspace(2) getelementptr inbounds (%struct.S, ptr addrspace(2) @g, i64 0, i32 1)"
        )
        .is_empty());
        assert_eq!(global_name("@air.x(i32)"), Some(("air.x", "(i32)")));
        assert_eq!(
            parenthesized("(a, (b), \")\") rest"),
            Some(("a, (b), \")\"", " rest"))
        );
    }
}
